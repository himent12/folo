//! Unit and integration tests for `folo-omni`: config validation, scales, rectangular shapes,
//! zero-init invariants, finite-difference gradient checks, activation checkpointing,
//! `WorldModel` / `RolloutEngine` / `LatentOmniModel` integration, and `.folo` container IO.

use folo_core::rng::Rng;
use folo_core::testing::{GradCheck, grad_check_with};
use folo_core::{DType, Tensor, no_grad};
use folo_data::Image;
use folo_data::world::{Action, ActionSpace};
use folo_nn::Module;
use folo_nn::io::{FloatDType, FoloFile};
use folo_test_support::TestDir;
use folo_vision::model::HeadMode;
use folo_vision::nms::NmsConfig;
use folo_world::{
    FlowWorldModel, OdeSolver, RolloutEngine, SampleConfig, WorldActionConfig, WorldModel, WorldModelConfig,
    WorldScale, WorldVae, WorldVaeConfig, WorldWeightsMeta, write_world_weights_to_bytes,
};

use folo_omni::{
    FoloOmniModel, FuturePyramid, LatentOmniModel, OMNI_FAMILY, OMNI_FORMAT_SPEC, OMNI_TASK, OmniModelConfig,
    OmniNeckFeatures, OmniPerceptionContext, OmniScale, OmniWeightsMeta, export_omni_f16, inspect_omni_meta,
    load_omni_weights, load_omni_weights_from_bytes, omni_task_kind, save_omni_weights,
    write_omni_weights_to_bytes,
};

fn assert_bits_eq(a: &Tensor, b: &Tensor, label: &str) {
    assert_eq!(a.dims(), b.dims(), "{label}: shape mismatch");
    let av = a.to_vec::<f32>().unwrap();
    let bv = b.to_vec::<f32>().unwrap();
    for (i, (x, y)) in av.iter().zip(&bv).enumerate() {
        assert_eq!(x.to_bits(), y.to_bits(), "{label}[{i}]: {x} != {y} (not bit-identical)");
    }
}

fn assert_close(a: &Tensor, b: &Tensor, atol: f32, rtol: f32, label: &str) {
    assert_eq!(a.dims(), b.dims(), "{label}: shape mismatch");
    let av = a.to_vec::<f32>().unwrap();
    let bv = b.to_vec::<f32>().unwrap();
    for (i, (&x, &y)) in av.iter().zip(&bv).enumerate() {
        assert!(
            (x - y).abs() <= atol + rtol * y.abs(),
            "{label}[{i}]: got {x}, want {y} (atol={atol}, rtol={rtol})"
        );
    }
}

fn tiny_cfg(w: usize, h: usize, nc: usize, ctx_len: usize) -> OmniModelConfig {
    OmniModelConfig::new(
        OmniScale::TinyTest,
        [w, h],
        nc,
        ctx_len,
        WorldActionConfig::Discrete { num_actions: 5 },
    )
}

#[test]
fn config_validation_scales_and_conversions() {
    for scale in OmniScale::ALL {
        let parsed = OmniScale::parse(scale.as_str()).unwrap();
        assert_eq!(parsed, scale);
        assert_eq!(OmniScale::from_api_scale(scale.to_api_scale()).unwrap(), scale);
        let cfg = OmniModelConfig::new(scale, [64, 64], 3, 4, WorldActionConfig::Discrete { num_actions: 6 })
            .with_class_names(vec!["paddle".into(), "ball".into(), "brick".into()]);
        cfg.validate().unwrap();
        cfg.to_world_model_config().validate().unwrap();
        let summary = cfg.to_api_summary(123_456);
        assert_eq!(summary.arch, scale.as_str());
        assert_eq!(summary.scale, scale.to_api_scale());
        assert_eq!(summary.image_size, [64, 64]);
        assert_eq!(summary.num_classes, 3);
        assert_eq!(summary.class_names.len(), 3);
        assert_eq!(summary.params, 123_456);
        assert!(summary.has_reward_done);
        assert!(summary.has_iou_head);
        assert!(summary.object_prior_enabled);
        assert!(summary.predictive_fusion_enabled);

        let json = serde_json::to_string(&cfg).unwrap();
        let back: OmniModelConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(back, cfg);
    }
    assert!(OmniScale::parse("folo-omni-xxl").is_err());
    assert!(OmniScale::from_api_scale(folo_api::OmniScale::Unknown).is_err());

    // Valid latent config (64x64 pixels -> 16x16 latents with ds=4, 4 latent channels).
    let latent_cfg = tiny_cfg(64, 64, 2, 2).with_latent(4, 4);
    latent_cfg.validate().unwrap();
    latent_cfg.to_world_model_config().validate().unwrap();
    assert_eq!(latent_cfg.operating_size(), [16, 16]);
    assert_eq!(latent_cfg.detection_strides(), [32, 64, 128]);

    // Invalid configs must be rejected.
    let mut bad = tiny_cfg(64, 64, 0, 2);
    assert!(bad.validate().is_err());

    bad = tiny_cfg(64, 64, 3, 2).with_class_names(vec!["only_one".into()]);
    assert!(bad.validate().is_err());

    bad = tiny_cfg(64, 64, 2, 0);
    assert!(bad.validate().is_err());

    bad = tiny_cfg(64, 64, 2, 2).with_reg_max(1);
    assert!(bad.validate().is_err());

    bad = tiny_cfg(24, 32, 2, 2);
    assert!(bad.validate().is_err());

    bad = tiny_cfg(48, 32, 2, 2);
    assert!(bad.validate().is_err());

    bad = tiny_cfg(64, 64, 2, 2).with_max_context_noise(1.5);
    assert!(bad.validate().is_err());

    bad = tiny_cfg(64, 64, 2, 2).with_max_context_noise(f32::NAN);
    assert!(bad.validate().is_err());

    bad = tiny_cfg(64, 64, 2, 2).with_max_grid_hw(4);
    assert!(bad.validate().is_err());

    bad = tiny_cfg(64, 64, 2, 2).with_memory_channels(3);
    assert!(bad.validate().is_err());

    bad = tiny_cfg(64, 64, 2, 2);
    bad.latent_channels = 4; // latent_space = false
    assert!(bad.validate().is_err());

    bad = tiny_cfg(64, 64, 2, 2);
    bad.latent_downsample = 4; // latent_space = false
    assert!(bad.validate().is_err());

    bad = tiny_cfg(48, 48, 2, 2).with_latent(4, 4); // 48 / 4 = 12 not divisible by 8
    assert!(bad.validate().is_err());
}

#[test]
fn all_four_scales_shapes_param_counts_and_rectangular_o2o() {
    let mut prev_params = 0u64;
    for scale in OmniScale::ALL {
        let cfg = OmniModelConfig::new(scale, [32, 32], 3, 2, WorldActionConfig::Discrete { num_actions: 4 });
        let model = FoloOmniModel::new(cfg, &mut Rng::seed(11)).unwrap();
        model.eval();
        let params = model.param_count();
        if scale == OmniScale::TinyTest {
            assert!(params < 2_000_000, "TinyTest should stay compact for CPU CI, got {params}");
        }
        assert!(params > prev_params, "scale {scale} params ({params}) should exceed {prev_params}");
        prev_params = params;

        let _g = no_grad();
        let x = Tensor::randn([1, 3, 32, 32], 0.0, 0.5, &mut Rng::seed(21));
        let (head, neck, cls_maps) = model.forward_vision(&x).unwrap();
        let spec = scale.spec();
        assert_eq!(neck.n3.dims(), [1, spec.neck[0], 4, 4]);
        assert_eq!(neck.n4.dims(), [1, spec.neck[1], 2, 2]);
        assert_eq!(neck.n5.dims(), [1, spec.neck[2], 1, 1]);
        assert_eq!(cls_maps[0].dims(), [1, 3, 4, 4]);
        assert_eq!(cls_maps[1].dims(), [1, 3, 2, 2]);
        assert_eq!(cls_maps[2].dims(), [1, 3, 1, 1]);
        assert_eq!(head.num_anchors(), 4 * 4 + 2 * 2 + 1);
        assert_eq!(head.box_raw.dims(), [1, 64, 21]);
        assert_eq!(head.cls_raw.dims(), [1, 3, 21]);
        assert_eq!(head.iou_raw.as_ref().unwrap().dims(), [1, 1, 21]);

        let ctx = Tensor::randn([1, 6, 32, 32], 0.0, 0.5, &mut Rng::seed(22));
        let t = Tensor::from_slice(&[0.5f32], [1]).unwrap();
        let tau = Tensor::from_slice(&[0.1f32], [1]).unwrap();
        let act = Tensor::from_slice(&[2u32], [1]).unwrap();
        let pctx = model.extract_perception_context(&ctx).unwrap();
        let vout = model.predict_velocity_omni(&x, &ctx, &t, &tau, &act, None, Some(&pctx), true).unwrap();
        assert_eq!(vout.velocity.dims(), [1, 3, 32, 32]);
        assert_eq!(vout.reward.as_ref().unwrap().dims(), [1, 1]);
        assert_eq!(vout.done_logits.as_ref().unwrap().dims(), [1, 2]);
        let fp = vout.future_pyramid.as_ref().unwrap();
        assert_eq!(fp.f3.dims(), neck.n3.dims());
        assert_eq!(fp.f4.dims(), neck.n4.dims());
        assert_eq!(fp.f5.dims(), neck.n5.dims());
        let fhead = model.decode_future_head(fp, [32, 32]).unwrap();
        assert_eq!(fhead.box_raw.dims(), head.box_raw.dims());
        assert_eq!(fhead.cls_raw.dims(), head.cls_raw.dims());
    }

    // Rectangular 96x64 (W=96, H=64) with O2O PeakSuppress head enabled.
    let rect_cfg = tiny_cfg(96, 64, 4, 2).with_o2o_head(true);
    let model = FoloOmniModel::new(rect_cfg, &mut Rng::seed(7)).unwrap();
    let x_rect = Tensor::randn([2, 3, 64, 96], 0.0, 0.5, &mut Rng::seed(8));
    // Training mode produces O2m + o2o pair.
    let (h_train, _, _) = model.forward_vision(&x_rect).unwrap();
    let expected_a = 8 * 12 + 4 * 6 + 2 * 3;
    assert_eq!(h_train.mode, HeadMode::O2m);
    assert_eq!(h_train.num_anchors(), expected_a);
    let (ob, oc) = h_train.o2o.as_ref().expect("training mode should emit o2o outputs");
    assert_eq!(ob.dims(), [2, 64, expected_a]);
    assert_eq!(oc.dims(), [2, 4, expected_a]);

    // Eval mode runs PeakSuppress O2O and detect_image works on rectangular RGB Image.
    model.eval();
    let _g = no_grad();
    let (h_eval, _, _) = model.forward_vision(&x_rect).unwrap();
    assert_eq!(h_eval.mode, HeadMode::O2o);
    assert!(h_eval.o2o.is_none());

    let img = Image { width: 96, height: 64, data: vec![128u8; 96 * 64 * 3] };
    let dets = model.detect_image(&img, &NmsConfig::default(), 0.25).unwrap();
    assert!(dets.len() <= expected_a);
}

#[test]
fn zero_init_invariants() {
    let mut rng = Rng::seed(101);
    let cfg = tiny_cfg(32, 32, 3, 2);
    let model = FoloOmniModel::new(cfg, &mut rng).unwrap();
    model.eval();
    let _g = no_grad();

    let x = Tensor::randn([2, 3, 32, 32], 0.0, 0.6, &mut rng);
    let (h0, n0, c0) = model.forward_vision(&x).unwrap();

    // (a) PredictiveFusionGate zero-init: forward_vision_with_prior == forward_vision bit-identically.
    let spec = OmniScale::TinyTest.spec();
    let rand_prior = FuturePyramid {
        f3: Tensor::randn([2, spec.neck[0], 4, 4], 0.0, 2.0, &mut rng),
        f4: Tensor::randn([2, spec.neck[1], 2, 2], 0.0, 2.0, &mut rng),
        f5: Tensor::randn([2, spec.neck[2], 1, 1], 0.0, 2.0, &mut rng),
    };
    let (h1, n1, c1) = model.forward_vision_with_prior(&x, &rand_prior).unwrap();
    assert_bits_eq(&n1.n3, &n0.n3, "zero-init fused n3");
    assert_bits_eq(&n1.n4, &n0.n4, "zero-init fused n4");
    assert_bits_eq(&n1.n5, &n0.n5, "zero-init fused n5");
    assert_bits_eq(&h1.box_raw, &h0.box_raw, "zero-init box_raw");
    assert_bits_eq(&h1.cls_raw, &h0.cls_raw, "zero-init cls_raw");
    assert_bits_eq(h1.iou_raw.as_ref().unwrap(), h0.iou_raw.as_ref().unwrap(), "zero-init iou_raw");
    for l in 0..3 {
        assert_bits_eq(&c1[l], &c0[l], &format!("zero-init cls_map[{l}]"));
    }

    // (b) ObjectPriorInjector zero-init: both spatial_delta and cond_delta are exact 0.0.
    let ctx = Tensor::randn([2, 6, 32, 32], 0.0, 0.5, &mut rng);
    let pctx = model.extract_perception_context(&ctx).unwrap();
    let (sp_delta, cond_delta) = model.object_prior.as_ref().unwrap().forward(&pctx).unwrap();
    assert!(sp_delta.to_vec::<f32>().unwrap().iter().all(|&v| v == 0.0), "spatial_delta must be exact 0");
    assert!(cond_delta.to_vec::<f32>().unwrap().iter().all(|&v| v == 0.0), "cond_delta must be exact 0");

    // (c) Dynamics zero-init preserves exact x1_hat == (1 - tau) * c_last.
    let x_t = Tensor::randn([2, 3, 32, 32], 0.0, 0.5, &mut rng);
    let t = Tensor::from_slice(&[0.25f32, 0.75], [2]).unwrap();
    let tau = Tensor::from_slice(&[0.0f32, 0.3], [2]).unwrap();
    let act = Tensor::from_slice(&[1u32, 3], [2]).unwrap();
    let vout = model.predict_velocity_omni(&x_t, &ctx, &t, &tau, &act, None, Some(&pctx), false).unwrap();

    let c_last = ctx.narrow(1, 3, 3).unwrap();
    let expected_x1 = c_last.mul(&tau.reshape([2, 1, 1, 1]).unwrap().rsub_scalar(1.0).unwrap()).unwrap();
    let denom = t.reshape([2, 1, 1, 1]).unwrap().rsub_scalar(1.0).unwrap().maximum_scalar(0.05).unwrap();
    let expected_vel = expected_x1.sub(&x_t).unwrap().div(&denom).unwrap();
    assert_close(
        &vout.velocity,
        &expected_vel,
        1e-6,
        1e-6,
        "zero-init velocity == ((1-tau)*c_last - x_t)/max(1-t,0.05)",
    );
}

#[test]
fn grad_check_vision_and_bridges() {
    let opts = GradCheck { eps: 5e-3, atol: 3e-3, rtol: 3e-2, max_checks: 16, seed: 77 };

    // (a) OmniPerceptionEncoder + OmniNeck + OmniDetectHead finite-difference grad check.
    let mut rng = Rng::seed(301);
    let cfg = tiny_cfg(32, 32, 2, 1).with_reg_max(4);
    let model = FoloOmniModel::new(cfg.clone(), &mut rng).unwrap();
    let x = Tensor::rand_uniform([1, 3, 32, 32], -0.8, 0.8, &mut rng);
    let w_box = Tensor::randn([1, 16, 21], 0.0, 0.25, &mut rng);
    let w_cls = Tensor::randn([1, 2, 21], 0.0, 0.25, &mut rng);
    let w_iou = Tensor::randn([1, 1, 21], 0.0, 0.25, &mut rng);
    grad_check_with(
        |ins| {
            let (h, _, _) = model.forward_vision(&ins[0]).map_err(|e| folo_core::Error::InvalidArgument {
                op: "forward_vision",
                msg: e.to_string(),
            })?;
            let lb = h.box_raw.mul(&w_box)?.mean_all()?;
            let lc = h.cls_raw.mul(&w_cls)?.mean_all()?;
            let li = h.iou_raw.as_ref().unwrap().mul(&w_iou)?.mean_all()?;
            lb.add(&lc)?.add(&li)
        },
        &[x],
        &opts,
    )
    .unwrap();

    // (b) PredictiveFusionGate finite-difference grad check (gamma at 0 + non-zero gamma through prior & neck).
    let gate = model.predictive_gate.as_ref().unwrap();
    let spec = OmniScale::TinyTest.spec();
    let n3 = Tensor::rand_uniform([1, spec.neck[0], 4, 4], -0.8, 0.8, &mut rng);
    let n4 = Tensor::rand_uniform([1, spec.neck[1], 2, 2], -0.8, 0.8, &mut rng);
    let n5 = Tensor::rand_uniform([1, spec.neck[2], 1, 1], -0.8, 0.8, &mut rng);
    let f3 = Tensor::rand_uniform([1, spec.neck[0], 4, 4], -0.8, 0.8, &mut rng);
    let f4 = Tensor::rand_uniform([1, spec.neck[1], 2, 2], -0.8, 0.8, &mut rng);
    let f5 = Tensor::rand_uniform([1, spec.neck[2], 1, 1], -0.8, 0.8, &mut rng);
    let w3 = Tensor::randn([1, spec.neck[0], 4, 4], 0.0, 0.3, &mut rng);
    let w4 = Tensor::randn([1, spec.neck[1], 2, 2], 0.0, 0.3, &mut rng);
    let w5 = Tensor::randn([1, spec.neck[2], 1, 1], 0.0, 0.3, &mut rng);

    // At init (gamma == 0), gamma still gets exact non-zero gradients!
    {
        let neck = OmniNeckFeatures { n3: n3.clone(), n4: n4.clone(), n5: n5.clone() };
        let prior = FuturePyramid { f3: f3.clone(), f4: f4.clone(), f5: f5.clone() };
        let out = gate.forward(&neck, &prior).unwrap();
        let loss = out
            .n3
            .mul(&w3)
            .unwrap()
            .mean_all()
            .unwrap()
            .add(&out.n4.mul(&w4).unwrap().mean_all().unwrap())
            .unwrap()
            .add(&out.n5.mul(&w5).unwrap().mean_all().unwrap())
            .unwrap();
        let grads = loss.backward().unwrap();
        for g_param in [&gate.p3.gamma, &gate.p4.gamma, &gate.p5.gamma] {
            let g = grads.get(g_param).expect("gamma grad must exist at zero init");
            assert!(g.to_vec::<f32>().unwrap().iter().any(|&v| v.abs() > 1e-6));
        }
    }
    // Perturb gamma non-zero and run finite-difference grad check over (n3..n5, f3..f5, gamma).
    {
        let _g = no_grad();
        gate.p3.gamma.copy_from(&Tensor::randn(gate.p3.gamma.dims(), 0.0, 0.4, &mut rng)).unwrap();
        gate.p4.gamma.copy_from(&Tensor::randn(gate.p4.gamma.dims(), 0.0, 0.4, &mut rng)).unwrap();
        gate.p5.gamma.copy_from(&Tensor::randn(gate.p5.gamma.dims(), 0.0, 0.4, &mut rng)).unwrap();
    }
    grad_check_with(
        |ins| {
            let neck = OmniNeckFeatures { n3: ins[0].clone(), n4: ins[1].clone(), n5: ins[2].clone() };
            let prior = FuturePyramid { f3: ins[3].clone(), f4: ins[4].clone(), f5: ins[5].clone() };
            let out = gate.forward(&neck, &prior).map_err(|e| folo_core::Error::InvalidArgument {
                op: "predictive_gate",
                msg: e.to_string(),
            })?;
            out.n3
                .mul(&w3)?
                .mean_all()?
                .add(&out.n4.mul(&w4)?.mean_all()?)?
                .add(&out.n5.mul(&w5)?.mean_all()?)
        },
        &[n3.clone(), n4.clone(), n5.clone(), f3, f4, f5],
        &opts,
    )
    .unwrap();

    // (c) ObjectPriorInjector -> OmniDynamicsCore finite-difference grad check (n3, s3, delta_n3, scene_vec -> velocity).
    let dyn_model = FoloOmniModel::new(cfg, &mut Rng::seed(302)).unwrap();
    {
        // Perturb zero-init projections so gradients flow through both bridges & out_conv.
        let _g = no_grad();
        for (name, p) in dyn_model.named_parameters() {
            if name.contains("spatial_proj.")
                || name.contains("cond_fc2.")
                || name.contains("out_conv.")
                || name.contains("film.proj.")
            {
                p.copy_from(&Tensor::randn(p.dims(), 0.0, 0.2, &mut rng)).unwrap();
            }
        }
    }
    let x_t = Tensor::rand_uniform([1, 3, 32, 32], -0.5, 0.5, &mut rng);
    let ctx_f = Tensor::rand_uniform([1, 3, 32, 32], -0.5, 0.5, &mut rng);
    let t = Tensor::from_slice(&[0.3f32], [1]).unwrap();
    let tau = Tensor::from_slice(&[0.1f32], [1]).unwrap();
    let act = Tensor::from_slice(&[1u32], [1]).unwrap();
    let s3 = Tensor::rand_uniform([1, 2, 4, 4], 0.1, 0.9, &mut rng);
    let s4 = Tensor::rand_uniform([1, 2, 2, 2], 0.1, 0.9, &mut rng);
    let s5 = Tensor::rand_uniform([1, 2, 1, 1], 0.1, 0.9, &mut rng);
    let delta_n3 = Tensor::rand_uniform([1, spec.neck[0], 4, 4], -0.5, 0.5, &mut rng);
    let scene_vec = Tensor::rand_uniform([1, 2 * spec.encoder[5]], -0.5, 0.5, &mut rng);
    let w_vel = Tensor::randn([1, 3, 32, 32], 0.0, 0.25, &mut rng);

    grad_check_with(
        |ins| {
            let pctx = OmniPerceptionContext {
                n3: ins[0].clone(),
                n4: n4.clone(),
                n5: n5.clone(),
                s3: ins[1].clone(),
                s4: s4.clone(),
                s5: s5.clone(),
                delta_n3: ins[2].clone(),
                scene_vec: ins[3].clone(),
            };
            let vout = dyn_model
                .predict_velocity_omni(&x_t, &ctx_f, &t, &tau, &act, None, Some(&pctx), false)
                .map_err(|e| folo_core::Error::InvalidArgument {
                    op: "predict_velocity_omni",
                    msg: e.to_string(),
                })?;
            vout.velocity.mul(&w_vel)?.mean_all()
        },
        &[n3, s3, delta_n3, scene_vec],
        &opts,
    )
    .unwrap();

    // (d) FuturePyramidAdapter finite-difference grad check (d3, cond -> f3, f4, f5).
    let d3 = Tensor::rand_uniform([1, spec.dynamics[3], 4, 4], -0.8, 0.8, &mut rng);
    let cond = Tensor::rand_uniform([1, spec.cond_dim], -0.8, 0.8, &mut rng);
    grad_check_with(
        |ins| {
            let fp = dyn_model.future_adapter.forward(&ins[0], &ins[1]).map_err(|e| {
                folo_core::Error::InvalidArgument { op: "future_adapter", msg: e.to_string() }
            })?;
            fp.f3.mul(&w3)?.mean_all()?.add(&fp.f4.mul(&w4)?.mean_all()?)?.add(&fp.f5.mul(&w5)?.mean_all()?)
        },
        &[d3, cond],
        &opts,
    )
    .unwrap();
}

#[test]
fn grad_checkpoint_forward_and_backward_parity() {
    let mut rng = Rng::seed(404);
    let cfg = tiny_cfg(32, 32, 2, 2).with_memory_channels(8);
    let m_plain = FoloOmniModel::new(cfg.clone(), &mut Rng::seed(405)).unwrap();
    {
        let _g = no_grad();
        for (name, p) in m_plain.named_parameters() {
            if name.contains("spatial_proj.")
                || name.contains("cond_fc2.")
                || name.contains("out_conv.")
                || name.contains("film.proj.")
                || name.contains("fuse_out.")
            {
                p.copy_from(&Tensor::randn(p.dims(), 0.0, 0.15, &mut rng)).unwrap();
            }
        }
    }
    let mut m_ckpt = m_plain.clone_weights().unwrap();
    m_ckpt.set_grad_checkpoint(true);

    let x_t = Tensor::randn([2, 3, 32, 32], 0.0, 0.5, &mut rng);
    let ctx = Tensor::randn([2, 6, 32, 32], 0.0, 0.5, &mut rng);
    let t = Tensor::from_slice(&[0.2f32, 0.7], [2]).unwrap();
    let tau = Tensor::from_slice(&[0.05f32, 0.15], [2]).unwrap();
    let act = Tensor::from_slice(&[1u32, 3], [2]).unwrap();

    let run = |m: &FoloOmniModel| {
        let out = m.predict_velocity_omni(&x_t, &ctx, &t, &tau, &act, None, None, true).unwrap();
        let fp = out.future_pyramid.as_ref().unwrap();
        let loss = out
            .velocity
            .square()
            .unwrap()
            .mean_all()
            .unwrap()
            .add(&out.reward.as_ref().unwrap().square().unwrap().mean_all().unwrap())
            .unwrap()
            .add(&out.done_logits.as_ref().unwrap().square().unwrap().mean_all().unwrap())
            .unwrap()
            .add(&fp.f3.square().unwrap().mean_all().unwrap())
            .unwrap()
            .add(&fp.f4.square().unwrap().mean_all().unwrap())
            .unwrap()
            .add(&fp.f5.square().unwrap().mean_all().unwrap())
            .unwrap();
        let grads = loss.backward().unwrap();
        (out, grads)
    };

    let (o_plain, g_plain) = run(&m_plain);
    let (o_ckpt, g_ckpt) = run(&m_ckpt);

    assert_close(&o_ckpt.velocity, &o_plain.velocity, 1e-5, 1e-5, "ckpt velocity");
    assert_close(
        o_ckpt.reward.as_ref().unwrap(),
        o_plain.reward.as_ref().unwrap(),
        1e-5,
        1e-5,
        "ckpt reward",
    );
    assert_close(
        o_ckpt.memory_out.as_ref().unwrap(),
        o_plain.memory_out.as_ref().unwrap(),
        1e-5,
        1e-5,
        "ckpt memory_out",
    );
    assert_close(
        &o_ckpt.future_pyramid.as_ref().unwrap().f3,
        &o_plain.future_pyramid.as_ref().unwrap().f3,
        1e-5,
        1e-5,
        "ckpt f3",
    );
    for ((name, pp), (_, pc)) in m_plain.named_parameters().into_iter().zip(m_ckpt.named_parameters()) {
        match (g_plain.get(&pp), g_ckpt.get(&pc)) {
            (Some(gp), Some(gc)) => assert_close(gc, gp, 1e-4, 1e-4, &format!("ckpt grad {name}")),
            (None, None) => {}
            (a, b) => panic!("grad presence mismatch on {name}: plain={}, ckpt={}", a.is_some(), b.is_some()),
        }
    }
}

#[test]
fn world_model_trait_rollout_engine_and_latent_omni() {
    let mut rng = Rng::seed(505);

    // 1. Discrete stateless RolloutEngine + O(1) counterfactual snapshot/restore determinism.
    let cfg = tiny_cfg(32, 32, 2, 2);
    let model = FoloOmniModel::new(cfg, &mut Rng::seed(506)).unwrap();
    {
        let _g = no_grad();
        for (name, p) in model.named_parameters() {
            if name.contains("out_conv.") || name.contains("film.proj.") {
                p.copy_from(&Tensor::randn(p.dims(), 0.0, 0.15, &mut rng)).unwrap();
            }
        }
    }
    assert!(model.supports_action_history());
    assert!(model.memory_shape(1, [32, 32]).is_none());

    let mut engine = RolloutEngine::new(model, SampleConfig::new(OdeSolver::Euler, 2), 99).unwrap();
    let init_ctx = Tensor::randn([1, 6, 32, 32], 0.0, 0.5, &mut rng);
    engine.reset_tensor(init_ctx, Some(99)).unwrap();
    let _ = engine.step(&Action::Discrete(1)).unwrap();

    let snap = engine.state().clone();
    let s_a1 = engine.step(&Action::Discrete(2)).unwrap();
    let r_a1 = s_a1.reward().unwrap().unwrap();
    assert!(r_a1.is_finite());
    assert!(s_a1.done_prob().unwrap().unwrap().is_finite());

    engine.restore_state(snap.clone()).unwrap();
    let s_a2 = engine.step(&Action::Discrete(2)).unwrap();
    assert_bits_eq(&s_a1.frame, &s_a2.frame, "counterfactual restore determinism");

    engine.restore_state(snap).unwrap();
    let s_b = engine.step(&Action::Discrete(4)).unwrap();
    let diff: f32 =
        s_a1.frame.sub(&s_b.frame).unwrap().abs().unwrap().mean_all().unwrap().to_vec::<f32>().unwrap()[0];
    assert!(diff > 1e-6, "distinct counterfactual action should diverge, got diff={diff}");

    // 2. Continuous actions + SpatialMemoryCell recurrent state.
    let mem_cfg =
        OmniModelConfig::new(OmniScale::TinyTest, [32, 32], 2, 2, WorldActionConfig::Continuous { dim: 3 })
            .with_memory_channels(8);
    let mem_model = FoloOmniModel::new(mem_cfg, &mut Rng::seed(507)).unwrap();
    assert_eq!(mem_model.memory_shape(2, [32, 32]), Some([2, 8, 4, 4]));
    let mut mem_eng = RolloutEngine::new(mem_model, SampleConfig::new(OdeSolver::Euler, 1), 7).unwrap();
    mem_eng.reset_tensor(Tensor::randn([1, 6, 32, 32], 0.0, 0.5, &mut rng), Some(7)).unwrap();
    let step1 = mem_eng.step(&Action::Continuous(vec![0.5, -0.25, 0.1])).unwrap();
    let step2 = mem_eng.step(&Action::Continuous(vec![-0.2, 0.8, 0.0])).unwrap();
    assert_eq!(step1.frame.dims(), [1, 3, 32, 32]);
    assert_eq!(step2.frame.dims(), [1, 3, 32, 32]);
    assert!(mem_eng.state().memory.is_some());

    // 3. LatentOmniModel pairing latent FoloOmniModel with WorldVae.
    let vae_cfg = WorldVaeConfig::new(4, 4).with_base_channels(16).with_groups(8);
    let vae = WorldVae::new(vae_cfg, &mut Rng::seed(508)).unwrap();
    let lat_cfg = tiny_cfg(64, 64, 2, 2).with_latent(4, 4);
    let lat_omni = FoloOmniModel::new(lat_cfg, &mut Rng::seed(509)).unwrap();
    let latent = LatentOmniModel::new(lat_omni, vae).unwrap();
    let img = Image { width: 64, height: 64, data: vec![96u8; 64 * 64 * 3] };
    let dets = latent.detect_image(&img, &NmsConfig::default(), 0.25).unwrap();
    assert!(dets.len() <= 64);

    let mut lat_eng = RolloutEngine::new(latent, SampleConfig::new(OdeSolver::Euler, 1), 13).unwrap();
    lat_eng.reset_frames(&[img.clone(), img], Some(13)).unwrap();
    let ls = lat_eng.step(&Action::Discrete(0)).unwrap();
    assert_eq!(ls.frame.dims(), [1, 3, 64, 64]);
    let decoded_img = ls.frame_image().unwrap();
    assert_eq!((decoded_img.width, decoded_img.height), (64, 64));

    // Reject non-latent or mismatched WorldVae pairings.
    let px_omni = FoloOmniModel::new(tiny_cfg(64, 64, 2, 2), &mut Rng::seed(510)).unwrap();
    let vae2 =
        WorldVae::new(WorldVaeConfig::new(4, 4).with_base_channels(16).with_groups(8), &mut Rng::seed(511))
            .unwrap();
    assert!(LatentOmniModel::new(px_omni, vae2).is_err());

    let wrong_ch = FoloOmniModel::new(tiny_cfg(64, 64, 2, 2).with_latent(8, 4), &mut Rng::seed(512)).unwrap();
    let vae3 =
        WorldVae::new(WorldVaeConfig::new(4, 4).with_base_channels(16).with_groups(8), &mut Rng::seed(513))
            .unwrap();
    assert!(LatentOmniModel::new(wrong_ch, vae3).is_err());
}

#[test]
fn io_round_trip_bytes_disk_f16_and_validation() {
    let mut rng = Rng::seed(601);
    let cfg = tiny_cfg(32, 32, 3, 2)
        .with_class_names(vec!["a".into(), "b".into(), "c".into()])
        .with_memory_channels(8)
        .with_o2o_head(true);
    let model = FoloOmniModel::new(cfg.clone(), &mut Rng::seed(602)).unwrap();
    model.eval();
    let space =
        ActionSpace::Discrete { names: vec!["u".into(), "d".into(), "l".into(), "r".into(), "noop".into()] };
    let meta = OmniWeightsMeta::new(cfg.clone(), OdeSolver::Midpoint, 2, Some(space.clone())).unwrap();

    // 1. In-memory bytes round-trip (wasm32-safe path).
    let bytes = write_omni_weights_to_bytes(&model, &meta, Some(serde_json::json!({"map50": 0.91}))).unwrap();
    let (loaded, loaded_meta) = load_omni_weights_from_bytes(bytes).unwrap();
    assert_eq!(loaded_meta, meta);
    assert!(!loaded.is_training());

    let _g = no_grad();
    let x = Tensor::randn([1, 3, 32, 32], 0.0, 0.5, &mut rng);
    let ctx = Tensor::randn([1, 6, 32, 32], 0.0, 0.5, &mut rng);
    let t = Tensor::from_slice(&[0.4f32], [1]).unwrap();
    let tau = Tensor::from_slice(&[0.1f32], [1]).unwrap();
    let act = Tensor::from_slice(&[2u32], [1]).unwrap();

    let (h0, _, _) = model.forward_vision(&x).unwrap();
    let (h1, _, _) = loaded.forward_vision(&x).unwrap();
    assert_bits_eq(&h1.box_raw, &h0.box_raw, "bytes round-trip box_raw");
    assert_bits_eq(&h1.cls_raw, &h0.cls_raw, "bytes round-trip cls_raw");

    let v0 = model.predict_velocity_omni(&x, &ctx, &t, &tau, &act, None, None, true).unwrap();
    let v1 = loaded.predict_velocity_omni(&x, &ctx, &t, &tau, &act, None, None, true).unwrap();
    assert_bits_eq(&v1.velocity, &v0.velocity, "bytes round-trip velocity");
    assert_bits_eq(
        &v1.future_pyramid.as_ref().unwrap().f3,
        &v0.future_pyramid.as_ref().unwrap().f3,
        "bytes round-trip f3",
    );

    // 2. Native save, inspect, load, and F16 export using TestDir.
    let dir = TestDir::new("omni-io");
    let f32_path = dir.path().join("model.folo");
    save_omni_weights(&f32_path, &model, &meta, None).unwrap();
    let inspected = inspect_omni_meta(&f32_path).unwrap();
    assert_eq!(inspected, meta);
    let opened_file = FoloFile::open(&f32_path).unwrap();
    assert_eq!(opened_file.task(), omni_task_kind());
    assert_eq!(opened_file.task().as_str(), OMNI_TASK);
    assert_eq!(opened_file.as_custom_metadata().unwrap().dtype, FloatDType::F32);

    let (disk_model, disk_meta) = load_omni_weights(&f32_path).unwrap();
    assert_eq!(disk_meta, meta);
    let (hd, _, _) = disk_model.forward_vision(&x).unwrap();
    assert_bits_eq(&hd.cls_raw, &h0.cls_raw, "disk round-trip cls_raw");

    let f16_path = dir.path().join("model_f16.folo");
    export_omni_f16(&f16_path, &model, &meta, None).unwrap();
    let f16_file = FoloFile::open(&f16_path).unwrap();
    assert_eq!(f16_file.task(), omni_task_kind());
    assert_eq!(f16_file.as_custom_metadata().unwrap().dtype, FloatDType::F16);
    let (f16_model, _) = load_omni_weights(&f16_path).unwrap();
    assert_eq!(f16_model.weight_dtype(), DType::F32); // load_for_inference casts F16 file into F32 CPU model
    let (hf16, _, _) = f16_model.forward_vision(&x).unwrap();
    assert_close(&hf16.cls_raw, &h0.cls_raw, 5e-2, 5e-2, "f16 export cls_raw parity");

    // 3. Malformed metadata & wrong-task rejection.
    let mut bad_meta = meta.clone();
    bad_meta.family = "folo-world".into();
    assert!(bad_meta.validate().is_err());

    let mut bad_spec = meta.clone();
    bad_spec.spec = OMNI_FORMAT_SPEC + 99;
    assert!(bad_spec.validate().is_err());

    let mut bad_steps = meta.clone();
    bad_steps.default_denoise_steps = 0;
    assert!(bad_steps.validate().is_err());

    let bad_space = ActionSpace::Discrete { names: vec!["a".into(), "b".into()] };
    assert!(OmniWeightsMeta::new(cfg.clone(), OdeSolver::Euler, 2, Some(bad_space)).is_err());

    let other_cfg = tiny_cfg(32, 32, 4, 2);
    let other_meta = OmniWeightsMeta::new(other_cfg, OdeSolver::Euler, 2, Some(space)).unwrap();
    assert_eq!(other_meta.family, OMNI_FAMILY);
    assert!(write_omni_weights_to_bytes(&model, &other_meta, None).is_err());

    // Reject a `folo.task = "world"` file passed to `load_omni_weights_from_bytes`.
    let wcfg = WorldModelConfig::new(
        WorldScale::TinyTest,
        [32, 32],
        2,
        WorldActionConfig::Discrete { num_actions: 5 },
    );
    let wmodel = FlowWorldModel::new(wcfg.clone(), &mut Rng::seed(603)).unwrap();
    let wmeta = WorldWeightsMeta::new(wcfg, OdeSolver::Euler, 2, None).unwrap();
    let wbytes = write_world_weights_to_bytes(&wmodel, &wmeta, None).unwrap();
    assert!(load_omni_weights_from_bytes(wbytes).is_err());
}
