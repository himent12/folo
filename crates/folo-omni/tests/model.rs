//! Core integration tests for `folo-omni`: config validation, scales, rectangular shapes,
//! zero-init invariants, finite-difference gradient checks, activation checkpointing,
//! `WorldModel` / `RolloutEngine` / `LatentOmniModel` integration, and `.folo` container IO.

mod common;

use common::{
    assert_bits_eq, assert_close, assert_grads_close, clone_eval_on, disc_space, gpu, gpu_plan_lock,
    make_future_pyramid, make_test_image, map_err, perturb_zero_inits, sq_mean_sum, tiny_cfg, to_cpu_f32,
};
use folo_core::rng::Rng;
use folo_core::testing::{GradCheck, grad_check_with};
use folo_core::{DType, Tensor, autocast, no_grad};
use folo_data::Image;
use folo_data::world::{Action, ActionSpace};
use folo_nn::io::{CustomMetadata, FileKind, FileMetadata, FloatDType, FoloFile, write_weights_any};
use folo_nn::{Module, TensorKind};
use folo_test_support::TestDir;
use folo_vision::model::HeadMode;
use folo_vision::nms::NmsConfig;
use folo_world::{
    FlowWorldModel, OdeSolver, RolloutEngine, SampleConfig, WorldActionConfig, WorldModel, WorldModelConfig,
    WorldScale, WorldVae, WorldVaeConfig, WorldWeightsMeta, write_world_weights_to_bytes,
};

use folo_omni::config::{MAX_ACTION_SIZE, MAX_CONTEXT_LEN, MAX_GRID_HW, MAX_NUM_CLASSES, MAX_REG_MAX};
use folo_omni::{
    FoloOmniModel, FuturePyramid, LatentOmniModel, OMNI_FAMILY, OMNI_FORMAT_SPEC, OMNI_TASK, OmniModelConfig,
    OmniNeckFeatures, OmniPerceptionContext, OmniReflexRunner, OmniScale, OmniWeightsMeta,
    PredictiveFusionGate, TemporalDetectEngine, export_omni_f16, inspect_omni_meta, load_omni_weights,
    load_omni_weights_from_bytes, omni_task_kind, save_omni_weights, write_omni_weights_to_bytes,
};

#[test]
fn config_validation_scales_and_conversions() {
    for scale in OmniScale::ALL {
        assert_eq!(OmniScale::parse(scale.as_str()).unwrap(), scale);
        assert_eq!(OmniScale::from_api_scale(scale.to_api_scale()).unwrap(), scale);
        let cfg = OmniModelConfig::new(scale, [64, 64], 3, 4, WorldActionConfig::Discrete { num_actions: 6 })
            .with_class_names(vec!["paddle".into(), "ball".into(), "brick".into()]);
        cfg.validate().unwrap();
        cfg.to_world_model_config().validate().unwrap();
        let summary = cfg.to_api_summary(123_456);
        assert_eq!(
            (summary.arch.as_str(), summary.scale, summary.image_size, summary.num_classes),
            (scale.as_str(), scale.to_api_scale(), [64, 64], 3)
        );
        assert_eq!((summary.class_names.len(), summary.params), (3, 123_456));
        assert!(
            summary.has_reward_done
                && summary.has_iou_head
                && summary.object_prior_enabled
                && summary.predictive_fusion_enabled
        );
        assert_eq!(
            serde_json::from_str::<OmniModelConfig>(&serde_json::to_string(&cfg).unwrap()).unwrap(),
            cfg
        );
    }
    assert!(OmniScale::parse("folo-omni-xxl").is_err());
    assert!(OmniScale::from_api_scale(folo_api::OmniScale::Unknown).is_err());

    let latent_cfg = tiny_cfg(128, 256, 2, 2).with_latent(4, 4);
    latent_cfg.validate().unwrap();
    latent_cfg.to_world_model_config().validate().unwrap();
    assert_eq!((latent_cfg.operating_size(), latent_cfg.detection_strides()), ([32, 64], [32, 64, 128]));

    let mut bad_ch = tiny_cfg(64, 64, 2, 2);
    bad_ch.latent_channels = 4;
    let mut bad_ds = tiny_cfg(64, 64, 2, 2);
    bad_ds.latent_downsample = 4;
    let invalid = [
        tiny_cfg(64, 64, 0, 2),
        tiny_cfg(64, 64, MAX_NUM_CLASSES + 1, 2),
        tiny_cfg(64, 64, 3, 2).with_class_names(vec!["only_one".into()]),
        tiny_cfg(64, 64, 2, 0),
        tiny_cfg(64, 64, 2, MAX_CONTEXT_LEN + 1),
        tiny_cfg(64, 64, 2, 2).with_reg_max(1),
        tiny_cfg(64, 64, 2, 2).with_reg_max(MAX_REG_MAX + 1),
        tiny_cfg(24, 32, 2, 2),
        tiny_cfg(48, 32, 2, 2),
        tiny_cfg(64, 64, 2, 2).with_max_context_noise(1.5),
        tiny_cfg(64, 64, 2, 2).with_max_context_noise(f32::NAN),
        tiny_cfg(64, 64, 2, 2).with_max_grid_hw(4),
        tiny_cfg(64, 64, 2, 2).with_max_grid_hw(MAX_GRID_HW + 1),
        tiny_cfg(64, 64, 2, 2).with_memory_channels(3),
        OmniModelConfig::new(
            OmniScale::TinyTest,
            [64, 64],
            2,
            2,
            WorldActionConfig::Discrete { num_actions: MAX_ACTION_SIZE + 1 },
        ),
        bad_ch,
        bad_ds,
        tiny_cfg(64, 64, 2, 2).with_latent(4, 4),
        tiny_cfg(192, 128, 2, 2).with_latent(4, 4),
    ];
    for (i, cfg) in invalid.iter().enumerate() {
        assert!(cfg.validate().is_err(), "invalid config case #{i} should fail");
    }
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
            assert!(params < 2_000_000, "TinyTest params too high: {params}");
        }
        assert!(params > prev_params, "{scale} params ({params}) <= {prev_params}");
        prev_params = params;

        let _g = no_grad();
        let x = Tensor::randn([1, 3, 32, 32], 0.0, 0.5, &mut Rng::seed(21));
        let (head, neck, cls_maps) = model.forward_vision(&x).unwrap();
        let spec = scale.spec();
        assert_eq!(
            (neck.n3.dims(), neck.n4.dims(), neck.n5.dims()),
            (
                [1, spec.neck[0], 4, 4].as_slice(),
                [1, spec.neck[1], 2, 2].as_slice(),
                [1, spec.neck[2], 1, 1].as_slice()
            )
        );
        assert_eq!(
            (cls_maps[0].dims(), cls_maps[1].dims(), cls_maps[2].dims()),
            ([1, 3, 4, 4].as_slice(), [1, 3, 2, 2].as_slice(), [1, 3, 1, 1].as_slice())
        );
        assert_eq!(
            (
                head.num_anchors(),
                head.box_raw.dims(),
                head.cls_raw.dims(),
                head.iou_raw.as_ref().unwrap().dims()
            ),
            (21, [1, 64, 21].as_slice(), [1, 3, 21].as_slice(), [1, 1, 21].as_slice())
        );

        let ctx = Tensor::randn([1, 6, 32, 32], 0.0, 0.5, &mut Rng::seed(22));
        let (t, tau, act) = (
            Tensor::from_slice(&[0.5f32], [1]).unwrap(),
            Tensor::from_slice(&[0.1f32], [1]).unwrap(),
            Tensor::from_slice(&[2u32], [1]).unwrap(),
        );
        let pctx = model.extract_perception_context(&ctx).unwrap();
        let vout = model.predict_velocity_omni(&x, &ctx, &t, &tau, &act, None, Some(&pctx), true).unwrap();
        assert_eq!(
            (
                vout.velocity.dims(),
                vout.reward.as_ref().unwrap().dims(),
                vout.done_logits.as_ref().unwrap().dims()
            ),
            ([1, 3, 32, 32].as_slice(), [1, 1].as_slice(), [1, 2].as_slice())
        );
        let fp = vout.future_pyramid.as_ref().unwrap();
        assert_eq!(
            (fp.f3.dims(), fp.f4.dims(), fp.f5.dims()),
            (neck.n3.dims(), neck.n4.dims(), neck.n5.dims())
        );
        let fhead = model.decode_future_head(fp, [32, 32]).unwrap();
        assert_eq!((fhead.box_raw.dims(), fhead.cls_raw.dims()), (head.box_raw.dims(), head.cls_raw.dims()));
    }

    let model = FoloOmniModel::new(tiny_cfg(96, 64, 4, 2).with_o2o_head(true), &mut Rng::seed(7)).unwrap();
    let x_rect = Tensor::randn([2, 3, 64, 96], 0.0, 0.5, &mut Rng::seed(8));
    let expected_a = 8 * 12 + 4 * 6 + 2 * 3;
    let (h_train, _, _) = model.forward_vision(&x_rect).unwrap();
    assert_eq!((h_train.mode, h_train.num_anchors()), (HeadMode::O2m, expected_a));
    let (ob, oc) = h_train.o2o.as_ref().unwrap();
    assert_eq!((ob.dims(), oc.dims()), ([2, 64, expected_a].as_slice(), [2, 4, expected_a].as_slice()));

    model.eval();
    let _g = no_grad();
    let (h_eval, _, _) = model.forward_vision(&x_rect).unwrap();
    assert_eq!(h_eval.mode, HeadMode::O2o);
    assert!(h_eval.o2o.is_none());
    let img = Image { width: 96, height: 64, data: vec![128u8; 96 * 64 * 3] };
    assert!(model.detect_image(&img, &NmsConfig::default(), 0.25).unwrap().len() <= expected_a);
}

#[test]
fn zero_init_invariants() {
    let mut rng = Rng::seed(101);
    let model = FoloOmniModel::new(tiny_cfg(32, 32, 3, 2), &mut rng).unwrap();
    model.eval();
    let _g = no_grad();

    let x = Tensor::randn([2, 3, 32, 32], 0.0, 0.6, &mut rng);
    let (h0, n0, c0) = model.forward_vision(&x).unwrap();
    let rand_prior = make_future_pyramid(2, 32, 32, 2.0, &mut rng);
    let (h1, n1, c1) = model.forward_vision_with_prior(&x, &rand_prior).unwrap();
    for (a, b, lbl) in [
        (&n1.n3, &n0.n3, "n3"),
        (&n1.n4, &n0.n4, "n4"),
        (&n1.n5, &n0.n5, "n5"),
        (&h1.box_raw, &h0.box_raw, "box"),
        (&h1.cls_raw, &h0.cls_raw, "cls"),
        (h1.iou_raw.as_ref().unwrap(), h0.iou_raw.as_ref().unwrap(), "iou"),
        (&c1[0], &c0[0], "c0"),
        (&c1[1], &c0[1], "c1"),
        (&c1[2], &c0[2], "c2"),
    ] {
        assert_bits_eq(a, b, lbl);
    }

    let ctx = Tensor::randn([2, 6, 32, 32], 0.0, 0.5, &mut rng);
    let pctx = model.extract_perception_context(&ctx).unwrap();
    let (sp_delta, cond_delta) = model.object_prior.as_ref().unwrap().forward(&pctx).unwrap();
    assert!(to_cpu_f32(&sp_delta).iter().all(|&v| v == 0.0));
    assert!(to_cpu_f32(&cond_delta).iter().all(|&v| v == 0.0));

    let x_t = Tensor::randn([2, 3, 32, 32], 0.0, 0.5, &mut rng);
    let t = Tensor::from_slice(&[0.25f32, 0.75], [2]).unwrap();
    let tau = Tensor::from_slice(&[0.0f32, 0.3], [2]).unwrap();
    let act = Tensor::from_slice(&[1u32, 3], [2]).unwrap();
    let vout = model.predict_velocity_omni(&x_t, &ctx, &t, &tau, &act, None, Some(&pctx), false).unwrap();
    let expected_x1 = ctx
        .narrow(1, 3, 3)
        .unwrap()
        .mul(&tau.reshape([2, 1, 1, 1]).unwrap().rsub_scalar(1.0).unwrap())
        .unwrap();
    let denom = t.reshape([2, 1, 1, 1]).unwrap().rsub_scalar(1.0).unwrap().maximum_scalar(0.05).unwrap();
    assert_close(
        &vout.velocity,
        &expected_x1.sub(&x_t).unwrap().div(&denom).unwrap(),
        1e-6,
        1e-6,
        "zero-init vel",
    );
}

#[test]
fn grad_check_vision_and_bridges() {
    let opts = GradCheck { eps: 5e-3, atol: 3e-3, rtol: 3e-2, max_checks: 16, seed: 77 };
    let mut rng = Rng::seed(301);
    let cfg = tiny_cfg(32, 32, 2, 1).with_reg_max(4);
    let model = FoloOmniModel::new(cfg.clone(), &mut rng).unwrap();
    let x = Tensor::rand_uniform([1, 3, 32, 32], -0.8, 0.8, &mut rng);
    let (w_box, w_cls, w_iou) = (
        Tensor::randn([1, 16, 21], 0.0, 0.25, &mut rng),
        Tensor::randn([1, 2, 21], 0.0, 0.25, &mut rng),
        Tensor::randn([1, 1, 21], 0.0, 0.25, &mut rng),
    );
    grad_check_with(
        |ins| {
            let (h, _, _) = model.forward_vision(&ins[0]).map_err(|e| map_err("forward_vision", e))?;
            h.box_raw
                .mul(&w_box)?
                .mean_all()?
                .add(&h.cls_raw.mul(&w_cls)?.mean_all()?)?
                .add(&h.iou_raw.as_ref().unwrap().mul(&w_iou)?.mean_all()?)
        },
        &[x],
        &opts,
    )
    .unwrap();

    let gate = model.predictive_gate.as_ref().unwrap();
    let spec = OmniScale::TinyTest.spec();
    let (n3, n4, n5) = (
        Tensor::rand_uniform([1, spec.neck[0], 4, 4], -0.8, 0.8, &mut rng),
        Tensor::rand_uniform([1, spec.neck[1], 2, 2], -0.8, 0.8, &mut rng),
        Tensor::rand_uniform([1, spec.neck[2], 1, 1], -0.8, 0.8, &mut rng),
    );
    let (f3, f4, f5) = (
        Tensor::rand_uniform([1, spec.neck[0], 4, 4], -0.8, 0.8, &mut rng),
        Tensor::rand_uniform([1, spec.neck[1], 2, 2], -0.8, 0.8, &mut rng),
        Tensor::rand_uniform([1, spec.neck[2], 1, 1], -0.8, 0.8, &mut rng),
    );
    let (w3, w4, w5) = (
        Tensor::randn([1, spec.neck[0], 4, 4], 0.0, 0.3, &mut rng),
        Tensor::randn([1, spec.neck[1], 2, 2], 0.0, 0.3, &mut rng),
        Tensor::randn([1, spec.neck[2], 1, 1], 0.0, 0.3, &mut rng),
    );
    let weighted_pyr = |a: &Tensor, b: &Tensor, c: &Tensor| {
        a.mul(&w3)?.mean_all()?.add(&b.mul(&w4)?.mean_all()?)?.add(&c.mul(&w5)?.mean_all()?)
    };
    {
        let out = gate
            .forward(
                &OmniNeckFeatures { n2: None, n3: n3.clone(), n4: n4.clone(), n5: n5.clone() },
                &FuturePyramid { f3: f3.clone(), f4: f4.clone(), f5: f5.clone() },
            )
            .unwrap();
        let grads = weighted_pyr(&out.n3, &out.n4, &out.n5).unwrap().backward().unwrap();
        for g_param in [&gate.p3.gamma, &gate.p4.gamma, &gate.p5.gamma] {
            assert!(to_cpu_f32(grads.get(g_param).unwrap()).iter().any(|&v| v.abs() > 1e-6));
        }
        let _g = no_grad();
        for g_param in [&gate.p3.gamma, &gate.p4.gamma, &gate.p5.gamma] {
            g_param.copy_from(&Tensor::randn(g_param.dims(), 0.0, 0.4, &mut rng)).unwrap();
        }
    }
    grad_check_with(
        |ins| {
            let out = gate
                .forward(
                    &OmniNeckFeatures {
                        n2: None,
                        n3: ins[0].clone(),
                        n4: ins[1].clone(),
                        n5: ins[2].clone(),
                    },
                    &FuturePyramid { f3: ins[3].clone(), f4: ins[4].clone(), f5: ins[5].clone() },
                )
                .map_err(|e| map_err("predictive_gate", e))?;
            weighted_pyr(&out.n3, &out.n4, &out.n5)
        },
        &[n3.clone(), n4.clone(), n5.clone(), f3, f4, f5],
        &opts,
    )
    .unwrap();

    let dyn_model = FoloOmniModel::new(cfg, &mut Rng::seed(302)).unwrap();
    perturb_zero_inits(&dyn_model, &mut rng);
    let (x_t, ctx_f) = (
        Tensor::rand_uniform([1, 3, 32, 32], -0.5, 0.5, &mut rng),
        Tensor::rand_uniform([1, 3, 32, 32], -0.5, 0.5, &mut rng),
    );
    let (t, tau, act) = (
        Tensor::from_slice(&[0.3f32], [1]).unwrap(),
        Tensor::from_slice(&[0.1f32], [1]).unwrap(),
        Tensor::from_slice(&[1u32], [1]).unwrap(),
    );
    let (s3, s4, s5) = (
        Tensor::rand_uniform([1, 2, 4, 4], 0.1, 0.9, &mut rng),
        Tensor::rand_uniform([1, 2, 2, 2], 0.1, 0.9, &mut rng),
        Tensor::rand_uniform([1, 2, 1, 1], 0.1, 0.9, &mut rng),
    );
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
                .map_err(|e| map_err("predict_velocity_omni", e))?;
            vout.velocity.mul(&w_vel)?.mean_all()
        },
        &[n3, s3, delta_n3, scene_vec],
        &opts,
    )
    .unwrap();

    let (d3, cond) = (
        Tensor::rand_uniform([1, spec.dynamics[3], 4, 4], -0.8, 0.8, &mut rng),
        Tensor::rand_uniform([1, spec.cond_dim], -0.8, 0.8, &mut rng),
    );
    grad_check_with(
        |ins| {
            let fp = dyn_model
                .future_adapter
                .forward(&ins[0], &ins[1])
                .map_err(|e| map_err("future_adapter", e))?;
            weighted_pyr(&fp.f3, &fp.f4, &fp.f5)
        },
        &[d3, cond],
        &opts,
    )
    .unwrap();
}

#[test]
fn grad_checkpoint_forward_and_backward_parity() {
    let mut rng = Rng::seed(404);
    let m_plain =
        FoloOmniModel::new(tiny_cfg(32, 32, 2, 2).with_memory_channels(8), &mut Rng::seed(405)).unwrap();
    perturb_zero_inits(&m_plain, &mut rng);
    let mut m_ckpt = m_plain.clone_weights().unwrap();
    m_ckpt.set_grad_checkpoint(true);

    let (x_t, ctx) = (
        Tensor::randn([2, 3, 32, 32], 0.0, 0.5, &mut rng),
        Tensor::randn([2, 6, 32, 32], 0.0, 0.5, &mut rng),
    );
    let (t, tau, act) = (
        Tensor::from_slice(&[0.2f32, 0.7], [2]).unwrap(),
        Tensor::from_slice(&[0.05f32, 0.15], [2]).unwrap(),
        Tensor::from_slice(&[1u32, 3], [2]).unwrap(),
    );
    let run = |m: &FoloOmniModel| {
        let out = m.predict_velocity_omni(&x_t, &ctx, &t, &tau, &act, None, None, true).unwrap();
        let fp = out.future_pyramid.as_ref().unwrap();
        let grads = sq_mean_sum(&[
            &out.velocity,
            out.reward.as_ref().unwrap(),
            out.done_logits.as_ref().unwrap(),
            &fp.f3,
            &fp.f4,
            &fp.f5,
        ])
        .backward()
        .unwrap();
        (out, grads)
    };
    let (o_p, g_p) = run(&m_plain);
    let (o_c, g_c) = run(&m_ckpt);
    for (c, p, lbl) in [
        (&o_c.velocity, &o_p.velocity, "ckpt velocity"),
        (o_c.reward.as_ref().unwrap(), o_p.reward.as_ref().unwrap(), "ckpt reward"),
        (o_c.memory_out.as_ref().unwrap(), o_p.memory_out.as_ref().unwrap(), "ckpt memory"),
        (&o_c.future_pyramid.as_ref().unwrap().f3, &o_p.future_pyramid.as_ref().unwrap().f3, "ckpt f3"),
    ] {
        assert_close(c, p, 1e-5, 1e-5, lbl);
    }
    assert_grads_close(&m_ckpt, &g_c, &m_plain, &g_p, 1e-4, 1e-4, "ckpt");
}

#[test]
fn world_model_trait_rollout_engine_and_latent_omni() {
    let mut rng = Rng::seed(505);
    let model = FoloOmniModel::new(tiny_cfg(32, 32, 2, 2), &mut Rng::seed(506)).unwrap();
    perturb_zero_inits(&model, &mut rng);
    assert!(model.supports_action_history() && model.memory_shape(1, [32, 32]).is_none());

    let mut engine = RolloutEngine::new(model, SampleConfig::new(OdeSolver::Euler, 2), 99).unwrap();
    engine.reset_tensor(Tensor::randn([1, 6, 32, 32], 0.0, 0.5, &mut rng), Some(99)).unwrap();
    let _ = engine.step(&Action::Discrete(1)).unwrap();
    let snap = engine.state().clone();
    let s_a1 = engine.step(&Action::Discrete(2)).unwrap();
    assert!(s_a1.reward().unwrap().unwrap().is_finite() && s_a1.done_prob().unwrap().unwrap().is_finite());

    engine.restore_state(snap.clone()).unwrap();
    assert_bits_eq(&s_a1.frame, &engine.step(&Action::Discrete(2)).unwrap().frame, "restore determinism");
    engine.restore_state(snap).unwrap();
    let s_b = engine.step(&Action::Discrete(4)).unwrap();
    assert!(
        s_a1.frame.sub(&s_b.frame).unwrap().abs().unwrap().mean_all().unwrap().to_vec::<f32>().unwrap()[0]
            > 1e-6
    );

    let mem_model = FoloOmniModel::new(
        OmniModelConfig::new(OmniScale::TinyTest, [32, 32], 2, 2, WorldActionConfig::Continuous { dim: 3 })
            .with_memory_channels(8),
        &mut Rng::seed(507),
    )
    .unwrap();
    assert_eq!(mem_model.memory_shape(2, [32, 32]), Some([2, 8, 4, 4]));
    let mut mem_eng = RolloutEngine::new(mem_model, SampleConfig::new(OdeSolver::Euler, 1), 7).unwrap();
    mem_eng.reset_tensor(Tensor::randn([1, 6, 32, 32], 0.0, 0.5, &mut rng), Some(7)).unwrap();
    assert_eq!(
        mem_eng.step(&Action::Continuous(vec![0.5, -0.25, 0.1])).unwrap().frame.dims(),
        [1, 3, 32, 32]
    );
    assert_eq!(mem_eng.step(&Action::Continuous(vec![-0.2, 0.8, 0.0])).unwrap().frame.dims(), [1, 3, 32, 32]);
    assert!(mem_eng.state().memory.is_some());

    let cache_model = FoloOmniModel::new(tiny_cfg(32, 32, 2, 2), &mut Rng::seed(514)).unwrap();
    cache_model.eval();
    {
        let _g = no_grad();
        let ctx_t = Tensor::randn([1, 6, 32, 32], 0.0, 0.5, &mut rng);
        let pctx = cache_model.extract_perception_context(&ctx_t).unwrap();
        let (tau_t, act_t) =
            (Tensor::from_slice(&[0.05f32], [1]).unwrap(), Tensor::from_slice(&[2u32], [1]).unwrap());
        for t_val in [0.0f32, 0.5] {
            let x_sub = Tensor::randn([1, 3, 32, 32], 0.0, 0.5, &mut rng);
            let t_sub = Tensor::from_slice(&[t_val], [1]).unwrap();
            let vc = cache_model
                .predict_velocity_omni(&x_sub, &ctx_t, &t_sub, &tau_t, &act_t, None, Some(&pctx), true)
                .unwrap();
            let vu = cache_model
                .predict_velocity_omni(&x_sub, &ctx_t, &t_sub, &tau_t, &act_t, None, None, true)
                .unwrap();
            assert_bits_eq(&vc.velocity, &vu.velocity, "cached ctx vel");
            assert_bits_eq(
                &vc.future_pyramid.as_ref().unwrap().f3,
                &vu.future_pyramid.as_ref().unwrap().f3,
                "cached ctx f3",
            );
        }
    }

    let mk_vae = |s| {
        WorldVae::new(WorldVaeConfig::new(4, 4).with_base_channels(16).with_groups(8), &mut Rng::seed(s))
            .unwrap()
    };
    let lat_omni = FoloOmniModel::new(
        tiny_cfg(128, 128, 2, 2).with_latent(4, 4).with_o2o_head(true),
        &mut Rng::seed(509),
    )
    .unwrap();
    {
        let _g = no_grad();
        let (h_rect, _, _) =
            lat_omni.forward_vision(&Tensor::randn([1, 4, 64, 32], 0.0, 0.5, &mut rng)).unwrap();
        assert_eq!(h_rect.num_anchors(), 8 * 4 + 4 * 2 + 2);
        assert!(
            h_rect
                .anchors
                .points_px()
                .iter()
                .all(|&[cx, cy]| cx > 0.0 && cx < 128.0 && cy > 0.0 && cy < 256.0)
        );
    }
    let latent = LatentOmniModel::new(lat_omni, mk_vae(508)).unwrap();
    let img = Image { width: 128, height: 128, data: vec![96u8; 128 * 128 * 3] };
    assert!(latent.omni().is_training());
    let dets = latent.detect_image(&img, &NmsConfig::default(), 0.25).unwrap();
    let dets_p = latent
        .detect_image_with_prior(
            &img,
            &make_future_pyramid(1, 32, 32, 0.0, &mut rng),
            &NmsConfig::default(),
            0.25,
        )
        .unwrap();
    assert!(dets.len() <= 21 && dets_p.len() == dets.len() && latent.omni().is_training());

    let mut lat_eng = RolloutEngine::new(latent, SampleConfig::new(OdeSolver::Euler, 1), 13).unwrap();
    lat_eng.reset_frames(&[img.clone(), img], Some(13)).unwrap();
    let ls = lat_eng.step(&Action::Discrete(0)).unwrap();
    assert_eq!(
        (ls.frame.dims(), ls.frame_image().unwrap().width, ls.frame_image().unwrap().height),
        ([1, 3, 128, 128].as_slice(), 128, 128)
    );

    assert!(
        LatentOmniModel::new(
            FoloOmniModel::new(tiny_cfg(128, 128, 2, 2), &mut Rng::seed(510)).unwrap(),
            mk_vae(511)
        )
        .is_err()
    );
    assert!(
        LatentOmniModel::new(
            FoloOmniModel::new(tiny_cfg(128, 128, 2, 2).with_latent(8, 4), &mut Rng::seed(512)).unwrap(),
            mk_vae(513)
        )
        .is_err()
    );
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
    let space = disc_space(5);
    let meta = OmniWeightsMeta::new(cfg.clone(), OdeSolver::Midpoint, 2, Some(space.clone())).unwrap();

    let bytes = write_omni_weights_to_bytes(&model, &meta, Some(serde_json::json!({"map50": 0.91}))).unwrap();
    let (loaded, loaded_meta) = load_omni_weights_from_bytes(bytes).unwrap();
    assert_eq!(loaded_meta, meta);
    assert!(!loaded.is_training());

    let _g = no_grad();
    let (x, ctx) = (
        Tensor::randn([1, 3, 32, 32], 0.0, 0.5, &mut rng),
        Tensor::randn([1, 6, 32, 32], 0.0, 0.5, &mut rng),
    );
    let (t, tau, act) = (
        Tensor::from_slice(&[0.4f32], [1]).unwrap(),
        Tensor::from_slice(&[0.1f32], [1]).unwrap(),
        Tensor::from_slice(&[2u32], [1]).unwrap(),
    );
    let (h0, _, _) = model.forward_vision(&x).unwrap();
    let (h1, _, _) = loaded.forward_vision(&x).unwrap();
    assert_bits_eq(&h1.box_raw, &h0.box_raw, "bytes box_raw");
    assert_bits_eq(&h1.cls_raw, &h0.cls_raw, "bytes cls_raw");
    let v0 = model.predict_velocity_omni(&x, &ctx, &t, &tau, &act, None, None, true).unwrap();
    let v1 = loaded.predict_velocity_omni(&x, &ctx, &t, &tau, &act, None, None, true).unwrap();
    assert_bits_eq(&v1.velocity, &v0.velocity, "bytes velocity");
    assert_bits_eq(
        &v1.future_pyramid.as_ref().unwrap().f3,
        &v0.future_pyramid.as_ref().unwrap().f3,
        "bytes f3",
    );

    let dir = TestDir::new("omni-io");
    let (f32_path, f16_path) = (dir.path().join("model.folo"), dir.path().join("model_f16.folo"));
    save_omni_weights(&f32_path, &model, &meta, None).unwrap();
    assert_eq!(inspect_omni_meta(&f32_path).unwrap(), meta);
    let f32_file = FoloFile::open(&f32_path).unwrap();
    assert_eq!(
        (f32_file.task(), f32_file.task().as_str(), f32_file.as_custom_metadata().unwrap().dtype),
        (omni_task_kind(), OMNI_TASK, FloatDType::F32)
    );
    let (disk_model, disk_meta) = load_omni_weights(&f32_path).unwrap();
    assert_eq!(disk_meta, meta);
    assert_bits_eq(&disk_model.forward_vision(&x).unwrap().0.cls_raw, &h0.cls_raw, "disk cls_raw");

    export_omni_f16(&f16_path, &model, &meta, None).unwrap();
    let f16_file = FoloFile::open(&f16_path).unwrap();
    assert_eq!(
        (f16_file.task(), f16_file.as_custom_metadata().unwrap().dtype),
        (omni_task_kind(), FloatDType::F16)
    );
    let (f16_model, _) = load_omni_weights(&f16_path).unwrap();
    assert_eq!(f16_model.weight_dtype(), DType::F32);
    assert_close(&f16_model.forward_vision(&x).unwrap().0.cls_raw, &h0.cls_raw, 5e-2, 5e-2, "f16 cls_raw");

    let (mut m_fam, mut m_spec, mut m_steps) = (meta.clone(), meta.clone(), meta.clone());
    m_fam.family = "folo-world".into();
    m_spec.spec = OMNI_FORMAT_SPEC + 99;
    m_steps.default_denoise_steps = 0;
    for bad in [&m_fam, &m_spec, &m_steps] {
        assert!(bad.validate().is_err());
    }
    assert!(
        OmniWeightsMeta::new(
            cfg,
            OdeSolver::Euler,
            2,
            Some(ActionSpace::Discrete { names: vec!["a".into(), "b".into()] })
        )
        .is_err()
    );
    let other_meta = OmniWeightsMeta::new(tiny_cfg(32, 32, 4, 2), OdeSolver::Euler, 2, Some(space)).unwrap();
    assert_eq!(other_meta.family, OMNI_FAMILY);
    assert!(write_omni_weights_to_bytes(&model, &other_meta, None).is_err());

    let wcfg = WorldModelConfig::new(
        WorldScale::TinyTest,
        [32, 32],
        2,
        WorldActionConfig::Discrete { num_actions: 5 },
    );
    let wmodel = FlowWorldModel::new(wcfg.clone(), &mut Rng::seed(603)).unwrap();
    let wbytes = write_world_weights_to_bytes(
        &wmodel,
        &WorldWeightsMeta::new(wcfg, OdeSolver::Euler, 2, None).unwrap(),
        None,
    )
    .unwrap();
    assert!(load_omni_weights_from_bytes(wbytes).is_err());
}

struct DummyMapModule(Vec<(String, Tensor)>);
impl Module for DummyMapModule {
    fn visit_tensors(&self, f: &mut dyn FnMut(&str, &Tensor, TensorKind)) {
        for (name, tensor) in &self.0 {
            f(name, tensor, TensorKind::Parameter);
        }
    }
}

fn write_raw_omni_bytes(meta: &OmniWeightsMeta, tensors: Vec<(String, Tensor)>) -> Vec<u8> {
    let fm = FileMetadata::from(
        CustomMetadata::new(omni_task_kind(), FileKind::Weights, meta.model.scale.as_str(), meta).unwrap(),
    );
    let mut buf = Vec::new();
    write_weights_any(&mut buf, &fm, &DummyMapModule(tensors)).unwrap();
    buf
}

#[test]
fn amp_autocast_predictive_fusion_grad_scaler_no_overflow() {
    let mut rng = Rng::seed(901);
    let gate = PredictiveFusionGate::new([16, 24, 24], &mut rng).unwrap();
    let mk_t = |c, s, r: &mut Rng| Tensor::randn([2, c, s, s], 0.0, 1.0, r).requires_grad_();
    let neck = OmniNeckFeatures {
        n2: None,
        n3: mk_t(16, 8, &mut rng),
        n4: mk_t(24, 4, &mut rng),
        n5: mk_t(24, 2, &mut rng),
    };
    let prior =
        FuturePyramid { f3: mk_t(16, 8, &mut rng), f4: mk_t(24, 4, &mut rng), f5: mk_t(24, 2, &mut rng) };

    let _ac = autocast();
    let fused = gate.forward(&neck, &prior).unwrap();
    assert_eq!((fused.n3.dtype(), fused.n4.dtype(), fused.n5.dtype()), (DType::F32, DType::F32, DType::F32));
    let loss = [&fused.n3, &fused.n4, &fused.n5]
        .into_iter()
        .map(|t| t.square().unwrap().sum_all().unwrap())
        .reduce(|a, b| a.add(&b).unwrap())
        .unwrap();
    let grads = loss.mul_scalar(65_536.0).unwrap().backward().unwrap();
    for g_param in [&gate.p3.gamma, &gate.p4.gamma, &gate.p5.gamma] {
        let g = grads.get(g_param).unwrap();
        let vals = to_cpu_f32(g);
        assert!(
            g.dtype() == DType::F32
                && vals.iter().all(|v| v.is_finite())
                && vals.iter().any(|v| v.abs() > 0.0)
        );
    }

    if let Some(dev) = common::gpu()
        && folo_core::backend::computes_f16(dev)
    {
        let mut gg = PredictiveFusionGate::new([16, 24, 24], &mut Rng::seed(901)).unwrap();
        gg.to_device(dev).unwrap();
        let h =
            |t: &Tensor| t.detach().to_device(dev).unwrap().to_dtype(DType::F16).unwrap().requires_grad_();
        let fg = gg
            .forward(
                &OmniNeckFeatures { n2: None, n3: h(&neck.n3), n4: h(&neck.n4), n5: h(&neck.n5) },
                &FuturePyramid { f3: h(&prior.f3), f4: h(&prior.f4), f5: h(&prior.f5) },
            )
            .unwrap();
        assert_eq!((fg.n3.dtype(), fg.n4.dtype(), fg.n5.dtype()), (DType::F16, DType::F16, DType::F16));
        let g3 = fg
            .n3
            .to_dtype(DType::F32)
            .unwrap()
            .square()
            .unwrap()
            .mean_all()
            .unwrap()
            .mul_scalar(65_536.0)
            .unwrap()
            .backward()
            .unwrap()
            .get(&gg.p3.gamma)
            .unwrap()
            .clone();
        assert!(g3.dtype() == DType::F32 && to_cpu_f32(&g3).iter().all(|v| v.is_finite()));
    }
}

#[test]
fn detect_image_o2o_ablation_and_malformed_sentinels() {
    // 1. O2O inference path runs before `.eval()` without mutating training mode.
    let mut rng = Rng::seed(902);
    let model = FoloOmniModel::new(tiny_cfg(32, 32, 2, 1).with_o2o_head(true).with_iou_head(false), &mut rng)
        .unwrap();
    assert!(model.is_training());
    {
        let _g = no_grad();
        for l in &model.detect_head.levels {
            folo_nn::init::constant_(l.cls_branch.out.bias.as_ref().unwrap(), -20.0).unwrap();
        }
        for ol in model.detect_head.o2o_cls.as_ref().unwrap() {
            folo_nn::init::constant_(ol.cls.out.bias.as_ref().unwrap(), 4.0).unwrap();
        }
    }
    let img = Image { width: 32, height: 32, data: vec![120u8; 32 * 32 * 3] };
    let nms = NmsConfig { conf: 0.25, ..NmsConfig::default() };
    let prior = make_future_pyramid(1, 32, 32, 0.5, &mut rng);
    let dets_pre = model.detect_image(&img, &nms, 0.0).unwrap();
    let dets_prior = model.detect_image_with_prior(&img, &prior, &nms, 0.0).unwrap();
    assert!(model.is_training() && !dets_pre.is_empty() && dets_pre.len() == dets_prior.len());
    model.eval();
    let dets_post = model.detect_image(&img, &nms, 0.0).unwrap();
    assert_eq!(dets_pre.len(), dets_post.len());
    for (a, b) in dets_pre.iter().zip(&dets_post) {
        assert_eq!((a.class, a.score.to_bits()), (b.class, b.score.to_bits()));
    }

    // 2. Ablation flags disabled + single-frame context.
    let ab = FoloOmniModel::new(
        tiny_cfg(32, 32, 3, 1)
            .with_object_prior(false)
            .with_predictive_fusion(false)
            .with_iou_head(false)
            .with_reward_done(false),
        &mut Rng::seed(903),
    )
    .unwrap();
    ab.eval();
    assert!(ab.object_prior.is_none() && ab.predictive_gate.is_none());
    {
        let _g = no_grad();
        let x = Tensor::randn([1, 3, 32, 32], 0.0, 0.5, &mut rng);
        let (h0, n0, _) = ab.forward_vision(&x).unwrap();
        assert!(h0.iou_raw.is_none());
        let (h1, n1, _) =
            ab.forward_vision_with_prior(&x, &make_future_pyramid(1, 32, 32, 1.0, &mut rng)).unwrap();
        assert_bits_eq(&n1.n3, &n0.n3, "passthrough n3");
        assert_bits_eq(&h1.cls_raw, &h0.cls_raw, "passthrough cls");
        assert!(to_cpu_f32(&ab.extract_perception_context(&x).unwrap().delta_n3).iter().all(|&v| v == 0.0));
        let vout = ab
            .predict_velocity_omni(
                &x,
                &x,
                &Tensor::from_slice(&[0.4f32], [1]).unwrap(),
                &Tensor::from_slice(&[0.0f32], [1]).unwrap(),
                &Tensor::from_slice(&[1u32], [1]).unwrap(),
                None,
                None,
                true,
            )
            .unwrap();
        assert!(
            vout.velocity.dims() == [1, 3, 32, 32]
                && vout.reward.is_none()
                && vout.done_logits.is_none()
                && vout.future_pyramid.is_some()
        );
    }

    // 3. Malformed .folo bytes sentinels and decode_future_head bounds.
    let cfg = tiny_cfg(32, 32, 3, 2);
    let valid_meta = OmniWeightsMeta::new(cfg.clone(), OdeSolver::Euler, 2, None).unwrap();
    let (mut huge_reg, mut huge_grid) = (valid_meta.clone(), valid_meta.clone());
    huge_reg.model.reg_max = 1_000_000;
    huge_grid.model.max_grid_hw = 1_000_000;
    assert!(load_omni_weights_from_bytes(write_raw_omni_bytes(&huge_reg, vec![])).is_err());
    assert!(load_omni_weights_from_bytes(write_raw_omni_bytes(&huge_grid, vec![])).is_err());

    let spec = OmniScale::TinyTest.spec();
    let p5_rope_cols = (spec.encoder[5] / spec.attn_heads) / 4;
    let make_sentinels = || {
        vec![
            ("encoder.stem_conv.conv.weight".into(), Tensor::zeros([spec.encoder[0], 3, 3, 3])),
            ("encoder.p5_rope.cos_h".into(), Tensor::zeros([cfg.max_grid_hw, p5_rope_cols])),
            ("detect_head.cls.p3.out.weight".into(), Tensor::zeros([3, spec.c_cls, 1, 1])),
            ("detect_head.box.p3.out.weight".into(), Tensor::zeros([4 * cfg.reg_max, spec.c_box, 1, 1])),
            (
                "dynamics.in_conv.weight".into(),
                Tensor::zeros([spec.dynamics[0], cfg.dynamics_in_channels(), 3, 3]),
            ),
            ("dynamics.out_conv.weight".into(), Tensor::zeros([3, spec.dynamics[0], 3, 3])),
        ]
    };
    for drop_idx in 0..6 {
        let mut subset = make_sentinels();
        subset.remove(drop_idx);
        assert!(load_omni_weights_from_bytes(write_raw_omni_bytes(&valid_meta, subset)).is_err());
    }
    for (idx, bad_t) in
        [(3, Tensor::zeros([8, spec.c_box, 1, 1])), (1, Tensor::zeros([cfg.max_grid_hw + 2, p5_rope_cols]))]
    {
        let mut wrong = make_sentinels();
        wrong[idx].1 = bad_t;
        assert!(load_omni_weights_from_bytes(write_raw_omni_bytes(&valid_meta, wrong)).is_err());
    }

    let m = FoloOmniModel::new(cfg, &mut rng).unwrap();
    m.eval();
    let _g = no_grad();
    let fp = make_future_pyramid(1, 32, 32, 0.0, &mut rng);
    for hw in [[64, 64], [1_000_000, 1_000_000], [0, 32]] {
        assert!(m.decode_future_head(&fp, hw).is_err());
    }
}

#[test]
fn dfl_margin_decode_parity_across_eager_planned_temporal_and_reflex() {
    use folo_vision::nms::Detection;
    let assert_dets_close = |got: &[Detection], want: &[Detection], tol: f32, tag: &str| {
        assert_eq!(got.len(), want.len(), "{tag}: count {} != {}", got.len(), want.len());
        for (i, (a, b)) in got.iter().zip(want).enumerate() {
            assert_eq!(a.class, b.class, "{tag}[{i}]: class");
            assert!((a.score - b.score).abs() <= tol, "{tag}[{i}]: score {} vs {}", a.score, b.score);
            for (c, (u, v)) in [
                ("x1", (a.bbox.x1, b.bbox.x1)),
                ("y1", (a.bbox.y1, b.bbox.y1)),
                ("x2", (a.bbox.x2, b.bbox.x2)),
                ("y2", (a.bbox.y2, b.bbox.y2)),
            ] {
                assert!((u - v).abs() <= tol, "{tag}[{i}].{c}: {u} vs {v}");
            }
        }
    };

    // Configure P3 box output so border anchor (4,4) predicts a ~3.7x3.7 (< 4x4) box after `dfl_margin=4`.
    let cfg4 = tiny_cfg(32, 32, 2, 2).with_reg_max(4).with_iou_head(true).with_dfl_margin(4);
    let m4 = FoloOmniModel::new(cfg4.clone(), &mut Rng::seed(951)).unwrap();
    perturb_zero_inits(&m4, &mut Rng::seed(952));
    {
        let _ng = no_grad();
        let bias4: Vec<f32> = (0..4).flat_map(|_| [-0.5f32, 0.5, -10.0, -10.0]).collect();
        let b_t = Tensor::from_vec(bias4, [16]).unwrap();
        for l in &m4.detect_head.levels {
            folo_nn::init::constant_(&l.box_branch.out.weight, 0.0).unwrap();
            l.box_branch.out.bias.as_ref().unwrap().copy_from(&b_t).unwrap();
            folo_nn::init::constant_(l.cls_branch.out.bias.as_ref().unwrap(), 2.0).unwrap();
        }
    }
    m4.eval();

    let img0 = make_test_image(32, 32, 1);
    let img1 = make_test_image(32, 32, 2);
    let img2 = make_test_image(32, 32, 3);
    let img3 = make_test_image(32, 32, 4);
    let nms = NmsConfig { conf: 0.25, iou: 0.7, ..NmsConfig::default() };
    let alpha = 0.5f32;
    let x0 = folo_world::image_to_neg_one_tensor(&img0, folo_core::Device::Cpu, DType::F32).unwrap();
    let eager_cpu = {
        let _ng = no_grad();
        m4.forward_vision(&x0).unwrap().0.detections(&nms, alpha).unwrap().pop().unwrap()
    };
    assert!(!eager_cpu.is_empty());
    // Verify border anchor produced a `< 4x4` shrunk box strictly near top-left border.
    assert!(
        eager_cpu
            .iter()
            .any(|d| { d.bbox.x1 > 0.0 && d.bbox.x1 < 4.0 && d.bbox.width() > 1.0 && d.bbox.width() < 4.0 }),
        "expected <4x4 border box after dfl_margin=4 shrink, got {eager_cpu:?}"
    );
    let det_cpu = m4.detect_image(&img0, &nms, alpha).unwrap();
    assert_dets_close(&det_cpu, &eager_cpu, 1e-6, "cpu detect_image");

    // Verify `dfl_margin=4` shrinks boxes compared to weight-identical `dfl_margin=0`.
    let m0 = FoloOmniModel::new(cfg4.with_dfl_margin(0), &mut Rng::seed(951)).unwrap();
    {
        let _ng = no_grad();
        for (dst, src) in m0.named_tensors().into_iter().zip(m4.named_tensors()) {
            dst.tensor.copy_from(&src.tensor).unwrap();
        }
    }
    m0.eval();
    let det_m0 = m0.detect_image(&img0, &nms, alpha).unwrap();
    assert!(det_m0[0].bbox.width() > eager_cpu[0].bbox.width() + 7.5);

    let mut reflex_cpu = OmniReflexRunner::new(nms.clone(), alpha).unwrap();
    let r0_cpu = reflex_cpu.step(&m4, None, &img0).unwrap();
    assert_dets_close(&r0_cpu.detections, &eager_cpu, 1e-6, "cpu reflex");

    let mut td_cpu = TemporalDetectEngine::new(m4.clone_weights().unwrap(), nms.clone(), alpha).unwrap();
    let t0_cpu = td_cpu.reset(&img0, 0).unwrap();
    assert_dets_close(&t0_cpu.detections, &eager_cpu, 1e-6, "cpu temporal reset");
    let t1_cpu = td_cpu.detect_next(&img1, Some(&Action::Discrete(1))).unwrap();
    let t2_cpu = td_cpu.detect_next(&img2, Some(&Action::Discrete(2))).unwrap();
    let t3_cpu = td_cpu.detect_next(&img3, Some(&Action::Discrete(3))).unwrap();
    assert!(
        !t1_cpu.anticipated_detections.is_empty()
            && !t2_cpu.anticipated_detections.is_empty()
            && !t3_cpu.anticipated_detections.is_empty()
    );

    // GPU parity: eager vs `detect_image_gpu_planned`, planned `TemporalDetectEngine` (current + anticipated),
    // and planned `OmniReflexRunner`.
    let Some(gpu_dev) = gpu() else { return };
    let _guard = gpu_plan_lock();
    let m4_gpu = clone_eval_on(&m4, gpu_dev, DType::F32);
    let _ = m4_gpu.detect_image(&img0, &nms, alpha).unwrap();
    let det_gpu = m4_gpu.detect_image(&img0, &nms, alpha).unwrap();
    assert_dets_close(&det_gpu, &eager_cpu, 1e-4, "gpu detect_image_planned");

    let mut reflex_gpu = OmniReflexRunner::new(nms.clone(), alpha).unwrap();
    let r0_gpu = reflex_gpu.step(&m4_gpu, None, &img0).unwrap();
    let r1_gpu = reflex_gpu.step(&m4_gpu, None, &img0).unwrap();
    let r2_gpu = reflex_gpu.step(&m4_gpu, None, &img0).unwrap();
    assert!(
        r1_gpu.used_plan || r2_gpu.used_plan,
        "reflex runner must replay GPU plan (refusal={:?})",
        reflex_gpu.plan_refusal()
    );
    assert_dets_close(&r0_gpu.detections, &eager_cpu, 1e-4, "gpu reflex frame 0");
    assert_dets_close(&r1_gpu.detections, &eager_cpu, 1e-4, "gpu reflex frame 1");
    assert_dets_close(&r2_gpu.detections, &eager_cpu, 1e-4, "gpu reflex replay");

    let mut td_gpu_eager =
        TemporalDetectEngine::new(clone_eval_on(&m4, gpu_dev, DType::F32), nms.clone(), alpha).unwrap();
    td_gpu_eager.set_plans_enabled(false);
    let mut td_gpu_plan = TemporalDetectEngine::new(m4_gpu, nms, alpha).unwrap();
    let _ = td_gpu_eager.reset(&img0, 0).unwrap();
    let _ = td_gpu_plan.reset(&img0, 0).unwrap();
    for (step_idx, (img, act, cpu_out)) in
        [(&img1, 1u32, &t1_cpu), (&img2, 2u32, &t2_cpu), (&img3, 3u32, &t3_cpu)].into_iter().enumerate()
    {
        let eg = td_gpu_eager.detect_next(img, Some(&Action::Discrete(act))).unwrap();
        let pl = td_gpu_plan.detect_next(img, Some(&Action::Discrete(act))).unwrap();
        assert_dets_close(&pl.detections, &eg.detections, 1e-4, &format!("gpu temporal cur[{step_idx}]"));
        assert_dets_close(
            &pl.anticipated_detections,
            &eg.anticipated_detections,
            1e-4,
            &format!("gpu temporal ant[{step_idx}]"),
        );
        assert_dets_close(
            &pl.detections,
            &cpu_out.detections,
            1e-3,
            &format!("gpu vs cpu temporal cur[{step_idx}]"),
        );
        assert_dets_close(
            &pl.anticipated_detections,
            &cpu_out.anticipated_detections,
            1e-3,
            &format!("gpu vs cpu temporal ant[{step_idx}]"),
        );
    }
    assert!(
        td_gpu_plan.plan_replays() >= 1,
        "TemporalDetectEngine must replay GPU plan (refusal={:?})",
        td_gpu_plan.plan_refusal()
    );
}
