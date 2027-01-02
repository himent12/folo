//! Core integration tests for `folo-omni`: config validation, scales, rectangular shapes,
//! zero-init invariants, finite-difference gradient checks, activation checkpointing,
//! `WorldModel` / `RolloutEngine` / `LatentOmniModel` integration, and `.folo` container IO.

mod common;

use common::{prelude::*, *};
use folo_core::testing::{GradCheck, grad_check_with};
use folo_nn::io::{FloatDType, FoloFile};
use folo_vision::model::HeadMode;
use folo_world::{
    FlowWorldModel, RolloutEngine, WorldModelConfig, WorldScale, WorldVae, WorldVaeConfig, WorldWeightsMeta,
    write_world_weights_to_bytes,
};

#[test]
fn config_scales_shapes_and_rectangular_o2o() {
    let mut prev_params = 0u64;
    for scale in OmniScale::ALL {
        assert_eq!(OmniScale::parse(scale.as_str()).unwrap(), scale);
        let cfg = OmniModelConfig::new(scale, [32, 32], 3, 2, disc_act(4)).with_class_names(vec![
            "a".into(),
            "b".into(),
            "c".into(),
        ]);
        cfg.validate().unwrap();
        cfg.to_world_model_config().validate().unwrap();
        let model = new_model(cfg, 11);
        model.eval();
        let params = model.param_count();
        assert!(params > prev_params && (scale != OmniScale::TinyTest || params < 2_000_000));
        prev_params = params;

        let _g = no_grad();
        let (x, ctx) =
            (randn([1, 3, 32, 32], 0.5, &mut Rng::seed(21)), randn([1, 6, 32, 32], 0.5, &mut Rng::seed(22)));
        let (head, neck, cls_maps) = model.forward_vision(&x).unwrap();
        let spec = scale.spec();
        assert_eq!(
            (neck.n3.dims(), neck.n4.dims(), neck.n5.dims()),
            (&[1, spec.neck[0], 4, 4][..], &[1, spec.neck[1], 2, 2][..], &[1, spec.neck[2], 1, 1][..])
        );
        assert_eq!(
            (cls_maps[0].dims(), head.num_anchors(), head.box_raw.dims()),
            (&[1, 3, 4, 4][..], 21, &[1, 64, 21][..])
        );
        let pctx = model.extract_perception_context(&ctx).unwrap();
        let vout = vel_step(
            &model,
            &x,
            &ctx,
            &t_f32(&[0.5], [1]),
            &t_f32(&[0.1], [1]),
            &t_u32(&[2], [1]),
            None,
            Some(&pctx),
            true,
        );
        let fp = vout.future_pyramid.as_ref().unwrap();
        assert_eq!((vout.velocity.dims(), fp.f3.dims()), (&[1, 3, 32, 32][..], neck.n3.dims()));
        assert_eq!(model.decode_future_head(fp, [32, 32]).unwrap().cls_raw.dims(), head.cls_raw.dims());
    }
    assert!(
        OmniScale::parse("folo-omni-xxl").is_err()
            && OmniScale::from_api_scale(folo_api::OmniScale::Unknown).is_err()
    );

    // Rectangular O2O train vs eval mode switch + ablation flags.
    let model = new_model(tiny_cfg(96, 64, 4, 2).with_o2o_head(true), 7);
    let x_rect = randn([2, 3, 64, 96], 0.5, &mut Rng::seed(8));
    let expected_a = 8 * 12 + 4 * 6 + 2 * 3;
    let (h_train, _, _) = model.forward_vision(&x_rect).unwrap();
    assert_eq!(
        (h_train.mode, h_train.num_anchors(), h_train.o2o.as_ref().unwrap().1.dims()),
        (HeadMode::O2m, expected_a, &[2, 4, expected_a][..])
    );
    model.eval();
    let _g = no_grad();
    let (h_eval, _, _) = model.forward_vision(&x_rect).unwrap();
    assert!(h_eval.mode == HeadMode::O2o && h_eval.o2o.is_none());
    let img = Image { width: 96, height: 64, data: vec![128u8; 96 * 64 * 3] };
    assert!(model.detect_image(&img, &NmsConfig::default(), 0.25).unwrap().len() <= expected_a);

    // Ablations off + single-frame context.
    let ab = new_model(
        tiny_cfg(32, 32, 3, 1)
            .with_object_prior(false)
            .with_predictive_fusion(false)
            .with_iou_head(false)
            .with_reward_done(false),
        903,
    );
    ab.eval();
    let x32 = randn([1, 3, 32, 32], 0.5, &mut Rng::seed(904));
    let (h0, n0, _) = ab.forward_vision(&x32).unwrap();
    let (h1, n1, _) = ab
        .forward_vision_with_prior(&x32, &make_future_pyramid(1, 32, 32, 1.0, &mut Rng::seed(905)))
        .unwrap();
    assert!(ab.object_prior.is_none() && ab.predictive_gate.is_none() && h0.iou_raw.is_none());
    assert_pairs_bits_eq(&[(&n1.n3, &n0.n3, "pass n3"), (&h1.cls_raw, &h0.cls_raw, "pass cls")]);
    assert!(to_cpu_f32(&ab.extract_perception_context(&x32).unwrap().delta_n3).iter().all(|&v| v == 0.0));
    let vab = vel_step(
        &ab,
        &x32,
        &x32,
        &t_f32(&[0.4], [1]),
        &t_f32(&[0.0], [1]),
        &t_u32(&[1], [1]),
        None,
        None,
        true,
    );
    assert!(vab.reward.is_none() && vab.done_logits.is_none() && vab.future_pyramid.is_some());
}

#[test]
fn zero_init_invariants_and_amp_gate_stability() {
    let mut rng = Rng::seed(101);
    let model = FoloOmniModel::new(tiny_cfg(32, 32, 3, 2), &mut rng).unwrap();
    model.eval();
    {
        let _g = no_grad();
        let x = randn([2, 3, 32, 32], 0.6, &mut rng);
        let (h0, n0, _) = model.forward_vision(&x).unwrap();
        let (h1, n1, _) =
            model.forward_vision_with_prior(&x, &make_future_pyramid(2, 32, 32, 2.0, &mut rng)).unwrap();
        assert_pairs_bits_eq(&[
            (&n1.n3, &n0.n3, "n3"),
            (&n1.n5, &n0.n5, "n5"),
            (&h1.box_raw, &h0.box_raw, "box"),
            (&h1.cls_raw, &h0.cls_raw, "cls"),
        ]);

        let ctx = randn([2, 6, 32, 32], 0.5, &mut rng);
        let pctx = model.extract_perception_context(&ctx).unwrap();
        let (sp_d, cd_d) = model.object_prior.as_ref().unwrap().forward(&pctx).unwrap();
        assert!(to_cpu_f32(&sp_d).iter().chain(&to_cpu_f32(&cd_d)).all(|&v| v == 0.0));

        let (x_t, t, tau, act) = (
            randn([2, 3, 32, 32], 0.5, &mut rng),
            t_f32(&[0.25, 0.75], [2]),
            t_f32(&[0.0, 0.3], [2]),
            t_u32(&[1, 3], [2]),
        );
        let vout = vel_step(&model, &x_t, &ctx, &t, &tau, &act, None, Some(&pctx), false);
        let expected_x1 = ctx
            .narrow(1, 3, 3)
            .unwrap()
            .mul(&tau.reshape([2, 1, 1, 1]).unwrap().rsub_scalar(1.0).unwrap())
            .unwrap();
        let denom = t.reshape([2, 1, 1, 1]).unwrap().rsub_scalar(1.0).unwrap().maximum_scalar(0.05).unwrap();
        close(&vout.velocity, &expected_x1.sub(&x_t).unwrap().div(&denom).unwrap(), 1e-6, "zero-init vel");
    }

    // AMP autocast + GradScaler (65536x) stability on PredictiveFusionGate (CPU + GPU F16).
    let gate = PredictiveFusionGate::new([16, 24, 24], &mut rng).unwrap();
    let mk_t = |c, s, r: &mut Rng| randn([2, c, s, s], 1.0, r).requires_grad_();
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
    let grads =
        sq_mean_sum(&[&fused.n3, &fused.n4, &fused.n5]).mul_scalar(65_536.0).unwrap().backward().unwrap();
    for gp in [&gate.p3.gamma, &gate.p4.gamma, &gate.p5.gamma] {
        let g = grads.get(gp).unwrap();
        let vals = f32_vec(g);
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
        let h = |t: &Tensor| to_dev_dt(t, dev, DType::F16).requires_grad_();
        let fg = gg
            .forward(
                &OmniNeckFeatures { n2: None, n3: h(&neck.n3), n4: h(&neck.n4), n5: h(&neck.n5) },
                &FuturePyramid { f3: h(&prior.f3), f4: h(&prior.f4), f5: h(&prior.f5) },
            )
            .unwrap();
        assert_eq!((fg.n3.dtype(), fg.n4.dtype(), fg.n5.dtype()), (DType::F16, DType::F16, DType::F16));
        let g3 = sq_mean_sum(&[&fg.n3])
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
fn grad_check_vision_and_bridges() {
    let opts = GradCheck { eps: 5e-3, atol: 3e-3, rtol: 3e-2, max_checks: 16, seed: 77 };
    let mut rng = Rng::seed(301);
    let cfg = tiny_cfg(32, 32, 2, 1).with_reg_max(4);
    let model = FoloOmniModel::new(cfg.clone(), &mut rng).unwrap();
    let x = Tensor::rand_uniform([1, 3, 32, 32], -0.8, 0.8, &mut rng);
    let (w_box, w_cls, w_iou) = (
        randn([1, 16, 21], 0.25, &mut rng),
        randn([1, 2, 21], 0.25, &mut rng),
        randn([1, 1, 21], 0.25, &mut rng),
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
    let mk_pyr = |lo: f32, hi: f32, r: &mut Rng| {
        (
            Tensor::rand_uniform([1, spec.neck[0], 4, 4], lo, hi, r),
            Tensor::rand_uniform([1, spec.neck[1], 2, 2], lo, hi, r),
            Tensor::rand_uniform([1, spec.neck[2], 1, 1], lo, hi, r),
        )
    };
    let ((n3, n4, n5), (f3, f4, f5)) = (mk_pyr(-0.8, 0.8, &mut rng), mk_pyr(-0.8, 0.8, &mut rng));
    let (w3, w4, w5) = (
        randn([1, spec.neck[0], 4, 4], 0.3, &mut rng),
        randn([1, spec.neck[1], 2, 2], 0.3, &mut rng),
        randn([1, spec.neck[2], 1, 1], 0.3, &mut rng),
    );
    let weighted_pyr = |a: &Tensor, b: &Tensor, c: &Tensor| {
        a.mul(&w3)?.mean_all()?.add(&b.mul(&w4)?.mean_all()?)?.add(&c.mul(&w5)?.mean_all()?)
    };
    let mk_neck = |a: &Tensor, b: &Tensor, c: &Tensor| OmniNeckFeatures {
        n2: None,
        n3: a.clone(),
        n4: b.clone(),
        n5: c.clone(),
    };
    let mk_fp =
        |a: &Tensor, b: &Tensor, c: &Tensor| FuturePyramid { f3: a.clone(), f4: b.clone(), f5: c.clone() };
    {
        let out = gate.forward(&mk_neck(&n3, &n4, &n5), &mk_fp(&f3, &f4, &f5)).unwrap();
        let grads = weighted_pyr(&out.n3, &out.n4, &out.n5).unwrap().backward().unwrap();
        for gp in [&gate.p3.gamma, &gate.p4.gamma, &gate.p5.gamma] {
            assert!(f32_vec(grads.get(gp).unwrap()).iter().any(|&v| v.abs() > 1e-6));
            copy_no_grad(gp, &randn(gp.dims(), 0.4, &mut rng));
        }
    }
    grad_check_with(
        |ins| {
            let out = gate
                .forward(&mk_neck(&ins[0], &ins[1], &ins[2]), &mk_fp(&ins[3], &ins[4], &ins[5]))
                .map_err(|e| map_err("predictive_gate", e))?;
            weighted_pyr(&out.n3, &out.n4, &out.n5)
        },
        &[n3.clone(), n4.clone(), n5.clone(), f3, f4, f5],
        &opts,
    )
    .unwrap();

    let dyn_model = new_model(cfg, 302);
    perturb_zero_inits(&dyn_model, &mut rng);
    let (x_t, ctx_f, t, tau, act) = (
        Tensor::rand_uniform([1, 3, 32, 32], -0.5, 0.5, &mut rng),
        Tensor::rand_uniform([1, 3, 32, 32], -0.5, 0.5, &mut rng),
        t_f32(&[0.3], [1]),
        t_f32(&[0.1], [1]),
        t_u32(&[1], [1]),
    );
    let (s3, s4, s5) = (
        Tensor::rand_uniform([1, 2, 4, 4], 0.1, 0.9, &mut rng),
        Tensor::rand_uniform([1, 2, 2, 2], 0.1, 0.9, &mut rng),
        Tensor::rand_uniform([1, 2, 1, 1], 0.1, 0.9, &mut rng),
    );
    let (delta_n3, scene_vec, w_vel) = (
        Tensor::rand_uniform([1, spec.neck[0], 4, 4], -0.5, 0.5, &mut rng),
        Tensor::rand_uniform([1, 2 * spec.encoder[5]], -0.5, 0.5, &mut rng),
        randn([1, 3, 32, 32], 0.25, &mut rng),
    );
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
            dyn_model
                .predict_velocity_omni(&x_t, &ctx_f, &t, &tau, &act, None, Some(&pctx), false)
                .map_err(|e| map_err("predict_velocity_omni", e))?
                .velocity
                .mul(&w_vel)?
                .mean_all()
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
fn grad_checkpoint_rollout_and_latent_omni() {
    // 1. Grad checkpointing forward/backward parity.
    let mut rng = Rng::seed(404);
    let m_plain = new_model(tiny_cfg(32, 32, 2, 2).with_memory_channels(8), 405);
    perturb_zero_inits(&m_plain, &mut rng);
    let mut m_ckpt = clone_w(&m_plain);
    m_ckpt.set_grad_checkpoint(true);
    let (x_t, ctx, t, tau, act) = (
        randn([2, 3, 32, 32], 0.5, &mut rng),
        randn([2, 6, 32, 32], 0.5, &mut rng),
        t_f32(&[0.2, 0.7], [2]),
        t_f32(&[0.05, 0.15], [2]),
        t_u32(&[1, 3], [2]),
    );
    let run = |m: &FoloOmniModel| {
        let out = vel_step(m, &x_t, &ctx, &t, &tau, &act, None, None, true);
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
    let ((o_p, g_p), (o_c, g_c)) = (run(&m_plain), run(&m_ckpt));
    pairs_close(
        &[
            (&o_c.velocity, &o_p.velocity, "ckpt vel"),
            (o_c.memory_out.as_ref().unwrap(), o_p.memory_out.as_ref().unwrap(), "ckpt mem"),
            (&o_c.future_pyramid.as_ref().unwrap().f3, &o_p.future_pyramid.as_ref().unwrap().f3, "ckpt f3"),
        ],
        1e-5,
    );
    assert_grads_close(&m_ckpt, &g_c, &m_plain, &g_p, 1e-4, 1e-4, "ckpt");

    // 2. RolloutEngine fork/restore + cached perception context parity + LatentOmniModel.
    let mut engine = RolloutEngine::new(m_plain, SampleConfig::new(OdeSolver::Euler, 2), 99).unwrap();
    engine.reset_tensor(randn([1, 6, 32, 32], 0.5, &mut rng), Some(99)).unwrap();
    let _ = engine.step(&act_d(1)).unwrap();
    let snap = engine.state().clone();
    let s_a = engine.step(&act_d(2)).unwrap();
    engine.restore_state(snap.clone()).unwrap();
    assert_bits_eq(&s_a.frame, &engine.step(&act_d(2)).unwrap().frame, "restore");
    engine.restore_state(snap).unwrap();
    assert!(
        f32_vec(
            &s_a.frame
                .sub(&engine.step(&act_d(4)).unwrap().frame)
                .unwrap()
                .abs()
                .unwrap()
                .mean_all()
                .unwrap()
        )[0] > 1e-6
    );

    let mk_vae = |s| {
        WorldVae::new(WorldVaeConfig::new(4, 4).with_base_channels(16).with_groups(8), &mut Rng::seed(s))
            .unwrap()
    };
    let lat_omni = new_model(tiny_cfg(128, 128, 2, 2).with_latent(4, 4).with_o2o_head(true), 509);
    let latent = LatentOmniModel::new(lat_omni, mk_vae(508)).unwrap();
    let img = Image::new(128, 128, [96; 3]);
    assert!(
        latent.detect_image(&img, &NmsConfig::default(), 0.25).unwrap().len() <= 21
            && latent.omni().is_training()
    );
    assert!(
        latent
            .forward_vision(&Tensor::zeros_with([1, 3, 128, 128], DType::U8, Device::Cpu).unwrap())
            .is_err()
    );
    let mut lat_eng = RolloutEngine::new(latent, SampleConfig::new(OdeSolver::Euler, 1), 13).unwrap();
    lat_eng.reset_frames(&[img.clone(), img], Some(13)).unwrap();
    assert_eq!(lat_eng.step(&act_d(0)).unwrap().frame.dims(), [1, 3, 128, 128]);
    assert!(
        LatentOmniModel::new(new_model(tiny_cfg(128, 128, 2, 2).with_latent(8, 4), 512), mk_vae(513))
            .is_err()
    );
}

#[test]
fn io_round_trip_f16_sentinels_and_dfl_margin_decode() {
    let mut rng = Rng::seed(601);
    let cfg = tiny_cfg(32, 32, 3, 2)
        .with_class_names(vec!["a".into(), "b".into(), "c".into()])
        .with_memory_channels(8)
        .with_o2o_head(true);
    let model = new_model(cfg.clone(), 602);
    model.eval();
    let space = disc_space(5);
    let meta = OmniWeightsMeta::new(cfg.clone(), OdeSolver::Midpoint, 2, Some(space.clone())).unwrap();

    let (loaded, loaded_meta) = load_omni_weights_from_bytes(
        write_omni_weights_to_bytes(&model, &meta, Some(serde_json::json!({"map50": 0.91}))).unwrap(),
    )
    .unwrap();
    assert_eq!(loaded_meta, meta);
    assert!(!loaded.is_training());

    let dir = TestDir::new("omni-io");
    let (f32_path, f16_path) = (dir.path().join("model.folo"), dir.path().join("model_f16.folo"));
    save_omni_weights(&f32_path, &model, &meta, None).unwrap();
    assert_eq!(inspect_omni_meta(&f32_path).unwrap(), meta);
    let f32_file = FoloFile::open(&f32_path).unwrap();
    assert_eq!(
        (f32_file.task(), f32_file.as_custom_metadata().unwrap().dtype),
        (omni_task_kind(), FloatDType::F32)
    );
    let (disk_model, _) = load_omni_weights(&f32_path).unwrap();
    export_omni_f16(&f16_path, &model, &meta, None).unwrap();
    let (f16_model, _) = load_omni_weights(&f16_path).unwrap();
    assert_eq!(f16_model.weight_dtype(), DType::F32);
    {
        let _g = no_grad();
        let x = randn([1, 3, 32, 32], 0.5, &mut rng);
        let c0 = model.forward_vision(&x).unwrap().0.cls_raw;
        assert_bits_eq(&loaded.forward_vision(&x).unwrap().0.cls_raw, &c0, "bytes cls");
        assert_bits_eq(&disk_model.forward_vision(&x).unwrap().0.cls_raw, &c0, "disk cls");
        close(&f16_model.forward_vision(&x).unwrap().0.cls_raw, &c0, 5e-2, "f16 cls");
    }

    // Reject wrong task, bad spec, and missing/misshaped sentinel tensors.
    let wcfg = WorldModelConfig::new(WorldScale::TinyTest, [32, 32], 2, disc_act(5));
    let wbytes = write_world_weights_to_bytes(
        &FlowWorldModel::new(wcfg.clone(), &mut Rng::seed(603)).unwrap(),
        &WorldWeightsMeta::new(wcfg, OdeSolver::Euler, 2, None).unwrap(),
        None,
    )
    .unwrap();
    assert!(
        load_omni_weights_from_bytes(wbytes).is_err()
            && load_omni_weights_from_bytes(write_raw_omni_bytes(&meta, vec![])).is_err()
    );

    // dfl_margin=4 decode parity across eager, planned, temporal, and reflex + shrink vs dfl_margin=0.
    let cfg4 = tiny_cfg(32, 32, 2, 2).with_reg_max(4).with_iou_head(true).with_dfl_margin(4);
    let m4 = new_model(cfg4.clone(), 951);
    perturb_zero_inits(&m4, &mut Rng::seed(952));
    {
        let _ng = no_grad();
        let b_t =
            Tensor::from_vec((0..4).flat_map(|_| [-0.5f32, 0.5, -10.0, -10.0]).collect(), [16]).unwrap();
        for l in &m4.detect_head.levels {
            folo_nn::init::constant_(&l.box_branch.out.weight, 0.0).unwrap();
            l.box_branch.out.bias.as_ref().unwrap().copy_from(&b_t).unwrap();
            folo_nn::init::constant_(l.cls_branch.out.bias.as_ref().unwrap(), 2.0).unwrap();
        }
    }
    m4.eval();
    let imgs = test_images(32, 32, &[1, 2, 3, 4]);
    let nms = nms_conf_iou(0.25, 0.7);
    let (eager_cpu, _) =
        assert_dfl_margin_decode_parity(&m4, &imgs, &nms, 0.5, 1e-4, 1e-3, "3-level dfl_margin=4");
    assert!(
        eager_cpu
            .iter()
            .any(|d| d.bbox.x1 > 0.0 && d.bbox.x1 < 4.0 && d.bbox.width() > 1.0 && d.bbox.width() < 4.0)
    );
    let m0 = new_model(cfg4.with_dfl_margin(0), 951);
    for (dst, src) in m0.named_tensors().into_iter().zip(m4.named_tensors()) {
        copy_no_grad(&dst.tensor, &src.tensor);
    }
    m0.eval();
    assert!(m0.detect_image(&imgs[0], &nms, 0.5).unwrap()[0].bbox.width() > eager_cpu[0].bbox.width() + 7.5);
}
