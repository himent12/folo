//! Tests for `OmniRolloutEngine`, `TemporalDetectEngine`, `prev_n3` provenance,
//! `detect_head.has_iou_head` live toggle, GPU `ForwardPlans` replays, and `step_unconditioned`.

use folo_world::{RolloutEngine, TimeSchedule};

use super::*;

#[test]
fn omni_rollout_parity_fork_restore_unconditioned_and_latent() {
    let frames = test_images(32, 32, &[1, 2]);
    for (idx, (act_cfg, mem_ch, scfg, actions)) in [
        (disc_act(4), 0, SampleConfig::new(OdeSolver::Euler, 1), disc_acts(&[1, 3])),
        (
            disc_act(4),
            8,
            SampleConfig::new(OdeSolver::Euler, 3)
                .with_schedule(TimeSchedule::Cosine)
                .with_cfg_scale(1.8)
                .with_cfg_rescale(0.5),
            disc_acts(&[2, 0]),
        ),
        (
            cont_act(2),
            8,
            SampleConfig::new(OdeSolver::Midpoint, 2)
                .with_schedule(TimeSchedule::Shifted(1.5))
                .with_cfg_scale(1.5),
            vec![Action::Continuous(vec![0.4, -0.7]), Action::Continuous(vec![-0.2, 0.9])],
        ),
        (disc_act(4), 8, SampleConfig::new(OdeSolver::Heun, 2).with_cfg_scale(1.6), disc_acts(&[3, 0])),
    ]
    .into_iter()
    .enumerate()
    {
        let model = make_tiny_model(act_cfg.clone(), 2, mem_ch, false, 100 + idx as u64);
        let init_act = match &act_cfg {
            WorldActionConfig::Discrete { .. } => vec![act_d(0)],
            WorldActionConfig::Continuous { .. } => vec![Action::Continuous(vec![0.1, -0.1])],
        };
        let (mut w_eng, mut o_eng) = (
            RolloutEngine::new(clone_w(&model), scfg, 777).unwrap(),
            OmniRolloutEngine::new(model, scfg, 777).unwrap(),
        );
        w_eng.reset_frames_with_actions(&frames, &init_act, Some(777)).unwrap();
        o_eng.reset_frames_with_actions(&frames, &init_act, Some(777)).unwrap();
        for act in &actions {
            let (sw, so) = (w_eng.step(act).unwrap(), o_eng.step(act).unwrap());
            pairs_close(&[(&so.frame, &sw.frame, "frame"), (&so.raw_latent, &sw.raw_latent, "raw")], 1e-5);
            assert!(
                (so.reward().unwrap().unwrap() - sw.reward().unwrap().unwrap()).abs() < 1e-5
                    && so.future_pyramid.is_some()
            );
        }
    }

    // Fork/restore + validation + step_unconditioned CFG invariance + LatentOmniModel rollout.
    let mut eng = rollout_reset(make_tiny_model(disc_act(4), 2, 8, true, 202), &frames, 2, false, 99);
    let s1 = eng.step(&act_d(1)).unwrap();
    let nms = nms_conf(0.01);
    assert!(
        s1.anticipated_detections(eng.omni_model(), &nms, DEFAULT_IOU_FUSION_ALPHA)
            .unwrap()
            .iter()
            .all(|d| d.score.is_finite())
    );
    let snap = eng.fork_state();
    let run_a = eng.rollout(&disc_acts(&[2, 3])).unwrap();
    eng.restore_state(&snap).unwrap();
    for (a, b) in run_a.iter().zip(&eng.rollout(&disc_acts(&[2, 3])).unwrap()) {
        close(&a.frame, &b.frame, 0.0, "restore frame");
    }
    check_bad_cases(
        [
            set_fields!(snap.clone(); context = Tensor::zeros([1, 3, 32, 32])),
            set_fields!(snap.clone(); memory = None),
        ],
        |b| eng.restore_state(b),
    );

    let sc_base = SampleConfig::new(OdeSolver::Euler, 2);
    let (mut ua, mut ub) = (
        OmniRolloutEngine::new(clone_w(eng.model()), sc_base, 42).unwrap(),
        OmniRolloutEngine::new(clone_w(eng.model()), sc_base.with_cfg_scale(2.0).with_cfg_rescale(0.5), 42)
            .unwrap(),
    );
    ua.reset_frames(&frames, Some(42)).unwrap();
    ub.reset_frames(&frames, Some(42)).unwrap();
    close(
        &ua.step_unconditioned().unwrap().frame,
        &ub.step_unconditioned().unwrap().frame,
        0.0,
        "uncond cfg",
    );

    let mut lat_eng = rollout_eng(make_tiny_latent_model(205), 1, false, 17);
    assert!(lat_eng.set_sample_config(lat_eng.sample_config().with_color_feedback(true)).is_err());
    lat_eng.reset_frames(&test_images(128, 128, &[1, 2]), Some(17)).unwrap();
    let ls = lat_eng.step(&act_d(2)).unwrap();
    assert!(
        ls.frame.dims() == [1, 3, 128, 128]
            && ls.raw_latent.dims() == [1, 4, 32, 32]
            && ls.future_pyramid.is_some()
    );
}

#[test]
fn temporal_detect_stream_fusion_causal_memory_and_rollback() {
    let model_a = make_tiny_model(disc_act(4), 2, 8, true, 303);
    with_named_params(&model_a, |name, p| {
        if name.contains("detect_head.") && name.ends_with(".out.bias") && p.dims() == [3] {
            p.copy_from(&t_f32(&[0.6, 0.4, 0.2], [3])).unwrap();
        }
    });
    let nms = nms_conf(0.2);
    let (mut eng_f, mut eng_u) =
        (td_default(clone_w(&model_a), &nms), td_default(model_a, &nms).with_predictive_fusion(false));
    let [f0, f1, f2] = [10, 20, 30].map(|s| make_test_image(32, 32, s));
    assert!(eng_f.detect_next(&f0, None).is_err() && eng_f.anticipate(&[act_d(0)]).is_err());

    let (o0, o0_u) = (eng_f.reset(&f0, 42).unwrap(), eng_u.reset(&f0, 42).unwrap());
    assert!(!o0.used_prior && eng_f.pending_prior().is_some() && o0.detections == o0_u.detections);
    let (o1, o1_u) =
        (eng_f.detect_next(&f1, Some(&act_d(1))).unwrap(), eng_u.detect_next(&f1, Some(&act_d(1))).unwrap());
    assert!(o1.used_prior && !o1_u.used_prior && o1.detections != o1_u.detections);

    let pre = eng_f.rollout_state().clone();
    assert_eq!(eng_f.anticipate(&disc_acts(&[0, 1, 2])).unwrap().len(), 3);
    close(&eng_f.rollout_state().context, &pre.context, 0.0, "ant ctx");
    close(eng_f.rollout_state().memory.as_ref().unwrap(), pre.memory.as_ref().unwrap(), 0.0, "ant mem");

    // Causal memory parity vs OmniRolloutEngine + NaN rollback guard.
    let m = make_tiny_model(disc_act(4), 2, 8, false, 352);
    let mut rng = Rng::seed(362);
    with_named_params(&m, |name, p| {
        if name.contains("memory.") && name.ends_with(".weight") {
            p.copy_from(&randn(p.dims(), 0.25, &mut rng)).unwrap();
        }
    });
    m.eval();
    let mut td = td_default(clone_w(&m), &nms_conf(0.1));
    td.reset(&f0, 77).unwrap();
    td.detect_next(&f1, Some(&act_d(1))).unwrap();
    let mut ref_r =
        OmniRolloutEngine::new(m, TemporalDetectEngine::<FoloOmniModel>::default_sample_config(), 77)
            .unwrap();
    ref_r.reset_frames(std::slice::from_ref(&f0), Some(77)).unwrap();
    let _ = ref_r.step(&act_d(1)).unwrap();
    close(
        td.rollout_state().memory.as_ref().unwrap(),
        ref_r.state().memory.as_ref().unwrap(),
        1e-5,
        "causal h1",
    );

    let saved = td.rollout_state().clone();
    let p = find_param(td.model(), "dynamics.reward_done_head.done_out.bias");
    let old = f32_vec(&p);
    copy_no_grad(&p, &t_f32(&[f32::NAN, 0.0], [2]));
    assert!(td.detect_next(&f2, Some(&act_d(2))).is_err() && td.rollout_state().step == saved.step);
    copy_no_grad(&p, &t_f32(&old, [2]));
    assert!(td.detect_next(&make_test_image(16, 16, 4), Some(&act_d(2))).is_err());
}

#[test]
fn prev_n3_provenance_iou_head_toggle_and_gpu_rollout_replays() {
    let (m_a, m_b) =
        (make_tiny_model(disc_act(4), 2, 0, false, 710), make_tiny_model(disc_act(4), 2, 0, false, 711));
    let mut rng = Rng::seed(712);
    let (ctx_orig, ctx_alt) =
        (randn([1, 6, 32, 32], 0.5, &mut rng), Tensor::randn([1, 6, 32, 32], 0.5, 0.8, &mut rng));
    let mk_ro = |m: &FoloOmniModel, ctx: &Tensor| {
        let mut e = rollout_eng(clone_w(m), 1, true, 19);
        e.reset_tensor(ctx.clone(), Some(19)).unwrap();
        e
    };
    let step_fresh_a = mk_ro(&m_a, &ctx_alt).step(&act_d(2)).unwrap();
    let mut eng_a = mk_ro(&m_a, &ctx_orig);
    let snap = eng_a.fork_state();
    copy_no_grad(&snap.context, &ctx_alt);
    eng_a.restore_state(&snap).unwrap();
    close(&eng_a.step(&act_d(2)).unwrap().frame, &step_fresh_a.frame, 1e-6, "inplace ctx");

    let mut eng_b = rollout_eng(clone_w(&m_b), 1, true, 19);
    eng_b.restore_state(&mk_ro(&m_a, &ctx_orig).fork_state()).unwrap();
    close(
        &eng_b.step(&act_d(1)).unwrap().frame,
        &mk_ro(&m_b, &ctx_orig).step(&act_d(1)).unwrap().frame,
        1e-6,
        "cross-engine",
    );

    // Live has_iou_head toggle (CPU + GPU vision plan invalidation).
    let iou_m = new_model(tiny_disc_cfg([32, 32], 3, 2, 4).with_iou_head(true).with_o2o_head(false), 720);
    {
        let _ng = no_grad();
        for l in &iou_m.detect_head.levels {
            folo_nn::init::constant_(l.cls_branch.out.bias.as_ref().unwrap(), 3.0).unwrap();
            folo_nn::init::constant_(l.box_branch.iou_out.as_ref().unwrap().bias.as_ref().unwrap(), -12.0)
                .unwrap();
        }
    }
    iou_m.eval();
    let (img, nms) = (make_test_image(32, 32, 15), nms_conf(0.25));
    assert!(iou_m.detect_image(&img, &nms, 1.0).unwrap().is_empty());
    let mut cpu_tog = clone_w(&iou_m);
    cpu_tog.detect_head.has_iou_head = false;
    assert!(!cpu_tog.detect_image(&img, &nms, 1.0).unwrap().is_empty());

    let Some(dev) = gpu() else { return };
    let _gpu_guard = gpu_plan_lock();
    let mut g_iou = clone_eval_on(&iou_m, dev, DType::F32);
    for _ in 0..3 {
        assert!(g_iou.detect_image(&img, &nms, 1.0).unwrap().is_empty());
    }
    g_iou.detect_head.has_iou_head = false;
    assert!(!g_iou.detect_image(&img, &nms, 1.0).unwrap().is_empty());

    // GPU rollout CPU parity + color/motion feedback replay.
    let cpu_rm = make_tiny_model(disc_act(4), 2, 8, false, 405);
    let rcfg = SampleConfig::new(OdeSolver::Midpoint, 2).with_cfg_scale(1.5);
    let (mut c_eng, mut g_eng) = (
        OmniRolloutEngine::new(clone_w(&cpu_rm), rcfg, 555).unwrap(),
        OmniRolloutEngine::new(clone_eval_on(&cpu_rm, dev, DType::F32), rcfg, 555).unwrap(),
    );
    let rframes = test_images(32, 32, &[5, 6]);
    c_eng.reset_frames(&rframes, Some(555)).unwrap();
    g_eng.reset_frames(&rframes, Some(555)).unwrap();
    for a in disc_acts(&[0, 2, 1, 3]) {
        let (sc, sg) = (c_eng.step(&a).unwrap(), g_eng.step(&a).unwrap());
        pairs_close(
            &[
                (&sg.frame, &sc.frame, "gpu frame"),
                (&sg.future_pyramid.unwrap().f3, &sc.future_pyramid.unwrap().f3, "gpu f3"),
            ],
            6e-3,
        );
    }
    assert!(g_eng.plan_replays() >= 2, "refusal={:?}", g_eng.plan_refusal());

    let _guard = no_grad();
    let base = SampleConfig::new(OdeSolver::Euler, 1);
    let mut fb_eng = rollout_reset(clone_eval_on(&cpu_rm, dev, DType::F32), &rframes, 1, false, 329);
    for (i, cfg) in [base, base.with_color_feedback(true), base.with_motion_feedback(true)]
        .into_iter()
        .cycle()
        .take(9)
        .enumerate()
    {
        let prev = fb_eng.state().context.to_device(Device::Cpu).unwrap();
        let step = fb_eng.step_with_config(&act_d((i % 4) as u32), &cfg).unwrap();
        let expected =
            cfg.finish_frame(step.raw_latent.to_device(Device::Cpu).unwrap(), &prev, true).unwrap().0;
        assert_close(&step.frame, &expected, 2e-6, 0.0, "omni RGB feedback");
    }
    assert!(fb_eng.plan_replays() >= 3);
}
