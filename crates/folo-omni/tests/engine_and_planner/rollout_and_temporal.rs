//! Tests for `OmniRolloutEngine` (parity vs `folo_world::RolloutEngine`, fork/restore validation,
//! `anticipated_detections`, latent mode, GPU `ForwardPlans` replays, `prev_n3` provenance,
//! `detect_head.has_iou_head` live toggle) and `TemporalDetectEngine` (fusion toggle, O2O,
//! causal memory, `anticipate`, transactional rollback).

use folo_core::rng::Rng;
use folo_core::{DType, Tensor, no_grad, with_autocast};
use folo_data::world::Action;
use folo_nn::Module;
use folo_vision::model::v2::DEFAULT_IOU_FUSION_ALPHA;
use folo_vision::nms::NmsConfig;
use folo_world::{OdeSolver, RolloutEngine, SampleConfig, TimeSchedule, WorldActionConfig};

use folo_omni::{
    BatchedOmniRolloutEngine, FoloOmniModel, FuturePyramid, OmniRolloutEngine, TemporalDetectEngine,
};

use super::{
    assert_close, assert_dets_close, clone_eval_on, disc_acts, gpu, gpu_plan_lock, make_test_image,
    make_tiny_latent_model, make_tiny_model, sample_euler, tensor_max_abs, tiny_disc_cfg, with_named_params,
};

#[test]
fn gpu_rollout_replays_color_feedback_and_keeps_the_raw_endpoint() {
    let Some(dev) = gpu() else { return };
    let _lock = gpu_plan_lock();
    let _guard = no_grad();
    let model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 8, false, 476);
    let base = SampleConfig::new(OdeSolver::Euler, 1);
    let mut engine = OmniRolloutEngine::new(clone_eval_on(&model, dev, DType::F32), base, 329).unwrap();
    engine.reset_frames(&[make_test_image(32, 32, 19), make_test_image(32, 32, 20)], Some(329)).unwrap();
    let mut changed = false;
    // Keep the solve shape fixed after the initial memory warmup. Alternating
    // the option must select separate plans for otherwise identical state.
    let modes = [base, base.with_color_feedback(true), base.with_motion_feedback(true)];
    for (i, cfg) in modes.into_iter().cycle().take(13).enumerate() {
        let prev = engine.state().context.to_device(folo_core::Device::Cpu).unwrap();
        let step = engine.step_with_config(&Action::Discrete((i % 4) as u32), &cfg).unwrap();
        let raw = step.raw_latent.to_device(folo_core::Device::Cpu).unwrap();
        let expected = cfg.finish_frame(raw.clone(), &prev, true).unwrap().0;
        assert_close(&step.frame, &expected, 2e-6, 0., "omni RGB feedback");
        let last = engine.state().context.narrow(1, 3, 3).unwrap();
        assert_close(&last, &expected, 2e-6, 0., "omni next context");
        changed |= cfg.uses_rgb_feedback() && tensor_max_abs(&expected, &raw.clamp(-1., 1.).unwrap()) > 1e-5;
    }
    assert!(changed);
    assert!(engine.plan_replays() >= 6, "{:?}", engine.plan_refusal());
}

#[test]
fn omni_rollout_parity_fork_restore_validation_and_latent() {
    let cases = [
        (
            WorldActionConfig::Discrete { num_actions: 4 },
            0,
            SampleConfig::new(OdeSolver::Euler, 1),
            vec![Action::Discrete(1), Action::Discrete(3), Action::Discrete(0)],
        ),
        (
            WorldActionConfig::Discrete { num_actions: 4 },
            8,
            SampleConfig::new(OdeSolver::Euler, 3)
                .with_schedule(TimeSchedule::Cosine)
                .with_cfg_scale(1.8)
                .with_cfg_rescale(0.5),
            vec![Action::Discrete(2), Action::Discrete(0)],
        ),
        (
            WorldActionConfig::Continuous { dim: 2 },
            8,
            SampleConfig::new(OdeSolver::Midpoint, 2)
                .with_schedule(TimeSchedule::Shifted(1.5))
                .with_cfg_scale(1.5),
            vec![Action::Continuous(vec![0.4, -0.7]), Action::Continuous(vec![-0.2, 0.9])],
        ),
        (
            WorldActionConfig::Discrete { num_actions: 4 },
            8,
            SampleConfig::new(OdeSolver::Heun, 1),
            vec![Action::Discrete(1), Action::Discrete(2)],
        ),
        (
            WorldActionConfig::Discrete { num_actions: 4 },
            8,
            SampleConfig::new(OdeSolver::Heun, 2).with_cfg_scale(1.6),
            vec![Action::Discrete(3), Action::Discrete(0)],
        ),
    ];
    let frames = [make_test_image(32, 32, 1), make_test_image(32, 32, 2)];
    for (idx, (act_cfg, mem_ch, scfg, actions)) in cases.into_iter().enumerate() {
        let model = make_tiny_model(act_cfg.clone(), 2, mem_ch, false, 100 + idx as u64);
        let init_act = match &act_cfg {
            WorldActionConfig::Discrete { .. } => vec![Action::Discrete(0)],
            WorldActionConfig::Continuous { .. } => vec![Action::Continuous(vec![0.1, -0.1])],
        };
        let mut w_eng = RolloutEngine::new(model.clone_weights().unwrap(), scfg, 777).unwrap();
        let mut o_eng = OmniRolloutEngine::new(model, scfg, 777).unwrap();
        w_eng.reset_frames_with_actions(&frames, &init_act, Some(777)).unwrap();
        o_eng.reset_frames_with_actions(&frames, &init_act, Some(777)).unwrap();
        for act in &actions {
            let (sw, so) = (w_eng.step(act).unwrap(), o_eng.step(act).unwrap());
            assert_eq!(so.step, sw.step);
            assert_close(&so.frame, &sw.frame, 1e-5, 1e-5, "frame");
            assert_close(&so.raw_latent, &sw.raw_latent, 1e-5, 1e-5, "raw_latent");
            assert!((so.reward().unwrap().unwrap() - sw.reward().unwrap().unwrap()).abs() < 1e-5);
            assert!((so.done_prob().unwrap().unwrap() - sw.done_prob().unwrap().unwrap()).abs() < 1e-5);
            assert!(
                so.done().unwrap() == sw.done().unwrap()
                    && so.future_pyramid.is_some()
                    && so.frame_image_checked().unwrap().is_some()
            );
        }
    }

    // Fork/restore determinism + validation + anticipated_detections + latent
    let mut eng = OmniRolloutEngine::new(
        make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 8, true, 202),
        SampleConfig::new(OdeSolver::Euler, 2),
        99,
    )
    .unwrap();
    eng.reset_frames(&frames, Some(99)).unwrap();
    let s1 = eng.step(&Action::Discrete(1)).unwrap();
    let nms = NmsConfig { conf: 0.01, ..NmsConfig::default() };
    assert!(
        s1.anticipated_detections(eng.omni_model(), &nms, DEFAULT_IOU_FUSION_ALPHA)
            .unwrap()
            .iter()
            .all(|d| d.score.is_finite() && d.class < 3)
    );
    let snap = eng.fork_state();
    assert!(snap.step == 1 && snap.philox_counter == 1 && snap.last_future.is_some());
    let run_a = eng.rollout(&[Action::Discrete(2), Action::Discrete(3)]).unwrap();
    eng.restore_state(&snap).unwrap();
    let run_b = eng.rollout(&[Action::Discrete(2), Action::Discrete(3)]).unwrap();
    for (a, b) in run_a.iter().zip(&run_b) {
        assert_close(&a.frame, &b.frame, 0.0, 0.0, "restore frame");
        assert_close(
            &a.future_pyramid.as_ref().unwrap().f3,
            &b.future_pyramid.as_ref().unwrap().f3,
            0.0,
            0.0,
            "restore f3",
        );
    }

    let (mut b_ctx, mut b_dt, mut b_mem, mut b_fp) = (snap.clone(), snap.clone(), snap.clone(), snap.clone());
    b_ctx.context = Tensor::zeros([1, 3, 32, 32]);
    b_dt.context = snap.context.to_dtype(DType::F16).unwrap();
    b_mem.memory = None;
    let fp = snap.last_future.as_ref().unwrap();
    b_fp.last_future =
        Some(FuturePyramid { f3: Tensor::zeros([1, 1, 4, 4]), f4: fp.f4.clone(), f5: fp.f5.clone() });
    for bad in [&b_ctx, &b_dt, &b_mem, &b_fp] {
        assert!(eng.restore_state(bad).is_err());
    }

    let mut lat_eng =
        OmniRolloutEngine::new(make_tiny_latent_model(205), SampleConfig::new(OdeSolver::Euler, 1), 17)
            .unwrap();
    let unsupported = lat_eng.sample_config().with_color_feedback(true);
    assert!(lat_eng.set_sample_config(unsupported).is_err());
    assert!(!lat_eng.sample_config().color_feedback);
    lat_eng.reset_frames(&[make_test_image(128, 128, 1), make_test_image(128, 128, 2)], Some(17)).unwrap();
    let ls = lat_eng.step(&Action::Discrete(2)).unwrap();
    assert!(
        ls.frame.dims() == [1, 3, 128, 128]
            && ls.raw_latent.dims() == [1, 4, 32, 32]
            && ls.future_pyramid.is_some()
    );
    assert!(
        ls.anticipated_detections(lat_eng.omni_model(), &nms, DEFAULT_IOU_FUSION_ALPHA)
            .unwrap()
            .iter()
            .all(|d| d.score.is_finite() && d.class < 3)
    );
}

#[test]
fn temporal_detect_stream_fusion_causal_memory_and_rollback() {
    // 1. Streaming fusion toggle, O2O eval semantics, and non-mutating anticipate().
    let model_a = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 8, true, 303);
    with_named_params(&model_a, |name, p| {
        if name.contains("detect_head.") && name.ends_with(".out.bias") && p.dims() == [3] {
            p.copy_from(&Tensor::from_slice(&[0.6f32, 0.4, 0.2], [3]).unwrap()).unwrap();
        }
    });
    let nms = NmsConfig { conf: 0.2, ..NmsConfig::default() };
    let mut eng_f =
        TemporalDetectEngine::new(model_a.clone_weights().unwrap(), nms.clone(), DEFAULT_IOU_FUSION_ALPHA)
            .unwrap();
    let mut eng_u =
        TemporalDetectEngine::new(model_a.clone_weights().unwrap(), nms.clone(), DEFAULT_IOU_FUSION_ALPHA)
            .unwrap()
            .with_predictive_fusion(false);
    let mut eng_t = TemporalDetectEngine::new(model_a, nms.clone(), DEFAULT_IOU_FUSION_ALPHA).unwrap();
    let (f0, f1, f2) =
        (make_test_image(32, 32, 10), make_test_image(32, 32, 20), make_test_image(32, 32, 30));
    assert!(eng_f.detect_next(&f0, None).is_err() && eng_f.anticipate(&[Action::Discrete(0)]).is_err());

    let (o0, o0_u, o0_t) =
        (eng_f.reset(&f0, 42).unwrap(), eng_u.reset(&f0, 42).unwrap(), eng_t.reset(&f0, 42).unwrap());
    assert!(
        o0.frame_index == 0
            && !o0.used_prior
            && eng_f.pending_prior().is_some()
            && o0.reward.is_some()
            && o0.done_prob.is_some()
    );
    assert_eq!(o0.detections, eng_f.model().detect_image(&f0, &nms, DEFAULT_IOU_FUSION_ALPHA).unwrap());
    assert!(o0.detections == o0_u.detections && o0.detections == o0_t.detections);

    let (o1, o1_u, o1_t) = (
        eng_f.detect_next(&f1, Some(&Action::Discrete(1))).unwrap(),
        eng_u.detect_next(&f1, Some(&Action::Discrete(1))).unwrap(),
        eng_t.detect_next(&f1, Some(&Action::Discrete(1))).unwrap(),
    );
    assert!(
        o1.used_prior
            && !o1_u.used_prior
            && o1.detections == o1_t.detections
            && o1.detections != o1_u.detections
    );
    assert_eq!(o1_u.detections, eng_u.model().detect_image(&f1, &nms, DEFAULT_IOU_FUSION_ALPHA).unwrap());

    let pre = eng_f.rollout_state().clone();
    let fc = eng_f
        .anticipate(&[Action::Discrete(0), Action::Discrete(1), Action::Discrete(2), Action::Discrete(3)])
        .unwrap();
    assert!(
        fc.len() == 4
            && fc
                .iter()
                .enumerate()
                .all(|(i, s)| s.horizon == i + 1 && s.reward.is_some() && s.done_prob.is_some())
    );
    assert_eq!(
        (eng_f.rollout_state().step, eng_f.rollout_state().philox_counter),
        (pre.step, pre.philox_counter)
    );
    assert_close(&eng_f.rollout_state().context, &pre.context, 0.0, 0.0, "ant ctx");
    assert_close(
        eng_f.rollout_state().memory.as_ref().unwrap(),
        pre.memory.as_ref().unwrap(),
        0.0,
        0.0,
        "ant mem",
    );

    let (o2, o2_t) = (eng_f.detect_next(&f2, None).unwrap(), eng_t.detect_next(&f2, None).unwrap());
    assert!(
        o2.detections == o2_t.detections
            && o2.anticipated_detections == o2_t.anticipated_detections
            && o2.reward == o2_t.reward
            && o2.done_prob == o2_t.done_prob
    );

    // 2. Causal memory (no double ingest, action conditioning for context_len = 1 and 2).
    for ctx_len in [1usize, 2] {
        let m = make_tiny_model(
            WorldActionConfig::Discrete { num_actions: 4 },
            ctx_len,
            8,
            false,
            350 + ctx_len as u64,
        );
        let mut rng = Rng::seed(360 + ctx_len as u64);
        with_named_params(&m, |name, p| {
            if name.contains("cond_embed.") && name.ends_with(".weight") {
                p.copy_from(&p.mul_scalar(3.0).unwrap()).unwrap();
            } else if name.contains("memory.") && name.ends_with(".weight") {
                p.copy_from(&Tensor::randn(p.dims(), 0.0, 0.25, &mut rng)).unwrap();
            }
        });
        m.eval();
        let nms1 = NmsConfig { conf: 0.1, ..NmsConfig::default() };
        let (mut ea, mut eb, mut en) = (
            TemporalDetectEngine::new(m.clone_weights().unwrap(), nms1.clone(), DEFAULT_IOU_FUSION_ALPHA)
                .unwrap(),
            TemporalDetectEngine::new(m.clone_weights().unwrap(), nms1.clone(), DEFAULT_IOU_FUSION_ALPHA)
                .unwrap(),
            TemporalDetectEngine::new(m.clone_weights().unwrap(), nms1.clone(), DEFAULT_IOU_FUSION_ALPHA)
                .unwrap(),
        );
        for e in [&mut ea, &mut eb, &mut en] {
            let _ = e.reset(&f0, 77).unwrap();
        }
        let h0 = ea.rollout_state().memory.as_ref().unwrap();
        assert_close(h0, &Tensor::zeros_like(h0).unwrap(), 0.0, 0.0, "h0=0");
        let _ = ea.detect_next(&f1, Some(&Action::Discrete(1))).unwrap();
        let _ = eb.detect_next(&f1, Some(&Action::Discrete(3))).unwrap();
        let _ = en.detect_next(&f1, None).unwrap();
        let h1_a = ea.rollout_state().memory.as_ref().unwrap();
        assert!(tensor_max_abs(h1_a, eb.rollout_state().memory.as_ref().unwrap()) > 1e-4);
        assert!(tensor_max_abs(h1_a, en.rollout_state().memory.as_ref().unwrap()) > 1e-4);

        let mut ref_r =
            OmniRolloutEngine::new(m, TemporalDetectEngine::<FoloOmniModel>::default_sample_config(), 77)
                .unwrap();
        ref_r.reset_frames(std::slice::from_ref(&f0), Some(77)).unwrap();
        let _ = ref_r.step(&Action::Discrete(1)).unwrap();
        let h1_ref = ref_r.state().memory.as_ref().unwrap().clone();
        assert_close(h1_a, &h1_ref, 1e-5, 1e-5, "causal h1");
        let fc1 = ea.anticipate(&[Action::Discrete(2)]).unwrap();
        let mut st = ea.rollout_state().clone();
        st.memory = Some(h1_ref);
        ref_r.restore_state(&st).unwrap();
        let rs = ref_r.step(&Action::Discrete(2)).unwrap();
        assert_eq!(
            fc1[0].detections,
            rs.anticipated_detections(ref_r.omni_model(), &nms1, DEFAULT_IOU_FUSION_ALPHA).unwrap()
        );
        assert!((fc1[0].reward.unwrap() - rs.reward().unwrap().unwrap()).abs() < 1e-5);
    }

    // 3. Transactional rollback on late NaN done-logit error + OmniRolloutStep::done() NaN guard.
    let m_rb = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 8, false, 380);
    let nms_rb = NmsConfig { conf: 0.1, ..NmsConfig::default() };
    let mut er =
        TemporalDetectEngine::new(m_rb.clone_weights().unwrap(), nms_rb.clone(), DEFAULT_IOU_FUSION_ALPHA)
            .unwrap();
    let mut et =
        TemporalDetectEngine::new(m_rb.clone_weights().unwrap(), nms_rb, DEFAULT_IOU_FUSION_ALPHA).unwrap();
    let _ = er.reset(&f0, 55).unwrap();
    let _ = et.reset(&f0, 55).unwrap();
    let saved_state = er.rollout_state().clone();
    let set_done_bias = |m: &FoloOmniModel, vals: [f32; 2]| -> [f32; 2] {
        let _g = no_grad();
        let p = m
            .named_parameters()
            .into_iter()
            .find(|(n, _)| n.ends_with("reward_done_head.done_out.bias"))
            .unwrap()
            .1;
        let old = p.to_vec::<f32>().unwrap();
        p.copy_from(&Tensor::from_slice(&vals, [2]).unwrap()).unwrap();
        [old[0], old[1]]
    };
    let saved_bias = set_done_bias(er.model(), [f32::NAN, 0.0]);
    assert!(er.detect_next(&f1, Some(&Action::Discrete(2))).is_err());
    assert!(er.reset(&f2, 999).is_err());
    assert_eq!((er.rollout_state().seed, er.rollout_state().step), (55, saved_state.step));
    assert_close(&er.rollout_state().context, &saved_state.context, 0.0, 0.0, "rb ctx");
    set_done_bias(er.model(), saved_bias);
    assert!(er.detect_next(&make_test_image(16, 16, 4), Some(&Action::Discrete(2))).is_err());
    let (r1, t1) = (
        er.detect_next(&f1, Some(&Action::Discrete(2))).unwrap(),
        et.detect_next(&f1, Some(&Action::Discrete(2))).unwrap(),
    );
    assert!(r1.detections == t1.detections && r1.reward == t1.reward && r1.done_prob == t1.done_prob);

    let mut re = OmniRolloutEngine::new(m_rb, SampleConfig::new(OdeSolver::Euler, 1), 13).unwrap();
    re.reset_frames(&[f0, f1], Some(13)).unwrap();
    let mut st = re.step(&Action::Discrete(0)).unwrap();
    for bad in [[f32::NAN, 0.0], [0.0, f32::INFINITY]] {
        st.done_logits = Some(Tensor::from_slice(&bad, [1, 2]).unwrap());
        assert!(st.done().is_err());
    }
}

#[test]
fn prev_n3_provenance_iou_head_toggle_and_gpu_rollout_replays() {
    // 1. prev_n3 perception parity + provenance guards (mutated context, cross-engine, autocast reset, object_prior=false).
    let scfg = sample_euler(1, true);
    let m_a = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 0, false, 710);
    let m_b = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 0, false, 711);
    let mut rng = Rng::seed(712);
    let (ctx_orig, ctx_alt) = (
        Tensor::randn([1, 6, 32, 32], 0.0, 0.5, &mut rng),
        Tensor::randn([1, 6, 32, 32], 0.5, 0.8, &mut rng),
    );

    let full = m_a.extract_perception_context(&ctx_orig).unwrap();
    let prev_n3 =
        m_a.neck.forward(&m_a.encoder.forward(&ctx_orig.narrow(1, 0, 3).unwrap()).unwrap()).unwrap().n3;
    let cached = m_a.extract_perception_context_with_prev_n3(&ctx_orig, Some(&prev_n3)).unwrap();
    assert_close(&cached.delta_n3, &full.delta_n3, 1e-5, 1e-5, "prev_n3 delta_n3");

    let mut eng_a = OmniRolloutEngine::new(m_a.clone_weights().unwrap(), scfg, 19).unwrap();
    let mut fresh_a = OmniRolloutEngine::new(m_a.clone_weights().unwrap(), scfg, 19).unwrap();
    fresh_a.reset_tensor(ctx_alt.clone(), Some(19)).unwrap();
    let step_fresh_a = fresh_a.step(&Action::Discrete(2)).unwrap();

    // Replaced context + in-place mutated context both invalidate prev_n3_tag.
    eng_a.reset_tensor(ctx_orig.clone(), Some(19)).unwrap();
    let mut mut_snap = eng_a.fork_state();
    mut_snap.context = ctx_alt.clone();
    eng_a.restore_state(&mut_snap).unwrap();
    assert_close(
        &eng_a.step(&Action::Discrete(2)).unwrap().frame,
        &step_fresh_a.frame,
        1e-6,
        1e-6,
        "replaced ctx",
    );

    eng_a.reset_tensor(ctx_orig.clone(), Some(19)).unwrap();
    let ip_snap = eng_a.fork_state();
    {
        let _ng = no_grad();
        ip_snap.context.copy_from(&ctx_alt).unwrap();
    }
    eng_a.restore_state(&ip_snap).unwrap();
    assert_close(
        &eng_a.step(&Action::Discrete(2)).unwrap().frame,
        &step_fresh_a.frame,
        1e-6,
        1e-6,
        "inplace ctx",
    );

    // Cross-engine restore & broadcast ignore Engine A's prev_n3.
    eng_a.reset_tensor(ctx_orig.clone(), Some(19)).unwrap();
    let snap_a = eng_a.fork_state();
    let mut eng_b = OmniRolloutEngine::new(m_b.clone_weights().unwrap(), scfg, 19).unwrap();
    eng_b.restore_state(&snap_a).unwrap();
    let mut fresh_b = OmniRolloutEngine::new(m_b.clone_weights().unwrap(), scfg, 19).unwrap();
    fresh_b.reset_tensor(ctx_orig.clone(), Some(19)).unwrap();
    let step_bf = fresh_b.step(&Action::Discrete(1)).unwrap();
    assert_close(
        &eng_b.step(&Action::Discrete(1)).unwrap().frame,
        &step_bf.frame,
        1e-6,
        1e-6,
        "cross-engine",
    );
    let mut bat_b = BatchedOmniRolloutEngine::new(m_b, scfg, 2, 19).unwrap();
    bat_b.reset_from_rollout_state(&snap_a).unwrap();
    assert_close(
        &bat_b
            .step_batch(&[Action::Discrete(1), Action::Discrete(1)])
            .unwrap()
            .frames
            .unwrap()
            .narrow(0, 0, 1)
            .unwrap(),
        &step_bf.frame,
        1e-6,
        1e-6,
        "cross-engine bat",
    );

    // Autocast reset preserves F32 prev_n3.
    let (mut e_ac, mut e_no) = (
        OmniRolloutEngine::new(m_a.clone_weights().unwrap(), scfg, 19).unwrap(),
        OmniRolloutEngine::new(m_a.clone_weights().unwrap(), scfg, 19).unwrap(),
    );
    with_autocast(true, || e_ac.reset_tensor(ctx_orig.clone(), Some(19))).unwrap();
    e_no.reset_tensor(ctx_orig.clone(), Some(19)).unwrap();
    let (s_ac, s_no) = (e_ac.step(&Action::Discrete(3)).unwrap(), e_no.step(&Action::Discrete(3)).unwrap());
    assert_eq!(s_ac.frame.dtype(), DType::F32);
    assert_close(&s_ac.frame, &s_no.frame, 0.0, 0.0, "autocast reset");

    // object_prior=false TemporalDetectEngine anticipate works cleanly.
    let np_m =
        FoloOmniModel::new(tiny_disc_cfg([32, 32], 3, 2, 4).with_object_prior(false), &mut Rng::seed(715))
            .unwrap();
    let mut td_np = TemporalDetectEngine::new(np_m, NmsConfig::default(), DEFAULT_IOU_FUSION_ALPHA).unwrap();
    let _ = td_np.reset(&make_test_image(32, 32, 1), 7).unwrap();
    let _ = td_np.detect_next(&make_test_image(32, 32, 2), Some(&Action::Discrete(1))).unwrap();
    assert_eq!(td_np.anticipate(&disc_acts(&[0, 2])).unwrap().len(), 2);

    // 2. Live detect_head.has_iou_head toggle (CPU + GPU vision_plans key isolation).
    let iou_m = FoloOmniModel::new(
        tiny_disc_cfg([32, 32], 3, 2, 4).with_iou_head(true).with_o2o_head(false),
        &mut Rng::seed(720),
    )
    .unwrap();
    {
        let _ng = no_grad();
        for l in &iou_m.detect_head.levels {
            folo_nn::init::constant_(l.cls_branch.out.bias.as_ref().unwrap(), 3.0).unwrap();
            folo_nn::init::constant_(l.box_branch.iou_out.as_ref().unwrap().bias.as_ref().unwrap(), -12.0)
                .unwrap();
        }
    }
    iou_m.eval();
    let img = make_test_image(32, 32, 15);
    let nms = NmsConfig { conf: 0.25, ..NmsConfig::default() };
    assert!(iou_m.detect_image(&img, &nms, 1.0).unwrap().is_empty());
    let mut cpu_tog = iou_m.clone_weights().unwrap();
    cpu_tog.detect_head.has_iou_head = false;
    assert!(!cpu_tog.detect_image(&img, &nms, 1.0).unwrap().is_empty());

    let Some(dev) = gpu() else { return };
    let _gpu_guard = gpu_plan_lock();
    let mut g_iou = clone_eval_on(&iou_m, dev, DType::F32);
    for _ in 0..3 {
        assert!(g_iou.detect_image(&img, &nms, 1.0).unwrap().is_empty());
    }
    assert_eq!(g_iou.vision_plan_replays(), 1);
    g_iou.detect_head.has_iou_head = false;
    g_iou.set_vision_plans_enabled(false);
    let eager_no_iou = g_iou.detect_image(&img, &nms, 1.0).unwrap();
    assert!(!eager_no_iou.is_empty());
    g_iou.set_vision_plans_enabled(true);
    for _ in 0..2 {
        let _ = g_iou.detect_image(&img, &nms, 1.0).unwrap();
    }
    let plan_no_iou = g_iou.detect_image(&img, &nms, 1.0).unwrap();
    assert_eq!(g_iou.vision_plan_replays(), 2);
    assert_dets_close(&plan_no_iou, &eager_no_iou, 1e-4, 1e-3, "toggled iou plan");

    // 3. GPU OmniRolloutEngine Midpoint+CFG parity & 100% plan replays.
    let cpu_rm = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 8, false, 405);
    let rcfg = SampleConfig::new(OdeSolver::Midpoint, 2).with_cfg_scale(1.5);
    let (mut c_eng, mut g_eng) = (
        OmniRolloutEngine::new(cpu_rm.clone_weights().unwrap(), rcfg, 555).unwrap(),
        OmniRolloutEngine::new(clone_eval_on(&cpu_rm, dev, DType::F32), rcfg, 555).unwrap(),
    );
    let rframes = [make_test_image(32, 32, 5), make_test_image(32, 32, 6)];
    c_eng.reset_frames(&rframes, Some(555)).unwrap();
    g_eng.reset_frames(&rframes, Some(555)).unwrap();
    for a in [Action::Discrete(0), Action::Discrete(2), Action::Discrete(1), Action::Discrete(3)] {
        let (sc, sg) = (c_eng.step(&a).unwrap(), g_eng.step(&a).unwrap());
        assert_close(&sg.frame, &sc.frame, 6e-3, 6e-3, "gpu rollout frame");
        assert_close(
            &sg.future_pyramid.as_ref().unwrap().f3,
            &sc.future_pyramid.as_ref().unwrap().f3,
            6e-3,
            6e-3,
            "gpu f3",
        );
        assert!((sg.reward().unwrap().unwrap() - sc.reward().unwrap().unwrap()).abs() < 2e-2);
    }
    assert_eq!(g_eng.plan_replays(), 2, "refusal={:?}", g_eng.plan_refusal());
    let _ = g_eng.step(&Action::Discrete(1)).unwrap();
    assert_eq!(g_eng.plan_replays(), 3);
}

#[test]
fn omni_rollout_step_unconditioned_modes_cfg_and_memory() {
    let frames2 = [make_test_image(32, 32, 3), make_test_image(32, 32, 4)];
    let frames1 = [make_test_image(32, 32, 3)];

    // 1. Both context_len == 1 and context_len == 2, discrete and continuous, with memory_channels == 8.
    for (idx, (act_cfg, ctx_len)) in [
        (WorldActionConfig::Discrete { num_actions: 4 }, 1usize),
        (WorldActionConfig::Discrete { num_actions: 4 }, 2usize),
        (WorldActionConfig::Continuous { dim: 2 }, 1usize),
        (WorldActionConfig::Continuous { dim: 2 }, 2usize),
    ]
    .into_iter()
    .enumerate()
    {
        let model = make_tiny_model(act_cfg.clone(), ctx_len, 8, true, 900 + idx as u64);
        let cfg_base = SampleConfig::new(OdeSolver::Euler, 2);
        let cfg_high = cfg_base.with_cfg_scale(2.0).with_cfg_rescale(0.5);
        let mut eng_a = OmniRolloutEngine::new(model.clone_weights().unwrap(), cfg_base, 42).unwrap();
        let mut eng_b = OmniRolloutEngine::new(model, cfg_high, 42).unwrap();
        let f_slice: &[folo_data::Image] = if ctx_len == 1 { &frames1 } else { &frames2 };
        eng_a.reset_frames(f_slice, Some(42)).unwrap();
        eng_b.reset_frames(f_slice, Some(42)).unwrap();

        let sa = eng_a.step_unconditioned().unwrap();
        let sb = eng_b.step_unconditioned().unwrap();
        // Unconditioned steps ignore cfg_scale and cfg_rescale, so both outputs are bit-identical.
        assert_close(&sa.frame, &sb.frame, 0.0, 0.0, "uncond cfg invariance");
        assert!(sa.future_pyramid.is_some());
        assert!(eng_a.state().memory.is_some());

        // Invalid SampleConfig (NaN cfg_scale) must still be rejected before overriding cfg_scale.
        let mut bad_cfg = cfg_base;
        bad_cfg.cfg_scale = f32::NAN;
        assert!(eng_a.step_unconditioned_with_config(&bad_cfg).is_err());

        // Interleaving conditioned step() and step_unconditioned() shifts a null action token cleanly.
        let act = match act_cfg {
            WorldActionConfig::Discrete { .. } => Action::Discrete(1),
            WorldActionConfig::Continuous { .. } => Action::Continuous(vec![0.5, -0.25]),
        };
        let sc = eng_a.step(&act).unwrap();
        let su = eng_a.step_unconditioned().unwrap();
        assert_eq!((sc.step, su.step), (2, 3));
        assert!(su.frame_image_checked().unwrap().is_some());
        if ctx_len == 2 {
            // Verify the latest action-history slot is the null token (num_actions for discrete;
            // trailing mask bit 0.0 for continuous).
            match act_cfg {
                WorldActionConfig::Discrete { num_actions } => {
                    let ah = eng_a.state().action_history.to_vec::<u32>().unwrap();
                    assert_eq!(ah[1], num_actions as u32, "latest discrete slot must be null token");
                    assert_eq!(ah[0], 1, "previous discrete slot must retain conditioned action");
                }
                WorldActionConfig::Continuous { dim } => {
                    let ah = eng_a.state().action_history.to_vec::<f32>().unwrap();
                    let stride = dim + 1;
                    assert_eq!(ah[stride + dim], 0.0, "latest continuous mask must be 0.0 (null)");
                    assert_eq!(ah[dim], 1.0, "previous continuous mask must retain 1.0");
                }
            }
        }
    }
}
