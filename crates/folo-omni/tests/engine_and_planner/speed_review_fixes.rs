//! Regression tests covering Round 1 dual-review findings on PR #1007:
//! 1. 1-step Midpoint & Heun `TemporalDetectEngine` parity with full sampler (CPU + GPU).
//! 2. Stateless (`memory_channels = 0`) `emit_anticipated = false` + `prev_action = None` keeps
//!    predictive fusion active and matches `emit_anticipated = true` (CPU + GPU).
//! 3. Live in-place `copy_from` writes to `fork_state().context` invalidate `broadcast_root_tag`
//!    and `prev_n3_tag` directly in `step_batch` and `select_branches` (no `restore_state` needed).
//! 4. Mutating `object_prior.cond_fc2` weights between frames invalidates `prev_prepared_prior`
//!    cache on CPU and GPU planned `TemporalDetectEngine`.
//! 5. Zero `detect_head.strides` returns `OmniError::Invalid` instead of panicking on GPU/CPU.
//! 6. GPU `TemporalDetectEngine` candidate overflow on both current & anticipated heads
//!    simultaneously (> 1,024 candidates each) matches eager parity via single tail-only readback.

use folo_core::rng::Rng;
use folo_core::{Device, Tensor, no_grad};
use folo_data::world::Action;
use folo_nn::Module;
use folo_vision::model::v2::DEFAULT_IOU_FUSION_ALPHA;
use folo_vision::nms::NmsConfig;
use folo_world::{OdeSolver, SampleConfig, WorldActionConfig};

use folo_omni::{
    BatchedOmniRolloutEngine, FoloOmniModel, OmniError, OmniModelConfig, OmniRolloutEngine, OmniScale,
    TemporalDetectEngine, sample_next_frame_omni,
};

use crate::speed_parity::assert_dets_close;
use crate::{assert_close, gpu, gpu_plan_lock, make_test_image, make_tiny_model, perturb_zero_inits};

#[test]
fn one_step_midpoint_and_heun_temporal_detect_parity_cpu_and_gpu() {
    let base = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 8, false, 951);
    {
        let _ng = no_grad();
        for (name, p) in base.named_parameters() {
            if name.contains("detect_head.cls.") && name.ends_with(".out.bias") {
                folo_nn::init::constant_(&p, 1.2).unwrap();
            }
        }
    }
    base.eval();

    let nms = NmsConfig { conf: 0.25, iou: 0.45, ..NmsConfig::default() };
    let frames = [make_test_image(32, 32, 5), make_test_image(32, 32, 11), make_test_image(32, 32, 17)];

    for solver in [OdeSolver::Midpoint, OdeSolver::Heun] {
        let scfg = SampleConfig::new(solver, 1).with_deterministic_init(true);

        // CPU: verify TemporalDetectEngine's anticipated_detections, reward, done_prob, pending_prior
        // match direct `sample_next_frame_omni` on frame 0 and frame 1!
        let m_cpu = base.clone_weights().unwrap();
        let mut td =
            TemporalDetectEngine::with_sample_config(m_cpu, scfg, nms.clone(), DEFAULT_IOU_FUSION_ALPHA)
                .unwrap();
        let r0 = td.reset(&frames[0], 42).unwrap();
        let state0 = td.rollout_state().clone();
        let z0 = Tensor::zeros_with([1, 3, 32, 32], folo_core::DType::F32, Device::Cpu).unwrap();
        let null_act = Tensor::from_slice(&[4u32, 4u32], [1, 2]).unwrap();
        let ref0 = sample_next_frame_omni(
            td.model(),
            &state0.context,
            &null_act,
            &z0,
            state0.memory.as_ref(),
            None,
            &scfg,
            true,
        )
        .unwrap();
        let ref_fp0 = ref0.future_pyramid.as_ref().unwrap();
        let got_fp0 = td.pending_prior().unwrap();
        assert_close(&got_fp0.f3, &ref_fp0.f3, 1e-5, 1e-5, &format!("cpu {solver:?} reset f3"));
        assert_close(&got_fp0.f4, &ref_fp0.f4, 1e-5, 1e-5, &format!("cpu {solver:?} reset f4"));
        assert_close(&got_fp0.f5, &ref_fp0.f5, 1e-5, 1e-5, &format!("cpu {solver:?} reset f5"));

        // Ensure Midpoint actually evaluates at t=0.5 (different from 1-step Euler at t=0.0!).
        if solver == OdeSolver::Midpoint {
            let euler_cfg = SampleConfig::new(OdeSolver::Euler, 1).with_deterministic_init(true);
            let euler0 = sample_next_frame_omni(
                td.model(),
                &state0.context,
                &null_act,
                &z0,
                state0.memory.as_ref(),
                None,
                &euler_cfg,
                true,
            )
            .unwrap();
            let diff = got_fp0
                .f3
                .sub(&euler0.future_pyramid.unwrap().f3)
                .unwrap()
                .abs()
                .unwrap()
                .max_all()
                .unwrap()
                .to_device(Device::Cpu)
                .unwrap()
                .to_vec::<f32>()
                .unwrap()[0];
            assert!(diff > 1e-4, "1-step Midpoint prior must differ from 1-step Euler (diff={diff})");
        }

        let ref_dets0 = td
            .model()
            .decode_future_head_eval(ref_fp0, [32, 32])
            .unwrap()
            .detections(&nms, DEFAULT_IOU_FUSION_ALPHA)
            .unwrap()
            .pop()
            .unwrap();
        assert_dets_close(
            &r0.anticipated_detections,
            &ref_dets0,
            1e-5,
            1e-4,
            &format!("cpu {solver:?} reset ant_dets"),
        );

        let d1 = td.detect_next(&frames[1], None).unwrap();
        let state1 = td.rollout_state().clone();
        // Live memory after prev_action=None must match ref0.memory (from t=0.5 for Midpoint)!
        assert_close(
            state1.memory.as_ref().unwrap(),
            ref0.memory.as_ref().unwrap(),
            1e-5,
            1e-5,
            &format!("cpu {solver:?} step1 live memory"),
        );
        let ref1 = sample_next_frame_omni(
            td.model(),
            &state1.context,
            &null_act,
            &z0,
            state1.memory.as_ref(),
            None,
            &scfg,
            true,
        )
        .unwrap();
        assert_close(
            &td.pending_prior().unwrap().f3,
            &ref1.future_pyramid.as_ref().unwrap().f3,
            1e-5,
            1e-5,
            &format!("cpu {solver:?} step1 f3"),
        );
        let ref_rew1 = folo_world::symexp_f32(ref1.reward.unwrap().to_vec::<f32>().unwrap()[0]);
        assert!((d1.reward.unwrap() - ref_rew1).abs() < 1e-5);
    }

    // GPU: planned vs eager parity for 1-step Midpoint & Heun with recurrent memory!
    let Some(dev) = gpu() else { return };
    let _gpu_guard = gpu_plan_lock();
    for solver in [OdeSolver::Midpoint, OdeSolver::Heun] {
        let scfg = SampleConfig::new(solver, 1).with_deterministic_init(true);
        let mut m_plan = base.clone_weights().unwrap();
        let mut m_eager = base.clone_weights().unwrap();
        m_plan.to_device(dev).unwrap();
        m_eager.to_device(dev).unwrap();
        m_plan.eval();
        m_eager.eval();

        let mut td_plan =
            TemporalDetectEngine::with_sample_config(m_plan, scfg, nms.clone(), DEFAULT_IOU_FUSION_ALPHA)
                .unwrap();
        let mut td_eager =
            TemporalDetectEngine::with_sample_config(m_eager, scfg, nms.clone(), DEFAULT_IOU_FUSION_ALPHA)
                .unwrap();
        td_eager.set_plans_enabled(false);

        let _ = td_plan.reset(&frames[0], 42).unwrap();
        let _ = td_eager.reset(&frames[0], 42).unwrap();

        for (step_idx, act) in [None, Some(Action::Discrete(1)), None].iter().enumerate() {
            let f = &frames[(step_idx + 1) % frames.len()];
            let op = td_plan.detect_next(f, act.as_ref()).unwrap();
            let oe = td_eager.detect_next(f, act.as_ref()).unwrap();
            assert_eq!(op.used_prior, oe.used_prior);
            assert_dets_close(
                &op.detections,
                &oe.detections,
                1e-4,
                1e-3,
                &format!("gpu {solver:?} step {step_idx} dets"),
            );
            assert_dets_close(
                &op.anticipated_detections,
                &oe.anticipated_detections,
                1e-4,
                1e-3,
                &format!("gpu {solver:?} step {step_idx} ant_dets"),
            );
            assert!((op.reward.unwrap() - oe.reward.unwrap()).abs() < 1e-4);
            assert!((op.done_prob.unwrap() - oe.done_prob.unwrap()).abs() < 1e-4);
            assert_close(
                &td_plan.pending_prior().unwrap().f3,
                &td_eager.pending_prior().unwrap().f3,
                1e-4,
                1e-4,
                &format!("gpu {solver:?} step {step_idx} pending_prior f3"),
            );
            assert_close(
                td_plan.rollout_state().memory.as_ref().unwrap(),
                td_eager.rollout_state().memory.as_ref().unwrap(),
                1e-4,
                1e-4,
                &format!("gpu {solver:?} step {step_idx} memory"),
            );
        }
    }
}

#[test]
fn stateless_emit_anticipated_false_with_none_action_keeps_predictive_fusion_cpu_and_gpu() {
    // memory_channels == 0 (stateless model)!
    let base = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 0, false, 952);
    {
        let _ng = no_grad();
        for (name, p) in base.named_parameters() {
            if name.contains("detect_head.cls.") && name.ends_with(".out.bias") {
                folo_nn::init::constant_(&p, 1.2).unwrap();
            }
        }
    }
    base.eval();

    let nms = NmsConfig { conf: 0.25, iou: 0.45, ..NmsConfig::default() };
    let frames: Vec<_> = (0..5).map(|i| make_test_image(32, 32, 30 + i as u8)).collect();

    // CPU parity: emit_anticipated = false vs emit_anticipated = true with prev_action = None.
    let mut td_true =
        TemporalDetectEngine::new(base.clone_weights().unwrap(), nms.clone(), DEFAULT_IOU_FUSION_ALPHA)
            .unwrap();
    let mut td_false =
        TemporalDetectEngine::new(base.clone_weights().unwrap(), nms.clone(), DEFAULT_IOU_FUSION_ALPHA)
            .unwrap()
            .with_emit_anticipated(false);

    let _ = td_true.reset(&frames[0], 11).unwrap();
    let _ = td_false.reset(&frames[0], 11).unwrap();
    for (i, frame) in frames.iter().enumerate().skip(1) {
        let ot = td_true.detect_next(frame, None).unwrap();
        let of = td_false.detect_next(frame, None).unwrap();
        assert!(ot.used_prior, "cpu step {i}: emit_ant=true must use prior");
        assert!(of.used_prior, "cpu step {i}: stateless emit_ant=false with None must still use prior");
        assert!(of.anticipated_detections.is_empty());
        assert_dets_close(
            &of.detections,
            &ot.detections,
            1e-5,
            1e-4,
            &format!("cpu stateless emit_ant=false vs true step {i}"),
        );
    }

    // GPU planned parity: emit_anticipated = false vs emit_anticipated = true with prev_action = None.
    let Some(dev) = gpu() else { return };
    let _gpu_guard = gpu_plan_lock();
    let mut m_true = base.clone_weights().unwrap();
    let mut m_false = base.clone_weights().unwrap();
    m_true.to_device(dev).unwrap();
    m_false.to_device(dev).unwrap();
    m_true.eval();
    m_false.eval();

    let mut gd_true = TemporalDetectEngine::new(m_true, nms.clone(), DEFAULT_IOU_FUSION_ALPHA).unwrap();
    let mut gd_false = TemporalDetectEngine::new(m_false, nms.clone(), DEFAULT_IOU_FUSION_ALPHA)
        .unwrap()
        .with_emit_anticipated(false);

    let _ = gd_true.reset(&frames[0], 11).unwrap();
    let _ = gd_false.reset(&frames[0], 11).unwrap();
    for (i, frame) in frames.iter().enumerate().skip(1) {
        let ot = gd_true.detect_next(frame, None).unwrap();
        let of = gd_false.detect_next(frame, None).unwrap();
        assert!(ot.used_prior);
        assert!(of.used_prior, "gpu step {i}: stateless emit_ant=false with None must still use prior");
        assert!(of.anticipated_detections.is_empty());
        assert_dets_close(
            &of.detections,
            &ot.detections,
            1e-4,
            1e-3,
            &format!("gpu stateless emit_ant=false vs true step {i}"),
        );
    }
    assert!(
        gd_false.plan_replays() >= 2,
        "gpu stateless emit_ant=false expected >=2 replays, got {} (refusal={:?})",
        gd_false.plan_replays(),
        gd_false.plan_refusal()
    );
}

#[test]
fn live_context_mutation_invalidates_broadcast_root_and_prev_n3_without_restore() {
    const B: usize = 4;
    let base = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 8, false, 953);
    let scfg = SampleConfig::new(OdeSolver::Euler, 1).with_deterministic_init(true);
    let frames = [make_test_image(32, 32, 3), make_test_image(32, 32, 9)];
    let acts = [Action::Discrete(0), Action::Discrete(1), Action::Discrete(2), Action::Discrete(3)];
    let alt_cpu = Tensor::randn([B, 6, 32, 32], 0.2, 0.8, &mut Rng::seed(954));

    let run_device = |dev: Device, tol: f32| {
        let mut m1 = base.clone_weights().unwrap();
        let mut m2 = base.clone_weights().unwrap();
        let mut m_ref = base.clone_weights().unwrap();
        if !dev.is_cpu() {
            m1.to_device(dev).unwrap();
            m2.to_device(dev).unwrap();
            m_ref.to_device(dev).unwrap();
        }
        m1.eval();
        m2.eval();
        m_ref.eval();

        let alt = if dev.is_cpu() { alt_cpu.clone() } else { alt_cpu.to_device(dev).unwrap() };

        // Case A: live in-place copy_from to `fork_state().context` followed DIRECTLY by `step_batch`.
        let mut eng_direct = BatchedOmniRolloutEngine::new(m1, scfg, B, 77).unwrap();
        eng_direct.reset_broadcast(&frames, &[], Some(77)).unwrap();
        {
            let _ng = no_grad();
            let live_alias = eng_direct.fork_state();
            live_alias.context.copy_from(&alt).unwrap();
        }
        let s_direct = eng_direct.step_batch(&acts).unwrap();

        let mut eng_ref = BatchedOmniRolloutEngine::new(m_ref, scfg, B, 77).unwrap();
        eng_ref.set_plans_enabled(false);
        eng_ref.reset_tensor(alt.clone(), Some(77)).unwrap();
        let s_ref = eng_ref.step_batch(&acts).unwrap();

        assert_close(
            s_direct.frames.as_ref().unwrap(),
            s_ref.frames.as_ref().unwrap(),
            tol,
            tol,
            &format!("{dev:?} direct live copy_from -> step_batch frame"),
        );
        assert_close(
            s_direct.reward_tensor.as_ref().unwrap(),
            s_ref.reward_tensor.as_ref().unwrap(),
            tol,
            tol,
            &format!("{dev:?} direct live copy_from -> step_batch reward"),
        );

        // Case B: live in-place copy_from followed DIRECTLY by `select_branches(&[0, 1, 2, 3])`
        // (distinct lanes -> must NOT launder stale `broadcast_root = true`!) and then `step_batch`.
        let mut eng_sel = BatchedOmniRolloutEngine::new(m2, scfg, B, 77).unwrap();
        eng_sel.reset_broadcast(&frames, &[], Some(77)).unwrap();
        {
            let _ng = no_grad();
            let live_alias = eng_sel.fork_state();
            live_alias.context.copy_from(&alt).unwrap();
        }
        eng_sel.select_branches(&[0, 1, 2, 3]).unwrap();
        let s_sel = eng_sel.step_batch(&acts).unwrap();

        assert_close(
            s_sel.frames.as_ref().unwrap(),
            s_ref.frames.as_ref().unwrap(),
            tol,
            tol,
            &format!("{dev:?} live copy_from -> select_branches -> step_batch frame"),
        );
        assert_close(
            s_sel.reward_tensor.as_ref().unwrap(),
            s_ref.reward_tensor.as_ref().unwrap(),
            tol,
            tol,
            &format!("{dev:?} live copy_from -> select_branches -> step_batch reward"),
        );

        // Case C: single-stream OmniRolloutEngine live in-place `copy_from` invalidates `prev_n3`.
        let mut ms1 = base.clone_weights().unwrap();
        let mut ms_ref = base.clone_weights().unwrap();
        if !dev.is_cpu() {
            ms1.to_device(dev).unwrap();
            ms_ref.to_device(dev).unwrap();
        }
        ms1.eval();
        ms_ref.eval();
        let alt1 = alt.narrow(0, 0, 1).unwrap().contiguous().unwrap();
        let mut r_live = OmniRolloutEngine::new(ms1, scfg, 77).unwrap();
        let mut r_ref = OmniRolloutEngine::new(ms_ref, scfg, 77).unwrap();
        r_ref.set_plans_enabled(false);
        r_live.reset_frames(&frames, Some(77)).unwrap();
        {
            let _ng = no_grad();
            let snap = r_live.fork_state();
            snap.context.copy_from(&alt1).unwrap();
        }
        r_ref.reset_tensor(alt1, Some(77)).unwrap();
        let o_live = r_live.step(&Action::Discrete(2)).unwrap();
        let o_ref = r_ref.step(&Action::Discrete(2)).unwrap();
        assert_close(&o_live.frame, &o_ref.frame, tol, tol, &format!("{dev:?} rollout live copy_from"));
    };

    run_device(Device::Cpu, 1e-5);
    if let Some(dev) = gpu() {
        let _gpu_guard = gpu_plan_lock();
        run_device(dev, 1e-4);
    }
}

#[test]
fn prev_prepared_prior_invalidates_on_object_prior_weight_mutation_cpu_and_gpu() {
    let base = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 8, false, 955);
    {
        let _ng = no_grad();
        for (name, p) in base.named_parameters() {
            if name.contains("detect_head.cls.") && name.ends_with(".out.bias") {
                folo_nn::init::constant_(&p, 1.2).unwrap();
            }
        }
    }
    base.eval();

    let nms = NmsConfig { conf: 0.25, iou: 0.45, ..NmsConfig::default() };
    let frames = [make_test_image(32, 32, 2), make_test_image(32, 32, 8)];
    let act = Action::Discrete(1);

    let mutate_cond_fc2 = |model: &FoloOmniModel| {
        let _ng = no_grad();
        let inj = model.object_prior.as_ref().expect("object_prior enabled");
        let w = &inj.cond_fc2.weight;
        let delta = Tensor::full_with(w.dims(), 0.75, w.dtype(), w.device()).unwrap();
        let updated = w.add(&delta).unwrap();
        w.copy_from(&updated).unwrap();
    };

    let run_device = |dev: Device, score_tol: f32, box_tol: f32, mem_tol: f32| {
        let mut m_mut = base.clone_weights().unwrap();
        let mut m_fresh = base.clone_weights().unwrap();
        let mut m_unmut = base.clone_weights().unwrap();
        if !dev.is_cpu() {
            m_mut.to_device(dev).unwrap();
            m_fresh.to_device(dev).unwrap();
            m_unmut.to_device(dev).unwrap();
        }
        m_mut.eval();
        m_fresh.eval();
        m_unmut.eval();

        // Engine 1: reset BEFORE weight mutation, then mutate `object_prior.cond_fc2` in-place via
        // `engine.model()`, then call `detect_next`.
        let mut td_mut = TemporalDetectEngine::new(m_mut, nms.clone(), DEFAULT_IOU_FUSION_ALPHA)
            .unwrap()
            .with_emit_anticipated(false);
        let _ = td_mut.reset(&frames[0], 33).unwrap();
        mutate_cond_fc2(td_mut.model());
        let out_mut = td_mut.detect_next(&frames[1], Some(&act)).unwrap();

        // Engine 2 (reference): mutate `object_prior.cond_fc2` BEFORE `reset`, so `prev_prepared_prior`
        // is computed fresh from the mutated weights.
        mutate_cond_fc2(&m_fresh);
        let mut td_fresh = TemporalDetectEngine::new(m_fresh, nms.clone(), DEFAULT_IOU_FUSION_ALPHA)
            .unwrap()
            .with_emit_anticipated(false);
        td_fresh.set_plans_enabled(false);
        let _ = td_fresh.reset(&frames[0], 33).unwrap();
        let out_fresh = td_fresh.detect_next(&frames[1], Some(&act)).unwrap();

        // Engine 3 (control): unmutated weights, to confirm the mutation actually changes live memory!
        let mut td_unmut = TemporalDetectEngine::new(m_unmut, nms.clone(), DEFAULT_IOU_FUSION_ALPHA)
            .unwrap()
            .with_emit_anticipated(false);
        let _ = td_unmut.reset(&frames[0], 33).unwrap();
        let _ = td_unmut.detect_next(&frames[1], Some(&act)).unwrap();

        let mem_diff = td_mut
            .rollout_state()
            .memory
            .as_ref()
            .unwrap()
            .sub(td_unmut.rollout_state().memory.as_ref().unwrap())
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_device(Device::Cpu)
            .unwrap()
            .to_vec::<f32>()
            .unwrap()[0];
        assert!(
            mem_diff > 1e-4,
            "{dev:?}: cond_fc2 mutation must affect transition memory (diff={mem_diff})"
        );

        assert_close(
            td_mut.rollout_state().memory.as_ref().unwrap(),
            td_fresh.rollout_state().memory.as_ref().unwrap(),
            mem_tol,
            mem_tol,
            &format!("{dev:?} mutated cond_fc2 memory parity"),
        );
        assert_dets_close(
            &out_mut.detections,
            &out_fresh.detections,
            score_tol,
            box_tol,
            &format!("{dev:?} mutated cond_fc2 detections parity"),
        );
    };

    run_device(Device::Cpu, 1e-5, 1e-4, 1e-5);
    if let Some(dev) = gpu() {
        let _gpu_guard = gpu_plan_lock();
        run_device(dev, 1e-4, 1e-3, 1e-4);
    }
}

#[test]
fn zero_detect_head_stride_returns_invalid_error_without_panicking() {
    let mut model = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 0, false, 956);
    model.detect_head.strides[1] = 0;
    let img = make_test_image(32, 32, 1);
    let nms = NmsConfig { conf: 0.25, iou: 0.45, ..NmsConfig::default() };

    let err_cpu = model.detect_image(&img, &nms, DEFAULT_IOU_FUSION_ALPHA).unwrap_err();
    assert!(matches!(err_cpu, OmniError::Invalid(_)), "CPU expected OmniError::Invalid, got {err_cpu:?}");

    let Some(dev) = gpu() else { return };
    let _gpu_guard = gpu_plan_lock();
    model.to_device(dev).unwrap();
    model.eval();

    let err_gpu = model.detect_image(&img, &nms, DEFAULT_IOU_FUSION_ALPHA).unwrap_err();
    assert!(matches!(err_gpu, OmniError::Invalid(_)), "GPU expected OmniError::Invalid, got {err_gpu:?}");

    // Also confirm `detect_image` fallback path (conf = 0.0 -> `forward_vision_eval_u8_planned`)
    // and `TemporalDetectEngine` reject zero strides cleanly without panicking.
    let nms_zero = NmsConfig { conf: 0.0, iou: 0.45, ..NmsConfig::default() };
    let err_gpu_fallback = model.detect_image(&img, &nms_zero, DEFAULT_IOU_FUSION_ALPHA).unwrap_err();
    assert!(matches!(err_gpu_fallback, OmniError::Invalid(_)));

    let mut td = TemporalDetectEngine::new(model, nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();
    let err_td = td.reset(&img, 1).unwrap_err();
    assert!(matches!(err_td, OmniError::Invalid(_)));
}

#[test]
fn gpu_temporal_detect_dual_head_candidate_overflow_parity() {
    let Some(dev) = gpu() else { return };
    let _gpu_guard = gpu_plan_lock();

    // 256x256 -> 32^2 + 16^2 + 8^2 = 1344 anchors > OMNI_CANDIDATE_READBACK (1024), so raising
    // cls bias + setting `conf = 1e-4` forces BOTH current and anticipated heads to overflow 1024!
    let mut rng = Rng::seed(958);
    let cfg = OmniModelConfig::new(
        OmniScale::TinyTest,
        [256, 256],
        3,
        2,
        WorldActionConfig::Discrete { num_actions: 4 },
    )
    .with_class_names(vec!["a".into(), "b".into(), "c".into()])
    .with_memory_channels(4)
    .with_reward_done(true)
    .with_object_prior(true)
    .with_predictive_fusion(true)
    .with_o2o_head(false);
    let base = FoloOmniModel::new(cfg, &mut rng).unwrap();
    perturb_zero_inits(&base, &mut rng);
    {
        let _ng = no_grad();
        for (name, p) in base.named_parameters() {
            if name.contains("detect_head.cls.") && name.ends_with(".out.bias") {
                folo_nn::init::constant_(&p, 2.5).unwrap();
            }
        }
    }
    base.eval();

    let mut m_plan = base.clone_weights().unwrap();
    let mut m_eager = base.clone_weights().unwrap();
    m_plan.to_device(dev).unwrap();
    m_eager.to_device(dev).unwrap();
    m_plan.eval();
    m_eager.eval();

    let nms = NmsConfig { conf: 1e-4, iou: 0.45, max_det: 2000, ..NmsConfig::default() };
    let frames = [
        make_test_image(256, 256, 1),
        make_test_image(256, 256, 2),
        make_test_image(256, 256, 3),
        make_test_image(256, 256, 4),
    ];

    let mut td_plan = TemporalDetectEngine::new(m_plan, nms.clone(), DEFAULT_IOU_FUSION_ALPHA).unwrap();
    let mut td_eager = TemporalDetectEngine::new(m_eager, nms.clone(), DEFAULT_IOU_FUSION_ALPHA).unwrap();
    td_eager.set_plans_enabled(false);

    let _ = td_plan.reset(&frames[0], 9).unwrap();
    let _ = td_eager.reset(&frames[0], 9).unwrap();

    for (i, frame) in frames.iter().enumerate().skip(1) {
        let act = Action::Discrete((i % 4) as u32);
        let op = td_plan.detect_next(frame, Some(&act)).unwrap();
        let oe = td_eager.detect_next(frame, Some(&act)).unwrap();
        assert!(!op.detections.is_empty());
        assert!(!op.anticipated_detections.is_empty());
        assert_dets_close(
            &op.detections,
            &oe.detections,
            1e-4,
            1e-3,
            &format!("dual overflow step {i} detections"),
        );
        assert_dets_close(
            &op.anticipated_detections,
            &oe.anticipated_detections,
            1e-4,
            1e-3,
            &format!("dual overflow step {i} anticipated_detections"),
        );
    }
    assert!(
        td_plan.plan_replays() >= 1,
        "dual overflow must still run on GPU ForwardPlans (replays={}, refusal={:?})",
        td_plan.plan_replays(),
        td_plan.plan_refusal()
    );
}
