//! Parity, regression, and GPU `ForwardPlans` replay tests for `OmniReflexRunner`,
//! `broadcast_root` perception sharing & live context mutation guards, `TemporalDetectEngine`
//! decoder-skip / `emit_anticipated=false` / Midpoint & Heun / `cond_fc2` invalidation / dual-head
//! candidate overflow, F16 `PredictiveFusionGate`, zero stride error handling, and `Nano` `B=16`
//! `BatchedOmniRolloutEngine` + `future_head_plans`.

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::world::Action;
use folo_nn::Module;
use folo_vision::model::v2::DEFAULT_IOU_FUSION_ALPHA;
use folo_vision::nms::{NmsConfig, NmsKind};
use folo_world::{OdeSolver, SampleConfig, WorldActionConfig};

use folo_omni::{
    BatchedOmniRolloutEngine, FoloOmniModel, OmniError, OmniModelConfig, OmniReflexRunner, OmniRolloutEngine,
    OmniScale, TemporalDetectEngine, sample_next_frame_omni,
};

use super::{
    assert_close, assert_dets_close, boost_cls_bias, clone_eval_on, gpu, gpu_plan_lock, gpu_supports_f16,
    make_test_image, make_tiny_model, max_and_mean_abs_diff, perturb_zero_inits, tensor_max_abs,
};

#[test]
fn reflex_runner_class_cutoffs_and_quality_boundaries_gpu() {
    let Some(dev) = gpu() else { return };
    let _lock = gpu_plan_lock();
    let frame = make_test_image(32, 32, 1);

    // 1. Replay tracks changes to per-class extraction floor.
    let model = clone_eval_on(
        &make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 0, false, 79),
        dev,
        DType::F32,
    );
    let mut nms = NmsConfig { conf: 0.99, ..NmsConfig::default() };
    let mut planned = OmniReflexRunner::new(nms.clone(), 0.0).unwrap();
    let mut reference = OmniReflexRunner::new(nms.clone(), 0.0).unwrap();
    reference.set_plans_enabled(false);
    let mut counts = Vec::new();
    for cutoff in [0.95, 1e-6, 0.95] {
        nms.per_class_conf = Some([(0, cutoff), (1, cutoff), (2, cutoff)].into());
        planned.set_nms_config(nms.clone());
        reference.set_nms_config(nms.clone());
        let expected = reference.step(&model, None, &frame).unwrap();
        let before = planned.plan_replays();
        for _ in 0..3 {
            assert_dets_close(
                &planned.step(&model, None, &frame).unwrap().detections,
                &expected.detections,
                1e-4,
                1e-4,
                "cutoff",
            );
        }
        assert!(planned.plan_replays() > before, "refusal={:?}", planned.plan_refusal());
        counts.push(expected.detections.len());
    }
    assert!(counts[0] < counts[1] && counts[0] == counts[2]);

    // 2. Eager quality scores preserved at class boundaries (subnormal IoU, inclusive cutoff, SoftLinear NaN).
    let _ng = no_grad();
    for (iou_bias, alpha, cutoff, kind, inclusive, want_score) in [
        (-90.0, 0.01, 0.15, NmsKind::Standard, false, 0.2047),
        (f32::from_bits(0xbff9_1396), 1.0, 0.125, NmsKind::Standard, true, 0.125),
        (0.0, 0.5, 0.4, NmsKind::SoftLinear, false, 0.5),
    ] {
        let mut m = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 0, kind.is_soft(), 79);
        if kind.is_soft() {
            assert!(m.detect_head.o2o_cls.take().is_some());
        }
        let class = u32::from(kind.is_soft());
        for level in &m.detect_head.levels {
            let (cls, iou) = (&level.cls_branch.out, level.box_branch.iou_out.as_ref().unwrap());
            folo_nn::init::constant_(&cls.weight, 0.0).unwrap();
            let mut logits = vec![0.0, 0.0, -5.0];
            if kind.is_soft() {
                logits[0] = f32::NAN;
            }
            let bias = cls.bias.as_ref().unwrap();
            bias.copy_from(&Tensor::from_vec(logits, bias.dims()).unwrap()).unwrap();
            folo_nn::init::constant_(&iou.weight, 0.0).unwrap();
            folo_nn::init::constant_(iou.bias.as_ref().unwrap(), iou_bias).unwrap();
        }
        m.to_device(dev).unwrap();
        let nms = NmsConfig {
            conf: 0.7,
            per_class_conf: Some([(class, cutoff)].into()),
            nms_kind: kind,
            conf_inclusive: inclusive,
            ..Default::default()
        };
        let mut pl = OmniReflexRunner::new(nms.clone(), alpha).unwrap();
        let mut rf = OmniReflexRunner::new(nms, alpha).unwrap();
        rf.set_plans_enabled(false);
        let exp = rf.step(&m, None, &frame).unwrap();
        assert!(
            !exp.detections.is_empty()
                && exp.detections[0].class == class
                && (exp.detections[0].score - want_score).abs() < 1e-4
        );
        for _ in 0..3 {
            assert_dets_close(
                &pl.step(&m, None, &frame).unwrap().detections,
                &exp.detections,
                0.0,
                0.0,
                "boundary",
            );
        }
    }
}

#[test]
fn broadcast_root_parity_live_context_tamper_and_gpu_f32_f16() {
    const B: usize = 4;
    let base = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 8, false, 901);
    let scfg = SampleConfig::new(OdeSolver::Euler, 2).with_deterministic_init(true);
    let frames = [make_test_image(32, 32, 3), make_test_image(32, 32, 7)];
    let acts0 = [Action::Discrete(0), Action::Discrete(1), Action::Discrete(2), Action::Discrete(3)];
    let acts1 = [Action::Discrete(3), Action::Discrete(2), Action::Discrete(0), Action::Discrete(1)];

    // 1. CPU broadcast_root vs tiled reset_tensor across steps + restore.
    let mut eb = BatchedOmniRolloutEngine::new(base.clone_weights().unwrap(), scfg, B, 77).unwrap();
    let mut er = BatchedOmniRolloutEngine::new(base.clone_weights().unwrap(), scfg, B, 77).unwrap();
    eb.reset_broadcast(&frames, &[], Some(77)).unwrap();
    let root = eb.fork_state();
    er.reset_tensor(root.context.clone(), Some(77)).unwrap();
    let (s0b, s0r) = (eb.step_batch(&acts0).unwrap(), er.step_batch(&acts0).unwrap());
    assert_close(s0b.frames.as_ref().unwrap(), s0r.frames.as_ref().unwrap(), 1e-5, 1e-5, "bcast s0");
    assert_close(
        s0b.reward_tensor.as_ref().unwrap(),
        s0r.reward_tensor.as_ref().unwrap(),
        1e-5,
        1e-5,
        "bcast rew",
    );
    assert_close(
        eb.step_batch(&acts1).unwrap().frames.as_ref().unwrap(),
        er.step_batch(&acts1).unwrap().frames.as_ref().unwrap(),
        1e-5,
        1e-5,
        "bcast s1",
    );
    eb.restore_state(&root).unwrap();
    assert_close(
        eb.step_batch(&acts0).unwrap().frames.as_ref().unwrap(),
        s0r.frames.as_ref().unwrap(),
        1e-5,
        1e-5,
        "bcast restored",
    );

    // 2. Live in-place context copy_from without restore_state invalidates broadcast_root & prev_n3 on CPU & GPU.
    let sc1 = SampleConfig::new(OdeSolver::Euler, 1).with_deterministic_init(true);
    let alt_cpu = Tensor::randn([B, 6, 32, 32], 0.2, 0.8, &mut Rng::seed(954));
    let check_tamper = |dev: Device, tol: f32| {
        let alt = if dev.is_cpu() { alt_cpu.clone() } else { alt_cpu.to_device(dev).unwrap() };
        let mut e_ref =
            BatchedOmniRolloutEngine::new(clone_eval_on(&base, dev, DType::F32), sc1, B, 77).unwrap();
        e_ref.set_plans_enabled(false);
        e_ref.reset_tensor(alt.clone(), Some(77)).unwrap();
        let s_ref = e_ref.step_batch(&acts0).unwrap();

        for do_select in [false, true] {
            let mut e =
                BatchedOmniRolloutEngine::new(clone_eval_on(&base, dev, DType::F32), sc1, B, 77).unwrap();
            e.reset_broadcast(&frames, &[], Some(77)).unwrap();
            {
                let _ng = no_grad();
                e.fork_state().context.copy_from(&alt).unwrap();
            }
            if do_select {
                e.select_branches(&[0, 1, 2, 3]).unwrap();
            }
            let s = e.step_batch(&acts0).unwrap();
            assert_close(
                s.frames.as_ref().unwrap(),
                s_ref.frames.as_ref().unwrap(),
                tol,
                tol,
                "tamper frame",
            );
            assert_close(
                s.reward_tensor.as_ref().unwrap(),
                s_ref.reward_tensor.as_ref().unwrap(),
                tol,
                tol,
                "tamper rew",
            );
        }
        let alt1 = alt.narrow(0, 0, 1).unwrap().contiguous().unwrap();
        let mut r_live = OmniRolloutEngine::new(clone_eval_on(&base, dev, DType::F32), sc1, 77).unwrap();
        let mut r_ref = OmniRolloutEngine::new(clone_eval_on(&base, dev, DType::F32), sc1, 77).unwrap();
        r_ref.set_plans_enabled(false);
        r_live.reset_frames(&frames, Some(77)).unwrap();
        {
            let _ng = no_grad();
            r_live.fork_state().context.copy_from(&alt1).unwrap();
        }
        r_ref.reset_tensor(alt1, Some(77)).unwrap();
        assert_close(
            &r_live.step(&Action::Discrete(2)).unwrap().frame,
            &r_ref.step(&Action::Discrete(2)).unwrap().frame,
            tol,
            tol,
            "single tamper",
        );
    };
    check_tamper(Device::Cpu, 1e-5);

    let Some(dev) = gpu() else { return };
    let _gpu_guard = gpu_plan_lock();
    check_tamper(dev, 1e-4);

    // 3. GPU F32 & F16 broadcast_root planned vs eager parity & replays.
    for (dt, tol) in [(DType::F32, 1e-4f32), (DType::F16, 8e-2)] {
        if dt == DType::F16 && !gpu_supports_f16(dev) {
            continue;
        }
        let mut gb = BatchedOmniRolloutEngine::new(clone_eval_on(&base, dev, dt), scfg, B, 77).unwrap();
        let mut gr = BatchedOmniRolloutEngine::new(clone_eval_on(&base, dev, dt), scfg, B, 77).unwrap();
        gr.set_plans_enabled(false);
        gb.reset_broadcast(&frames, &[], Some(77)).unwrap();
        let groot = gb.fork_state();
        for _ in 0..3 {
            gb.restore_state(&groot).unwrap();
            gr.reset_tensor(groot.context.clone(), Some(77)).unwrap();
            let (b0, r0) = (gb.step_batch(&acts0).unwrap(), gr.step_batch(&acts0).unwrap());
            let (b1, r1) = (gb.step_batch(&acts1).unwrap(), gr.step_batch(&acts1).unwrap());
            for (a, b) in [
                (b0.frames.as_ref().unwrap(), r0.frames.as_ref().unwrap()),
                (b1.frames.as_ref().unwrap(), r1.frames.as_ref().unwrap()),
            ] {
                assert_close(a, b, tol, tol, "gpu bcast");
                if dt == DType::F16 {
                    assert!(max_and_mean_abs_diff(a, b).1 <= 1e-2);
                }
            }
        }
        assert!(gb.plan_replays() >= 4, "refusal={:?}", gb.plan_refusal());
    }
}

#[test]
fn temporal_detect_plans_ant_toggle_solvers_weight_inval_and_overflow() {
    let base = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 8, false, 910);
    boost_cls_bias(&base, 1.2);
    base.eval();
    let nms = NmsConfig { conf: 0.25, iou: 0.45, ..NmsConfig::default() };
    let frames: Vec<_> = (0..6).map(|i| make_test_image(32, 32, 20 + i as u8)).collect();
    let acts = [
        Action::Discrete(0),
        Action::Discrete(2),
        Action::Discrete(1),
        Action::Discrete(3),
        Action::Discrete(0),
    ];

    // 1. CPU emit_anticipated=false matches emit_anticipated=true for stateful (fusion T/F) and stateless (None action).
    for (mem_ch, fusion) in [(8usize, true), (8, false), (0, true)] {
        let m = if mem_ch == 8 {
            base.clone_weights().unwrap()
        } else {
            let s = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 0, false, 952);
            boost_cls_bias(&s, 1.2);
            s.eval();
            s
        };
        let mut td_f =
            TemporalDetectEngine::new(m.clone_weights().unwrap(), nms.clone(), DEFAULT_IOU_FUSION_ALPHA)
                .unwrap()
                .with_predictive_fusion(fusion);
        let mut td_n = TemporalDetectEngine::new(m, nms.clone(), DEFAULT_IOU_FUSION_ALPHA)
            .unwrap()
            .with_predictive_fusion(fusion)
            .with_emit_anticipated(false);
        let (rf, rn) = (td_f.reset(&frames[0], 55).unwrap(), td_n.reset(&frames[0], 55).unwrap());
        assert_dets_close(&rn.detections, &rf.detections, 1e-5, 1e-4, "reset");
        assert!(rn.anticipated_detections.is_empty() && rn.reward.is_none());
        for (i, a) in acts.iter().enumerate() {
            let act_opt = if mem_ch == 0 { None } else { Some(a) };
            let (of, on) = (
                td_f.detect_next(&frames[i + 1], act_opt).unwrap(),
                td_n.detect_next(&frames[i + 1], act_opt).unwrap(),
            );
            assert!(
                on.used_prior == of.used_prior && on.anticipated_detections.is_empty() && on.reward.is_none()
            );
            assert_dets_close(&on.detections, &of.detections, 1e-5, 1e-4, "step");
        }
        if mem_ch == 8 {
            let (of, on) =
                (td_f.detect_next(&frames[0], None).unwrap(), td_n.detect_next(&frames[0], None).unwrap());
            assert!(on.used_prior == fusion && on.used_prior == of.used_prior);
            assert_dets_close(&on.detections, &of.detections, 1e-5, 1e-4, "none act");
        }
    }

    // 2. 1-step Midpoint & Heun TemporalDetectEngine CPU parity vs sample_next_frame_omni.
    let z0 = Tensor::zeros([1, 3, 32, 32]);
    let null_act = Tensor::from_slice(&[4u32, 4u32], [1, 2]).unwrap();
    for solver in [OdeSolver::Midpoint, OdeSolver::Heun] {
        let sc = SampleConfig::new(solver, 1).with_deterministic_init(true);
        let mut td = TemporalDetectEngine::with_sample_config(
            base.clone_weights().unwrap(),
            sc,
            nms.clone(),
            DEFAULT_IOU_FUSION_ALPHA,
        )
        .unwrap();
        let _ = td.reset(&frames[0], 42).unwrap();
        let st0 = td.rollout_state().clone();
        let ref0 = sample_next_frame_omni(
            td.model(),
            &st0.context,
            &null_act,
            &z0,
            st0.memory.as_ref(),
            None,
            &sc,
            true,
        )
        .unwrap();
        assert_close(
            &td.pending_prior().unwrap().f3,
            &ref0.future_pyramid.as_ref().unwrap().f3,
            1e-5,
            1e-5,
            "solver f3",
        );
        let _ = td.detect_next(&frames[1], None).unwrap();
        assert_close(
            td.rollout_state().memory.as_ref().unwrap(),
            ref0.memory.as_ref().unwrap(),
            1e-5,
            1e-5,
            "solver mem",
        );
    }

    // 3. Zero detect_head stride returns OmniError::Invalid cleanly on CPU & GPU.
    let mut bad_stride = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 0, false, 956);
    bad_stride.detect_head.strides[1] = 0;
    assert!(matches!(
        bad_stride.detect_image(&frames[0], &nms, DEFAULT_IOU_FUSION_ALPHA),
        Err(OmniError::Invalid(_))
    ));

    // 4. Mutating object_prior.cond_fc2 invalidates prev_prepared_prior cache.
    let mutate_fc2 = |m: &FoloOmniModel| {
        let _ng = no_grad();
        let w = &m.object_prior.as_ref().unwrap().cond_fc2.weight;
        w.copy_from(&w.add(&Tensor::full_with(w.dims(), 0.75, w.dtype(), w.device()).unwrap()).unwrap())
            .unwrap();
    };
    let check_fc2 = |dev: Device, stol: f32, btol: f32, mtol: f32| {
        let mut td_mut = TemporalDetectEngine::new(
            clone_eval_on(&base, dev, DType::F32),
            nms.clone(),
            DEFAULT_IOU_FUSION_ALPHA,
        )
        .unwrap()
        .with_emit_anticipated(false);
        let _ = td_mut.reset(&frames[0], 33).unwrap();
        mutate_fc2(td_mut.model());
        let o_mut = td_mut.detect_next(&frames[1], Some(&Action::Discrete(1))).unwrap();

        let m_fr = clone_eval_on(&base, dev, DType::F32);
        mutate_fc2(&m_fr);
        let mut td_fr = TemporalDetectEngine::new(m_fr, nms.clone(), DEFAULT_IOU_FUSION_ALPHA)
            .unwrap()
            .with_emit_anticipated(false);
        td_fr.set_plans_enabled(false);
        let _ = td_fr.reset(&frames[0], 33).unwrap();
        let o_fr = td_fr.detect_next(&frames[1], Some(&Action::Discrete(1))).unwrap();

        let mut td_un = TemporalDetectEngine::new(
            clone_eval_on(&base, dev, DType::F32),
            nms.clone(),
            DEFAULT_IOU_FUSION_ALPHA,
        )
        .unwrap()
        .with_emit_anticipated(false);
        let _ = td_un.reset(&frames[0], 33).unwrap();
        let _ = td_un.detect_next(&frames[1], Some(&Action::Discrete(1))).unwrap();
        assert!(
            tensor_max_abs(
                td_mut.rollout_state().memory.as_ref().unwrap(),
                td_un.rollout_state().memory.as_ref().unwrap()
            ) > 1e-4
        );
        assert_close(
            td_mut.rollout_state().memory.as_ref().unwrap(),
            td_fr.rollout_state().memory.as_ref().unwrap(),
            mtol,
            mtol,
            "fc2 mem",
        );
        assert_dets_close(&o_mut.detections, &o_fr.detections, stol, btol, "fc2 dets");
    };
    check_fc2(Device::Cpu, 1e-5, 1e-4, 1e-5);

    let Some(dev) = gpu() else { return };
    let _gpu_guard = gpu_plan_lock();
    check_fc2(dev, 1e-4, 1e-3, 1e-4);

    // GPU zero-stride error guard
    bad_stride.to_device(dev).unwrap();
    bad_stride.eval();
    assert!(matches!(
        bad_stride.detect_image(&frames[0], &nms, DEFAULT_IOU_FUSION_ALPHA),
        Err(OmniError::Invalid(_))
    ));
    assert!(matches!(
        bad_stride.detect_image(
            &frames[0],
            &NmsConfig { conf: 0.0, ..nms.clone() },
            DEFAULT_IOU_FUSION_ALPHA
        ),
        Err(OmniError::Invalid(_))
    ));
    assert!(matches!(
        TemporalDetectEngine::new(bad_stride, nms.clone(), DEFAULT_IOU_FUSION_ALPHA)
            .unwrap()
            .reset(&frames[0], 1),
        Err(OmniError::Invalid(_))
    ));

    // 5. GPU TemporalDetectEngine F32 & F16 planned vs eager across (fusion, emit_ant) + Midpoint/Heun.
    for (dt, stol, btol) in [(DType::F32, 1e-4f32, 1e-3f32), (DType::F16, 1e-2, 5e-2)] {
        if dt == DType::F16 && !gpu_supports_f16(dev) {
            continue;
        }
        for (fusion, ant) in [(true, true), (false, true), (true, false)] {
            let mut p = TemporalDetectEngine::new(
                clone_eval_on(&base, dev, dt),
                nms.clone(),
                DEFAULT_IOU_FUSION_ALPHA,
            )
            .unwrap()
            .with_predictive_fusion(fusion)
            .with_emit_anticipated(ant);
            let mut e = TemporalDetectEngine::new(
                clone_eval_on(&base, dev, dt),
                nms.clone(),
                DEFAULT_IOU_FUSION_ALPHA,
            )
            .unwrap()
            .with_predictive_fusion(fusion)
            .with_emit_anticipated(ant);
            e.set_plans_enabled(false);
            let _ = p.reset(&frames[0], 55).unwrap();
            let _ = e.reset(&frames[0], 55).unwrap();
            for (i, a) in acts.iter().enumerate() {
                let (op, oe) = (
                    p.detect_next(&frames[i + 1], Some(a)).unwrap(),
                    e.detect_next(&frames[i + 1], Some(a)).unwrap(),
                );
                assert_eq!(op.used_prior, oe.used_prior);
                assert_dets_close(&op.detections, &oe.detections, stol, btol, "td gpu dets");
                assert_dets_close(
                    &op.anticipated_detections,
                    &oe.anticipated_detections,
                    stol,
                    btol,
                    "td gpu ant",
                );
            }
            assert!(p.plan_replays() >= 2 && p.plan_refusal().is_none() && e.plan_replays() == 0);
        }
    }
    for solver in [OdeSolver::Midpoint, OdeSolver::Heun] {
        let sc = SampleConfig::new(solver, 1).with_deterministic_init(true);
        let mut p = TemporalDetectEngine::with_sample_config(
            clone_eval_on(&base, dev, DType::F32),
            sc,
            nms.clone(),
            DEFAULT_IOU_FUSION_ALPHA,
        )
        .unwrap();
        let mut e = TemporalDetectEngine::with_sample_config(
            clone_eval_on(&base, dev, DType::F32),
            sc,
            nms.clone(),
            DEFAULT_IOU_FUSION_ALPHA,
        )
        .unwrap();
        e.set_plans_enabled(false);
        let _ = p.reset(&frames[0], 42).unwrap();
        let _ = e.reset(&frames[0], 42).unwrap();
        for (i, a) in [None, Some(Action::Discrete(1))].iter().enumerate() {
            let (op, oe) = (
                p.detect_next(&frames[i + 1], a.as_ref()).unwrap(),
                e.detect_next(&frames[i + 1], a.as_ref()).unwrap(),
            );
            assert_dets_close(&op.detections, &oe.detections, 1e-4, 1e-3, "gpu solver");
            assert_close(
                p.rollout_state().memory.as_ref().unwrap(),
                e.rollout_state().memory.as_ref().unwrap(),
                1e-4,
                1e-4,
                "gpu solver mem",
            );
        }
    }

    // 6. GPU dual-head candidate overflow (>1024 on 256x256) planned vs eager parity.
    let mut rng = Rng::seed(958);
    let ov_m = FoloOmniModel::new(
        OmniModelConfig::new(
            OmniScale::TinyTest,
            [256, 256],
            3,
            2,
            WorldActionConfig::Discrete { num_actions: 4 },
        )
        .with_memory_channels(4),
        &mut rng,
    )
    .unwrap();
    perturb_zero_inits(&ov_m, &mut rng);
    boost_cls_bias(&ov_m, 2.5);
    ov_m.eval();
    let nms_ov = NmsConfig { conf: 1e-4, iou: 0.45, max_det: 2000, ..NmsConfig::default() };
    let ov_frames: Vec<_> = (1..=4).map(|i| make_test_image(256, 256, i)).collect();
    let mut op = TemporalDetectEngine::new(
        clone_eval_on(&ov_m, dev, DType::F32),
        nms_ov.clone(),
        DEFAULT_IOU_FUSION_ALPHA,
    )
    .unwrap();
    let mut oe =
        TemporalDetectEngine::new(clone_eval_on(&ov_m, dev, DType::F32), nms_ov, DEFAULT_IOU_FUSION_ALPHA)
            .unwrap();
    oe.set_plans_enabled(false);
    let _ = op.reset(&ov_frames[0], 9).unwrap();
    let _ = oe.reset(&ov_frames[0], 9).unwrap();
    for (i, f) in ov_frames.iter().enumerate().skip(1) {
        let a = Action::Discrete((i % 4) as u32);
        let (gp, ge) = (op.detect_next(f, Some(&a)).unwrap(), oe.detect_next(f, Some(&a)).unwrap());
        assert!(!gp.detections.is_empty() && !gp.anticipated_detections.is_empty());
        assert_dets_close(&gp.detections, &ge.detections, 1e-4, 1e-3, "ov dets");
        assert_dets_close(&gp.anticipated_detections, &ge.anticipated_detections, 1e-4, 1e-3, "ov ant");
    }
    assert!(op.plan_replays() >= 1, "refusal={:?}", op.plan_refusal());

    // 7. F16 eval PredictiveFusionGate stays pure F16 + Nano F32 B=16 under 256 MiB plan cap + future_head_plans.
    if gpu_supports_f16(dev) {
        let _ng = no_grad();
        let (m32, m16) = (clone_eval_on(&base, dev, DType::F32), clone_eval_on(&base, dev, DType::F16));
        let x32 = Tensor::randn([1, 3, 32, 32], 0.0, 0.4, &mut Rng::seed(922)).to_device(dev).unwrap();
        let n32 = m32.neck.forward(&m32.encoder.forward(&x32).unwrap()).unwrap();
        let n16 =
            m16.neck.forward(&m16.encoder.forward(&x32.to_dtype(DType::F16).unwrap()).unwrap()).unwrap();
        let fp32 = folo_omni::FuturePyramid {
            f3: n32.n3.mul_scalar(0.7).unwrap(),
            f4: n32.n4.mul_scalar(0.7).unwrap(),
            f5: n32.n5.mul_scalar(0.7).unwrap(),
        };
        let fp16 = folo_omni::FuturePyramid {
            f3: fp32.f3.to_dtype(DType::F16).unwrap(),
            f4: fp32.f4.to_dtype(DType::F16).unwrap(),
            f5: fp32.f5.to_dtype(DType::F16).unwrap(),
        };
        let f32_out = m32.predictive_gate.as_ref().unwrap().forward(&n32, &fp32).unwrap();
        let f16_out = m16.predictive_gate.as_ref().unwrap().forward(&n16, &fp16).unwrap();
        assert_eq!(
            (f16_out.n3.dtype(), f16_out.n4.dtype(), f16_out.n5.dtype()),
            (DType::F16, DType::F16, DType::F16)
        );
        assert_close(&f16_out.n3, &f32_out.n3, 5e-3, 5e-3, "f16 gate n3");
    }

    let mut nano = FoloOmniModel::new(
        OmniModelConfig::new(OmniScale::Nano, [64, 64], 4, 4, WorldActionConfig::Discrete { num_actions: 9 })
            .with_reward_done(true),
        &mut Rng::seed(930),
    )
    .unwrap();
    nano.to_device(dev).unwrap();
    nano.eval();
    let mut bat = BatchedOmniRolloutEngine::new(
        nano,
        SampleConfig::new(OdeSolver::Euler, 1).with_deterministic_init(true),
        16,
        931,
    )
    .unwrap();
    bat.reset_tensor_broadcast(Tensor::randn([1, 12, 64, 64], 0.0, 0.5, &mut Rng::seed(932)), Some(931))
        .unwrap();
    let acts16: Vec<Action> = (0..16).map(|i| Action::Discrete((i % 9) as u32)).collect();
    let mut last_fp = None;
    for _ in 0..4 {
        let fp = bat.step_batch_latents(&acts16).unwrap().future_pyramid.unwrap();
        let _ = bat.decode_branch_detections(&fp, &nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();
        last_fp = Some(fp);
    }
    assert!(bat.plan_replays() >= 2 && bat.plan_refusal().is_none() && bat.future_head_plan_replays() >= 2);
    let fp = last_fp.unwrap();
    let dp = bat.decode_branch_detections(&fp, &nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();
    bat.set_plans_enabled(false);
    let de = bat.decode_branch_detections(&fp, &nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();
    for b in 0..16 {
        assert_dets_close(&dp[b], &de[b], 1e-4, 1e-3, "nano b16");
    }
}
