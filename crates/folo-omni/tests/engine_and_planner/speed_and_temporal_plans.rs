//! Parity, regression, and GPU `ForwardPlans` replay tests for `OmniReflexRunner`,
//! `broadcast_root` perception sharing & live context mutation guards, `TemporalDetectEngine`,
//! F16 `PredictiveFusionGate`, zero stride error handling, and `Nano` `B=16` `BatchedOmniRolloutEngine`.

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::world::Action;
use folo_nn::Module;
use folo_vision::model::v2::DEFAULT_IOU_FUSION_ALPHA;
use folo_vision::nms::{NmsConfig, NmsKind};
use folo_world::{OdeSolver, SampleConfig, WorldActionConfig, WorldVae, WorldVaeConfig};

use folo_omni::{
    FoloOmniModel, LatentOmniModel, OmniError, OmniModel, OmniModelConfig, OmniScale, TemporalDetectEngine,
    sample_next_frame_omni,
};

use super::*;

#[test]
fn reflex_runner_class_cutoffs_and_quality_boundaries_gpu() {
    let Some(dev) = gpu() else { return };
    let _lock = gpu_plan_lock();
    let frame = make_test_image(32, 32, 1);

    let model = clone_eval_on(
        &make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 0, false, 79),
        dev,
        DType::F32,
    );
    let mut nms = nms_conf(0.99);
    let (mut planned, mut reference) = reflex_pair(&nms, 0.0);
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
            let logits = if kind.is_soft() { vec![f32::NAN, 0.0, -5.0] } else { vec![0.0, 0.0, -5.0] };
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
        let (mut pl, mut rf) = reflex_pair(&nms, alpha);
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
    let scfg = sample_euler(2, true);
    let frames = test_images(32, 32, &[3, 7]);
    let (acts0, acts1) = (disc_acts(&[0, 1, 2, 3]), disc_acts(&[3, 2, 0, 1]));

    let mut eb = batched_eng(base.clone_weights().unwrap(), B, 2, true, 77);
    let mut er = batched_eng(base.clone_weights().unwrap(), B, 2, true, 77);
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

    let sc1 = sample_euler(1, true);
    let alt_cpu = Tensor::randn([B, 6, 32, 32], 0.2, 0.8, &mut Rng::seed(954));
    let check_tamper = |dev: Device, tol: f32| {
        let alt = if dev.is_cpu() { alt_cpu.clone() } else { alt_cpu.to_device(dev).unwrap() };
        let mut e_ref = batched_eng(clone_eval_on(&base, dev, DType::F32), B, 1, true, 77);
        e_ref.set_plans_enabled(false);
        e_ref.reset_tensor(alt.clone(), Some(77)).unwrap();
        let s_ref = e_ref.step_batch(&acts0).unwrap();

        for do_select in [false, true] {
            let mut e = batched_eng(clone_eval_on(&base, dev, DType::F32), B, 1, true, 77);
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
        let (mut r_live, mut r_ref) = rollout_pair(&base, dev, DType::F32, sc1, 77);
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

    for (dt, tol) in [(DType::F32, 1e-4f32), (DType::F16, 8e-2)] {
        if dt == DType::F16 && !gpu_supports_f16(dev) {
            continue;
        }
        let (mut gb, mut gr) = batched_pair(&base, dev, dt, scfg, B, 77);
        gb.reset_broadcast(&frames, &[], Some(77)).unwrap();
        let groot = gb.fork_state();
        for _ in 0..3 {
            gb.restore_state(&groot).unwrap();
            gr.reset_tensor(groot.context.clone(), Some(77)).unwrap();
            for acts in [&acts0, &acts1] {
                let (b, r) = (gb.step_batch(acts).unwrap(), gr.step_batch(acts).unwrap());
                let (bf, rf) = (b.frames.as_ref().unwrap(), r.frames.as_ref().unwrap());
                assert_close(bf, rf, tol, tol, "gpu bcast");
                if dt == DType::F16 {
                    assert!(max_and_mean_abs_diff(bf, rf).1 <= 1e-2);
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
    let nms = nms_conf_iou(0.25, 0.45);
    let frames: Vec<_> = (0..6u8).map(|i| make_test_image(32, 32, 20 + i)).collect();
    let acts = disc_acts(&[0, 2, 1, 3, 0]);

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
            td_eng(m.clone_weights().unwrap(), &nms, DEFAULT_IOU_FUSION_ALPHA).with_predictive_fusion(fusion);
        let mut td_n = td_eng(m, &nms, DEFAULT_IOU_FUSION_ALPHA)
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

    let (z0, null_act) = (Tensor::zeros([1, 3, 32, 32]), Tensor::from_slice(&[4u32, 4u32], [1, 2]).unwrap());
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

    let mut bad_stride = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 0, false, 956);
    bad_stride.detect_head.strides[1] = 0;
    assert!(matches!(
        bad_stride.detect_image(&frames[0], &nms, DEFAULT_IOU_FUSION_ALPHA),
        Err(OmniError::Invalid(_))
    ));

    let mutate_fc2 = |m: &FoloOmniModel| {
        let _ng = no_grad();
        let w = &m.object_prior.as_ref().unwrap().cond_fc2.weight;
        w.copy_from(&w.add(&Tensor::full_with(w.dims(), 0.75, w.dtype(), w.device()).unwrap()).unwrap())
            .unwrap();
    };
    let check_fc2 = |dev: Device, stol: f32, btol: f32, mtol: f32| {
        let mut td_mut = td_eng(clone_eval_on(&base, dev, DType::F32), &nms, DEFAULT_IOU_FUSION_ALPHA)
            .with_emit_anticipated(false);
        let _ = td_mut.reset(&frames[0], 33).unwrap();
        mutate_fc2(td_mut.model());
        let o_mut = td_mut.detect_next(&frames[1], Some(&Action::Discrete(1))).unwrap();

        let m_fr = clone_eval_on(&base, dev, DType::F32);
        mutate_fc2(&m_fr);
        let mut td_fr = td_eng(m_fr, &nms, DEFAULT_IOU_FUSION_ALPHA).with_emit_anticipated(false);
        td_fr.set_plans_enabled(false);
        let _ = td_fr.reset(&frames[0], 33).unwrap();
        let o_fr = td_fr.detect_next(&frames[1], Some(&Action::Discrete(1))).unwrap();

        let mut td_un = td_eng(clone_eval_on(&base, dev, DType::F32), &nms, DEFAULT_IOU_FUSION_ALPHA)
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

    for (dt, stol, btol) in [(DType::F32, 1e-4f32, 1e-3f32), (DType::F16, 1e-2, 5e-2)] {
        if dt == DType::F16 && !gpu_supports_f16(dev) {
            continue;
        }
        for (fusion, ant) in [(true, true), (false, true), (true, false)] {
            let (p, e) = td_pair(&base, dev, dt, None, &nms);
            let (mut p, mut e) = (
                p.with_predictive_fusion(fusion).with_emit_anticipated(ant),
                e.with_predictive_fusion(fusion).with_emit_anticipated(ant),
            );
            let _ = p.reset(&frames[0], 55).unwrap();
            let _ = e.reset(&frames[0], 55).unwrap();
            for (i, a) in acts.iter().enumerate() {
                let (op, oe) = (
                    p.detect_next(&frames[i + 1], Some(a)).unwrap(),
                    e.detect_next(&frames[i + 1], Some(a)).unwrap(),
                );
                assert_eq!(op.used_prior, oe.used_prior);
                assert_temporal_dets(&op, &oe, stol, btol, "td gpu");
            }
            assert!(p.plan_replays() >= 2 && p.plan_refusal().is_none() && e.plan_replays() == 0);
        }
    }
    for solver in [OdeSolver::Midpoint, OdeSolver::Heun] {
        let (mut p, mut e) = td_pair(
            &base,
            dev,
            DType::F32,
            Some(SampleConfig::new(solver, 1).with_deterministic_init(true)),
            &nms,
        );
        let _ = p.reset(&frames[0], 42).unwrap();
        let _ = e.reset(&frames[0], 42).unwrap();
        for (i, a) in [None, Some(Action::Discrete(1))].iter().enumerate() {
            assert_dets_close(
                &p.detect_next(&frames[i + 1], a.as_ref()).unwrap().detections,
                &e.detect_next(&frames[i + 1], a.as_ref()).unwrap().detections,
                1e-4,
                1e-3,
                "gpu solver",
            );
            assert_close(
                p.rollout_state().memory.as_ref().unwrap(),
                e.rollout_state().memory.as_ref().unwrap(),
                1e-4,
                1e-4,
                "gpu solver mem",
            );
        }
    }

    let ov_m = new_perturbed_model(tiny_disc_cfg([256, 256], 3, 2, 4).with_memory_channels(4), 958);
    boost_cls_bias(&ov_m, 2.5);
    ov_m.eval();
    let nms_ov = NmsConfig { conf: 1e-4, iou: 0.45, max_det: 2000, ..NmsConfig::default() };
    let ov_frames = test_images(256, 256, &[1, 2, 3, 4]);
    let (mut op, mut oe) = td_pair(&ov_m, dev, DType::F32, None, &nms_ov);
    let _ = op.reset(&ov_frames[0], 9).unwrap();
    let _ = oe.reset(&ov_frames[0], 9).unwrap();
    for (i, f) in ov_frames.iter().enumerate().skip(1) {
        let a = Action::Discrete((i % 4) as u32);
        let (gp, ge) = (op.detect_next(f, Some(&a)).unwrap(), oe.detect_next(f, Some(&a)).unwrap());
        assert!(!gp.detections.is_empty() && !gp.anticipated_detections.is_empty());
        assert_temporal_dets(&gp, &ge, 1e-4, 1e-3, "ov");
    }
    assert!(op.plan_replays() >= 1, "refusal={:?}", op.plan_refusal());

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
        let f32_out = m32.predictive_gate.as_ref().unwrap().forward(&n32, &fp32).unwrap();
        let f16_out = m16
            .predictive_gate
            .as_ref()
            .unwrap()
            .forward(&n16, &fp_to_device(&fp32, dev, DType::F16))
            .unwrap();
        assert_eq!(
            (f16_out.n3.dtype(), f16_out.n4.dtype(), f16_out.n5.dtype()),
            (DType::F16, DType::F16, DType::F16)
        );
        assert_close(&f16_out.n3, &f32_out.n3, 5e-3, 5e-3, "f16 gate n3");
    }

    let mut nano = new_model(
        OmniModelConfig::new(OmniScale::Nano, [64, 64], 4, 4, WorldActionConfig::Discrete { num_actions: 9 })
            .with_reward_done(true),
        930,
    );
    nano.to_device(dev).unwrap();
    nano.eval();
    let mut bat = batched_eng(nano, 16, 1, true, 931);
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

#[test]
fn temporal_detect_split_plans_interleaved_anticipate_and_mode_switch_no_eviction() {
    let base = make_tiny_model(WorldActionConfig::Discrete { num_actions: 4 }, 2, 8, false, 971);
    boost_cls_bias(&base, 1.2);
    base.eval();
    let nms = nms_conf_iou(0.25, 0.45);
    let frames: Vec<_> = (0..10u8).map(|i| make_test_image(32, 32, 30 + i)).collect();
    let (act_a, act_b, ant_acts) = (Action::Discrete(1), Action::Discrete(2), disc_acts(&[0, 3]));

    let mut cpu_a = td_eng(base.clone_weights().unwrap(), &nms, DEFAULT_IOU_FUSION_ALPHA);
    let mut cpu_b = td_eng(base.clone_weights().unwrap(), &nms, DEFAULT_IOU_FUSION_ALPHA);
    let _ = cpu_a.reset(&frames[0], 11).unwrap();
    let _ = cpu_b.reset(&frames[0], 11).unwrap();
    for step in 0..4 {
        let act = if step % 2 == 0 { Some(&act_a) } else { None };
        assert_temporal_dets(
            &cpu_a.detect_next(&frames[step + 1], act).unwrap(),
            &cpu_b.detect_next(&frames[step + 1], act).unwrap(),
            0.0,
            0.0,
            "cpu split",
        );
        assert_eq!(cpu_a.anticipate(&ant_acts).unwrap().len(), 2);
    }
    assert_eq!((cpu_a.plan_replays(), cpu_a.dynamics_plan_replays()), (0, 0));

    let Some(dev) = gpu() else { return };
    let _gpu_guard = gpu_plan_lock();
    let (mut planned, mut eager) = td_pair(&base, dev, DType::F32, None, &nms);
    let _ = planned.reset(&frames[0], 11).unwrap();
    let _ = eager.reset(&frames[0], 11).unwrap();

    for i in 0..3 {
        let act = Some(if i % 2 == 0 { &act_a } else { &act_b });
        assert_temporal_dets(
            &planned.detect_next(&frames[i + 1], act).unwrap(),
            &eager.detect_next(&frames[i + 1], act).unwrap(),
            1e-4,
            1e-3,
            "warmup",
        );
    }
    for _ in 0..3 {
        let _ = (planned.anticipate(&ant_acts).unwrap(), eager.anticipate(&ant_acts).unwrap());
    }

    let (det_r0, dyn_r0, roll_r0) =
        (planned.plan_replays(), planned.dynamics_plan_replays(), planned.rollout_engine().plan_replays());
    for (idx, act) in [Some(&act_a), None, Some(&act_b), None].into_iter().enumerate() {
        let (op, oe) = (
            planned.detect_next(&frames[4 + idx], act).unwrap(),
            eager.detect_next(&frames[4 + idx], act).unwrap(),
        );
        assert_eq!(op.used_prior, oe.used_prior);
        assert_temporal_dets(&op, &oe, 1e-4, 1e-3, "interleave");
        for (sp, se) in
            planned.anticipate(&ant_acts).unwrap().iter().zip(&eager.anticipate(&ant_acts).unwrap())
        {
            assert_dets_close(&sp.detections, &se.detections, 1e-4, 1e-3, "interleave forecast");
        }
    }
    assert_eq!(
        (
            planned.plan_replays() - det_r0,
            planned.dynamics_plan_replays() - dyn_r0,
            planned.rollout_engine().plan_replays() - roll_r0
        ),
        (4, 6, 8)
    );
    assert_eq!(
        (
            planned.plan_refusal(),
            planned.dynamics_plan_refusal(),
            eager.plan_replays(),
            eager.dynamics_plan_replays()
        ),
        (None, None, 0, 0)
    );
}

#[test]
fn temporal_detect_latent_d4_context1_gpu_split_plans_parity_and_rollback() {
    let Some(dev) = gpu() else { return };
    let _gpu_guard = gpu_plan_lock();

    let cfg = tiny_disc_cfg([128, 128], 3, 1, 4)
        .with_latent(4, 4)
        .with_memory_channels(8)
        .with_reward_done(true)
        .with_object_prior(true)
        .with_predictive_fusion(true);
    let omni_base = new_model(cfg, 981);
    boost_cls_bias(&omni_base, 1.2);
    omni_base.eval();

    let vae_base = WorldVae::new(
        WorldVaeConfig::new(4, 4).with_base_channels(8).with_groups(4).with_latent_scale(0.5),
        &mut Rng::seed(982),
    )
    .unwrap();
    vae_base.eval();

    let make_lat = || {
        let mut v = vae_base.clone_weights().unwrap();
        v.to_device(dev).unwrap();
        v.eval();
        LatentOmniModel::new(clone_eval_on(&omni_base, dev, DType::F32), v).unwrap()
    };

    let nms = nms_conf_iou(0.25, 0.45);
    let mut planned = td_eng(make_lat(), &nms, DEFAULT_IOU_FUSION_ALPHA);
    let mut eager = td_eng(make_lat(), &nms, DEFAULT_IOU_FUSION_ALPHA);
    eager.set_plans_enabled(false);

    let frames: Vec<_> = (0..7u8).map(|i| make_test_image(128, 128, 40 + i * 7)).collect();
    let _ = (planned.reset(&frames[0], 19).unwrap(), eager.reset(&frames[0], 19).unwrap());
    for i in 0..3 {
        let act = Action::Discrete((i % 4) as u32);
        assert_temporal_dets(
            &planned.detect_next(&frames[i + 1], Some(&act)).unwrap(),
            &eager.detect_next(&frames[i + 1], Some(&act)).unwrap(),
            1e-4,
            1e-3,
            "latent d4 warmup",
        );
    }

    let (det_r0, dyn_r0) = (planned.plan_replays(), planned.dynamics_plan_replays());
    for i in 3..6 {
        let act = Action::Discrete((i % 4) as u32);
        let (op, oe) = (
            planned.detect_next(&frames[i + 1], Some(&act)).unwrap(),
            eager.detect_next(&frames[i + 1], Some(&act)).unwrap(),
        );
        assert!(
            op.used_prior == oe.used_prior
                && (op.reward.unwrap() - oe.reward.unwrap()).abs() < 1e-3
                && (op.done_prob.unwrap() - oe.done_prob.unwrap()).abs() < 1e-3
        );
        assert_temporal_dets(&op, &oe, 1e-4, 1e-3, "latent d4 replay");
    }
    assert_eq!(
        (
            planned.plan_replays() - det_r0,
            planned.dynamics_plan_replays() - dyn_r0,
            planned.plan_refusal(),
            planned.dynamics_plan_refusal()
        ),
        (3, 6, None, None)
    );
    assert_close(planned.latest_memory().unwrap(), eager.latest_memory().unwrap(), 1e-3, 1e-3, "live mem");

    let saved_step = planned.rollout_state().step;
    let saved_mem = to_cpu_f32(planned.latest_memory().unwrap());
    {
        let _ng = no_grad();
        let mut found = false;
        for (name, p) in planned.model().omni_model().named_parameters() {
            if name.contains("reward_done_head.done_out") && name.ends_with(".bias") {
                p.copy_from(&Tensor::full(p.dims(), f32::NAN).to_device(dev).unwrap()).unwrap();
                found = true;
            }
        }
        assert!(found);
    }
    assert!(planned.detect_next(&frames[0], Some(&Action::Discrete(0))).is_err());
    assert_eq!(
        (planned.rollout_state().step, to_cpu_f32(planned.latest_memory().unwrap())),
        (saved_step, saved_mem)
    );
}
