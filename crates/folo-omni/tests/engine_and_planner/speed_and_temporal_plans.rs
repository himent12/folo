//! Parity, regression, and GPU `ForwardPlans` replay tests for `OmniReflexRunner`,
//! `broadcast_root` perception sharing & live context mutation guards, `TemporalDetectEngine`,
//! F16 `PredictiveFusionGate`, zero stride error handling, and `Nano` `B=16` `BatchedOmniRolloutEngine`.

use folo_vision::nms::NmsKind;
use folo_world::{WorldVae, WorldVaeConfig};

use super::*;

fn assert_overflow_dets(got: &[Detection], want: &[Detection]) {
    assert_eq!(got.len(), want.len());
    let mut rem = want.to_vec();
    for (i, det) in got.iter().enumerate() {
        assert!((det.score - want[i].score).abs() <= 1e-4);
        let j = rem[i..]
            .iter()
            .position(|o| {
                (o.score - want[i].score).abs() <= 1e-6
                    && det.class == o.class
                    && (det.score - o.score).abs() <= 1e-4
                    && det.bbox.to_array().iter().zip(o.bbox.to_array()).all(|(a, b)| (a - b).abs() <= 1e-3)
            })
            .unwrap_or_else(|| panic!("unmatched detection at {i}: {det:?}"));
        rem.swap(i, i + j);
    }
}

#[test]
fn reflex_runner_class_cutoffs_and_quality_boundaries_gpu() {
    let Some(dev) = gpu() else { return };
    let _lock = gpu_plan_lock();
    let frame = make_test_image(32, 32, 1);

    let model = clone_eval_on(&make_tiny_model(disc_act(4), 2, 0, false, 79), dev, DType::F32);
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
        let mut m = make_tiny_model(disc_act(4), 2, 0, kind.is_soft(), 79);
        if kind.is_soft() {
            assert!(m.detect_head.o2o_cls.take().is_some());
        }
        let class = u32::from(kind.is_soft());
        for level in &m.detect_head.levels {
            let (cls, iou) = (&level.cls_branch.out, level.box_branch.iou_out.as_ref().unwrap());
            folo_nn::init::constant_(&cls.weight, 0.0).unwrap();
            let logits = if kind.is_soft() { [f32::NAN, 0.0, -5.0] } else { [0.0, 0.0, -5.0] };
            let bias = cls.bias.as_ref().unwrap();
            bias.copy_from(&t_f32(&logits, bias.dims())).unwrap();
            folo_nn::init::constant_(&iou.weight, 0.0).unwrap();
            folo_nn::init::constant_(iou.bias.as_ref().unwrap(), iou_bias).unwrap();
        }
        m.to_device(dev).unwrap();
        let nms = set_fields!(NmsConfig::default(); conf = 0.7, per_class_conf = Some([(class, cutoff)].into()), nms_kind = kind, conf_inclusive = inclusive);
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
    let base = make_tiny_model(disc_act(4), 2, 8, false, 901);
    let (scfg, frames) = (sample_euler(2, true), test_images(32, 32, &[3, 7]));
    let (acts0, acts1) = (disc_acts(&[0, 1, 2, 3]), disc_acts(&[3, 2, 0, 1]));

    let (mut eb, mut er) =
        (batched_eng(clone_w(&base), B, 2, true, 77), batched_eng(clone_w(&base), B, 2, true, 77));
    eb.reset_broadcast(&frames, &[], Some(77)).unwrap();
    let root = eb.fork_state();
    er.reset_tensor(root.context.clone(), Some(77)).unwrap();
    let (s0b, s0r) = (eb.step_batch(&acts0).unwrap(), er.step_batch(&acts0).unwrap());
    pairs_close(
        &[
            (s0b.frames.as_ref().unwrap(), s0r.frames.as_ref().unwrap(), "s0"),
            (
                eb.step_batch(&acts1).unwrap().frames.as_ref().unwrap(),
                er.step_batch(&acts1).unwrap().frames.as_ref().unwrap(),
                "s1",
            ),
        ],
        1e-5,
    );
    eb.restore_state(&root).unwrap();
    close(
        eb.step_batch(&acts0).unwrap().frames.as_ref().unwrap(),
        s0r.frames.as_ref().unwrap(),
        1e-5,
        "restored",
    );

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
            copy_no_grad(&e.fork_state().context, &alt);
            if do_select {
                e.select_branches(&[0, 1, 2, 3]).unwrap();
            }
            close(
                e.step_batch(&acts0).unwrap().frames.as_ref().unwrap(),
                s_ref.frames.as_ref().unwrap(),
                tol,
                "tamper",
            );
        }
    };
    check_tamper(Device::Cpu, 1e-5);

    let Some(dev) = gpu() else { return };
    let _gpu_guard = gpu_plan_lock();
    check_tamper(dev, 1e-4);
    for dt in gpu_dtypes(dev) {
        let tol = if dt == DType::F32 { 1e-4f32 } else { 8e-2 };
        let (mut gb, mut gr) = batched_pair(&base, dev, dt, scfg, B, 77);
        gb.reset_broadcast(&frames, &[], Some(77)).unwrap();
        let groot = gb.fork_state();
        for _ in 0..3 {
            gb.restore_state(&groot).unwrap();
            gr.reset_tensor(groot.context.clone(), Some(77)).unwrap();
            for acts in [&acts0, &acts1] {
                let (bf, rf) = (
                    gb.step_batch(acts).unwrap().frames.unwrap(),
                    gr.step_batch(acts).unwrap().frames.unwrap(),
                );
                close(&bf, &rf, tol, "gpu bcast");
                if dt == DType::F16 {
                    assert!(max_and_mean_abs_diff(&bf, &rf).1 <= 1e-2);
                }
            }
        }
        assert!(gb.plan_replays() >= 4, "refusal={:?}", gb.plan_refusal());
    }
}

#[test]
fn temporal_detect_plans_toggles_weight_inval_overflow_and_nano_b16() {
    let base = make_tiny_model(disc_act(4), 2, 8, false, 910);
    boost_cls_bias(&base, 1.2);
    base.eval();
    let nms = nms_conf_iou(0.25, 0.45);
    let frames: Vec<_> = (0..6u8).map(|i| make_test_image(32, 32, 20 + i)).collect();
    let acts = disc_acts(&[0, 2, 1, 3, 0]);

    // emit_anticipated=false parity + zero-stride guard + weight mutation invalidation.
    let mut td_f = td_default(clone_w(&base), &nms);
    let mut td_n = td_default(clone_w(&base), &nms).with_emit_anticipated(false);
    assert_dets_close(
        &td_n.reset(&frames[0], 55).unwrap().detections,
        &td_f.reset(&frames[0], 55).unwrap().detections,
        1e-5,
        1e-4,
        "reset",
    );
    for (i, a) in acts.iter().enumerate() {
        let (of, on) = (
            td_f.detect_next(&frames[i + 1], Some(a)).unwrap(),
            td_n.detect_next(&frames[i + 1], Some(a)).unwrap(),
        );
        assert!(
            on.used_prior == of.used_prior && on.anticipated_detections.is_empty() && on.reward.is_none()
        );
        assert_dets_close(&on.detections, &of.detections, 1e-5, 1e-4, "step");
    }
    let mut bad_stride = make_tiny_model(disc_act(4), 2, 0, false, 956);
    bad_stride.detect_head.strides[1] = 0;
    assert_err_invalid(bad_stride.detect_image(&frames[0], &nms, DEFAULT_IOU_FUSION_ALPHA));

    let Some(dev) = gpu() else { return };
    let _gpu_guard = gpu_plan_lock();

    // F32 & F16 planned-vs-eager TemporalDetectEngine + interleaved anticipate + 256px overflow.
    for dt in gpu_dtypes(dev) {
        let (stol, btol) = if dt == DType::F32 { (1e-4f32, 1e-3f32) } else { (1e-2, 5e-2) };
        let (mut p, mut e) = td_pair(&base, dev, dt, None, &nms);
        assert_td_pair_stream(&mut p, &mut e, &frames, 55, 4, (stol, btol), "td gpu");
        if dt == DType::F32 {
            let ant = disc_acts(&[0, 3]);
            for (sp, se) in p.anticipate(&ant).unwrap().iter().zip(&e.anticipate(&ant).unwrap()) {
                assert_dets_close(&sp.detections, &se.detections, 1e-4, 1e-3, "ant");
            }
        }
    }

    let ov_m = new_perturbed_model(tiny_disc_cfg([256, 256], 3, 2, 4).with_memory_channels(4), 958);
    boost_cls_bias(&ov_m, 2.5);
    ov_m.eval();
    let ov_frames = test_images(256, 256, &[1, 2, 3, 4]);
    let (mut op, mut oe) = td_pair(&ov_m, dev, DType::F32, None, &nms_conf_iou_max(1e-4, 0.45, 2000));
    let _ = (op.reset(&ov_frames[0], 9).unwrap(), oe.reset(&ov_frames[0], 9).unwrap());
    for (i, f) in ov_frames.iter().enumerate().skip(1) {
        let a = act_d((i % 4) as u32);
        let (gp, ge) = (op.detect_next(f, Some(&a)).unwrap(), oe.detect_next(f, Some(&a)).unwrap());
        assert!(!gp.detections.is_empty());
        assert_overflow_dets(&gp.detections, &ge.detections);
    }
    assert!(op.plan_replays() >= 1, "refusal={:?}", op.plan_refusal());

    // Nano B=16 batched rollout + planned branch detection decode parity.
    let nano = to_dev_eval(
        new_model(
            OmniModelConfig::new(OmniScale::Nano, [64, 64], 4, 4, disc_act(9)).with_reward_done(true),
            930,
        ),
        dev,
    );
    let mut bat = batched_eng(nano, 16, 1, true, 931);
    bat.reset_tensor_broadcast(randn([1, 12, 64, 64], 0.5, &mut Rng::seed(932)), Some(931)).unwrap();
    let acts16: Vec<Action> = (0..16).map(|i| act_d((i % 9) as u32)).collect();
    let mut last_fp = None;
    for _ in 0..4 {
        let fp = bat.step_batch_latents(&acts16).unwrap().future_pyramid.unwrap();
        bat.decode_branch_detections(&fp, &nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();
        last_fp = Some(fp);
    }
    assert!(bat.plan_replays() >= 2 && bat.plan_refusal().is_none() && bat.future_head_plan_replays() >= 2);
    let fp = last_fp.unwrap();
    let dp = bat.decode_branch_detections(&fp, &nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();
    bat.set_plans_enabled(false);
    let de = bat.decode_branch_detections(&fp, &nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();
    for (p, e) in dp.iter().zip(&de) {
        assert_dets_close(p, e, 1e-4, 1e-3, "nano b16");
    }
}

#[test]
fn temporal_pixel_perception_and_latent_d4_gpu_split_plans_and_rollback() {
    let Some(dev) = gpu() else { return };
    let _guard = gpu_plan_lock();
    let can_decode = folo_gpu::context_for(dev).unwrap().caps().max_storage_buffers >= 5;
    let nms = nms_conf_iou(0.25, 0.45);

    // 1. Pixel-perception latent d4 (L=1) split plans + NaN reward rollback.
    let frames = test_frames(96, 64, 5);
    let cfg = tiny_disc_cfg([96, 64], 3, 1, 4)
        .with_latent(4, 4)
        .with_pixel_perception(true)
        .with_spd_stem(true)
        .with_memory_channels(8);
    let base = new_perturbed_model(cfg, 983);
    boost_cls_bias(&base, 1.2);
    let make = || {
        td_default(
            LatentOmniModel::new(clone_eval_on(&base, dev, DType::F32), to_dev_eval(tiny_d4_vae(984), dev))
                .unwrap(),
            &nms,
        )
    };
    let (mut planned, mut eager) = (make(), make());
    eager.set_plans_enabled(false);
    let sample = sample_euler(1, true);
    for eng in [&mut planned, &mut eager] {
        eng.set_sample_config(sample).unwrap();
        eng.reset(&frames[0], 19).unwrap();
    }
    for (i, frame) in frames.iter().enumerate().skip(1).take(3) {
        let action = (i % 2 == 1).then_some(Action::Discrete((i % 4) as u32));
        let (a, b) = (
            planned.detect_next(frame, action.as_ref()).unwrap(),
            eager.detect_next(frame, action.as_ref()).unwrap(),
        );
        assert_temporal_dets(&a, &b, 1e-4, 1e-3, "pixel perception");
        assert_bits_eq(&planned.rollout_state().context, &eager.rollout_state().context, "VAE ctx");
        assert_bits_eq(
            planned.rollout_state().memory.as_ref().unwrap(),
            eager.rollout_state().memory.as_ref().unwrap(),
            "mem",
        );
    }
    if can_decode {
        assert!(planned.plan_replays() > 0 && planned.dynamics_plan_replays() > 0);
    }
    let saved = planned.rollout_state().clone();
    corrupt_tensor_nan(planned.model().omni_model(), |n| n == "dynamics.reward_done_head.reward_out.bias");
    assert!(planned.detect_next(&frames[0], None).is_err() && planned.rollout_state().step == saved.step);
    assert_bits_eq(
        planned.rollout_state().memory.as_ref().unwrap(),
        saved.memory.as_ref().unwrap(),
        "rollback mem",
    );

    // 2. Latent d4 (non-pixel-perception) GPU split plans + rollback.
    let cfg =
        tiny_disc_cfg([128, 128], 3, 1, 4).with_memory_channels(8).with_reward_done(true).with_latent(4, 4);
    let omni_base = new_model(cfg, 981);
    boost_cls_bias(&omni_base, 1.2);
    omni_base.eval();
    let vae_base = to_dev_eval(
        WorldVae::new(
            WorldVaeConfig::new(4, 4).with_base_channels(8).with_groups(4).with_latent_scale(0.5),
            &mut Rng::seed(982),
        )
        .unwrap(),
        Device::Cpu,
    );
    let (mut p, mut e) = (
        td_default(clone_latent_on(&omni_base, &vae_base, dev, DType::F32), &nms),
        td_default(clone_latent_on(&omni_base, &vae_base, dev, DType::F32), &nms),
    );
    e.set_plans_enabled(false);
    let frames128 = test_frames(128, 128, 5);
    let _ = (p.reset(&frames128[0], 19).unwrap(), e.reset(&frames128[0], 19).unwrap());
    for i in 0..4 {
        let act = act_d((i % 4) as u32);
        assert_temporal_dets(
            &p.detect_next(&frames128[i + 1], Some(&act)).unwrap(),
            &e.detect_next(&frames128[i + 1], Some(&act)).unwrap(),
            1e-4,
            1e-3,
            "lat d4",
        );
    }
    assert!(p.plan_replays() >= 1 && p.dynamics_plan_replays() >= 2 && p.plan_refusal().is_none());
    let saved_step = p.rollout_state().step;
    corrupt_tensor_nan(p.model().omni_model(), |n| {
        n.contains("reward_done_head.done_out") && n.ends_with(".bias")
    });
    assert!(p.detect_next(&frames128[0], Some(&act_d(0))).is_err() && p.rollout_state().step == saved_step);
}
