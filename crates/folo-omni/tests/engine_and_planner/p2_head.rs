//! Integration tests for opt-in stride-4 `P2` detection head (`p2_head = true`) across
//! `FuturePyramid` 3-level/4-level coexistence, `TemporalDetectEngine`, `OmniRolloutEngine`,
//! `OmniReflexRunner`, `bridge_loops > 1`, `venue_adapt`, and `dfl_margin`.

use super::*;

fn boost_p2_cls(model: &FoloOmniModel, p2_val: f32, p3_5_val: f32) {
    with_named_params(model, |name, p| {
        if (name.contains("detect_head.cls.") || name.contains("detect_head.o2o."))
            && name.ends_with(".out.bias")
        {
            p.copy_from(&Tensor::full(p.dims(), if name.contains(".p2.") { p2_val } else { p3_5_val }))
                .unwrap();
        }
    });
}

fn make_p2_model(size: [usize; 2], o2o: bool, seed: u64) -> FoloOmniModel {
    let cfg = tiny_disc_cfg(size, 3, 2, 4)
        .with_p2_head(true)
        .with_o2o_head(o2o)
        .with_iou_head(true)
        .with_memory_channels(8)
        .with_reward_done(true);
    let m = new_perturbed_model(cfg, seed);
    boost_p2_cls(&m, 1.8, 1.5);
    m.eval();
    m
}

#[test]
fn p2_head_coexistence_temporal_reflex_bridge_loops_and_venue_adapt() {
    let nms = nms_conf_iou(0.2, 0.5);
    let frames = test_frames(32, 32, 5);
    let scfg = sample_euler(1, true);

    // 1. P2-only detection + 3-level FuturePyramid coexistence + .folo round-trip & missing-sentinel guard.
    let base_cfg = tiny_cfg(32, 32, 3, 2).with_o2o_head(true).with_iou_head(true);
    let p2_cfg = base_cfg.clone().with_p2_head(true);
    assert!(p2_cfg.all_detection_strides() == vec![4, 8, 16, 32] && !base_cfg.same_architecture(&p2_cfg));
    assert_json_omits_and_roundtrips(&base_cfg, &["p2_head"]);

    let m_p2 = make_p2_model([32, 32], true, 3101);
    {
        let _ng = no_grad();
        let (h, n, _) = m_p2.forward_vision(&randn([1, 3, 32, 32], 0.4, &mut Rng::seed(1132))).unwrap();
        assert_eq!(
            (n.n2.as_ref().unwrap().dims(), h.anchors.len(), h.anchors.levels[0].stride),
            (&[1, 32, 8, 8][..], 85, 4)
        );
        let fh = m_p2
            .decode_future_head_eval(&make_future_pyramid(1, 32, 32, 0.35, &mut Rng::seed(3111)), [32, 32])
            .unwrap();
        assert_eq!((fh.anchors.len(), fh.anchors.levels[0].stride), (21, 8));
    }
    let (loaded, lmeta) = roundtrip_omni_bytes(&m_p2, OdeSolver::Euler, 1, None);
    assert!(lmeta.model.p2_head);
    assert_models_bit_identical(&m_p2, &loaded, "p2 io");
    let meta = OmniWeightsMeta::new(m_p2.config().clone(), OdeSolver::Euler, 1, None).unwrap();
    let drop_p2: Vec<_> = m_p2
        .named_tensors()
        .into_iter()
        .filter(|nt| nt.name != "detect_head.cls.p2.out.weight")
        .map(|nt| (nt.name, nt.tensor))
        .collect();
    assert!(load_omni_weights_from_bytes(write_raw_omni_bytes(&meta, drop_p2)).is_err());

    // 2. TemporalDetectEngine + OmniReflexRunner + bridge_loops + venue_adapt.
    let mut td = td_default(clone_w(&m_p2), &nms);
    assert!(!td.reset(&frames[0], 77).unwrap().detections.is_empty());
    assert!(td.detect_next(&frames[1], Some(&act_d(1))).unwrap().used_prior);

    let ac = new_ac(small_ac_cfg(m_p2.config(), 32, 1, 2, 11), 3131);
    let mut runner = OmniReflexRunner::new(nms.clone(), DEFAULT_IOU_FUSION_ALPHA).unwrap();
    runner.set_world_prior(Some(make_future_pyramid(1, 32, 32, 0.25, &mut Rng::seed(3132))), None);
    let ro = runner.step(&m_p2, Some(&ac), &frames[0]).unwrap();
    assert!(!ro.detections.is_empty() && ro.used_prior && ro.policy_scores.is_some());

    let mut rng = Rng::seed(3201);
    let m_eq = new_perturbed_model(
        tiny_disc_cfg([32, 32], 3, 2, 4)
            .with_p2_head(true)
            .with_bridge_loops(2)
            .with_bridge_step_mod(true)
            .with_o2o_head(true),
        3202,
    );
    m_eq.eval();
    let (eq_h, eq) = folo_core::with_no_grad(|| {
        m_eq.forward_vision_equilibrium(
            &randn([1, 6, 32, 32], 0.4, &mut rng),
            &t_u32(&[1, 2], [1, 2]),
            &Tensor::zeros([1]),
            None,
            true,
        )
        .unwrap()
    });
    assert_eq!((eq.loops_executed, eq_h.anchors.len(), eq_h.anchors.levels[0].stride), (2, 85, 4));

    let mut m_va = make_p2_model([32, 32], false, 3210);
    let snap = NormAffineSnapshot::capture(&m_va, false).unwrap();
    let before = to_cpu_f32(m_va.neck.out2_proj.as_ref().unwrap().norm.weight.as_ref().unwrap());
    let rep = adapt_group_norm_affine(
        &mut m_va,
        &frames[..4],
        &VenueAdaptConfig::default().with_steps(2).with_batch_size(2).with_lr(5e-2),
    )
    .unwrap();
    assert!(rep.mean_param_shift_l2 > 0.0);
    snap.restore(&mut m_va).unwrap();
    assert_eq!(to_cpu_f32(m_va.neck.out2_proj.as_ref().unwrap().norm.weight.as_ref().unwrap()), before);

    // 3. GPU F32/F16 planned parity across detect, rollout, temporal, and reflex.
    let Some(dev) = gpu() else { return };
    let _gpu_guard = gpu_plan_lock();
    for dt in gpu_dtypes(dev) {
        let (tol_s, tol_b) = if dt == DType::F32 { (2e-3f32, 0.25f32) } else { (2.5e-2, 1.0) };
        let base = make_p2_model([32, 32], true, 3151);
        let gm = clone_eval_on(&base, dev, dt);
        if dt == DType::F32 {
            assert_dets_close(
                &gm.detect_image(&frames[0], &nms, DEFAULT_IOU_FUSION_ALPHA).unwrap(),
                &base.detect_image(&frames[0], &nms, DEFAULT_IOU_FUSION_ALPHA).unwrap(),
                tol_s,
                tol_b,
                "gpu detect",
            );
        }
        let (mut p, mut e) = td_pair(&base, dev, dt, Some(scfg), &nms);
        assert_td_pair_stream(&mut p, &mut e, &frames, 91, 4, (tol_s, tol_b), "p2 td");
    }
}

#[test]
fn p2_head_with_dfl_margin_decode_parity_cpu_and_gpu() {
    let cfg2 =
        tiny_cfg(32, 32, 2, 2).with_reg_max(4).with_iou_head(true).with_p2_head(true).with_dfl_margin(2);
    let m2 = new_model(cfg2.clone(), 3301);
    perturb_zero_inits(&m2, &mut Rng::seed(3302));
    {
        let _ng = no_grad();
        let b_t =
            Tensor::from_vec((0..4).flat_map(|_| [-1.0f32, 1.5, -10.0, -10.0]).collect(), [16]).unwrap();
        let p2 = m2.detect_head.p2_level.as_ref().unwrap();
        for (l, cb) in std::iter::once((p2, 2.2f32)).chain(m2.detect_head.levels.iter().map(|l| (l, 1.8))) {
            folo_nn::init::constant_(&l.box_branch.out.weight, 0.0).unwrap();
            l.box_branch.out.bias.as_ref().unwrap().copy_from(&b_t).unwrap();
            folo_nn::init::constant_(l.cls_branch.out.bias.as_ref().unwrap(), cb).unwrap();
        }
    }
    m2.eval();
    let m0 = new_model(cfg2.with_dfl_margin(0), 3301);
    for (dst, src) in m0.named_tensors().into_iter().zip(m2.named_tensors()) {
        copy_no_grad(&dst.tensor, &src.tensor);
    }
    m0.eval();

    let (imgs, nms) = (test_frames(32, 32, 4), nms_conf_iou(0.25, 0.7));
    let (eager_cpu, _) =
        assert_dfl_margin_decode_parity(&m2, &imgs, &nms, DEFAULT_IOU_FUSION_ALPHA, 1e-3, 5e-3, "p2+dfl2");
    let min_w = |ds: &[Detection]| ds.iter().map(|d| d.bbox.width()).fold(f32::INFINITY, f32::min);
    assert!(
        min_w(&m0.detect_image(&imgs[0], &nms, DEFAULT_IOU_FUSION_ALPHA).unwrap()) > min_w(&eager_cpu) + 3.5
    );

    let Some(dev) = gpu() else { return };
    let _guard = gpu_plan_lock();
    let (m2_gpu, raw_alpha) = (clone_eval_on(&m2, dev, DType::F32), 0.3f32);
    let _ = m2_gpu.detect_image(&imgs[0], &nms, raw_alpha).unwrap();
    assert_dets_close(
        &m2_gpu.detect_image(&imgs[0], &nms, raw_alpha).unwrap(),
        &m2.detect_image(&imgs[0], &nms, raw_alpha).unwrap(),
        1e-4,
        1e-3,
        "gpu raw-head",
    );
}
