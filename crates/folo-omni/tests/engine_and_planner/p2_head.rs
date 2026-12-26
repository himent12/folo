//! Integration tests for opt-in stride-4 `P2` detection head (`p2_head = true`) across
//! `FuturePyramid` 3-level/4-level coexistence, `TemporalDetectEngine`, `OmniRolloutEngine`,
//! `OmniReflexRunner`, `bridge_loops > 1`, `venue_adapt`, and `dfl_margin`.

use std::collections::HashMap;

use folo_core::rng::Rng;
use folo_core::{DType, Tensor, no_grad};
use folo_data::world::Action;
use folo_nn::Module;
use folo_vision::model::v2::DEFAULT_IOU_FUSION_ALPHA;
use folo_vision::nms::NmsConfig;
use folo_world::{OdeSolver, WorldActionConfig};

use folo_omni::{
    FoloOmniModel, NormAffineSnapshot, OmniDetectHead, OmniModelConfig, OmniReflexRunner, OmniRolloutEngine,
    OmniScale, OmniWeightsMeta, TemporalDetectEngine, VenueAdaptConfig, adapt_group_norm_affine,
    load_omni_weights_from_bytes,
};

use super::*;

fn boost_all_cls_bias(model: &FoloOmniModel, p2_val: f32, p3_to_p5_val: f32) {
    with_named_params(model, |name, p| {
        if (name.contains("detect_head.cls.p2.") || name.contains("detect_head.o2o.p2."))
            && name.ends_with(".out.bias")
        {
            p.copy_from(&Tensor::full(p.dims(), p2_val)).unwrap();
        } else if (name.contains("detect_head.cls.") || name.contains("detect_head.o2o."))
            && name.ends_with(".out.bias")
        {
            p.copy_from(&Tensor::full(p.dims(), p3_to_p5_val)).unwrap();
        }
    });
}

fn make_p2_model_sized(image_size: [usize; 2], o2o_head: bool, seed: u64) -> FoloOmniModel {
    let cfg = tiny_disc_cfg(image_size, 3, 2, 4)
        .with_p2_head(true)
        .with_o2o_head(o2o_head)
        .with_iou_head(true)
        .with_memory_channels(8)
        .with_reward_done(true)
        .with_object_prior(true)
        .with_predictive_fusion(true);
    let m = new_perturbed_model(cfg, seed);
    boost_all_cls_bias(&m, 1.8, 1.5);
    m.eval();
    m
}

fn make_p2_model(o2o_head: bool, seed: u64) -> FoloOmniModel {
    make_p2_model_sized([32, 32], o2o_head, seed)
}

#[test]
fn p2_head_future_coexistence_temporal_detect_and_reflex_cpu_and_gpu() {
    let nms = nms_conf_iou(0.2, 0.5);
    let frames: Vec<_> = (0..5u8).map(|i| make_test_image(32, 32, 10 + i * 17)).collect();
    let scfg = sample_euler(1, true);

    for (o2o, seed) in [(true, 3101u64), (false, 3102u64)] {
        let model = make_p2_model(o2o, seed);
        {
            let _ng = no_grad();
            let fh = model
                .decode_future_head_eval(
                    &make_future_pyramid(1, 32, 32, 0.35, &mut Rng::seed(seed + 10)),
                    [32, 32],
                )
                .unwrap();
            assert_eq!(
                (fh.anchors.len(), fh.anchors.levels[0].stride, fh.cls_raw.dims()),
                (21, 8, &[1, 3, 21][..])
            );
        }
        let p2_only = make_p2_model(o2o, seed + 20);
        boost_all_cls_bias(&p2_only, 3.5, -12.0);
        assert!(!p2_only.detect_image(&frames[0], &nms, DEFAULT_IOU_FUSION_ALPHA).unwrap().is_empty());
        {
            let _ng = no_grad();
            let fp = make_future_pyramid(1, 32, 32, 0.25, &mut Rng::seed(seed + 21));
            assert!(
                p2_only
                    .decode_future_head_eval(&fp, [32, 32])
                    .unwrap()
                    .detections(&nms, DEFAULT_IOU_FUSION_ALPHA)
                    .unwrap()[0]
                    .is_empty()
            );
        }

        for emit_ant in [true, false] {
            let mut eng = TemporalDetectEngine::with_sample_config(
                model.clone_weights().unwrap(),
                scfg,
                nms.clone(),
                DEFAULT_IOU_FUSION_ALPHA,
            )
            .unwrap();
            eng.set_emit_anticipated(emit_ant);
            let r0 = eng.reset(&frames[0], 77).unwrap();
            assert!(!r0.detections.is_empty() && r0.anticipated_detections.is_empty() == !emit_ant);
            for (i, frame) in frames.iter().enumerate().take(4).skip(1) {
                let out = eng.detect_next(frame, Some(&Action::Discrete(i as u32 % 4))).unwrap();
                assert!(
                    !out.detections.is_empty()
                        && out.used_prior
                        && out.anticipated_detections.is_empty() == !emit_ant
                );
            }
        }

        let ac = new_ac(small_ac_cfg(model.config(), 32, 1, 2, 11), seed + 30);
        ac.eval();
        let mut runner = OmniReflexRunner::new(nms.clone(), DEFAULT_IOU_FUSION_ALPHA).unwrap();
        runner.set_world_prior(Some(make_future_pyramid(1, 32, 32, 0.25, &mut Rng::seed(seed + 31))), None);
        let ro0 = runner.step(&model, Some(&ac), &frames[0]).unwrap();
        let ro1 = runner.step(&model, None, &frames[1]).unwrap();
        assert!(
            !ro0.detections.is_empty()
                && ro0.used_prior
                && ro0.policy_scores.is_some()
                && !ro1.detections.is_empty()
        );
    }

    let Some(dev) = gpu() else { return };
    let _gpu_guard = gpu_plan_lock();

    for (dt, tol_s, tol_b) in [(DType::F32, 2e-3f32, 0.25f32), (DType::F16, 2.5e-2f32, 1.0f32)] {
        if dt == DType::F16 && !gpu_supports_f16(dev) {
            continue;
        }
        for (o2o, seed) in [(true, 3151u64), (false, 3152u64)] {
            let base = make_p2_model(o2o, seed);
            let gm = clone_eval_on(&base, dev, dt);

            let gpu_dets = gm.detect_image(&frames[0], &nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();
            let eager_gpu_dets = {
                let _ng = no_grad();
                let x = folo_world::image_to_neg_one_tensor(&frames[0], dev, dt).unwrap();
                gm.forward_vision(&x)
                    .unwrap()
                    .0
                    .detections(&nms, DEFAULT_IOU_FUSION_ALPHA)
                    .unwrap()
                    .pop()
                    .unwrap()
            };
            assert_dets_close(&gpu_dets, &eager_gpu_dets, tol_s, tol_b, &format!("{dt:?} o2o={o2o} detect"));
            if dt == DType::F32 {
                assert_dets_close(
                    &gpu_dets,
                    &base.detect_image(&frames[0], &nms, DEFAULT_IOU_FUSION_ALPHA).unwrap(),
                    tol_s,
                    tol_b,
                    "gpu vs cpu",
                );
            }

            let (mut roll_plan, mut roll_eager) = rollout_pair(&base, dev, dt, scfg, 88);
            roll_plan.reset_frames(&frames[..2], Some(88)).unwrap();
            roll_eager.reset_frames(&frames[..2], Some(88)).unwrap();
            for step_i in 0..3u32 {
                let a = Action::Discrete(step_i % 4);
                let (sp, se) = (roll_plan.step(&a).unwrap(), roll_eager.step(&a).unwrap());
                let dets_p =
                    sp.anticipated_detections(roll_plan.model(), &nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();
                let dets_e = {
                    let _ng = no_grad();
                    roll_eager
                        .model()
                        .decode_future_head_eval(se.future_pyramid.as_ref().unwrap(), [32, 32])
                        .unwrap()
                        .detections(&nms, DEFAULT_IOU_FUSION_ALPHA)
                        .unwrap()
                        .pop()
                        .unwrap()
                };
                assert_dets_close(&dets_p, &dets_e, tol_s, tol_b, &format!("{dt:?} rollout_ant[{step_i}]"));
            }

            let (mut planned, mut eager) = td_pair(&base, dev, dt, Some(scfg), &nms);
            assert_temporal_dets(
                &planned.reset(&frames[0], 91).unwrap(),
                &eager.reset(&frames[0], 91).unwrap(),
                tol_s,
                tol_b,
                "td reset",
            );
            for (i, frame) in frames.iter().enumerate().skip(1) {
                let act = Action::Discrete((i as u32) % 4);
                assert_temporal_dets(
                    &planned.detect_next(frame, Some(&act)).unwrap(),
                    &eager.detect_next(frame, Some(&act)).unwrap(),
                    tol_s,
                    tol_b,
                    &format!("td {i}"),
                );
            }
            assert!(planned.plan_replays() > 0 && planned.plan_refusal().is_none());

            let fp_gpu =
                fp_to_device(&make_future_pyramid(1, 32, 32, 0.3, &mut Rng::seed(seed + 5)), dev, dt);
            let mut ac = new_ac(small_ac_cfg(base.config(), 32, 1, 2, 11), seed + 7);
            if dt != DType::F32 {
                ac.to_dtype(dt).unwrap();
            }
            ac.to_device(dev).unwrap();
            ac.eval();
            let (mut r_plan, mut r_eager) = reflex_pair(&nms, DEFAULT_IOU_FUSION_ALPHA);
            r_plan.set_world_prior(Some(fp_gpu.clone()), None);
            r_eager.set_world_prior(Some(fp_gpu), None);
            for (i, frame) in frames.iter().enumerate() {
                let (po, eo) = (
                    r_plan.step(&gm, Some(&ac), frame).unwrap(),
                    r_eager.step(&gm, Some(&ac), frame).unwrap(),
                );
                assert!(i < 3 || po.used_plan);
                assert_dets_close(&po.detections, &eo.detections, tol_s, tol_b, &format!("reflex {i}"));
                let (ps, es) = (po.policy_scores.as_ref().unwrap(), eo.policy_scores.as_ref().unwrap());
                assert!(ps.len() == es.len() && ps.iter().zip(es).all(|(a, b)| (a - b).abs() < 2e-2));
            }
            assert!(r_plan.plan_replays() > 0 && r_plan.plan_refusal().is_none());
        }
    }

    let base128 = make_p2_model_sized([128, 128], false, 3199);
    boost_all_cls_bias(&base128, 4.0, 4.0);
    let frames128: Vec<_> = (0..4u8).map(|i| make_test_image(128, 128, 30 + i * 19)).collect();
    let nms_tail = NmsConfig { conf: 0.05, iou: 0.5, max_det: 300, ..NmsConfig::default() };
    let (mut p128, mut e128) = td_pair(&base128, dev, DType::F32, Some(scfg), &nms_tail);
    let (pr0, er0) = (p128.reset(&frames128[0], 101).unwrap(), e128.reset(&frames128[0], 101).unwrap());
    assert!(!pr0.detections.is_empty());
    assert_temporal_dets(&pr0, &er0, 2e-3, 0.25, "td128 reset");
    for (i, frame) in frames128.iter().enumerate().skip(1) {
        let act = Action::Discrete((i as u32) % 4);
        assert_temporal_dets(
            &p128.detect_next(frame, Some(&act)).unwrap(),
            &e128.detect_next(frame, Some(&act)).unwrap(),
            2e-3,
            0.25,
            &format!("td128 {i}"),
        );
    }
    assert!(p128.plan_replays() > 0 && p128.plan_refusal().is_none());
}

#[test]
fn p2_head_bridge_loops_and_venue_adapt_o2m_o2o() {
    let mut rng = Rng::seed(3201);
    for (step_mod, seed) in [(false, 3202u64), (true, 3203u64)] {
        let cfg = tiny_disc_cfg([32, 32], 3, 2, 4)
            .with_p2_head(true)
            .with_bridge_loops(2)
            .with_bridge_step_mod(step_mod)
            .with_o2o_head(true);
        let m = new_model(cfg, seed);
        perturb_zero_inits(&m, &mut rng);
        m.eval();
        let _ng = no_grad();
        let (head, eq) = m
            .forward_vision_equilibrium(
                &Tensor::randn([1, 6, 32, 32], 0.0, 0.4, &mut rng),
                &Tensor::from_slice(&[1u32, 2], [1, 2]).unwrap(),
                &Tensor::zeros([1]),
                None,
                true,
            )
            .unwrap();
        assert_eq!(
            (eq.loops_executed, eq.neck.n2.as_ref().unwrap().dims()),
            (2, &[1, OmniScale::TinyTest.spec().encoder[2], 8, 8][..])
        );
        assert_eq!(
            (head.anchors.len(), head.anchors.levels[0].stride, head.cls_raw.dims()),
            (85, 4, &[1, 3, 85][..])
        );
        assert_all_finite(&head.cls_raw, "eq cls");
    }

    {
        let cfg = tiny_disc_cfg([128, 128], 3, 2, 4)
            .with_latent(4, 4)
            .with_pixel_perception(true)
            .with_p2_head(true)
            .with_bridge_loops(2);
        let m = new_model(cfg, 3204);
        perturb_zero_inits(&m, &mut rng);
        m.eval();
        let _ng = no_grad();
        let (init_ctx, init_n2) = m
            .extract_perception_context_with_n2(&Tensor::randn([1, 6, 128, 128], 0.0, 0.4, &mut rng))
            .unwrap();
        assert!(init_n2.is_some());
        let eq = m
            .refine_bridge_equilibrium_with_n2(
                &init_ctx,
                init_n2.as_ref(),
                &Tensor::zeros([1, 4, 32, 32]),
                &Tensor::randn([1, 8, 32, 32], 0.0, 0.4, &mut rng),
                &Tensor::zeros([1]),
                &Tensor::zeros([1]),
                &Tensor::from_slice(&[1u32, 2], [1, 2]).unwrap(),
                None,
                None,
            )
            .unwrap();
        assert_eq!(
            (eq.loops_executed, eq.neck.n2.as_ref().unwrap().dims()),
            (2, &[1, OmniScale::TinyTest.spec().encoder[2], 32, 32][..])
        );
        let head = m.detect_head.forward(&eq.neck, [128, 128]).unwrap();
        assert_eq!((head.anchors.len(), head.anchors.levels[0].stride), (1360, 4));
    }

    let frames: Vec<_> = (0..4u8).map(|i| make_test_image(32, 32, 50 + i * 23)).collect();
    let vcfg = VenueAdaptConfig::default().with_steps(2).with_batch_size(2).with_lr(5e-2);
    for (o2o, seed) in [(false, 3210u64), (true, 3211u64)] {
        let mut model = make_p2_model(o2o, seed);
        let snap = NormAffineSnapshot::capture(&model, false).unwrap();
        let out2_w_before = to_cpu_f32(model.neck.out2_proj.as_ref().unwrap().norm.weight.as_ref().unwrap());
        let conv_w_before = to_cpu_f32(&model.neck.out2_proj.as_ref().unwrap().conv.weight);

        let rep = adapt_group_norm_affine(&mut model, &frames, &vcfg).unwrap();
        assert!(
            rep.initial_entropy.is_finite() && rep.final_entropy.is_finite() && rep.mean_param_shift_l2 > 0.0
        );
        let out2_w_after = to_cpu_f32(model.neck.out2_proj.as_ref().unwrap().norm.weight.as_ref().unwrap());
        assert!(out2_w_before.iter().zip(&out2_w_after).any(|(a, b)| (a - b).abs() > 1e-6));
        assert_eq!(to_cpu_f32(&model.neck.out2_proj.as_ref().unwrap().conv.weight), conv_w_before);
        snap.restore(&mut model).unwrap();
        assert_eq!(
            to_cpu_f32(model.neck.out2_proj.as_ref().unwrap().norm.weight.as_ref().unwrap()),
            out2_w_before
        );
    }
}

#[test]
fn p2_head_parity_shapes_modes_and_sentinels() {
    let base_cfg = tiny_cfg(32, 32, 3, 2).with_o2o_head(true).with_iou_head(true);
    assert!(
        !base_cfg.p2_head
            && base_cfg.p3_to_p5_strides() == [8, 16, 32]
            && base_cfg.detection_strides() == [8, 16, 32]
            && base_cfg.all_detection_strides() == vec![8, 16, 32]
    );
    assert_json_omits_and_roundtrips(&base_cfg, &["p2_head"]);

    let p2_cfg = base_cfg.clone().with_p2_head(true);
    assert!(
        p2_cfg.p2_head
            && !base_cfg.same_architecture(&p2_cfg)
            && p2_cfg.p3_to_p5_strides() == [8, 16, 32]
            && p2_cfg.detection_strides() == [8, 16, 32]
            && p2_cfg.all_detection_strides() == vec![4, 8, 16, 32]
    );
    assert!(assert_json_omits_and_roundtrips(&p2_cfg, &[]).contains("\"p2_head\":true"));

    let (m_off, m_on) = (new_model(base_cfg.clone(), 1131), new_model(p2_cfg.clone(), 1131));
    assert!(
        m_off.neck.out2_proj.is_none()
            && m_off.neck.out2_res.is_none()
            && m_off.detect_head.p2_level.is_none()
            && m_off.detect_head.o2o_p2.is_none()
    );
    assert!(
        m_on.neck.out2_proj.is_some()
            && m_on.neck.out2_res.is_some()
            && m_on.detect_head.p2_level.is_some()
            && m_on.detect_head.o2o_p2.is_some()
    );
    assert_eq!(
        (
            m_off.detect_head.active_strides(true),
            m_on.detect_head.active_strides(true),
            m_on.detect_head.active_strides(false)
        ),
        (vec![8, 16, 32], vec![4, 8, 16, 32], vec![8, 16, 32])
    );

    let on_map: HashMap<String, Tensor> =
        m_on.named_tensors().into_iter().map(|nt| (nt.name, nt.tensor)).collect();
    for nt in m_off.named_tensors() {
        let on_t = &on_map[&nt.name];
        if nt.name.starts_with("encoder.") || nt.name.starts_with("neck.") {
            assert_bits_eq(&nt.tensor, on_t, &nt.name);
        } else {
            let _g = no_grad();
            on_t.copy_from(&nt.tensor).unwrap();
        }
    }
    let dh_off = OmniDetectHead::new(&base_cfg, &mut Rng::seed(1131)).unwrap();
    let dh_on_map: HashMap<String, Tensor> = OmniDetectHead::new(&p2_cfg, &mut Rng::seed(1131))
        .unwrap()
        .named_tensors()
        .into_iter()
        .map(|nt| (nt.name, nt.tensor))
        .collect();
    for nt in dh_off.named_tensors() {
        assert_bits_eq(&nt.tensor, &dh_on_map[&nt.name], &nt.name);
    }

    let x = Tensor::randn([1, 3, 32, 32], 0.0, 0.4, &mut Rng::seed(1132));
    {
        let _g = no_grad();
        let (h_on, n_on, cls_on) = m_on.forward_vision(&x).unwrap();
        let (h_off, n_off, cls_off) = m_off.forward_vision(&x).unwrap();
        assert!(n_off.n2.is_none() && n_on.n2.as_ref().unwrap().dims() == [1, 32, 8, 8]);
        assert_eq!((h_off.anchors.len(), h_on.anchors.len(), h_on.anchors.levels[0].stride), (21, 85, 4));
        assert_eq!(
            (h_on.box_raw.dims(), h_on.cls_raw.dims(), h_on.iou_raw.as_ref().unwrap().dims()),
            (&[1, 4 * p2_cfg.reg_max, 85][..], &[1, 3, 85][..], &[1, 1, 85][..])
        );
        let (o2o_b, o2o_c) = h_on.o2o.as_ref().unwrap();
        assert_eq!((o2o_b.dims(), o2o_c.dims()), (&[1, 4 * p2_cfg.reg_max, 85][..], &[1, 3, 85][..]));
        for i in 0..3 {
            assert_bits_eq(&cls_on[i], &cls_off[i], &format!("cls_map[{i}]"));
        }
        assert!(m_off.detect_head.forward(&n_on, [32, 32]).is_err());

        let fh = m_on
            .decode_future_head(&make_future_pyramid(1, 32, 32, 0.25, &mut Rng::seed(1133)), [32, 32])
            .unwrap();
        assert_eq!(
            (fh.anchors.len(), fh.anchors.levels[0].stride, fh.cls_raw.dims()),
            (21, 8, &[1, 3, 21][..])
        );
    }

    for scale in OmniScale::ALL {
        let scfg =
            OmniModelConfig::new(scale, [32, 32], 2, 1, WorldActionConfig::Discrete { num_actions: 2 })
                .with_p2_head(true);
        scfg.validate().unwrap();
        let sm = new_model(scfg, 1134);
        let _g = no_grad();
        let (sh, sn, _) = sm.forward_vision(&x).unwrap();
        assert_eq!(
            (sn.n2.as_ref().unwrap().dims(), sh.anchors.len()),
            (&[1, scale.spec().encoder[2], 8, 8][..], 85)
        );
    }
    let px_cfg = tiny_cfg(128, 128, 2, 1).with_latent(4, 4).with_pixel_perception(true).with_p2_head(true);
    px_cfg.validate().unwrap();
    assert_eq!(
        (px_cfg.p3_to_p5_strides(), px_cfg.all_detection_strides()),
        ([8, 16, 32], vec![4, 8, 16, 32])
    );
    let lat_cfg = tiny_cfg(128, 128, 2, 1).with_latent(4, 4).with_p2_head(true);
    lat_cfg.validate().unwrap();
    assert_eq!(
        (lat_cfg.p3_to_p5_strides(), lat_cfg.all_detection_strides()),
        ([32, 64, 128], vec![16, 32, 64, 128])
    );
    {
        let _g = no_grad();
        let (lh, ln, _) = new_model(lat_cfg, 1135)
            .forward_vision(&Tensor::randn([1, 4, 32, 32], 0.0, 0.3, &mut Rng::seed(1136)))
            .unwrap();
        assert_eq!(
            (ln.n2.as_ref().unwrap().dims(), lh.anchors.len(), lh.anchors.levels[0].stride),
            (&[1, 32, 8, 8][..], 85, 16)
        );
    }

    let (loaded, lmeta) = roundtrip_omni_bytes(&m_on, OdeSolver::Euler, 1, None);
    assert!(lmeta.model.p2_head);
    assert_models_bit_identical(&m_on, &loaded, "p2 roundtrip");
    let meta = OmniWeightsMeta::new(p2_cfg, OdeSolver::Euler, 1, None).unwrap();
    for drop_name in [
        "neck.out2_proj.conv.weight",
        "detect_head.cls.p2.out.weight",
        "detect_head.box.p2.out.weight",
        "detect_head.o2o.p2.cls.out.weight",
    ] {
        let filtered: Vec<_> = m_on
            .named_tensors()
            .into_iter()
            .filter(|nt| nt.name != drop_name)
            .map(|nt| (nt.name, nt.tensor))
            .collect();
        assert!(load_omni_weights_from_bytes(write_raw_omni_bytes(&meta, filtered)).is_err());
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
        folo_nn::init::constant_(&p2.box_branch.out.weight, 0.0).unwrap();
        p2.box_branch.out.bias.as_ref().unwrap().copy_from(&b_t).unwrap();
        folo_nn::init::constant_(p2.cls_branch.out.bias.as_ref().unwrap(), 2.2).unwrap();
        for l in &m2.detect_head.levels {
            folo_nn::init::constant_(&l.box_branch.out.weight, 0.0).unwrap();
            l.box_branch.out.bias.as_ref().unwrap().copy_from(&b_t).unwrap();
            folo_nn::init::constant_(l.cls_branch.out.bias.as_ref().unwrap(), 1.8).unwrap();
        }
    }
    m2.eval();

    let m0 = new_model(cfg2.with_dfl_margin(0), 3301);
    {
        let _ng = no_grad();
        for (dst, src) in m0.named_tensors().into_iter().zip(m2.named_tensors()) {
            dst.tensor.copy_from(&src.tensor).unwrap();
        }
    }
    m0.eval();

    let imgs: Vec<_> = (0..4u8).map(|i| make_test_image(32, 32, 90 + i * 11)).collect();
    let nms = nms_conf_iou(0.25, 0.7);
    let alpha = DEFAULT_IOU_FUSION_ALPHA;
    let x0 = folo_world::image_to_neg_one_tensor(&imgs[0], folo_core::Device::Cpu, DType::F32).unwrap();
    {
        let _ng = no_grad();
        let (head, _, _) = m2.forward_vision(&x0).unwrap();
        assert_eq!((head.anchors.len(), head.anchors.levels[0].stride, head.anchors.dfl_margin), (85, 4, 2));
    }

    let (eager_cpu, _) = assert_dfl_margin_decode_parity(&m2, &imgs, &nms, alpha, 1e-3, 5e-3, "p2+dfl2");
    let det_m0 = m0.detect_image(&imgs[0], &nms, alpha).unwrap();
    assert!(!det_m0.is_empty());
    let min_w_m2 = eager_cpu.iter().map(|d| d.bbox.width()).fold(f32::INFINITY, f32::min);
    let min_w_m0 = det_m0.iter().map(|d| d.bbox.width()).fold(f32::INFINITY, f32::min);
    assert!(min_w_m0 > min_w_m2 + 3.5);

    // Non-default `iou_alpha = 0.3` forces planned raw-head reconstruction on GPU.
    let Some(gpu_dev) = gpu() else { return };
    let _guard = gpu_plan_lock();
    let m2_gpu = clone_eval_on(&m2, gpu_dev, DType::F32);
    let raw_alpha = 0.3f32;
    let eager_raw_cpu = {
        let _ng = no_grad();
        m2.forward_vision(&x0).unwrap().0.detections(&nms, raw_alpha).unwrap().pop().unwrap()
    };
    assert!(!eager_raw_cpu.is_empty());
    let _ = m2_gpu.detect_image(&imgs[0], &nms, raw_alpha).unwrap();
    assert_dets_close(
        &m2_gpu.detect_image(&imgs[0], &nms, raw_alpha).unwrap(),
        &eager_raw_cpu,
        1e-4,
        1e-3,
        "gpu p2+dfl2 raw-head",
    );

    let scfg_raw = sample_euler(1, true);
    let mut ro_cpu = OmniRolloutEngine::new(m2.clone_weights().unwrap(), scfg_raw, 77).unwrap();
    let mut ro_gpu = OmniRolloutEngine::new(clone_eval_on(&m2, gpu_dev, DType::F32), scfg_raw, 77).unwrap();
    ro_cpu.reset_frames(&imgs[..2], Some(77)).unwrap();
    ro_gpu.reset_frames(&imgs[..2], Some(77)).unwrap();
    for step_idx in 0..2u32 {
        let act = Action::Discrete(step_idx + 1);
        let ant_cpu =
            ro_cpu.step(&act).unwrap().anticipated_detections(ro_cpu.model(), &nms, raw_alpha).unwrap();
        let ant_gpu =
            ro_gpu.step(&act).unwrap().anticipated_detections(ro_gpu.model(), &nms, raw_alpha).unwrap();
        assert!(!ant_cpu.is_empty());
        assert_dets_close(
            &ant_gpu,
            &ant_cpu,
            1e-3,
            5e-3,
            &format!("gpu p2+dfl2 raw-head rollout ant[{step_idx}]"),
        );
    }
}
