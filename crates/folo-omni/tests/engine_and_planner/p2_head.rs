//! Integration tests for opt-in stride-4 `P2` detection head (`p2_head = true`) across
//! `FuturePyramid` 3-level/4-level coexistence, `TemporalDetectEngine` (eager + GPU-planned),
//! `OmniRolloutEngine` (planned `decode_future_detections_planned`), `OmniReflexRunner`
//! (eager + GPU-planned + `OmniActorCritic`), `bridge_loops > 1` equilibrium refinement,
//! and `venue_adapt` (`adapt_group_norm_affine`) O2M + O2O.

use std::collections::HashMap;

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::world::Action;
use folo_nn::io::{CustomMetadata, FileKind, FileMetadata, write_weights_any};
use folo_nn::{Module, TensorKind};
use folo_vision::model::v2::DEFAULT_IOU_FUSION_ALPHA;
use folo_vision::nms::{Detection, NmsConfig};
use folo_world::{OdeSolver, SampleConfig, WorldActionConfig};

use folo_omni::{
    FoloOmniModel, NormAffineSnapshot, OmniActorCritic, OmniDetectHead, OmniModelConfig, OmniReflexRunner,
    OmniRolloutEngine, OmniScale, OmniWeightsMeta, TemporalDetectEngine, VenueAdaptConfig,
    adapt_group_norm_affine, load_omni_weights_from_bytes, omni_task_kind, write_omni_weights_to_bytes,
};

use super::common::{make_future_pyramid, tiny_cfg};
use super::{
    assert_bits_eq, clone_eval_on, gpu, gpu_plan_lock, gpu_supports_f16, make_test_image, perturb_zero_inits,
    small_ac_cfg, td_pair, tiny_disc_cfg, to_cpu_f32, with_named_params,
};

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

fn assert_dets_close(a: &[Detection], b: &[Detection], tol_score: f32, tol_box: f32, label: &str) {
    assert_eq!(a.len(), b.len(), "{label}: detection count mismatch ({} vs {})", a.len(), b.len());
    for (i, (da, db)) in a.iter().zip(b).enumerate() {
        assert_eq!(da.class, db.class, "{label}[{i}]: class mismatch");
        assert!(
            (da.score - db.score).abs() <= tol_score,
            "{label}[{i}]: score {:.5} vs {:.5}",
            da.score,
            db.score
        );
        for (k, (va, vb)) in [
            ("x1", (da.bbox.x1, db.bbox.x1)),
            ("y1", (da.bbox.y1, db.bbox.y1)),
            ("x2", (da.bbox.x2, db.bbox.x2)),
            ("y2", (da.bbox.y2, db.bbox.y2)),
        ] {
            assert!((va - vb).abs() <= tol_box, "{label}[{i}].{k}: {va:.4} vs {vb:.4}");
        }
    }
}

fn make_p2_model_sized(image_size: [usize; 2], o2o_head: bool, seed: u64) -> FoloOmniModel {
    let mut rng = Rng::seed(seed);
    let cfg = tiny_disc_cfg(image_size, 3, 2, 4)
        .with_p2_head(true)
        .with_o2o_head(o2o_head)
        .with_iou_head(true)
        .with_memory_channels(8)
        .with_reward_done(true)
        .with_object_prior(true)
        .with_predictive_fusion(true);
    let m = FoloOmniModel::new(cfg, &mut rng).unwrap();
    perturb_zero_inits(&m, &mut rng);
    boost_all_cls_bias(&m, 1.8, 1.5);
    m.eval();
    m
}

fn make_p2_model(o2o_head: bool, seed: u64) -> FoloOmniModel {
    make_p2_model_sized([32, 32], o2o_head, seed)
}

#[test]
fn p2_head_future_coexistence_temporal_detect_and_reflex_cpu_and_gpu() {
    let nms = NmsConfig { conf: 0.2, iou: 0.5, ..NmsConfig::default() };
    let frames: Vec<_> = (0..5u8).map(|i| make_test_image(32, 32, 10 + i * 17)).collect();
    let scfg = SampleConfig::new(OdeSolver::Euler, 1).with_deterministic_init(true);

    // 1. CPU coexistence: 4-level current (`detect_image` / `TemporalDetectEngine::detect_next`)
    //    and 3-level anticipated (`decode_future_head_eval` / `FuturePyramid`) with both O2O & O2M.
    for (o2o, seed) in [(true, 3101u64), (false, 3102u64)] {
        let model = make_p2_model(o2o, seed);
        {
            let _ng = no_grad();
            let fp = make_future_pyramid(1, 32, 32, 0.35, &mut Rng::seed(seed + 10));
            let fh = model.decode_future_head_eval(&fp, [32, 32]).unwrap();
            assert_eq!((fh.anchors.len(), fh.anchors.levels[0].stride), (21, 8));
            assert_eq!(fh.cls_raw.dims(), [1, 3, 21]);
        }
        // Only P2 bias boosted -> current detects via P2, while 3-level FuturePyramid produces 0.
        let p2_only = make_p2_model(o2o, seed + 20);
        boost_all_cls_bias(&p2_only, 3.5, -12.0);
        let cur_p2 = p2_only.detect_image(&frames[0], &nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();
        assert!(!cur_p2.is_empty(), "o2o={o2o}: P2-only boosted head must emit current detections");
        {
            let _ng = no_grad();
            let fp = make_future_pyramid(1, 32, 32, 0.25, &mut Rng::seed(seed + 21));
            let ant_dets = p2_only
                .decode_future_head_eval(&fp, [32, 32])
                .unwrap()
                .detections(&nms, DEFAULT_IOU_FUSION_ALPHA)
                .unwrap();
            assert!(ant_dets[0].is_empty(), "o2o={o2o}: 3-level FuturePyramid must not fire P2-only head");
        }

        // TemporalDetectEngine on CPU: emit_anticipated = true & false.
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
            assert!(!r0.detections.is_empty());
            assert_eq!(r0.anticipated_detections.is_empty(), !emit_ant);
            for (i, frame) in frames.iter().enumerate().take(4).skip(1) {
                let out = eng.detect_next(frame, Some(&Action::Discrete(i as u32 % 4))).unwrap();
                assert!(!out.detections.is_empty());
                assert!(out.used_prior);
                assert_eq!(out.anticipated_detections.is_empty(), !emit_ant);
            }
        }

        // OmniReflexRunner on CPU with + without OmniActorCritic.
        let ac = OmniActorCritic::new(small_ac_cfg(model.config(), 32, 1, 2, 11), &mut Rng::seed(seed + 30))
            .unwrap();
        ac.eval();
        let mut runner = OmniReflexRunner::new(nms.clone(), DEFAULT_IOU_FUSION_ALPHA).unwrap();
        let fp = make_future_pyramid(1, 32, 32, 0.25, &mut Rng::seed(seed + 31));
        runner.set_world_prior(Some(fp), None);
        let ro0 = runner.step(&model, Some(&ac), &frames[0]).unwrap();
        let ro1 = runner.step(&model, None, &frames[1]).unwrap();
        assert!(!ro0.detections.is_empty() && ro0.used_prior && ro0.policy_scores.is_some());
        assert!(!ro1.detections.is_empty());
    }

    // 2. GPU planned vs eager parity for `detect_image`, `OmniRolloutEngine::step` (planned 3-level
    //    `decode_future_detections_planned`), `TemporalDetectEngine::detect_next` (4-level Stage-2
    //    + 3-level Stage-3 coexistence), and `OmniReflexRunner::step`.
    let Some(dev) = gpu() else { return };
    let _gpu_guard = gpu_plan_lock();

    for (dt, tol_s, tol_b) in [(DType::F32, 2e-3f32, 0.25f32), (DType::F16, 2.5e-2f32, 1.0f32)] {
        if dt == DType::F16 && !gpu_supports_f16(dev) {
            continue;
        }
        for (o2o, seed) in [(true, 3151u64), (false, 3152u64)] {
            let base = make_p2_model(o2o, seed);
            let gm = clone_eval_on(&base, dev, dt);

            // Coexistence on the same GPU model & anchor cache: 4-level detect_image + 3-level rollout anticipated.
            // Compare GPU planned vs same-dtype GPU eager (plus CPU F32 when dt == F32) so F16 tie ordering stays exact.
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
            assert_dets_close(
                &gpu_dets,
                &eager_gpu_dets,
                tol_s,
                tol_b,
                &format!("{dt:?} o2o={o2o} detect_image gpu planned vs eager"),
            );
            if dt == DType::F32 {
                let cpu_dets = base.detect_image(&frames[0], &nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();
                assert_dets_close(
                    &gpu_dets,
                    &cpu_dets,
                    tol_s,
                    tol_b,
                    &format!("F32 o2o={o2o} detect_image gpu vs cpu"),
                );
            }

            let mut roll_plan = OmniRolloutEngine::new(clone_eval_on(&base, dev, dt), scfg, 88).unwrap();
            let mut roll_eager = OmniRolloutEngine::new(clone_eval_on(&base, dev, dt), scfg, 88).unwrap();
            roll_eager.set_plans_enabled(false);
            roll_plan.reset_frames(&frames[..2], Some(88)).unwrap();
            roll_eager.reset_frames(&frames[..2], Some(88)).unwrap();
            for step_i in 0..3u32 {
                let a = Action::Discrete(step_i % 4);
                let sp = roll_plan.step(&a).unwrap();
                let se = roll_eager.step(&a).unwrap();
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
                assert_dets_close(
                    &dets_p,
                    &dets_e,
                    tol_s,
                    tol_b,
                    &format!("{dt:?} o2o={o2o} rollout_ant[{step_i}]"),
                );
            }

            // TemporalDetectEngine GPU planned vs eager: Stage-2 (4 levels) + Stage-3 (3 levels).
            let (mut planned, mut eager) = td_pair(&base, dev, dt, Some(scfg), &nms);
            let pr0 = planned.reset(&frames[0], 91).unwrap();
            let er0 = eager.reset(&frames[0], 91).unwrap();
            assert_dets_close(&pr0.detections, &er0.detections, tol_s, tol_b, "td reset dets");
            assert_dets_close(
                &pr0.anticipated_detections,
                &er0.anticipated_detections,
                tol_s,
                tol_b,
                "td reset ant",
            );
            for (i, frame) in frames.iter().enumerate().skip(1) {
                let act = Action::Discrete((i as u32) % 4);
                let po = planned.detect_next(frame, Some(&act)).unwrap();
                let eo = eager.detect_next(frame, Some(&act)).unwrap();
                assert_dets_close(&po.detections, &eo.detections, tol_s, tol_b, &format!("td step {i} dets"));
                assert_dets_close(
                    &po.anticipated_detections,
                    &eo.anticipated_detections,
                    tol_s,
                    tol_b,
                    &format!("td step {i} ant"),
                );
            }
            assert!(
                planned.plan_replays() > 0 && planned.plan_refusal().is_none(),
                "o2o={o2o} {dt:?}: expected GPU temporal plan replays, got replays={}, refusal={:?}",
                planned.plan_replays(),
                planned.plan_refusal()
            );

            // OmniReflexRunner GPU planned vs eager with OmniActorCritic.
            let fp_cpu = make_future_pyramid(1, 32, 32, 0.3, &mut Rng::seed(seed + 5));
            let fp_gpu = folo_omni::FuturePyramid {
                f3: fp_cpu.f3.to_dtype(dt).unwrap().to_device(dev).unwrap(),
                f4: fp_cpu.f4.to_dtype(dt).unwrap().to_device(dev).unwrap(),
                f5: fp_cpu.f5.to_dtype(dt).unwrap().to_device(dev).unwrap(),
            };
            let mut ac =
                OmniActorCritic::new(small_ac_cfg(base.config(), 32, 1, 2, 11), &mut Rng::seed(seed + 7))
                    .unwrap();
            if dt != DType::F32 {
                ac.to_dtype(dt).unwrap();
            }
            ac.to_device(dev).unwrap();
            ac.eval();
            let mut r_plan = OmniReflexRunner::new(nms.clone(), DEFAULT_IOU_FUSION_ALPHA).unwrap();
            let mut r_eager = OmniReflexRunner::new(nms.clone(), DEFAULT_IOU_FUSION_ALPHA).unwrap();
            r_eager.set_plans_enabled(false);
            r_plan.set_world_prior(Some(fp_gpu.clone()), None);
            r_eager.set_world_prior(Some(fp_gpu), None);
            for (i, frame) in frames.iter().enumerate() {
                let po = r_plan.step(&gm, Some(&ac), frame).unwrap();
                let eo = r_eager.step(&gm, Some(&ac), frame).unwrap();
                if i >= 3 {
                    assert!(po.used_plan, "o2o={o2o} {dt:?} step {i}: expected cached reflex plan replay");
                }
                assert_dets_close(&po.detections, &eo.detections, tol_s, tol_b, &format!("reflex {i}"));
                let (ps, es) = (po.policy_scores.as_ref().unwrap(), eo.policy_scores.as_ref().unwrap());
                assert_eq!(ps.len(), es.len());
                for (a, b) in ps.iter().zip(es) {
                    assert!((a - b).abs() < 2e-2, "reflex policy score drift: {a} vs {b}");
                }
            }
            assert!(
                r_plan.plan_replays() > 0 && r_plan.plan_refusal().is_none(),
                "o2o={o2o} {dt:?}: expected reflex plan replays, got replays={}, refusal={:?}",
                r_plan.plan_replays(),
                r_plan.plan_refusal()
            );
        }
    }

    // 3. Asymmetric GPU candidate tail readback (`128x128` O2M): current 4-level head has
    //    1,360 anchors (> 1,024 prefix cap, forcing a tail download), while anticipated 3-level
    //    head has 336 anchors (fits inside prefix with no tail download).
    let base128 = make_p2_model_sized([128, 128], false, 3199);
    boost_all_cls_bias(&base128, 4.0, 4.0);
    let frames128: Vec<_> = (0..4u8).map(|i| make_test_image(128, 128, 30 + i * 19)).collect();
    let nms_tail = NmsConfig { conf: 0.05, iou: 0.5, max_det: 300, ..NmsConfig::default() };
    let (mut p128, mut e128) = td_pair(&base128, dev, DType::F32, Some(scfg), &nms_tail);
    let pr0 = p128.reset(&frames128[0], 101).unwrap();
    let er0 = e128.reset(&frames128[0], 101).unwrap();
    assert!(!pr0.detections.is_empty());
    assert_dets_close(&pr0.detections, &er0.detections, 2e-3, 0.25, "td128 reset dets");
    assert_dets_close(
        &pr0.anticipated_detections,
        &er0.anticipated_detections,
        2e-3,
        0.25,
        "td128 reset ant",
    );
    for (i, frame) in frames128.iter().enumerate().skip(1) {
        let act = Action::Discrete((i as u32) % 4);
        let po = p128.detect_next(frame, Some(&act)).unwrap();
        let eo = e128.detect_next(frame, Some(&act)).unwrap();
        assert_dets_close(&po.detections, &eo.detections, 2e-3, 0.25, &format!("td128 step {i} dets"));
        assert_dets_close(
            &po.anticipated_detections,
            &eo.anticipated_detections,
            2e-3,
            0.25,
            &format!("td128 step {i} ant"),
        );
    }
    assert!(
        p128.plan_replays() > 0 && p128.plan_refusal().is_none(),
        "td128: expected GPU temporal plan replays, got replays={}, refusal={:?}",
        p128.plan_replays(),
        p128.plan_refusal()
    );
}

#[test]
fn p2_head_bridge_loops_and_venue_adapt_o2m_o2o() {
    // 1. `bridge_loops > 1` (`forward_vision_equilibrium`) with `bridge_step_mod = false` & `true`
    //    must preserve `initial_neck.n2` onto the final refined `eq.neck` and decode 4-level anchors.
    let mut rng = Rng::seed(3201);
    for (step_mod, seed) in [(false, 3202u64), (true, 3203u64)] {
        let cfg = tiny_disc_cfg([32, 32], 3, 2, 4)
            .with_p2_head(true)
            .with_bridge_loops(2)
            .with_bridge_step_mod(step_mod)
            .with_o2o_head(true);
        let m = FoloOmniModel::new(cfg, &mut Rng::seed(seed)).unwrap();
        perturb_zero_inits(&m, &mut rng);
        m.eval();
        let _ng = no_grad();
        let ctx = Tensor::randn([1, 6, 32, 32], 0.0, 0.4, &mut rng);
        let act = Tensor::from_slice(&[1u32, 2], [1, 2]).unwrap();
        let tau = Tensor::zeros([1]);
        let (head, eq) = m.forward_vision_equilibrium(&ctx, &act, &tau, None, true).unwrap();
        assert_eq!(eq.loops_executed, 2);
        assert_eq!(
            eq.neck.n2.as_ref().expect("bridge_loops > 1 must preserve n2").dims(),
            [1, OmniScale::TinyTest.spec().encoder[2], 8, 8]
        );
        assert_eq!((head.anchors.len(), head.anchors.levels[0].stride), (85, 4));
        assert_eq!(head.cls_raw.dims(), [1, 3, 85]);
        assert!(to_cpu_f32(&head.cls_raw).iter().all(|v| v.is_finite()));
    }

    // 1b. `pixel_perception = true` equilibrium refinement preserves RGB-derived `n2` via
    //     `extract_perception_context_with_n2` + `refine_bridge_equilibrium_with_n2`.
    {
        let cfg = tiny_disc_cfg([128, 128], 3, 2, 4)
            .with_latent(4, 4)
            .with_pixel_perception(true)
            .with_p2_head(true)
            .with_bridge_loops(2);
        let m = FoloOmniModel::new(cfg, &mut Rng::seed(3204)).unwrap();
        perturb_zero_inits(&m, &mut rng);
        m.eval();
        let _ng = no_grad();
        let rgb_ctx = Tensor::randn([1, 6, 128, 128], 0.0, 0.4, &mut rng);
        let lat_ctx = Tensor::randn([1, 8, 32, 32], 0.0, 0.4, &mut rng);
        let z0 = Tensor::zeros([1, 4, 32, 32]);
        let t0 = Tensor::zeros([1]);
        let tau = Tensor::zeros([1]);
        let act = Tensor::from_slice(&[1u32, 2], [1, 2]).unwrap();
        let (init_ctx, init_n2) = m.extract_perception_context_with_n2(&rgb_ctx).unwrap();
        assert!(init_n2.is_some());
        let eq = m
            .refine_bridge_equilibrium_with_n2(
                &init_ctx,
                init_n2.as_ref(),
                &z0,
                &lat_ctx,
                &t0,
                &tau,
                &act,
                None,
                None,
            )
            .unwrap();
        assert_eq!(eq.loops_executed, 2);
        assert_eq!(
            eq.neck.n2.as_ref().expect("pixel_perception equilibrium must preserve n2").dims(),
            [1, OmniScale::TinyTest.spec().encoder[2], 32, 32]
        );
        let head = m.detect_head.forward(&eq.neck, [128, 128]).unwrap();
        assert_eq!((head.anchors.len(), head.anchors.levels[0].stride), (1360, 4));
    }

    // 2. `venue_adapt` (`adapt_group_norm_affine`) on `p2_head = true` for both O2M & O2O:
    //    `neck.out2_proj.norm.*` & `neck.out2_res.*` receive updates, non-GN weights stay exact,
    //    and `NormAffineSnapshot::restore` rolls back bit-identically.
    let frames: Vec<_> = (0..4u8).map(|i| make_test_image(32, 32, 50 + i * 23)).collect();
    let vcfg = VenueAdaptConfig::default().with_steps(2).with_batch_size(2).with_lr(5e-2);
    for (o2o, seed) in [(false, 3210u64), (true, 3211u64)] {
        let mut model = make_p2_model(o2o, seed);
        let snap = NormAffineSnapshot::capture(&model, false).unwrap();
        let out2_w_before = to_cpu_f32(model.neck.out2_proj.as_ref().unwrap().norm.weight.as_ref().unwrap());
        let conv_w_before = to_cpu_f32(&model.neck.out2_proj.as_ref().unwrap().conv.weight);

        let rep = adapt_group_norm_affine(&mut model, &frames, &vcfg).unwrap();
        assert!(rep.initial_entropy.is_finite() && rep.final_entropy.is_finite());
        assert!(rep.mean_param_shift_l2 > 0.0, "o2o={o2o}: expected non-zero GN shift");
        let out2_w_after = to_cpu_f32(model.neck.out2_proj.as_ref().unwrap().norm.weight.as_ref().unwrap());
        assert!(
            out2_w_before.iter().zip(&out2_w_after).any(|(a, b)| (a - b).abs() > 1e-6),
            "o2o={o2o}: neck.out2_proj.norm.weight must adapt when p2_head=true"
        );
        let conv_w_after = to_cpu_f32(&model.neck.out2_proj.as_ref().unwrap().conv.weight);
        assert_eq!(conv_w_after, conv_w_before, "o2o={o2o}: conv weight must stay bit-exact frozen");

        snap.restore(&mut model).unwrap();
        let out2_w_restored =
            to_cpu_f32(model.neck.out2_proj.as_ref().unwrap().norm.weight.as_ref().unwrap());
        assert_eq!(out2_w_restored, out2_w_before, "o2o={o2o}: snapshot restore must be bit-identical");
    }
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
fn p2_head_parity_shapes_modes_and_sentinels() {
    // 1. Default `p2_head = false` omits `"p2_head"` from JSON, differs in `same_architecture()`,
    //    and keeps exact RNG / weight parity for `td4..out5` and `p3..p5` when `p2_head = true`.
    let base_cfg = tiny_cfg(32, 32, 3, 2).with_o2o_head(true).with_iou_head(true);
    assert!(!base_cfg.p2_head);
    assert_eq!(base_cfg.p3_to_p5_strides(), [8, 16, 32]);
    assert_eq!(base_cfg.detection_strides(), [8, 16, 32]);
    assert_eq!(base_cfg.all_detection_strides(), vec![8, 16, 32]);
    let base_json = serde_json::to_string(&base_cfg).unwrap();
    assert!(!base_json.contains("p2_head"), "p2_head=false must omit field from serde JSON");
    assert_eq!(serde_json::from_str::<OmniModelConfig>(&base_json).unwrap(), base_cfg);

    let p2_cfg = base_cfg.clone().with_p2_head(true);
    assert!(p2_cfg.p2_head && !base_cfg.same_architecture(&p2_cfg));
    assert_eq!(p2_cfg.p3_to_p5_strides(), [8, 16, 32]);
    assert_eq!(p2_cfg.detection_strides(), [8, 16, 32]);
    assert_eq!(p2_cfg.all_detection_strides(), vec![4, 8, 16, 32]);
    let p2_json = serde_json::to_string(&p2_cfg).unwrap();
    assert!(p2_json.contains("\"p2_head\":true"));
    assert_eq!(serde_json::from_str::<OmniModelConfig>(&p2_json).unwrap(), p2_cfg);

    let m_off = FoloOmniModel::new(base_cfg.clone(), &mut Rng::seed(1131)).unwrap();
    let m_on = FoloOmniModel::new(p2_cfg.clone(), &mut Rng::seed(1131)).unwrap();
    assert!(m_off.neck.out2_proj.is_none() && m_off.neck.out2_res.is_none());
    assert!(m_off.detect_head.p2_level.is_none() && m_off.detect_head.o2o_p2.is_none());
    assert!(m_on.neck.out2_proj.is_some() && m_on.neck.out2_res.is_some());
    assert!(m_on.detect_head.p2_level.is_some() && m_on.detect_head.o2o_p2.is_some());
    assert_eq!(m_off.detect_head.active_strides(true), vec![8, 16, 32]);
    assert_eq!(m_on.detect_head.active_strides(true), vec![4, 8, 16, 32]);
    assert_eq!(m_on.detect_head.active_strides(false), vec![8, 16, 32]);

    // Existing `encoder.*` and `neck.{td4..out5}` tensors keep identical names and bit-exact
    // same-seed initialization (`out2_*` constructed after `out5_res`), and standalone
    // `OmniDetectHead::new` keeps bit-exact same-seed `p3..p5` weights (`*.p2.*` constructed last).
    let on_map: HashMap<String, Tensor> =
        m_on.named_tensors().into_iter().map(|nt| (nt.name, nt.tensor)).collect();
    for nt in m_off.named_tensors() {
        let on_t = on_map.get(&nt.name).expect("shared tensor");
        if nt.name.starts_with("encoder.") || nt.name.starts_with("neck.") {
            assert_bits_eq(&nt.tensor, on_t, &nt.name);
        } else {
            // Sync post-neck shared weights so forward parity checks below compare identical p3..p5 weights.
            let _g = no_grad();
            on_t.copy_from(&nt.tensor).unwrap();
        }
    }
    let dh_off = OmniDetectHead::new(&base_cfg, &mut Rng::seed(1131)).unwrap();
    let dh_on = OmniDetectHead::new(&p2_cfg, &mut Rng::seed(1131)).unwrap();
    let dh_on_map: HashMap<String, Tensor> =
        dh_on.named_tensors().into_iter().map(|nt| (nt.name, nt.tensor)).collect();
    for nt in dh_off.named_tensors() {
        assert_bits_eq(&nt.tensor, dh_on_map.get(&nt.name).expect("shared head tensor"), &nt.name);
    }

    // `p2_head = false` head rejects stray `n2: Some(...)`.
    let x = Tensor::randn([1, 3, 32, 32], 0.0, 0.4, &mut Rng::seed(1132));
    {
        let _g = no_grad();
        let (h_on, n_on, cls_on) = m_on.forward_vision(&x).unwrap();
        let (h_off, n_off, cls_off) = m_off.forward_vision(&x).unwrap();
        assert!(n_off.n2.is_none() && n_on.n2.as_ref().unwrap().dims() == [1, 32, 8, 8]);
        assert_eq!(h_off.anchors.len(), 4 * 4 + 2 * 2 + 1);
        assert_eq!(h_on.anchors.len(), 8 * 8 + 4 * 4 + 2 * 2 + 1);
        assert_eq!(h_on.anchors.levels[0].stride, 4);
        assert_eq!(h_on.box_raw.dims(), [1, 4 * p2_cfg.reg_max, 85]);
        assert_eq!(h_on.cls_raw.dims(), [1, 3, 85]);
        assert_eq!(h_on.iou_raw.as_ref().unwrap().dims(), [1, 1, 85]);
        let (o2o_b, o2o_c) = h_on.o2o.as_ref().unwrap();
        assert_eq!(o2o_b.dims(), [1, 4 * p2_cfg.reg_max, 85]);
        assert_eq!(o2o_c.dims(), [1, 3, 85]);
        // `cls_maps` stays 3-element `[p3, p4, p5]` bit-identical to `p2_head = false`.
        for i in 0..3 {
            assert_bits_eq(&cls_on[i], &cls_off[i], &format!("cls_map[{i}]"));
        }
        assert!(m_off.detect_head.forward(&n_on, [32, 32]).is_err());

        // `FuturePyramid` has `n2: None` and decodes cleanly with 3-level `[8, 16, 32]` anchors.
        let fp = make_future_pyramid(1, 32, 32, 0.25, &mut Rng::seed(1133));
        let fh = m_on.decode_future_head(&fp, [32, 32]).unwrap();
        assert_eq!((fh.anchors.len(), fh.anchors.levels[0].stride), (21, 8));
        assert_eq!(fh.cls_raw.dims(), [1, 3, 21]);
    }

    // 2. All 4 scales + `pixel_perception = true` + coupled `latent_space = true` validate & run.
    for scale in OmniScale::ALL {
        let scfg =
            OmniModelConfig::new(scale, [32, 32], 2, 1, WorldActionConfig::Discrete { num_actions: 2 })
                .with_p2_head(true);
        scfg.validate().unwrap();
        let sm = FoloOmniModel::new(scfg, &mut Rng::seed(1134)).unwrap();
        let _g = no_grad();
        let (sh, sn, _) = sm.forward_vision(&x).unwrap();
        assert_eq!(sn.n2.as_ref().unwrap().dims(), [1, scale.spec().encoder[2], 8, 8]);
        assert_eq!(sh.anchors.len(), 85);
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
        let lm = FoloOmniModel::new(lat_cfg, &mut Rng::seed(1135)).unwrap();
        let lx = Tensor::randn([1, 4, 32, 32], 0.0, 0.3, &mut Rng::seed(1136));
        let (lh, ln, _) = lm.forward_vision(&lx).unwrap();
        assert_eq!(ln.n2.as_ref().unwrap().dims(), [1, 32, 8, 8]);
        assert_eq!((lh.anchors.len(), lh.anchors.levels[0].stride), (85, 16));
    }

    // 3. `.folo` roundtrip + sentinel validation rejects missing P2 tensors.
    let meta = OmniWeightsMeta::new(p2_cfg.clone(), OdeSolver::Euler, 1, None).unwrap();
    let bytes = write_omni_weights_to_bytes(&m_on, &meta, None).unwrap();
    let (loaded, lmeta) = load_omni_weights_from_bytes(bytes).unwrap();
    assert!(lmeta.model.p2_head);
    let loaded_map: HashMap<String, Tensor> =
        loaded.named_tensors().into_iter().map(|nt| (nt.name, nt.tensor)).collect();
    for nt in m_on.named_tensors() {
        assert_bits_eq(&nt.tensor, loaded_map.get(&nt.name).expect("loaded tensor"), &nt.name);
    }
    for drop_name in [
        "neck.out2_proj.conv.weight",
        "detect_head.cls.p2.out.weight",
        "detect_head.box.p2.out.weight",
        "detect_head.o2o.p2.cls.out.weight",
    ] {
        let filtered: Vec<(String, Tensor)> = m_on
            .named_tensors()
            .into_iter()
            .filter(|nt| nt.name != drop_name)
            .map(|nt| (nt.name, nt.tensor))
            .collect();
        assert!(
            load_omni_weights_from_bytes(write_raw_omni_bytes(&meta, filtered)).is_err(),
            "missing sentinel `{drop_name}` must fail validation"
        );
    }
}

#[test]
fn p2_head_with_dfl_margin_decode_parity_cpu_and_gpu() {
    // Combined `p2_head = true` + `dfl_margin = 2`: verify 4-level current (`[4, 8, 16, 32]`) and
    // 3-level anticipated (`[8, 16, 32]`) decode shrink boxes identically across eager `forward_vision`,
    // `detect_image`, `TemporalDetectEngine`, and `OmniReflexRunner` on CPU and planned GPU paths.
    let cfg2 =
        tiny_cfg(32, 32, 2, 2).with_reg_max(4).with_iou_head(true).with_p2_head(true).with_dfl_margin(2);
    let m2 = FoloOmniModel::new(cfg2.clone(), &mut Rng::seed(3301)).unwrap();
    perturb_zero_inits(&m2, &mut Rng::seed(3302));
    {
        let _ng = no_grad();
        let bias4: Vec<f32> = (0..4).flat_map(|_| [-1.0f32, 1.5, -10.0, -10.0]).collect();
        let b_t = Tensor::from_vec(bias4, [16]).unwrap();
        let p2 = m2.detect_head.p2_level.as_ref().expect("p2 level");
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

    // Weight-identical `dfl_margin = 0` model must emit wider boxes (by ~2 * margin = 4 px).
    let m0 = FoloOmniModel::new(cfg2.with_dfl_margin(0), &mut Rng::seed(3301)).unwrap();
    {
        let _ng = no_grad();
        for (dst, src) in m0.named_tensors().into_iter().zip(m2.named_tensors()) {
            dst.tensor.copy_from(&src.tensor).unwrap();
        }
    }
    m0.eval();

    let imgs: Vec<_> = (0..4u8).map(|i| make_test_image(32, 32, 90 + i * 11)).collect();
    let nms = NmsConfig { conf: 0.25, iou: 0.7, ..NmsConfig::default() };
    let alpha = DEFAULT_IOU_FUSION_ALPHA;
    let x0 = folo_world::image_to_neg_one_tensor(&imgs[0], Device::Cpu, DType::F32).unwrap();
    let eager_cpu = {
        let _ng = no_grad();
        let (head, _, _) = m2.forward_vision(&x0).unwrap();
        assert_eq!((head.anchors.len(), head.anchors.levels[0].stride, head.anchors.dfl_margin), (85, 4, 2));
        head.detections(&nms, alpha).unwrap().pop().unwrap()
    };
    assert!(!eager_cpu.is_empty());
    let det_cpu = m2.detect_image(&imgs[0], &nms, alpha).unwrap();
    assert_dets_close(&det_cpu, &eager_cpu, 1e-6, 1e-6, "cpu p2+dfl2 detect_image");

    let det_m0 = m0.detect_image(&imgs[0], &nms, alpha).unwrap();
    assert!(!det_m0.is_empty());
    let min_w_m2 = eager_cpu.iter().map(|d| d.bbox.width()).fold(f32::INFINITY, f32::min);
    let min_w_m0 = det_m0.iter().map(|d| d.bbox.width()).fold(f32::INFINITY, f32::min);
    assert!(
        min_w_m0 > min_w_m2 + 3.5,
        "dfl_margin=2 must shrink P2 boxes vs dfl_margin=0 (min_w_m0={min_w_m0:.3}, min_w_m2={min_w_m2:.3})"
    );

    let mut reflex_cpu = OmniReflexRunner::new(nms.clone(), alpha).unwrap();
    let r0_cpu = reflex_cpu.step(&m2, None, &imgs[0]).unwrap();
    assert_dets_close(&r0_cpu.detections, &eager_cpu, 1e-6, 1e-6, "cpu p2+dfl2 reflex");

    let mut td_cpu = TemporalDetectEngine::new(m2.clone_weights().unwrap(), nms.clone(), alpha).unwrap();
    let t0_cpu = td_cpu.reset(&imgs[0], 0).unwrap();
    assert_dets_close(&t0_cpu.detections, &eager_cpu, 1e-6, 1e-6, "cpu p2+dfl2 temporal reset");
    let t1_cpu = td_cpu.detect_next(&imgs[1], Some(&Action::Discrete(1))).unwrap();
    let t2_cpu = td_cpu.detect_next(&imgs[2], Some(&Action::Discrete(2))).unwrap();
    let t3_cpu = td_cpu.detect_next(&imgs[3], Some(&Action::Discrete(3))).unwrap();
    assert!(
        !t1_cpu.anticipated_detections.is_empty()
            && !t2_cpu.anticipated_detections.is_empty()
            && !t3_cpu.anticipated_detections.is_empty()
    );

    let Some(gpu_dev) = gpu() else { return };
    let _guard = gpu_plan_lock();
    let m2_gpu = clone_eval_on(&m2, gpu_dev, DType::F32);
    let _ = m2_gpu.detect_image(&imgs[0], &nms, alpha).unwrap();
    let det_gpu = m2_gpu.detect_image(&imgs[0], &nms, alpha).unwrap();
    assert_dets_close(&det_gpu, &eager_cpu, 1e-4, 1e-3, "gpu p2+dfl2 detect_image planned");

    // Non-default `iou_alpha = 0.3` bypasses sparse GPU candidate decode and forces planned
    // raw-head reconstruction (`unpack_head_output`) for both 4-level current (`detect_image`)
    // and 3-level future (`OmniRolloutEngine::step` -> `anticipated_detections`).
    let raw_alpha = 0.3f32;
    let eager_raw_cpu = {
        let _ng = no_grad();
        m2.forward_vision(&x0).unwrap().0.detections(&nms, raw_alpha).unwrap().pop().unwrap()
    };
    assert!(!eager_raw_cpu.is_empty());
    let _ = m2_gpu.detect_image(&imgs[0], &nms, raw_alpha).unwrap();
    let det_raw_gpu = m2_gpu.detect_image(&imgs[0], &nms, raw_alpha).unwrap();
    assert_dets_close(&det_raw_gpu, &eager_raw_cpu, 1e-4, 1e-3, "gpu p2+dfl2 raw-head detect_image replay");

    let scfg_raw = SampleConfig::new(OdeSolver::Euler, 1).with_deterministic_init(true);
    let mut ro_cpu = OmniRolloutEngine::new(m2.clone_weights().unwrap(), scfg_raw, 77).unwrap();
    let mut ro_gpu = OmniRolloutEngine::new(clone_eval_on(&m2, gpu_dev, DType::F32), scfg_raw, 77).unwrap();
    ro_cpu.reset_frames(&imgs[..2], Some(77)).unwrap();
    ro_gpu.reset_frames(&imgs[..2], Some(77)).unwrap();
    for step_idx in 0..2u32 {
        let act = Action::Discrete(step_idx + 1);
        let cpu_s = ro_cpu.step(&act).unwrap();
        let gpu_s = ro_gpu.step(&act).unwrap();
        let ant_cpu = cpu_s.anticipated_detections(ro_cpu.model(), &nms, raw_alpha).unwrap();
        let ant_gpu = gpu_s.anticipated_detections(ro_gpu.model(), &nms, raw_alpha).unwrap();
        assert!(!ant_cpu.is_empty());
        assert_dets_close(
            &ant_gpu,
            &ant_cpu,
            1e-3,
            5e-3,
            &format!("gpu p2+dfl2 raw-head rollout ant[{step_idx}]"),
        );
    }

    let mut reflex_gpu = OmniReflexRunner::new(nms.clone(), alpha).unwrap();
    let r0_gpu = reflex_gpu.step(&m2_gpu, None, &imgs[0]).unwrap();
    let r1_gpu = reflex_gpu.step(&m2_gpu, None, &imgs[0]).unwrap();
    let r2_gpu = reflex_gpu.step(&m2_gpu, None, &imgs[0]).unwrap();
    assert!(
        r1_gpu.used_plan || r2_gpu.used_plan,
        "reflex runner must replay GPU plan for p2+dfl2 (refusal={:?})",
        reflex_gpu.plan_refusal()
    );
    assert_dets_close(&r0_gpu.detections, &eager_cpu, 1e-4, 1e-3, "gpu p2+dfl2 reflex f0");
    assert_dets_close(&r1_gpu.detections, &eager_cpu, 1e-4, 1e-3, "gpu p2+dfl2 reflex f1");
    assert_dets_close(&r2_gpu.detections, &eager_cpu, 1e-4, 1e-3, "gpu p2+dfl2 reflex replay");

    let (mut td_plan, mut td_eager) = td_pair(&m2, gpu_dev, DType::F32, None, &nms);
    let _ = td_plan.reset(&imgs[0], 0).unwrap();
    let _ = td_eager.reset(&imgs[0], 0).unwrap();
    for (step_idx, (img, act, cpu_out)) in
        [(&imgs[1], 1u32, &t1_cpu), (&imgs[2], 2u32, &t2_cpu), (&imgs[3], 3u32, &t3_cpu)]
            .into_iter()
            .enumerate()
    {
        let eg = td_eager.detect_next(img, Some(&Action::Discrete(act))).unwrap();
        let pl = td_plan.detect_next(img, Some(&Action::Discrete(act))).unwrap();
        assert_dets_close(
            &pl.detections,
            &eg.detections,
            1e-4,
            1e-3,
            &format!("gpu p2+dfl2 cur[{step_idx}]"),
        );
        assert_dets_close(
            &pl.anticipated_detections,
            &eg.anticipated_detections,
            1e-4,
            1e-3,
            &format!("gpu p2+dfl2 ant[{step_idx}]"),
        );
        assert_dets_close(
            &pl.detections,
            &cpu_out.detections,
            1e-3,
            5e-3,
            &format!("gpu vs cpu p2+dfl2 cur[{step_idx}]"),
        );
        assert_dets_close(
            &pl.anticipated_detections,
            &cpu_out.anticipated_detections,
            1e-3,
            5e-3,
            &format!("gpu vs cpu p2+dfl2 ant[{step_idx}]"),
        );
    }
    assert!(
        td_plan.plan_replays() >= 1,
        "TemporalDetectEngine must replay GPU plan for p2+dfl2 (refusal={:?})",
        td_plan.plan_refusal()
    );
}
