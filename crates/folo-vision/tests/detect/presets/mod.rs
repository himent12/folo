//! Inference preset resolution, COCO-fit identity propagation/invalidation, override precedence,
//! device latency-budget profiling, and resolved `Predictor` execution tests.

use std::collections::BTreeMap;
use std::panic::{AssertUnwindSafe, catch_unwind};

use folo_api::{InferencePreset, InferenceTask};
use folo_core::rng::Rng;
use folo_data::Image;
use folo_nn::io::{FileKind, LoadOptions, Metadata, ModelConfig, ModelFile, Purpose};
use folo_test_support::TestDir;
use folo_vision::fusion::{BoxFusion, FUSION_IOU, ScoreRule};
use folo_vision::model::v2::{DEFAULT_IOU_FUSION_ALPHA, FoloV2Config};
use folo_vision::model::{Detector, FoloModel, HeadMode};
use folo_vision::nms::NmsKind;
use folo_vision::preset::{
    COCO_CLASSES, COCO_FIT_META_KEY, CheckpointProfile, CheckpointTier, FAST_IOU, MAX_PROFILE_WARMUP,
    MultiViewMode, PREDICT_CONF, PresetOverrides, PresetTimingSamples, ProfileConfig, ProfileMeta, RANK_IOU,
    VAL_CONF, is_coco_classes, percentile, profile_detector, profile_predictor, profile_predictor_while,
    propagate_coco_fit, recommend_profile, resolve_all_presets, resolve_inference, synthetic_probe_image,
};
use folo_vision::{Precision, PredictConfig, Predictor};

use crate::common::{det_bits, fused_v1, fused_v2};

fn coco_names() -> Vec<String> {
    COCO_CLASSES.iter().map(|&s| s.to_string()).collect()
}

fn coco_profile(arch: &str, family: &str, scale: &str) -> CheckpointProfile {
    CheckpointProfile {
        arch: arch.into(),
        family: family.into(),
        scale: scale.into(),
        default_head: HeadMode::O2m,
        has_o2o: false,
        has_iou_head: false,
        reg_max: 16,
        in_channels: 3,
        strides: [8, 16, 32],
        imgsz: 640,
        is_coco_classes: true,
        coco_fit: true,
        is_int8: false,
    }
}

#[test]
fn preset_resolution_tiers_overrides_and_errors() {
    use InferencePreset::{Accurate, Balanced, Fast};
    use InferenceTask::{Predict, Val};

    let ov = PresetOverrides::default();
    let coco = coco_profile("folo-n", "folo", "n");
    for profile in [&coco, &coco_profile("folo2-s", "folo2", "s")] {
        for (pr, fusion, score, iou, edges) in [
            (Fast, BoxFusion::None, ScoreRule::None, FAST_IOU, false),
            (Balanced, BoxFusion::Sebf, ScoreRule::DflRank, RANK_IOU, false),
            (Accurate, BoxFusion::Sebf, ScoreRule::DflRank, RANK_IOU, true),
        ] {
            for (task, conf, rect, multi) in
                [(Predict, PREDICT_CONF, true, false), (Val, VAL_CONF, false, true)]
            {
                let r = resolve_inference(profile, Some(pr), task, &ov).unwrap();
                assert_eq!(
                    (r.fusion, r.score, r.iou, r.refine_edges, r.conf, r.rect, r.multi_label),
                    (fusion, score, iou, edges, conf, rect, multi)
                );
                if pr == Balanced {
                    assert!(
                        r.tier == CheckpointTier::CocoO2m && r.fusion_iou == FUSION_IOU && r.notes.is_empty()
                    );
                }
            }
        }
    }
    let legacy = resolve_inference(&coco, None, Val, &ov).unwrap();
    assert!(
        legacy.preset.is_none()
            && legacy.same_execution_as(&resolve_inference(&coco, Some(Fast), Val, &ov).unwrap())
    );

    // Custom/unmarked/mismatched/iou_head/o2o/rgbd/non-standard tiers
    let pred = |p: &CheckpointProfile, pr| resolve_inference(p, Some(pr), Predict, &ov).unwrap();
    let mut custom = coco.clone();
    custom.is_coco_classes = false;
    let mut unmarked = coco.clone();
    unmarked.coco_fit = false;
    for p in [&custom, &unmarked] {
        for (pr, fusion, score, iou) in [
            (Fast, BoxFusion::None, ScoreRule::None, FAST_IOU),
            (Balanced, BoxFusion::Sebf, ScoreRule::None, FAST_IOU),
            (Accurate, BoxFusion::Sebf, ScoreRule::DflLoop, RANK_IOU),
        ] {
            let r = pred(p, pr);
            assert_eq!(
                (r.tier, r.fusion, r.score, r.iou, r.refine_edges),
                (CheckpointTier::CustomO2m, fusion, score, iou, false)
            );
            assert_eq!(r.notes.iter().any(|n| n.contains("--coco-fit")), pr != Fast && p.is_coco_classes);
        }
    }
    assert!(unmarked.coco_mismatches().is_empty());
    type ProfileEdit = (&'static str, fn(&mut CheckpointProfile));
    let edits: [ProfileEdit; 5] = [
        ("80 COCO classes", |p| p.is_coco_classes = false),
        ("reg_max is 8", |p| p.reg_max = 8),
        ("strides", |p| p.strides = [4, 8, 16]),
        ("4 input channels", |p| p.in_channels = 4),
        ("iou_head", |p| p.has_iou_head = true),
    ];
    for (what, edit) in edits {
        let mut other = unmarked.clone();
        edit(&mut other);
        let m = other.coco_mismatches();
        assert!(m.len() == 1 && m[0].contains(what), "{what}: {m:?}");
        assert!(pred(&other, Accurate).notes.iter().all(|n| !n.contains("--coco-fit")));
    }

    let mut iou_h = coco_profile("folo2-n", "folo2", "n");
    iou_h.has_iou_head = true;
    let ib = pred(&iou_h, Balanced);
    assert_eq!(
        (ib.tier, ib.fusion, ib.score, ib.iou_alpha),
        (CheckpointTier::IouHeadO2m, BoxFusion::Sebf, ScoreRule::None, DEFAULT_IOU_FUSION_ALPHA)
    );
    assert!(pred(&iou_h, Accurate).same_execution_as(&ib));

    let mut o2o = coco.clone();
    (o2o.default_head, o2o.has_o2o) = (HeadMode::O2o, true);
    assert_eq!(
        (pred(&o2o, Balanced).tier, pred(&o2o, Balanced).fusion),
        (CheckpointTier::O2o, BoxFusion::None)
    );
    assert!(pred(&o2o, Accurate).same_execution_as(&pred(&o2o, Balanced)));
    let o_as_o2m = resolve_inference(
        &o2o,
        Some(Accurate),
        Predict,
        &PresetOverrides { head: Some(HeadMode::O2m), ..ov.clone() },
    )
    .unwrap();
    assert_eq!(
        (o_as_o2m.tier, o_as_o2m.score, o_as_o2m.refine_edges),
        (CheckpointTier::CocoO2m, ScoreRule::DflRank, true)
    );

    let mut rgbd = coco_profile("folo2-n", "folo2", "n");
    rgbd.in_channels = 4;
    assert_eq!(
        (pred(&rgbd, Accurate).score, pred(&rgbd, Accurate).refine_edges),
        (ScoreRule::DflLoop, false)
    );
    assert!(
        resolve_inference(
            &rgbd,
            Some(Fast),
            Predict,
            &PresetOverrides { refine_edges: Some(true), ..ov.clone() }
        )
        .unwrap_err()
        .to_string()
        .contains("3-channel RGB")
    );

    let mut non_std = iou_h;
    non_std.reg_max = 1;
    assert!(
        pred(&non_std, Balanced).tier == CheckpointTier::NonStandard
            && pred(&non_std, Accurate).same_execution_as(&pred(&non_std, Balanced))
    );

    // Overrides & unsupported combinations
    let tta = PresetOverrides { multi_view: MultiViewMode::Tta, ..ov.clone() };
    let acc_tta = resolve_inference(&coco, Some(Accurate), Predict, &tta).unwrap();
    assert!(!acc_tta.refine_edges && acc_tta.notes.iter().any(|n| n.contains("TTA")));
    assert!(
        resolve_inference(&coco, Some(Fast), Predict, &PresetOverrides { refine_edges: Some(true), ..tta })
            .is_err()
    );

    let linear = PresetOverrides { nms_kind: Some(NmsKind::SoftLinear), ..ov.clone() };
    let soft = resolve_inference(&coco, Some(Balanced), Predict, &linear).unwrap();
    assert_eq!(
        (soft.nms_kind, soft.fusion, soft.score, soft.iou),
        (NmsKind::SoftLinear, BoxFusion::None, ScoreRule::None, FAST_IOU)
    );
    assert!(
        resolve_inference(
            &coco,
            Some(Balanced),
            Predict,
            &PresetOverrides { fusion: Some(BoxFusion::Sebf), ..linear }
        )
        .is_err()
    );

    let mg = resolve_inference(
        &coco,
        Some(Fast),
        Predict,
        &PresetOverrides { nms_kind: Some(NmsKind::MatrixGaussian { sigma: 0.6 }), ..ov.clone() },
    )
    .unwrap()
    .to_api();
    assert_eq!((mg.nms_kind.as_str(), mg.nms_sigma), ("matrix_gaussian", Some(0.6)));
    let no_sc = resolve_inference(
        &coco,
        Some(Balanced),
        Val,
        &PresetOverrides { score: Some(ScoreRule::None), ..ov.clone() },
    )
    .unwrap();
    assert_eq!((no_sc.iou, no_sc.overrides.contains(&"score".into())), (FAST_IOU, true));

    for bad in [
        PresetOverrides { head: Some(HeadMode::O2o), ..ov.clone() },
        PresetOverrides { conf: Some(f32::NAN), ..ov.clone() },
        PresetOverrides { iou: Some(f32::INFINITY), ..ov.clone() },
        PresetOverrides { fusion_iou: Some(-0.1), ..ov.clone() },
        PresetOverrides { iou_alpha: Some(1.0), ..ov.clone() },
        PresetOverrides { max_det: Some(0), ..ov.clone() },
        PresetOverrides { imgsz: Some(650), ..ov },
    ] {
        assert!(resolve_inference(&coco, Some(Balanced), Predict, &bad).is_err());
    }
    assert!(resolve_inference(&coco, Some(InferencePreset::Unknown), Predict, &Default::default()).is_err());
    assert!(resolve_inference(&coco, Some(Balanced), InferenceTask::Unknown, &Default::default()).is_err());
}

#[test]
fn coco_fit_metadata_propagation_and_invalidation() {
    let v1_coco = |seed| {
        let mut m = FoloModel::with_rng(ModelConfig::new("n", 80).unwrap(), &mut Rng::seed(seed)).unwrap();
        m.set_classes(coco_names()).unwrap();
        m
    };
    let mut d1 = Detector::from(v1_coco(7));
    let p_un = d1.checkpoint_profile();
    assert!(
        p_un == CheckpointProfile::from_metadata(&d1.metadata().unwrap())
            && p_un.is_coco_classes
            && !p_un.coco_fit
            && is_coco_classes(d1.classes())
    );
    assert_eq!(p_un.tier_for(HeadMode::O2m), CheckpointTier::CustomO2m);

    d1.set_coco_fit(true);
    let dir = TestDir::new("presets-coco-fit");
    let save_open = |m: &FoloModel, name: &str| {
        let p = dir.path().join(name);
        m.save(&p).unwrap();
        ModelFile::open(&p).unwrap()
    };
    let (coco_f, unmarked_v1) = (save_open(d1.as_v1().unwrap(), "coco.folo"), v1_coco(12));
    let unmarked_f = save_open(&unmarked_v1, "custom.folo");
    let loaded = Detector::from_file(&coco_f, Purpose::Inference).unwrap().0;
    assert!(
        loaded.coco_fit()
            && CheckpointProfile::from_file(&coco_f).tier_for(HeadMode::O2m) == CheckpointTier::CocoO2m
    );

    loaded.transfer_from(&unmarked_f).unwrap();
    assert!(!loaded.coco_fit());
    for (purpose, want) in [(Purpose::Inference, true), (Purpose::Training, false)] {
        unmarked_v1.load(&coco_f, LoadOptions::strict(purpose)).unwrap();
        assert_eq!(unmarked_v1.coco_fit(), want);
    }
    let fresh = v1_coco(8);
    fresh.transfer_from(&coco_f).unwrap();
    assert!(!fresh.coco_fit());

    let mut derived = coco_f.metadata().clone();
    derived.extra.remove(COCO_FIT_META_KEY);
    propagate_coco_fit(&coco_f, &mut derived);
    assert_eq!(derived.extra.get(COCO_FIT_META_KEY).map(String::as_str), Some("true"));
    propagate_coco_fit(&unmarked_f, &mut derived);
    assert!(!derived.extra.contains_key(COCO_FIT_META_KEY));

    let mut bad_order = coco_names();
    bad_order.swap(0, 1);
    let mut m_bad =
        Metadata::new(FileKind::Weights, ModelConfig::new("n", 80).unwrap(), bad_order, 640).unwrap();
    m_bad.extra.insert(COCO_FIT_META_KEY.into(), "true".into());
    assert_eq!(CheckpointProfile::from_metadata(&m_bad).tier_for(HeadMode::O2m), CheckpointTier::CustomO2m);
    m_bad.classes = coco_names();
    m_bad.config.strides = vec![4, 8, 16, 32];
    assert_eq!(CheckpointProfile::from_metadata(&m_bad).strides, [0, 0, 0]);
}

#[test]
fn recommend_profile_and_profiler_state_restoration() {
    use InferencePreset::{Accurate, Balanced, Fast};
    use InferenceTask::{Predict, Val};

    let coco = coco_profile("folo-n", "folo", "n");
    let resolved = resolve_all_presets(&coco, Predict, &Default::default()).unwrap();
    let mk_s = |pr, vals: &[f64]| {
        let mut s = PresetTimingSamples::with_capacity(pr, vals.len());
        vals.iter().for_each(|&v| s.push(v, v * 0.1, v * 0.8, v * 0.1, 5));
        s
    };
    let timings = |[f, b, a]: [f64; 3], n: usize| {
        [mk_s(Fast, &vec![f; n]), mk_s(Balanced, &vec![b; n]), mk_s(Accurate, &vec![a; n])]
    };
    let samples = timings([11.0, 15.0, 20.0], 3);
    let meta = || ProfileMeta {
        model_id: Some("m_1".into()),
        arch: "folo-n".into(),
        device: "cpu".into(),
        precision: "f32".into(),
        task: Predict,
        probe_size: [640, 480],
        probe_source: "synthetic".into(),
        warmup: 1,
        repeats: 3,
    };
    for (budget, req, exp, meets) in [
        (Some(25.0), None, Accurate, Some(true)),
        (Some(16.0), None, Balanced, Some(true)),
        (Some(12.0), None, Fast, Some(true)),
        (Some(5.0), None, Fast, Some(false)),
        (Some(12.0), Some(Accurate), Fast, Some(true)),
        (None, None, Balanced, None),
    ] {
        let r = recommend_profile(meta(), &resolved, &samples, budget, req).unwrap();
        assert_eq!(
            (r.recommended, r.meets_budget, r.selected, r.overridden),
            (exp, meets, req.unwrap_or(exp), req.is_some())
        );
    }
    assert!(
        (percentile(&[10., 20., 30., 40.], 0.5) - 25.0).abs() < 1e-9
            && percentile(&[10., 20.], f64::NAN) == 0.0
    );

    // Identical tiers, non-monotonic timings, tie-breaking, and invalid inputs
    let mut iou = coco_profile("folo2-n", "folo2", "n");
    iou.has_iou_head = true;
    let iou_res = resolve_all_presets(&iou, Predict, &Default::default()).unwrap();
    assert_eq!(
        recommend_profile(meta(), &iou_res, &samples, Some(25.0), None).unwrap().recommended,
        Balanced
    );
    for (tiers, vals, exp) in [
        (&resolved, [22.0, 18.8, 19.9], Balanced),
        (&resolved, [18.0, 18.0, 20.0], Fast),
        (&iou_res, [20.0, 18.0, 17.0], Balanced),
    ] {
        assert_eq!(
            recommend_profile(meta(), tiers, &timings(vals, 2), Some(5.0), None).unwrap().recommended,
            exp
        );
    }
    let tiny_b =
        recommend_profile(meta(), &resolved, &timings([0.010031, 0.01004, 0.01005], 1), Some(0.01002), None)
            .unwrap();
    assert!(tiny_b.reason.contains("0.010031 ms") && !tiny_b.reason.contains("0.01 ms"));
    for bad in [f64::NAN, f64::INFINITY, -0.5] {
        assert!(
            recommend_profile(meta(), &resolved, &timings([10., 15., bad], 1), Some(25.0), None).is_err()
        );
    }
    assert!(
        recommend_profile(
            meta(),
            &resolved,
            &[samples[1].clone(), samples[0].clone(), samples[2].clone()],
            Some(25.0),
            None
        )
        .is_err()
    );
    assert!(
        recommend_profile(ProfileMeta { task: Val, ..meta() }, &resolved, &samples, Some(25.0), None)
            .is_err()
    );

    // End-to-end profile_predictor + state restoration on error / interrupt / panic + from_resolved / apply_resolved
    let mut m = fused_v1("n", 3, HeadMode::O2m, 11, false);
    m.set_imgsz(64);
    let init_cfg = PredictConfig { imgsz: 64, conf: 0.42, iou: 0.55, ..Default::default() };
    let mut pred = Predictor::new(m, init_cfg.clone()).unwrap();
    let probe = synthetic_probe_image(64, 48);
    let imgs = Some(std::slice::from_ref(&probe));
    let small_cfg = |task, budget_ms, head| ProfileConfig {
        task,
        budget_ms,
        warmup: Some(1),
        repeats: Some(1),
        overrides: PresetOverrides { imgsz: Some(64), head, ..Default::default() },
        ..Default::default()
    };
    let rep = profile_predictor(&mut pred, imgs, &small_cfg(Predict, Some(10_000.0), None)).unwrap();
    assert_eq!((rep.presets.len(), rep.probe_source.as_str(), rep.recommended), (3, "image", Accurate));
    let val_rep = profile_predictor(&mut pred, imgs, &small_cfg(Val, None, None)).unwrap();
    assert!(
        val_rep.presets.iter().all(|e| e.effective.multi_label
            && !e.effective.rect
            && (e.effective.conf - VAL_CONF).abs() < 1e-6)
    );

    let mut pred_v2 = Predictor::new_v2(
        fused_v2(FoloV2Config::new("n", 2).unwrap().with_head(HeadMode::O2o), 13, None),
        PredictConfig { imgsz: 64, ..Default::default() },
    )
    .unwrap();
    let v2_rep = profile_predictor(&mut pred_v2, None, &small_cfg(Predict, None, None)).unwrap();
    assert_eq!(v2_rep.presets[0].median_ms.to_bits(), v2_rep.presets[2].median_ms.to_bits());

    let pcc = BTreeMap::from([(0, 0.33)]);
    pred_v2.set_per_class_conf(Some(pcc.clone())).unwrap();
    pred_v2.set_conf_inclusive(true);
    pred_v2.set_multi_label(true);
    pred_v2.set_refine_edges(true).unwrap();
    pred_v2.set_max_nms(Some(100));
    let o2o_cfg = pred_v2.config().clone();
    let check_restored = |p: &Predictor| {
        assert_eq!(
            (p.config(), p.detector().head_mode(), p.max_nms(), p.per_class_conf()),
            (&o2o_cfg, HeadMode::O2o, Some(100), Some(&pcc))
        );
        assert!(p.conf_inclusive() && p.multi_label() && p.refine_edges());
    };
    let ov_cfg = small_cfg(Predict, None, Some(HeadMode::O2m));
    assert!(
        profile_predictor(
            &mut pred_v2,
            Some(&[Image { width: 64, height: 48, data: vec![] }]),
            &Default::default()
        )
        .is_err()
    );
    check_restored(&pred_v2);
    assert!(
        profile_predictor(&mut pred_v2, imgs, &ov_cfg)
            .unwrap()
            .presets
            .iter()
            .all(|e| e.effective.head == "o2m")
    );
    check_restored(&pred_v2);
    let interrupt = |p: &mut Predictor, unwind: bool| {
        let mut first = true;
        profile_predictor_while(p, imgs, &ov_cfg, || {
            if std::mem::take(&mut first) {
                true
            } else if unwind {
                panic!("interrupted")
            } else {
                false
            }
        })
    };
    assert!(interrupt(&mut pred_v2, false).unwrap().is_none());
    check_restored(&pred_v2);
    assert!(catch_unwind(AssertUnwindSafe(|| interrupt(&mut pred_v2, true))).is_err());
    check_restored(&pred_v2);

    let mut bad_det = Detector::from(fused_v1("n", 3, HeadMode::O2m, 17, false));
    bad_det.set_imgsz(650);
    assert!(profile_detector(bad_det, Precision::F32, imgs, &small_cfg(Predict, None, None)).is_ok());

    // from_resolved / apply_resolved toggle multi_label + refine_edges
    let mut det_ml = Detector::from(fused_v1("n", 2, HeadMode::O2m, 19, false));
    det_ml.set_imgsz(32);
    let probe32 = synthetic_probe_image(32, 32);
    let res = |d: &Detector, pr, on| {
        resolve_inference(
            &d.checkpoint_profile(),
            Some(pr),
            Predict,
            &PresetOverrides {
                imgsz: Some(32),
                conf: Some(0.0),
                iou: Some(1.0),
                max_det: Some(100),
                multi_label: Some(on),
                refine_edges: Some(on),
                ..Default::default()
            },
        )
        .unwrap()
    };
    let ml_r = res(&det_ml, Fast, true);
    let mut pred_ml = Predictor::from_resolved(det_ml, &ml_r).unwrap();
    let pr_r = pred_ml.predict(&probe32).unwrap();
    assert_eq!(
        det_bits(&pr_r.detections),
        det_bits(&pred_ml.predict_refined_edges(&probe32).unwrap().detections)
    );
    let sl_r = res(pred_ml.detector(), Balanced, false);
    pred_ml.apply_resolved(&sl_r).unwrap();
    let sl = pred_ml.predict(&probe32).unwrap();
    assert!(pr_r.detections.len() > 21 && sl.detections.len() <= 21);

    let mut rgbd_cfg = FoloV2Config::new("n", 2).unwrap();
    rgbd_cfg.in_channels = 4;
    let mut pred_rgbd =
        Predictor::new_v2(fused_v2(rgbd_cfg, 23, None), PredictConfig { imgsz: 64, ..Default::default() })
            .unwrap();
    assert!(pred_rgbd.set_refine_edges(true).is_err());

    for bad in [
        ProfileConfig { budget_ms: Some(0.0), ..Default::default() },
        ProfileConfig { budget_ms: Some(f64::NAN), ..Default::default() },
        ProfileConfig { warmup: Some(MAX_PROFILE_WARMUP + 1), ..Default::default() },
        ProfileConfig { repeats: Some(0), ..Default::default() },
        ProfileConfig {
            overrides: PresetOverrides { multi_view: MultiViewMode::Tta, ..Default::default() },
            ..Default::default()
        },
    ] {
        assert!(profile_predictor(&mut pred_v2, None, &bad).is_err());
    }
    assert!(profile_predictor(&mut pred_v2, Some(&[]), &Default::default()).is_err());
}
