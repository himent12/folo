//! Automatic device/model latency-budget profiling and resolved `Predictor` execution tests.

use std::collections::BTreeMap;

use folo_api::{ImageSize, InferencePreset, InferenceTask};
use folo_data::Image;
use folo_vision::fusion::{BoxFusion, ScoreRule};
use folo_vision::model::v2::FoloV2Config;
use folo_vision::model::{Detector, HeadMode};
use folo_vision::preset::{
    MAX_PROFILE_WARMUP, MultiViewMode, PresetOverrides, PresetTimingSamples, ProfileConfig, ProfileMeta,
    VAL_CONF, percentile, profile_detector, profile_predictor, recommend_profile, resolve_all_presets,
    resolve_inference, synthetic_probe_image,
};
use folo_vision::{Precision, PredictConfig, Predictor};

use super::super::common::{det_bits, fused_v1, fused_v2};
use super::coco_profile;

#[test]
fn recommend_profile_selects_highest_feasible_distinct_tier_and_honors_override() {
    let coco = coco_profile("folo-n", "folo", "n");
    let resolved = resolve_all_presets(&coco, InferenceTask::Predict, &PresetOverrides::default()).unwrap();
    let mk_samples = |preset, vals: &[f64]| {
        let mut s = PresetTimingSamples::with_capacity(preset, vals.len());
        for &v in vals {
            s.push(v, v * 0.1, v * 0.8, v * 0.1, 5);
        }
        s
    };
    let samples = [
        mk_samples(InferencePreset::Fast, &[10.0, 10.5, 11.0, 11.5, 12.0]), // median 11.0
        mk_samples(InferencePreset::Balanced, &[14.0, 14.5, 15.0, 15.5, 16.0]), // median 15.0
        mk_samples(InferencePreset::Accurate, &[19.0, 19.5, 20.0, 20.5, 21.0]), // median 20.0
    ];
    let meta = || ProfileMeta {
        model_id: Some("m_1".into()),
        arch: "folo-n".into(),
        device: "cpu".into(),
        precision: "f32".into(),
        task: InferenceTask::Predict,
        probe_size: [640, 480],
        probe_source: "synthetic".into(),
        warmup: 3,
        repeats: 5,
    };

    // Budget 25 ms -> Accurate feasible
    let r = recommend_profile(meta(), &resolved, &samples, Some(25.0), None).unwrap();
    assert_eq!(
        (r.recommended, r.selected, r.overridden, r.meets_budget),
        (InferencePreset::Accurate, InferencePreset::Accurate, false, Some(true))
    );
    assert_eq!(r.probe_size, ImageSize { width: 640, height: 480 });
    assert!((percentile(&[10.0, 20.0, 30.0, 40.0], 0.5) - 25.0).abs() < 1e-9);

    // Budget 16 ms -> Balanced feasible, Accurate exceeds
    let r = recommend_profile(meta(), &resolved, &samples, Some(16.0), None).unwrap();
    assert_eq!(
        (r.recommended, r.selected, r.meets_budget),
        (InferencePreset::Balanced, InferencePreset::Balanced, Some(true))
    );

    // Budget 12 ms -> Fast feasible, Balanced exceeds
    let r = recommend_profile(meta(), &resolved, &samples, Some(12.0), None).unwrap();
    assert_eq!(
        (r.recommended, r.selected, r.meets_budget),
        (InferencePreset::Fast, InferencePreset::Fast, Some(true))
    );

    // Budget 5 ms -> none feasible, recommends Fast with meets_budget = Some(false)
    let r = recommend_profile(meta(), &resolved, &samples, Some(5.0), None).unwrap();
    assert_eq!(
        (r.recommended, r.selected, r.meets_budget),
        (InferencePreset::Fast, InferencePreset::Fast, Some(false))
    );

    // Override preserved independently of recommendation
    let r =
        recommend_profile(meta(), &resolved, &samples, Some(12.0), Some(InferencePreset::Accurate)).unwrap();
    assert_eq!(
        (r.recommended, r.selected, r.overridden, r.meets_budget),
        (InferencePreset::Fast, InferencePreset::Accurate, true, Some(true))
    );
    assert!(r.reason.contains("overridden to accurate"));

    // No budget -> recommends Balanced checkpoint default
    let r = recommend_profile(meta(), &resolved, &samples, None, None).unwrap();
    assert_eq!(
        (r.recommended, r.selected, r.meets_budget),
        (InferencePreset::Balanced, InferencePreset::Balanced, None)
    );

    // When Accurate == Balanced (e.g. iou_head), never recommends redundant Accurate over Balanced.
    let mut iou = coco_profile("folo2-n", "folo2", "n");
    iou.has_iou_head = true;
    let iou_res = resolve_all_presets(&iou, InferenceTask::Predict, &PresetOverrides::default()).unwrap();
    let r = recommend_profile(meta(), &iou_res, &samples, Some(25.0), None).unwrap();
    assert_eq!(r.recommended, InferencePreset::Balanced);
    assert!(r.reason.contains("identical"));

    // When Balanced == Fast (e.g. explicit fusion=none + score=none on COCO) but Accurate differs via refine_edges,
    // a budget that fits Fast/Balanced but not Accurate must cite Accurate exceeding budget, not Balanced.
    let eq_fb_res = resolve_all_presets(
        &coco,
        InferenceTask::Predict,
        &PresetOverrides {
            fusion: Some(BoxFusion::None),
            score: Some(ScoreRule::None),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(eq_fb_res[1].same_execution_as(&eq_fb_res[0]) && !eq_fb_res[2].same_execution_as(&eq_fb_res[1]));
    let eq_fb_samples = [
        mk_samples(InferencePreset::Fast, &[10.0, 10.0, 10.0]),
        mk_samples(InferencePreset::Balanced, &[10.0, 10.0, 10.0]),
        mk_samples(InferencePreset::Accurate, &[18.0, 18.0, 18.0]),
    ];
    let r = recommend_profile(meta(), &eq_fb_res, &eq_fb_samples, Some(12.0), None).unwrap();
    assert_eq!((r.recommended, r.meets_budget), (InferencePreset::Fast, Some(true)));
    assert!(
        r.reason.contains("balanced uses identical settings") && r.reason.contains("accurate median"),
        "{}",
        r.reason
    );

    // Deterministic non-monotonic timings when no tier meets a sub-0.05 ms budget:
    // must pick the lowest measured distinct median (Balanced here), preserve explicit override,
    // and never format `0.0001` as a misleading `0.0 ms`.
    let nonmono = [
        mk_samples(InferencePreset::Fast, &[22.028, 22.028, 22.028]),
        mk_samples(InferencePreset::Balanced, &[18.831, 18.831, 18.831]),
        mk_samples(InferencePreset::Accurate, &[19.947, 19.947, 19.947]),
    ];
    let r = recommend_profile(meta(), &resolved, &nonmono, Some(0.0001), None).unwrap();
    assert_eq!(
        (r.recommended, r.selected, r.overridden, r.meets_budget),
        (InferencePreset::Balanced, InferencePreset::Balanced, false, Some(false))
    );
    assert!(
        r.reason.contains("(balanced, median 18.83 ms")
            && r.reason.contains("0.0001 ms budget")
            && !r.reason.contains("0.0 ms"),
        "{}",
        r.reason
    );

    // Explicit override still selects the requested tier on non-monotonic over-budget timings.
    let r = recommend_profile(meta(), &resolved, &nonmono, Some(0.0001), Some(InferencePreset::Accurate))
        .unwrap();
    assert_eq!(
        (r.recommended, r.selected, r.overridden, r.meets_budget),
        (InferencePreset::Balanced, InferencePreset::Accurate, true, Some(false))
    );
    assert!(r.reason.contains("overridden to accurate"), "{}", r.reason);

    // Stable tie-break on identical lowest distinct medians (`Fast` before `Balanced`, `Balanced` before `Accurate`),
    // and non-distinct duplicate tiers (like `Accurate == Balanced` on `iou_head`) are never preferred over their canonical tier.
    let tied_fb = [
        mk_samples(InferencePreset::Fast, &[18.0, 18.0, 18.0]),
        mk_samples(InferencePreset::Balanced, &[18.0, 18.0, 18.0]),
        mk_samples(InferencePreset::Accurate, &[20.0, 20.0, 20.0]),
    ];
    let r = recommend_profile(meta(), &resolved, &tied_fb, Some(5.0), None).unwrap();
    assert_eq!((r.recommended, r.meets_budget), (InferencePreset::Fast, Some(false)));

    let tied_ba = [
        mk_samples(InferencePreset::Fast, &[22.0, 22.0, 22.0]),
        mk_samples(InferencePreset::Balanced, &[18.0, 18.0, 18.0]),
        mk_samples(InferencePreset::Accurate, &[18.0, 18.0, 18.0]),
    ];
    let r = recommend_profile(meta(), &resolved, &tied_ba, Some(5.0), None).unwrap();
    assert_eq!((r.recommended, r.meets_budget), (InferencePreset::Balanced, Some(false)));

    let acc_faster_on_iou = [
        mk_samples(InferencePreset::Fast, &[20.0, 20.0, 20.0]),
        mk_samples(InferencePreset::Balanced, &[18.0, 18.0, 18.0]),
        mk_samples(InferencePreset::Accurate, &[17.0, 17.0, 17.0]),
    ];
    let r = recommend_profile(meta(), &iou_res, &acc_faster_on_iou, Some(5.0), None).unwrap();
    assert_eq!((r.recommended, r.meets_budget), (InferencePreset::Balanced, Some(false)));

    // Sub-0.05 ms budget serialization and reason text must preserve median precision without contradicting `meets_budget: false`.
    let sub_ms = [
        mk_samples(InferencePreset::Fast, &[0.010031]),
        mk_samples(InferencePreset::Balanced, &[0.010040]),
        mk_samples(InferencePreset::Accurate, &[0.010050]),
    ];
    let r = recommend_profile(meta(), &resolved, &sub_ms, Some(0.01002), None).unwrap();
    assert_eq!(r.meets_budget, Some(false));
    assert!(
        r.reason.contains("0.010031 ms") && r.reason.contains("0.01002 ms") && !r.reason.contains("0.01 ms"),
        "{}",
        r.reason
    );
    let wire = serde_json::to_value(&r).unwrap();
    assert!(wire["presets"][0]["median_ms"].as_f64().unwrap() > 0.01002, "{wire}");

    // Near-integer budgets (`0.9999999999999` vs `1.0`) and half-to-even ties (`1.125` vs `1.12`) must never contradict.
    let near_one = [
        mk_samples(InferencePreset::Fast, &[1.0]),
        mk_samples(InferencePreset::Balanced, &[2.0]),
        mk_samples(InferencePreset::Accurate, &[3.0]),
    ];
    let r = recommend_profile(meta(), &resolved, &near_one, Some(0.9999999999999), None).unwrap();
    assert_eq!(r.meets_budget, Some(false));
    assert!(r.reason.contains("0.9999999999999 ms budget"), "{}", r.reason);

    let half_tie = [
        mk_samples(InferencePreset::Fast, &[1.125]),
        mk_samples(InferencePreset::Balanced, &[2.0]),
        mk_samples(InferencePreset::Accurate, &[3.0]),
    ];
    let r = recommend_profile(meta(), &resolved, &half_tie, Some(1.12), None).unwrap();
    assert_eq!(r.meets_budget, Some(false));
    assert!(r.reason.contains("1.125 ms") && r.reason.contains("1.12 ms budget"), "{}", r.reason);

    // Reject missing, NaN, Inf, negative, out-of-order samples, `resolved.preset == None`,
    // mismatched `resolved.task != meta.task`, Unknown task, and guard NaN quantile in `percentile`.
    assert_eq!(percentile(&[10.0, 20.0], f64::NAN), 0.0);
    let empty_acc = [
        mk_samples(InferencePreset::Fast, &[10.0]),
        mk_samples(InferencePreset::Balanced, &[15.0]),
        PresetTimingSamples::with_capacity(InferencePreset::Accurate, 0),
    ];
    assert!(recommend_profile(meta(), &resolved, &empty_acc, Some(5.0), None).is_err());

    for bad_val in [f64::NAN, f64::INFINITY, -0.5] {
        let bad_acc = [
            mk_samples(InferencePreset::Fast, &[10.0]),
            mk_samples(InferencePreset::Balanced, &[15.0]),
            mk_samples(InferencePreset::Accurate, &[bad_val]),
        ];
        assert!(recommend_profile(meta(), &resolved, &bad_acc, Some(25.0), None).is_err(), "{bad_val}");
    }
    let swapped = [samples[1].clone(), samples[0].clone(), samples[2].clone()];
    assert!(recommend_profile(meta(), &resolved, &swapped, Some(25.0), None).is_err());

    let mut missing_preset = resolved.clone();
    missing_preset[1].preset = None;
    assert!(recommend_profile(meta(), &missing_preset, &samples, Some(25.0), None).is_err());

    let mut val_meta = meta();
    val_meta.task = InferenceTask::Val;
    assert!(recommend_profile(val_meta, &resolved, &samples, Some(25.0), None).is_err());

    let mut bad_task = meta();
    bad_task.task = InferenceTask::Unknown;
    assert!(recommend_profile(bad_task, &resolved, &samples, Some(25.0), None).is_err());
}

#[test]
fn profile_predictor_runs_end_to_end_and_restores_predictor_state() {
    let mut model = fused_v1("n", 3, HeadMode::O2m, 11, false);
    model.set_imgsz(64);
    let initial_cfg = PredictConfig { imgsz: 64, conf: 0.42, iou: 0.55, ..Default::default() };
    let mut predictor = Predictor::new(model, initial_cfg.clone()).unwrap();
    predictor.set_conf_inclusive(true);

    let probe = synthetic_probe_image(64, 48);
    assert_eq!((probe.width, probe.height, probe.data.len()), (64, 48, 64 * 48 * 3));

    let cfg = ProfileConfig {
        budget_ms: Some(10_000.0),
        warmup: Some(1),
        repeats: Some(2),
        overrides: PresetOverrides { imgsz: Some(64), ..Default::default() },
        ..Default::default()
    };
    let report = profile_predictor(&mut predictor, Some(&[probe]), &cfg).unwrap();
    assert_eq!(report.presets.len(), 3);
    assert_eq!(report.probe_source, "image");
    assert_eq!((report.warmup, report.repeats), (1, 2));
    assert_eq!(report.meets_budget, Some(true));
    assert_eq!(report.recommended, InferencePreset::Accurate);
    assert!(
        report.presets.iter().all(|e| e.median_ms > 0.0 && e.p90_ms >= e.median_ms && e.max_ms >= e.min_ms)
    );

    // Predictor state must be restored exactly (including `head: None` and `conf_inclusive: true`).
    assert_eq!(predictor.config(), &initial_cfg);
    assert!(predictor.conf_inclusive());

    // Also verify default synthetic probe on a FOLO v2 o2o model.
    let v2 = fused_v2(FoloV2Config::new("n", 2).unwrap().with_head(HeadMode::O2o), 13, None);
    let mut pred_v2 = Predictor::new_v2(v2, PredictConfig { imgsz: 64, ..Default::default() }).unwrap();
    let v2_report = profile_predictor(
        &mut pred_v2,
        None,
        &ProfileConfig {
            warmup: Some(1),
            repeats: Some(2),
            overrides: PresetOverrides { imgsz: Some(64), ..Default::default() },
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        (v2_report.probe_source.as_str(), v2_report.recommended),
        ("synthetic", InferencePreset::Balanced)
    );
    assert!(v2_report.presets.iter().all(|e| e.effective.head == "o2o" && !e.effective.refine_edges));
    assert_eq!(v2_report.presets[0].median_ms.to_bits(), v2_report.presets[1].median_ms.to_bits());
    assert_eq!(v2_report.presets[1].median_ms.to_bits(), v2_report.presets[2].median_ms.to_bits());

    // Also verify task = Val profiling applies multi_label + square canvas + conf 0.001 and restores state.
    let val_report = profile_predictor(
        &mut predictor,
        Some(&[synthetic_probe_image(64, 48)]),
        &ProfileConfig {
            task: InferenceTask::Val,
            warmup: Some(1),
            repeats: Some(2),
            overrides: PresetOverrides { imgsz: Some(64), ..Default::default() },
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(val_report.task, InferenceTask::Val);
    assert!(val_report.presets.iter().all(|e| {
        e.effective.multi_label && !e.effective.rect && (e.effective.conf - VAL_CONF).abs() < 1e-6
    }));
    assert_eq!(predictor.config(), &initial_cfg);
    assert!(predictor.conf_inclusive());

    // Reject invalid profile configs and malformed probe images upfront without mutating predictor state.
    let mut pcc = BTreeMap::new();
    pcc.insert(0, 0.33);
    predictor.set_per_class_conf(Some(pcc.clone())).unwrap();
    predictor.set_detailed_timing(true);
    predictor.set_multi_label(true);
    predictor.set_refine_edges(true).unwrap();
    let bad_img = Image { width: 64, height: 48, data: Vec::new() };
    assert!(profile_predictor(&mut predictor, Some(&[bad_img]), &ProfileConfig::default()).is_err());
    assert_eq!(
        (
            predictor.config(),
            predictor.per_class_conf(),
            predictor.conf_inclusive(),
            predictor.multi_label(),
            predictor.refine_edges(),
            predictor.detailed_timing()
        ),
        (&initial_cfg, Some(&pcc), true, true, true, true)
    );

    // `Val` with `imgsz > 8192` passes `resolve_all_presets` but must be rejected upfront before mutating predictor.
    let huge_val = ProfileConfig {
        task: InferenceTask::Val,
        overrides: PresetOverrides { imgsz: Some(8224), ..Default::default() },
        ..Default::default()
    };
    assert!(profile_predictor(&mut predictor, None, &huge_val).is_err());
    assert_eq!(
        (
            predictor.config(),
            predictor.per_class_conf(),
            predictor.detailed_timing(),
            predictor.multi_label(),
            predictor.refine_edges()
        ),
        (&initial_cfg, Some(&pcc), true, true, true)
    );

    // Successful run with `head` override, `per_class_conf`, `refine_edges`, `max_nms`, and `detailed_timing = true` restores every field.
    pred_v2.set_per_class_conf(Some(pcc.clone())).unwrap();
    pred_v2.set_detailed_timing(true);
    pred_v2.set_refine_edges(true).unwrap();
    pred_v2.set_max_nms(Some(100));
    let o2o_cfg = pred_v2.config().clone();
    let head_ov_report = profile_predictor(
        &mut pred_v2,
        Some(&[synthetic_probe_image(64, 48)]),
        &ProfileConfig {
            warmup: Some(1),
            repeats: Some(1),
            overrides: PresetOverrides { imgsz: Some(64), head: Some(HeadMode::O2m), ..Default::default() },
            ..Default::default()
        },
    )
    .unwrap();
    assert!(head_ov_report.presets.iter().all(|e| e.effective.head == "o2m"));
    assert_eq!(
        (
            pred_v2.config(),
            pred_v2.detector().head_mode(),
            pred_v2.per_class_conf(),
            pred_v2.refine_edges(),
            pred_v2.max_nms(),
            pred_v2.detailed_timing()
        ),
        (&o2o_cfg, HeadMode::O2o, Some(&pcc), true, Some(100), true)
    );

    // `profile_detector` honors explicit `overrides.imgsz` even if checkpoint metadata has non-multiple-of-32 `imgsz = 650`.
    let mut bad_imgsz_det = Detector::from(fused_v1("n", 3, HeadMode::O2m, 17, false));
    bad_imgsz_det.set_imgsz(650);
    let det_rep = profile_detector(
        bad_imgsz_det,
        Precision::F32,
        Some(&[synthetic_probe_image(64, 48)]),
        &ProfileConfig {
            warmup: Some(1),
            repeats: Some(1),
            overrides: PresetOverrides { imgsz: Some(64), ..Default::default() },
            ..Default::default()
        },
    )
    .unwrap();
    assert!(det_rep.presets.iter().all(|e| e.effective.imgsz == 64));

    // Public `Predictor::from_resolved` and `apply_resolved` carry BOTH `multi_label` AND `refine_edges`
    // into `predict` / `predict_batch`, matching `predict_refined_edges` bit-for-bit when enabled.
    let mut det_ml = Detector::from(fused_v1("n", 2, HeadMode::O2m, 19, false));
    det_ml.set_imgsz(32);
    let probe32 = synthetic_probe_image(32, 32);
    let ml_edges_res = resolve_inference(
        &det_ml.checkpoint_profile(),
        Some(InferencePreset::Fast),
        InferenceTask::Predict,
        &PresetOverrides {
            imgsz: Some(32),
            conf: Some(0.0),
            iou: Some(1.0),
            max_det: Some(100),
            multi_label: Some(true),
            refine_edges: Some(true),
            ..Default::default()
        },
    )
    .unwrap();
    let mut pred_ml = Predictor::from_resolved(det_ml, &ml_edges_res).unwrap();
    assert!(pred_ml.multi_label() && pred_ml.refine_edges());
    let pred_resolved = pred_ml.predict(&probe32).unwrap();
    let pred_ref_edges = pred_ml.predict_refined_edges(&probe32).unwrap();
    let batch_resolved = pred_ml.predict_batch(std::slice::from_ref(&probe32)).unwrap();
    assert_eq!(det_bits(&pred_resolved.detections), det_bits(&pred_ref_edges.detections));
    assert_eq!(det_bits(&batch_resolved[0].detections), det_bits(&pred_ref_edges.detections));
    let ml_count = pred_resolved.detections.len();

    let sl_res = resolve_inference(
        &pred_ml.detector().checkpoint_profile(),
        Some(InferencePreset::Balanced),
        InferenceTask::Predict,
        &PresetOverrides {
            imgsz: Some(32),
            conf: Some(0.0),
            iou: Some(1.0),
            max_det: Some(100),
            multi_label: Some(false),
            refine_edges: Some(false),
            ..Default::default()
        },
    )
    .unwrap();
    pred_ml.apply_resolved(&sl_res).unwrap();
    assert!(!pred_ml.multi_label() && !pred_ml.refine_edges() && pred_ml.config().fusion == BoxFusion::Sebf);
    let sl_pred = pred_ml.predict(&probe32).unwrap();
    let sl_plain = pred_ml.predict_with_edges(&probe32, false).unwrap();
    assert_eq!(det_bits(&sl_pred.detections), det_bits(&sl_plain.detections));
    let sl_count = sl_pred.detections.len();
    assert!(
        ml_count > 21 && sl_count <= 21,
        "expected multi_label ({ml_count}) > 21 >= single_label ({sl_count})"
    );

    // Non-RGB model rejects `set_refine_edges(true)` cleanly.
    let mut rgbd_cfg = FoloV2Config::new("n", 2).unwrap();
    rgbd_cfg.in_channels = 4;
    let rgbd_det = fused_v2(rgbd_cfg, 23, None);
    let mut pred_rgbd =
        Predictor::new_v2(rgbd_det, PredictConfig { imgsz: 64, ..Default::default() }).unwrap();
    assert!(pred_rgbd.set_refine_edges(true).is_err());
    assert!(!pred_rgbd.refine_edges());

    // ProfileConfig validation boundaries.
    for bad in [
        ProfileConfig { budget_ms: Some(-1.0), ..Default::default() },
        ProfileConfig { budget_ms: Some(0.0), ..Default::default() },
        ProfileConfig { budget_ms: Some(f64::NAN), ..Default::default() },
        ProfileConfig { budget_ms: Some(f64::INFINITY), ..Default::default() },
        ProfileConfig { warmup: Some(MAX_PROFILE_WARMUP + 1), ..Default::default() },
        ProfileConfig { repeats: Some(0), ..Default::default() },
        ProfileConfig {
            overrides: PresetOverrides { multi_view: MultiViewMode::Tta, ..Default::default() },
            ..Default::default()
        },
    ] {
        assert!(profile_predictor(&mut pred_v2, None, &bad).is_err(), "{bad:?}");
    }
    let empty: [Image; 0] = [];
    assert!(profile_predictor(&mut pred_v2, Some(&empty), &ProfileConfig::default()).is_err());
}
