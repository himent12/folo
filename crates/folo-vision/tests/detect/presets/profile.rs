//! Automatic device/model latency-budget profiling and resolved `Predictor` execution tests.

use std::collections::BTreeMap;
use std::panic::{AssertUnwindSafe, catch_unwind};

use folo_api::{ImageSize, InferencePreset, InferenceTask};
use folo_data::Image;
use folo_vision::fusion::{BoxFusion, ScoreRule};
use folo_vision::model::v2::FoloV2Config;
use folo_vision::model::{Detector, HeadMode};
use folo_vision::preset::{
    MAX_PROFILE_WARMUP, MultiViewMode, PresetOverrides, PresetTimingSamples, ProfileConfig, ProfileMeta,
    VAL_CONF, percentile, profile_detector, profile_predictor, profile_predictor_while, recommend_profile,
    resolve_all_presets, resolve_inference, synthetic_probe_image,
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

    use InferencePreset::{Accurate, Balanced, Fast};
    for (budget, requested, expected, meets) in [
        (Some(25.0), None, Accurate, Some(true)),
        (Some(16.0), None, Balanced, Some(true)),
        (Some(12.0), None, Fast, Some(true)),
        (Some(5.0), None, Fast, Some(false)),
        (Some(12.0), Some(Accurate), Fast, Some(true)),
        (None, None, Balanced, None),
    ] {
        let r = recommend_profile(meta(), &resolved, &samples, budget, requested).unwrap();
        assert_eq!((r.recommended, r.meets_budget), (expected, meets), "budget={budget:?}");
        assert_eq!(
            (r.selected, r.overridden, r.probe_size),
            (requested.unwrap_or(expected), requested.is_some(), ImageSize { width: 640, height: 480 })
        );
        assert!(requested.is_none() || r.reason.contains("overridden to accurate"));
    }
    assert!((percentile(&[10.0, 20.0, 30.0, 40.0], 0.5) - 25.0).abs() < 1e-9);
    let timings = |[fast, balanced, accurate]: [f64; 3], n: usize| {
        [
            mk_samples(Fast, &vec![fast; n]),
            mk_samples(Balanced, &vec![balanced; n]),
            mk_samples(Accurate, &vec![accurate; n]),
        ]
    };

    let mut iou = coco_profile("folo2-n", "folo2", "n");
    iou.has_iou_head = true;
    let iou_res = resolve_all_presets(&iou, InferenceTask::Predict, &PresetOverrides::default()).unwrap();
    let r = recommend_profile(meta(), &iou_res, &samples, Some(25.0), None).unwrap();
    assert!(r.recommended == Balanced && r.reason.contains("identical"));

    let eq_fb_ov =
        PresetOverrides { fusion: Some(BoxFusion::None), score: Some(ScoreRule::None), ..Default::default() };
    let eq_fb_res = resolve_all_presets(&coco, InferenceTask::Predict, &eq_fb_ov).unwrap();
    assert!(eq_fb_res[1].same_execution_as(&eq_fb_res[0]) && !eq_fb_res[2].same_execution_as(&eq_fb_res[1]));
    let r = recommend_profile(meta(), &eq_fb_res, &timings([10.0, 10.0, 18.0], 3), Some(12.0), None).unwrap();
    assert_eq!((r.recommended, r.meets_budget), (Fast, Some(true)));
    assert!(
        r.reason.contains("balanced uses identical settings") && r.reason.contains("accurate median"),
        "{}",
        r.reason
    );

    let nonmono = timings([22.028, 18.831, 19.947], 3);
    let r = recommend_profile(meta(), &resolved, &nonmono, Some(0.0001), None).unwrap();
    assert_eq!(
        (r.recommended, r.selected, r.overridden, r.meets_budget),
        (Balanced, Balanced, false, Some(false))
    );
    assert!(
        r.reason.contains("(balanced, median 18.83 ms")
            && r.reason.contains("0.0001 ms budget")
            && !r.reason.contains("0.0 ms"),
        "{}",
        r.reason
    );

    let r = recommend_profile(meta(), &resolved, &nonmono, Some(0.0001), Some(Accurate)).unwrap();
    assert_eq!(
        (r.recommended, r.selected, r.overridden, r.meets_budget),
        (Balanced, Accurate, true, Some(false))
    );
    assert!(r.reason.contains("overridden to accurate"), "{}", r.reason);

    for (tiers, values, expected) in [
        (&resolved, [18.0, 18.0, 20.0], Fast),
        (&resolved, [22.0, 18.0, 18.0], Balanced),
        (&iou_res, [20.0, 18.0, 17.0], Balanced),
    ] {
        let r = recommend_profile(meta(), tiers, &timings(values, 3), Some(5.0), None).unwrap();
        assert_eq!((r.recommended, r.meets_budget), (expected, Some(false)), "{values:?}");
    }

    for (vals, budget, want_substrs, forbid) in [
        ([0.010031, 0.010040, 0.010050], 0.01002, &["0.010031 ms", "0.01002 ms"][..], Some("0.01 ms")),
        ([1.0, 2.0, 3.0], 0.9999999999999, &["0.9999999999999 ms budget"], None),
        ([1.125, 2.0, 3.0], 1.12, &["1.125 ms", "1.12 ms budget"], None),
    ] {
        let r = recommend_profile(meta(), &resolved, &timings(vals, 1), Some(budget), None).unwrap();
        assert!(
            r.meets_budget == Some(false) && want_substrs.iter().all(|s| r.reason.contains(s)),
            "{vals:?}: {}",
            r.reason
        );
        if let Some(ban) = forbid {
            assert!(
                !r.reason.contains(ban)
                    && serde_json::to_value(&r).unwrap()["presets"][0]["median_ms"].as_f64().unwrap()
                        > budget
            );
        }
    }

    assert_eq!(percentile(&[10.0, 20.0], f64::NAN), 0.0);
    let empty_acc = [
        mk_samples(Fast, &[10.0]),
        mk_samples(Balanced, &[15.0]),
        PresetTimingSamples::with_capacity(Accurate, 0),
    ];
    assert!(recommend_profile(meta(), &resolved, &empty_acc, Some(5.0), None).is_err());
    for bad_val in [f64::NAN, f64::INFINITY, -0.5] {
        assert!(
            recommend_profile(meta(), &resolved, &timings([10.0, 15.0, bad_val], 1), Some(25.0), None)
                .is_err(),
            "{bad_val}"
        );
    }
    let swapped = [samples[1].clone(), samples[0].clone(), samples[2].clone()];
    assert!(recommend_profile(meta(), &resolved, &swapped, Some(25.0), None).is_err());
    let mut missing_preset = resolved.clone();
    missing_preset[1].preset = None;
    assert!(recommend_profile(meta(), &missing_preset, &samples, Some(25.0), None).is_err());
    for task in [InferenceTask::Val, InferenceTask::Unknown] {
        assert!(
            recommend_profile(ProfileMeta { task, ..meta() }, &resolved, &samples, Some(25.0), None).is_err(),
            "{task:?}"
        );
    }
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

    let small_cfg = |task, repeats, budget_ms, head| ProfileConfig {
        task,
        budget_ms,
        warmup: Some(1),
        repeats: Some(repeats),
        overrides: PresetOverrides { imgsz: Some(64), head, ..Default::default() },
        ..Default::default()
    };
    let images = Some(std::slice::from_ref(&probe));
    let report = profile_predictor(
        &mut predictor,
        images,
        &small_cfg(InferenceTask::Predict, 2, Some(10_000.0), None),
    )
    .unwrap();
    assert_eq!(
        (
            report.presets.len(),
            report.probe_source.as_str(),
            report.warmup,
            report.repeats,
            report.meets_budget,
            report.recommended
        ),
        (3, "image", 1, 2, Some(true), InferencePreset::Accurate)
    );
    assert!(
        report.presets.iter().all(|e| e.median_ms > 0.0 && e.p90_ms >= e.median_ms && e.max_ms >= e.min_ms)
    );
    assert_eq!((predictor.config(), predictor.conf_inclusive()), (&initial_cfg, true));

    let v2 = fused_v2(FoloV2Config::new("n", 2).unwrap().with_head(HeadMode::O2o), 13, None);
    let mut pred_v2 = Predictor::new_v2(v2, PredictConfig { imgsz: 64, ..Default::default() }).unwrap();
    let v2_report =
        profile_predictor(&mut pred_v2, None, &small_cfg(InferenceTask::Predict, 2, None, None)).unwrap();
    assert_eq!(
        (v2_report.probe_source.as_str(), v2_report.recommended),
        ("synthetic", InferencePreset::Balanced)
    );
    assert!(v2_report.presets.iter().all(|e| e.effective.head == "o2o" && !e.effective.refine_edges));
    assert_eq!(
        (v2_report.presets[0].median_ms.to_bits(), v2_report.presets[1].median_ms.to_bits()),
        (v2_report.presets[1].median_ms.to_bits(), v2_report.presets[2].median_ms.to_bits())
    );

    let val_report =
        profile_predictor(&mut predictor, images, &small_cfg(InferenceTask::Val, 2, None, None)).unwrap();
    assert!(
        val_report.task == InferenceTask::Val
            && val_report.presets.iter().all(|e| e.effective.multi_label
                && !e.effective.rect
                && (e.effective.conf - VAL_CONF).abs() < 1e-6)
    );
    assert_eq!((predictor.config(), predictor.conf_inclusive()), (&initial_cfg, true));

    let pcc = BTreeMap::from([(0, 0.33)]);
    for p in [&mut predictor, &mut pred_v2] {
        p.set_per_class_conf(Some(pcc.clone())).unwrap();
        p.set_conf_inclusive(true);
        p.set_detailed_timing(true);
        p.set_multi_label(true);
        p.set_refine_edges(true).unwrap();
    }
    let bad_img = Image { width: 64, height: 48, data: Vec::new() };
    assert!(profile_predictor(&mut predictor, Some(&[bad_img]), &ProfileConfig::default()).is_err());
    let assert_restored = |p: &Predictor, original: &PredictConfig, head, max_nms| {
        assert_eq!(
            (p.config(), p.detector().head_mode(), p.max_nms(), p.per_class_conf()),
            (original, head, max_nms, Some(&pcc))
        );
        assert!(p.conf_inclusive() && p.multi_label() && p.refine_edges() && p.detailed_timing());
    };
    assert_restored(&predictor, &initial_cfg, HeadMode::O2m, None);

    let huge_val = ProfileConfig {
        task: InferenceTask::Val,
        overrides: PresetOverrides { imgsz: Some(8224), ..Default::default() },
        ..Default::default()
    };
    assert!(profile_predictor(&mut predictor, None, &huge_val).is_err());
    assert_restored(&predictor, &initial_cfg, HeadMode::O2m, None);

    pred_v2.set_max_nms(Some(100));
    let o2o_cfg = pred_v2.config().clone();
    let check_o2o = |p: &Predictor| assert_restored(p, &o2o_cfg, HeadMode::O2o, Some(100));
    let override_cfg = small_cfg(InferenceTask::Predict, 1, None, Some(HeadMode::O2m));
    assert!(
        profile_predictor(&mut pred_v2, images, &override_cfg)
            .unwrap()
            .presets
            .iter()
            .all(|e| e.effective.head == "o2m")
    );
    check_o2o(&pred_v2);

    let interrupt = |p: &mut Predictor, unwind: bool| {
        let mut first = true;
        profile_predictor_while(p, images, &override_cfg, || {
            if std::mem::take(&mut first) {
                return true;
            }
            if unwind {
                panic!("profiling interrupted");
            }
            false
        })
    };
    assert!(interrupt(&mut pred_v2, false).unwrap().is_none());
    check_o2o(&pred_v2);
    assert_eq!(
        catch_unwind(AssertUnwindSafe(|| interrupt(&mut pred_v2, true))).unwrap_err().downcast_ref::<&str>(),
        Some(&"profiling interrupted")
    );
    check_o2o(&pred_v2);

    let mut bad_imgsz_det = Detector::from(fused_v1("n", 3, HeadMode::O2m, 17, false));
    bad_imgsz_det.set_imgsz(650);
    let det_rep = profile_detector(
        bad_imgsz_det,
        Precision::F32,
        Some(&[synthetic_probe_image(64, 48)]),
        &small_cfg(InferenceTask::Predict, 1, None, None),
    )
    .unwrap();
    assert!(det_rep.presets.iter().all(|e| e.effective.imgsz == 64));

    // Public `Predictor::from_resolved` and `apply_resolved` carry BOTH `multi_label` AND `refine_edges`
    let mut det_ml = Detector::from(fused_v1("n", 2, HeadMode::O2m, 19, false));
    det_ml.set_imgsz(32);
    let probe32 = synthetic_probe_image(32, 32);
    let resolve = |det: &Detector, preset, enabled| {
        let ov = PresetOverrides {
            imgsz: Some(32),
            conf: Some(0.0),
            iou: Some(1.0),
            max_det: Some(100),
            multi_label: Some(enabled),
            refine_edges: Some(enabled),
            ..Default::default()
        };
        resolve_inference(&det.checkpoint_profile(), Some(preset), InferenceTask::Predict, &ov).unwrap()
    };
    let ml_res = resolve(&det_ml, InferencePreset::Fast, true);
    let mut pred_ml = Predictor::from_resolved(det_ml, &ml_res).unwrap();
    assert!(pred_ml.multi_label() && pred_ml.refine_edges());
    let (pred_resolved, pred_ref_edges, batch_resolved) = (
        pred_ml.predict(&probe32).unwrap(),
        pred_ml.predict_refined_edges(&probe32).unwrap(),
        pred_ml.predict_batch(std::slice::from_ref(&probe32)).unwrap(),
    );
    assert_eq!(
        (det_bits(&pred_resolved.detections), det_bits(&batch_resolved[0].detections)),
        (det_bits(&pred_ref_edges.detections), det_bits(&pred_ref_edges.detections))
    );
    let ml_count = pred_resolved.detections.len();

    let sl_res = resolve(pred_ml.detector(), InferencePreset::Balanced, false);
    pred_ml.apply_resolved(&sl_res).unwrap();
    assert!(!pred_ml.multi_label() && !pred_ml.refine_edges() && pred_ml.config().fusion == BoxFusion::Sebf);
    let (sl_pred, sl_plain) =
        (pred_ml.predict(&probe32).unwrap(), pred_ml.predict_with_edges(&probe32, false).unwrap());
    assert_eq!(det_bits(&sl_pred.detections), det_bits(&sl_plain.detections));
    assert!(ml_count > 21 && sl_pred.detections.len() <= 21);

    let mut rgbd_cfg = FoloV2Config::new("n", 2).unwrap();
    rgbd_cfg.in_channels = 4;
    let mut pred_rgbd =
        Predictor::new_v2(fused_v2(rgbd_cfg, 23, None), PredictConfig { imgsz: 64, ..Default::default() })
            .unwrap();
    assert!(pred_rgbd.set_refine_edges(true).is_err() && !pred_rgbd.refine_edges());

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
