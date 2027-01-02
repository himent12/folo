//! Device latency-budget profiling (`recommend_profile`, `profile_predictor`, `profile_detector`)
//! and resolved `Predictor` execution tests.

use std::collections::BTreeMap;
use std::panic::{AssertUnwindSafe, catch_unwind};

use folo_api::{InferencePreset, InferenceTask};
use folo_data::Image;
use folo_vision::model::v2::FoloV2Config;
use folo_vision::model::{Detector, HeadMode};
use folo_vision::preset::{
    MAX_PROFILE_WARMUP, MultiViewMode, PresetOverrides, PresetTimingSamples, ProfileConfig, ProfileMeta,
    VAL_CONF, percentile, profile_detector, profile_predictor, profile_predictor_while, recommend_profile,
    resolve_all_presets, resolve_inference, synthetic_probe_image,
};
use folo_vision::{Precision, PredictConfig, Predictor};

use super::coco_profile;
use crate::common::{det_bits, fused_v1, fused_v2};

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
