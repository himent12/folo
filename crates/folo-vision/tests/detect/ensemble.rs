//! Model ensembles: the fusion of detections by hand and against the `ensemble-boxes` package
//! (`tests/fixtures/fusion/wbf.json`), and `EnsemblePredictor` over models of different architectures.

use std::path::Path;

use folo_data::Image;
use folo_vision::fusion::{BoxFusion, ScoreRule};
use folo_vision::model::HeadMode;
use folo_vision::model::v2::FoloV2Config;
use folo_vision::predict::{ImageView, merge_ensemble_detections};
use folo_vision::{
    Detection, EnsembleConfig, EnsembleFusion, EnsemblePredictor, NmsConfig, NmsKind, PredictConfig,
    Prediction, Predictor,
};
use serde_json::Value;

use crate::common::{
    det, det_bits, fused_v1, fused_v2, gpu::with_locked_gpu, json_f32s, pcfg, rand_image, v1_pred,
};
use crate::{assert_timing_sum, build_v2_biased};

const NMS: EnsembleFusion = nms(NmsKind::Standard, BoxFusion::None);

const fn nms(nms_kind: NmsKind, box_fusion: BoxFusion) -> EnsembleFusion {
    EnsembleFusion::Nms { nms_kind, box_fusion }
}

fn cfg(fusion: EnsembleFusion, weights: Option<Vec<f32>>) -> EnsembleConfig {
    EnsembleConfig { fusion, weights, conf: 0.0, ..EnsembleConfig::default() }
}

fn merge(dets: &[Vec<Detection>], cfg: &EnsembleConfig) -> Vec<Detection> {
    merge_ensemble_detections(dets, cfg).unwrap()
}

#[track_caller]
fn assert_close(got: &[Detection], want: &[Detection]) {
    assert_eq!(got.len(), want.len(), "{got:?} instead of {want:?}");
    for (g, w) in got.iter().zip(want) {
        let near = g.bbox.to_array().iter().zip(w.bbox.to_array()).all(|(a, b)| (a - b).abs() < 5e-3);
        assert!(g.class == w.class && near && (g.score - w.score).abs() < 2e-6, "{g:?} instead of {w:?}");
    }
}

// ---- Fusion ----

#[test]
fn wbf_matches_the_reference_package() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/fusion/wbf.json");
    let fixture: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let dets = |rows: &Value| -> Vec<Detection> {
        let row = |r: &Value| {
            let r = json_f32s(r);
            det(r[0], r[1], r[2], r[3], r[4], r[5] as u32)
        };
        rows.as_array().unwrap().iter().map(row).collect()
    };
    let cases = fixture["cases"].as_array().unwrap();
    for case in cases {
        let models: Vec<_> = case["models"].as_array().unwrap().iter().map(dets).collect();
        let iou = case["iou"].as_f64().unwrap() as f32;
        let cfg = EnsembleConfig { iou, ..cfg(EnsembleFusion::Wbf, Some(json_f32s(&case["weights"]))) };
        assert_close(&merge(&models, &cfg), &dets(&case["want"]));
    }
    assert_eq!(cases.len(), 12);
}

#[test]
fn wbf_averages_boxes_and_scores_where_nms_keeps_the_best_one() {
    // IoU 90 / 110.
    let dets = [vec![det(0., 0., 100., 100., 0.8, 1)], vec![det(10., 0., 110., 100., 0.4, 1)]];
    let shift = |x: f32, score: f32| [det(x, 0., 100. + x, 100., score, 1)];
    assert_close(&merge(&dets, &cfg(EnsembleFusion::Wbf, None)), &shift(10.0 / 3.0, 0.6));
    assert_close(&merge(&dets, &cfg(NMS, None)), &shift(0.0, 0.8));
    assert_close(&merge(&dets, &cfg(nms(NmsKind::Standard, BoxFusion::Vote), None)), &shift(10.0 / 3.0, 0.8));
    let soft = merge(&dets, &cfg(nms(NmsKind::SoftLinear, BoxFusion::None), None));
    assert_close(&soft, &[shift(0.0, 0.8)[0], shift(10.0, 0.4 * (1.0 - 90.0 / 110.0))[0]]);

    // Below the IoU threshold they are two objects, each found by one of the two models.
    let apart = |fusion| EnsembleConfig { iou: 0.85, ..cfg(fusion, None) };
    assert_close(&merge(&dets, &apart(EnsembleFusion::Wbf)), &[shift(0.0, 0.4)[0], shift(10.0, 0.2)[0]]);
    assert_close(&merge(&dets, &apart(NMS)), &[dets[0][0], dets[1][0]]);
}

#[test]
fn weights_pull_the_result_towards_the_heavier_model() {
    let dets = [vec![det(0., 0., 100., 100., 0.8, 0)], vec![det(10., 0., 110., 100., 0.4, 0)]];
    let shift = |x: f32, score: f32| [det(x, 0., 100. + x, 100., score, 0)];
    let weigh = |fusion, a, b| merge(&dets, &cfg(fusion, Some(vec![a, b])));
    assert_close(&weigh(EnsembleFusion::Wbf, 1.0, 3.0), &shift(6.0, 0.5));
    assert_close(&weigh(EnsembleFusion::Wbf, 3.0, 1.0), &shift(10.0 / 7.0, 0.7));
    // NMS ranks by the weighted score. The heaviest model keeps its scores.
    assert_close(&weigh(NMS, 1.0, 4.0), &shift(10.0, 0.4));
    assert_close(&weigh(NMS, 4.0, 1.0), &shift(0.0, 0.8));
    for fusion in [EnsembleFusion::Wbf, NMS] {
        let equal = det_bits(&merge(&dets, &cfg(fusion, None)));
        assert_eq!(det_bits(&weigh(fusion, 1.0, 1.0)), equal);
        assert_eq!(det_bits(&weigh(fusion, 0.5, 0.5)), equal, "only the ratio of the weights counts");
    }

    // An object that one model misses keeps the share of the other one.
    let missed = [dets[0].clone(), vec![]];
    let share = |a, b| merge(&missed, &cfg(EnsembleFusion::Wbf, Some(vec![a, b])))[0].score;
    assert!((share(1.0, 1.0) - 0.4).abs() < 1e-6 && (share(3.0, 1.0) - 0.6).abs() < 1e-6);
    assert_eq!(merge(&missed, &cfg(NMS, None)), dets[0]);
}

#[test]
fn classes_agnostic_conf_and_max_det_apply_to_both_methods() {
    let dets = [
        vec![det(0., 0., 100., 100., 0.8, 0), det(200., 0., 260., 60., 0.9, 2)],
        vec![det(0., 0., 100., 100., 0.6, 1), det(200., 0., 260., 60., 0.7, 2)],
    ];
    let classes = |d: &[Detection]| d.iter().map(|d| d.class).collect::<Vec<_>>();
    for fusion in [EnsembleFusion::Wbf, NMS] {
        let base = cfg(fusion, None);
        assert_eq!(classes(&merge(&dets, &base)), [2, 0, 1], "{fusion:?}");
        let agnostic = merge(&dets, &EnsembleConfig { agnostic: true, ..base.clone() });
        assert_eq!(classes(&agnostic), [2, 0], "{fusion:?}: the better score gives the class");
        let only = merge(&dets, &EnsembleConfig { classes: Some(vec![1]), agnostic: true, ..base.clone() });
        assert_eq!(classes(&only), [1], "{fusion:?}: a class that is filtered out suppresses nothing");
        assert_eq!(classes(&merge(&dets, &EnsembleConfig { max_det: 1, ..base.clone() })), [2]);
        let sure = merge(&dets, &EnsembleConfig { conf: 0.45, ..base.clone() });
        assert_eq!(sure.len(), if fusion == NMS { 3 } else { 1 }, "conf applies to the fused score");
        assert!(merge(&dets, &EnsembleConfig { classes: Some(vec![]), ..base }).is_empty());
    }
}

#[test]
fn boxes_below_the_conf_of_the_ensemble_still_support_others() {
    let dets = [vec![det(0., 0., 100., 100., 0.8, 0)], vec![det(10., 0., 110., 100., 0.2, 0)]];
    let sure = |fusion, weights| merge(&dets, &EnsembleConfig { conf: 0.25, ..cfg(fusion, weights) });
    let vote = nms(NmsKind::Standard, BoxFusion::Vote);
    assert_close(&sure(vote, None), &[det(2., 0., 102., 100., 0.8, 0)]);
    assert_close(&sure(EnsembleFusion::Wbf, None), &[det(2., 0., 102., 100., 0.5, 0)]);
    // The weight takes the second box below `conf`, or further below it.
    assert_close(&sure(vote, Some(vec![2.0, 1.0])), &[det(10. / 9., 0., 100. + 10. / 9., 100., 0.8, 0)]);
    for fusion in [vote, NMS, nms(NmsKind::SoftLinear, BoxFusion::None), EnsembleFusion::Wbf] {
        assert_eq!(sure(fusion, None).len(), 1, "{fusion:?}: it is no detection of its own");
    }
}

#[test]
fn every_box_that_nms_suppresses_refines_the_kept_one() {
    // IoU 70 / 130.
    let dets = [vec![det(0., 0., 100., 100., 0.8, 0)], vec![det(30., 0., 130., 100., 0.2, 0)]];
    let at = |iou, boxes| EnsembleConfig { iou, ..cfg(nms(NmsKind::Standard, boxes), None) };
    for boxes in [BoxFusion::Vote, BoxFusion::Dfl] {
        assert_close(&merge(&dets, &at(0.4, boxes)), &[det(6., 0., 106., 100., 0.8, 0)]);
        assert_close(&merge(&dets, &at(0.6, boxes)), &[dets[0][0], dets[1][0]]);
    }
    for boxes in [BoxFusion::Sebf, BoxFusion::W2] {
        let joined = merge(&dets, &at(0.4, boxes));
        assert!(joined.len() == 1 && joined[0].bbox.x1 > 0.0, "{boxes:?}: {joined:?}");
    }
    // At the ends of the range, boxes that do not touch stay as they are, and so do equal ones.
    let apart = [dets[0].clone(), vec![det(200., 0., 300., 100., 0.2, 0)]];
    let equal = [dets[0].clone(), vec![det(0., 0., 100., 100., 0.2, 0)]];
    for boxes in [BoxFusion::Vote, BoxFusion::Dfl, BoxFusion::Sebf, BoxFusion::W2] {
        assert_eq!(merge(&apart, &at(0.0, boxes)), [apart[0][0], apart[1][0]], "{boxes:?}");
        assert_close(&merge(&equal, &at(1.0, boxes)), &[equal[0][0], equal[1][0]]);
    }
}

#[test]
fn boxes_of_the_result_do_not_move_onto_each_other() {
    // IoU 83 / 117 = 0.709 and DIoU 0.697: at `iou` 0.7, DIoU-NMS keeps the second box and Soft-NMS lowers its score.
    let (left, right) = (det(0., 0., 100., 100., 0.8, 0), det(17., 0., 117., 100., 0.8, 0));
    let low = 0.8 * (1.0 - 83.0 / 117.0);
    let at = |kind, boxes, conf| EnsembleConfig { conf, ..cfg(nms(kind, boxes), None) };
    let pair = [vec![left], vec![right]];
    for boxes in [BoxFusion::None, BoxFusion::Vote, BoxFusion::Dfl, BoxFusion::Sebf, BoxFusion::W2] {
        assert_close(&merge(&pair, &at(NmsKind::Diou, boxes, 0.1)), &[left, right]);
        let soft = at(NmsKind::SoftLinear, boxes, 0.1);
        if matches!(boxes, BoxFusion::Sebf | BoxFusion::W2) {
            assert!(merge_ensemble_detections(&pair, &soft).is_err());
        } else {
            assert_close(&merge(&pair, &soft), &[left, Detection { score: low, ..right }]);
        }
    }
    for boxes in [BoxFusion::Vote, BoxFusion::Dfl] {
        // A box that only the left one suppresses moves only that one.
        let three = [vec![left, det(-3., 0., 97., 100., 0.4, 0)], vec![right]];
        assert_close(
            &merge(&three, &at(NmsKind::Diou, boxes, 0.1)),
            &[det(-1., 0., 99., 100., 0.8, 0), right],
        );
        // Soft-NMS takes the second box below `conf`, so it refines the first one.
        assert_close(
            &merge(&pair, &at(NmsKind::SoftLinear, boxes, 0.25)),
            &[det(8.5, 0., 108.5, 100., 0.8, 0)],
        );
    }
}

#[test]
fn every_box_fusion_has_the_same_limit_of_candidates() {
    let limit = NmsConfig::default().max_candidates;
    let weak = det(50., 0., 60., 10., 0.8, 1);
    for (copies, found) in [(limit - 1, vec![0, 1]), (limit, vec![0])] {
        let dets = [vec![det(0., 0., 10., 10., 0.9, 0); copies], vec![weak]];
        // The order of the models does not decide which boxes are the best ones.
        let swapped = [dets[1].clone(), dets[0].clone()];
        for boxes in [BoxFusion::None, BoxFusion::Vote, BoxFusion::Dfl, BoxFusion::Sebf, BoxFusion::W2] {
            let cfg = EnsembleConfig { max_det: 2, ..cfg(nms(NmsKind::Standard, boxes), None) };
            for dets in [&dets, &swapped] {
                let classes: Vec<u32> = merge(dets, &cfg).iter().map(|d| d.class).collect();
                assert_eq!(classes, found, "{boxes:?} with {copies} copies");
            }
        }
    }
}

#[test]
fn a_single_list_is_ranked_before_the_cut() {
    let dets =
        [vec![det(0., 0., 10., 10., 0.3, 0), det(20., 0., 30., 10., 0.9, 0), det(40., 0., 50., 10., 0.6, 0)]];
    for fusion in [EnsembleFusion::Wbf, NMS] {
        let two = merge(&dets, &EnsembleConfig { max_det: 2, ..cfg(fusion, None) });
        assert_eq!(two, [dets[0][1], dets[0][2]], "{fusion:?}");
    }
}

#[test]
fn the_order_of_the_models_and_unusable_boxes_change_nothing() {
    let mut models: Vec<Vec<Detection>> = (0..3u32)
        .map(|m| {
            let spot = |i: u32| (i as f32 * 37.0, 0.05 + ((i * 7 + m * 5) % 18) as f32 * 0.05, i % 2);
            let shift = m as f32 * 3.0;
            (0..12)
                .map(spot)
                .map(|(x, score, class)| det(x + shift, 10., x + 60. + shift, 70., score, class))
                .collect()
        })
        .collect();
    for fusion in [EnsembleFusion::Wbf, NMS] {
        let want = merge(&models, &cfg(fusion, Some(vec![1.0, 2.0, 0.7])));
        assert!(want.len() > 5 && want.windows(2).all(|w| w[0].score >= w[1].score));
        let swapped = [models[2].clone(), models[0].clone(), models[1].clone()];
        let got = merge(&swapped, &cfg(fusion, Some(vec![0.7, 1.0, 2.0])));
        assert_eq!(det_bits(&got), det_bits(&want), "{fusion:?}");
    }
    let want = [EnsembleFusion::Wbf, NMS].map(|f| det_bits(&merge(&models, &cfg(f, None))));
    models[1].push(det(0., 0., 50., 50., f32::NAN, 0));
    models[2].push(det(0., f32::INFINITY, 50., 50., 0.9, 0));
    models[2].push(det(0., 0., 50., 50., 0.0, 0));
    assert_eq!([EnsembleFusion::Wbf, NMS].map(|f| det_bits(&merge(&models, &cfg(f, None)))), want);
    assert!(merge(&[vec![], vec![]], &EnsembleConfig::default()).is_empty());
}

#[test]
fn wrong_settings_are_config_errors() {
    let two = [vec![], vec![]];
    let bad = |edit: &dyn Fn(&mut EnsembleConfig)| {
        let mut cfg = EnsembleConfig::default();
        edit(&mut cfg);
        let err = merge_ensemble_detections(&two, &cfg).unwrap_err();
        assert!(matches!(err, folo_vision::Error::Config(_)), "{err}");
        err.to_string()
    };
    assert!(bad(&|c| c.weights = Some(vec![1.0])).contains("got 1 for 2 models"));
    for w in [0.0, -1.0, f32::NAN, f32::INFINITY] {
        assert!(bad(&|c| c.weights = Some(vec![1.0, w])).contains("finite and above 0"));
    }
    for v in [-0.1, 1.1, f32::NAN] {
        assert!(bad(&|c| c.conf = v).contains("conf and iou"));
        assert!(bad(&|c| c.iou = v).contains("conf and iou"));
    }
    assert!(bad(&|c| c.max_det = 0).contains("max_det"));
    assert!(bad(&|c| c.fusion = nms(NmsKind::SoftLinear, BoxFusion::Sebf)).contains("Soft-NMS"));
    let sigma = NmsKind::SoftGaussian { sigma: 0.0 };
    assert!(bad(&|c| c.fusion = nms(sigma, BoxFusion::None)).contains("sigma"));
    for err in [
        merge_ensemble_detections(&[], &EnsembleConfig::default()).unwrap_err(),
        EnsemblePredictor::new(vec![], EnsembleConfig::default()).err().unwrap(),
    ] {
        assert!(err.to_string().contains("at least one model"), "{err}");
    }

    let set = EnsembleConfig {
        fusion: nms(NmsKind::SoftGaussian { sigma: 0.3 }, BoxFusion::Vote),
        weights: Some(vec![1.0, 0.5]),
        classes: Some(vec![3]),
        agnostic: true,
        ..EnsembleConfig::default()
    };
    for cfg in [set, EnsembleConfig::default()] {
        let json = serde_json::to_string(&cfg).unwrap();
        assert_eq!(serde_json::from_str::<EnsembleConfig>(&json).unwrap(), cfg, "{json}");
    }
    assert_eq!(serde_json::from_str::<EnsembleConfig>("{}").unwrap(), EnsembleConfig::default());
    let plain: EnsembleFusion = serde_json::from_str(r#"{"method":"nms"}"#).unwrap();
    assert_eq!(plain, NMS);
}

// ---- EnsemblePredictor ----

fn v1(seed: u64, cfg: PredictConfig) -> Predictor {
    v1_pred(3, HeadMode::O2m, seed, true, cfg)
}

/// A `folo2-n` with the class names of [`v1`], in the order `names`.
fn v2(names: [&str; 3], cfg: PredictConfig) -> Predictor {
    let mut model = build_v2_biased(5, 3, HeadMode::O2m, false);
    model.set_classes(names.map(String::from).to_vec()).unwrap();
    Predictor::new_v2(model, cfg).unwrap()
}

const NAMES: [&str; 3] = ["cls0", "cls1", "cls2"];

fn bits(p: &Prediction) -> Vec<[u32; 6]> {
    det_bits(&p.detections)
}

#[test]
fn one_model_alone_keeps_its_detections() {
    let img = rand_image(120, 80, 1);
    let rules = PredictConfig { score: ScoreRule::Elc, fusion: BoxFusion::Vote, ..pcfg(96, 0.05, 50) };
    let models: [(&str, &dyn Fn() -> Predictor); 4] = [
        ("v1", &|| v1(3, pcfg(64, 0.05, 30))),
        ("v1 rules", &|| v1(3, rules.clone())),
        ("v1 o2o", &|| v1_pred(3, HeadMode::O2o, 3, true, pcfg(64, 0.05, 30))),
        ("v2", &|| v2(NAMES, pcfg(64, 0.05, 30))),
    ];
    for (tag, model) in models {
        let want = model().predict(&img).unwrap();
        assert!(want.detections.len() > 3, "{tag}: nothing to compare");
        for fusion in [EnsembleFusion::Wbf, NMS] {
            let ensemble = EnsemblePredictor::new(vec![model()], cfg(fusion, Some(vec![0.3]))).unwrap();
            let got = ensemble.predict(&img).unwrap();
            assert_eq!((got.width, got.height), (120, 80));
            assert_eq!(bits(&got), bits(&want), "{tag} {fusion:?}");
        }
    }
}

#[test]
fn different_models_are_fused_from_one_view_of_the_image() {
    let [a, b] = [pcfg(64, 0.01, 60), PredictConfig { rect: false, ..pcfg(96, 0.02, 40) }];
    let imgs: Vec<Image> =
        [(120, 80), (64, 64), (33, 90)].iter().zip(7..).map(|(&(w, h), s)| rand_image(w, h, s)).collect();
    let (single, other) = (v1(3, a.clone()), v2(NAMES, b.clone()));
    let mut ensemble =
        EnsemblePredictor::new(vec![v1(3, a), v2(NAMES, b)], EnsembleConfig::default()).unwrap();
    assert_eq!(ensemble.classes(), single.classes());
    assert_eq!(ensemble.models().iter().map(Predictor::arch).collect::<Vec<_>>(), ["folo-n", "folo2-n"]);

    for cfg in [
        cfg(EnsembleFusion::Wbf, None),
        cfg(EnsembleFusion::Wbf, Some(vec![1.0, 2.5])),
        cfg(NMS, Some(vec![2.0, 1.0])),
        EnsembleConfig { conf: 0.1, ..cfg(nms(NmsKind::SoftLinear, BoxFusion::None), None) },
    ] {
        ensemble.set_config(cfg.clone()).unwrap();
        let batch = ensemble.predict_batch(&imgs).unwrap();
        assert_eq!(batch.len(), imgs.len());
        for (img, of_batch) in imgs.iter().zip(&batch) {
            let parts = [&single, &other].map(|p| p.predict(img).unwrap().detections);
            assert!(parts.iter().all(|d| d.len() > 3));
            let want = merge_ensemble_detections(&parts, &cfg).unwrap();
            assert!(!want.is_empty());
            let got = ensemble.predict(img).unwrap();
            assert_eq!(bits(&got), det_bits(&want), "{cfg:?}");
            assert_timing_sum(&got.timing);
            assert!(got.timing.inference_ms > 0.0);
            assert_eq!((of_batch.width, of_batch.height), (img.width, img.height));
        }

        // Borrowed pixels: packed RGB, RGBA rows with a gap between them, and an owned image, in one batch.
        let (w, h) = (imgs[1].width, imgs[1].height);
        let stride = w as usize * 4 + 12;
        let mut rgba = vec![0xAB; stride * h as usize];
        for (row, src) in rgba.chunks_exact_mut(stride).zip(imgs[1].data.chunks_exact(w as usize * 3)) {
            for (dst, px) in row.as_chunks_mut::<4>().0.iter_mut().zip(src.as_chunks::<3>().0) {
                dst[..3].copy_from_slice(px);
            }
        }
        let views = [
            ImageView::rgb(imgs[0].width, imgs[0].height, &imgs[0].data).unwrap(),
            ImageView::rgba_with_stride(w, h, &rgba, stride).unwrap(),
            ImageView::from(&imgs[2]),
        ];
        let borrowed = ensemble.predict_batch_views(&views).unwrap();
        for ((view, got), want) in views.iter().zip(&borrowed).zip(&batch) {
            assert_eq!(bits(got), bits(want), "{cfg:?}");
            let alone = [&single, &other].map(|p| p.predict_view(*view).unwrap().detections);
            let alone = merge_ensemble_detections(&alone, &cfg).unwrap();
            assert_eq!(bits(&ensemble.predict_view(*view).unwrap()), det_bits(&alone), "{cfg:?}");
        }
    }
    assert!(ensemble.predict_batch(&[]).unwrap().is_empty());
    assert!(ensemble.predict(&Image { width: 0, height: 3, data: vec![] }).is_err());
}

#[test]
fn classes_are_matched_by_name() {
    let base = pcfg(64, 0.01, 300);
    let img = rand_image(90, 70, 5);
    let multi_label = |names| {
        let mut p = v2(names, base.clone());
        p.set_multi_label(true); // So that every class is found.
        p
    };
    let straight = vec![v1(3, base.clone()), multi_label(NAMES)];
    let straight = EnsemblePredictor::new(straight, cfg(NMS, None)).unwrap();
    // The same network, whose first output now means `cls2`, and so on.
    let turned = multi_label(["cls2", "cls0", "cls1"]);
    let ensemble = EnsemblePredictor::new(vec![v1(3, base.clone()), turned], cfg(NMS, None)).unwrap();
    let mut want: Vec<_> = straight.models().iter().map(|m| m.predict(&img).unwrap().detections).collect();
    want[1].iter_mut().for_each(|d| d.class = [2, 0, 1][d.class as usize]);
    assert!((0..3).all(|c| want[1].iter().any(|d| d.class == c)));
    let want_all = merge_ensemble_detections(&want, &cfg(NMS, None)).unwrap();
    assert_eq!(bits(&ensemble.predict(&img).unwrap()), det_bits(&want_all));

    let mut ensemble = ensemble;
    let only = EnsembleConfig { classes: Some(vec![1]), ..cfg(EnsembleFusion::Wbf, None) };
    ensemble.set_config(only.clone()).unwrap();
    assert_eq!(ensemble.models()[1].config().classes, Some(vec![2]), "the model's own id of `cls1`");
    let got = ensemble.predict(&img).unwrap();
    assert!(!got.detections.is_empty() && got.detections.iter().all(|d| d.class == 1));
    assert_eq!(bits(&got), det_bits(&merge_ensemble_detections(&want, &only).unwrap()));

    let error = |models| EnsemblePredictor::new(models, EnsembleConfig::default()).err().unwrap().to_string();
    let fewer = v1_pred(2, HeadMode::O2m, 3, false, base.clone());
    let e = error(vec![v1(3, base.clone()), fewer]);
    assert!(e.contains("model 2 (folo-n) has 2 classes, unlike the 3 of model 1 (folo-n)"), "{e}");
    let e = error(vec![v1(3, base.clone()), v2(["cls0", "car", "cls2"], base.clone())]);
    assert!(e.contains("model 2 (folo2-n) has a class \"car\" that does not match"), "{e}");
    let e = error(vec![v1(3, base.clone()), v2(["cls0", "cls0", "cls1"], base)]);
    assert!(e.contains("a class \"cls0\""), "two classes cannot share one: {e}");
}

#[test]
fn the_filters_reach_the_models_and_go_away_again() {
    let img = rand_image(96, 96, 9);
    let limited = pcfg(64, 0.0, 1);
    let new = |cfg| EnsemblePredictor::new(vec![v1(3, limited.clone()), v2(NAMES, limited.clone())], cfg);
    let mut ensemble = new(cfg(NMS, None)).unwrap();
    let best = ensemble.models()[0].predict(&img).unwrap().detections[0].class;
    let wanted = (best + 1) % 3;
    // Each model hands over one box only, which must not be one of another class.
    let only = EnsembleConfig { classes: Some(vec![wanted]), agnostic: true, ..cfg(NMS, None) };
    ensemble.set_config(only).unwrap();
    assert!(ensemble.models().iter().all(|m| m.config().agnostic));
    let found = ensemble.predict(&img).unwrap().detections;
    assert!(!found.is_empty() && found.iter().all(|d| d.class == wanted));

    let before = ensemble.config().clone();
    for bad in [
        EnsembleConfig { classes: Some(vec![3]), ..cfg(NMS, None) },
        cfg(EnsembleFusion::Wbf, Some(vec![1.0])),
    ] {
        assert!(ensemble.set_config(bad.clone()).is_err() && new(bad).is_err());
        assert_eq!(ensemble.config(), &before);
        assert_eq!(ensemble.models()[0].config().classes, Some(vec![wanted]));
    }
    ensemble.set_config(cfg(NMS, None)).unwrap();
    assert!(ensemble.models().iter().all(|m| m.config() == &limited));
}

#[test]
fn a_model_for_some_classes_does_not_lower_the_scores_of_the_others() {
    let img = rand_image(96, 96, 9);
    let base = pcfg(64, 0.01, 60);
    let expert = PredictConfig { classes: Some(vec![1]), ..base.clone() };
    let models = vec![v1(3, base.clone()), v2(NAMES, expert)];
    let heavy = Some(vec![1.0, 2.0]);
    let mut ensemble = EnsemblePredictor::new(models, cfg(NMS, heavy.clone())).unwrap();
    let others = |dets: Vec<Detection>| dets.into_iter().filter(|d| d.class != 1).collect::<Vec<_>>();
    let general = others(v1(3, base).predict(&img).unwrap().detections);
    // One model alone for these classes, so the weights leave its scores as they are.
    for fusion in [EnsembleFusion::Wbf, NMS] {
        let cfg = cfg(fusion, heavy.clone());
        ensemble.set_config(cfg.clone()).unwrap();
        // The same boxes with a second model that finds nothing, and the share of the first one taken out again.
        let mut want = merge_ensemble_detections(&[general.clone(), vec![]], &cfg).unwrap();
        let share = if fusion == NMS { 0.5 } else { 1.0 / 3.0 };
        want.iter_mut().for_each(|d| d.score /= share);
        let found = ensemble.predict(&img).unwrap().detections;
        assert!(want.len() > 3 && found.iter().any(|d| d.class == 1));
        assert_close(&others(found), &want);
    }
    // Class-agnostic NMS compares boxes of all classes, so there the heaviest of all models sets the scale.
    ensemble.set_config(EnsembleConfig { agnostic: true, ..cfg(NMS, heavy) }).unwrap();
    let agnostic = ensemble.predict(&img).unwrap().detections;
    let best = general.iter().map(|d| d.score).fold(0.0, f32::max);
    assert!(others(agnostic).iter().all(|d| d.score <= best * 0.5 + 1e-6));
    // Both filters hold together.
    ensemble.set_config(EnsembleConfig { classes: Some(vec![0]), ..cfg(NMS, None) }).unwrap();
    assert_eq!(ensemble.models()[1].config().classes, Some(vec![]));
    assert_eq!(ensemble.models()[0].config().classes, Some(vec![0]));
}

#[test]
fn models_can_run_on_different_devices() {
    with_locked_gpu(|dev, _| {
        let base = pcfg(64, 0.01, 40);
        let on_gpu = || {
            let mut model = fused_v2(FoloV2Config::new("n", 3).unwrap(), 11, None);
            model.set_classes(NAMES.map(String::from).to_vec()).unwrap();
            model.to_device(dev).unwrap();
            Predictor::new_v2(model, base.clone()).unwrap()
        };
        let on_cpu = || Predictor::new(fused_v1("n", 3, HeadMode::O2m, 3, true), base.clone()).unwrap();
        let cfg = cfg(EnsembleFusion::Wbf, None);
        let ensemble = EnsemblePredictor::new(vec![on_cpu(), on_gpu()], cfg.clone()).unwrap();
        assert!(ensemble.models()[0].device().is_cpu() && !ensemble.models()[1].device().is_cpu());
        let img = rand_image(100, 70, 13);
        let parts = [on_cpu(), on_gpu()].map(|p| p.predict(&img).unwrap().detections);
        let want = merge_ensemble_detections(&parts, &cfg).unwrap();
        assert_eq!(bits(&ensemble.predict(&img).unwrap()), det_bits(&want));
    });
}
