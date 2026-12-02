//! Hand-computed evaluator tests (`docs/METRICS.md`) and pycocotools `COCOeval` parity fixtures.

use std::path::Path;

use crate::common::{Rng, det, json_bbox, json_preds, sorted_json_paths, truth as gt};
use folo_vision::Detection;
use folo_vision::cocoeval::{CocoEval, CocoTruth};
use folo_vision::metrics::{EvalConfig, EvalReport, Evaluator, Truth};
use serde_json::Value;

const AP_TP_FP_TP: f64 = (51.0 + 50.0 * 2.0 / 3.0) / 101.0;

fn close(a: f32, b: f64) -> bool {
    (a as f64 - b).abs() < 1e-6
}

fn eval_one(nc: usize, preds: &[Detection], truths: &[Truth]) -> EvalReport {
    let mut ev = Evaluator::new(nc);
    ev.add_image(preds, truths);
    ev.compute()
}

#[test]
fn tp_fp_tp_single_image() {
    let r = eval_one(
        1,
        &[det(0., 0., 10., 10., 0.9, 0), det(50., 50., 60., 60., 0.8, 0), det(20., 20., 30., 30., 0.7, 0)],
        &[gt(0., 0., 10., 10., 0), gt(20., 20., 30., 30., 0)],
    );
    assert!(close(r.map50, AP_TP_FP_TP) && close(r.map50_95, AP_TP_FP_TP));
    assert!(
        close(r.best_conf, 0.7) && close(r.precision, 2.0 / 3.0) && close(r.recall, 1.0) && close(r.f1, 0.8)
    );
    assert_eq!(
        (r.num_images, r.num_truths, r.num_preds, r.per_class.len(), r.per_class[0].truths),
        (1, 2, 3, 1, 2)
    );
    let c = &r.curves.per_class[0];
    assert_eq!((c.pr.len(), r.curves.recall.len(), r.curves.confidence.len()), (101, 101, 101));
    assert!(close(c.pr[50], 1.0) && close(c.pr[51], 2.0 / 3.0) && close(c.pr[100], 2.0 / 3.0));
    assert!(
        close(c.precision[80], 0.5)
            && close(c.recall[80], 0.5)
            && close(c.precision[100], 0.0)
            && close(c.recall[100], 0.0)
    );
}

#[test]
fn iou_thresholds_are_inclusive() {
    let r = eval_one(1, &[det(0., 0., 6., 10., 0.5, 0)], &[gt(0., 0., 10., 10., 0)]);
    assert!(close(r.map50, 1.0) && close(r.map50_95, 0.3));
    assert!(close(r.per_class[0].ap[2], 1.0) && close(r.per_class[0].ap[3], 0.0));
    assert!(close(r.map_per_iou[2], 1.0) && close(r.map_per_iou[3], 0.0));
}

#[test]
fn no_predictions() {
    let r = eval_one(2, &[], &[gt(0., 0., 10., 10., 0), gt(5., 5., 10., 10., 1)]);
    assert_eq!(
        (r.map50, r.map50_95, r.precision, r.recall, r.f1, r.per_class.len()),
        (0., 0., 0., 0., 0., 2)
    );
    assert_eq!(r.confusion.matrix[2], vec![1, 1, 0]);
}

#[test]
fn no_ground_truth() {
    let mut ev = Evaluator::new(2);
    ev.add_image(&[det(0., 0., 10., 10., 0.9, 1)], &[]);
    ev.add_image(&[], &[]);
    let r = ev.compute();
    assert_eq!((r.map50, r.map50_95, r.precision, r.recall, r.num_images), (0., 0., 0., 0., 2));
    assert!(
        r.per_class.is_empty() && r.curves.per_class.is_empty() && r.confusion.matrix[1] == vec![0, 0, 1]
    );
    let r3 = Evaluator::new(3).compute();
    assert!(r3.map50 == 0.0 && r3.confusion.matrix.len() == 4);
    assert_eq!(Evaluator::new(0).compute().confusion.matrix, vec![vec![0]]);
}

#[test]
fn all_false_positives() {
    let r = eval_one(
        1,
        &[det(100., 100., 110., 110., 0.9, 0), det(200., 200., 210., 210., 0.3, 0)],
        &[gt(0., 0., 10., 10., 0)],
    );
    assert_eq!((r.map50, r.map50_95, r.precision, r.recall), (0., 0., 0., 0.));
}

#[test]
fn wrong_class_is_false_positive() {
    let r = eval_one(2, &[det(0., 0., 10., 10., 0.9, 1)], &[gt(0., 0., 10., 10., 0)]);
    assert!(
        r.map50 == 0.0
            && r.per_class.iter().map(|c| c.class).collect::<Vec<_>>() == vec![0]
            && r.confusion.matrix[1][0] == 1
    );
}

#[test]
fn duplicate_predictions() {
    let r = eval_one(
        1,
        &[det(0., 0., 10., 10., 0.9, 0), det(0., 0., 10., 10., 0.8, 0)],
        &[gt(0., 0., 10., 10., 0)],
    );
    assert!(close(r.map50, 1.0));
    let r = eval_one(
        1,
        &[det(0., 0., 52., 100., 0.9, 0), det(0., 0., 100., 100., 0.8, 0)],
        &[gt(0., 0., 100., 100., 0)],
    );
    assert!(close(r.map50, 1.0) && close(r.map50_95, 0.55));
}

#[test]
fn greedy_match_prefers_best_unmatched_iou() {
    let r = eval_one(
        1,
        &[det(0., 0., 10., 10., 0.9, 0), det(4., 0., 14., 10., 0.8, 0)],
        &[gt(5., 0., 15., 10., 0), gt(0., 0., 10., 10., 0)],
    );
    assert!(close(r.map50, 1.0));
    for (t, &v) in r.per_class[0].ap.iter().enumerate() {
        assert!(close(v, if t <= 6 { 1.0 } else { 51.0 / 101.0 }));
    }
}

#[test]
fn two_classes_and_images_average() {
    let img0 = (
        &[det(0., 0., 10., 10., 0.9, 0), det(50., 50., 60., 60., 0.8, 0)][..],
        &[gt(0., 0., 10., 10., 0)][..],
    );
    let img1 =
        (&[det(20., 20., 30., 30., 0.7, 0)][..], &[gt(20., 20., 30., 30., 0), gt(0., 0., 5., 5., 1)][..]);
    let mut ev = Evaluator::new(2);
    ev.add_image(img0.0, img0.1);
    ev.add_image(img1.0, img1.1);
    let r = ev.compute();
    assert!(
        close(r.map50, AP_TP_FP_TP / 2.0)
            && r.per_class.len() == 2
            && close(r.per_class[0].map50, AP_TP_FP_TP)
            && r.per_class[1].map50 == 0.0
    );

    let (mut a, mut b) = (Evaluator::new(2), Evaluator::new(2));
    a.add_image(img0.0, img0.1);
    b.add_image(img1.0, img1.1);
    a.merge(b);
    assert_eq!(a.compute(), r);
}

#[test]
fn score_ties_follow_image_order() {
    let fp = (&[det(50., 50., 60., 60., 0.5, 0)][..], &[][..]);
    let tp = (&[det(0., 0., 10., 10., 0.5, 0)][..], &[gt(0., 0., 10., 10., 0)][..]);
    for (first, second, want) in [(fp, tp, 0.5), (tp, fp, 1.0)] {
        let mut ev = Evaluator::new(1);
        ev.add_image(first.0, first.1);
        ev.add_image(second.0, second.1);
        assert!(close(ev.compute().map50, want));
    }
}

#[test]
fn max_dets_per_class_cap() {
    let mut preds: Vec<_> =
        (0..100).map(|i| det(100. + i as f32, 100., 105. + i as f32, 105., 0.9, 0)).collect();
    preds.push(det(0., 0., 10., 10., 0.1, 0));
    let truths = [gt(0., 0., 10., 10., 0)];
    let r = eval_one(1, &preds, &truths);
    assert_eq!((r.map50, r.num_preds), (0.0, 100));
    let mut ev = Evaluator::with_config(1, EvalConfig { max_dets_per_class: None, ..Default::default() });
    ev.add_image(&preds, &truths);
    assert!(close(ev.compute().map50, 1.0 / 101.0));
}

#[test]
fn coco_compatible_area_range() {
    let truths = [gt(0., 0., 100000., 100001., 0), gt(0., 0., 99990., 100000., 0)];
    let big = det(0., 0., 100000., 100000., 0.9, 0);
    let preds = [big, Detection { score: 0.8, ..big }, det(10., 10., 5., 20., 0.85, 0)];
    let mut ev = Evaluator::with_config(1, EvalConfig::coco());
    ev.add_image(&preds, &truths);
    let r = ev.compute();
    assert!(
        close(r.map50_95, 1.0)
            && r.per_class[0].truths == 1
            && close(r.precision, 1.0)
            && close(r.recall, 1.0)
    );

    let mut ev2 = Evaluator::with_config(2, EvalConfig::coco());
    ev2.add_image(&[det(0., 0., 10., 10., 0.9, 1)], &[gt(0., 0., 1e6, 1e6, 1), gt(0., 0., 10., 10., 0)]);
    assert_eq!(ev2.compute().per_class.iter().map(|c| c.class).collect::<Vec<_>>(), vec![0]);
    assert!(close(eval_one(1, &preds, &truths).map50_95, AP_TP_FP_TP));
}

#[test]
fn confusion_matrix() {
    let preds = [
        det(0., 0., 10., 10., 0.9, 0),
        det(20., 0., 30., 10., 0.8, 0),
        det(40., 0., 50., 10., 0.5, 1),
        det(0., 0., 10., 10., 0.1, 1),
        det(0.5, 0.5, 10.5, 10.5, 0.4, 0),
    ];
    let truths = [gt(0., 0., 10., 10., 0), gt(20., 0., 30., 10., 1), gt(60., 0., 70., 10., 1)];
    assert_eq!(
        eval_one(2, &preds, &truths).confusion.matrix,
        vec![vec![1, 1, 1], vec![0, 0, 1], vec![0, 1, 0]]
    );
}

#[test]
fn report_serialises_with_api_field_names() {
    let v = serde_json::to_value(eval_one(1, &[det(0., 0., 10., 10., 0.9, 0)], &[gt(0., 0., 10., 10., 0)]))
        .unwrap();
    for k in ["map50", "map50_95", "precision", "recall", "per_class"] {
        assert!(v.get(k).is_some(), "missing {k}");
    }
    for k in ["class", "map50", "map50_95", "precision", "recall"] {
        assert!(v["per_class"][0].get(k).is_some(), "missing per_class.{k}");
    }
    assert_eq!(serde_json::from_value::<EvalReport>(v).unwrap().per_class[0].class, 0);
}

#[test]
fn random_perfect_and_shuffled_predictions() {
    let mut rng = Rng::new(3);
    let (mut perfect, mut noisy) = (Evaluator::new(5), Evaluator::new(5));
    for _ in 0..50 {
        let truths: Vec<_> = (0..rng.below(8))
            .map(|_| Truth { bbox: rng.bbox(640., 10., 200.), class: rng.below(5) as u32 })
            .collect();
        let preds: Vec<_> = truths
            .iter()
            .rev()
            .map(|t| Detection { bbox: t.bbox, score: 0.5 + 0.5 * rng.f32(), class: t.class })
            .collect();
        perfect.add_image(&preds, &truths);
        let mut preds: Vec<_> = truths
            .iter()
            .map(|t| Detection { bbox: rng.jitter(&t.bbox, 0.15), score: rng.f32(), class: t.class })
            .collect();
        preds.extend((0..rng.below(5)).map(|_| Detection {
            bbox: rng.bbox(640., 10., 200.),
            score: rng.f32(),
            class: rng.below(5) as u32,
        }));
        noisy.add_image(&preds, &truths);
    }
    let r = perfect.compute();
    assert!(close(r.map50, 1.0) && close(r.map50_95, 1.0) && close(r.precision, 1.0) && close(r.recall, 1.0));
    let r = noisy.compute();
    assert!([r.map50, r.map50_95, r.precision, r.recall, r.f1].iter().all(|v| (0.0..=1.0).contains(v)));
    assert!(r.map50 >= r.map50_95 && r.map50 > 0.3);
}

#[test]
fn partial_nan_boxes_never_match_in_evaluator_or_confusion_matrix() {
    let preds = [
        det(1., 1., 9., f32::NAN, 0.99, 0),
        det(f32::NAN, 0., 10., 10., 0.95, 0),
        det(0., f32::INFINITY, 10., 10., 0.90, 0),
    ];
    let r = eval_one(2, &preds, &[gt(0., 0., 10., 10., 0)]);
    assert_eq!(
        (r.map50, r.map50_95, r.confusion.matrix[0][0], r.confusion.matrix[0][2], r.confusion.matrix[2][0]),
        (0., 0., 0, 3, 1)
    );
}

// ---- pycocotools COCOeval parity (`tests/fixtures/coco/` and `coco_full/`) ----

struct CocoFixture {
    name: String,
    num_classes: usize,
    coco_compatible_only: bool,
    images: Vec<(Vec<Detection>, Vec<Truth>)>,
    coco: Value,
}

fn coco_fixtures() -> Vec<CocoFixture> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/coco");
    let paths = sorted_json_paths(&dir);
    assert!(paths.len() >= 20, "expected the generated fixtures in {}", dir.display());
    paths
        .iter()
        .map(|p| {
            let v: Value = serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap();
            let images = v["images"]
                .as_array()
                .unwrap()
                .iter()
                .map(|im| {
                    let truths = im["truths"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|t| {
                            let t = t.as_array().unwrap();
                            Truth { bbox: json_bbox(t), class: t[4].as_u64().unwrap() as u32 }
                        })
                        .collect();
                    (json_preds(&im["preds"]), truths)
                })
                .collect();
            CocoFixture {
                name: v["name"].as_str().unwrap().to_owned(),
                num_classes: v["num_classes"].as_u64().unwrap() as usize,
                coco_compatible_only: v["coco_compatible_only"].as_bool().unwrap(),
                images,
                coco: v["coco"].clone(),
            }
        })
        .collect()
}

fn evaluate(fx: &CocoFixture, cfg: EvalConfig) -> EvalReport {
    let mut ev = Evaluator::with_config(fx.num_classes, cfg);
    for (preds, truths) in &fx.images {
        ev.add_image(preds, truths);
    }
    ev.compute()
}

fn max_diff(r: &EvalReport, coco: &Value) -> Result<f64, String> {
    let num = |v: &Value| v.as_f64().unwrap();
    let want_cls: Vec<u32> =
        coco["per_class"].as_array().unwrap().iter().map(|c| c["class"].as_u64().unwrap() as u32).collect();
    let got_cls: Vec<u32> = r.per_class.iter().map(|c| c.class).collect();
    if want_cls != got_cls {
        return Err(format!("evaluated classes: FOLO {got_cls:?}, pycocotools {want_cls:?}"));
    }
    if want_cls.is_empty() {
        assert_eq!(num(&coco["map50_95"]), -1.0);
        return Ok(f64::from(r.map50_95.abs().max(r.map50.abs())));
    }
    let mut d = 0.0f64;
    let mut upd = |got: f32, want: &Value| d = d.max((f64::from(got) - num(want)).abs());
    for (g, w) in [
        (r.map50_95, &coco["map50_95"]),
        (r.map50, &coco["map50"]),
        (r.map50_95, &coco["stats"][0]),
        (r.map50, &coco["stats"][1]),
        (r.map_per_iou[5], &coco["stats"][2]),
    ] {
        upd(g, w);
    }
    for (t, want) in coco["map_per_iou"].as_array().unwrap().iter().enumerate() {
        upd(r.map_per_iou[t], want);
    }
    for (c, want) in r.per_class.iter().zip(coco["per_class"].as_array().unwrap()) {
        upd(c.map50_95, &want["ap50_95"]);
        upd(c.map50, &want["ap50"]);
        for (t, w) in want["ap"].as_array().unwrap().iter().enumerate() {
            upd(c.ap[t], w);
        }
    }
    Ok(d)
}

#[test]
fn matches_pycocotools() {
    const TOL: f64 = 1e-7;
    let mut failures = Vec::new();
    for fx in coco_fixtures() {
        let (default, coco) = (evaluate(&fx, EvalConfig::default()), evaluate(&fx, EvalConfig::coco()));
        let (d_default, d_coco) = (max_diff(&default, &fx.coco), max_diff(&coco, &fx.coco));
        match d_coco {
            Ok(d) if d <= TOL => {}
            Ok(d) => failures.push(format!("{}: coco_compatible differs by {d:e}", fx.name)),
            Err(e) => failures.push(format!("{}: coco_compatible: {e}", fx.name)),
        }
        match (fx.coco_compatible_only, d_default) {
            (false, Ok(d)) if d <= TOL => {
                assert_eq!(default, coco, "{}: modes differ inside area range", fx.name)
            }
            (false, Ok(d)) => failures.push(format!("{}: default differs by {d:e}", fx.name)),
            (false, Err(e)) => failures.push(format!("{}: default: {e}", fx.name)),
            (true, Ok(d)) if d <= TOL => failures.push(format!("{}: expected default to differ", fx.name)),
            (true, _) => {}
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

#[test]
fn merged_evaluators_match() {
    for fx in coco_fixtures() {
        for cfg in [EvalConfig::default(), EvalConfig::coco()] {
            let whole = evaluate(&fx, cfg.clone());
            let mut parts: Vec<_> =
                (0..3).map(|_| Evaluator::with_config(fx.num_classes, cfg.clone())).collect();
            let chunk = fx.images.len().div_ceil(3);
            for (i, (preds, truths)) in fx.images.iter().enumerate() {
                parts[i / chunk].add_image(preds, truths);
            }
            let mut it = parts.into_iter();
            let mut merged = it.next().unwrap();
            it.for_each(|p| merged.merge(p));
            assert_eq!(merged.compute(), whole, "{}", fx.name);
        }
    }
}

#[test]
fn twelve_stats_match_pycocotools() {
    const TOL: f64 = 1e-12;
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let paths: Vec<_> =
        ["coco", "coco_full"].into_iter().flat_map(|d| sorted_json_paths(&root.join(d))).collect();
    assert!(paths.len() >= 27, "fixtures missing: {}", paths.len());
    let run = |path: &Path| -> Result<(), String> {
        let v: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        let mut ev = CocoEval::new(v["num_classes"].as_u64().unwrap() as usize);
        for (i, im) in v["images"].as_array().unwrap().iter().enumerate() {
            let truths: Vec<CocoTruth> = im["truths"]
                .as_array()
                .unwrap()
                .iter()
                .map(|t| {
                    let t = t.as_array().unwrap();
                    let base = CocoTruth::from_box(json_bbox(t), t[4].as_u64().unwrap() as u32);
                    if t.len() > 5 {
                        CocoTruth {
                            iscrowd: t[5].as_u64().unwrap() == 1,
                            area: t[6].as_f64().unwrap(),
                            ..base
                        }
                    } else {
                        base
                    }
                })
                .collect();
            ev.add_image(i as u64 + 1, &json_preds(&im["preds"]), &truths);
        }
        let got = ev.compute().as_array();
        let names = v["coco"]["stat_names"].as_array().unwrap();
        let stats = v["coco"]["stats"].as_array().unwrap();
        assert_eq!(got.len(), stats.len());
        let bad: Vec<String> = got
            .iter()
            .zip(stats)
            .enumerate()
            .filter_map(|(k, (g, w))| {
                let w = w.as_f64().unwrap();
                ((g - w).abs() > TOL)
                    .then(|| format!("{} {g} vs pycocotools {w}", names[k].as_str().unwrap()))
            })
            .collect();
        if bad.is_empty() { Ok(()) } else { Err(format!("{}: {}", path.display(), bad.join(", "))) }
    };
    let failures: Vec<String> = paths.iter().filter_map(|p| run(p).err()).collect();
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
