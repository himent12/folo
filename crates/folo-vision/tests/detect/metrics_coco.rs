//! Hand-computed evaluator tests (`docs/METRICS.md`) and pycocotools `COCOeval` parity fixtures.

use std::path::Path;

use crate::common::{Rng, bbox, det, jitter, json_bbox, json_preds, sorted_json_paths, truth as gt};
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
fn evaluator_hand_computed_math_and_edge_cases() {
    // TP/FP/TP + curves + API serde
    let r = eval_one(
        1,
        &[det(0., 0., 10., 10., 0.9, 0), det(50., 50., 60., 60., 0.8, 0), det(20., 20., 30., 30., 0.7, 0)],
        &[gt(0., 0., 10., 10., 0), gt(20., 20., 30., 30., 0)],
    );
    assert!(close(r.map50, AP_TP_FP_TP) && close(r.map50_95, AP_TP_FP_TP));
    assert!(
        close(r.best_conf, 0.7) && close(r.precision, 2.0 / 3.0) && close(r.recall, 1.0) && close(r.f1, 0.8)
    );
    assert_eq!((r.num_images, r.num_truths, r.num_preds, r.per_class[0].truths), (1, 2, 3, 2));
    let c = &r.curves.per_class[0];
    assert_eq!((c.pr.len(), r.curves.recall.len(), r.curves.confidence.len()), (101, 101, 101));
    assert!(close(c.pr[50], 1.0) && close(c.pr[51], 2.0 / 3.0) && close(c.pr[100], 2.0 / 3.0));
    assert!(close(c.precision[80], 0.5) && close(c.recall[80], 0.5) && close(c.precision[100], 0.0));
    let v = serde_json::to_value(&r).unwrap();
    assert!(["map50", "map50_95", "precision", "recall", "per_class"].iter().all(|k| v.get(k).is_some()));
    let pc0 = &v["per_class"][0];
    assert!(
        ["class", "map50", "map50_95", "precision", "recall", "truths"].iter().all(|k| pc0.get(k).is_some())
    );
    assert_eq!(serde_json::from_value::<EvalReport>(v).unwrap().per_class[0].class, 0);

    // Inclusive IoU thresholds, duplicates, greedy matching
    let r = eval_one(1, &[det(0., 0., 6., 10., 0.5, 0)], &[gt(0., 0., 10., 10., 0)]);
    assert!(
        close(r.map50, 1.0)
            && close(r.map50_95, 0.3)
            && close(r.per_class[0].ap[2], 1.0)
            && close(r.per_class[0].ap[3], 0.0)
    );
    let r = eval_one(
        1,
        &[det(0., 0., 52., 100., 0.9, 0), det(0., 0., 100., 100., 0.8, 0)],
        &[gt(0., 0., 100., 100., 0)],
    );
    assert!(close(r.map50, 1.0) && close(r.map50_95, 0.55));
    let r = eval_one(
        1,
        &[det(0., 0., 10., 10., 0.9, 0), det(4., 0., 14., 10., 0.8, 0)],
        &[gt(5., 0., 15., 10., 0), gt(0., 0., 10., 10., 0)],
    );
    assert!(
        close(r.map50, 1.0)
            && (0..10).all(|t| close(r.per_class[0].ap[t], if t <= 6 { 1.0 } else { 51.0 / 101.0 }))
    );

    // Empty preds / empty GT / wrong class / all FP / NaN boxes / confusion matrix
    let no_p = eval_one(2, &[], &[gt(0., 0., 10., 10., 0), gt(5., 5., 10., 10., 1)]);
    assert_eq!((no_p.map50, no_p.per_class.len(), no_p.confusion.matrix[2].clone()), (0., 2, vec![1, 1, 0]));
    let mut no_gt = Evaluator::new(2);
    no_gt.add_image(&[det(0., 0., 10., 10., 0.9, 1)], &[]);
    no_gt.add_image(&[], &[]);
    let ng = no_gt.compute();
    assert!(ng.map50 == 0.0 && ng.per_class.is_empty() && ng.confusion.matrix[1] == vec![0, 0, 1]);
    assert_eq!(Evaluator::new(0).compute().confusion.matrix, vec![vec![0]]);
    assert_eq!(eval_one(1, &[det(100., 100., 110., 110., 0.9, 0)], &[gt(0., 0., 10., 10., 0)]).map50, 0.0);
    let wc = eval_one(2, &[det(0., 0., 10., 10., 0.9, 1)], &[gt(0., 0., 10., 10., 0)]);
    assert!(wc.map50 == 0.0 && wc.confusion.matrix[1][0] == 1);
    let cm = eval_one(
        2,
        &[
            det(0., 0., 10., 10., 0.9, 0),
            det(20., 0., 30., 10., 0.8, 0),
            det(40., 0., 50., 10., 0.5, 1),
            det(0., 0., 10., 10., 0.1, 1),
            det(0.5, 0.5, 10.5, 10.5, 0.4, 0),
        ],
        &[gt(0., 0., 10., 10., 0), gt(20., 0., 30., 10., 1), gt(60., 0., 70., 10., 1)],
    );
    assert_eq!(cm.confusion.matrix, vec![vec![1, 1, 1], vec![0, 0, 1], vec![0, 1, 0]]);
    let nan = eval_one(
        2,
        &[
            det(1., 1., 9., f32::NAN, 0.99, 0),
            det(f32::NAN, 0., 10., 10., 0.95, 0),
            det(0., f32::INFINITY, 10., 10., 0.90, 0),
        ],
        &[gt(0., 0., 10., 10., 0)],
    );
    assert_eq!(
        (nan.map50, nan.confusion.matrix[0][0], nan.confusion.matrix[0][2], nan.confusion.matrix[2][0]),
        (0., 0, 3, 1)
    );
}

#[test]
fn evaluator_multimage_ties_caps_coco_area_and_random_invariants() {
    // Two classes + merge parity
    let img0 = (
        &[det(0., 0., 10., 10., 0.9, 0), det(50., 50., 60., 60., 0.8, 0)][..],
        &[gt(0., 0., 10., 10., 0)][..],
    );
    let img1 =
        (&[det(20., 20., 30., 30., 0.7, 0)][..], &[gt(20., 20., 30., 30., 0), gt(0., 0., 5., 5., 1)][..]);
    let (mut ev, mut a, mut b) = (Evaluator::new(2), Evaluator::new(2), Evaluator::new(2));
    ev.add_image(img0.0, img0.1);
    ev.add_image(img1.0, img1.1);
    a.add_image(img0.0, img0.1);
    b.add_image(img1.0, img1.1);
    a.merge(b);
    let r = ev.compute();
    assert!(close(r.map50, AP_TP_FP_TP / 2.0) && a.compute() == r);

    // Score ties follow image order
    let (fp, tp) = (
        (&[det(50., 50., 60., 60., 0.5, 0)][..], &[][..]),
        (&[det(0., 0., 10., 10., 0.5, 0)][..], &[gt(0., 0., 10., 10., 0)][..]),
    );
    for (first, second, want) in [(fp, tp, 0.5), (tp, fp, 1.0)] {
        let mut ev = Evaluator::new(1);
        ev.add_image(first.0, first.1);
        ev.add_image(second.0, second.1);
        assert!(close(ev.compute().map50, want));
    }

    // max_dets_per_class cap & COCO area range
    let mut preds: Vec<_> =
        (0..100).map(|i| det(100. + i as f32, 100., 105. + i as f32, 105., 0.9, 0)).collect();
    preds.push(det(0., 0., 10., 10., 0.1, 0));
    let truths = [gt(0., 0., 10., 10., 0)];
    assert_eq!((eval_one(1, &preds, &truths).map50, eval_one(1, &preds, &truths).num_preds), (0.0, 100));
    let mut uncap = Evaluator::with_config(1, EvalConfig { max_dets_per_class: None, ..Default::default() });
    uncap.add_image(&preds, &truths);
    assert!(close(uncap.compute().map50, 1.0 / 101.0));

    let big = det(0., 0., 100000., 100000., 0.9, 0);
    let area_p = [big, Detection { score: 0.8, ..big }, det(10., 10., 5., 20., 0.85, 0)];
    let area_t = [gt(0., 0., 100000., 100001., 0), gt(0., 0., 99990., 100000., 0)];
    let mut cev = Evaluator::with_config(1, EvalConfig::coco());
    cev.add_image(&area_p, &area_t);
    let cr = cev.compute();
    assert!(
        close(cr.map50_95, 1.0)
            && cr.per_class[0].truths == 1
            && close(eval_one(1, &area_p, &area_t).map50_95, AP_TP_FP_TP)
    );

    // Random perfect & noisy sanity
    let (mut rng, mut perfect, mut noisy) = (Rng::new(3), Evaluator::new(5), Evaluator::new(5));
    for _ in 0..50 {
        let ts: Vec<_> = (0..rng.below(8))
            .map(|_| Truth { bbox: bbox(&mut rng, 640., 10., 200.), class: rng.below(5) as u32 })
            .collect();
        let ps: Vec<_> = ts
            .iter()
            .rev()
            .map(|t| Detection { bbox: t.bbox, score: 0.5 + 0.5 * rng.f32(), class: t.class })
            .collect();
        perfect.add_image(&ps, &ts);
        let mut nps: Vec<_> = ts
            .iter()
            .map(|t| Detection { bbox: jitter(&mut rng, &t.bbox, 0.15), score: rng.f32(), class: t.class })
            .collect();
        nps.extend((0..rng.below(5)).map(|_| Detection {
            bbox: bbox(&mut rng, 640., 10., 200.),
            score: rng.f32(),
            class: rng.below(5) as u32,
        }));
        noisy.add_image(&nps, &ts);
    }
    let (rp, rn) = (perfect.compute(), noisy.compute());
    assert!(close(rp.map50, 1.0) && close(rp.map50_95, 1.0) && rn.map50 >= rn.map50_95 && rn.map50 > 0.3);

    // Determinism and merge parity across crowded ties, exact thresholds, and degenerate boxes.
    let mut stress_rng = Rng::new(0x57E5);
    let score_pool = [0.9, 0.9, 0.7, 0.5, 0.0, -0.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN];
    let stress: Vec<(Vec<Detection>, Vec<Truth>)> = (0..20)
        .map(|_| {
            let mk = |rng: &mut Rng| match rng.below(10) {
                0 => folo_vision::Xyxy::new(0., 0., 120_000., 100_000.),
                1 => folo_vision::Xyxy::new(0., 0., 90_000., 100_000.),
                2 => folo_vision::Xyxy::new(f32::NAN, 0., 10., 10.),
                3 => folo_vision::Xyxy::new(20., 0., 10., 10.),
                4 => folo_vision::Xyxy::new(10., 10., 10., 30.),
                _ => {
                    let x = (rng.below(4) as f32) * 10.0;
                    folo_vision::Xyxy::new(x, 0., x + 50. + (rng.below(11) as f32) * 5., 100.)
                }
            };
            let ts = (0..stress_rng.below(7))
                .map(|_| Truth { bbox: mk(&mut stress_rng), class: stress_rng.below(3) as u32 })
                .collect();
            let ps = (0..stress_rng.below(12))
                .map(|_| Detection {
                    bbox: mk(&mut stress_rng),
                    score: score_pool[stress_rng.below(score_pool.len())],
                    class: stress_rng.below(3) as u32,
                })
                .collect();
            (ps, ts)
        })
        .collect();
    for cfg in [
        EvalConfig::default(),
        EvalConfig::coco(),
        EvalConfig { coco_compatible: true, max_dets_per_class: Some(3), ..Default::default() },
    ] {
        let (mut a, mut b) = (Evaluator::with_config(3, cfg.clone()), Evaluator::with_config(3, cfg.clone()));
        let mut parts: Vec<_> = (0..4).map(|_| Evaluator::with_config(3, cfg.clone())).collect();
        for (i, (ps, ts)) in stress.iter().enumerate() {
            a.add_image(ps, ts);
            b.add_image(ps, ts);
            parts[i / 5].add_image(ps, ts);
        }
        let ra = a.compute();
        assert_eq!(ra, b.compute());
        let mut merged = parts.remove(0);
        parts.into_iter().for_each(|p| merged.merge(p));
        assert_eq!(merged.compute(), ra);
    }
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
fn matches_pycocotools_and_merges() {
    const TOL: f64 = 1e-7;
    let mut failures = Vec::new();
    for fx in coco_fixtures() {
        let (default, coco) = (evaluate(&fx, EvalConfig::default()), evaluate(&fx, EvalConfig::coco()));
        let (d_default, d_coco) = (max_diff(&default, &fx.coco), max_diff(&coco, &fx.coco));
        match d_coco {
            Ok(d) if d <= TOL => {}
            Ok(d) => failures.push(format!("{}: coco differs by {d:e}", fx.name)),
            Err(e) => failures.push(format!("{}: coco: {e}", fx.name)),
        }
        match (fx.coco_compatible_only, d_default) {
            (false, Ok(d)) if d <= TOL => assert_eq!(default, coco, "{}: modes differ", fx.name),
            (false, Ok(d)) => failures.push(format!("{}: default differs by {d:e}", fx.name)),
            (false, Err(e)) => failures.push(format!("{}: default: {e}", fx.name)),
            (true, Ok(d)) if d <= TOL => failures.push(format!("{}: expected default to differ", fx.name)),
            (true, _) => {}
        }
        for (cfg, whole) in [(EvalConfig::default(), default), (EvalConfig::coco(), coco)] {
            let mut parts: Vec<_> =
                (0..3).map(|_| Evaluator::with_config(fx.num_classes, cfg.clone())).collect();
            let chunk = fx.images.len().div_ceil(3);
            for (i, (preds, truths)) in fx.images.iter().enumerate() {
                parts[i / chunk].add_image(preds, truths);
            }
            let mut merged = parts.remove(0);
            parts.into_iter().for_each(|p| merged.merge(p));
            assert_eq!(merged.compute(), whole, "{}", fx.name);
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

#[test]
fn twelve_stats_match_pycocotools() {
    const TOL: f64 = 1e-12;
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let paths: Vec<_> =
        ["coco", "coco_full"].into_iter().flat_map(|d| sorted_json_paths(&root.join(d))).collect();
    assert!(paths.len() >= 27, "fixtures missing: {}", paths.len());
    let failures: Vec<String> = paths
        .iter()
        .filter_map(|path| {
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
            let (names, stats) =
                (v["coco"]["stat_names"].as_array().unwrap(), v["coco"]["stats"].as_array().unwrap());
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
            (!bad.is_empty()).then(|| format!("{}: {}", path.display(), bad.join(", ")))
        })
        .collect();
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
