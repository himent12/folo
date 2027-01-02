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
fn evaluator_hand_computed_math_edge_cases_and_invariants() {
    // 1. Hand-computed TP/FP/TP, curves, inclusive IoU, duplicates, greedy matching, confusion matrix, NaN
    let r = eval_one(
        1,
        &[det(0., 0., 10., 10., 0.9, 0), det(50., 50., 60., 60., 0.8, 0), det(20., 20., 30., 30., 0.7, 0)],
        &[gt(0., 0., 10., 10., 0), gt(20., 20., 30., 30., 0)],
    );
    assert!(close(r.map50, AP_TP_FP_TP) && close(r.map50_95, AP_TP_FP_TP) && close(r.best_conf, 0.7));
    assert!(close(r.precision, 2.0 / 3.0) && close(r.recall, 1.0) && close(r.f1, 0.8));
    let c = &r.curves.per_class[0];
    assert!(
        c.pr.len() == 101
            && close(c.pr[50], 1.0)
            && close(c.pr[51], 2.0 / 3.0)
            && close(c.precision[80], 0.5)
            && close(c.recall[80], 0.5)
    );

    let r_inc = eval_one(1, &[det(0., 0., 6., 10., 0.5, 0)], &[gt(0., 0., 10., 10., 0)]);
    assert!(
        close(r_inc.map50, 1.0)
            && close(r_inc.map50_95, 0.3)
            && close(r_inc.per_class[0].ap[2], 1.0)
            && close(r_inc.per_class[0].ap[3], 0.0)
    );
    let r_dup = eval_one(
        1,
        &[det(0., 0., 52., 100., 0.9, 0), det(0., 0., 100., 100., 0.8, 0)],
        &[gt(0., 0., 100., 100., 0)],
    );
    assert!(close(r_dup.map50, 1.0) && close(r_dup.map50_95, 0.55));
    let r_gr = eval_one(
        1,
        &[det(0., 0., 10., 10., 0.9, 0), det(4., 0., 14., 10., 0.8, 0)],
        &[gt(5., 0., 15., 10., 0), gt(0., 0., 10., 10., 0)],
    );
    assert!((0..10).all(|t| close(r_gr.per_class[0].ap[t], if t <= 6 { 1.0 } else { 51.0 / 101.0 })));

    assert_eq!(
        eval_one(2, &[], &[gt(0., 0., 10., 10., 0), gt(5., 5., 10., 10., 1)]).confusion.matrix[2],
        [1, 1, 0]
    );
    assert_eq!(Evaluator::new(0).compute().confusion.matrix, vec![vec![0]]);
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
        &[det(1., 1., 9., f32::NAN, 0.99, 0), det(0., f32::INFINITY, 10., 10., 0.90, 0)],
        &[gt(0., 0., 10., 10., 0)],
    );
    assert_eq!((nan.map50, nan.confusion.matrix[0][2], nan.confusion.matrix[2][0]), (0., 2, 1));

    // 2. Multi-image merge, score-tie order, max_dets_per_class cap, COCO area range, random & NaN stress
    let fp = (&[det(50., 50., 60., 60., 0.5, 0)][..], &[][..]);
    let tp = (&[det(0., 0., 10., 10., 0.5, 0)][..], &[gt(0., 0., 10., 10., 0)][..]);
    for (first, second, want) in [(fp, tp, 0.5), (tp, fp, 1.0)] {
        let mut e = Evaluator::new(1);
        e.add_image(first.0, first.1);
        e.add_image(second.0, second.1);
        assert!(close(e.compute().map50, want));
    }
    let mut preds: Vec<_> =
        (0..100).map(|i| det(100. + i as f32, 100., 105. + i as f32, 105., 0.9, 0)).collect();
    preds.push(det(0., 0., 10., 10., 0.1, 0));
    let truths = [gt(0., 0., 10., 10., 0)];
    assert_eq!(eval_one(1, &preds, &truths).map50, 0.0);
    let mut uncap = Evaluator::with_config(1, EvalConfig { max_dets_per_class: None, ..Default::default() });
    uncap.add_image(&preds, &truths);
    assert!(close(uncap.compute().map50, 1.0 / 101.0));

    let big = det(0., 0., 100_000., 100_000., 0.9, 0);
    let area_p = [big, Detection { score: 0.8, ..big }, det(10., 10., 5., 20., 0.85, 0)];
    let area_t = [gt(0., 0., 100_000., 100_001., 0), gt(0., 0., 99_990., 100_000., 0)];
    let mut cev = Evaluator::with_config(1, EvalConfig::coco());
    cev.add_image(&area_p, &area_t);
    let cr = cev.compute();
    assert!(
        close(cr.map50_95, 1.0)
            && cr.per_class[0].truths == 1
            && close(eval_one(1, &area_p, &area_t).map50_95, AP_TP_FP_TP)
    );

    let (mut rng, mut perfect, mut noisy) = (Rng::new(3), Evaluator::new(5), Evaluator::new(5));
    for _ in 0..30 {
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
    assert!(close(rp.map50_95, 1.0) && rn.map50 >= rn.map50_95 && rn.map50 > 0.3);

    // Determinism & merge parity under NaN/Inf/degenerate boxes
    let mut srng = Rng::new(0x57E5);
    let scores = [0.9, 0.9, 0.5, 0.0, -0.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN];
    let stress: Vec<(Vec<Detection>, Vec<Truth>)> = (0..12)
        .map(|_| {
            let mk = |r: &mut Rng| match r.below(8) {
                0 => folo_vision::Xyxy::new(0., 0., 120_000., 100_000.),
                1 => folo_vision::Xyxy::new(f32::NAN, 0., 10., 10.),
                2 => folo_vision::Xyxy::new(20., 0., 10., 10.),
                _ => {
                    let x = r.below(4) as f32 * 10.0;
                    folo_vision::Xyxy::new(x, 0., x + 50., 100.)
                }
            };
            let ts = (0..srng.below(6))
                .map(|_| Truth { bbox: mk(&mut srng), class: srng.below(3) as u32 })
                .collect();
            let ps = (0..srng.below(10))
                .map(|_| Detection {
                    bbox: mk(&mut srng),
                    score: scores[srng.below(scores.len())],
                    class: srng.below(3) as u32,
                })
                .collect();
            (ps, ts)
        })
        .collect();
    for cfg in [EvalConfig::default(), EvalConfig::coco()] {
        let mut whole = Evaluator::with_config(3, cfg.clone());
        let mut parts: Vec<_> = (0..3).map(|_| Evaluator::with_config(3, cfg.clone())).collect();
        for (i, (ps, ts)) in stress.iter().enumerate() {
            whole.add_image(ps, ts);
            parts[i / 4].add_image(ps, ts);
        }
        let mut merged = parts.remove(0);
        parts.into_iter().for_each(|p| merged.merge(p));
        assert_eq!(merged.compute(), whole.compute());
    }
}

fn max_diff(r: &EvalReport, coco: &Value) -> Result<f64, String> {
    let num = |v: &Value| v.as_f64().unwrap();
    let want_cls: Vec<u32> =
        coco["per_class"].as_array().unwrap().iter().map(|c| c["class"].as_u64().unwrap() as u32).collect();
    let got_cls: Vec<u32> = r.per_class.iter().map(|c| c.class).collect();
    if want_cls != got_cls {
        return Err(format!("classes: FOLO {got_cls:?}, coco {want_cls:?}"));
    }
    if want_cls.is_empty() {
        assert_eq!(num(&coco["map50_95"]), -1.0);
        return Ok(f64::from(r.map50_95.abs().max(r.map50.abs())));
    }
    let mut d = 0.0f64;
    let mut upd = |g: f32, w: &Value| d = d.max((f64::from(g) - num(w)).abs());
    for (g, w) in [
        (r.map50_95, &coco["map50_95"]),
        (r.map50, &coco["map50"]),
        (r.map50_95, &coco["stats"][0]),
        (r.map50, &coco["stats"][1]),
        (r.map_per_iou[5], &coco["stats"][2]),
    ] {
        upd(g, w);
    }
    for (t, w) in coco["map_per_iou"].as_array().unwrap().iter().enumerate() {
        upd(r.map_per_iou[t], w);
    }
    for (c, w) in r.per_class.iter().zip(coco["per_class"].as_array().unwrap()) {
        upd(c.map50_95, &w["ap50_95"]);
        upd(c.map50, &w["ap50"]);
        for (t, a) in w["ap"].as_array().unwrap().iter().enumerate() {
            upd(c.ap[t], a);
        }
    }
    Ok(d)
}

#[test]
fn pycocotools_evaluator_and_twelve_stats_parity() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let coco_paths = sorted_json_paths(&root.join("coco"));
    assert!(coco_paths.len() >= 20, "fixtures missing: {}", coco_paths.len());
    let mut failures = Vec::new();
    for p in &coco_paths {
        let v: Value = serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap();
        let (name, nc, coco_only) = (
            v["name"].as_str().unwrap(),
            v["num_classes"].as_u64().unwrap() as usize,
            v["coco_compatible_only"].as_bool().unwrap(),
        );
        let images: Vec<(Vec<Detection>, Vec<Truth>)> = v["images"]
            .as_array()
            .unwrap()
            .iter()
            .map(|im| {
                let ts = im["truths"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|t| {
                        let t = t.as_array().unwrap();
                        Truth { bbox: json_bbox(t), class: t[4].as_u64().unwrap() as u32 }
                    })
                    .collect();
                (json_preds(&im["preds"]), ts)
            })
            .collect();
        let run = |cfg: EvalConfig| {
            let mut ev = Evaluator::with_config(nc, cfg);
            images.iter().for_each(|(ps, ts)| ev.add_image(ps, ts));
            ev.compute()
        };
        let (default, coco) = (run(EvalConfig::default()), run(EvalConfig::coco()));
        match max_diff(&coco, &v["coco"]) {
            Ok(d) if d <= 1e-7 => {}
            Ok(d) => failures.push(format!("{name}: coco diff {d:e}")),
            Err(e) => failures.push(format!("{name}: coco {e}")),
        }
        match (coco_only, max_diff(&default, &v["coco"])) {
            (false, Ok(d)) if d <= 1e-7 => assert_eq!(default, coco, "{name}: modes differ"),
            (false, Ok(d)) => failures.push(format!("{name}: default diff {d:e}")),
            (false, Err(e)) => failures.push(format!("{name}: default {e}")),
            (true, Ok(d)) if d <= 1e-7 => failures.push(format!("{name}: expected default to differ")),
            (true, _) => {}
        }
        let mut parts: Vec<_> = (0..3).map(|_| Evaluator::with_config(nc, EvalConfig::coco())).collect();
        let chunk = images.len().div_ceil(3);
        for (i, (ps, ts)) in images.iter().enumerate() {
            parts[i / chunk].add_image(ps, ts);
        }
        let mut merged = parts.remove(0);
        parts.into_iter().for_each(|p| merged.merge(p));
        assert_eq!(merged.compute(), coco, "{name}");
    }
    assert!(failures.is_empty(), "{failures:#?}");

    // 12-stat CocoEval parity (TOL = 1e-12) across coco/ + coco_full/
    let all_paths: Vec<_> =
        ["coco", "coco_full"].into_iter().flat_map(|d| sorted_json_paths(&root.join(d))).collect();
    assert!(all_paths.len() >= 27, "fixtures missing: {}", all_paths.len());
    for path in &all_paths {
        let v: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        let mut ev = CocoEval::new(v["num_classes"].as_u64().unwrap() as usize);
        for (i, im) in v["images"].as_array().unwrap().iter().enumerate() {
            let ts: Vec<CocoTruth> = im["truths"]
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
            ev.add_image(i as u64 + 1, &json_preds(&im["preds"]), &ts);
        }
        let (got, names, stats) = (
            ev.compute().as_array(),
            v["coco"]["stat_names"].as_array().unwrap(),
            v["coco"]["stats"].as_array().unwrap(),
        );
        assert_eq!(got.len(), stats.len());
        for (k, (&g, w)) in got.iter().zip(stats).enumerate() {
            let w = w.as_f64().unwrap();
            assert!((g - w).abs() <= 1e-12, "{}: {} {g} vs {w}", path.display(), names[k].as_str().unwrap());
        }
    }
}
