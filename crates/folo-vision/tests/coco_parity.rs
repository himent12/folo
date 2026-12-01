//! Evaluator against pycocotools' COCOeval on `tests/fixtures/coco/`.

mod common;

use common::{json_bbox, json_preds, sorted_json_paths};
use folo_vision::Detection;
use folo_vision::metrics::{EvalConfig, EvalReport, Evaluator, Truth};
use serde_json::Value;
use std::path::Path;

const TOL: f64 = 1e-7;

struct Fixture {
    name: String,
    num_classes: usize,
    coco_compatible_only: bool,
    images: Vec<(Vec<Detection>, Vec<Truth>)>,
    coco: Value,
}

fn fixtures() -> Vec<Fixture> {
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
            Fixture {
                name: v["name"].as_str().unwrap().to_owned(),
                num_classes: v["num_classes"].as_u64().unwrap() as usize,
                coco_compatible_only: v["coco_compatible_only"].as_bool().unwrap(),
                images,
                coco: v["coco"].clone(),
            }
        })
        .collect()
}

fn evaluate(fx: &Fixture, cfg: EvalConfig) -> EvalReport {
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
    let mut failures = Vec::new();
    for fx in fixtures() {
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
    for fx in fixtures() {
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
