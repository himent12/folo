//! [`CocoEval`] against pycocotools' twelve `COCOeval.stats` on `tests/fixtures/coco/` and `coco_full/`.

mod common;

use common::{json_bbox, json_preds, sorted_json_paths};
use folo_vision::cocoeval::{CocoEval, CocoTruth};
use serde_json::Value;
use std::path::Path;

const TOL: f64 = 1e-12;

fn run(path: &Path) -> Result<(), String> {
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
                    CocoTruth { iscrowd: t[5].as_u64().unwrap() == 1, area: t[6].as_f64().unwrap(), ..base }
                } else {
                    base
                }
            })
            .collect();
        ev.add_image(i as u64 + 1, &json_preds(&im["preds"]), &truths);
    }
    let got = ev.compute().as_array();
    let names = v["coco"]["stat_names"].as_array().unwrap();
    let bad: Vec<String> = got
        .iter()
        .zip(v["coco"]["stats"].as_array().unwrap())
        .enumerate()
        .filter_map(|(k, (g, w))| {
            let w = w.as_f64().unwrap();
            ((g - w).abs() > TOL).then(|| format!("{} {g} vs pycocotools {w}", names[k].as_str().unwrap()))
        })
        .collect();
    if bad.is_empty() { Ok(()) } else { Err(format!("{}: {}", path.display(), bad.join(", "))) }
}

#[test]
fn twelve_stats_match_pycocotools() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let paths: Vec<_> =
        ["coco", "coco_full"].into_iter().flat_map(|d| sorted_json_paths(&root.join(d))).collect();
    assert!(paths.len() >= 27, "fixtures missing: {}", paths.len());
    let failures: Vec<String> = paths.iter().filter_map(|p| run(p).err()).collect();
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
