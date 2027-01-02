//! End-to-end CLI integration tests for Sprint 15 per-class F1 threshold calibration (`folo val --save-thresholds`
//! -> `folo predict --thresholds`, `folo describe`, and error handling).

use std::path::Path;

use serde_json::{Value, json};

use super::common::{Cli, assert_match, read_json, varr, vs};
use super::{first_file, tiny_run};

fn write_thresholds(path: &Path, global_conf: f64, classes: &[(usize, f64)]) {
    let per_class: Vec<Value> = classes.iter()
        .map(|&(c, conf)| json!({"class": c, "best_conf": conf, "best_f1": 0.5, "precision": 0.5, "recall": 0.5, "truths": 4, "preds": 4}))
        .collect();
    let g = json!({"best_conf": global_conf, "best_f1": 0.5, "precision": 0.5, "recall": 0.5});
    std::fs::write(
        path,
        serde_json::to_vec(&json!({"global": g, "per_class": per_class, "macro_f1": 0.5})).unwrap(),
    )
    .unwrap();
}

#[test]
fn val_save_thresholds_predict_round_trip_and_errors() {
    let tiny = tiny_run();
    let first_img = first_file(&tiny.images);
    let t = Cli::new("cli-s15-thresholds").cpu().with(&[&tiny.best, &tiny.data, &tiny.images, &first_img]);

    let rec = t.one("val --model {0} --data {1} --save-thresholds @calibrated/thresholds.json --imgsz 64");
    let per_class = varr(&rec["thresholds"]["per_class"]);
    assert!(!per_class.is_empty() && vs(&rec["thresholds_saved"]).ends_with("thresholds.json"));
    let saved: Value = read_json(&t.join("calibrated/thresholds.json"));
    assert_match(
        &saved,
        json!({"global": rec["thresholds"]["global"], "per_class": rec["thresholds"]["per_class"], "macro_f1": rec["thresholds"]["macro_f1"]}),
    );
    assert!(
        t.text("val --model {0} --data {1} --imgsz 64 --save-thresholds @calibrated/thresholds.json")
            .contains("calibrated thresholds:")
    );

    for spec in [
        "predict --model {0} --thresholds @calibrated/thresholds.json {3} --imgsz 64",
        "predict --model {0} --thresholds @calibrated/thresholds.json {2} --imgsz 64 --track",
    ] {
        assert_match(
            &t.ok(spec),
            json!({"event": "done", "thresholds": {"active": true, "per_class_count": per_class.len()}}),
        );
    }

    write_thresholds(&t.join("zero.json"), 0.0, &[(0, 0.0), (1, 0.0)]);
    write_thresholds(&t.join("one.json"), 1.0, &[(0, 1.0), (1, 1.0)]);
    write_thresholds(&t.join("class0_only.json"), 1.0, &[(0, 0.0), (1, 1.0)]);
    let boxes = |file: &str| {
        varr(&t.lines(&format!("predict --model {{0}} --thresholds @{file} {{3}} --imgsz 64"))[0]["boxes"])
            .to_vec()
    };
    assert!(!boxes("zero.json").is_empty() && boxes("one.json").is_empty());
    let c0 = boxes("class0_only.json");
    assert!(!c0.is_empty() && c0.iter().all(|b| b["class"] == 0));

    // Error handling.
    std::fs::write(t.join("bad.json"), b"{invalid").unwrap();
    write_thresholds(&t.join("oob.json"), 0.3, &[(5, 0.3)]);
    t.errs(&[
        (3, "path_not_found", "predict --model {0} --thresholds @missing.json {3}"),
        (2, "invalid_config", "predict --model {0} --thresholds @bad.json {3}"),
        (2, "invalid_config", "predict --model {0} --thresholds @oob.json {3}"),
        (2, "usage", "val --model {0} --data {1} --save-json @both.json --save-thresholds @both.json"),
    ]);
    assert_eq!(t.run("predict --model {0} --conf 0.25 --thresholds @oob.json {3}").0, 2);
}
