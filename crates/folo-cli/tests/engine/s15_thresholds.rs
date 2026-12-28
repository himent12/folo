//! End-to-end CLI integration tests for Sprint 15 per-class F1 threshold calibration (`folo val --save-thresholds`
//! -> `folo predict --thresholds`, `folo describe`, and error handling).

use std::path::Path;

use serde_json::{Value, json};

use super::common::{Cli, assert_match, folo_cmd, read_json, run_cmd, varr, vs};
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
fn val_save_thresholds_and_predict_thresholds_round_trip() {
    let tiny = tiny_run();
    let first_img = first_file(&tiny.images);
    let t = Cli::new("cli-s15-thresholds").cpu().with(&[&tiny.best, &tiny.data, &tiny.images, &first_img]);

    let recs = t.lines("val --model {0} --data {1} --save-thresholds @calibrated/thresholds.json --imgsz 64");
    assert_eq!(recs.len(), 1);
    let rec = &recs[0];
    let per_class = varr(&rec["thresholds"]["per_class"]);
    assert!(rec["thresholds"]["global"]["best_conf"].is_f64() && rec["thresholds"]["macro_f1"].is_f64());
    assert!(!per_class.is_empty() && vs(&rec["thresholds_saved"]).ends_with("thresholds.json"));
    let cal_p = t.join("calibrated/thresholds.json");
    assert!(cal_p.is_file());
    let saved: Value = read_json(&cal_p);
    assert_match(
        &saved,
        json!({"global": rec["thresholds"]["global"], "per_class": rec["thresholds"]["per_class"], "macro_f1": rec["thresholds"]["macro_f1"]}),
    );

    let a = t.args(
        "val --model {0} --data {1} --imgsz 64 --device cpu --save-thresholds @calibrated/thresholds.json",
    );
    let (code, out, err) = run_cmd(folo_cmd().args(a));
    assert!(code == 0 && out.contains("calibrated thresholds:"), "{err}\n{out}");

    for spec in [
        "predict --model {0} --thresholds @calibrated/thresholds.json {3} --imgsz 64",
        "predict --model {0} --thresholds @calibrated/thresholds.json {2} --imgsz 64",
        "predict --model {0} --thresholds @calibrated/thresholds.json {3} --imgsz 64 --tile 32 --tile-overlap 0.2",
        "predict --model {0} --thresholds @calibrated/thresholds.json {3} --imgsz 64 --tta --tta-scales 1.0 --no-tta-hflip",
        "predict --model {0} --thresholds @calibrated/thresholds.json {2} --imgsz 64 --track",
    ] {
        let done = t.ok(spec);
        assert_match(
            &done,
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
    assert!(!c0.is_empty() && c0.iter().all(|b| b["class"] == 0), "{c0:?}");
}

#[test]
fn thresholds_cli_errors_and_describe_schema() {
    let tiny = tiny_run();
    let first_img = first_file(&tiny.images);
    let t = Cli::new("cli-s15-thresholds-err").cpu().with(&[&tiny.best, &tiny.data, &first_img]);
    std::fs::write(t.join("bad.json"), b"{invalid").unwrap();
    write_thresholds(&t.join("oob.json"), 0.3, &[(5, 0.3)]);
    let weights_before = std::fs::metadata(&tiny.best).unwrap().len();

    t.errs(&[
        (3, "path_not_found", "predict --model {0} --thresholds @missing.json {2}"),
        (2, "usage", "predict --model {0} --thresholds @. {2}"),
        (2, "invalid_config", "predict --model {0} --thresholds @bad.json {2}"),
        (2, "invalid_config", "predict --model {0} --thresholds @oob.json {2}"),
        (2, "usage", "val --model {0} --data {1} --save-thresholds @."),
        (2, "usage", "val --model {0} --data {1} --save-thresholds {0}"),
        (2, "usage", "val --model {0} --data {1} --save-json @both.json --save-thresholds @both.json"),
    ]);
    assert_eq!(std::fs::metadata(&tiny.best).unwrap().len(), weights_before);
    assert_eq!(t.run("predict --model {0} --conf 0.25 --thresholds @oob.json {2}").0, 2);

    let val_d = t.ok("describe val");
    assert_eq!(
        varr(&val_d["args"]).iter().find(|a| a["long"] == "--save-thresholds").unwrap()["type"],
        "path"
    );
    let pred_d = t.ok("describe predict");
    let find = |f: &str| varr(&pred_d["args"]).iter().find(|a| a["long"] == f).unwrap();
    let (thr, conf) = (find("--thresholds"), find("--conf"));
    assert_eq!(thr["type"], "path");
    assert!(varr(&thr["conflicts_with"]).iter().any(|v| v == "--conf"));
    assert!(varr(&conf["conflicts_with"]).iter().any(|v| v == "--thresholds"));
}
