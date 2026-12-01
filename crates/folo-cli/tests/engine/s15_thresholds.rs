//! End-to-end CLI integration tests for Sprint 15 per-class F1 threshold calibration (`folo val --save-thresholds`
//! -> `folo predict --thresholds`, `folo describe`, and error handling).

use std::path::Path;

use folo_test_support::TestDir;
use serde_json::{Value, json};

use super::common::{assert_match, folo_cmd, run_cmd, s, varr, vs};
use super::{first_file, run_err, run_last, run_ok, tiny_run};

fn write_thresholds(path: &Path, global_conf: f64, classes: &[(usize, f64)]) {
    let per_class: Vec<Value> = classes.iter()
        .map(|&(c, conf)| json!({"class": c, "best_conf": conf, "best_f1": 0.5, "precision": 0.5, "recall": 0.5, "truths": 4, "preds": 4}))
        .collect();
    let g = json!({"best_conf": global_conf, "best_f1": 0.5, "precision": 0.5, "recall": 0.5});
    let doc = json!({"global": g, "per_class": per_class, "macro_f1": 0.5});
    std::fs::write(path, serde_json::to_vec(&doc).unwrap()).unwrap();
}

#[test]
fn val_save_thresholds_and_predict_thresholds_round_trip() {
    let t = tiny_run();
    let (weights, scratch) = (t.run.join("weights/best.folo"), TestDir::new("cli-s15-thresholds"));
    let cal_path = scratch.join("calibrated/thresholds.json");
    let (ws, ds, cs) = (s(&weights), s(&t.data), s(&cal_path));

    let recs = run_ok(&["val", "--model", ws, "--data", ds, "--save-thresholds", cs], "--imgsz 64");
    assert_eq!(recs.len(), 1);
    let rec = &recs[0];
    let per_class = varr(&rec["thresholds"]["per_class"]);
    assert!(rec["thresholds"]["global"]["best_conf"].is_f64() && rec["thresholds"]["macro_f1"].is_f64());
    assert!(
        !per_class.is_empty()
            && vs(&rec["thresholds_saved"]).ends_with("thresholds.json")
            && cal_path.is_file()
    );
    let saved: Value = serde_json::from_slice(&std::fs::read(&cal_path).unwrap()).unwrap();
    let exp = json!({"global": rec["thresholds"]["global"], "per_class": rec["thresholds"]["per_class"], "macro_f1": rec["thresholds"]["macro_f1"]});
    assert_match(&saved, exp);

    let a = ["val", "--model", ws, "--data", ds, "--imgsz", "64", "--device", "cpu", "--save-thresholds", cs];
    let (code, out, err) = run_cmd(folo_cmd().args(a));
    assert!(code == 0 && out.contains("calibrated thresholds:"), "{err}\n{out}");

    let (val_dir, first_img) = (t.data.join("images/val"), first_file(&t.data.join("images/val")));
    for (src, flags) in [
        (&first_img, ""),
        (&val_dir, ""),
        (&first_img, "--tile 32 --tile-overlap 0.2"),
        (&first_img, "--tta --tta-scales 1.0 --no-tta-hflip"),
        (&val_dir, "--track"),
    ] {
        let done =
            run_last(&["predict", "--model", ws, "--thresholds", cs, s(src)], &format!("--imgsz 64 {flags}"));
        let exp =
            json!({"event": "done", "thresholds": {"active": true, "per_class_count": per_class.len()}});
        assert_match(&done, exp);
    }

    let (zero, one, c0_only) =
        (scratch.join("zero.json"), scratch.join("one.json"), scratch.join("class0_only.json"));
    write_thresholds(&zero, 0.0, &[(0, 0.0), (1, 0.0)]);
    write_thresholds(&one, 1.0, &[(0, 1.0), (1, 1.0)]);
    write_thresholds(&c0_only, 1.0, &[(0, 0.0), (1, 1.0)]);
    let boxes = |thr: &Path| {
        let r = run_ok(&["predict", "--model", ws, "--thresholds", s(thr), s(&first_img)], "--imgsz 64");
        varr(&r[0]["boxes"]).to_vec()
    };
    assert!(!boxes(&zero).is_empty() && boxes(&one).is_empty());
    let c0 = boxes(&c0_only);
    assert!(!c0.is_empty() && c0.iter().all(|b| b["class"] == 0), "{c0:?}");
}

#[test]
fn thresholds_cli_errors_and_describe_schema() {
    let t = tiny_run();
    let weights = t.run.join("weights/best.folo");
    let (scratch, first_img) =
        (TestDir::new("cli-s15-thresholds-err"), first_file(&t.data.join("images/val")));
    let (missing, bad_json, oob, col) = (
        scratch.join("missing.json"),
        scratch.join("bad.json"),
        scratch.join("oob.json"),
        scratch.join("both.json"),
    );
    std::fs::write(&bad_json, b"{invalid").unwrap();
    write_thresholds(&oob, 0.3, &[(5, 0.3)]);
    let weights_before = std::fs::metadata(&weights).unwrap().len();
    let (ws, ds, is) = (s(&weights), s(&t.data), s(&first_img));

    for (prefix, exit, code) in [
        (vec!["predict", "--model", ws, "--thresholds", s(&missing), is], 3, "path_not_found"),
        (vec!["predict", "--model", ws, "--thresholds", s(scratch.path()), is], 2, "usage"),
        (vec!["predict", "--model", ws, "--thresholds", s(&bad_json), is], 2, "invalid_config"),
        (vec!["predict", "--model", ws, "--thresholds", s(&oob), is], 2, "invalid_config"),
        (vec!["val", "--model", ws, "--data", ds, "--save-thresholds", s(scratch.path())], 2, "usage"),
        (vec!["val", "--model", ws, "--data", ds, "--save-thresholds", ws], 2, "usage"),
        (
            vec!["val", "--model", ws, "--data", ds, "--save-json", s(&col), "--save-thresholds", s(&col)],
            2,
            "usage",
        ),
    ] {
        run_err(&prefix, "", exit, code);
    }
    assert_eq!(std::fs::metadata(&weights).unwrap().len(), weights_before);
    let a = ["predict", "--model", ws, "--conf", "0.25", "--thresholds", s(&oob), is, "--json"];
    assert_eq!(run_cmd(folo_cmd().args(a)).0, 2);

    let val_d = run_last(&["describe", "val"], "");
    assert_eq!(
        varr(&val_d["args"]).iter().find(|a| a["long"] == "--save-thresholds").unwrap()["type"],
        "path"
    );
    let pred_d = run_last(&["describe", "predict"], "");
    let find = |f: &str| varr(&pred_d["args"]).iter().find(|a| a["long"] == f).unwrap();
    let (thr, conf) = (find("--thresholds"), find("--conf"));
    assert_eq!(thr["type"], "path");
    assert!(varr(&thr["conflicts_with"]).iter().any(|v| v == "--conf"));
    assert!(varr(&conf["conflicts_with"]).iter().any(|v| v == "--thresholds"));
}
