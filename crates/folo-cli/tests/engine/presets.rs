//! Integration tests for `folo predict --preset / --budget-ms / --square`, `folo val --preset`,
//! and `folo profile`.

use folo_nn::Module;
use folo_test_support::TestDir;
use folo_vision::model::{FoloModel, HeadMode, ModelConfig};
use folo_vision::preset::COCO_CLASSES;
use serde_json::json;

use super::common::{s, vs, write_rgb};
use super::{first_file, run_err, run_last, run_ok, tiny_run};

fn save_coco_named_model(path: &std::path::Path, head: HeadMode, imgsz: u32, coco_fit: bool) {
    let mut cfg = ModelConfig::new("n", 80).unwrap();
    cfg.head = head.as_str().into();
    let mut m = FoloModel::with_rng(cfg, &mut folo_core::rng::Rng::seed(19)).unwrap();
    m.set_classes(COCO_CLASSES.iter().map(|s| (*s).to_string()).collect()).unwrap();
    m.set_imgsz(imgsz);
    m.set_coco_fit(coco_fit);
    m.eval();
    m.fuse().unwrap();
    m.save(path).unwrap();
}

#[test]
fn presets_resolve_checkpoint_aware_defaults_and_respect_overrides_in_val_and_predict() {
    let tiny = tiny_run();
    let (data, best) = (&tiny.data, tiny.run.join("weights/best.folo"));
    let img = first_file(&data.join("images/val"));

    // Custom 2-class o2m checkpoint: fast -> plain NMS, balanced -> SEBF only, accurate -> SEBF + dfl-loop.
    let v_fast = run_last(&["val", "--model", s(&best), "--data", s(data)], "--workers 1 --preset fast");
    assert_eq!(
        (
            v_fast["preset"].as_str(),
            v_fast["effective"]["checkpoint_profile"].as_str(),
            v_fast["effective"]["fusion"].as_str(),
            v_fast["effective"]["score"].as_str(),
            v_fast["effective"]["refine_edges"].as_bool(),
            v_fast["effective"]["rect"].as_bool(),
            v_fast["effective"]["multi_label"].as_bool(),
        ),
        (Some("fast"), Some("custom_o2m"), Some("none"), Some("none"), Some(false), Some(false), Some(true))
    );
    assert!((v_fast["effective"]["conf"].as_f64().unwrap() - 0.001).abs() < 1e-6);
    assert!((v_fast["effective"]["iou"].as_f64().unwrap() - 0.70).abs() < 1e-6);

    let v_bal = run_last(&["val", "--model", s(&best), "--data", s(data)], "--workers 1");
    assert_eq!(
        (
            v_bal["preset"].as_str(),
            v_bal["fusion"].as_str(),
            v_bal["score"].as_str(),
            v_bal["effective"]["refine_edges"].as_bool(),
        ),
        (Some("balanced"), Some("sebf"), Some("none"), Some(false))
    );

    let v_acc = run_last(&["val", "--model", s(&best), "--data", s(data)], "--workers 1 --preset accurate");
    assert_eq!(
        (
            v_acc["preset"].as_str(),
            v_acc["fusion"].as_str(),
            v_acc["score"].as_str(),
            v_acc["effective"]["refine_edges"].as_bool(),
        ),
        (Some("accurate"), Some("sebf"), Some("dfl-loop"), Some(false))
    );
    assert!((v_acc["effective"]["iou"].as_f64().unwrap() - 0.78).abs() < 1e-6);

    // Predict keeps predict task defaults (conf 0.25, rect true, single-label) and honors --square + --iou overrides.
    let p_bal = run_last(&["predict", "--model", s(&best), s(&img)], "");
    assert_eq!(
        (
            p_bal["preset"].as_str(),
            p_bal["effective"]["task"].as_str(),
            p_bal["effective"]["rect"].as_bool(),
            p_bal["effective"]["multi_label"].as_bool(),
            p_bal["effective"]["fusion"].as_str(),
            p_bal["effective"]["score"].as_str(),
        ),
        (Some("balanced"), Some("predict"), Some(true), Some(false), Some("sebf"), Some("none"))
    );
    assert!((p_bal["effective"]["conf"].as_f64().unwrap() - 0.25).abs() < 1e-6);

    let p_sq = run_last(
        &["predict", "--model", s(&best), s(&img)],
        "--preset accurate --square --score none --fusion none",
    );
    assert_eq!(
        (
            p_sq["effective"]["rect"].as_bool(),
            p_sq["effective"]["fusion"].as_str(),
            p_sq["effective"]["score"].as_str(),
        ),
        (Some(false), Some("none"), Some("none"))
    );
    assert!((p_sq["effective"]["iou"].as_f64().unwrap() - 0.70).abs() < 1e-6);
    let ovs = p_sq["effective"]["overrides"].as_array().unwrap();
    for k in ["rect", "fusion", "score"] {
        assert!(ovs.iter().any(|v| v == k), "missing `{k}` in {ovs:?}");
    }

    // Verified COCO 80-class o2m checkpoint: balanced -> sebf + dfl-rank + 0.78; accurate -> + refine_edges;
    // --no-refine-edges disables edge refinement cleanly; accurate + --tta skips refine_edges with a note.
    // Unmarked 80-class checkpoint with the same COCO labels stays CustomO2m (no COCO-fitted postproc).
    let root = TestDir::new("cli-presets-coco");
    let coco_model = root.join("coco-n.folo");
    let custom_coco_named = root.join("custom-80.folo");
    let o2o_model = root.join("coco-o2o.folo");
    let sample = root.join("sample.png");
    save_coco_named_model(&coco_model, HeadMode::O2m, 64, true);
    save_coco_named_model(&custom_coco_named, HeadMode::O2m, 64, false);
    save_coco_named_model(&o2o_model, HeadMode::O2o, 64, true);
    write_rgb(&sample, 96, 64, [110, 90, 70]);

    let custom80 = run_last(&["predict", "--model", s(&custom_coco_named), s(&sample)], "--preset accurate");
    assert_eq!(
        (
            custom80["effective"]["checkpoint_profile"].as_str(),
            custom80["effective"]["fusion"].as_str(),
            custom80["effective"]["score"].as_str(),
            custom80["effective"]["refine_edges"].as_bool(),
        ),
        (Some("custom_o2m"), Some("sebf"), Some("dfl-loop"), Some(false))
    );

    // `folo export --format folo-f16` propagates verified `folo.coco_fit` and never grants it to unmarked files.
    let coco_f16 = root.join("coco-n-f16.folo");
    let custom_f16 = root.join("custom-80-f16.folo");
    run_last(&["export", "--model", s(&coco_model), "--format", "folo-f16", "--output", s(&coco_f16)], "");
    run_last(
        &["export", "--model", s(&custom_coco_named), "--format", "folo-f16", "--output", s(&custom_f16)],
        "",
    );
    let coco_f16_acc = run_last(&["predict", "--model", s(&coco_f16), s(&sample)], "--preset accurate");
    assert_eq!(
        (
            coco_f16_acc["effective"]["checkpoint_profile"].as_str(),
            coco_f16_acc["effective"]["score"].as_str(),
            coco_f16_acc["effective"]["refine_edges"].as_bool(),
        ),
        (Some("coco_o2m"), Some("dfl-rank"), Some(true))
    );
    let custom_f16_acc = run_last(&["predict", "--model", s(&custom_f16), s(&sample)], "--preset accurate");
    assert_eq!(
        (
            custom_f16_acc["effective"]["checkpoint_profile"].as_str(),
            custom_f16_acc["effective"]["score"].as_str(),
            custom_f16_acc["effective"]["refine_edges"].as_bool(),
        ),
        (Some("custom_o2m"), Some("dfl-loop"), Some(false))
    );

    let c_bal = run_last(&["predict", "--model", s(&coco_model), s(&sample)], "");
    assert_eq!(
        (
            c_bal["effective"]["checkpoint_profile"].as_str(),
            c_bal["effective"]["fusion"].as_str(),
            c_bal["effective"]["score"].as_str(),
            c_bal["effective"]["refine_edges"].as_bool(),
        ),
        (Some("coco_o2m"), Some("sebf"), Some("dfl-rank"), Some(false))
    );
    assert!((c_bal["effective"]["iou"].as_f64().unwrap() - 0.78).abs() < 1e-6);

    let c_acc = run_last(&["predict", "--model", s(&coco_model), s(&sample)], "--preset accurate");
    assert_eq!(
        (
            c_acc["refine_edges"].as_bool(),
            c_acc["effective"]["refine_edges"].as_bool(),
            c_acc["effective"]["score"].as_str(),
        ),
        (Some(true), Some(true), Some("dfl-rank"))
    );

    let c_no_edges =
        run_last(&["predict", "--model", s(&coco_model), s(&sample)], "--preset accurate --no-refine-edges");
    assert!(c_no_edges.get("refine_edges").is_none());
    assert_eq!(c_no_edges["effective"]["refine_edges"], json!(false));

    let c_tta = run_last(
        &["predict", "--model", s(&coco_model), s(&sample)],
        "--preset accurate --tta --tta-scales 1.0 --no-tta-hflip",
    );
    assert_eq!(c_tta["effective"]["refine_edges"], json!(false));
    assert!(
        c_tta["effective"]["notes"]
            .as_array()
            .unwrap()
            .iter()
            .any(|n| n.as_str().is_some_and(|t| t.contains("TTA")))
    );

    // o2o checkpoint keeps NMS-free top-k for all presets unless --head o2m is requested.
    let o2o_acc = run_last(&["predict", "--model", s(&o2o_model), s(&sample)], "--preset accurate");
    assert_eq!(
        (
            o2o_acc["effective"]["checkpoint_profile"].as_str(),
            o2o_acc["effective"]["head"].as_str(),
            o2o_acc["effective"]["fusion"].as_str(),
            o2o_acc["effective"]["refine_edges"].as_bool(),
        ),
        (Some("o2o"), Some("o2o"), Some("none"), Some(false))
    );
}

#[test]
fn profile_command_and_predict_budget_ms_measure_and_recommend_presets() {
    let tiny = tiny_run();
    let best = tiny.run.join("weights/best.folo");
    let img = first_file(&tiny.data.join("images/val"));

    // Upfront validation before opening model.
    for (flags, flag) in [
        ("--budget-ms 0", "--budget-ms"),
        ("--budget-ms -5", "--budget-ms"),
        ("--budget-ms=-5", "--budget-ms"),
        ("--conf 1.5", "--conf"),
        ("--max-det 0", "--max-det"),
        ("--imgsz 33", "--imgsz"),
        ("--warmup 999", "--warmup"),
        ("--repeats 0", "--repeats"),
    ] {
        let e = run_err(&["profile", "--model", "none.folo"], flags, 2, "invalid_config");
        assert!(vs(&e["message"]).contains(flag), "{flags}: {e}");
    }
    run_err(&["predict", "--model", "none.folo", "a.jpg"], "--budget-ms 0", 2, "invalid_config");
    run_err(&["profile", "--model", s(&best), "--image", "missing-image.png"], "", 3, "path_not_found");

    // Describe covers `folo profile`, `val`, and `predict` with accurate numeric defaults and conflicts.
    let desc = run_last(&["describe", "profile"], "");
    assert_eq!(desc["path"], "folo profile");
    let prof_args = desc["args"].as_array().unwrap();
    assert_eq!(prof_args.iter().find(|a| a["long"] == "--max-det").unwrap()["default"], json!("300"));
    for cmd in ["val", "predict"] {
        let d = run_last(&["describe", cmd], "");
        let fi = d["args"].as_array().unwrap().iter().find(|a| a["long"] == "--fusion-iou").unwrap();
        assert_eq!(fi["default"], json!("0.75"), "{cmd} describe fusion_iou: {fi}");
    }
    let pred_desc = run_last(&["describe", "predict"], "");
    let budget_arg =
        pred_desc["args"].as_array().unwrap().iter().find(|a| a["long"] == "--budget-ms").unwrap();
    let budget_conflicts = budget_arg["conflicts_with"].as_array().unwrap();
    for flag in ["--thresholds", "--track"] {
        assert!(budget_conflicts.iter().any(|v| v == flag), "missing {flag} in {budget_conflicts:?}");
    }

    // `effective.fusion_iou` matches the advertised 0.75 default, and multi-view / fit-area `effective.rect`
    // reflects the executed letterbox mode.
    let paired = run_last(&["predict", "--model", s(&best), s(&img)], "--imgsz 64 --paired-imgsz 64");
    assert_eq!(paired["effective"]["rect"], json!(false));
    assert!((paired["effective"]["fusion_iou"].as_f64().unwrap() - 0.75).abs() < 1e-6);
    let fit =
        run_last(&["val", "--model", s(&best), "--data", s(&tiny.data)], "--workers 1 --imgsz 64 --fit-area");
    assert_eq!(fit["effective"]["rect"], json!(true));

    // Real CPU profile with generous budget recommends Accurate and respects explicit --preset override.
    let rep = run_last(
        &["profile", "--model", s(&best), "--image", s(&img), "--device", "cpu"],
        "--imgsz 64 --warmup 1 --repeats 2 --budget-ms 10000 --preset fast",
    );
    assert_eq!(rep["probe_source"], "image");
    assert_eq!(rep["presets"].as_array().unwrap().len(), 3);
    assert_eq!(
        (rep["recommended"].as_str(), rep["selected"].as_str(), rep["overridden"].as_bool()),
        (Some("accurate"), Some("fast"), Some(true))
    );
    assert_eq!(rep["meets_budget"], json!(true));

    // Tiny impossible budget reports meets_budget = false and recommends the lowest measured distinct median.
    let tight = run_last(
        &["profile", "--model", s(&best), "--device", "cpu"],
        "--imgsz 64 --warmup 1 --repeats 2 --budget-ms 0.0001 --task val",
    );
    let fastest_measured = tight["presets"]
        .as_array()
        .unwrap()
        .iter()
        .min_by(|a, b| a["median_ms"].as_f64().unwrap().total_cmp(&b["median_ms"].as_f64().unwrap()))
        .unwrap()["preset"]
        .as_str();
    assert_eq!(
        (tight["task"].as_str(), tight["recommended"].as_str(), tight["meets_budget"].as_bool()),
        (Some("val"), fastest_measured, Some(false))
    );
    assert!(
        tight["reason"].as_str().is_some_and(|r| r.contains("0.0001")),
        "expected exact sub-tenth budget in reason, got {}",
        tight["reason"]
    );

    // `folo predict --budget-ms` emits a `profile` event before predictions and applies the chosen preset,
    // while honoring an explicit `--preset` override.
    let lines = run_ok(&["predict", "--model", s(&best), s(&img)], "--imgsz 64 --budget-ms 10000");
    assert_eq!(lines[0]["event"], "profile");
    assert_eq!(lines[0]["profile"]["recommended"], "accurate");
    let done = lines.last().unwrap();
    assert_eq!(done["event"], "done");
    assert_eq!(done["preset"], "accurate");
    assert_eq!(done["effective"]["score"], "dfl-loop");

    let ov_lines =
        run_ok(&["predict", "--model", s(&best), s(&img)], "--imgsz 64 --budget-ms 10000 --preset fast");
    assert_eq!(ov_lines[0]["profile"]["recommended"], "accurate");
    assert_eq!(ov_lines[0]["profile"]["selected"], "fast");
    assert_eq!(ov_lines[0]["profile"]["overridden"], json!(true));
    assert_eq!(ov_lines.last().unwrap()["preset"], "fast");

    // `val --save-thresholds` records calibration_settings and `predict --thresholds` reports score mismatches
    // while reconciling `effective.conf` to the loaded global fallback threshold.
    let thr_dir = TestDir::new("cli-presets-thresholds");
    let thr_path = thr_dir.join("cal.json");
    run_last(
        &["val", "--model", s(&best), "--data", s(&tiny.data), "--save-thresholds", s(&thr_path)],
        "--workers 1 --imgsz 64 --preset balanced",
    );
    let saved_thr: serde_json::Value = serde_json::from_slice(&std::fs::read(&thr_path).unwrap()).unwrap();
    assert_eq!(saved_thr["calibration_settings"]["score"], json!("none"));
    let mis = run_last(
        &["predict", "--model", s(&best), "--thresholds", s(&thr_path), s(&img)],
        "--imgsz 64 --preset accurate",
    );
    assert!(
        mis["thresholds"]["mismatch"]
            .as_str()
            .is_some_and(|m| m.contains("dfl-loop") && m.contains("--head o2m --fusion sebf --score none")),
        "expected score mismatch warning with explicit flags: {}",
        mis["thresholds"]
    );
    let fus_mis = run_last(
        &["predict", "--model", s(&best), "--thresholds", s(&thr_path), s(&img)],
        "--imgsz 64 --preset balanced --fusion none",
    );
    assert!(
        fus_mis["thresholds"]["mismatch"].as_str().is_some_and(|m| m.contains("fusion `none`")),
        "expected fusion mismatch warning: {}",
        fus_mis["thresholds"]
    );
    assert!(
        mis["effective"]["notes"]
            .as_array()
            .unwrap()
            .iter()
            .any(|n| n.as_str().is_some_and(|t| t.contains("dfl-loop"))),
        "expected mismatch note in effective.notes: {}",
        mis["effective"]
    );
    let expected_global = saved_thr["global"]["best_conf"].as_f64().unwrap();
    assert!((mis["effective"]["conf"].as_f64().unwrap() - expected_global).abs() < 1e-6);
}
