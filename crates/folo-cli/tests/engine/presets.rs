//! Integration tests for `folo predict --preset / --budget-ms / --square`, `folo val --preset`,
//! and `folo profile`.

use folo_nn::Module;
use folo_test_support::TestDir;
use folo_vision::model::{FoloModel, HeadMode, ModelConfig};
use folo_vision::preset::COCO_CLASSES;
use serde_json::json;

use super::common::{assert_match, assert_near, fastest_preset, s, vs, write_rgb};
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
    let (data, best) = (&tiny.data, &tiny.best);
    let img = first_file(&data.join("images/val"));

    // Custom 2-class o2m checkpoint: fast -> plain NMS, balanced -> SEBF only, accurate -> SEBF + dfl-loop.
    let validate = |flags| run_last(&["val", "--model", s(best), "--data", s(data)], flags);
    let v_fast = validate("--workers 1 --preset fast");
    assert_match(
        &v_fast,
        json!({
            "preset": "fast",
            "effective": {
                "checkpoint_profile": "custom_o2m",
                "fusion": "none", "score": "none", "refine_edges": false,
                "rect": false, "multi_label": true
            }
        }),
    );
    assert_near(&v_fast["effective"]["conf"], 0.001, 1e-6);
    assert_near(&v_fast["effective"]["iou"], 0.70, 1e-6);

    for (flags, preset, score) in
        [("--workers 1", "balanced", "none"), ("--workers 1 --preset accurate", "accurate", "dfl-loop")]
    {
        let result = validate(flags);
        assert_match(
            &result,
            json!({
                "preset": preset, "fusion": "sebf", "score": score,
                "effective": {"refine_edges": false}
            }),
        );
        if preset == "accurate" {
            assert_near(&result["effective"]["iou"], 0.78, 1e-6);
        }
    }

    // Predict keeps predict task defaults (conf 0.25, rect true, single-label) and honors --square + --iou overrides.
    let predict = |flags| run_last(&["predict", "--model", s(best), s(&img)], flags);
    let p_bal = predict("");
    assert_match(
        &p_bal,
        json!({
            "preset": "balanced",
            "effective": {
                "task": "predict", "rect": true, "multi_label": false,
                "fusion": "sebf", "score": "none"
            }
        }),
    );
    assert_near(&p_bal["effective"]["conf"], 0.25, 1e-6);

    let p_sq = predict("--preset accurate --square --score none --fusion none");
    assert_match(&p_sq["effective"], json!({"rect": false, "fusion": "none", "score": "none"}));
    assert_near(&p_sq["effective"]["iou"], 0.70, 1e-6);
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

    let sample_predict =
        |model: &std::path::Path, flags| run_last(&["predict", "--model", s(model), s(&sample)], flags);
    let custom80 = sample_predict(&custom_coco_named, "--preset accurate");
    assert_match(
        &custom80["effective"],
        json!({
            "checkpoint_profile": "custom_o2m", "fusion": "sebf", "score": "dfl-loop", "refine_edges": false
        }),
    );

    // `folo export --format folo-f16` propagates verified `folo.coco_fit` and never grants it to unmarked files.
    let coco_f16 = root.join("coco-n-f16.folo");
    let custom_f16 = root.join("custom-80-f16.folo");
    for (model, out) in [(&coco_model, &coco_f16), (&custom_coco_named, &custom_f16)] {
        run_last(&["export", "--model", s(model), "--format", "folo-f16", "--output", s(out)], "");
    }
    for (model, profile, score, refine) in
        [(&coco_f16, "coco_o2m", "dfl-rank", true), (&custom_f16, "custom_o2m", "dfl-loop", false)]
    {
        let result = sample_predict(model, "--preset accurate");
        assert_match(
            &result["effective"],
            json!({
                "checkpoint_profile": profile, "score": score, "refine_edges": refine
            }),
        );
    }
    let c_bal = sample_predict(&coco_model, "");
    assert_match(
        &c_bal["effective"],
        json!({
            "checkpoint_profile": "coco_o2m", "fusion": "sebf", "score": "dfl-rank", "refine_edges": false
        }),
    );
    assert_near(&c_bal["effective"]["iou"], 0.78, 1e-6);

    let c_acc = sample_predict(&coco_model, "--preset accurate");
    assert_match(
        &c_acc,
        json!({
            "refine_edges": true,
            "effective": {"refine_edges": true, "score": "dfl-rank"}
        }),
    );

    let c_no_edges = sample_predict(&coco_model, "--preset accurate --no-refine-edges");
    assert!(c_no_edges.get("refine_edges").is_none());
    assert_eq!(c_no_edges["effective"]["refine_edges"], json!(false));

    let c_tta = sample_predict(&coco_model, "--preset accurate --tta --tta-scales 1.0 --no-tta-hflip");
    assert_eq!(c_tta["effective"]["refine_edges"], json!(false));
    assert!(
        c_tta["effective"]["notes"]
            .as_array()
            .unwrap()
            .iter()
            .any(|n| n.as_str().is_some_and(|t| t.contains("TTA")))
    );

    // o2o checkpoint keeps NMS-free top-k for all presets unless --head o2m is requested.
    let o2o_acc = sample_predict(&o2o_model, "--preset accurate");
    assert_match(
        &o2o_acc["effective"],
        json!({
            "checkpoint_profile": "o2o", "head": "o2o", "fusion": "none", "refine_edges": false
        }),
    );
}

#[test]
fn profile_command_and_predict_budget_ms_measure_and_recommend_presets() {
    let tiny = tiny_run();
    let best = &tiny.best;
    let img = first_file(&tiny.images);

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
    run_err(&["profile", "--model", s(best), "--image", "missing-image.png"], "", 3, "path_not_found");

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
    let paired = run_last(&["predict", "--model", s(best), s(&img)], "--imgsz 64 --paired-imgsz 64");
    assert_eq!(paired["effective"]["rect"], json!(false));
    assert!((paired["effective"]["fusion_iou"].as_f64().unwrap() - 0.75).abs() < 1e-6);
    let fit =
        run_last(&["val", "--model", s(best), "--data", s(&tiny.data)], "--workers 1 --imgsz 64 --fit-area");
    assert_eq!(fit["effective"]["rect"], json!(true));

    // Real CPU profile with generous budget recommends Accurate and respects explicit --preset override.
    let rep = run_last(
        &["profile", "--model", s(best), "--image", s(&img), "--device", "cpu"],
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
        &["profile", "--model", s(best), "--device", "cpu"],
        "--imgsz 64 --warmup 1 --repeats 2 --budget-ms 0.0001 --task val",
    );
    let fastest_measured = fastest_preset(&tight);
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
    let lines = run_ok(&["predict", "--model", s(best), s(&img)], "--imgsz 64 --budget-ms 10000");
    assert_eq!(lines[0]["event"], "profile");
    assert_eq!(lines[0]["profile"]["recommended"], "accurate");
    let done = lines.last().unwrap();
    assert_eq!(done["event"], "done");
    assert_eq!(done["preset"], "accurate");
    assert_eq!(done["effective"]["score"], "dfl-loop");

    let ov_lines =
        run_ok(&["predict", "--model", s(best), s(&img)], "--imgsz 64 --budget-ms 10000 --preset fast");
    assert_eq!(ov_lines[0]["profile"]["recommended"], "accurate");
    assert_eq!(ov_lines[0]["profile"]["selected"], "fast");
    assert_eq!(ov_lines[0]["profile"]["overridden"], json!(true));
    assert_eq!(ov_lines.last().unwrap()["preset"], "fast");

    // `val --save-thresholds` records calibration_settings and `predict --thresholds` reports score mismatches
    // while reconciling `effective.conf` to the loaded global fallback threshold.
    let thr_dir = TestDir::new("cli-presets-thresholds");
    let thr_path = thr_dir.join("cal.json");
    run_last(
        &["val", "--model", s(best), "--data", s(&tiny.data), "--save-thresholds", s(&thr_path)],
        "--workers 1 --imgsz 64 --preset balanced",
    );
    let saved_thr: serde_json::Value = serde_json::from_slice(&std::fs::read(&thr_path).unwrap()).unwrap();
    assert_eq!(saved_thr["calibration_settings"]["score"], json!("none"));
    let mis = run_last(
        &["predict", "--model", s(best), "--thresholds", s(&thr_path), s(&img)],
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
        &["predict", "--model", s(best), "--thresholds", s(&thr_path), s(&img)],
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
