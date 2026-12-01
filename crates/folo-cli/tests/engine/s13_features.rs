//! Sprint 13 end-to-end CLI tests: `folo train --batch auto` (CPU fallback + validation + resume)
//! and `folo quantize` selective-`f32` calibration policies.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use folo_test_support::TestDir;
use serde_json::json;

use super::common::{assert_match, s, varr, vs};
use super::{run_err, run_last, run_ok, tiny_run};

#[test]
fn train_batch_auto_cpu_fallback_and_validation() {
    let tiny = tiny_run();
    let root = TestDir::new("cli-train-auto-batch");
    let project = root.join("runs");
    let base = ["train", "--data", s(&tiny.data), "--project", s(&project)];

    let fl = "--imgsz 64 --epochs 1 --batch 4 --auto-batch-target 0.75 --name bad-target";
    run_err(&base, fl, 2, "invalid_config");
    assert!(!project.join("bad-target").exists());
    let fl = "--imgsz 64 --epochs 1 --batch auto --auto-batch-target 0.99 --name bad-oob";
    run_err(&base, fl, 2, "invalid_config");

    let fl = "--imgsz 64 --epochs 1 --batch auto --auto-batch-target 0.75 --workers 2 --close-mosaic 1 --name auto-cpu";
    let lines = run_ok(&base, fl);
    let ab = lines.iter().find(|l| l["event"] == "auto_batch").expect("auto_batch event");
    assert_match(ab, json!({"probed": false, "fallback": "cpu", "chosen_batch": 16}));
    let ga = ab["grad_accum"].as_u64().unwrap();
    assert!(ga >= 1 && ab["effective_batch"].as_u64() == Some(16 * ga));
    assert!((ab["target_utilization"].as_f64().unwrap() - 0.75).abs() < 1e-9);
    let exp = json!({"event": "done", "auto_batch": {"probed": false, "chosen_batch": 16, "grad_accum": ga}});
    assert_match(lines.last().unwrap(), exp);
    assert!(lines.iter().any(|l| {
        l["event"] == "log"
            && l["message"].as_str().is_some_and(|m| m.contains("auto_batch") || m.contains("auto-batch"))
    }));
}

#[test]
fn train_batch_auto_resume_reports_resumed_and_rejects_nan_target() {
    let tiny = tiny_run();
    let root = TestDir::new("cli-train-auto-batch-resume");
    let run_dir = root.join("auto-resume");
    std::fs::create_dir_all(&run_dir).unwrap();

    let ds = folo_data::open_splits(&tiny.data, &folo_data::OpenOptions::default(), &folo_data::Split::ALL)
        .unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let stop_ep1 = stop.clone();
    let cfg = folo_vision::TrainConfig {
        name: "auto-resume".into(),
        dataset: folo_api::json::path(&tiny.data),
        arch: "folo-n".into(),
        epochs: 3,
        batch: 2,
        auto_batch: true,
        auto_batch_target: 0.75,
        imgsz: 64,
        device: "cpu".into(),
        workers: 0,
        ..folo_vision::TrainConfig::default()
    };
    let data = folo_vision::TrainData {
        train: Arc::new(ds.split(folo_data::Split::Train).clone()),
        val: Arc::new(ds.split(folo_data::Split::Val).clone()),
        classes: ds.classes.clone(),
    };
    let opts = folo_vision::TrainOptions {
        run_dir: Some(run_dir.clone()),
        stop,
        events: Some(Box::new(move |ev| {
            if let folo_api::RunEvent::Epoch(ep) = ev
                && ep.epoch >= 1
            {
                stop_ep1.store(true, Ordering::Relaxed);
            }
        })),
        ..folo_vision::TrainOptions::default()
    };
    let res = folo_vision::Trainer::new(cfg, data, opts).unwrap().run().unwrap();
    let ckpt = run_dir.join("weights/last.folo");
    assert!((1..3).contains(&res.epochs_completed) && ckpt.is_file());

    let fl = "--auto-batch-target NaN --device cpu --workers 0";
    run_err(&["train", "--resume", s(&ckpt)], fl, 2, "invalid_config");

    let lines = run_ok(&["train", "--resume", s(&ckpt)], "--device cpu --workers 0");
    let ab = lines.iter().find(|l| l["event"] == "auto_batch").expect("auto_batch event");
    assert_match(ab, json!({"probed": false, "resumed": true, "chosen_batch": 2}));
    assert!(ab.get("fallback").is_none());
    let done = lines.last().unwrap();
    assert_match(done, json!({"event": "done", "epochs_completed": 3, "auto_batch": {"resumed": true}}));
    assert!(done["auto_batch"].get("fallback").is_none());
}

#[test]
fn quantize_selective_f32_policies_and_validation() {
    let tiny = tiny_run();
    let best = tiny.run.join("weights/best.folo");
    let root = TestDir::new("cli-quantize-selective-f32");
    let (bs, ds) = (s(&best), s(&tiny.data));
    let q = |out: &std::path::Path, extra: &str| {
        let fl = format!("--images 4 --batch 4 --imgsz 64 --workers 1 {extra}");
        run_last(&["quantize", "--model", bs, "--data", ds, "--output", s(out)], &fl)
    };

    let out_auto = root.join("auto.folo");
    let rec = q(&out_auto, "");
    let auto_convs: Vec<&str> = varr(&rec["f32_convs"]).iter().map(vs).collect();
    assert!(rec["f32_policy"] == "auto" && rec["sensitivity_policy"].is_object());
    assert!(auto_convs.contains(&"neck.out5.cv2") && rec["f32_mac_fraction"].as_f64().unwrap() > 0.0);
    assert_eq!(varr(&rec["f32_layers"]).len(), auto_convs.len());

    let exp =
        json!({"f32_policy": "none", "sensitivity_policy": null, "f32_convs": [], "f32_mac_fraction": 0.0});
    assert_match(&q(&root.join("none.folo"), "--f32-policy none"), exp);

    let rec = q(&root.join("explicit.folo"), "--f32-policy none --f32-conv neck.out5.cv2");
    assert_match(&rec, json!({"f32_convs": ["neck.out5.cv2"]}));
    assert_eq!(rec["f32_layers"][0]["explicit"], true);

    let rec = q(&root.join("p5.folo"), "--f32-policy p5-tail");
    let p5: Vec<&str> = varr(&rec["f32_convs"]).iter().map(vs).collect();
    assert!(
        rec["f32_policy"] == "p5-tail" && p5.len() >= 3 && p5.iter().all(|c| c.starts_with("neck.out5."))
    );

    let (out_bad, no_ds) = (root.join("bad.folo"), root.join("nonexistent-dataset"));
    let fl = "--images 2 --batch 2 --imgsz 64 --workers 1 --f32-conv backbone.does_not_exist";
    let err =
        run_err(&["quantize", "--model", bs, "--data", s(&no_ds), "--output", s(&out_bad)], fl, 2, "usage");
    assert!(
        vs(&err["message"]).contains("backbone.does_not_exist") && vs(&err["hint"]).contains("eligible conv")
    );
    assert!(!out_bad.exists());

    let v = run_last(
        &["val", "--model", s(&out_auto), "--data", ds],
        "--imgsz 64 --batch 4 --workers 1 --precision int8",
    );
    assert_eq!(v["dtype"], "int8");
}
