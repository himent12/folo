//! Sprint 13 end-to-end CLI tests: `folo train --batch auto` (CPU fallback + validation + resume)
//! and `folo quantize` selective-`f32` calibration policies.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use serde_json::json;

use super::common::{assert_match, assert_near, first_event, varr, vf, vs, vstrs, vu};
use super::tiny_run;

#[test]
fn train_batch_auto_cpu_fallback_and_validation() {
    let t = tiny_run().cli("cli-train-auto-batch");
    t.bads(&[
        "train --data {1} --project @runs --imgsz 64 --epochs 1 --batch 4 --auto-batch-target 0.75 --name bad-target",
        "train --data {1} --project @runs --imgsz 64 --epochs 1 --batch auto --auto-batch-target 0.99 --name bad-oob",
    ]);
    assert!(!t.join("runs/bad-target").exists());

    let lines = t.lines("train --data {1} --project @runs --imgsz 64 --epochs 1 --batch auto --auto-batch-target 0.75 --workers 2 --close-mosaic 1 --name auto-cpu");
    let ab = first_event(&lines, "auto_batch");
    assert_match(ab, json!({"probed": false, "fallback": "cpu", "chosen_batch": 16}));
    let ga = vu(&ab["grad_accum"]);
    assert!(ga >= 1 && ab["effective_batch"].as_u64() == Some(16 * ga));
    assert_near(&ab["target_utilization"], 0.75, 1e-9);
    assert_match(
        lines.last().unwrap(),
        json!({"event": "done", "auto_batch": {"probed": false, "chosen_batch": 16, "grad_accum": ga}}),
    );
    assert!(lines.iter().any(|l| l["event"] == "log"
        && l["message"].as_str().is_some_and(|m| m.contains("auto_batch") || m.contains("auto-batch"))));
}

#[test]
fn train_batch_auto_resume_reports_resumed_and_rejects_nan_target() {
    let tiny = tiny_run();
    let t = tiny.cli("cli-train-auto-batch-resume");
    let run_dir = t.join("auto-resume");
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
    assert!((1..3).contains(&res.epochs_completed) && run_dir.join("weights/last.folo").is_file());

    t.bad("train --resume @auto-resume/weights/last.folo --auto-batch-target NaN --device cpu --workers 0");
    let lines = t.lines("train --resume @auto-resume/weights/last.folo --device cpu --workers 0");
    let ab = first_event(&lines, "auto_batch");
    assert_match(ab, json!({"probed": false, "resumed": true, "chosen_batch": 2}));
    assert!(ab.get("fallback").is_none());
    let done = lines.last().unwrap();
    assert_match(done, json!({"event": "done", "epochs_completed": 3, "auto_batch": {"resumed": true}}));
    assert!(done["auto_batch"].get("fallback").is_none());
}

#[test]
fn quantize_selective_f32_policies_and_validation() {
    let t = tiny_run().cli("cli-quantize-selective-f32");
    let rec = t.ok(
        "quantize --model {0} --data {1} --output @auto.folo --images 4 --batch 4 --imgsz 64 --workers 1",
    );
    let auto_convs = vstrs(&rec["f32_convs"]);
    assert!(rec["f32_policy"] == "auto" && rec["sensitivity_policy"].is_object());
    assert!(auto_convs.contains(&"neck.out5.cv2") && vf(&rec["f32_mac_fraction"]) > 0.0);
    assert_eq!(varr(&rec["f32_layers"]).len(), auto_convs.len());

    let none = t.ok("quantize --model {0} --data {1} --output @none.folo --images 4 --batch 4 --imgsz 64 --workers 1 --f32-policy none");
    assert_match(
        &none,
        json!({"f32_policy": "none", "sensitivity_policy": null, "f32_convs": [], "f32_mac_fraction": 0.0}),
    );

    let expl = t.ok("quantize --model {0} --data {1} --output @explicit.folo --images 4 --batch 4 --imgsz 64 --workers 1 --f32-policy none --f32-conv neck.out5.cv2");
    assert!(expl["f32_convs"] == json!(["neck.out5.cv2"]) && expl["f32_layers"][0]["explicit"] == true);

    let p5r = t.ok("quantize --model {0} --data {1} --output @p5.folo --images 4 --batch 4 --imgsz 64 --workers 1 --f32-policy p5-tail");
    let p5 = vstrs(&p5r["f32_convs"]);
    assert!(
        p5r["f32_policy"] == "p5-tail" && p5.len() >= 3 && p5.iter().all(|c| c.starts_with("neck.out5."))
    );

    let err = t.usage("quantize --model {0} --data @nonexistent-dataset --output @bad.folo --images 2 --batch 2 --imgsz 64 --workers 1 --f32-conv backbone.does_not_exist");
    assert!(
        vs(&err["message"]).contains("backbone.does_not_exist") && vs(&err["hint"]).contains("eligible conv")
    );
    assert!(!t.join("bad.folo").exists());

    assert_eq!(
        t.ok("val --model @auto.folo --data {1} --imgsz 64 --batch 4 --workers 1 --precision int8")["dtype"],
        "int8"
    );
}
