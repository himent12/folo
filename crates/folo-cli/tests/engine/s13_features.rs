//! Sprint 13 end-to-end CLI tests: `folo train --batch auto` (CPU fallback + validation + resume)
//! and `folo quantize` selective-`f32` calibration policies.

use serde_json::json;

use super::common::{assert_match, assert_near, first_event, varr, vf, vs, vstrs, vu};
use super::tiny_run;

#[test]
fn train_batch_auto_cpu_fallback_resume_and_validation() {
    let tiny = tiny_run();
    let t = tiny.cli("cli-train-auto-batch");
    t.bads(&[
        "train --data {1} --project @runs --imgsz 64 --epochs 1 --batch 4 --auto-batch-target 0.75 --name bad-target",
        "train --data {1} --project @runs --imgsz 64 --epochs 1 --batch auto --auto-batch-target 0.99 --name bad-oob",
    ]);
    assert!(!t.join("runs/bad-target").exists());

    let lines = t.lines("train --data {1} --project @runs --imgsz 64 --epochs 3 --max-hours 0.0000001 --batch auto --auto-batch-target 0.75 --workers 2 --close-mosaic 1 --name auto-cpu");
    let ab = first_event(&lines, "auto_batch");
    assert_match(ab, json!({"probed": false, "fallback": "cpu", "chosen_batch": 16}));
    let ga = vu(&ab["grad_accum"]);
    assert!(ga >= 1 && ab["effective_batch"].as_u64() == Some(16 * ga));
    assert_near(&ab["target_utilization"], 0.75, 1e-9);
    assert_match(
        lines.last().unwrap(),
        json!({"event": "done", "auto_batch": {"probed": false, "chosen_batch": 16, "grad_accum": ga}}),
    );

    // Resume an auto-batch run reports `resumed: true` and rejects NaN target.
    t.bad("train --resume @runs/auto-cpu/weights/last.folo --auto-batch-target NaN --device cpu --workers 0");
    let rlines =
        t.lines("train --resume @runs/auto-cpu/weights/last.folo --max-hours 1 --device cpu --workers 0");
    assert_match(
        first_event(&rlines, "auto_batch"),
        json!({"probed": false, "resumed": true, "chosen_batch": 16}),
    );
    assert_match(
        rlines.last().unwrap(),
        json!({"event": "done", "epochs_completed": 3, "auto_batch": {"resumed": true}}),
    );
}

#[test]
fn quantize_selective_f32_policies_and_validation() {
    let t = tiny_run().cli("cli-quantize-selective-f32");
    let rec = t.ok(
        "quantize --model {0} --data {1} --output @auto.folo --images 4 --batch 4 --imgsz 64 --workers 1",
    );
    let auto_convs = vstrs(&rec["f32_convs"]);
    assert!(
        rec["f32_policy"] == "auto"
            && auto_convs.contains(&"neck.out5.cv2")
            && vf(&rec["f32_mac_fraction"]) > 0.0
            && varr(&rec["f32_layers"]).len() == auto_convs.len()
    );
    assert_match(&t.ok("quantize --model {0} --data {1} --output @none.folo --images 4 --batch 4 --imgsz 64 --workers 1 --f32-policy none"), json!({"f32_policy": "none", "f32_convs": [], "f32_mac_fraction": 0.0}));
    assert_eq!(t.ok("quantize --model {0} --data {1} --output @explicit.folo --images 4 --batch 4 --imgsz 64 --workers 1 --f32-policy none --f32-conv neck.out5.cv2")["f32_convs"], json!(["neck.out5.cv2"]));
    let p5r = t.ok("quantize --model {0} --data {1} --output @p5.folo --images 4 --batch 4 --imgsz 64 --workers 1 --f32-policy p5-tail");
    assert!(
        p5r["f32_policy"] == "p5-tail"
            && vstrs(&p5r["f32_convs"]).iter().all(|c| c.starts_with("neck.out5."))
    );

    let err = t.usage("quantize --model {0} --data @nonexistent-dataset --output @bad.folo --images 2 --batch 2 --imgsz 64 --workers 1 --f32-conv backbone.does_not_exist");
    assert!(
        vs(&err["message"]).contains("backbone.does_not_exist")
            && vs(&err["hint"]).contains("eligible conv")
            && !t.join("bad.folo").exists()
    );
    assert_eq!(
        t.ok("val --model @auto.folo --data {1} --imgsz 64 --batch 4 --workers 1 --precision int8")["dtype"],
        "int8"
    );
}
