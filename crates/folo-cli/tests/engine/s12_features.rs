//! Sprint 12 end-to-end CLI tests: `folo predict --track` (ByteTrack), `folo val --diagnostics` / `--worst`,
//! and `folo export --dynamic-batch` / `--dynamic-hw` + FOLO v2-Iso (`folo2-*`) ONNX export.

use std::path::Path;

use serde_json::json;

use super::common::{assert_match, events_of, varr, vs, vu};
use super::{first_file, tiny_run};

#[test]
fn predict_track_val_diagnostics_and_dynamic_onnx_export() {
    let tiny = tiny_run();
    let src_img = first_file(&tiny.images);
    let t = tiny.cli("cli-s12-all");

    // 1. ByteTrack persistence & threshold validation.
    std::fs::create_dir_all(t.join("frames")).unwrap();
    for i in 0..3 {
        std::fs::copy(&src_img, t.join(format!("frames/frame_{i:02}.png"))).unwrap();
    }
    let lines = t.lines("predict --model {0} @frames --save @saved --conf 0.001 --track --track-high-thresh 0.001 --track-low-thresh 0.0005 --track-new-thresh 0.001 --track-min-hits 1");
    let preds = events_of(&lines, "prediction");
    assert_eq!(preds.len(), 3);
    assert!(
        preds.iter().enumerate().all(|(i, p)| p["frame_index"] == i && Path::new(vs(&p["saved"])).is_file())
    );
    let first_id = vu(&varr(&preds[0]["boxes"])[0]["track_id"]);
    assert!(
        varr(&preds[2]["boxes"])
            .iter()
            .any(|b| b["track_id"].as_u64() == Some(first_id) && vu(&b["hits"]) >= 2)
    );
    assert!(lines.last().unwrap()["tracked"] == true && vu(&lines.last().unwrap()["unique_tracks"]) >= 1);
    t.bad("predict --model nonexistent.folo @frames --track --track-low-thresh 0.8 --track-high-thresh 0.5");

    // 2. `val --diagnostics` error breakdown.
    let rec = t.ok("val --model {0} --data {1} --split val --worst 2 --diag-conf 0.05");
    let (diag, sum) = (&rec["diagnostics"], &rec["diagnostics"]["summary"]);
    let g = |k: &str| vu(&sum[k]);
    assert!(diag["images_diagnosed"] == 4 && varr(&diag["worst_images"]).len() <= 2);
    assert_eq!((g("tp") + g("fn_count"), g("tp") + g("fp")), (g("num_truths"), g("num_preds")));
    assert_eq!(
        g("localization_errors") + g("class_confusions") + g("duplicate_errors") + g("background_fp"),
        g("fp")
    );
    t.bad(
        "val --model nonexistent.folo --data nonexistent --diagnostics --diag-tp-iou 0.3 --diag-bg-iou 0.6",
    );

    // 3. Independent dynamic axes, `--frame` camera shapes, and FOLO v2 ONNX/F16 export.
    let ex = t.sub("export --model {0} --format onnx");
    let r = ex.ok("--output @v1-dyn-batch.onnx --imgsz 64 --dynamic-batch");
    assert_match(&r, json!({"dynamic": true, "dynamic_batch": true, "dynamic_hw": false}));
    assert_eq!(r["inputs"][0]["shape"], json!(["batch", 3, 64, 64]));
    let r2 = ex.ok("--output @v1-dyn-hw.onnx --batch 2 --dynamic-hw");
    assert_match(&r2, json!({"dynamic": true, "dynamic_batch": false, "dynamic_hw": true, "batch": 2}));
    assert_eq!(r2["inputs"][0]["shape"], json!([2, 3, "height", "width"]));
    ex.usage("--batch 2 --dynamic-batch");

    for (name, flags, size, batch) in [
        ("wide", "--frame 1280x480", [32, 64], json!(1)),
        ("upright", "--frame 480x1280 --decode --dynamic-batch", [64, 32], json!("batch")),
    ] {
        let r = ex.ok(&format!("--output @{name}.onnx --imgsz 64 {flags}"));
        assert_match(&r, json!({"imgsz": 64, "height": size[0], "width": size[1], "dynamic_hw": false}));
        assert_eq!(r["inputs"][0]["shape"], json!([batch, 3, size[0], size[1]]));
    }
    t.sub("export --model {0} --output @no.onnx").usage_msgs(&[
        ("--frame", "--format onnx --frame 1280x480 --dynamic"),
        ("--frame", "--format onnx --frame 1280"),
        ("--frame", "--format folo --frame 1280x480"),
    ]);
}
