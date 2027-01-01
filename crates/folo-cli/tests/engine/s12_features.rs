//! Sprint 12 end-to-end CLI tests: `folo predict --track` (ByteTrack), `folo val --diagnostics` / `--worst`,
//! and `folo export --dynamic-batch` / `--dynamic-hw` + FOLO v2-Iso (`folo2-*`) ONNX export.

use std::path::Path;

use folo_vision::model::v2::{FoloV2Config, FoloV2Model};
use serde_json::json;

use super::common::{assert_match, described_arg, events_of, varr, vs, vu};
use super::{first_file, tiny_run};

#[test]
fn predict_track_persists_ids_and_validates_thresholds() {
    let tiny = tiny_run();
    let src_img = first_file(&tiny.images);
    let t = tiny.cli("cli-predict-track");
    std::fs::create_dir_all(t.join("frames")).unwrap();
    for i in 0..3 {
        std::fs::copy(&src_img, t.join(format!("frames/frame_{i:02}.png"))).unwrap();
    }

    let lines = t.lines("predict --model {0} @frames --save @saved --conf 0.001 --track --track-high-thresh 0.001 --track-low-thresh 0.0005 --track-new-thresh 0.001 --track-min-hits 1");
    let preds = events_of(&lines, "prediction");
    assert_eq!(preds.len(), 3);
    for (idx, p) in preds.iter().enumerate() {
        assert!(p["frame_index"].as_u64() == Some(idx as u64) && Path::new(vs(&p["saved"])).is_file());
    }
    let first_boxes = varr(&preds[0]["boxes"]);
    assert!(!first_boxes.is_empty());
    for b in first_boxes {
        assert!(vu(&b["track_id"]) >= 1 && vu(&b["age"]) >= 1 && vu(&b["hits"]) >= 1);
    }
    let first_id = vu(&first_boxes[0]["track_id"]);
    assert!(
        varr(&preds[2]["boxes"])
            .iter()
            .any(|b| b["track_id"].as_u64() == Some(first_id) && vu(&b["hits"]) >= 2)
    );
    let done = lines.last().unwrap();
    assert!(done["event"] == "done" && done["tracked"] == true && vu(&done["unique_tracks"]) >= 1);

    t.bad("predict --model nonexistent.folo @frames --track --track-low-thresh 0.8 --track-high-thresh 0.5");

    let desc = t.ok("describe predict");
    assert!(varr(&desc["args"]).iter().any(|a| a["long"] == "--track"));
    assert_eq!(described_arg(&desc, "track_high_thresh")["requires"], json!(["--track"]));
}

#[test]
fn val_diagnostics_emits_error_breakdown_and_worst_images() {
    let t = tiny_run().bare();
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
    let desc = t.ok("describe val");
    let args = varr(&desc["args"]);
    assert!(args.iter().any(|a| a["long"] == "--diagnostics") && args.iter().any(|a| a["long"] == "--worst"));
}

#[test]
fn export_independent_dynamic_axes_and_folo2_v2_onnx() {
    let t = tiny_run().cli("cli-export-s12");
    let r = t.ok("export --model {0} --output @v1-dyn-batch.onnx --format onnx --imgsz 64 --dynamic-batch");
    assert_match(&r, json!({"dynamic": true, "dynamic_batch": true, "dynamic_hw": false}));
    assert!(r["inputs"][0]["shape"] == json!(["batch", 3, 64, 64]) && t.join("v1-dyn-batch.onnx").is_file());

    let r = t.ok("export --model {0} --output @v1-dyn-hw.onnx --format onnx --batch 2 --dynamic-hw");
    assert_match(&r, json!({"dynamic": true, "dynamic_batch": false, "dynamic_hw": true, "batch": 2}));
    assert!(
        r["inputs"][0]["shape"] == json!([2, 3, "height", "width"]) && t.join("v1-dyn-hw.onnx").is_file()
    );

    t.usage("export --model {0} --format onnx --batch 2 --dynamic-batch");

    // The shape of a camera: the longer side is --imgsz, and the other one is cut to a multiple of 32.
    for (name, flags, size, batch) in [
        ("wide", "--frame 1280x480", [32, 64], json!(1)),
        ("upright", "--frame 480x1280 --decode --dynamic-batch", [64, 32], json!("batch")),
    ] {
        let spec = format!("export --model {{0}} --output @{name}.onnx --format onnx --imgsz 64 {flags}");
        let (code, lines, text) = t.run(&spec);
        let r = lines.last().unwrap();
        assert_eq!(code, 0, "{text}");
        assert_match(r, json!({"imgsz": 64, "height": size[0], "width": size[1], "dynamic_hw": false}));
        assert_eq!(r["inputs"][0]["shape"], json!([batch, 3, size[0], size[1]]));
        let places =
            (size[0] / 8) * (size[1] / 8) + (size[0] / 16) * (size[1] / 16) + size[0] * size[1] / 1024;
        assert!(varr(&r["outputs"][0]["shape"]).contains(&json!(places)), "{r}");
        assert!(text.contains(&format!("a canvas of {}x{} (width x height)", size[1], size[0])), "{text}");
    }
    let open = t.ok("export --model {0} --output @open.onnx --format onnx --imgsz 64 --dynamic");
    assert!(open["height"].is_null() && open["width"].is_null() && open["imgsz"] == 64, "{open}");
    for flags in [
        "--format onnx --frame 1280x480 --dynamic",
        "--format onnx --frame 1280x480 --dynamic-hw",
        "--format onnx --frame 1280",
        "--format onnx --frame 0x480",
        "--format folo --frame 1280x480",
    ] {
        let e = t.usage(&format!("export --model {{0}} --output @no.onnx {flags}"));
        assert!(vs(&e["message"]).contains("--frame"), "{e}");
    }
    assert!(!t.join("no.onnx").exists());

    let mut v2 = FoloV2Model::new(FoloV2Config::new("n", 2).unwrap()).unwrap();
    v2.set_classes(vec!["circle".into(), "square".into()]).unwrap();
    v2.set_imgsz(64);
    v2.save(t.join("folo2-n.folo")).unwrap();

    let r =
        t.ok("export --model @folo2-n.folo --output @folo2-n.onnx --format onnx --imgsz 64 --dynamic-batch");
    assert_match(&r, json!({"arch": "folo2-n", "dynamic_batch": true, "dynamic_hw": false}));
    assert!(
        r["inputs"][0]["shape"] == json!(["batch", 3, 64, 64])
            && std::fs::metadata(t.join("folo2-n.onnx")).unwrap().len() > 0
    );

    let f16 = t.ok("export --model @folo2-n.folo --output @folo2-n-f16.folo --format folo-f16");
    assert_match(&f16, json!({"arch": "folo2-n", "dtype": "f16", "fused": true}));
    assert!(std::fs::metadata(t.join("folo2-n-f16.folo")).unwrap().len() > 0);
}
