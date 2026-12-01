//! Sprint 12 end-to-end CLI tests: `folo predict --track` (ByteTrack), `folo val --diagnostics` / `--worst`,
//! and `folo export --dynamic-batch` / `--dynamic-hw` + FOLO v2-Iso (`folo2-*`) ONNX export.

use std::path::Path;

use folo_test_support::TestDir;
use folo_vision::model::v2::{FoloV2Config, FoloV2Model};
use serde_json::json;

use super::common::{assert_match, s, varr, vs};
use super::{first_file, run_err, run_last, run_ok, tiny_run};

#[test]
fn predict_track_persists_ids_and_validates_thresholds() {
    let tiny = tiny_run();
    let (best, src_img) = (tiny.run.join("weights/best.folo"), first_file(&tiny.data.join("images/val")));
    let root = TestDir::new("cli-predict-track");
    let (frames, out_dir) = (root.join("frames"), root.join("saved"));
    std::fs::create_dir_all(&frames).unwrap();
    for i in 0..3 {
        std::fs::copy(&src_img, frames.join(format!("frame_{i:02}.png"))).unwrap();
    }

    let fl = "--conf 0.001 --track --track-high-thresh 0.001 --track-low-thresh 0.0005 --track-new-thresh 0.001 --track-min-hits 1";
    let lines = run_ok(&["predict", "--model", s(&best), s(&frames), "--save", s(&out_dir)], fl);
    let preds: Vec<_> = lines.iter().filter(|l| l["event"] == "prediction").collect();
    assert_eq!(preds.len(), 3);
    for (idx, p) in preds.iter().enumerate() {
        assert!(p["frame_index"].as_u64() == Some(idx as u64) && Path::new(vs(&p["saved"])).is_file());
    }
    let first_boxes = varr(&preds[0]["boxes"]);
    assert!(!first_boxes.is_empty());
    for b in first_boxes {
        assert!(b["track_id"].as_u64().unwrap() >= 1 && b["age"].as_u64().unwrap() >= 1);
        assert!(b["hits"].as_u64().unwrap() >= 1);
    }
    let first_id = first_boxes[0]["track_id"].as_u64().unwrap();
    let has = varr(&preds[2]["boxes"])
        .iter()
        .any(|b| b["track_id"].as_u64() == Some(first_id) && b["hits"].as_u64().unwrap() >= 2);
    assert!(has);
    let done = lines.last().unwrap();
    assert!(
        done["event"] == "done" && done["tracked"] == true && done["unique_tracks"].as_u64().unwrap() >= 1
    );

    let fl = "--track --track-low-thresh 0.8 --track-high-thresh 0.5";
    run_err(&["predict", "--model", "nonexistent.folo", s(&frames)], fl, 2, "invalid_config");

    let desc = run_last(&["describe", "predict"], "");
    let args = varr(&desc["args"]);
    assert!(args.iter().any(|a| a["long"] == "--track"));
    assert_eq!(
        args.iter().find(|a| a["long"] == "--track-high-thresh").unwrap()["requires"],
        json!(["--track"])
    );
}

#[test]
fn val_diagnostics_emits_error_breakdown_and_worst_images() {
    let tiny = tiny_run();
    let best = tiny.run.join("weights/best.folo");
    let rec = run_last(
        &["val", "--model", s(&best), "--data", s(&tiny.data)],
        "--split val --worst 2 --diag-conf 0.05",
    );
    let (diag, sum) = (&rec["diagnostics"], &rec["diagnostics"]["summary"]);
    let g = |k: &str| sum[k].as_u64().unwrap();
    assert!(diag["images_diagnosed"] == 4 && varr(&diag["worst_images"]).len() <= 2);
    assert_eq!((g("tp") + g("fn_count"), g("tp") + g("fp")), (g("num_truths"), g("num_preds")));
    let fp_parts =
        g("localization_errors") + g("class_confusions") + g("duplicate_errors") + g("background_fp");
    assert_eq!(fp_parts, g("fp"));

    let fl = "--diagnostics --diag-tp-iou 0.3 --diag-bg-iou 0.6";
    run_err(&["val", "--model", "nonexistent.folo", "--data", "nonexistent"], fl, 2, "invalid_config");
    let desc = run_last(&["describe", "val"], "");
    let args = varr(&desc["args"]);
    assert!(args.iter().any(|a| a["long"] == "--diagnostics") && args.iter().any(|a| a["long"] == "--worst"));
}

#[test]
fn export_independent_dynamic_axes_and_folo2_v2_onnx() {
    let tiny = tiny_run();
    let best = tiny.run.join("weights/best.folo");
    let root = TestDir::new("cli-export-s12");
    let bs = s(&best);

    let batch_out = root.join("v1-dyn-batch.onnx");
    let rec = run_last(
        &["export", "--model", bs, "--output", s(&batch_out)],
        "--format onnx --imgsz 64 --dynamic-batch",
    );
    assert_match(&rec, json!({"dynamic": true, "dynamic_batch": true, "dynamic_hw": false}));
    assert!(rec["inputs"][0]["shape"] == json!(["batch", 3, 64, 64]) && batch_out.is_file());

    let hw_out = root.join("v1-dyn-hw.onnx");
    let rec =
        run_last(&["export", "--model", bs, "--output", s(&hw_out)], "--format onnx --batch 2 --dynamic-hw");
    assert_match(&rec, json!({"dynamic": true, "dynamic_batch": false, "dynamic_hw": true, "batch": 2}));
    assert!(rec["inputs"][0]["shape"] == json!([2, 3, "height", "width"]) && hw_out.is_file());

    run_err(&["export", "--model", bs], "--format onnx --batch 2 --dynamic-batch", 2, "usage");

    let mut v2 = FoloV2Model::new(FoloV2Config::new("n", 2).unwrap()).unwrap();
    v2.set_classes(vec!["circle".into(), "square".into()]).unwrap();
    v2.set_imgsz(64);
    let (v2_p, v2_onnx, v2_f16) =
        (root.join("folo2-n.folo"), root.join("folo2-n.onnx"), root.join("folo2-n-f16.folo"));
    v2.save(&v2_p).unwrap();

    let rec = run_last(
        &["export", "--model", s(&v2_p), "--output", s(&v2_onnx)],
        "--format onnx --imgsz 64 --dynamic-batch",
    );
    assert_match(&rec, json!({"arch": "folo2-n", "dynamic_batch": true, "dynamic_hw": false}));
    assert!(
        rec["inputs"][0]["shape"] == json!(["batch", 3, 64, 64])
            && std::fs::metadata(&v2_onnx).unwrap().len() > 0
    );

    let f16 = run_last(&["export", "--model", s(&v2_p), "--output", s(&v2_f16)], "--format folo-f16");
    assert_match(&f16, json!({"arch": "folo2-n", "dtype": "f16", "fused": true}));
    assert!(std::fs::metadata(&v2_f16).unwrap().len() > 0);
}
