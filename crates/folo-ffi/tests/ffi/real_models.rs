//! Real published `models-v2` (`folo-n.folo`, `folo-s.folo`) CPU & GPU parity and `coco_fit` export tests.
//!
//! Skips cleanly with a note on machines/CI runners where local `models-v2` checkpoints are not present.

use std::path::{Path, PathBuf};

use folo_ffi::folo_devices_json;
use folo_nn::io::ModelFile;
use folo_test_support::TestDir;
use folo_vision::preset::{PresetOverrides, metadata_coco_fit};

use crate::{
    PRESETS, assert_fields, assert_pred_matches_rust, cstr, export, info_json, load, output, path_cstr,
    predict_file, predict_rgb, profile_file_json, rust_ref_pred, take_json,
};

fn checkpoints_dir() -> Option<PathBuf> {
    let dir = PathBuf::from(std::env::var("FOLO_REAL_CHECKPOINTS_DIR").ok()?);
    if dir.join("folo-n.folo").exists()
        && dir.join("folo-s.folo").exists()
        && dir.join("coco_139_rgb.png").exists()
    {
        return Some(dir);
    }
    None
}

pub(crate) fn has_gpu() -> bool {
    let val = take_json(output(|out| unsafe { folo_devices_json(out) }));
    val["devices"].as_array().is_some_and(|arr| arr.iter().any(|d| d["kind"] == "gpu"))
}

fn verify_model_on_cpu_and_gpu(weights: &Path, img_path: &Path, expected_family: &str) {
    let img = folo_data::read_image(img_path).unwrap();
    let img_c = path_cstr(img_path);

    // Published files are packed, and only their header is read here.
    assert_eq!(crate::tasks::inspect(weights), "detect");

    // 1. CPU exact parity across fast / balanced / accurate
    let det = load(weights, cr#"{"device":"cpu","precision":"f32"}"#);
    assert_fields!(info_json(det.as_ptr()); "family" => expected_family, "coco_fit" => true, "checkpoint_profile" => "coco_o2m", "num_classes" => 80);

    for (preset_name, preset_enum) in PRESETS {
        let ref_pred = rust_ref_pred(weights, &img, preset_enum, &PresetOverrides::default());
        assert!(!ref_pred.detections.is_empty(), "{expected_family} {preset_name} should find COCO boxes");

        let opts = cstr(&format!(r#"{{"preset":"{preset_name}"}}"#));
        let json = assert_pred_matches_rust(predict_file(det.as_ptr(), &img_c, &opts).get(), &ref_pred);
        assert_eq!(json["effective"]["preset"], preset_name);
        assert_eq!(json["effective"]["refine_edges"], preset_name == "accurate");

        assert_pred_matches_rust(predict_rgb(det.as_ptr(), &img, Some(&opts)).get(), &ref_pred);
    }

    // 2. GPU parity & profiling when a hardware GPU is available
    if has_gpu() {
        let gdet = load(weights, cr#"{"device":"gpu:0","precision":"f32"}"#);
        let ginfo = info_json(gdet.as_ptr());
        assert_eq!(ginfo["device"], "gpu:0");
        assert!(ginfo["adapter"].as_str().is_some());

        let bal = cstr(r#"{"preset":"balanced"}"#);
        let gpred = predict_file(gdet.as_ptr(), &img_c, &bal);
        assert!(
            gpred.get().num_detections >= 10,
            "expected COCO detections on GPU, got {}",
            gpred.get().num_detections
        );
        let first_box = unsafe { &*gpred.get().detections };
        let cpred = predict_file(det.as_ptr(), &img_c, &bal);
        assert!(cpred.get().num_detections > 0, "expected CPU COCO detections");
        let cp_first = unsafe { &*cpred.get().detections };
        assert_eq!(first_box.class_id, cp_first.class_id);
        assert!((first_box.score - cp_first.score).abs() < 1e-2);
        assert!((first_box.x1 - cp_first.x1).abs() < 2.0);

        let prof = profile_file_json(
            gdet.as_ptr(),
            Some(&img_c),
            &cstr(r#"{"budget_ms":100.0,"warmup":1,"repeats":3}"#),
        );
        assert_eq!(prof["device"], "gpu:0");
        assert_eq!(prof["presets"].as_array().unwrap().len(), 3);
    }
}

#[test]
fn published_models_v2_folo_n_and_folo_s_parity_and_coco_fit_export() {
    let Some(dir) = checkpoints_dir() else {
        eprintln!("skipping real_models test: local models-v2 checkpoints not found");
        return;
    };
    let (img, folo_n, folo_s) =
        (dir.join("coco_139_rgb.png"), dir.join("folo-n.folo"), dir.join("folo-s.folo"));

    verify_model_on_cpu_and_gpu(&folo_n, &img, "folo");
    verify_model_on_cpu_and_gpu(&folo_s, &img, "folo2");

    // Verify exporting SHA-256-recognized published folo-n.folo and folo-s.folo to folo-f16 preserves folo.coco_fit!
    let tmp = TestDir::new("ffi-real-export");
    for (name, src) in [("folo-n-f16.folo", &folo_n), ("folo-s-f16.folo", &folo_s)] {
        let out_f16 = tmp.join(name);
        let summary = take_json(output(|out| export(src, "folo-f16", &out_f16, None, Some(out))));
        assert_eq!(summary["coco_fit"], true);
        assert_eq!(metadata_coco_fit(ModelFile::open(&out_f16).unwrap().metadata()), Some(true));
        // An exported graph has other bytes, so it can only be recognized by the mark.
        let graph = tmp.join("marked.onnx");
        assert_eq!(export(src, "onnx", &graph, None, None), folo_ffi::FoloStatus::Ok.code());
        assert!(std::fs::read(&graph).unwrap().windows(13).any(|part| part == b"folo.coco_fit"));
    }
}
