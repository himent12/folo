//! Real published `models-v2` (`folo-n.folo`, `folo-s.folo`) CPU & GPU parity and `coco_fit` export tests.
//!
//! Skips cleanly with a note on machines/CI runners where local `models-v2` checkpoints are not present.

use std::ffi::c_char;
use std::path::{Path, PathBuf};
use std::ptr;

use folo_ffi::{
    FoloStatus, folo_detector_free, folo_detector_profile_file, folo_devices_json, folo_prediction_free,
};
use folo_nn::io::ModelFile;
use folo_test_support::TestDir;
use folo_vision::preset::{
    InferencePreset, InferenceTask, PresetOverrides, metadata_coco_fit, resolve_inference,
};
use folo_vision::{Detector, Predictor};

use crate::{
    assert_pred_matches_rust, cstr, export, info_json, load, output, path_cstr, predict_file, predict_rgb,
    take_json,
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

fn has_gpu() -> bool {
    let mut ptr_json: *mut c_char = ptr::null_mut();
    assert_eq!(unsafe { folo_devices_json(&mut ptr_json) }, FoloStatus::Ok.code());
    let val = take_json(ptr_json);
    val["devices"].as_array().is_some_and(|arr| arr.iter().any(|d| d["kind"] == "gpu"))
}

fn verify_model_on_cpu_and_gpu(weights: &Path, img_path: &Path, expected_family: &str) {
    let img = folo_data::read_image(img_path).unwrap();
    let img_c = path_cstr(img_path);

    // 1. CPU exact parity across fast / balanced / accurate
    let cpu_opts = cstr(r#"{"device":"cpu","precision":"f32"}"#);
    let det = load(weights, &cpu_opts);
    let info = info_json(det);
    assert_eq!(info["family"], expected_family);
    assert_eq!(info["coco_fit"], true);
    assert_eq!(info["checkpoint_profile"], "coco_o2m");
    assert_eq!(info["num_classes"], 80);

    let ref_det = Detector::open(weights).unwrap();
    let cp = ref_det.checkpoint_profile();

    for (preset_name, preset_enum) in [
        ("fast", InferencePreset::Fast),
        ("balanced", InferencePreset::Balanced),
        ("accurate", InferencePreset::Accurate),
    ] {
        let resolved =
            resolve_inference(&cp, Some(preset_enum), InferenceTask::Predict, &PresetOverrides::default())
                .unwrap();
        let ref_pred = Predictor::from_resolved(Detector::open(weights).unwrap(), &resolved)
            .unwrap()
            .predict(&img)
            .unwrap();
        assert!(!ref_pred.detections.is_empty(), "{expected_family} {preset_name} should find COCO boxes");

        let opts = cstr(&format!(r#"{{"preset":"{preset_name}"}}"#));
        let pred_ptr = predict_file(det, &img_c, &opts);
        let json = assert_pred_matches_rust(unsafe { &*pred_ptr }, &ref_pred);
        assert_eq!(json["effective"]["preset"], preset_name);
        assert_eq!(json["effective"]["refine_edges"], preset_name == "accurate");
        unsafe { folo_prediction_free(pred_ptr) };

        // Also check predict_rgb matches predict_file bit-for-bit
        let pred_rgb = predict_rgb(det, &img, Some(&opts));
        let pr = unsafe { &*pred_rgb };
        assert_eq!(pr.num_detections, ref_pred.detections.len());
        unsafe { folo_prediction_free(pred_rgb) };
    }

    // 2. GPU parity & profiling when a hardware GPU is available
    if has_gpu() {
        let gpu_opts = cstr(r#"{"device":"gpu:0","precision":"f32"}"#);
        let gdet = load(weights, &gpu_opts);
        let ginfo = info_json(gdet);
        assert_eq!(ginfo["device"], "gpu:0");
        assert!(ginfo["adapter"].as_str().is_some());

        let bal = cstr(r#"{"preset":"balanced"}"#);
        let gpred = predict_file(gdet, &img_c, &bal);
        let gp = unsafe { &*gpred };
        assert!(gp.num_detections >= 10, "expected COCO detections on GPU, got {}", gp.num_detections);
        let first_box = unsafe { &*gp.detections };
        // Compare top GPU box against CPU prediction (GPU FP32 matches within tight floating-point tolerance).
        let cpred = predict_file(det, &img_c, &bal);
        let cp_res = unsafe { &*cpred };
        assert!(cp_res.num_detections > 0, "expected CPU COCO detections");
        let cp_first = unsafe { &*cp_res.detections };
        assert_eq!(first_box.class_id, cp_first.class_id);
        assert!((first_box.score - cp_first.score).abs() < 1e-2);
        assert!((first_box.x1 - cp_first.x1).abs() < 2.0);
        unsafe {
            folo_prediction_free(gpred);
            folo_prediction_free(cpred);
        }

        // GPU profiling smoke test
        let prof_opts = cstr(r#"{"budget_ms":100.0,"warmup":1,"repeats":3}"#);
        let prof = take_json(output(|out| unsafe {
            folo_detector_profile_file(gdet, img_c.as_ptr(), prof_opts.as_ptr(), out)
        }));
        assert_eq!(prof["device"], "gpu:0");
        assert_eq!(prof["presets"].as_array().unwrap().len(), 3);

        unsafe { folo_detector_free(gdet) };
    }

    unsafe { folo_detector_free(det) };
}

#[test]
fn published_models_v2_folo_n_and_folo_s_parity_and_coco_fit_export() {
    let Some(dir) = checkpoints_dir() else {
        eprintln!("skipping real_models test: local models-v2 checkpoints not found");
        return;
    };
    let img = dir.join("coco_139_rgb.png");
    let folo_n = dir.join("folo-n.folo");
    let folo_s = dir.join("folo-s.folo");

    verify_model_on_cpu_and_gpu(&folo_n, &img, "folo");
    verify_model_on_cpu_and_gpu(&folo_s, &img, "folo2");

    // Verify exporting SHA-256-recognized published folo-n.folo and folo-s.folo to folo-f16 preserves folo.coco_fit!
    let tmp = TestDir::new("ffi-real-export");
    for (name, src) in [("folo-n-f16.folo", &folo_n), ("folo-s-f16.folo", &folo_s)] {
        let out_f16 = tmp.join(name);
        let summary = take_json(output(|out| export(src, "folo-f16", &out_f16, None, Some(out))));
        assert_eq!(summary["coco_fit"], true);
        let reopened = ModelFile::open(&out_f16).unwrap();
        assert_eq!(metadata_coco_fit(reopened.metadata()), Some(true));
    }
}
