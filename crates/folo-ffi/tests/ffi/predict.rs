//! Synthetic v1/v2 parity, RGB/RGBA/strided/batch inference, preset overrides, and profiling tests.

use std::ffi::c_char;
use std::ptr;

use folo_data::{Image, ImageFormat, write_image};
use folo_ffi::{
    FoloBatchPrediction, FoloDetector, FoloImageView, FoloPrediction, FoloStatus, folo_batch_prediction_free,
    folo_detector_free, folo_detector_info_json, folo_detector_load, folo_detector_predict_batch_files,
    folo_detector_predict_batch_rgb, folo_detector_predict_file, folo_detector_predict_image,
    folo_detector_predict_rgb, folo_detector_predict_rgba, folo_detector_profile_file,
    folo_detector_profile_rgb, folo_prediction_free,
};
use folo_test_support::TestDir;
use folo_vision::preset::{InferencePreset, InferenceTask, PresetOverrides, resolve_inference};
use folo_vision::{Detector, Predictor};

use crate::{
    borrow_json, cstr, path_cstr, save_tiny_v1, save_tiny_v2, save_tiny_v2_o2o_iou, synthetic_rgb_image,
    take_json,
};

fn assert_pred_matches_rust(ffi_pred: *const FoloPrediction, rust_pred: &folo_vision::Prediction) {
    let p = unsafe { &*ffi_pred };
    assert_eq!((p.width, p.height), (rust_pred.width, rust_pred.height));
    assert_eq!(p.num_detections, rust_pred.detections.len());
    let slice = if p.num_detections == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(p.detections, p.num_detections) }
    };
    for (got, want) in slice.iter().zip(&rust_pred.detections) {
        assert_eq!(got.class_id, want.class);
        assert_eq!(got.score.to_bits(), want.score.to_bits());
        assert_eq!(got.x1.to_bits(), want.bbox.x1.to_bits());
        assert_eq!(got.y1.to_bits(), want.bbox.y1.to_bits());
        assert_eq!(got.x2.to_bits(), want.bbox.x2.to_bits());
        assert_eq!(got.y2.to_bits(), want.bbox.y2.to_bits());
    }
    let json = borrow_json(p.json);
    assert_eq!(json["boxes"].as_array().unwrap().len(), rust_pred.detections.len());
    assert!(json["effective"].is_object());
    assert!(json["timing"]["total_ms"].as_f64().unwrap() >= 0.0);
}

#[test]
fn v1_and_v2_exact_parity_across_file_rgb_rgba_strided_and_batches() {
    let dir = TestDir::new("ffi-predict-parity");
    let img_a = synthetic_rgb_image(96, 64);
    let img_b = synthetic_rgb_image(96, 64);
    let path_a = dir.join("a.png");
    let path_b = dir.join("b.png");
    write_image(&img_a, &path_a, ImageFormat::Png).unwrap();
    write_image(&img_b, &path_b, ImageFormat::Png).unwrap();

    for (tag, is_v2) in [("v1", false), ("v2", true)] {
        let weights = dir.join(format!("{tag}.folo"));
        let classes = vec!["red".into(), "green".into(), "blue".into()];
        if is_v2 {
            save_tiny_v2(&weights, classes.clone(), 64, false);
        } else {
            save_tiny_v1(&weights, classes.clone(), 64, false);
        }

        let w_c = path_cstr(&weights);
        let load_opts = cstr(r#"{"device":"cpu","precision":"f32"}"#);
        let mut det: *mut FoloDetector = ptr::null_mut();
        assert_eq!(
            unsafe { folo_detector_load(w_c.as_ptr(), load_opts.as_ptr(), &mut det) },
            FoloStatus::Ok.code()
        );

        // Info JSON check
        let mut info_ptr: *mut c_char = ptr::null_mut();
        assert_eq!(unsafe { folo_detector_info_json(det, &mut info_ptr) }, FoloStatus::Ok.code());
        let info = take_json(info_ptr);
        assert_eq!(info["family"], if is_v2 { "folo2" } else { "folo" });
        assert_eq!(info["task"], "detect");
        assert_eq!(info["device"], "cpu");
        assert_eq!(info["precision"], "f32");
        assert_eq!(info["checkpoint_profile"], "custom_o2m");
        assert_eq!(info["classes"].as_array().unwrap().len(), 3);

        // Reference Rust Predictor
        let ref_model = Detector::open(&weights).unwrap();
        let cp = ref_model.checkpoint_profile();

        for (preset_name, preset_enum) in [
            ("fast", InferencePreset::Fast),
            ("balanced", InferencePreset::Balanced),
            ("accurate", InferencePreset::Accurate),
        ] {
            let ov = PresetOverrides { conf: Some(0.01), max_det: Some(10), ..Default::default() };
            let resolved = resolve_inference(&cp, Some(preset_enum), InferenceTask::Predict, &ov).unwrap();
            let ref_pred = Predictor::from_resolved(Detector::open(&weights).unwrap(), &resolved)
                .unwrap()
                .predict(&img_a)
                .unwrap();

            let opts = cstr(&format!(r#"{{"preset":"{preset_name}","conf":0.01,"max_det":10}}"#));

            // 1. predict_file
            let pa_c = path_cstr(&path_a);
            let mut pred_file: *mut FoloPrediction = ptr::null_mut();
            assert_eq!(
                unsafe { folo_detector_predict_file(det, pa_c.as_ptr(), opts.as_ptr(), &mut pred_file) },
                FoloStatus::Ok.code(),
                "{tag} {preset_name} predict_file"
            );
            assert_pred_matches_rust(pred_file, &ref_pred);
            unsafe { folo_prediction_free(pred_file) };

            // 2. predict_rgb
            let mut pred_rgb: *mut FoloPrediction = ptr::null_mut();
            assert_eq!(
                unsafe {
                    folo_detector_predict_rgb(
                        det,
                        img_a.data.as_ptr(),
                        img_a.data.len(),
                        img_a.width,
                        img_a.height,
                        opts.as_ptr(),
                        &mut pred_rgb,
                    )
                },
                FoloStatus::Ok.code()
            );
            assert_pred_matches_rust(pred_rgb, &ref_pred);
            unsafe { folo_prediction_free(pred_rgb) };

            // 3. predict_rgba (alpha stripped -> bit-identical to RGB)
            let mut rgba = Vec::with_capacity((img_a.width * img_a.height * 4) as usize);
            for rgb in img_a.data.as_chunks::<3>().0 {
                rgba.extend_from_slice(&[rgb[0], rgb[1], rgb[2], 123]);
            }
            let mut pred_rgba: *mut FoloPrediction = ptr::null_mut();
            assert_eq!(
                unsafe {
                    folo_detector_predict_rgba(
                        det,
                        rgba.as_ptr(),
                        rgba.len(),
                        img_a.width,
                        img_a.height,
                        opts.as_ptr(),
                        &mut pred_rgba,
                    )
                },
                FoloStatus::Ok.code()
            );
            assert_pred_matches_rust(pred_rgba, &ref_pred);
            unsafe { folo_prediction_free(pred_rgba) };
        }

        // 4. Strided FoloImageView parity
        let row_bytes = (img_a.width * 3) as usize;
        let stride = row_bytes + 16;
        let mut padded = vec![0xAAu8; stride * img_a.height as usize];
        for y in 0..img_a.height as usize {
            padded[y * stride..y * stride + row_bytes]
                .copy_from_slice(&img_a.data[y * row_bytes..(y + 1) * row_bytes]);
        }
        let view = FoloImageView {
            data: padded.as_ptr(),
            data_len: padded.len(),
            width: img_a.width,
            height: img_a.height,
            channels: 3,
            stride_bytes: stride,
        };
        let fast_opts = cstr(r#"{"preset":"fast","conf":0.01,"max_det":8,"rect":false}"#);
        let ov_sq =
            PresetOverrides { conf: Some(0.01), max_det: Some(8), rect: Some(false), ..Default::default() };
        let resolved_sq =
            resolve_inference(&cp, Some(InferencePreset::Fast), InferenceTask::Predict, &ov_sq).unwrap();
        let ref_sq = Predictor::from_resolved(Detector::open(&weights).unwrap(), &resolved_sq)
            .unwrap()
            .predict(&img_a)
            .unwrap();
        let mut pred_strided: *mut FoloPrediction = ptr::null_mut();
        assert_eq!(
            unsafe { folo_detector_predict_image(det, &view, fast_opts.as_ptr(), &mut pred_strided) },
            FoloStatus::Ok.code()
        );
        assert_pred_matches_rust(pred_strided, &ref_sq);
        unsafe { folo_prediction_free(pred_strided) };

        // 5. Batch files and batch RGB (including empty batch count == 0)
        let pa_c = path_cstr(&path_a);
        let pb_c = path_cstr(&path_b);
        let path_ptrs = [pa_c.as_ptr(), pb_c.as_ptr()];
        let mut batch_f: *mut FoloBatchPrediction = ptr::null_mut();
        assert_eq!(
            unsafe {
                folo_detector_predict_batch_files(
                    det,
                    path_ptrs.as_ptr(),
                    2,
                    fast_opts.as_ptr(),
                    &mut batch_f,
                )
            },
            FoloStatus::Ok.code()
        );
        let bf = unsafe { &*batch_f };
        assert_eq!(bf.count, 2);
        let items = unsafe { std::slice::from_raw_parts(bf.items, bf.count) };
        assert_pred_matches_rust(&items[0], &ref_sq);
        assert_pred_matches_rust(&items[1], &ref_sq);
        assert_eq!(borrow_json(bf.json)["count"], 2);
        unsafe { folo_batch_prediction_free(batch_f) };

        let views = [
            FoloImageView {
                data: img_a.data.as_ptr(),
                data_len: img_a.data.len(),
                width: img_a.width,
                height: img_a.height,
                channels: 3,
                stride_bytes: 0,
            },
            FoloImageView {
                data: img_b.data.as_ptr(),
                data_len: img_b.data.len(),
                width: img_b.width,
                height: img_b.height,
                channels: 3,
                stride_bytes: 0,
            },
        ];
        let mut batch_rgb: *mut FoloBatchPrediction = ptr::null_mut();
        assert_eq!(
            unsafe {
                folo_detector_predict_batch_rgb(det, views.as_ptr(), 2, fast_opts.as_ptr(), &mut batch_rgb)
            },
            FoloStatus::Ok.code()
        );
        assert_eq!(unsafe { &*batch_rgb }.count, 2);
        unsafe { folo_batch_prediction_free(batch_rgb) };

        let mut empty_batch: *mut FoloBatchPrediction = ptr::null_mut();
        assert_eq!(
            unsafe { folo_detector_predict_batch_rgb(det, ptr::null(), 0, ptr::null(), &mut empty_batch) },
            FoloStatus::Ok.code()
        );
        let eb = unsafe { &*empty_batch };
        assert_eq!(eb.count, 0);
        assert!(eb.items.is_null());
        unsafe { folo_batch_prediction_free(empty_batch) };

        unsafe { folo_detector_free(det) };
    }
}

#[test]
fn per_call_overrides_do_not_leak_and_profile_reports_presets() {
    let dir = TestDir::new("ffi-profile-and-no-leak");
    let weights = dir.join("tiny.folo");
    save_tiny_v1(&weights, vec!["obj".into(), "other".into()], 64, false);
    let img = Image::new(64, 64, [110, 80, 50]);
    let img_path = dir.join("probe.png");
    write_image(&img, &img_path, ImageFormat::Png).unwrap();

    let w_c = path_cstr(&weights);
    let opts_load = cstr(r#"{"device":"cpu","precision":"f16"}"#);
    let mut det: *mut FoloDetector = ptr::null_mut();
    assert_eq!(
        unsafe { folo_detector_load(w_c.as_ptr(), opts_load.as_ptr(), &mut det) },
        FoloStatus::Ok.code()
    );
    // f16 on CPU falls back to f32 with diagnostic note
    let mut info_ptr: *mut c_char = ptr::null_mut();
    assert_eq!(unsafe { folo_detector_info_json(det, &mut info_ptr) }, FoloStatus::Ok.code());
    let info = take_json(info_ptr);
    assert_eq!(info["precision"], "f32");
    assert!(info["precision_fallback"].as_str().is_some());

    // Call 1 with high per_class_conf & conf_inclusive & square rect=false
    let custom_opts = cstr(
        r#"{"preset":"fast","conf":0.99,"per_class_conf":{"0":0.99},"conf_inclusive":true,"rect":false}"#,
    );
    let mut p1: *mut FoloPrediction = ptr::null_mut();
    assert_eq!(
        unsafe {
            folo_detector_predict_rgb(
                det,
                img.data.as_ptr(),
                img.data.len(),
                64,
                64,
                custom_opts.as_ptr(),
                &mut p1,
            )
        },
        FoloStatus::Ok.code()
    );
    assert_eq!(borrow_json(unsafe { &*p1 }.json)["effective"]["rect"], false);
    unsafe { folo_prediction_free(p1) };

    // Call 2 with NULL options must reset to default preset=balanced, conf=0.25, rect=true
    let mut p2: *mut FoloPrediction = ptr::null_mut();
    assert_eq!(
        unsafe {
            folo_detector_predict_rgb(det, img.data.as_ptr(), img.data.len(), 64, 64, ptr::null(), &mut p2)
        },
        FoloStatus::Ok.code()
    );
    let eff2 = borrow_json(unsafe { &*p2 }.json)["effective"].clone();
    assert_eq!(eff2["preset"], "balanced");
    assert_eq!(eff2["rect"], true);
    assert!((eff2["conf"].as_f64().unwrap() - 0.25).abs() < 1e-6);
    unsafe { folo_prediction_free(p2) };

    // Profile with synthetic probe (NULL path) and explicit warmup/repeats/budget_ms
    let prof_opts = cstr(r#"{"budget_ms":500.0,"warmup":1,"repeats":2,"imgsz":64}"#);
    let mut prof_json: *mut c_char = ptr::null_mut();
    assert_eq!(
        unsafe { folo_detector_profile_file(det, ptr::null(), prof_opts.as_ptr(), &mut prof_json) },
        FoloStatus::Ok.code()
    );
    let rep = take_json(prof_json);
    assert_eq!(rep["probe_source"], "synthetic");
    assert_eq!(rep["presets"].as_array().unwrap().len(), 3);
    assert_eq!(rep["meets_budget"], true);
    assert!(matches!(rep["recommended"].as_str(), Some("fast" | "balanced" | "accurate")));

    // Profile with real image file and override_preset
    let prof_ov = cstr(r#"{"override_preset":"fast","warmup":0,"repeats":2,"imgsz":64}"#);
    let p_c = path_cstr(&img_path);
    assert_eq!(
        unsafe { folo_detector_profile_file(det, p_c.as_ptr(), prof_ov.as_ptr(), &mut prof_json) },
        FoloStatus::Ok.code()
    );
    let rep2 = take_json(prof_json);
    assert_eq!(rep2["probe_source"], "image");
    assert_eq!(rep2["selected"], "fast");
    assert_eq!(rep2["overridden"], true);

    // Profile via raw RGB buffer and via NULL synthetic RGB shortcut
    assert_eq!(
        unsafe {
            folo_detector_profile_rgb(
                det,
                img.data.as_ptr(),
                img.data.len(),
                64,
                64,
                prof_ov.as_ptr(),
                &mut prof_json,
            )
        },
        FoloStatus::Ok.code()
    );
    assert_eq!(take_json(prof_json)["probe_source"], "image");
    assert_eq!(
        unsafe { folo_detector_profile_rgb(det, ptr::null(), 0, 0, 0, prof_ov.as_ptr(), &mut prof_json) },
        FoloStatus::Ok.code()
    );
    assert_eq!(take_json(prof_json)["probe_source"], "synthetic");

    // Requesting int8 on an unquantized checkpoint fails cleanly with InvalidWeights
    let int8_opts = cstr(r#"{"device":"cpu","precision":"int8"}"#);
    let mut det_i8: *mut FoloDetector = ptr::null_mut();
    assert_eq!(
        unsafe { folo_detector_load(w_c.as_ptr(), int8_opts.as_ptr(), &mut det_i8) },
        FoloStatus::InvalidWeights.code()
    );
    assert!(det_i8.is_null());

    unsafe { folo_detector_free(det) };
}

#[test]
fn int8_quantized_checkpoint_loads_and_matches_rust_open_int8() {
    use folo_core::{Tensor, rng::Rng};
    use folo_nn::Module;
    use folo_vision::model::quant::{Method, calibrate};
    use folo_vision::model::{FoloModel, ModelConfig};

    let dir = TestDir::new("ffi-int8");
    let qpath = dir.join("quant-n.folo");
    let mut rng = Rng::seed(31);
    let mut m = FoloModel::with_rng(ModelConfig::new("n", 2).unwrap(), &mut rng).unwrap();
    m.set_classes(vec!["a".into(), "b".into()]).unwrap();
    m.set_imgsz(64);
    m.eval();
    m.fuse().unwrap();
    let sample_t = Tensor::from_vec(vec![0.25f32; 3 * 64 * 64], [1, 3, 64, 64]).unwrap();
    let cal = calibrate(&m, || std::iter::once(Ok(sample_t.clone())), Method::MinMax).unwrap();
    m.set_int8(Some(cal)).unwrap();
    m.save(&qpath).unwrap();

    let img = synthetic_rgb_image(64, 64);
    let ref_det = Detector::open_int8(&qpath).unwrap();
    let cp = ref_det.checkpoint_profile();
    let ov = PresetOverrides { conf: Some(0.01), max_det: Some(10), ..Default::default() };
    let resolved = resolve_inference(&cp, Some(InferencePreset::Fast), InferenceTask::Predict, &ov).unwrap();
    let ref_pred = Predictor::from_resolved(ref_det, &resolved).unwrap().predict(&img).unwrap();

    let mut det: *mut FoloDetector = ptr::null_mut();
    let load_opts = cstr(r#"{"device":"cpu","precision":"int8"}"#);
    assert_eq!(
        unsafe { folo_detector_load(path_cstr(&qpath).as_ptr(), load_opts.as_ptr(), &mut det) },
        FoloStatus::Ok.code()
    );
    let mut info_ptr: *mut c_char = ptr::null_mut();
    assert_eq!(unsafe { folo_detector_info_json(det, &mut info_ptr) }, FoloStatus::Ok.code());
    let info = take_json(info_ptr);
    assert_eq!(info["precision"], "int8");
    assert_eq!(info["is_int8"], true);

    let pred_opts = cstr(r#"{"preset":"fast","conf":0.01,"max_det":10}"#);
    let mut pred: *mut FoloPrediction = ptr::null_mut();
    assert_eq!(
        unsafe {
            folo_detector_predict_rgb(
                det,
                img.data.as_ptr(),
                img.data.len(),
                img.width,
                img.height,
                pred_opts.as_ptr(),
                &mut pred,
            )
        },
        FoloStatus::Ok.code()
    );
    assert_pred_matches_rust(pred, &ref_pred);

    // Exporting an int8-calibrated checkpoint to folo-f16 strips stale folo.quant metadata.
    let f16_dst = dir.join("quant-n-f16.folo");
    assert_eq!(
        unsafe {
            folo_ffi::folo_export(
                path_cstr(&qpath).as_ptr(),
                cstr("folo-f16").as_ptr(),
                path_cstr(&f16_dst).as_ptr(),
                ptr::null(),
                ptr::null_mut(),
            )
        },
        FoloStatus::Ok.code()
    );
    let f16_file = folo_nn::io::ModelFile::open(&f16_dst).unwrap();
    assert!(
        !f16_file.metadata().extra.contains_key(folo_vision::model::quant::META_KEY),
        "folo-f16 export must strip folo.quant calibration metadata"
    );

    unsafe {
        folo_prediction_free(pred);
        folo_detector_free(det);
    }
}

#[test]
fn o2o_head_override_does_not_leak_and_advanced_v2_options_and_mixed_batches_match() {
    let dir = TestDir::new("ffi-o2o-and-advanced");
    let weights = dir.join("v2-o2o-iou.folo");
    save_tiny_v2_o2o_iou(&weights, vec!["alpha".into(), "beta".into()], 64);

    let wide = synthetic_rgb_image(96, 64);
    let tall = synthetic_rgb_image(64, 96);

    // Load with an explicit default imgsz override (96 vs model's 64) and null tensor_cores.
    let load_opts = cstr(r#"{"device":"cpu","precision":"f32","imgsz":96,"tensor_cores":null}"#);
    let mut det: *mut FoloDetector = ptr::null_mut();
    assert_eq!(
        unsafe { folo_detector_load(path_cstr(&weights).as_ptr(), load_opts.as_ptr(), &mut det) },
        FoloStatus::Ok.code()
    );

    let mut info_ptr: *mut c_char = ptr::null_mut();
    assert_eq!(unsafe { folo_detector_info_json(det, &mut info_ptr) }, FoloStatus::Ok.code());
    let info = take_json(info_ptr);
    assert_eq!(info["head_mode"], "o2o");
    assert_eq!(info["has_o2o"], true);
    assert_eq!(info["has_iou_head"], true);
    assert_eq!(info["imgsz"], 96);
    assert_eq!(info["model_imgsz"], 64);
    assert_eq!(info["checkpoint_profile"], "o2o");
    assert_eq!(info["tensor_cores"], false);

    // 1. Call predict with head="o2m" and imgsz=64 overrides (plus null booleans & advanced NMS/fusion/IoU options).
    let o2m_opts = cstr(
        r#"{"preset":"fast","head":"o2m","imgsz":64,"conf":0.01,"max_det":8,"fusion":"vote","score":"consensus","nms_kind":"diou","iou_alpha":0.0,"iou_rank_blend":0.25,"multi_label":true,"conf_inclusive":null,"detailed_timing":true}"#,
    );
    let mut p_o2m: *mut FoloPrediction = ptr::null_mut();
    assert_eq!(
        unsafe {
            folo_detector_predict_rgb(
                det,
                wide.data.as_ptr(),
                wide.data.len(),
                96,
                64,
                o2m_opts.as_ptr(),
                &mut p_o2m,
            )
        },
        FoloStatus::Ok.code()
    );
    let j_o2m = borrow_json(unsafe { &*p_o2m }.json);
    assert_eq!(j_o2m["effective"]["head"], "o2m");
    assert_eq!(j_o2m["effective"]["imgsz"], 64);
    assert_eq!(j_o2m["effective"]["fusion"], "vote");
    assert_eq!(j_o2m["effective"]["score"], "consensus");
    assert_eq!(j_o2m["effective"]["nms_kind"], "diou");
    assert_eq!(j_o2m["effective"]["multi_label"], true);
    assert!((j_o2m["iou_rank_blend"].as_f64().unwrap() - 0.25).abs() < 1e-6);
    unsafe { folo_prediction_free(p_o2m) };

    // Also verify tagged-object nms_kind + iou_alpha on v2 iou_head checkpoint.
    let soft_opts = cstr(
        r#"{"preset":"fast","head":"o2m","imgsz":64,"conf":0.01,"nms_kind":{"kind":"soft_gaussian","sigma":0.4},"iou_alpha":0.5}"#,
    );
    let mut p_soft: *mut FoloPrediction = ptr::null_mut();
    assert_eq!(
        unsafe {
            folo_detector_predict_rgb(
                det,
                wide.data.as_ptr(),
                wide.data.len(),
                96,
                64,
                soft_opts.as_ptr(),
                &mut p_soft,
            )
        },
        FoloStatus::Ok.code()
    );
    assert_eq!(borrow_json(unsafe { &*p_soft }.json)["effective"]["nms_kind"], "soft_gaussian");
    unsafe { folo_prediction_free(p_soft) };

    // 2. Subsequent info_json(), default predict(NULL), and profile_file(NULL) MUST see restored o2o head and default imgsz=96!
    assert_eq!(unsafe { folo_detector_info_json(det, &mut info_ptr) }, FoloStatus::Ok.code());
    let info_after = take_json(info_ptr);
    assert_eq!(info_after["head_mode"], "o2o", "head_mode must be restored after o2m override");
    assert_eq!(info_after["checkpoint_profile"], "o2o");

    let mut p_def: *mut FoloPrediction = ptr::null_mut();
    assert_eq!(
        unsafe {
            folo_detector_predict_rgb(
                det,
                wide.data.as_ptr(),
                wide.data.len(),
                96,
                64,
                ptr::null(),
                &mut p_def,
            )
        },
        FoloStatus::Ok.code()
    );
    let j_def = borrow_json(unsafe { &*p_def }.json);
    assert_eq!(j_def["effective"]["head"], "o2o", "NULL options must not inherit previous head=o2m");
    assert_eq!(j_def["effective"]["imgsz"], 96, "NULL options must honor load-time imgsz=96");
    unsafe { folo_prediction_free(p_def) };

    // Profile after imgsz=64 predict must use default_imgsz=96 (not leaked 64) and o2o head.
    let prof_opts = cstr(r#"{"warmup":0,"repeats":1}"#);
    let mut prof_ptr: *mut c_char = ptr::null_mut();
    assert_eq!(
        unsafe { folo_detector_profile_file(det, ptr::null(), prof_opts.as_ptr(), &mut prof_ptr) },
        FoloStatus::Ok.code()
    );
    let prof = take_json(prof_ptr);
    assert_eq!(prof["presets"][0]["effective"]["imgsz"], 96);
    assert_eq!(prof["presets"][0]["effective"]["head"], "o2o");

    // 3. Mixed-aspect-ratio batch parity vs Predictor::predict_batch.
    let views = [
        FoloImageView {
            data: wide.data.as_ptr(),
            data_len: wide.data.len(),
            width: wide.width,
            height: wide.height,
            channels: 3,
            stride_bytes: 0,
        },
        FoloImageView {
            data: tall.data.as_ptr(),
            data_len: tall.data.len(),
            width: tall.width,
            height: tall.height,
            channels: 3,
            stride_bytes: 0,
        },
    ];
    let batch_opts = cstr(r#"{"preset":"fast","conf":0.01,"max_det":8,"imgsz":64}"#);
    let mut batch: *mut FoloBatchPrediction = ptr::null_mut();
    assert_eq!(
        unsafe { folo_detector_predict_batch_rgb(det, views.as_ptr(), 2, batch_opts.as_ptr(), &mut batch) },
        FoloStatus::Ok.code()
    );
    let ref_det = Detector::open(&weights).unwrap();
    let cp = ref_det.checkpoint_profile();
    let ov = PresetOverrides { conf: Some(0.01), max_det: Some(8), imgsz: Some(64), ..Default::default() };
    let resolved = resolve_inference(&cp, Some(InferencePreset::Fast), InferenceTask::Predict, &ov).unwrap();
    let ref_preds =
        Predictor::from_resolved(ref_det, &resolved).unwrap().predict_batch(&[wide, tall]).unwrap();
    let b = unsafe { &*batch };
    assert_eq!(b.count, 2);
    let items = unsafe { std::slice::from_raw_parts(b.items, b.count) };
    assert_pred_matches_rust(&items[0], &ref_preds[0]);
    assert_pred_matches_rust(&items[1], &ref_preds[1]);

    unsafe {
        folo_batch_prediction_free(batch);
        folo_detector_free(det);
    }
}
