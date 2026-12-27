//! Synthetic v1/v2 parity, RGB/RGBA/strided/batch inference, preset overrides, and profiling tests.

use std::ptr;

use folo_data::{Image, ImageFormat, write_image};
use folo_ffi::{
    FoloDetector, FoloImageView, FoloStatus, folo_detector_load, folo_detector_predict_batch_files,
    folo_detector_predict_batch_rgb, folo_detector_predict_image, folo_detector_predict_rgba,
    folo_detector_profile_rgb, folo_prediction_free,
};
use folo_test_support::TestDir;
use folo_vision::preset::{InferencePreset, InferenceTask, PresetOverrides, resolve_inference};
use folo_vision::{Detector, Predictor};

use crate::{
    OwnedPtr, assert_pred_matches_rust, borrow_json, cstr, export, info_json, load, output, owned_batch,
    path_cstr, predict_file, predict_rgb, profile_file_json, rgb_view, rust_ref_pred, save_tiny_v1,
    save_tiny_v2, save_tiny_v2_o2o_iou, synthetic_rgb_image, take_json,
};

#[test]
fn v1_and_v2_exact_parity_across_file_rgb_rgba_strided_and_batches() {
    let dir = TestDir::new("ffi-predict-parity");
    let img_a = synthetic_rgb_image(96, 64);
    let img_b = synthetic_rgb_image(96, 64);
    let (path_a, path_b) = (dir.join("a.png"), dir.join("b.png"));
    write_image(&img_a, &path_a, ImageFormat::Png).unwrap();
    write_image(&img_b, &path_b, ImageFormat::Png).unwrap();

    for (tag, is_v2) in [("v1", false), ("v2", true)] {
        let weights = dir.join(format!("{tag}.folo"));
        let classes = vec!["red".into(), "green".into(), "blue".into()];
        if is_v2 {
            save_tiny_v2(&weights, classes, 64, false);
        } else {
            save_tiny_v1(&weights, classes, 64, false);
        }

        let det = load(&weights, cr#"{"device":"cpu","precision":"f32"}"#);
        let info = info_json(det.as_ptr());
        assert_eq!(info["family"], if is_v2 { "folo2" } else { "folo" });
        assert_eq!(info["task"], "detect");
        assert_eq!(info["device"], "cpu");
        assert_eq!(info["precision"], "f32");
        assert_eq!(info["checkpoint_profile"], "custom_o2m");
        assert_eq!(info["classes"].as_array().unwrap().len(), 3);

        let pa_c = path_cstr(&path_a);
        let pb_c = path_cstr(&path_b);
        let mut rgba = Vec::with_capacity((img_a.width * img_a.height * 4) as usize);
        for rgb in img_a.data.as_chunks::<3>().0 {
            rgba.extend_from_slice(&[rgb[0], rgb[1], rgb[2], 123]);
        }

        for (preset_name, preset_enum) in [
            ("fast", InferencePreset::Fast),
            ("balanced", InferencePreset::Balanced),
            ("accurate", InferencePreset::Accurate),
        ] {
            let ov = PresetOverrides { conf: Some(0.01), max_det: Some(10), ..Default::default() };
            let ref_pred = rust_ref_pred(&weights, &img_a, preset_enum, &ov);
            let opts = cstr(&format!(r#"{{"preset":"{preset_name}","conf":0.01,"max_det":10}}"#));

            assert_pred_matches_rust(predict_file(det.as_ptr(), &pa_c, &opts).get(), &ref_pred);
            assert_pred_matches_rust(predict_rgb(det.as_ptr(), &img_a, Some(&opts)).get(), &ref_pred);
            let pred_rgba = OwnedPtr::new(
                output(|out| unsafe {
                    folo_detector_predict_rgba(
                        det.as_ptr(),
                        rgba.as_ptr(),
                        rgba.len(),
                        img_a.width,
                        img_a.height,
                        opts.as_ptr(),
                        out,
                    )
                }),
                folo_prediction_free,
            );
            assert_pred_matches_rust(pred_rgba.get(), &ref_pred);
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
        let ref_sq = rust_ref_pred(&weights, &img_a, InferencePreset::Fast, &ov_sq);
        let pred_strided = OwnedPtr::new(
            output(|out| unsafe {
                folo_detector_predict_image(det.as_ptr(), &view, fast_opts.as_ptr(), out)
            }),
            folo_prediction_free,
        );
        assert_pred_matches_rust(pred_strided.get(), &ref_sq);

        // 5. Batch files and batch RGB (including empty batch count == 0)
        let path_ptrs = [pa_c.as_ptr(), pb_c.as_ptr()];
        let batch_f = owned_batch(output(|out| unsafe {
            folo_detector_predict_batch_files(det.as_ptr(), path_ptrs.as_ptr(), 2, fast_opts.as_ptr(), out)
        }));
        let bf = batch_f.get();
        assert_eq!(bf.count, 2);
        let items = unsafe { std::slice::from_raw_parts(bf.items, bf.count) };
        assert_pred_matches_rust(&items[0], &ref_sq);
        assert_pred_matches_rust(&items[1], &ref_sq);
        assert_eq!(borrow_json(bf.json)["count"], 2);

        let views = [rgb_view(&img_a), rgb_view(&img_b)];
        let batch_rgb = owned_batch(output(|out| unsafe {
            folo_detector_predict_batch_rgb(det.as_ptr(), views.as_ptr(), 2, fast_opts.as_ptr(), out)
        }));
        assert_eq!(batch_rgb.get().count, 2);

        let empty_batch = owned_batch(output(|out| unsafe {
            folo_detector_predict_batch_rgb(det.as_ptr(), ptr::null(), 0, ptr::null(), out)
        }));
        assert_eq!((empty_batch.get().count, empty_batch.get().items.is_null()), (0, true));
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

    let det = load(&weights, cr#"{"device":"cpu","precision":"f16"}"#);
    let info = info_json(det.as_ptr());
    assert_eq!(info["precision"], "f32");
    assert!(info["precision_fallback"].as_str().is_some());

    // Call 1 with high per_class_conf & conf_inclusive & square rect=false
    let custom_opts = cstr(
        r#"{"preset":"fast","conf":0.99,"per_class_conf":{"0":0.99},"conf_inclusive":true,"rect":false}"#,
    );
    assert_eq!(
        borrow_json(predict_rgb(det.as_ptr(), &img, Some(&custom_opts)).get().json)["effective"]["rect"],
        false
    );

    // Call 2 with NULL options must reset to default preset=balanced, conf=0.25, rect=true
    let p2 = predict_rgb(det.as_ptr(), &img, None);
    let eff2 = borrow_json(p2.get().json)["effective"].clone();
    assert_eq!(eff2["preset"], "balanced");
    assert_eq!(eff2["rect"], true);
    assert!((eff2["conf"].as_f64().unwrap() - 0.25).abs() < 1e-6);

    // Profile with synthetic probe (NULL path) and explicit warmup/repeats/budget_ms
    let prof_opts = cstr(r#"{"budget_ms":500.0,"warmup":1,"repeats":2,"imgsz":64}"#);
    let rep = profile_file_json(det.as_ptr(), None, &prof_opts);
    assert_eq!(rep["probe_source"], "synthetic");
    assert_eq!(rep["meets_budget"], true);
    assert_eq!(rep["presets"].as_array().unwrap().len(), 3);
    assert!(matches!(rep["recommended"].as_str(), Some("fast" | "balanced" | "accurate")));

    // Profile with real image file and override_preset
    let prof_ov = cstr(r#"{"override_preset":"fast","warmup":0,"repeats":2,"imgsz":64}"#);
    let p_c = path_cstr(&img_path);
    let rep2 = profile_file_json(det.as_ptr(), Some(&p_c), &prof_ov);
    assert_eq!(rep2["probe_source"], "image");
    assert_eq!(rep2["selected"], "fast");
    assert_eq!(rep2["overridden"], true);

    // Profile via raw RGB buffer and via NULL synthetic RGB shortcut
    let rep_rgb = take_json(output(|out| unsafe {
        folo_detector_profile_rgb(
            det.as_ptr(),
            img.data.as_ptr(),
            img.data.len(),
            64,
            64,
            prof_ov.as_ptr(),
            out,
        )
    }));
    assert_eq!(rep_rgb["probe_source"], "image");
    let rep_syn = take_json(output(|out| unsafe {
        folo_detector_profile_rgb(det.as_ptr(), ptr::null(), 0, 0, 0, prof_ov.as_ptr(), out)
    }));
    assert_eq!(rep_syn["probe_source"], "synthetic");

    // Requesting int8 on an unquantized checkpoint fails cleanly with InvalidWeights
    let (w_c, int8_opts) = (path_cstr(&weights), cstr(r#"{"device":"cpu","precision":"int8"}"#));
    let mut det_i8: *mut FoloDetector = ptr::null_mut();
    assert_eq!(
        unsafe { folo_detector_load(w_c.as_ptr(), int8_opts.as_ptr(), &mut det_i8) },
        FoloStatus::InvalidWeights.code()
    );
    assert!(det_i8.is_null());
}

#[test]
fn int8_quantized_checkpoint_loads_and_matches_rust_open_int8() {
    use folo_core::{Tensor, rng::Rng};
    use folo_nn::Module;
    use folo_vision::model::quant::{Method, calibrate};
    use folo_vision::model::{FoloModel, ModelConfig};

    let dir = TestDir::new("ffi-int8");
    let qpath = dir.join("quant-n.folo");
    let mut m = FoloModel::with_rng(ModelConfig::new("n", 2).unwrap(), &mut Rng::seed(31)).unwrap();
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
    let ov = PresetOverrides { conf: Some(0.01), max_det: Some(10), ..Default::default() };
    let resolved = resolve_inference(
        &ref_det.checkpoint_profile(),
        Some(InferencePreset::Fast),
        InferenceTask::Predict,
        &ov,
    )
    .unwrap();
    let ref_pred = Predictor::from_resolved(ref_det, &resolved).unwrap().predict(&img).unwrap();

    let det = load(&qpath, cr#"{"device":"cpu","precision":"int8"}"#);
    let info = info_json(det.as_ptr());
    assert_eq!(info["precision"], "int8");
    assert_eq!(info["is_int8"], true);

    let pred_opts = cstr(r#"{"preset":"fast","conf":0.01,"max_det":10}"#);
    assert_pred_matches_rust(predict_rgb(det.as_ptr(), &img, Some(&pred_opts)).get(), &ref_pred);

    // Exporting an int8-calibrated checkpoint to folo-f16 strips stale folo.quant metadata.
    let f16_dst = dir.join("quant-n-f16.folo");
    assert_eq!(export(&qpath, "folo-f16", &f16_dst, None, None), FoloStatus::Ok.code());
    let f16_file = folo_nn::io::ModelFile::open(&f16_dst).unwrap();
    assert!(
        !f16_file.metadata().extra.contains_key(folo_vision::model::quant::META_KEY),
        "folo-f16 export must strip folo.quant calibration metadata"
    );
}

#[test]
fn o2o_head_override_does_not_leak_and_advanced_v2_options_and_mixed_batches_match() {
    let dir = TestDir::new("ffi-o2o-and-advanced");
    let weights = dir.join("v2-o2o-iou.folo");
    save_tiny_v2_o2o_iou(&weights, vec!["alpha".into(), "beta".into()], 64);

    let (wide, tall) = (synthetic_rgb_image(96, 64), synthetic_rgb_image(64, 96));

    // Load with an explicit default imgsz override (96 vs model's 64) and null tensor_cores.
    let load_opts = cstr(r#"{"device":"cpu","precision":"f32","imgsz":96,"tensor_cores":null}"#);
    let det = load(&weights, &load_opts);
    let info = info_json(det.as_ptr());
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
    let p_o2m = predict_rgb(det.as_ptr(), &wide, Some(&o2m_opts));
    let j_o2m = borrow_json(p_o2m.get().json);
    for (k, want) in [
        ("head", serde_json::json!("o2m")),
        ("imgsz", serde_json::json!(64)),
        ("fusion", serde_json::json!("vote")),
        ("score", serde_json::json!("consensus")),
        ("nms_kind", serde_json::json!("diou")),
        ("multi_label", serde_json::json!(true)),
    ] {
        assert_eq!(j_o2m["effective"][k], want, "{k}");
    }
    assert!((j_o2m["iou_rank_blend"].as_f64().unwrap() - 0.25).abs() < 1e-6);

    // Also verify tagged-object nms_kind + iou_alpha on v2 iou_head checkpoint.
    let soft_opts = cstr(
        r#"{"preset":"fast","head":"o2m","imgsz":64,"conf":0.01,"nms_kind":{"kind":"soft_gaussian","sigma":0.4},"iou_alpha":0.5}"#,
    );
    assert_eq!(
        borrow_json(predict_rgb(det.as_ptr(), &wide, Some(&soft_opts)).get().json)["effective"]["nms_kind"],
        "soft_gaussian"
    );

    // 2. Subsequent info_json(), default predict(NULL), and profile_file(NULL) MUST see restored o2o head and default imgsz=96!
    let info_after = info_json(det.as_ptr());
    assert_eq!(info_after["head_mode"], "o2o", "head_mode must be restored after o2m override");
    assert_eq!(info_after["checkpoint_profile"], "o2o");

    let j_def = borrow_json(predict_rgb(det.as_ptr(), &wide, None).get().json);
    assert_eq!(j_def["effective"]["head"], "o2o", "NULL options must not inherit previous head=o2m");
    assert_eq!(j_def["effective"]["imgsz"], 96, "NULL options must honor load-time imgsz=96");

    // Profile after imgsz=64 predict must use default_imgsz=96 (not leaked 64) and o2o head.
    let prof = profile_file_json(det.as_ptr(), None, &cstr(r#"{"warmup":0,"repeats":1}"#));
    assert_eq!(prof["presets"][0]["effective"]["imgsz"], 96);
    assert_eq!(prof["presets"][0]["effective"]["head"], "o2o");

    // 3. Mixed-aspect-ratio batch parity vs Predictor::predict_batch.
    let views = [rgb_view(&wide), rgb_view(&tall)];
    let batch_opts = cstr(r#"{"preset":"fast","conf":0.01,"max_det":8,"imgsz":64}"#);
    let batch = owned_batch(output(|out| unsafe {
        folo_detector_predict_batch_rgb(det.as_ptr(), views.as_ptr(), 2, batch_opts.as_ptr(), out)
    }));
    let ref_det = Detector::open(&weights).unwrap();
    let ov = PresetOverrides { conf: Some(0.01), max_det: Some(8), imgsz: Some(64), ..Default::default() };
    let resolved = resolve_inference(
        &ref_det.checkpoint_profile(),
        Some(InferencePreset::Fast),
        InferenceTask::Predict,
        &ov,
    )
    .unwrap();
    let ref_preds =
        Predictor::from_resolved(ref_det, &resolved).unwrap().predict_batch(&[wide, tall]).unwrap();
    let b = batch.get();
    assert_eq!(b.count, 2);
    let items = unsafe { std::slice::from_raw_parts(b.items, b.count) };
    assert_pred_matches_rust(&items[0], &ref_preds[0]);
    assert_pred_matches_rust(&items[1], &ref_preds[1]);
}
