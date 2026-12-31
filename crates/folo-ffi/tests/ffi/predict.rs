//! Synthetic v1/v2 parity, RGB/RGBA/strided/batch inference, preset overrides, and profiling tests.

use std::ptr;

use crate::{
    PRESETS, WARM_UP_MOMENTUM, assert_fields, assert_pred_matches_rust, borrow_json, cstr, export, info_json,
    load, path_cstr, predict_batch_files, predict_batch_rgb, predict_file, predict_image, predict_rgb,
    predict_rgba, profile_file_json, profile_rgb_json, rgb_view, rust_predictor, rust_ref_pred, save_tiny,
    save_tiny_v1, save_tiny_v2_o2o_iou, synthetic_rgb_image, warm_up,
};
use folo_data::{Image, ImageFormat, write_image};
use folo_ffi::{
    FoloDetector, FoloImageView, FoloStatus, folo_detector_load, folo_detector_predict_batch_rgb,
};
use folo_test_support::TestDir;
use folo_vision::preset::{InferencePreset, PresetOverrides};

#[test]
fn v1_and_v2_exact_parity_across_file_rgb_rgba_strided_and_batches() {
    let dir = TestDir::new("ffi-predict-parity");
    let (img_a, img_b) = (synthetic_rgb_image(96, 64), synthetic_rgb_image(96, 64));
    let (path_a, path_b) = (dir.join("a.png"), dir.join("b.png"));
    write_image(&img_a, &path_a, ImageFormat::Png).unwrap();
    write_image(&img_b, &path_b, ImageFormat::Png).unwrap();

    for (tag, is_v2) in [("v1", false), ("v2", true)] {
        let weights = dir.join(format!("{tag}.folo"));
        save_tiny(is_v2, &weights, vec!["red".into(), "green".into(), "blue".into()], 64, false);

        let det = load(&weights, cr#"{"device":"cpu","precision":"f32"}"#);
        let info = info_json(det.as_ptr());
        assert_fields!(info; "family" => if is_v2 { "folo2" } else { "folo" }, "task" => "detect", "device" => "cpu", "precision" => "f32", "checkpoint_profile" => "custom_o2m");
        assert_eq!(info["classes"].as_array().unwrap().len(), 3);

        let (pa_c, pb_c) = (path_cstr(&path_a), path_cstr(&path_b));
        let rgba: Vec<u8> =
            img_a.data.as_chunks::<3>().0.iter().flat_map(|rgb| [rgb[0], rgb[1], rgb[2], 123]).collect();

        for (preset_name, preset_enum) in PRESETS {
            let ov = PresetOverrides { conf: Some(0.01), max_det: Some(10), ..Default::default() };
            let ref_pred = rust_ref_pred(&weights, &img_a, preset_enum, &ov);
            let opts = cstr(&format!(r#"{{"preset":"{preset_name}","conf":0.01,"max_det":10}}"#));
            assert_pred_matches_rust(predict_file(det.as_ptr(), &pa_c, &opts).get(), &ref_pred);
            assert_pred_matches_rust(predict_rgb(det.as_ptr(), &img_a, Some(&opts)).get(), &ref_pred);
            assert_pred_matches_rust(
                predict_rgba(det.as_ptr(), &rgba, img_a.width, img_a.height, &opts).get(),
                &ref_pred,
            );
        }

        // Strided FoloImageView parity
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
        let ref_sq = rust_ref_pred(
            &weights,
            &img_a,
            InferencePreset::Fast,
            &PresetOverrides { conf: Some(0.01), max_det: Some(8), rect: Some(false), ..Default::default() },
        );
        assert_pred_matches_rust(predict_image(det.as_ptr(), &view, &fast_opts).get(), &ref_sq);

        // Batch files and batch RGB (including empty batch count == 0)
        let batch_f = predict_batch_files(det.as_ptr(), &[pa_c.as_ptr(), pb_c.as_ptr()], &fast_opts);
        let bf = batch_f.get();
        assert_eq!(bf.count, 2);
        let items = unsafe { std::slice::from_raw_parts(bf.items, bf.count) };
        assert_pred_matches_rust(&items[0], &ref_sq);
        assert_pred_matches_rust(&items[1], &ref_sq);
        assert_eq!(borrow_json(bf.json)["count"], 2);

        assert_eq!(
            predict_batch_rgb(det.as_ptr(), Some(&[rgb_view(&img_a), rgb_view(&img_b)]), Some(&fast_opts))
                .get()
                .count,
            2
        );
        let empty = predict_batch_rgb(det.as_ptr(), None, None);
        assert_eq!((empty.get().count, empty.get().items.is_null()), (0, true));
        assert_eq!(borrow_json(empty.get().json)["results"], serde_json::json!([]));
    }
}

#[test]
fn filename_batch_keeps_order_across_decode_groups_and_matches_serial_pixels() {
    rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap().install(check_filename_batch_order);
}

fn check_filename_batch_order() {
    let dir = TestDir::new("ffi-batch-files");
    let weights = dir.join("tiny.folo");
    save_tiny_v1(&weights, vec!["object".into()], 64, false);
    let det = load(&weights, cr#"{"device":"cpu"}"#);
    let opts = cr#"{"preset":"fast","conf":0.01,"max_det":8,"rect":false}"#;
    let paths: Vec<_> = (0..9)
        .map(|i| {
            let path = dir.join(format!("{i}.data"));
            let format = if i % 2 == 0 { ImageFormat::Jpeg(90) } else { ImageFormat::Png };
            write_image(&synthetic_rgb_image(64 + i, 72 - i), &path, format).unwrap();
            path
        })
        .collect();
    let imgs: Vec<_> = paths.iter().map(|p| folo_data::read_image(p).unwrap()).collect();
    let ov = PresetOverrides { conf: Some(0.01), max_det: Some(8), rect: Some(false), ..Default::default() };
    let expected = rust_predictor(&weights, InferencePreset::Fast, &ov, false).predict_batch(&imgs).unwrap();
    let names: Vec<_> = paths.iter().map(|p| path_cstr(p)).collect();
    let ptrs: Vec<_> = names.iter().map(|p| p.as_ptr()).collect();
    let batch = predict_batch_files(det.as_ptr(), &ptrs, opts);
    let b = batch.get();
    assert_eq!(b.count, paths.len());
    let items = unsafe { std::slice::from_raw_parts(b.items, b.count) };
    let json = borrow_json(b.json);
    for (i, item) in items.iter().enumerate() {
        assert_eq!(assert_pred_matches_rust(item, &expected[i]), json["results"][i]);
        let t = item.timing;
        assert_eq!(t.total_ms, t.preprocess_ms + t.inference_ms + t.postprocess_ms);
    }
    assert_eq!(predict_batch_files(det.as_ptr(), &[], opts).get().count, 0);
}

/// The pixels of `img` with `channels` per pixel and `pad` bytes after each row, and their view.
fn caller_frame(img: &Image, channels: usize, pad: usize) -> (Vec<u8>, FoloImageView) {
    let stride = img.width as usize * channels + pad;
    let mut data: Vec<u8> = (0..stride * img.height as usize).map(|i| (i * 37 + 11) as u8).collect();
    for (row, src) in data.chunks_mut(stride).zip(img.data.chunks(img.width as usize * 3)) {
        for (px, rgb) in row.chunks_mut(channels).zip(src.as_chunks::<3>().0) {
            px[..3].copy_from_slice(rgb);
        }
    }
    let view = FoloImageView {
        data: data.as_ptr(),
        data_len: data.len(),
        width: img.width,
        height: img.height,
        channels: channels as u32,
        stride_bytes: if pad == 0 { 0 } else { stride },
    };
    (data, view)
}

#[test]
fn borrowed_frames_match_owned_images_across_layouts_threads_and_rejected_batches() {
    let dir = TestDir::new("ffi-borrowed-frames");
    let weights = dir.join("tiny.folo");
    save_tiny_v1(&weights, vec!["object".into()], 64, false);
    let det = load(&weights, cr#"{"device":"cpu"}"#);
    // Whole and fractional reductions, an enlargement and a single pixel, at a 64 px model input.
    let imgs = [(640, 360), (401, 303), (128, 256), (50, 40)].map(|(w, h)| synthetic_rgb_image(w, h));
    let imgs = [&imgs[..], &[Image::new(1, 1, [200, 30, 90])]].concat();

    let token = det.as_ptr().addr();
    std::thread::scope(|scope| {
        for (preset, name, edges) in [
            (InferencePreset::Fast, "fast", false),
            (InferencePreset::Balanced, "balanced", false),
            (InferencePreset::Accurate, "accurate", true),
        ] {
            let (weights, imgs) = (&weights, &imgs);
            scope.spawn(move || {
                let det: *const FoloDetector = ptr::without_provenance(token);
                let opts =
                    cstr(&format!(r#"{{"preset":"{name}","conf":0.01,"max_det":8,"refine_edges":{edges}}}"#));
                let ov = PresetOverrides {
                    conf: Some(0.01),
                    max_det: Some(8),
                    refine_edges: Some(edges),
                    ..Default::default()
                };
                let rust = rust_predictor(weights, preset, &ov, false);
                let (mut owned, mut frames) = (Vec::new(), Vec::new());
                for img in imgs {
                    let expected = rust.predict(img).unwrap();
                    let negative = img.data.iter().map(|v| !v).collect();
                    let negative = Image::from_raw(img.width, img.height, negative).unwrap();
                    // Otherwise the comparisons below would pass on any pixels.
                    assert_ne!(expected.detections, rust.predict(&negative).unwrap().detections);
                    let mut packed = None;
                    for (channels, pad) in [(3, 0), (3, 7), (4, 0), (4, 9)] {
                        let frame = caller_frame(img, channels, pad);
                        let mut json =
                            assert_pred_matches_rust(predict_image(det, &frame.1, &opts).get(), &expected);
                        json["timing"].take();
                        assert_eq!(&json, packed.get_or_insert_with(|| json.clone()));
                        frames.push(frame);
                        owned.push(img.clone());
                    }
                }
                let expected = rust.predict_batch(&owned).unwrap();
                let mut views: Vec<_> = frames.iter().map(|(_, view)| *view).collect();
                let batch = predict_batch_rgb(det, Some(&views), Some(&opts));
                let (b, json) = (batch.get(), borrow_json(batch.get().json));
                assert_eq!(b.count, expected.len());
                // SAFETY: The batch owns this many predictions until it drops.
                let items = unsafe { std::slice::from_raw_parts(b.items, b.count) };
                for (i, (item, expected)) in items.iter().zip(&expected).enumerate() {
                    assert_eq!(assert_pred_matches_rust(item, expected), json["results"][i]);
                }

                // A bad view after good ones rejects the batch and leaves the detector usable.
                views.push(FoloImageView { stride_bytes: 1, ..views[0] });
                let mut out = ptr::null_mut();
                // SAFETY: The handle, views, options and output slot live through the call.
                let status = unsafe {
                    folo_detector_predict_batch_rgb(det, views.as_ptr(), views.len(), opts.as_ptr(), &mut out)
                };
                assert_eq!((status, out.is_null()), (FoloStatus::InvalidImage.code(), true));
                predict_image(det, &views[0], &opts);
            });
        }
    });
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
    assert!(info["precision"] == "f32" && info["precision_fallback"].as_str().is_some());

    let custom_opts = cstr(
        r#"{"preset":"fast","conf":0.99,"per_class_conf":{"0":0.99},"conf_inclusive":true,"rect":false}"#,
    );
    assert_eq!(
        borrow_json(predict_rgb(det.as_ptr(), &img, Some(&custom_opts)).get().json)["effective"]["rect"],
        false
    );

    let eff2 = borrow_json(predict_rgb(det.as_ptr(), &img, None).get().json)["effective"].clone();
    assert!(
        eff2["preset"] == "balanced"
            && eff2["rect"] == true
            && (eff2["conf"].as_f64().unwrap() - 0.25).abs() < 1e-6
    );

    let rep = profile_file_json(
        det.as_ptr(),
        None,
        &cstr(r#"{"budget_ms":500.0,"warmup":1,"repeats":2,"imgsz":64}"#),
    );
    assert_fields!(rep; "probe_source" => "synthetic", "meets_budget" => true);
    assert_eq!(rep["presets"].as_array().unwrap().len(), 3);
    assert!(matches!(rep["recommended"].as_str(), Some("fast" | "balanced" | "accurate")));

    let prof_ov = cstr(r#"{"override_preset":"fast","warmup":0,"repeats":2,"imgsz":64}"#);
    let p_c = path_cstr(&img_path);
    let rep2 = profile_file_json(det.as_ptr(), Some(&p_c), &prof_ov);
    assert_fields!(rep2; "probe_source" => "image", "selected" => "fast", "overridden" => true);
    assert_eq!(profile_rgb_json(det.as_ptr(), Some(&img), &prof_ov)["probe_source"], "image");
    assert_eq!(profile_rgb_json(det.as_ptr(), None, &prof_ov)["probe_source"], "synthetic");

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
    let mut cfg = ModelConfig::new("n", 2).unwrap();
    cfg.bn_momentum = WARM_UP_MOMENTUM;
    let mut m = FoloModel::with_rng(cfg, &mut Rng::seed(31)).unwrap();
    warm_up(|x| m.forward(x));
    m.set_classes(vec!["a".into(), "b".into()]).unwrap();
    m.set_imgsz(64);
    m.eval();
    m.fuse().unwrap();
    let sample_t = Tensor::rand_uniform([1, 3, 64, 64], 0.0, 1.0, &mut Rng::seed(7));
    let cal = calibrate(&m, || std::iter::once(Ok(sample_t.clone())), Method::MinMax).unwrap();
    m.set_int8(Some(cal)).unwrap();
    m.save(&qpath).unwrap();

    let img = synthetic_rgb_image(200, 130);
    let ov = PresetOverrides { conf: Some(0.01), max_det: Some(10), ..Default::default() };
    let ref_pred = rust_predictor(&qpath, InferencePreset::Fast, &ov, true).predict(&img).unwrap();

    let det = load(&qpath, cr#"{"device":"cpu","precision":"int8"}"#);
    assert_fields!(info_json(det.as_ptr()); "precision" => "int8", "is_int8" => true);

    let pred_opts = cstr(r#"{"preset":"fast","conf":0.01,"max_det":10}"#);
    assert_pred_matches_rust(predict_rgb(det.as_ptr(), &img, Some(&pred_opts)).get(), &ref_pred);
    let (_rgba, view) = caller_frame(&img, 4, 5);
    assert_pred_matches_rust(predict_image(det.as_ptr(), &view, &pred_opts).get(), &ref_pred);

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

    let det = load(&weights, &cstr(r#"{"device":"cpu","precision":"f32","imgsz":96,"tensor_cores":null}"#));
    assert_fields!(info_json(det.as_ptr()); "head_mode" => "o2o", "has_o2o" => true, "has_iou_head" => true, "imgsz" => 96, "model_imgsz" => 64, "checkpoint_profile" => "o2o", "tensor_cores" => false);

    // 1. Call predict with head="o2m" and imgsz=64 overrides (plus null booleans & advanced NMS/fusion/IoU options).
    let o2m_opts = cstr(
        r#"{"preset":"fast","head":"o2m","imgsz":64,"conf":0.01,"max_det":8,"fusion":"vote","score":"consensus","nms_kind":"diou","iou_alpha":0.0,"iou_rank_blend":0.25,"multi_label":true,"conf_inclusive":null,"detailed_timing":true}"#,
    );
    let p_o2m = predict_rgb(det.as_ptr(), &wide, Some(&o2m_opts));
    let j_o2m = borrow_json(p_o2m.get().json);
    assert_fields!(j_o2m["effective"]; "head" => "o2m", "imgsz" => 64, "fusion" => "vote", "score" => "consensus", "nms_kind" => "diou", "multi_label" => true);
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
    assert_fields!(info_json(det.as_ptr()); "head_mode" => "o2o", "checkpoint_profile" => "o2o");
    assert_fields!(borrow_json(predict_rgb(det.as_ptr(), &wide, None).get().json)["effective"]; "head" => "o2o", "imgsz" => 96);
    let prof = profile_file_json(det.as_ptr(), None, &cstr(r#"{"warmup":0,"repeats":1}"#));
    assert_fields!(prof["presets"][0]["effective"]; "imgsz" => 96, "head" => "o2o");

    // 3. Mixed-aspect-ratio batch parity vs Predictor::predict_batch.
    let batch_opts = cstr(r#"{"preset":"fast","conf":0.01,"max_det":8,"imgsz":64}"#);
    let batch = predict_batch_rgb(det.as_ptr(), Some(&[rgb_view(&wide), rgb_view(&tall)]), Some(&batch_opts));
    let ov = PresetOverrides { conf: Some(0.01), max_det: Some(8), imgsz: Some(64), ..Default::default() };
    let ref_preds =
        rust_predictor(&weights, InferencePreset::Fast, &ov, false).predict_batch(&[wide, tall]).unwrap();
    let b = batch.get();
    assert_eq!(b.count, 2);
    let items = unsafe { std::slice::from_raw_parts(b.items, b.count) };
    assert_pred_matches_rust(&items[0], &ref_preds[0]);
    assert_pred_matches_rust(&items[1], &ref_preds[1]);
    let batch_json = borrow_json(b.json);
    let results = batch_json["results"].as_array().unwrap();
    assert_eq!(results.len(), items.len());
    for (row, item) in results.iter().zip(items) {
        assert_eq!(*row, borrow_json(item.json));
        assert_eq!(row["effective"], batch_json["effective"]);
    }
}
