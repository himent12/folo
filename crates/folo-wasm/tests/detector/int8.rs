//! Quantized int8 `.folo` loading, `DetectorInfo` reporting/fallback behavior, and CPU inference parity
//! against `folo_vision::Predictor` for both `folo-*` (v1) and `folo2-*` (v2-Iso).

use std::collections::BTreeMap;

use folo_core::Tensor;
use folo_data::{Letterbox, LetterboxOptions, PAD_VALUE};
use folo_nn::io::{ModelFile, Purpose, save_weights};
use folo_vision::model::quant::{META_KEY, Method, calibrate, calibrate_v2};
use folo_vision::{FoloModel, FoloV2Model};
use folo_wasm::detector::rgba_to_image;
use folo_wasm::{Backend, BackendChoice, DetectOptions, Detector, LoadOptions, Precision};

use super::{
    assert_modes_match_predictor, cached_bytes, default_opts, folo2_bytes, folo2_iou_bytes, folo2_o2o_bytes,
    has_box_exact, has_gpu, load_with_imgsz, make_predictor, model_bytes, rgba, save_to_bytes,
    tile_opts_from, tta_opts_from,
};

fn calib_inputs() -> Vec<Tensor> {
    let (w, h) = (160, 128);
    let rgb = rgba_to_image(&rgba(w, h), w, h).unwrap();
    let lb = Letterbox::compute(w, h, 128, 128, &LetterboxOptions { stride: Some(32), ..Default::default() });
    let [ow, oh] = lb.out.map(|v| v as usize);
    let mut buf = vec![0.0f32; 3 * ow * oh];
    lb.apply_planar_f32(&rgb, PAD_VALUE, 1.0 / 255.0, &mut buf);
    vec![Tensor::from_vec(buf, [1, 3, oh, ow]).unwrap()]
}

fn quantize_folo1() -> Vec<u8> {
    let file = ModelFile::from_bytes(model_bytes()).unwrap();
    let (mut m, _) = FoloModel::from_file(&file, Purpose::Inference).unwrap();
    m.fuse().unwrap();
    let inputs = calib_inputs();
    let cal = calibrate(&m, || inputs.iter().cloned().map(Ok), Method::MinMax).unwrap();
    m.set_int8(Some(cal)).unwrap();
    save_to_bytes("wasm-int8-v1", "m1-int8.folo", |p| m.save(p).unwrap())
}

fn quantize_folo2(raw: Vec<u8>, tag: &str) -> Vec<u8> {
    let file = ModelFile::from_bytes(raw).unwrap();
    let (mut m, _) = FoloV2Model::from_file(&file, Purpose::Inference).unwrap();
    m.fuse().unwrap();
    let inputs = calib_inputs();
    let cal = calibrate_v2(&m, || inputs.iter().cloned().map(Ok), Method::MinMax).unwrap();
    m.set_int8(Some(cal)).unwrap();
    save_to_bytes(tag, "m2-int8.folo", |p| m.save(p).unwrap())
}

cached_bytes!(folo1_int8_bytes, quantize_folo1());
cached_bytes!(folo2_int8_bytes, quantize_folo2(folo2_bytes(), "wasm-int8-v2"));
cached_bytes!(folo2_iou_int8_bytes, quantize_folo2(folo2_iou_bytes(), "wasm-int8-v2-iou"));
cached_bytes!(folo2_o2o_int8_bytes, quantize_folo2(folo2_o2o_bytes(), "wasm-int8-v2-o2o"));

/// Write a valid `.folo` file whose `folo.quant` metadata JSON is malformed, to test error vs fallback paths.
fn corrupt_quant_bytes() -> Vec<u8> {
    let file = ModelFile::from_bytes(model_bytes()).unwrap();
    let (mut m, _) = FoloModel::from_file(&file, Purpose::Inference).unwrap();
    m.fuse().unwrap();
    let mut meta = m.metadata().unwrap();
    meta.extra.insert(META_KEY.to_string(), "{not-valid-calibration-json".to_string());
    save_to_bytes("wasm-int8-corrupt", "corrupt-int8.folo", |p| save_weights(p, &meta, &m).unwrap())
}

#[test]
fn int8_folo1_and_folo2_match_predictor_across_single_tiled_tta() {
    let (w, h) = (160, 128);
    let img = rgba(w, h);
    let rgb = rgba_to_image(&img, w, h).unwrap();
    let opts = default_opts();

    for (label, bytes, want_family, want_arch, want_head, want_o2o, want_iou) in [
        ("folo1-int8", folo1_int8_bytes(), "folo", "folo-n", "o2m", false, false),
        ("folo2-int8", folo2_int8_bytes(), "folo2", "folo2-n", "o2m", false, false),
        ("folo2-iou-int8", folo2_iou_int8_bytes(), "folo2", "folo2-n", "o2m", false, true),
        ("folo2-o2o-int8", folo2_o2o_int8_bytes(), "folo2", "folo2-n", "o2o", true, false),
    ] {
        // Explicit `precision: "int8"` on CPU.
        let det = load_with_imgsz(bytes.clone(), BackendChoice::Cpu, Some(Precision::Int8), 128).unwrap();
        let info = det.info();
        assert_eq!(
            (
                info.backend,
                info.precision,
                info.precision_fallback.is_none(),
                info.fallback.is_none(),
                info.family.as_str(),
                info.arch.as_str(),
                info.head_mode.as_str(),
                info.has_o2o,
                info.has_iou_head,
            ),
            (
                Backend::Cpu,
                Precision::Int8,
                true,
                true,
                want_family,
                want_arch,
                want_head,
                want_o2o,
                want_iou
            ),
            "{label}: DetectorInfo mismatch"
        );

        // Omitted `precision` on CPU auto-activates `int8`; explicit `int8` on `auto` targets CPU directly.
        let det_auto_cpu = load_with_imgsz(bytes.clone(), BackendChoice::Cpu, None, 128).unwrap();
        assert_eq!(
            (det_auto_cpu.info().precision, det_auto_cpu.info().precision_fallback),
            (Precision::Int8, None)
        );
        let det_auto_b =
            load_with_imgsz(bytes.clone(), BackendChoice::Auto, Some(Precision::Int8), 128).unwrap();
        let ai = det_auto_b.info();
        assert_eq!(
            (ai.backend, ai.precision, ai.precision_fallback.is_none()),
            (Backend::Cpu, Precision::Int8, true)
        );
        assert!(ai.fallback.as_deref().is_some_and(|s| s.contains("CPU")), "{label}: {ai:?}");

        let p = make_predictor(bytes.clone(), false, true, 128, &opts);
        let (single, tiled, tta) =
            assert_modes_match_predictor(label, &det, &p, &img, &rgb, w, h, &opts, 112, &[0.75, 1.0], true);
        assert_eq!(
            pollster::block_on(det_auto_cpu.detect(&img, w, h, opts.clone())).unwrap().response.boxes,
            single
        );
        assert_eq!(
            pollster::block_on(det_auto_b.detect(&img, w, h, opts.clone())).unwrap().response.boxes,
            single
        );

        // Combined int8 + perClassConf + confInclusive parity across single, tiled, and TTA.
        assert!(!tiled.is_empty() && !tta.is_empty(), "{label}: tiled/TTA int8 tests need detections");
        let boundaries = [
            ("single", &single[single.len() / 2]),
            ("tiled", &tiled[tiled.len() / 2]),
            ("TTA", &tta[tta.len() / 2]),
        ];
        for (mode, boundary) in boundaries {
            let pc = BTreeMap::from([(boundary.class, boundary.score), ((boundary.class + 1) % 3, 0.9999)]);
            let mut pair = Vec::with_capacity(2);
            for conf_inclusive in [false, true] {
                let cal_opts =
                    DetectOptions { conf: 0.5, per_class_conf: Some(pc.clone()), conf_inclusive, ..opts };
                let p_cal = make_predictor(bytes.clone(), false, true, 128, &cal_opts);
                let (got, want) = match mode {
                    "single" => (
                        pollster::block_on(det.detect(&img, w, h, cal_opts)).unwrap().response.boxes,
                        p_cal.predict(&rgb).unwrap().scored_boxes(p_cal.classes()),
                    ),
                    "tiled" => {
                        let to = tile_opts_from(&cal_opts, 112);
                        (
                            pollster::block_on(det.detect_tiled(&img, w, h, to.clone()))
                                .unwrap()
                                .response
                                .boxes,
                            p_cal
                                .predict_tiled(&rgb, &to.to_tile_config().unwrap())
                                .unwrap()
                                .scored_boxes(p_cal.classes()),
                        )
                    }
                    _ => {
                        let ao = tta_opts_from(&cal_opts, vec![0.75, 1.0]);
                        (
                            pollster::block_on(det.detect_tta(&img, w, h, ao.clone()))
                                .unwrap()
                                .response
                                .boxes,
                            p_cal
                                .predict_tta(&rgb, &ao.to_tta_config().unwrap())
                                .unwrap()
                                .scored_boxes(p_cal.classes()),
                        )
                    }
                };
                assert_eq!(got, want, "{label}: int8 + perClassConf + confInclusive={conf_inclusive} {mode}");
                pair.push(got);
            }
            assert!(!has_box_exact(&pair[0], boundary), "{label}: {mode} strict `>` must exclude boundary");
            assert!(has_box_exact(&pair[1], boundary), "{label}: {mode} inclusive `>=` must keep boundary");
        }
    }
}

#[test]
fn int8_precision_overrides_fallbacks_and_errors() {
    let (q_bytes, plain_bytes, corrupt_bytes) = (folo1_int8_bytes(), model_bytes(), corrupt_quant_bytes());

    let f32_det = load_with_imgsz(q_bytes.clone(), BackendChoice::Cpu, Some(Precision::F32), 128).unwrap();
    assert_eq!((f32_det.info().precision, f32_det.info().precision_fallback), (Precision::F32, None));

    for backend in [BackendChoice::Cpu, BackendChoice::Auto] {
        let err = load_with_imgsz(plain_bytes.clone(), backend, Some(Precision::Int8), 128)
            .err()
            .expect("unquantized file must fail explicit int8");
        assert!(err.contains(META_KEY), "expected `{META_KEY}` in error, got: {err}");
    }

    assert!(load_with_imgsz(corrupt_bytes.clone(), BackendChoice::Cpu, Some(Precision::Int8), 128).is_err());
    let fb_info = load_with_imgsz(corrupt_bytes, BackendChoice::Cpu, None, 128).unwrap().info();
    assert_eq!(fb_info.precision, Precision::F32);
    assert!(fb_info.precision_fallback.as_deref().is_some_and(|w| w.contains("int8")), "{fb_info:?}");

    if has_gpu() {
        let ginfo = load_with_imgsz(q_bytes.clone(), BackendChoice::Webgpu, Some(Precision::Int8), 128)
            .unwrap()
            .info();
        assert_eq!((ginfo.backend, ginfo.precision), (Backend::Webgpu, Precision::F32));
        assert!(
            ginfo.precision_fallback.as_deref().is_some_and(|w| w.contains("CPU") && w.contains("WebGPU")),
            "{ginfo:?}"
        );

        let auto_gpu = pollster::block_on(Detector::load(
            q_bytes,
            LoadOptions {
                backend: BackendChoice::Auto,
                model_id: Some("m_q".into()),
                imgsz: Some(128),
                precision: None,
            },
        ))
        .unwrap();
        assert_eq!(
            (auto_gpu.backend(), auto_gpu.info().precision, auto_gpu.info().precision_fallback),
            (Backend::Webgpu, Precision::F32, None)
        );
    }
}
