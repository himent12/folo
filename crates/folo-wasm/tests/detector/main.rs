//! folo-wasm's detector, run natively: single-pass, SAHI tiled inference, and TTA on CPU against folo-vision's
//! `Predictor` (identical results), GPU paths (`download_async` readback) against the CPU paths, invalid
//! parameter rejection, repeated-frame scratch reuse, and JS options JSON parsing. The GPU tests skip without a
//! hardware adapter, like folo-vision's.

mod int8;
mod thresholds;

use folo_core::no_grad;
use folo_core::rng::Rng;
use folo_data::Image;
use folo_nn::Module;
use folo_nn::io::{ModelFile, Purpose};
use folo_test_support::TestDir;
use folo_vision::fusion::BoxFusion;
use folo_vision::model::HeadMode;
use folo_vision::{
    Detector as VisionDetector, FoloModel, FoloV2Config, FoloV2Model, ModelConfig, PredictConfig, Predictor,
    TileMergeMetric,
};
use folo_wasm::detector::rgba_to_image;
use folo_wasm::{
    Backend, BackendChoice, DetectOptions, Detector, LoadOptions, Precision, TileDetectOptions,
    TtaDetectOptions,
};

macro_rules! cached_bytes {
    ($name:ident, $init:expr) => {
        pub(crate) fn $name() -> Vec<u8> {
            static BYTES: std::sync::OnceLock<Vec<u8>> = std::sync::OnceLock::new();
            BYTES.get_or_init(|| $init).clone()
        }
    };
}
pub(crate) use cached_bytes;

pub(crate) fn save_to_bytes<F: FnOnce(&std::path::Path)>(tag: &str, name: &str, write: F) -> Vec<u8> {
    let dir = TestDir::new(tag);
    let path = dir.join(name);
    write(&path);
    std::fs::read(&path).unwrap()
}

fn zero_cls_biases(m: &impl Module) {
    let _g = no_grad();
    for t in m.named_tensors() {
        if ((t.name.starts_with("head.cls.") || t.name.starts_with("head.o2o."))
            && t.name.ends_with(".out.bias"))
            || (t.name.starts_with("head.o2o.") && t.name.ends_with(".cls.bias"))
        {
            t.tensor.copy_from(&t.tensor.zeros_like().unwrap()).unwrap();
        }
    }
}

// Random folo-n with zeroed class-output biases so trained priors don't suppress every score near 1e-4.
cached_bytes!(model_bytes, {
    let mut m = FoloModel::with_rng(ModelConfig::new("n", 3).unwrap(), &mut Rng::seed(7)).unwrap();
    m.set_classes(vec!["circle".into(), "square".into(), "triangle".into()]).unwrap();
    zero_cls_biases(&m);
    save_to_bytes("wasm-test", "m.folo", |p| m.save(p).unwrap())
});

fn make_folo2_model(head: HeadMode, iou_head: bool) -> Vec<u8> {
    let cfg = FoloV2Config::new("n", 3).unwrap().with_head(head).with_iou_head(iou_head);
    let mut m = FoloV2Model::with_rng(cfg, &mut Rng::seed(17)).unwrap();
    m.set_classes(vec!["circle".into(), "square".into(), "triangle".into()]).unwrap();
    zero_cls_biases(&m);
    save_to_bytes("wasm-v2-test", "m2.folo", |p| m.save(p).unwrap())
}

cached_bytes!(folo2_bytes, make_folo2_model(HeadMode::O2m, false));
cached_bytes!(folo2_iou_bytes, make_folo2_model(HeadMode::O2m, true));
cached_bytes!(folo2_o2o_bytes, make_folo2_model(HeadMode::O2o, false));

/// A smooth RGBA test pattern (alpha varies too: it must be ignored).
pub(crate) fn rgba(w: u32, h: u32) -> Vec<u8> {
    let mut v = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            v.extend_from_slice(&[
                (x * 255 / w) as u8,
                (y * 255 / h) as u8,
                ((x + y) % 256) as u8,
                (x % 7) as u8,
            ]);
        }
    }
    v
}

pub(crate) fn default_opts() -> DetectOptions {
    DetectOptions { conf: 0.3, iou: 0.7, max_det: 40, per_class_conf: None, conf_inclusive: false }
}

pub(crate) fn load_with_imgsz(
    bytes: Vec<u8>,
    backend: BackendChoice,
    precision: Option<Precision>,
    imgsz: u32,
) -> Result<Detector, String> {
    pollster::block_on(Detector::load(
        bytes,
        LoadOptions { backend, model_id: Some("m_test".into()), imgsz: Some(imgsz), precision },
    ))
}

fn load(bytes: Vec<u8>, backend: BackendChoice) -> Result<Detector, String> {
    load_with_imgsz(bytes, backend, Some(Precision::F32), 256)
}

pub(crate) fn make_predictor(
    bytes: Vec<u8>,
    gpu: bool,
    int8: bool,
    imgsz: u32,
    opts: &DetectOptions,
) -> Predictor {
    let file = ModelFile::from_bytes(bytes).unwrap();
    let mut m = if int8 {
        VisionDetector::from_file_int8(&file).unwrap()
    } else {
        let (mut m, _) = VisionDetector::from_file(&file, Purpose::Inference).unwrap();
        m.fuse().unwrap();
        if gpu {
            m.to_device(folo_gpu::init().unwrap()).unwrap();
        }
        m
    };
    let _ = &mut m;
    let cfg = PredictConfig {
        imgsz,
        conf: opts.conf,
        iou: opts.iou,
        max_det: opts.max_det,
        rect: true,
        head: None,
        ..PredictConfig::default()
    };
    let mut p = Predictor::from_detector(m, cfg).unwrap();
    if opts.per_class_conf.is_some() {
        p.set_per_class_conf(opts.per_class_conf.clone()).unwrap();
    }
    p.set_conf_inclusive(opts.conf_inclusive);
    p
}

pub(crate) fn tile_opts_from(opts: &DetectOptions, tile_size: u32) -> TileDetectOptions {
    TileDetectOptions {
        conf: opts.conf,
        iou: opts.iou,
        max_det: opts.max_det,
        per_class_conf: opts.per_class_conf.clone(),
        conf_inclusive: opts.conf_inclusive,
        tile_size: Some(tile_size),
        overlap: Some(0.25),
        full_image: true,
        tile_batch: 4,
        ..Default::default()
    }
}

pub(crate) fn tta_opts_from(opts: &DetectOptions, scales: Vec<f32>) -> TtaDetectOptions {
    TtaDetectOptions {
        conf: opts.conf,
        iou: opts.iou,
        max_det: opts.max_det,
        per_class_conf: opts.per_class_conf.clone(),
        conf_inclusive: opts.conf_inclusive,
        hflip: true,
        scales,
        ..Default::default()
    }
}

pub(crate) fn has_box_exact(boxes: &[folo_api::ScoredBox], b: &folo_api::ScoredBox) -> bool {
    boxes.iter().any(|x| x.class == b.class && x.score.to_bits() == b.score.to_bits())
}

/// Assert bit-for-bit parity of `det` against `pred` across single-pass, SAHI tiled, and TTA modes.
/// Returns `(single_boxes, tiled_boxes, tta_boxes)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn assert_modes_match_predictor(
    label: &str,
    det: &Detector,
    pred: &Predictor,
    img: &[u8],
    rgb: &Image,
    w: u32,
    h: u32,
    opts: &DetectOptions,
    tile_size: u32,
    scales: &[f32],
    require_non_empty: bool,
) -> (Vec<folo_api::ScoredBox>, Vec<folo_api::ScoredBox>, Vec<folo_api::ScoredBox>) {
    let got = pollster::block_on(det.detect(img, w, h, opts.clone())).unwrap();
    let want = pred.predict(rgb).unwrap();
    if require_non_empty {
        assert!(!want.detections.is_empty(), "{label}: single test needs detections");
    }
    assert_eq!(got.response.boxes, want.scored_boxes(pred.classes()), "{label}: single mismatch");

    let tile_opts = tile_opts_from(opts, tile_size);
    let got_t = pollster::block_on(det.detect_tiled(img, w, h, tile_opts.clone())).unwrap();
    let want_t = pred.predict_tiled(rgb, &tile_opts.to_tile_config().unwrap()).unwrap();
    assert_eq!(got_t.response.boxes, want_t.scored_boxes(pred.classes()), "{label}: tiled mismatch");

    let tta_opts = tta_opts_from(opts, scales.to_vec());
    let got_a = pollster::block_on(det.detect_tta(img, w, h, tta_opts.clone())).unwrap();
    let want_a = pred.predict_tta(rgb, &tta_opts.to_tta_config().unwrap()).unwrap();
    assert_eq!(got_a.response.boxes, want_a.scored_boxes(pred.classes()), "{label}: TTA mismatch");

    (got.response.boxes, got_t.response.boxes, got_a.response.boxes)
}

pub(crate) fn has_gpu() -> bool {
    match folo_gpu::GpuContext::shared() {
        Ok(ctx) if ctx.summary().device_type != "Cpu" || std::env::var("FOLO_GPU_TEST_SOFTWARE").is_ok() => {
            true
        }
        Ok(ctx) => {
            eprintln!("note: skipping GPU test on software adapter {}", ctx.summary().name);
            false
        }
        Err(e) => {
            eprintln!("note: skipping GPU test, no adapter: {e}");
            false
        }
    }
}

fn assert_boxes_close(
    got: &[folo_api::ScoredBox],
    want: &[folo_api::ScoredBox],
    score_tol: f32,
    coord_tol: f32,
    exact_len: bool,
    label: &str,
) {
    assert!(!want.is_empty(), "{label}: test needs reference boxes");
    if exact_len {
        assert_eq!(got.len(), want.len(), "{label}: box count mismatch");
    }
    for w in want {
        let close = got.iter().any(|b| {
            b.class == w.class
                && (b.score - w.score).abs() < score_tol
                && [b.x1 - w.x1, b.y1 - w.y1, b.x2 - w.x2, b.y2 - w.y2].iter().all(|d| d.abs() < coord_tol)
        });
        assert!(close, "{label}: no GPU box matches CPU box {w:?}");
    }
}

#[test]
fn cpu_matches_predictor() {
    let bytes = model_bytes();
    let det = load(bytes.clone(), BackendChoice::Cpu).unwrap();
    assert_eq!(det.backend(), Backend::Cpu);
    let (w, h) = (200, 120);
    let img = rgba(w, h);
    let opts = default_opts();
    let res = pollster::block_on(det.detect(&img, w, h, opts.clone())).unwrap();

    let p = make_predictor(bytes, false, false, 256, &opts);
    let want = p.predict(&rgba_to_image(&img, w, h).unwrap()).unwrap();
    assert!(!want.detections.is_empty(), "the test needs some detections");
    assert_eq!(res.response.boxes, want.scored_boxes(p.classes()));
    assert_eq!(res.response.model_id, "m_test");
    assert_eq!(res.response.image, folo_api::ImageSize { width: w, height: h });
    assert_eq!(res.response.device, "cpu");

    // docs/API.md's /api/predict shape plus `backend`.
    let v = serde_json::to_value(&res).unwrap();
    let mut keys: Vec<&str> = v.as_object().unwrap().keys().map(String::as_str).collect();
    keys.sort_unstable();
    assert_eq!(keys, ["backend", "boxes", "device", "image", "model_id", "timing"]);
    assert_eq!(v["backend"], "cpu");
    assert!(v["timing"]["total_ms"].as_f64().unwrap() >= v["timing"]["inference_ms"].as_f64().unwrap());

    let info = det.info();
    assert_eq!(
        (
            info.family.as_str(),
            info.arch.as_str(),
            info.head_mode.as_str(),
            info.has_o2o,
            info.has_iou_head,
            info.imgsz,
            info.classes.len(),
        ),
        ("folo", "folo-n", "o2m", false, false, 256, 3)
    );
    assert!(info.fallback.is_none() && info.adapter.is_none());

    // Repeated frames reuse internal scratch buffers cleanly and return bit-identical boxes.
    let res2 = pollster::block_on(det.detect(&img, w, h, opts)).unwrap();
    assert_eq!(res2.response.boxes, res.response.boxes);
}

#[test]
fn cpu_tiled_matches_predictor() {
    let bytes = model_bytes();
    let det = load_with_imgsz(bytes.clone(), BackendChoice::Cpu, Some(Precision::F32), 128).unwrap();
    let opts = default_opts();
    let p = make_predictor(bytes, false, false, 128, &opts);

    let (w, h) = (260, 180);
    let img = rgba(w, h);
    let rgb = rgba_to_image(&img, w, h).unwrap();

    let base = tile_opts_from(&opts, 140);
    let cases = [
        ("full+ios+vote", base.clone(), true),
        (
            "nofull+iou+sebf",
            TileDetectOptions {
                full_image: false,
                merge_metric: TileMergeMetric::Iou,
                merge_fusion: BoxFusion::Sebf,
                ..base
            },
            false,
        ),
        ("single-tile", tile_opts_from(&opts, 512), false),
    ];
    for (label, tile_opts, require_non_empty) in cases {
        let got = pollster::block_on(det.detect_tiled(&img, w, h, tile_opts.clone())).unwrap();
        let want = p.predict_tiled(&rgb, &tile_opts.to_tile_config().unwrap()).unwrap();
        if require_non_empty {
            assert!(!want.detections.is_empty(), "{label}: tiled test needs detections");
            assert_eq!(got.response.image, folo_api::ImageSize { width: w, height: h });
            assert_eq!(got.backend, Backend::Cpu);
        }
        assert_eq!(got.response.boxes, want.scored_boxes(p.classes()), "{label}");
    }
}

#[test]
fn cpu_tta_matches_predictor() {
    let bytes = model_bytes();
    let det = load_with_imgsz(bytes.clone(), BackendChoice::Cpu, Some(Precision::F32), 128).unwrap();
    let opts = default_opts();
    let p = make_predictor(bytes, false, false, 128, &opts);

    let (w, h) = (180, 120);
    let img = rgba(w, h);
    let rgb = rgba_to_image(&img, w, h).unwrap();

    let base = TtaDetectOptions {
        merge_iou: Some(0.55),
        merge_fusion: BoxFusion::Vote,
        ..tta_opts_from(&opts, vec![0.75, 1.0, 1.25])
    };
    let cases = [
        ("multiscale+hflip", base.clone(), true),
        (
            "flip-only+sebf",
            TtaDetectOptions { scales: vec![1.0], merge_fusion: BoxFusion::Sebf, ..base.clone() },
            false,
        ),
        ("single-view", TtaDetectOptions { scales: vec![1.25], hflip: false, ..base }, false),
    ];
    for (label, tta_opts, require_non_empty) in cases {
        let got = pollster::block_on(det.detect_tta(&img, w, h, tta_opts.clone())).unwrap();
        let want = p.predict_tta(&rgb, &tta_opts.to_tta_config().unwrap()).unwrap();
        if require_non_empty {
            assert!(!want.detections.is_empty(), "{label}: TTA test needs detections");
        }
        assert_eq!(got.response.boxes, want.scored_boxes(p.classes()), "{label}");
        assert_eq!(det.info().imgsz, 128, "{label}: TTA must never corrupt base detector imgsz");
    }
}

#[test]
fn gpu_matches_cpu() {
    if !has_gpu() {
        return;
    }
    let bytes = model_bytes();
    let gpu = load(bytes.clone(), BackendChoice::Webgpu).unwrap();
    assert_eq!(gpu.backend(), Backend::Webgpu);
    let cpu = load(bytes, BackendChoice::Cpu).unwrap();

    // Standard single-pass + >CANDIDATE_READBACK (1,024) overflow readback (256x256 has 1,344 anchors).
    let overflow = DetectOptions { conf: 0.0, iou: 0.7, max_det: 50, ..Default::default() };
    for (label, w, h, opts) in [("single", 160, 224, default_opts()), ("overflow", 256, 256, overflow)] {
        let img = rgba(w, h);
        let g = pollster::block_on(gpu.detect(&img, w, h, opts.clone())).unwrap();
        let c = pollster::block_on(cpu.detect(&img, w, h, opts)).unwrap();
        assert_eq!((g.response.device.as_str(), g.backend), ("gpu:0", Backend::Webgpu));
        assert_boxes_close(&g.response.boxes, &c.response.boxes, 1e-3, 0.05, true, label);
    }
}

#[test]
fn gpu_tiled_and_tta_match_predictor() {
    if !has_gpu() {
        return;
    }
    let bytes = model_bytes();
    let opts = default_opts();
    let gpu = load_with_imgsz(bytes.clone(), BackendChoice::Webgpu, Some(Precision::F32), 128).unwrap();
    let gpu_pred = make_predictor(bytes, true, false, 128, &opts);

    let (tw, th) = (240, 180);
    let timg = rgba(tw, th);
    let trgb = rgba_to_image(&timg, tw, th).unwrap();
    for full_image in [true, false] {
        let tile_opts = TileDetectOptions { full_image, ..tile_opts_from(&opts, 140) };
        let gt = pollster::block_on(gpu.detect_tiled(&timg, tw, th, tile_opts.clone())).unwrap();
        let want = gpu_pred.predict_tiled(&trgb, &tile_opts.to_tile_config().unwrap()).unwrap();
        assert_eq!(gt.backend, Backend::Webgpu);
        assert!(!want.detections.is_empty(), "GPU tiled test needs detections");
        assert_eq!(
            gt.response.boxes,
            want.scored_boxes(gpu_pred.classes()),
            "async WebGPU tiled (full_image={full_image}) mismatch"
        );
    }

    let (w, h) = (160, 128);
    let img = rgba(w, h);
    let rgb = rgba_to_image(&img, w, h).unwrap();
    let tta_opts = tta_opts_from(&opts, vec![0.75, 1.0, 1.25]);
    let ga = pollster::block_on(gpu.detect_tta(&img, w, h, tta_opts.clone())).unwrap();
    let want_tta = gpu_pred.predict_tta(&rgb, &tta_opts.to_tta_config().unwrap()).unwrap();
    assert_eq!((ga.backend, gpu.info().imgsz), (Backend::Webgpu, 128));
    assert!(!want_tta.detections.is_empty(), "GPU TTA test needs detections");
    assert_eq!(ga.response.boxes, want_tta.scored_boxes(gpu_pred.classes()), "async WebGPU TTA mismatch");
}

/// `precision: "f16"` on WebGPU runs the model in f16 (with shader-f16) and still matches the f32 CPU boxes, to
/// f16's rounding; on the CPU it runs in f32 and says why.
#[test]
fn f16_precision_option() {
    let bytes = model_bytes();
    let cpu = load_with_imgsz(bytes.clone(), BackendChoice::Cpu, Some(Precision::F16), 256).unwrap();
    let info = cpu.info();
    assert_eq!(info.precision, Precision::F32);
    assert!(info.precision_fallback.as_deref().is_some_and(|w| w.contains("GPU")), "{info:?}");
    if !has_gpu() {
        return;
    }
    let gpu = load_with_imgsz(bytes, BackendChoice::Webgpu, Some(Precision::F16), 256).unwrap();
    let info = gpu.info();
    if let Some(why) = &info.precision_fallback {
        return eprintln!("note: {why}");
    }
    assert_eq!(info.precision, Precision::F16);
    let (w, h) = (160, 224);
    let img = rgba(w, h);
    let opts = default_opts();
    let g = pollster::block_on(gpu.detect(&img, w, h, opts.clone())).unwrap();
    let c = pollster::block_on(cpu.detect(&img, w, h, opts.clone())).unwrap();
    // f16 activations: scores agree to ~1e-2, boxes to a fraction of a pixel; compare boxes clearly above conf.
    let strong: Vec<_> = c.response.boxes.into_iter().filter(|b| b.score > opts.conf + 0.02).collect();
    assert_boxes_close(&g.response.boxes, &strong, 2e-2, 1.0, false, "f16");
}

#[test]
fn rejects_bad_images_and_invalid_parameters() {
    assert!(rgba_to_image(&[0; 16], 2, 2).is_ok());
    assert!(rgba_to_image(&[0; 15], 2, 2).unwrap_err().contains("expected 16 RGBA bytes"));
    assert!(rgba_to_image(&[], 0, 2).unwrap_err().contains("empty"));
    assert!(rgba_to_image(&[], u32::MAX, u32::MAX).unwrap_err().contains("too large"));
    assert_eq!(
        rgba_to_image(&[1, 2, 3, 4, 5, 6, 7, 8], 2, 1).unwrap(),
        Image { width: 2, height: 1, data: vec![1, 2, 3, 5, 6, 7] }
    );

    assert!(load(b"not a folo file".to_vec(), BackendChoice::Cpu).is_err());
    for bad_imgsz in [0, 50, 8224] {
        assert!(load_with_imgsz(model_bytes(), BackendChoice::Cpu, Some(Precision::F32), bad_imgsz).is_err());
    }

    let det = load_with_imgsz(model_bytes(), BackendChoice::Cpu, Some(Precision::F32), 128).unwrap();
    let img = [0u8; 4 * 4 * 4];

    for bad in [
        DetectOptions { conf: 1.5, ..Default::default() },
        DetectOptions { conf: -0.1, ..Default::default() },
        DetectOptions { conf: f32::NAN, ..Default::default() },
        DetectOptions { conf: f32::INFINITY, ..Default::default() },
        DetectOptions { iou: f32::NAN, ..Default::default() },
        DetectOptions { iou: 1.1, ..Default::default() },
        DetectOptions { max_det: 0, ..Default::default() },
    ] {
        assert!(pollster::block_on(det.detect(&img, 4, 4, bad.clone())).is_err(), "{bad:?}");
    }

    for bad in [
        TileDetectOptions { tile_size: Some(0), ..Default::default() },
        TileDetectOptions { tile_size: Some(0), tile_width: Some(64), ..Default::default() },
        TileDetectOptions { tile_width: Some(0), ..Default::default() },
        TileDetectOptions { tile_height: Some(0), ..Default::default() },
        TileDetectOptions { overlap: Some(-0.1), ..Default::default() },
        TileDetectOptions { overlap: Some(1.0), ..Default::default() },
        TileDetectOptions { overlap: Some(f32::NAN), ..Default::default() },
        TileDetectOptions { overlap: Some(f32::INFINITY), ..Default::default() },
        TileDetectOptions { overlap_x: Some(1.0), ..Default::default() },
        TileDetectOptions { overlap_y: Some(f32::NEG_INFINITY), ..Default::default() },
        TileDetectOptions { tile_batch: 0, ..Default::default() },
        TileDetectOptions { merge_threshold: -0.01, ..Default::default() },
        TileDetectOptions { merge_threshold: 1.01, ..Default::default() },
        TileDetectOptions { merge_threshold: f32::NAN, ..Default::default() },
        TileDetectOptions { conf: f32::NAN, ..Default::default() },
        TileDetectOptions { iou: f32::INFINITY, ..Default::default() },
        TileDetectOptions { max_det: 0, ..Default::default() },
    ] {
        assert!(pollster::block_on(det.detect_tiled(&img, 4, 4, bad.clone())).is_err(), "{bad:?}");
    }
    assert!(pollster::block_on(det.detect_tiled(&[], 0, 4, TileDetectOptions::default())).is_err());
    let img_100 = vec![0u8; 100 * 100 * 4];
    let too_many = TileDetectOptions { tile_size: Some(1), overlap: Some(0.0), ..Default::default() };
    assert!(
        pollster::block_on(det.detect_tiled(&img_100, 100, 100, too_many))
            .unwrap_err()
            .contains("browser limit")
    );

    for bad in [
        TtaDetectOptions { scales: vec![], ..Default::default() },
        TtaDetectOptions { scales: vec![0.0], ..Default::default() },
        TtaDetectOptions { scales: vec![-0.5], ..Default::default() },
        TtaDetectOptions { scales: vec![f32::NAN], ..Default::default() },
        TtaDetectOptions { scales: vec![f32::INFINITY], ..Default::default() },
        TtaDetectOptions { scales: vec![0.01], ..Default::default() },
        TtaDetectOptions { scales: vec![100.0], ..Default::default() },
        TtaDetectOptions { merge_iou: Some(-0.1), ..Default::default() },
        TtaDetectOptions { merge_iou: Some(1.1), ..Default::default() },
        TtaDetectOptions { merge_iou: Some(f32::NAN), ..Default::default() },
        TtaDetectOptions { conf: f32::NAN, ..Default::default() },
        TtaDetectOptions { iou: 2.0, ..Default::default() },
        TtaDetectOptions { max_det: 0, ..Default::default() },
    ] {
        assert!(pollster::block_on(det.detect_tta(&img, 4, 4, bad.clone())).is_err(), "{bad:?}");
    }
    assert!(pollster::block_on(det.detect_tta(&[0; 12], 4, 4, TtaDetectOptions::default())).is_err());
}

#[test]
fn options_parse_from_js_json() {
    let d: DetectOptions = serde_json::from_str(r#"{"conf":0.5,"maxDet":10,"unknown":1}"#).unwrap();
    assert_eq!((d.conf, d.iou, d.max_det), (0.5, 0.7, 10));
    let l: LoadOptions = serde_json::from_str(r#"{"backend":"webgpu","modelId":"m_1","imgsz":320}"#).unwrap();
    assert_eq!((l.backend, l.model_id.as_deref(), l.imgsz), (BackendChoice::Webgpu, Some("m_1"), Some(320)));
    for (json, want) in [
        ("{}", None),
        (r#"{"precision":"f16"}"#, Some(Precision::F16)),
        (r#"{"precision":"int8"}"#, Some(Precision::Int8)),
        (r#"{"precision":"f32"}"#, Some(Precision::F32)),
    ] {
        let l: LoadOptions = serde_json::from_str(json).unwrap();
        assert_eq!((l.backend, l.precision), (BackendChoice::Auto, want));
    }
    assert!(serde_json::from_str::<LoadOptions>(r#"{"precision":"f8"}"#).is_err());
    assert!(serde_json::from_str::<LoadOptions>(r#"{"backend":"cuda"}"#).is_err());

    let t: TileDetectOptions = serde_json::from_str(
        r#"{"tileSize":320,"overlap":0.25,"mergeIou":0.45,"fullImagePass":false,"mergeMetric":"iou","mergeFusion":"sebf","classAgnostic":true,"tileBatch":4,"conf":0.4,"maxDet":50}"#,
    )
    .unwrap();
    let tc = t.to_tile_config().unwrap();
    assert_eq!(
        (
            tc.tile_width,
            tc.tile_height,
            tc.overlap_x,
            tc.overlap_y,
            tc.full_image,
            tc.merge_metric,
            tc.merge_threshold,
            tc.merge_fusion,
            tc.class_agnostic,
            tc.tile_batch,
            tc.max_det,
        ),
        (320, 320, 0.25, 0.25, false, TileMergeMetric::Iou, 0.45, BoxFusion::Sebf, true, 4, 50)
    );

    let a: TtaDetectOptions = serde_json::from_str(
        r#"{"hflip":false,"scales":[0.75,1.0],"mergeIou":0.6,"mergeFusion":"none","classAgnostic":true,"conf":0.35,"maxDet":20}"#,
    )
    .unwrap();
    let ac = a.to_tta_config().unwrap();
    assert_eq!(
        (ac.hflip, ac.scales, ac.merge_iou, ac.merge_fusion, ac.class_agnostic, ac.max_det),
        (false, vec![0.75, 1.0], Some(0.6), BoxFusion::None, true, Some(20))
    );

    assert!(serde_json::from_str::<TileDetectOptions>(r#"{"mergeMetric":"giou"}"#).is_err());
    assert!(serde_json::from_str::<TtaDetectOptions>(r#"{"mergeFusion":"invalid"}"#).is_err());
}

#[test]
fn concurrent_detect_and_tta_futures_do_not_conflict() {
    use std::future::Future;
    use std::pin::pin;
    use std::task::{Context, Poll, Waker};

    let backend = if has_gpu() { BackendChoice::Webgpu } else { BackendChoice::Cpu };
    let det = load_with_imgsz(model_bytes(), backend, Some(Precision::F32), 128).unwrap();
    let (w, h) = (160, 128);
    let img = rgba(w, h);
    let opts = default_opts();

    let mut f_tta = pin!(det.detect_tta(&img, w, h, tta_opts_from(&opts, vec![0.75, 1.25])));
    let mut f_single = pin!(det.detect(&img, w, h, opts.clone()));
    let mut cx = Context::from_waker(Waker::noop());
    let (mut r_tta, mut r_single) = (None, None);
    for _ in 0..10_000 {
        if r_tta.is_none()
            && let Poll::Ready(res) = f_tta.as_mut().poll(&mut cx)
        {
            r_tta = Some(res.unwrap());
        }
        if r_single.is_none()
            && let Poll::Ready(res) = f_single.as_mut().poll(&mut cx)
        {
            r_single = Some(res.unwrap());
        }
        if r_tta.is_some() && r_single.is_some() {
            break;
        }
        std::thread::yield_now();
    }
    let baseline = pollster::block_on(det.detect(&img, w, h, opts)).unwrap();
    assert_eq!(r_single.expect("single completed").response.boxes, baseline.response.boxes);
    assert!(!r_tta.expect("TTA completed").response.boxes.is_empty());
    assert_eq!(det.info().imgsz, 128);
}

fn check_folo2_variants(backend: BackendChoice, w: u32, h: u32) {
    let is_gpu = backend == BackendChoice::Webgpu;
    let img = rgba(w, h);
    let rgb = rgba_to_image(&img, w, h).unwrap();
    let opts = default_opts();

    for (label, bytes, want_head, want_o2o, want_iou) in [
        ("o2m", folo2_bytes(), "o2m", false, false),
        ("o2m+iou_head", folo2_iou_bytes(), "o2m", false, true),
        ("o2o", folo2_o2o_bytes(), "o2o", true, false),
    ] {
        let det = load_with_imgsz(bytes.clone(), backend, Some(Precision::F32), 128).unwrap();
        let pred = make_predictor(bytes, is_gpu, false, 128, &opts);
        let info = det.info();
        assert_eq!(
            (
                det.backend(),
                info.family.as_str(),
                info.arch.as_str(),
                info.head_mode.as_str(),
                info.has_o2o,
                info.has_iou_head,
                info.imgsz,
                info.classes.len(),
            ),
            (
                if is_gpu { Backend::Webgpu } else { Backend::Cpu },
                "folo2",
                "folo2-n",
                want_head,
                want_o2o,
                want_iou,
                128,
                3
            ),
            "{label}: DetectorInfo mismatch"
        );
        assert_modes_match_predictor(label, &det, &pred, &img, &rgb, w, h, &opts, 112, &[0.75, 1.0], true);
        assert_eq!(det.info().imgsz, 128);
    }
}

#[test]
fn folo2_cpu_matches_predictor_across_single_tiled_tta_and_variants() {
    check_folo2_variants(BackendChoice::Cpu, 180, 128);
}

#[test]
fn folo2_gpu_matches_predictor_across_single_tiled_tta_and_iou_head() {
    if !has_gpu() {
        return;
    }
    check_folo2_variants(BackendChoice::Webgpu, 160, 128);
}
