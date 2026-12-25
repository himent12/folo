//! Native integration tests for `folo-wasm`'s [`Detector`]: single-pass, SAHI tiled, and TTA parity
//! against `folo_vision::Predictor` on CPU and WebGPU across `folo-*` (v1), `folo2-*` (`o2m`,
//! `iou_head`, `o2o`), quantized `int8`, `perClassConf` / `confInclusive`, `f16`, concurrent futures,
//! and invalid input / JSON options rejection.

mod presets;

use std::collections::BTreeMap;
use std::future::Future;
use std::pin::pin;
use std::sync::OnceLock;
use std::task::{Context, Poll, Waker};

use folo_api::InferencePreset;
use folo_core::{Tensor, no_grad, rng::Rng};
use folo_data::{Image, Letterbox, LetterboxOptions, PAD_VALUE};
use folo_nn::Module;
use folo_nn::io::{ModelFile, Purpose, save_weights};
use folo_test_support::TestDir;
use folo_vision::fusion::BoxFusion;
use folo_vision::model::HeadMode;
use folo_vision::model::quant::{META_KEY, Method, calibrate, calibrate_v2};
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
        fn $name() -> Vec<u8> {
            static BYTES: OnceLock<Vec<u8>> = OnceLock::new();
            BYTES.get_or_init(|| $init).clone()
        }
    };
}

fn save_to_bytes<F: FnOnce(&std::path::Path)>(tag: &str, name: &str, write: F) -> Vec<u8> {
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

cached_bytes!(model_bytes, {
    let mut m = FoloModel::with_rng(ModelConfig::new("n", 3).unwrap(), &mut Rng::seed(7)).unwrap();
    m.set_classes(vec!["circle".into(), "square".into(), "triangle".into()]).unwrap();
    zero_cls_biases(&m);
    save_to_bytes("wasm-test", "m.folo", |p| m.save(p).unwrap())
});

fn make_folo2(head: HeadMode, iou_head: bool) -> Vec<u8> {
    let cfg = FoloV2Config::new("n", 3).unwrap().with_head(head).with_iou_head(iou_head);
    let mut m = FoloV2Model::with_rng(cfg, &mut Rng::seed(17)).unwrap();
    m.set_classes(vec!["circle".into(), "square".into(), "triangle".into()]).unwrap();
    zero_cls_biases(&m);
    save_to_bytes("wasm-v2-test", "m2.folo", |p| m.save(p).unwrap())
}

cached_bytes!(folo2_bytes, make_folo2(HeadMode::O2m, false));
cached_bytes!(folo2_iou_bytes, make_folo2(HeadMode::O2m, true));
cached_bytes!(folo2_o2o_bytes, make_folo2(HeadMode::O2o, false));

fn calib_inputs() -> Vec<Tensor> {
    let rgb = rgba_to_image(&rgba(160, 128), 160, 128).unwrap();
    let lb =
        Letterbox::compute(160, 128, 128, 128, &LetterboxOptions { stride: Some(32), ..Default::default() });
    let [ow, oh] = lb.out.map(|v| v as usize);
    let mut buf = vec![0.0f32; 3 * ow * oh];
    lb.apply_planar_f32(&rgb, PAD_VALUE, 1.0 / 255.0, &mut buf);
    vec![Tensor::from_vec(buf, [1, 3, oh, ow]).unwrap()]
}

fn quantize_v2(raw: Vec<u8>, tag: &str) -> Vec<u8> {
    let file = ModelFile::from_bytes(raw).unwrap();
    let (mut m, _) = FoloV2Model::from_file(&file, Purpose::Inference).unwrap();
    m.fuse().unwrap();
    let inputs = calib_inputs();
    m.set_int8(Some(calibrate_v2(&m, || inputs.iter().cloned().map(Ok), Method::MinMax).unwrap())).unwrap();
    save_to_bytes(tag, "m2-int8.folo", |p| m.save(p).unwrap())
}

cached_bytes!(folo1_int8_bytes, {
    let file = ModelFile::from_bytes(model_bytes()).unwrap();
    let (mut m, _) = FoloModel::from_file(&file, Purpose::Inference).unwrap();
    m.fuse().unwrap();
    let inputs = calib_inputs();
    m.set_int8(Some(calibrate(&m, || inputs.iter().cloned().map(Ok), Method::MinMax).unwrap())).unwrap();
    save_to_bytes("wasm-int8-v1", "m1-int8.folo", |p| m.save(p).unwrap())
});
cached_bytes!(folo2_int8_bytes, quantize_v2(folo2_bytes(), "wasm-int8-v2"));
cached_bytes!(folo2_iou_int8_bytes, quantize_v2(folo2_iou_bytes(), "wasm-int8-v2-iou"));
cached_bytes!(folo2_o2o_int8_bytes, quantize_v2(folo2_o2o_bytes(), "wasm-int8-v2-o2o"));

fn rgba(w: u32, h: u32) -> Vec<u8> {
    (0..h)
        .flat_map(|y| {
            (0..w).flat_map(move |x| {
                [(x * 255 / w) as u8, (y * 255 / h) as u8, ((x + y) % 256) as u8, (x % 7) as u8]
            })
        })
        .collect()
}

fn default_opts() -> DetectOptions {
    DetectOptions {
        conf: 0.3,
        iou: 0.7,
        max_det: 40,
        preset: Some(InferencePreset::Fast),
        ..Default::default()
    }
}

fn load_det(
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

fn make_predictor(bytes: Vec<u8>, gpu: bool, int8: bool, imgsz: u32, opts: &DetectOptions) -> Predictor {
    let file = ModelFile::from_bytes(bytes).unwrap();
    let m = if int8 {
        VisionDetector::from_file_int8(&file).unwrap()
    } else {
        let (mut m, _) = VisionDetector::from_file(&file, Purpose::Inference).unwrap();
        m.fuse().unwrap();
        if gpu {
            m.to_device(folo_gpu::init().unwrap()).unwrap();
        }
        m
    };
    let cfg = PredictConfig {
        imgsz,
        conf: opts.conf,
        iou: opts.iou,
        max_det: opts.max_det,
        rect: true,
        head: None,
        ..Default::default()
    };
    let mut p = Predictor::from_detector(m, cfg).unwrap();
    if opts.per_class_conf.is_some() {
        p.set_per_class_conf(opts.per_class_conf.clone()).unwrap();
    }
    p.set_conf_inclusive(opts.conf_inclusive);
    p
}

fn tile_opts(opts: &DetectOptions, tile_size: u32) -> TileDetectOptions {
    TileDetectOptions {
        conf: opts.conf,
        iou: opts.iou,
        max_det: opts.max_det,
        per_class_conf: opts.per_class_conf.clone(),
        conf_inclusive: opts.conf_inclusive,
        preset: opts.preset,
        tile_size: Some(tile_size),
        overlap: Some(0.25),
        full_image: true,
        tile_batch: 4,
        ..Default::default()
    }
}

fn tta_opts(opts: &DetectOptions, scales: Vec<f32>) -> TtaDetectOptions {
    TtaDetectOptions {
        conf: opts.conf,
        iou: opts.iou,
        max_det: opts.max_det,
        per_class_conf: opts.per_class_conf.clone(),
        conf_inclusive: opts.conf_inclusive,
        preset: opts.preset,
        hflip: true,
        scales,
        ..Default::default()
    }
}

fn has_box_exact(boxes: &[folo_api::ScoredBox], b: &folo_api::ScoredBox) -> bool {
    boxes.iter().any(|x| x.class == b.class && x.score.to_bits() == b.score.to_bits())
}

#[allow(clippy::too_many_arguments)]
fn assert_modes_match(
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
    let got = pollster::block_on(det.detect(img, w, h, opts.clone())).unwrap().response.boxes;
    let want = pred.predict(rgb).unwrap().scored_boxes(pred.classes());
    if require_non_empty {
        assert!(!want.is_empty(), "{label}: single needs detections");
    }
    assert_eq!(got, want, "{label}: single mismatch");

    let to = tile_opts(opts, tile_size);
    let got_t = pollster::block_on(det.detect_tiled(img, w, h, to.clone())).unwrap().response.boxes;
    let want_t = pred.predict_tiled(rgb, &to.to_tile_config().unwrap()).unwrap().scored_boxes(pred.classes());
    assert_eq!(got_t, want_t, "{label}: tiled mismatch");

    let ao = tta_opts(opts, scales.to_vec());
    let got_a = pollster::block_on(det.detect_tta(img, w, h, ao.clone())).unwrap().response.boxes;
    let want_a = pred.predict_tta(rgb, &ao.to_tta_config().unwrap()).unwrap().scored_boxes(pred.classes());
    assert_eq!(got_a, want_a, "{label}: TTA mismatch");
    (got, got_t, got_a)
}

fn has_gpu() -> bool {
    matches!(folo_gpu::GpuContext::shared(), Ok(ctx) if ctx.summary().device_type != "Cpu" || std::env::var("FOLO_GPU_TEST_SOFTWARE").is_ok())
}

fn assert_boxes_close(
    got: &[folo_api::ScoredBox],
    want: &[folo_api::ScoredBox],
    score_tol: f32,
    coord_tol: f32,
    exact_len: bool,
    label: &str,
) {
    assert!(!want.is_empty(), "{label}: needs reference boxes");
    if exact_len {
        assert_eq!(got.len(), want.len(), "{label}: count mismatch");
    }
    for w in want {
        assert!(
            got.iter().any(|b| b.class == w.class
                && (b.score - w.score).abs() < score_tol
                && [b.x1 - w.x1, b.y1 - w.y1, b.x2 - w.x2, b.y2 - w.y2].iter().all(|d| d.abs() < coord_tol)),
            "{label}: no GPU box matches {w:?}"
        );
    }
}

#[test]
fn cpu_v1_single_tiled_tta_json_and_scratch_reuse() {
    let bytes = model_bytes();
    let opts = default_opts();
    let det = load_det(bytes.clone(), BackendChoice::Cpu, Some(Precision::F32), 256).unwrap();
    let (w, h) = (200, 120);
    let img = rgba(w, h);
    let res = pollster::block_on(det.detect(&img, w, h, opts.clone())).unwrap();
    let p = make_predictor(bytes.clone(), false, false, 256, &opts);
    let want = p.predict(&rgba_to_image(&img, w, h).unwrap()).unwrap().scored_boxes(p.classes());
    assert!(!want.is_empty() && res.response.boxes == want);
    assert_eq!(
        (det.backend(), res.response.model_id.as_str(), res.response.device.as_str()),
        (Backend::Cpu, "m_test", "cpu")
    );
    assert_eq!(
        pollster::block_on(det.detect(&img, w, h, opts.clone())).unwrap().response.boxes,
        res.response.boxes
    );

    let v = serde_json::to_value(&res).unwrap();
    let mut keys: Vec<&str> = v.as_object().unwrap().keys().map(String::as_str).collect();
    keys.sort_unstable();
    assert_eq!(keys, ["backend", "boxes", "device", "effective", "image", "model_id", "timing"]);
    let info = det.info();
    assert_eq!(
        (
            info.family.as_str(),
            info.arch.as_str(),
            info.head_mode.as_str(),
            info.has_o2o,
            info.has_iou_head,
            info.imgsz,
            info.classes.len()
        ),
        ("folo", "folo-n", "o2m", false, false, 256, 3)
    );

    // Tiled & TTA variants at imgsz=128.
    let det128 = load_det(bytes.clone(), BackendChoice::Cpu, Some(Precision::F32), 128).unwrap();
    let p128 = make_predictor(bytes, false, false, 128, &opts);
    let (tw, th) = (260, 180);
    let timg = rgba(tw, th);
    let trgb = rgba_to_image(&timg, tw, th).unwrap();
    let base_t = tile_opts(&opts, 140);
    for (lbl, to, non_empty) in [
        ("full+ios+vote", base_t.clone(), true),
        (
            "nofull+iou+sebf",
            TileDetectOptions {
                full_image: false,
                merge_metric: TileMergeMetric::Iou,
                merge_fusion: BoxFusion::Sebf,
                ..base_t
            },
            false,
        ),
        ("single-tile", tile_opts(&opts, 512), false),
    ] {
        let got = pollster::block_on(det128.detect_tiled(&timg, tw, th, to.clone())).unwrap().response.boxes;
        let want =
            p128.predict_tiled(&trgb, &to.to_tile_config().unwrap()).unwrap().scored_boxes(p128.classes());
        assert!(!non_empty || !want.is_empty(), "{lbl}");
        assert_eq!(got, want, "{lbl}");
    }
    let (aw, ah) = (180, 120);
    let aimg = rgba(aw, ah);
    let argb = rgba_to_image(&aimg, aw, ah).unwrap();
    let base_a = TtaDetectOptions {
        merge_iou: Some(0.55),
        merge_fusion: BoxFusion::Vote,
        ..tta_opts(&opts, vec![0.75, 1.0, 1.25])
    };
    for (lbl, ao, non_empty) in [
        ("multiscale+hflip", base_a.clone(), true),
        (
            "flip-only+sebf",
            TtaDetectOptions { scales: vec![1.0], merge_fusion: BoxFusion::Sebf, ..base_a.clone() },
            false,
        ),
        ("single-view", TtaDetectOptions { scales: vec![1.25], hflip: false, ..base_a }, false),
    ] {
        let got = pollster::block_on(det128.detect_tta(&aimg, aw, ah, ao.clone())).unwrap().response.boxes;
        let want =
            p128.predict_tta(&argb, &ao.to_tta_config().unwrap()).unwrap().scored_boxes(p128.classes());
        assert!(!non_empty || !want.is_empty(), "{lbl}");
        assert_eq!((got, det128.info().imgsz), (want, 128), "{lbl}");
    }
}

fn check_folo2_and_thresholds(backend: BackendChoice) {
    let is_gpu = backend == BackendChoice::Webgpu;
    let (w, h) = (160, 128);
    let img = rgba(w, h);
    let rgb = rgba_to_image(&img, w, h).unwrap();
    let opts = default_opts();

    for (label, bytes, want_family, want_head, want_o2o, want_iou) in [
        ("folo1-o2m", model_bytes(), "folo", "o2m", false, false),
        ("folo2-o2m", folo2_bytes(), "folo2", "o2m", false, false),
        ("folo2-iou", folo2_iou_bytes(), "folo2", "o2m", false, true),
        ("folo2-o2o", folo2_o2o_bytes(), "folo2", "o2o", true, false),
    ] {
        let det = load_det(bytes.clone(), backend, Some(Precision::F32), 128).unwrap();
        let info = det.info();
        assert_eq!(
            (
                det.backend(),
                info.family.as_str(),
                info.head_mode.as_str(),
                info.has_o2o,
                info.has_iou_head,
                info.imgsz
            ),
            (
                if is_gpu { Backend::Webgpu } else { Backend::Cpu },
                want_family,
                want_head,
                want_o2o,
                want_iou,
                128
            ),
            "{label}"
        );
        let pred = make_predictor(bytes.clone(), is_gpu, false, 128, &opts);
        assert_modes_match(label, &det, &pred, &img, &rgb, w, h, &opts, 112, &[0.75, 1.0], true);

        // perClassConf + confInclusive exact boundary (`>` vs `>=`), conf=0.0 inclusive, and empty map.
        let probe = pollster::block_on(det.detect(
            &img,
            w,
            h,
            DetectOptions {
                conf: 0.1,
                iou: 0.7,
                max_det: 60,
                preset: Some(InferencePreset::Fast),
                ..Default::default()
            },
        ))
        .unwrap()
        .response
        .boxes;
        let boundary = &probe[probe.len() / 2];
        let pc = BTreeMap::from([
            (boundary.class, boundary.score),
            ((boundary.class + 1) % 3, 0.9999),
            ((boundary.class + 2) % 3, 0.15),
        ]);
        let mut pair = Vec::with_capacity(2);
        for conf_inclusive in [false, true] {
            let co = DetectOptions {
                conf: 0.55,
                iou: 0.7,
                max_det: 40,
                per_class_conf: Some(pc.clone()),
                conf_inclusive,
                preset: Some(InferencePreset::Fast),
                ..Default::default()
            };
            let p = make_predictor(bytes.clone(), is_gpu, false, 128, &co);
            pair.push(
                assert_modes_match(
                    &format!("{label}/{backend:?}/inc={conf_inclusive}"),
                    &det,
                    &p,
                    &img,
                    &rgb,
                    w,
                    h,
                    &co,
                    112,
                    &[0.75, 1.0],
                    false,
                )
                .0,
            );
        }
        assert!(!has_box_exact(&pair[0], boundary) && has_box_exact(&pair[1], boundary), "{label}: boundary");

        let zero = DetectOptions {
            conf: 0.0,
            iou: 0.7,
            max_det: 15,
            conf_inclusive: true,
            preset: Some(InferencePreset::Fast),
            ..Default::default()
        };
        let pz = make_predictor(bytes, is_gpu, false, 128, &zero);
        assert_eq!(
            pollster::block_on(det.detect(&img, w, h, zero)).unwrap().response.boxes,
            pz.predict(&rgb).unwrap().scored_boxes(pz.classes())
        );

        let base = DetectOptions {
            conf: 0.55,
            iou: 0.7,
            max_det: 40,
            preset: Some(InferencePreset::Fast),
            ..Default::default()
        };
        assert_eq!(
            pollster::block_on(det.detect(
                &img,
                w,
                h,
                DetectOptions { per_class_conf: Some(BTreeMap::new()), ..base }
            ))
            .unwrap()
            .response
            .boxes,
            pollster::block_on(det.detect(&img, w, h, base)).unwrap().response.boxes
        );
    }
}

#[test]
fn cpu_folo2_variants_and_thresholds_match_predictor() {
    check_folo2_and_thresholds(BackendChoice::Cpu);
}

#[test]
fn int8_variants_parity_overrides_and_fallbacks() {
    let (w, h) = (160, 128);
    let img = rgba(w, h);
    let rgb = rgba_to_image(&img, w, h).unwrap();
    let opts = default_opts();

    for (label, bytes, fam, head, o2o, iou) in [
        ("folo1-int8", folo1_int8_bytes(), "folo", "o2m", false, false),
        ("folo2-int8", folo2_int8_bytes(), "folo2", "o2m", false, false),
        ("folo2-iou-int8", folo2_iou_int8_bytes(), "folo2", "o2m", false, true),
        ("folo2-o2o-int8", folo2_o2o_int8_bytes(), "folo2", "o2o", true, false),
    ] {
        let det = load_det(bytes.clone(), BackendChoice::Cpu, Some(Precision::Int8), 128).unwrap();
        let i = det.info();
        assert_eq!(
            (
                i.backend,
                i.precision,
                i.precision_fallback.is_none(),
                i.family.as_str(),
                i.head_mode.as_str(),
                i.has_o2o,
                i.has_iou_head
            ),
            (Backend::Cpu, Precision::Int8, true, fam, head, o2o, iou),
            "{label}"
        );
        let auto_cpu = load_det(bytes.clone(), BackendChoice::Cpu, None, 128).unwrap();
        let auto_b = load_det(bytes.clone(), BackendChoice::Auto, Some(Precision::Int8), 128).unwrap();
        assert_eq!(
            (auto_cpu.info().precision, auto_b.info().backend, auto_b.info().precision),
            (Precision::Int8, Backend::Cpu, Precision::Int8)
        );
        assert!(auto_b.info().fallback.as_deref().is_some_and(|s| s.contains("CPU")));

        let p = make_predictor(bytes.clone(), false, true, 128, &opts);
        let (single, tiled, tta) =
            assert_modes_match(label, &det, &p, &img, &rgb, w, h, &opts, 112, &[0.75, 1.0], true);
        assert_eq!(
            pollster::block_on(auto_cpu.detect(&img, w, h, opts.clone())).unwrap().response.boxes,
            single
        );
        assert_eq!(
            pollster::block_on(auto_b.detect(&img, w, h, opts.clone())).unwrap().response.boxes,
            single
        );

        for (mode, boundary) in [
            ("single", &single[single.len() / 2]),
            ("tiled", &tiled[tiled.len() / 2]),
            ("TTA", &tta[tta.len() / 2]),
        ] {
            let pc = BTreeMap::from([(boundary.class, boundary.score), ((boundary.class + 1) % 3, 0.9999)]);
            let mut pair = Vec::with_capacity(2);
            for conf_inclusive in [false, true] {
                let co =
                    DetectOptions { conf: 0.5, per_class_conf: Some(pc.clone()), conf_inclusive, ..opts };
                let pc_pred = make_predictor(bytes.clone(), false, true, 128, &co);
                let (got, want) = match mode {
                    "single" => (
                        pollster::block_on(det.detect(&img, w, h, co)).unwrap().response.boxes,
                        pc_pred.predict(&rgb).unwrap().scored_boxes(pc_pred.classes()),
                    ),
                    "tiled" => {
                        let to = tile_opts(&co, 112);
                        (
                            pollster::block_on(det.detect_tiled(&img, w, h, to.clone()))
                                .unwrap()
                                .response
                                .boxes,
                            pc_pred
                                .predict_tiled(&rgb, &to.to_tile_config().unwrap())
                                .unwrap()
                                .scored_boxes(pc_pred.classes()),
                        )
                    }
                    _ => {
                        let ao = tta_opts(&co, vec![0.75, 1.0]);
                        (
                            pollster::block_on(det.detect_tta(&img, w, h, ao.clone()))
                                .unwrap()
                                .response
                                .boxes,
                            pc_pred
                                .predict_tta(&rgb, &ao.to_tta_config().unwrap())
                                .unwrap()
                                .scored_boxes(pc_pred.classes()),
                        )
                    }
                };
                assert_eq!(got, want, "{label} {mode} inc={conf_inclusive}");
                pair.push(got);
            }
            assert!(
                !has_box_exact(&pair[0], boundary) && has_box_exact(&pair[1], boundary),
                "{label} {mode}"
            );
        }
    }

    // Overrides, corrupt quant fallback, unquantized rejection, and GPU int8 fallback.
    let q_bytes = folo1_int8_bytes();
    assert_eq!(
        load_det(q_bytes.clone(), BackendChoice::Cpu, Some(Precision::F32), 128).unwrap().info().precision,
        Precision::F32
    );
    for b in [BackendChoice::Cpu, BackendChoice::Auto] {
        assert!(load_det(model_bytes(), b, Some(Precision::Int8), 128).err().unwrap().contains(META_KEY));
    }
    let corrupt = {
        let file = ModelFile::from_bytes(model_bytes()).unwrap();
        let (mut m, _) = FoloModel::from_file(&file, Purpose::Inference).unwrap();
        m.fuse().unwrap();
        let mut meta = m.metadata().unwrap();
        meta.extra.insert(META_KEY.into(), "{bad".into());
        save_to_bytes("wasm-int8-corrupt", "corrupt.folo", |p| save_weights(p, &meta, &m).unwrap())
    };
    assert!(load_det(corrupt.clone(), BackendChoice::Cpu, Some(Precision::Int8), 128).is_err());
    let fb = load_det(corrupt, BackendChoice::Cpu, None, 128).unwrap().info();
    assert_eq!(fb.precision, Precision::F32);
    assert!(fb.precision_fallback.as_deref().is_some_and(|w| w.contains("int8")));

    if has_gpu() {
        let gi = load_det(q_bytes.clone(), BackendChoice::Webgpu, Some(Precision::Int8), 128).unwrap().info();
        assert_eq!((gi.backend, gi.precision), (Backend::Webgpu, Precision::F32));
        assert!(gi.precision_fallback.as_deref().is_some_and(|w| w.contains("CPU") && w.contains("WebGPU")));
        let ag = load_det(q_bytes, BackendChoice::Auto, None, 128).unwrap().info();
        assert_eq!(
            (ag.backend, ag.precision, ag.precision_fallback),
            (Backend::Webgpu, Precision::F32, None)
        );
    }
}

#[test]
fn gpu_parity_f16_tiled_tta_and_folo2() {
    let bytes = model_bytes();
    let cpu_f16 = load_det(bytes.clone(), BackendChoice::Cpu, Some(Precision::F16), 256).unwrap();
    assert_eq!(cpu_f16.info().precision, Precision::F32);
    assert!(cpu_f16.info().precision_fallback.as_deref().is_some_and(|w| w.contains("GPU")));
    if !has_gpu() {
        return;
    }
    let gpu = load_det(bytes.clone(), BackendChoice::Webgpu, Some(Precision::F32), 256).unwrap();
    let cpu = load_det(bytes.clone(), BackendChoice::Cpu, Some(Precision::F32), 256).unwrap();
    let overflow = DetectOptions {
        conf: 0.0,
        iou: 0.7,
        max_det: 50,
        preset: Some(InferencePreset::Fast),
        ..Default::default()
    };
    for (lbl, w, h, o) in [("single", 160, 224, default_opts()), ("overflow", 256, 256, overflow)] {
        let img = rgba(w, h);
        let g = pollster::block_on(gpu.detect(&img, w, h, o.clone())).unwrap();
        let c = pollster::block_on(cpu.detect(&img, w, h, o)).unwrap();
        assert_eq!((g.response.device.as_str(), g.backend), ("gpu:0", Backend::Webgpu));
        assert_boxes_close(&g.response.boxes, &c.response.boxes, 1e-3, 0.05, true, lbl);
    }

    let gpu_f16 = load_det(bytes, BackendChoice::Webgpu, Some(Precision::F16), 256).unwrap();
    if gpu_f16.info().precision_fallback.is_none() {
        assert_eq!(gpu_f16.info().precision, Precision::F16);
        let img = rgba(160, 224);
        let opts = default_opts();
        let g = pollster::block_on(gpu_f16.detect(&img, 160, 224, opts.clone())).unwrap();
        let strong: Vec<_> = pollster::block_on(cpu_f16.detect(&img, 160, 224, opts.clone()))
            .unwrap()
            .response
            .boxes
            .into_iter()
            .filter(|b| b.score > opts.conf + 0.02)
            .collect();
        assert_boxes_close(&g.response.boxes, &strong, 2e-2, 1.0, false, "f16");
    }

    check_folo2_and_thresholds(BackendChoice::Webgpu);
}

#[test]
fn rejects_bad_inputs_parses_js_json_and_handles_concurrent_futures() {
    assert_eq!(
        rgba_to_image(&[1, 2, 3, 4, 5, 6, 7, 8], 2, 1).unwrap(),
        Image { width: 2, height: 1, data: vec![1, 2, 3, 5, 6, 7] }
    );
    assert!(rgba_to_image(&[0; 15], 2, 2).unwrap_err().contains("expected 16 RGBA bytes"));
    assert!(rgba_to_image(&[], 0, 2).unwrap_err().contains("empty"));
    assert!(rgba_to_image(&[], u32::MAX, u32::MAX).unwrap_err().contains("too large"));
    assert!(load_det(b"not a folo file".to_vec(), BackendChoice::Cpu, Some(Precision::F32), 256).is_err());
    for bad_imgsz in [0, 50, 8224] {
        assert!(load_det(model_bytes(), BackendChoice::Cpu, Some(Precision::F32), bad_imgsz).is_err());
    }

    let det = load_det(model_bytes(), BackendChoice::Cpu, Some(Precision::F32), 128).unwrap();
    let img = [0u8; 64];
    for bad in [
        DetectOptions { conf: 1.5, ..Default::default() },
        DetectOptions { conf: f32::NAN, ..Default::default() },
        DetectOptions { iou: 1.1, ..Default::default() },
        DetectOptions { max_det: 0, ..Default::default() },
        DetectOptions { per_class_conf: Some(BTreeMap::from([(0, 1.01)])), ..Default::default() },
    ] {
        assert!(pollster::block_on(det.detect(&img, 4, 4, bad)).is_err());
    }
    for bad in [
        TileDetectOptions { tile_size: Some(0), ..Default::default() },
        TileDetectOptions { tile_width: Some(0), ..Default::default() },
        TileDetectOptions { overlap: Some(1.0), ..Default::default() },
        TileDetectOptions { overlap_y: Some(f32::NEG_INFINITY), ..Default::default() },
        TileDetectOptions { tile_batch: 0, ..Default::default() },
        TileDetectOptions { merge_threshold: 1.01, ..Default::default() },
        TileDetectOptions { per_class_conf: Some(BTreeMap::from([(0, f32::NAN)])), ..Default::default() },
    ] {
        assert!(pollster::block_on(det.detect_tiled(&img, 4, 4, bad)).is_err());
    }
    assert!(
        pollster::block_on(det.detect_tiled(
            &vec![0u8; 40_000],
            100,
            100,
            TileDetectOptions { tile_size: Some(1), overlap: Some(0.0), ..Default::default() }
        ))
        .unwrap_err()
        .contains("browser limit")
    );
    for bad in [
        TtaDetectOptions { scales: vec![], ..Default::default() },
        TtaDetectOptions { scales: vec![-0.5], ..Default::default() },
        TtaDetectOptions { scales: vec![100.0], ..Default::default() },
        TtaDetectOptions { merge_iou: Some(1.1), ..Default::default() },
        TtaDetectOptions { per_class_conf: Some(BTreeMap::from([(0, -0.01)])), ..Default::default() },
    ] {
        assert!(pollster::block_on(det.detect_tta(&img, 4, 4, bad)).is_err());
    }

    // JS JSON options parsing + perClassConf strict rejection across all three option structs.
    let d: DetectOptions = serde_json::from_str(
        r#"{"conf":0.4,"maxDet":10,"perClassConf":{"0":0.25,"2":0.8},"confInclusive":true,"unknown":1}"#,
    )
    .unwrap();
    assert_eq!(
        (d.conf, d.max_det, d.conf_inclusive, d.per_class_conf),
        (0.4, 10, true, Some(BTreeMap::from([(0, 0.25), (2, 0.8)])))
    );
    let l: LoadOptions =
        serde_json::from_str(r#"{"backend":"webgpu","modelId":"m_1","imgsz":320,"precision":"int8"}"#)
            .unwrap();
    assert_eq!(
        (l.backend, l.model_id.as_deref(), l.imgsz, l.precision),
        (BackendChoice::Webgpu, Some("m_1"), Some(320), Some(Precision::Int8))
    );
    assert!(serde_json::from_str::<LoadOptions>(r#"{"precision":"f8"}"#).is_err());
    let tc = serde_json::from_str::<TileDetectOptions>(r#"{"tileSize":320,"overlap":0.25,"mergeIou":0.45,"fullImagePass":false,"mergeMetric":"iou","mergeFusion":"sebf","classAgnostic":true,"tileBatch":4,"maxDet":50}"#).unwrap().to_tile_config().unwrap();
    assert_eq!(
        (tc.tile_width, tc.overlap_x, tc.full_image, tc.merge_metric, tc.merge_threshold, tc.merge_fusion),
        (320, 0.25, false, TileMergeMetric::Iou, 0.45, BoxFusion::Sebf)
    );
    let ac = serde_json::from_str::<TtaDetectOptions>(r#"{"hflip":false,"scales":[0.75,1.0],"mergeIou":0.6,"mergeFusion":"none","classAgnostic":true,"maxDet":20}"#).unwrap().to_tta_config().unwrap();
    assert_eq!(
        (ac.hflip, ac.scales, ac.merge_iou, ac.merge_fusion),
        (false, vec![0.75, 1.0], Some(0.6), BoxFusion::None)
    );

    for bad in [
        r#"{"perClassConf":[]}"#,
        r#"{"perClassConf":{"-1":0.5}}"#,
        r#"{"perClassConf":{"00":0.5}}"#,
        r#"{"perClassConf":{"01":0.5}}"#,
        r#"{"perClassConf":{"4294967296":0.5}}"#,
        r#"{"perClassConf":{"0":1.00000001}}"#,
        r#"{"perClassConf":{"0":1.01,"0":0.5}}"#,
        r#"{"perClassConf":{"0":0.5,"0":1.01}}"#,
        r#"{"perClassConf":{"0":-1e-12}}"#,
        r#"{"perClassConf":{"0":null}}"#,
        r#"{"confInclusive":"true"}"#,
    ] {
        assert!(serde_json::from_str::<DetectOptions>(bad).is_err(), "{bad}");
        assert!(serde_json::from_str::<TileDetectOptions>(bad).is_err(), "{bad}");
        assert!(serde_json::from_str::<TtaDetectOptions>(bad).is_err(), "{bad}");
    }

    // Concurrent detect & detect_tta futures must not conflict.
    let backend = if has_gpu() { BackendChoice::Webgpu } else { BackendChoice::Cpu };
    let cdet = load_det(model_bytes(), backend, Some(Precision::F32), 128).unwrap();
    let (cw, ch, cimg, copts) = (160, 128, rgba(160, 128), default_opts());
    let mut f_tta = pin!(cdet.detect_tta(&cimg, cw, ch, tta_opts(&copts, vec![0.75, 1.25])));
    let mut f_single = pin!(cdet.detect(&cimg, cw, ch, copts.clone()));
    let mut cx = Context::from_waker(Waker::noop());
    let (mut r_tta, mut r_single) = (None, None);
    for _ in 0..10_000 {
        if r_tta.is_none()
            && let Poll::Ready(r) = f_tta.as_mut().poll(&mut cx)
        {
            r_tta = Some(r.unwrap());
        }
        if r_single.is_none()
            && let Poll::Ready(r) = f_single.as_mut().poll(&mut cx)
        {
            r_single = Some(r.unwrap());
        }
        if r_tta.is_some() && r_single.is_some() {
            break;
        }
        std::thread::yield_now();
    }
    let baseline = pollster::block_on(cdet.detect(&cimg, cw, ch, copts)).unwrap();
    assert_eq!(r_single.unwrap().response.boxes, baseline.response.boxes);
    assert!(!r_tta.unwrap().response.boxes.is_empty() && cdet.info().imgsz == 128);
}
