//! Native integration tests for `folo-wasm`'s [`Detector`]: single-pass, SAHI tiled, and TTA parity
//! against `folo_vision::Predictor` on CPU and WebGPU across `folo-*` (v1), `folo2-*` (`o2m`,
//! `iou_head`, `o2o`), quantized `int8`, `perClassConf` / `confInclusive`, `f16`, concurrent futures,
//! and invalid input / JSON options rejection.

#[macro_use]
#[path = "../common/mod.rs"]
mod common;
mod presets;

use std::collections::BTreeMap;
use std::future::Future;
use std::pin::pin;
use std::task::{Context, Poll, Waker};

use folo_api::{InferencePreset, ScoredBox};
use folo_core::{Tensor, rng::Rng};
use folo_data::{Image, Letterbox, LetterboxOptions, PAD_VALUE};
use folo_nn::io::{ModelFile, Purpose, save_weights};
use folo_vision::fusion::BoxFusion;
use folo_vision::model::HeadMode;
use folo_vision::model::quant::{META_KEY, Method, calibrate, calibrate_v2};
use folo_vision::{
    Detector as VisionDetector, FoloModel, FoloV2Config, FoloV2Model, ModelConfig, PredictConfig, Predictor,
    TileMergeMetric,
};
use folo_wasm::detector::rgba_to_image;
use folo_wasm::{
    Backend, BackendChoice, DetectOptions, DetectResult, Detector, LoadOptions, Precision, ProfileOptions,
    ProfileResult, TileDetectOptions, TtaDetectOptions,
};

pub(crate) use common::{
    assert_boxes_close_unordered as assert_boxes_close, assert_json_err_all, fill_cls_biases, from_json,
    has_gpu, rgba_gradient as rgba, save_to_bytes, zero_cls_biases,
};

cached_bytes!(pub(crate) model_bytes, {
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
cached_bytes!(pub(crate) folo2_iou_bytes, make_folo2(HeadMode::O2m, true));
cached_bytes!(pub(crate) folo2_o2o_bytes, make_folo2(HeadMode::O2o, false));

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

fn default_opts() -> DetectOptions {
    DetectOptions {
        conf: 0.3,
        iou: 0.7,
        max_det: 40,
        preset: Some(InferencePreset::Fast),
        ..Default::default()
    }
}

pub(crate) fn load_det(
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

pub(crate) fn load_cpu(bytes: Vec<u8>, imgsz: u32) -> Detector {
    load_det(bytes, BackendChoice::Cpu, Some(Precision::F32), imgsz).unwrap()
}

pub(crate) fn load_gpu(bytes: Vec<u8>, imgsz: u32) -> Detector {
    load_det(bytes, BackendChoice::Webgpu, Some(Precision::F32), imgsz).unwrap()
}

pub(crate) fn pred_boxes(p: &Predictor, rgb: &Image) -> Vec<ScoredBox> {
    p.predict(rgb).unwrap().scored_boxes(p.classes())
}

fn pred_tiled(p: &Predictor, rgb: &Image, opts: &TileDetectOptions) -> Vec<ScoredBox> {
    p.predict_tiled(rgb, &opts.to_tile_config().unwrap()).unwrap().scored_boxes(p.classes())
}

fn pred_tta(p: &Predictor, rgb: &Image, opts: &TtaDetectOptions) -> Vec<ScoredBox> {
    p.predict_tta(rgb, &opts.to_tta_config().unwrap()).unwrap().scored_boxes(p.classes())
}

pub(crate) fn run_detect(det: &Detector, img: &[u8], w: u32, h: u32, opts: DetectOptions) -> DetectResult {
    pollster::block_on(det.detect(img, w, h, opts)).unwrap()
}

pub(crate) fn run_tiled(det: &Detector, img: &[u8], w: u32, h: u32, opts: TileDetectOptions) -> DetectResult {
    pollster::block_on(det.detect_tiled(img, w, h, opts)).unwrap()
}

pub(crate) fn run_tta(det: &Detector, img: &[u8], w: u32, h: u32, opts: TtaDetectOptions) -> DetectResult {
    pollster::block_on(det.detect_tta(img, w, h, opts)).unwrap()
}

pub(crate) fn run_profile(
    det: &Detector,
    probe: Option<(&[u8], u32, u32)>,
    opts: ProfileOptions,
) -> ProfileResult {
    pollster::block_on(det.profile(probe, opts)).unwrap()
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

pub(crate) struct TestFrame {
    pub(crate) w: u32,
    pub(crate) h: u32,
    pub(crate) img: Vec<u8>,
    pub(crate) rgb: Image,
}

impl TestFrame {
    pub(crate) fn new(w: u32, h: u32) -> Self {
        let img = rgba(w, h);
        let rgb = rgba_to_image(&img, w, h).unwrap();
        Self { w, h, img, rgb }
    }
    pub(crate) fn detect(&self, det: &Detector, opts: DetectOptions) -> DetectResult {
        run_detect(det, &self.img, self.w, self.h, opts)
    }
    pub(crate) fn tiled(&self, det: &Detector, opts: TileDetectOptions) -> DetectResult {
        run_tiled(det, &self.img, self.w, self.h, opts)
    }
    pub(crate) fn tta(&self, det: &Detector, opts: TtaDetectOptions) -> DetectResult {
        run_tta(det, &self.img, self.w, self.h, opts)
    }
}

fn tile_opts(opts: &DetectOptions, tile_size: u32) -> TileDetectOptions {
    let DetectOptions { conf, iou, max_det, conf_inclusive, preset, .. } = *opts;
    TileDetectOptions {
        conf,
        iou,
        max_det,
        per_class_conf: opts.per_class_conf.clone(),
        conf_inclusive,
        preset,
        tile_size: Some(tile_size),
        overlap: Some(0.25),
        full_image: true,
        tile_batch: 4,
        ..Default::default()
    }
}

fn tta_opts(opts: &DetectOptions, scales: Vec<f32>) -> TtaDetectOptions {
    let DetectOptions { conf, iou, max_det, conf_inclusive, preset, .. } = *opts;
    TtaDetectOptions {
        conf,
        iou,
        max_det,
        per_class_conf: opts.per_class_conf.clone(),
        conf_inclusive,
        preset,
        hflip: true,
        scales,
        ..Default::default()
    }
}

fn has_box_exact(boxes: &[ScoredBox], b: &ScoredBox) -> bool {
    boxes.iter().any(|x| x.class == b.class && x.score.to_bits() == b.score.to_bits())
}

#[track_caller]
#[allow(clippy::too_many_arguments)]
fn assert_modes_match(
    label: &str,
    det: &Detector,
    pred: &Predictor,
    f: &TestFrame,
    opts: &DetectOptions,
    tile_size: u32,
    scales: &[f32],
    require_non_empty: bool,
) -> (Vec<ScoredBox>, Vec<ScoredBox>, Vec<ScoredBox>) {
    let (got, want) = (f.detect(det, opts.clone()).response.boxes, pred_boxes(pred, &f.rgb));
    assert!(!require_non_empty || !want.is_empty(), "{label}: single needs detections");
    assert_eq!(got, want, "{label}: single mismatch");

    let to = tile_opts(opts, tile_size);
    let got_t = f.tiled(det, to.clone()).response.boxes;
    assert_eq!(got_t, pred_tiled(pred, &f.rgb, &to), "{label}: tiled mismatch");

    let ao = tta_opts(opts, scales.to_vec());
    let got_a = f.tta(det, ao.clone()).response.boxes;
    assert_eq!(got_a, pred_tta(pred, &f.rgb, &ao), "{label}: TTA mismatch");
    (got, got_t, got_a)
}

#[track_caller]
#[allow(clippy::too_many_arguments)]
fn assert_boundary_parity(
    label: &str,
    det: &Detector,
    bytes: &[u8],
    is_gpu: bool,
    int8: bool,
    f: &TestFrame,
    base_opts: &DetectOptions,
    conf: f32,
    pc: &BTreeMap<u32, f32>,
    boundary: &ScoredBox,
    mode: Option<usize>,
) {
    let pair: Vec<_> = [false, true]
        .into_iter()
        .map(|conf_inclusive| {
            let co =
                DetectOptions { conf, per_class_conf: Some(pc.clone()), conf_inclusive, ..base_opts.clone() };
            let p = make_predictor(bytes.to_vec(), is_gpu, int8, 128, &co);
            let (got, want) = match mode {
                None => {
                    return assert_modes_match(
                        &format!("{label}/inc={conf_inclusive}"),
                        det,
                        &p,
                        f,
                        &co,
                        112,
                        &[0.75, 1.0],
                        false,
                    )
                    .0;
                }
                Some(0) => (f.detect(det, co).response.boxes, pred_boxes(&p, &f.rgb)),
                Some(1) => {
                    let to = tile_opts(&co, 112);
                    (f.tiled(det, to.clone()).response.boxes, pred_tiled(&p, &f.rgb, &to))
                }
                Some(_) => {
                    let ao = tta_opts(&co, vec![0.75, 1.0]);
                    (f.tta(det, ao.clone()).response.boxes, pred_tta(&p, &f.rgb, &ao))
                }
            };
            assert_eq!(got, want, "{label} mode={mode:?} inc={conf_inclusive}");
            got
        })
        .collect();
    assert!(!has_box_exact(&pair[0], boundary) && has_box_exact(&pair[1], boundary), "{label}: boundary");
}

#[test]
fn cpu_v1_single_tiled_tta_json_and_scratch_reuse() {
    let bytes = model_bytes();
    let opts = default_opts();
    let det = load_cpu(bytes.clone(), 256);
    let f = TestFrame::new(200, 120);
    let res = f.detect(&det, opts.clone());
    let p = make_predictor(bytes.clone(), false, false, 256, &opts);
    let want = pred_boxes(&p, &f.rgb);
    assert!(!want.is_empty() && res.response.boxes == want);
    assert_eq!(
        (det.backend(), res.response.model_id.as_str(), res.response.device.as_str()),
        (Backend::Cpu, "m_test", "cpu")
    );
    assert_eq!(f.detect(&det, opts.clone()).response.boxes, res.response.boxes);

    let v = serde_json::to_value(&res).unwrap();
    let mut keys: Vec<&str> = v.as_object().unwrap().keys().map(String::as_str).collect();
    keys.sort_unstable();
    assert_eq!(keys, ["backend", "boxes", "device", "effective", "image", "model_id", "timing"]);
    let i = det.info();
    assert_eq!(
        (
            i.family.as_str(),
            i.arch.as_str(),
            i.head_mode.as_str(),
            i.has_o2o,
            i.has_iou_head,
            i.imgsz,
            i.classes.len()
        ),
        ("folo", "folo-n", "o2m", false, false, 256, 3)
    );

    let (det128, p128) = (load_cpu(bytes.clone(), 128), make_predictor(bytes, false, false, 128, &opts));
    let tf = TestFrame::new(260, 180);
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
        let want = pred_tiled(&p128, &tf.rgb, &to);
        assert!(!non_empty || !want.is_empty(), "{lbl}");
        assert_eq!(tf.tiled(&det128, to).response.boxes, want, "{lbl}");
    }
    let af = TestFrame::new(180, 120);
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
        let want = pred_tta(&p128, &af.rgb, &ao);
        assert!(!non_empty || !want.is_empty(), "{lbl}");
        assert_eq!((af.tta(&det128, ao).response.boxes, det128.info().imgsz), (want, 128), "{lbl}");
    }
}

fn check_folo2_and_thresholds(backend: BackendChoice) {
    let is_gpu = backend == BackendChoice::Webgpu;
    let f = TestFrame::new(160, 128);
    let opts = default_opts();

    for (label, bytes, want_family, want_head, want_o2o, want_iou) in [
        ("folo1-o2m", model_bytes(), "folo", "o2m", false, false),
        ("folo2-o2m", folo2_bytes(), "folo2", "o2m", false, false),
        ("folo2-iou", folo2_iou_bytes(), "folo2", "o2m", false, true),
        ("folo2-o2o", folo2_o2o_bytes(), "folo2", "o2o", true, false),
    ] {
        let det = load_det(bytes.clone(), backend, Some(Precision::F32), 128).unwrap();
        let i = det.info();
        let want_b = if is_gpu { Backend::Webgpu } else { Backend::Cpu };
        assert_eq!(
            (det.backend(), i.family.as_str(), i.head_mode.as_str(), i.has_o2o, i.has_iou_head, i.imgsz),
            (want_b, want_family, want_head, want_o2o, want_iou, 128),
            "{label}"
        );
        let pred = make_predictor(bytes.clone(), is_gpu, false, 128, &opts);
        assert_modes_match(label, &det, &pred, &f, &opts, 112, &[0.75, 1.0], true);

        let probe =
            f.detect(&det, from_json(r#"{"conf":0.1,"iou":0.7,"maxDet":60,"preset":"fast"}"#)).response.boxes;
        let boundary = &probe[probe.len() / 2];
        let pc = BTreeMap::from([
            (boundary.class, boundary.score),
            ((boundary.class + 1) % 3, 0.9999),
            ((boundary.class + 2) % 3, 0.15),
        ]);
        assert_boundary_parity(
            &format!("{label}/{backend:?}"),
            &det,
            &bytes,
            is_gpu,
            false,
            &f,
            &opts,
            0.55,
            &pc,
            boundary,
            None,
        );

        let zero = DetectOptions { conf: 0.0, max_det: 15, conf_inclusive: true, ..opts.clone() };
        let pz = make_predictor(bytes, is_gpu, false, 128, &zero);
        assert_eq!(f.detect(&det, zero).response.boxes, pred_boxes(&pz, &f.rgb));

        let base = DetectOptions { conf: 0.55, ..opts.clone() };
        assert_eq!(
            f.detect(&det, DetectOptions { per_class_conf: Some(BTreeMap::new()), ..base.clone() })
                .response
                .boxes,
            f.detect(&det, base).response.boxes
        );
    }
}

#[test]
fn cpu_folo2_variants_and_thresholds_match_predictor() {
    check_folo2_and_thresholds(BackendChoice::Cpu);
}

#[test]
fn int8_variants_parity_overrides_and_fallbacks() {
    let f = TestFrame::new(160, 128);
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
            (i.backend, i.precision, i.precision_fallback.is_none()),
            (Backend::Cpu, Precision::Int8, true),
            "{label}"
        );
        assert_eq!(
            (i.family.as_str(), i.head_mode.as_str(), i.has_o2o, i.has_iou_head),
            (fam, head, o2o, iou),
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
        let (single, tiled, tta) = assert_modes_match(label, &det, &p, &f, &opts, 112, &[0.75, 1.0], true);
        assert_eq!(f.detect(&auto_cpu, opts.clone()).response.boxes, single);
        assert_eq!(f.detect(&auto_b, opts.clone()).response.boxes, single);

        for (mode_idx, boundary) in
            [(0usize, &single[single.len() / 2]), (1, &tiled[tiled.len() / 2]), (2, &tta[tta.len() / 2])]
        {
            let pc = BTreeMap::from([(boundary.class, boundary.score), ((boundary.class + 1) % 3, 0.9999)]);
            assert_boundary_parity(
                label,
                &det,
                &bytes,
                false,
                true,
                &f,
                &opts,
                0.5,
                &pc,
                boundary,
                Some(mode_idx),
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
    let overflow = DetectOptions { conf: 0.0, max_det: 50, ..default_opts() };
    for (lbl, w, h, o) in [("single", 160, 224, default_opts()), ("overflow", 256, 256, overflow)] {
        let img = rgba(w, h);
        let g = run_detect(&gpu, &img, w, h, o.clone());
        let c = run_detect(&cpu, &img, w, h, o);
        assert_eq!((g.response.device.as_str(), g.backend), ("gpu:0", Backend::Webgpu));
        assert_boxes_close(&g.response.boxes, &c.response.boxes, 1e-3, 0.05, true, lbl);
    }

    let gpu_f16 = load_det(bytes, BackendChoice::Webgpu, Some(Precision::F16), 256).unwrap();
    if gpu_f16.info().precision_fallback.is_none() {
        assert_eq!(gpu_f16.info().precision, Precision::F16);
        let img = rgba(160, 224);
        let opts = default_opts();
        let g = run_detect(&gpu_f16, &img, 160, 224, opts.clone());
        let strong: Vec<_> = run_detect(&cpu_f16, &img, 160, 224, opts.clone())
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

    let det = load_cpu(model_bytes(), 128);
    let img = [0u8; 64];
    for j in [r#"{"conf":1.5}"#, r#"{"iou":1.1}"#, r#"{"maxDet":0}"#] {
        assert!(pollster::block_on(det.detect(&img, 4, 4, from_json(j))).is_err());
    }
    for bad in [
        DetectOptions { conf: f32::NAN, ..Default::default() },
        DetectOptions { per_class_conf: Some(BTreeMap::from([(0, 1.01)])), ..Default::default() },
    ] {
        assert!(pollster::block_on(det.detect(&img, 4, 4, bad)).is_err());
    }
    for j in [
        r#"{"tileSize":0}"#,
        r#"{"tileWidth":0}"#,
        r#"{"overlap":1.0}"#,
        r#"{"tileBatch":0}"#,
        r#"{"mergeThreshold":1.01}"#,
    ] {
        assert!(pollster::block_on(det.detect_tiled(&img, 4, 4, from_json(j))).is_err());
    }
    for bad in [
        TileDetectOptions { overlap_y: Some(f32::NEG_INFINITY), ..Default::default() },
        TileDetectOptions { per_class_conf: Some(BTreeMap::from([(0, f32::NAN)])), ..Default::default() },
    ] {
        assert!(pollster::block_on(det.detect_tiled(&img, 4, 4, bad)).is_err());
    }
    let tiny_tile = from_json(r#"{"tileSize":1,"overlap":0.0}"#);
    assert!(
        pollster::block_on(det.detect_tiled(&vec![0u8; 40_000], 100, 100, tiny_tile))
            .unwrap_err()
            .contains("browser limit")
    );
    for j in [r#"{"scales":[]}"#, r#"{"scales":[-0.5]}"#, r#"{"scales":[100.0]}"#, r#"{"mergeIou":1.1}"#] {
        assert!(pollster::block_on(det.detect_tta(&img, 4, 4, from_json(j))).is_err());
    }
    assert!(
        pollster::block_on(det.detect_tta(
            &img,
            4,
            4,
            TtaDetectOptions { per_class_conf: Some(BTreeMap::from([(0, -0.01)])), ..Default::default() }
        ))
        .is_err()
    );

    let d: DetectOptions = from_json(
        r#"{"conf":0.4,"maxDet":10,"perClassConf":{"0":0.25,"2":0.8},"confInclusive":true,"unknown":1}"#,
    );
    assert_eq!(
        (d.conf, d.max_det, d.conf_inclusive, d.per_class_conf),
        (0.4, 10, true, Some(BTreeMap::from([(0, 0.25), (2, 0.8)])))
    );
    let l: LoadOptions = from_json(r#"{"backend":"webgpu","modelId":"m_1","imgsz":320,"precision":"int8"}"#);
    assert_eq!(
        (l.backend, l.model_id.as_deref(), l.imgsz, l.precision),
        (BackendChoice::Webgpu, Some("m_1"), Some(320), Some(Precision::Int8))
    );
    assert!(serde_json::from_str::<LoadOptions>(r#"{"precision":"f8"}"#).is_err());
    let tc = from_json::<TileDetectOptions>(
        r#"{"tileSize":320,"overlap":0.25,"mergeIou":0.45,"fullImagePass":false,"mergeMetric":"iou","mergeFusion":"sebf","classAgnostic":true,"tileBatch":4,"maxDet":50}"#,
    )
    .to_tile_config()
    .unwrap();
    assert_eq!(
        (tc.tile_width, tc.overlap_x, tc.full_image, tc.merge_metric, tc.merge_threshold, tc.merge_fusion),
        (320, 0.25, false, TileMergeMetric::Iou, 0.45, BoxFusion::Sebf)
    );
    let ac = from_json::<TtaDetectOptions>(
        r#"{"hflip":false,"scales":[0.75,1.0],"mergeIou":0.6,"mergeFusion":"none","classAgnostic":true,"maxDet":20}"#,
    )
    .to_tta_config()
    .unwrap();
    assert_eq!(
        (ac.hflip, ac.scales, ac.merge_iou, ac.merge_fusion),
        (false, vec![0.75, 1.0], Some(0.6), BoxFusion::None)
    );

    let bad_json = [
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
    ];
    assert_json_err_all::<DetectOptions>(&bad_json);
    assert_json_err_all::<TileDetectOptions>(&bad_json);
    assert_json_err_all::<TtaDetectOptions>(&bad_json);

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
    let baseline = run_detect(&cdet, &cimg, cw, ch, copts);
    assert_eq!(r_single.unwrap().response.boxes, baseline.response.boxes);
    assert!(!r_tta.unwrap().response.boxes.is_empty() && cdet.info().imgsz == 128);
}
