//! Shared helpers for integration tests: seeded RNG, tensor/detection assertions, model/int8/dataset/trainer
//! fixtures, and GPU test helpers.
#![allow(dead_code, unused_imports)]

pub mod gpu;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use folo_api::{Epoch, RunEvent, RunStatus};
use folo_core::rng::Rng as CoreRng;
use folo_core::{DType, Tensor, no_grad};
use folo_data::synthetic::{SyntheticConfig, SyntheticDataset};
use folo_data::{AugmentConfig, Image, Split};
use folo_gpu::{MemoryBudget, MemoryLimits, MemoryUsage};
use folo_nn::io::{BestState, CheckpointParts, FileKind, Metadata, ModelFile, RngState, save_checkpoint};
use folo_nn::optim::OptimKind;
use folo_nn::{Module, init};
use folo_vision::metrics::Truth;
use folo_vision::model::quant::{self, Calibration, FakeQuant, Int8Plan, Method};
use folo_vision::model::v2::{DEFAULT_IOU_FUSION_ALPHA, FoloV2Config, FoloV2Model};
use folo_vision::model::{FoloModel, HeadMode, ModelConfig};
use folo_vision::nms::{Detection, NmsConfig};
use folo_vision::train::{
    AutoBatchRequest, DEFAULT_AUTO_BATCH_UTILIZATION, EpochHook, OptimizerChoice, ResumeOverrides,
    TrainConfig, TrainData, TrainOptions, Trainer,
};
use folo_vision::{PredictConfig, Predictor, Xyxy};

pub use gpu::{
    assert_ckpts_eq, ckpt_tensors, close_slice, close_tensor, det_bits, f32s, gpu_dev, gpu_lock,
    log_messages, on_dev,
};

/// SplitMix64: small, fast, deterministic.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    pub fn f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
    pub fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.f32()
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
    pub fn bbox(&mut self, size: f32, min_side: f32, max_side: f32) -> Xyxy {
        let (w, h) = (self.range(min_side, max_side), self.range(min_side, max_side));
        let (x, y) = (self.range(0.0, size - w), self.range(0.0, size - h));
        Xyxy::new(x, y, x + w, y + h)
    }
    pub fn jitter(&mut self, b: &Xyxy, frac: f32) -> Xyxy {
        let (w, h) = (b.width(), b.height());
        Xyxy::new(
            b.x1 + self.range(-frac, frac) * w,
            b.y1 + self.range(-frac, frac) * h,
            b.x2 + self.range(-frac, frac) * w,
            b.y2 + self.range(-frac, frac) * h,
        )
    }
}

// ---- Tensor, bit-exact, and detection assertions ----

#[track_caller]
pub fn assert_rel_close(a: &[f32], b: &[f32], rel: f32, what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: length mismatch");
    let mut worst = (0.0f32, 0usize);
    for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
        assert!(x.is_finite() && y.is_finite(), "{what}: non-finite at {i} ({x} vs {y})");
        let err = (x - y).abs() / x.abs().max(y.abs()).max(1.0);
        if err > worst.0 {
            worst = (err, i);
        }
    }
    assert!(worst.0 <= rel, "{what}: max rel err {:.6e} > {rel:.1e} at {}", worst.0, worst.1);
}

#[track_caller]
pub fn assert_close_scale(got: &[f32], want: &[f32], atol: f32, rtol: f32, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length mismatch");
    let scale = want.iter().fold(0f32, |m, v| m.max(v.abs()));
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert!(g.is_finite() && w.is_finite(), "{what}[{i}]: non-finite ({g} vs {w})");
        let tol = atol + rtol * scale.max(w.abs());
        assert!((g - w).abs() <= tol, "{what}[{i}]: got {g}, want {w} (tol {tol:.3e})");
    }
}

#[track_caller]
pub fn max_abs_diff(a: &Tensor, b: &Tensor) -> f32 {
    let (av, bv) = (f32s(a), f32s(b));
    assert_eq!(av.len(), bv.len());
    assert!(av.iter().chain(&bv).all(|v| v.is_finite()), "non-finite value in parity comparison");
    av.iter().zip(&bv).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

pub fn tensor_bits(t: &Tensor) -> Vec<u32> {
    f32s(t).into_iter().map(f32::to_bits).collect()
}

pub fn same_values(a: &Tensor, b: &Tensor) -> bool {
    a.dims() == b.dims() && f32s(a) == f32s(b)
}

#[track_caller]
pub fn assert_bits_eq(a: &Tensor, b: &Tensor, what: &str) {
    assert_eq!(tensor_bits(a), tensor_bits(b), "{what}: bit mismatch");
}

#[track_caller]
pub fn assert_slice_bits_eq(a: &[f32], b: &[f32], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: length mismatch");
    assert!(a.iter().zip(b).all(|(u, v)| u.to_bits() == v.to_bits()), "{what}: bit mismatch");
}

#[track_caller]
pub fn assert_batch_det_bits_eq(got: &[Vec<Detection>], want: &[Vec<Detection>], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: batch length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert_eq!(det_bits(g), det_bits(w), "{what} img {i}");
    }
}

#[track_caller]
pub fn assert_dets_close(got: &[Detection], want: &[Detection], score_tol: f32, box_tol: f32, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: det count");
    for (i, (a, b)) in got.iter().zip(want).enumerate() {
        assert!(
            a.class == b.class
                && a.score.is_finite()
                && b.score.is_finite()
                && (a.score - b.score).abs() < score_tol
                && a.bbox
                    .to_array()
                    .into_iter()
                    .zip(b.bbox.to_array())
                    .all(|(u, v)| u.is_finite() && v.is_finite() && (u - v).abs() < box_tol),
            "{what}[{i}]: {a:?} vs {b:?}"
        );
    }
}

pub fn module_bits(m: &dyn Module) -> Vec<(String, Vec<usize>, Vec<u32>)> {
    m.named_tensors()
        .into_iter()
        .map(|t| (t.name, t.tensor.dims().to_vec(), tensor_bits(&t.tensor)))
        .collect()
}

pub fn rand_img_tensor(b: usize, h: usize, w: usize, seed: u64) -> Tensor {
    Tensor::rand_uniform([b, 3, h, w], 0.0, 1.0, &mut CoreRng::seed(seed))
}

pub fn randomize_bn_params(m: &dyn Module, seed: u64, scale: (f32, f32), shift: (f32, f32)) {
    let mut rng = CoreRng::seed(seed);
    for t in m.named_tensors() {
        let (lo, hi) = if t.name.ends_with("bn.weight") || t.name.ends_with("running_var") {
            scale
        } else if t.name.ends_with("bn.bias") || t.name.ends_with("running_mean") {
            shift
        } else {
            continue;
        };
        init::copy_(&t.tensor, &Tensor::rand_uniform(t.tensor.shape().clone(), lo, hi, &mut rng)).unwrap();
    }
}

pub fn pool(threads: usize) -> rayon::ThreadPool {
    rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap()
}

pub fn run_cpu_pool<R: Send>(threads: usize, f: impl FnOnce() -> R + Send) -> R {
    pool(threads).install(|| {
        let _g = no_grad();
        f()
    })
}

pub fn det(x1: f32, y1: f32, x2: f32, y2: f32, score: f32, class: u32) -> Detection {
    Detection { bbox: Xyxy::new(x1, y1, x2, y2), score, class }
}

pub fn truth(x1: f32, y1: f32, x2: f32, y2: f32, class: u32) -> Truth {
    Truth { bbox: Xyxy::new(x1, y1, x2, y2), class }
}

#[track_caller]
pub fn assert_in_bounds(dets: &[Detection], w: u32, h: u32, eps: f32) {
    for d in dets {
        assert!(d.score.is_finite() && (0.0..=1.0).contains(&d.score));
        assert!(
            d.bbox.x1 >= 0.0
                && d.bbox.y1 >= 0.0
                && d.bbox.x2 <= w as f32 + eps
                && d.bbox.y2 <= h as f32 + eps,
            "bbox {:?} out of {w}x{h}",
            d.bbox
        );
    }
}

#[track_caller]
pub fn assert_sorted_scores(dets: &[Detection]) {
    assert!(dets.iter().all(|d| d.score.is_finite()));
    assert!(dets.windows(2).all(|w| w[0].score >= w[1].score));
}

pub fn rand_image(w: u32, h: u32, seed: u64) -> Image {
    let mut rng = CoreRng::seed(seed);
    let data = (0..w * h * 3).map(|_| (rng.uniform(0.0, 256.0) as u32).min(255) as u8).collect();
    Image::from_raw(w, h, data).unwrap()
}

pub fn rect_pattern_image(w: u32, h: u32) -> Image {
    let mut img = Image::new(w, h, [24, 32, 48]);
    img.fill_rect(12, 14, 38, 40, [240, 40, 40]);
    img.fill_rect(w as i64 - 44, h as i64 - 42, w as i64 - 16, h as i64 - 14, [40, 230, 80]);
    img.fill_rect(w as i64 / 2 - 18, h as i64 / 2 - 18, w as i64 / 2 + 18, h as i64 / 2 + 18, [235, 220, 40]);
    img
}

pub fn hash_pattern_image(w: u32, h: u32, phase: u32) -> Image {
    let mut data = Vec::with_capacity(w as usize * h as usize * 3);
    for y in 0..h {
        for x in 0..w {
            for (mx, my, mp) in [(7, 3, 19), (5, 11, 31), (13, 2, 17)] {
                data.push(
                    (x.wrapping_mul(mx).wrapping_add(y.wrapping_mul(my)).wrapping_add(phase * mp)) as u8,
                );
            }
        }
    }
    Image { width: w, height: h, data }
}

// ---- Model, predictor, & int8 fixtures ----

pub fn fused_v1(scale: &str, nc: usize, head: HeadMode, seed: u64, warmup_bn: bool) -> FoloModel {
    let mut cfg = ModelConfig::new(scale, nc).unwrap();
    cfg.head = head.as_str().into();
    if warmup_bn {
        cfg.bn_momentum = 0.999;
    }
    let mut m = FoloModel::with_rng(cfg, &mut CoreRng::seed(seed)).unwrap();
    m.set_classes((0..nc).map(|i| format!("cls{i}")).collect()).unwrap();
    if warmup_bn {
        let _g = no_grad();
        m.forward(&rand_img_tensor(1, 64, 64, seed + 11)).unwrap();
    }
    m.fuse().unwrap();
    m
}

pub fn fused_v2(mut cfg: FoloV2Config, seed: u64, warmup_x: Option<&Tensor>) -> FoloV2Model {
    if warmup_x.is_some() {
        cfg.bn_momentum = 0.999;
    }
    let mut m = FoloV2Model::with_rng(cfg, &mut CoreRng::seed(seed)).unwrap();
    if let Some(x) = warmup_x {
        let _g = no_grad();
        m.forward(x).unwrap();
    }
    m.fuse().unwrap();
    m
}

pub fn pcfg(imgsz: u32, conf: f32, max_det: usize) -> PredictConfig {
    PredictConfig { imgsz, conf, max_det, ..Default::default() }
}

pub fn v1_pred(nc: usize, head: HeadMode, seed: u64, warmup: bool, cfg: PredictConfig) -> Predictor {
    Predictor::new(fused_v1("n", nc, head, seed, warmup), cfg).unwrap()
}

pub fn save_v1_weights(path: &Path, scale: &str, classes: &[&str]) {
    let mut m = FoloModel::new(ModelConfig::new(scale, classes.len()).unwrap()).unwrap();
    m.set_classes(classes.iter().map(|&s| s.into()).collect()).unwrap();
    m.save(path).unwrap();
}

pub fn calibrate_v1(m: &FoloModel, x: &Tensor, method: Method) -> Calibration {
    quant::calibrate(m, || std::iter::once(Ok(x.clone())), method).unwrap()
}

pub fn calibrate_v2(m: &FoloV2Model, x: &Tensor, method: Method) -> Calibration {
    quant::calibrate_v2(m, || std::iter::once(Ok(x.clone())), method).unwrap()
}

#[track_caller]
pub fn assert_int8_steps_match(want: &[Tensor; 3], got: &[Tensor; 3], cal: &Calibration, tag: &str) {
    for (i, name) in ["neck.out3.cv2", "neck.out4.cv2", "neck.out5.cv2"].iter().enumerate() {
        let s = cal.param(name).unwrap().scale;
        let (a, b) = (f32s(&want[i]), f32s(&got[i]));
        assert_eq!(a.len(), b.len(), "{tag} {name}: length mismatch");
        assert!(a.iter().chain(&b).all(|v| v.is_finite()), "{tag} {name}: non-finite");
        let steps: Vec<f32> = a.iter().zip(&b).map(|(p, q)| ((p - q) / s).abs().round()).collect();
        let exact = steps.iter().filter(|&&d| d == 0.0).count() as f64 / steps.len() as f64;
        let worst = steps.iter().copied().fold(0f32, f32::max);
        assert!(exact > 0.99 && worst <= 2.0, "{tag} {name}: {exact:.4} exact, worst {worst} steps");
    }
}

#[track_caller]
pub fn check_v1_fq_exec(m: &FoloModel, x: &Tensor, cal: &Calibration, tag: &str) {
    let _g = no_grad();
    let want = FakeQuant::new(cal).features(m, x).unwrap();
    let plan = Int8Plan::new(cal.clone());
    let got = folo_core::cpu::in_pool(|| quant::exec::features(m, &plan, x)).unwrap();
    assert_int8_steps_match(&want, &got, cal, tag);
}

#[track_caller]
pub fn check_v2_fq_exec(m: &FoloV2Model, x: &Tensor, cal: &Calibration, tol: f32, tag: &str) {
    let _g = no_grad();
    let plan = Int8Plan::new(cal.clone());
    let (q8, fq) =
        (quant::exec::features_v2(m, &plan, x).unwrap(), FakeQuant::new(cal).features_v2(m, x).unwrap());
    for l in 0..3 {
        assert!(max_abs_diff(&q8[l], &fq[l]) < tol, "{tag} level {l}");
    }
}

pub fn lazy_dets_v1(m: &FoloModel, x: &Tensor, nms: &NmsConfig) -> Vec<Vec<Detection>> {
    m.predict_candidates(x, nms).unwrap().iter().map(|c| m.finish_candidates(c, nms)).collect()
}

pub fn lazy_dets_v2(m: &FoloV2Model, x: &Tensor, nms: &NmsConfig) -> Vec<Vec<Detection>> {
    m.predict_candidates(x, nms).unwrap().iter().map(|c| m.finish_candidates(c, nms)).collect()
}

#[track_caller]
pub fn assert_dense_eq_lazy_v2(
    m: &FoloV2Model,
    x: &Tensor,
    nms: &NmsConfig,
    tag: &str,
) -> Vec<Vec<Detection>> {
    let _g = no_grad();
    let dense = m.forward(x).unwrap().detections(nms, DEFAULT_IOU_FUSION_ALPHA).unwrap();
    let lazy = lazy_dets_v2(m, x, nms);
    assert_eq!(dense.len(), x.dims()[0], "{tag}: batch len");
    assert_batch_det_bits_eq(&dense, &lazy, tag);
    dense
}

// ---- Dataset, Trainer, checkpoint, auto-batch, & JSON fixtures ----

pub type EventLog = Arc<Mutex<Vec<RunEvent>>>;

pub struct StopAfter(pub u32);

impl EpochHook for StopAfter {
    fn pauses(&mut self, epoch: u32) -> bool {
        epoch == self.0
    }
    fn pause(&mut self, _: u32, stop: &AtomicBool) {
        stop.store(true, Ordering::Relaxed);
    }
}

pub fn train_opts(dir: Option<&Path>) -> (TrainOptions, EventLog) {
    let log: EventLog = Arc::default();
    let sink = Arc::clone(&log);
    let opts = TrainOptions {
        run_dir: dir.map(Path::to_path_buf),
        events: Some(Box::new(move |e| sink.lock().unwrap().push(e.clone()))),
        step_interval: std::time::Duration::ZERO,
        ..TrainOptions::default()
    };
    (opts, log)
}

pub fn epochs_of(log: &EventLog) -> Vec<Epoch> {
    log.lock()
        .unwrap()
        .iter()
        .filter_map(|e| if let RunEvent::Epoch(x) = e { Some(x.clone()) } else { None })
        .collect()
}

pub fn shapes_cfg(train: usize, val: usize, imgsz: u32, seed: u64, classes: &[&str]) -> SyntheticConfig {
    SyntheticConfig {
        images: train + val,
        classes: classes.iter().map(|&s| s.to_string()).collect(),
        imgsz,
        seed,
        min_objects: 1,
        max_objects: 3,
        empty_fraction: 0.0,
        small_fraction: 0.0,
        vary_aspect: false,
        val_fraction: val as f32 / (train + val) as f32,
        ..SyntheticConfig::default()
    }
}

pub fn synth_train_data(cfg: &SyntheticConfig) -> TrainData {
    let split = |s| Arc::new(SyntheticDataset::new(cfg.clone(), s).unwrap());
    TrainData { train: split(Split::Train), val: split(Split::Val), classes: cfg.classes.clone() }
}

/// Write the training split to disk so feature records are keyed by the actual PNG file names.
pub fn yolo_data(dir: &Path, cfg: SyntheticConfig) -> (TrainData, Vec<String>) {
    let ds = dir.join("ds");
    folo_data::synthetic::write_yolo(&cfg, &ds, folo_data::ImageFormat::Png).unwrap();
    let loaded = folo_data::open(&ds).unwrap();
    let split = |s| Arc::new(loaded.split(s).clone());
    let data =
        TrainData { train: split(Split::Train), val: split(Split::Val), classes: loaded.classes.clone() };
    let files = (0..data.train.len())
        .map(|i| data.train.image_path(i).unwrap().file_name().unwrap().to_string_lossy().into_owned())
        .collect();
    (data, files)
}

/// A 4x4 HWC i8 feature bank with one scale per image and case-specific feature values.
pub fn write_vfm_bank(
    dir: &Path,
    model: &str,
    channels: usize,
    files: &[String],
    value: impl Fn(usize, usize) -> f32,
) -> String {
    std::fs::create_dir_all(dir).unwrap();
    let elems = 4 * 4 * channels;
    let record_bytes = 4 + elems;
    let scale = 1.0f32 / 64.0;
    let mut bin = Vec::with_capacity(files.len() * record_bytes);
    for slot in 0..files.len() {
        bin.extend_from_slice(&scale.to_le_bytes());
        for i in 0..elems {
            let q = (value(slot, i) / scale).round().clamp(-127.0, 127.0) as i8;
            bin.push(q as u8);
        }
    }
    let meta = serde_json::json!({
        "version":1,"model":model,"license":"Apache-2.0",
        "grid_h":4,"grid_w":4,"channels":channels,"dtype":"i8","layout":"hwc",
        "count":files.len(),"record_bytes":record_bytes,"files":files,
    });
    std::fs::write(dir.join("meta.json"), serde_json::to_vec_pretty(&meta).unwrap()).unwrap();
    std::fs::write(dir.join("features.bin"), bin).unwrap();
    dir.to_string_lossy().into_owned()
}

/// A 64px CPU run retaining the v2 recipe defaults.
pub fn tiny_v2(epochs: u32, batch: usize) -> TrainConfig {
    TrainConfig {
        epochs,
        batch,
        nbs: batch,
        imgsz: 64,
        device: "cpu".into(),
        workers: 0,
        warmup_epochs: 0.0,
        augment: AugmentConfig::none(),
        ..TrainConfig::for_arch("folo2-n")
    }
}

pub fn micro_train_cfg(epochs: u32) -> TrainConfig {
    TrainConfig {
        epochs,
        batch: 4,
        nbs: 8,
        imgsz: 64,
        device: "cpu".into(),
        optimizer: OptimizerChoice::Adamw,
        lr0: 0.002,
        momentum: 0.9,
        warmup_epochs: 0.0,
        workers: 2,
        augment: AugmentConfig::none(),
        ..TrainConfig::default()
    }
}

pub fn cpu_tiny_train_cfg(epochs: u32) -> TrainConfig {
    TrainConfig { batch: 2, nbs: 2, device: "cpu".into(), workers: 0, lr0: 1e-3, ..micro_train_cfg(epochs) }
}

pub fn weights_hash(t: &Trainer) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for nt in t.detector().named_tensors() {
        let bytes: Vec<u8> = match nt.tensor.dtype() {
            DType::I64 => nt.tensor.to_vec::<i64>().unwrap().iter().flat_map(|v| v.to_le_bytes()).collect(),
            _ => f32s(&nt.tensor).iter().flat_map(|v| v.to_le_bytes()).collect(),
        };
        for b in nt.name.bytes().chain(bytes) {
            h = (h ^ b as u64).wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

pub fn patch_safetensors_meta(src: &Path, dst: &Path, edit: impl FnOnce(&mut BTreeMap<String, String>)) {
    let file = ModelFile::open(src).unwrap();
    let raw = std::fs::read(src).unwrap();
    let c = folo_nn::io::safetensors::Container::parse(&raw).unwrap();
    let mut map = c.metadata.unwrap();
    edit(&mut map);
    let tensors: Vec<_> =
        file.tensor_infos().iter().map(|i| (i.name.clone(), file.tensor(&i.name).unwrap())).collect();
    drop(file);
    folo_nn::io::safetensors::write_file(dst, Some(&map), &tensors).unwrap();
}

pub fn save_v2_iou_seed_checkpoint(path: &Path, cfg: &TrainConfig, data: &TrainData) {
    let v2_cfg = FoloV2Config::new("n", data.classes.len()).unwrap().with_iou_head(true);
    let make = || {
        let mut m = FoloV2Model::new(v2_cfg.clone()).unwrap();
        m.set_classes(data.classes.clone()).unwrap();
        m.set_imgsz(cfg.imgsz);
        m
    };
    let (v2, shadow) = (make(), make());
    let meta = Metadata::new(
        FileKind::Checkpoint,
        v2.config().to_model_config().unwrap(),
        data.classes.clone(),
        cfg.imgsz,
    )
    .unwrap();
    let mut train_json = serde_json::to_value(cfg).unwrap();
    train_json["train_images"] = serde_json::json!(data.train.len());
    let groups =
        folo_nn::optim::StandardGroups::from_module(&v2).into_groups(cfg.lr0, cfg.momentum, cfg.weight_decay);
    let opt = folo_nn::optim::AdamW::new(groups).unwrap();
    let steps = data.train.len().div_ceil(cfg.batch) as u64;
    let sched =
        folo_nn::LrSchedule::new(folo_nn::DecayKind::Linear, cfg.epochs as u64, steps, 0.01, 0.0, 0.1, 0.8)
            .unwrap();
    let ema = folo_nn::ModelEma::with_params(shadow, &v2, 0.9999, 2000.0).unwrap();
    let rng = RngState { seed: cfg.seed, streams: Default::default() };
    let parts = CheckpointParts {
        model: &v2,
        ema: Some(&ema),
        optimizer: &opt,
        schedule: &sched,
        rng: &rng,
        epoch: 0,
        best: BestState::default(),
        train_config: &train_json,
    };
    save_checkpoint(path, &meta, &parts).unwrap();
}

#[track_caller]
pub fn run_and_assert_resume_bit_exact_with(
    cfg: TrainConfig,
    data: &TrainData,
    dir_a: &Path,
    dir_b: &Path,
    tag: &str,
    check_initial: impl FnOnce(&Trainer),
    check_resumed: impl FnOnce(&Trainer),
) -> (EventLog, EventLog) {
    let epochs = cfg.epochs;
    let (opts_a, log_a) = train_opts(Some(dir_a));
    let mut a = Trainer::new(cfg.clone(), data.clone(), opts_a).unwrap();
    check_initial(&a);
    let sa = a.run().unwrap();
    assert_eq!((sa.status, sa.epochs_completed), (RunStatus::Completed, epochs), "{tag}: continuous");
    let (mut opts_b1, _) = train_opts(Some(dir_b));
    opts_b1.after_epoch = Some(Box::new(StopAfter(1)));
    let sb1 = Trainer::new(cfg, data.clone(), opts_b1).unwrap().run().unwrap();
    assert_eq!((sb1.status, sb1.epochs_completed), (RunStatus::Stopped, 1), "{tag}: stop after 1");
    let ckpt = dir_b.join("weights/last.folo");
    let (opts_b2, log_b2) = train_opts(Some(dir_b));
    let mut b2 = Trainer::resume(&ckpt, data.clone(), opts_b2, ResumeOverrides::default()).unwrap();
    check_resumed(&b2);
    let sb2 = b2.run().unwrap();
    assert_eq!((sb2.status, sb2.epochs_completed), (RunStatus::Completed, epochs), "{tag}: resumed");
    assert_ckpts_eq(&dir_a.join("weights/last.folo"), &ckpt, tag);
    (log_a, log_b2)
}

#[track_caller]
pub fn run_and_assert_resume_bit_exact(
    cfg: TrainConfig,
    data: &TrainData,
    dir_a: &Path,
    dir_b: &Path,
    tag: &str,
) -> (EventLog, EventLog) {
    run_and_assert_resume_bit_exact_with(cfg, data, dir_a, dir_b, tag, |_| {}, |_| {})
}

pub fn mem_budget(vram: Option<u64>, max_buf: u64, storage: u64) -> MemoryBudget {
    MemoryBudget::new(MemoryLimits::new(vram, max_buf, storage), MemoryUsage::default())
}

pub fn base_auto_batch_req(arch: &str) -> AutoBatchRequest {
    AutoBatchRequest {
        arch: arch.into(),
        imgsz: 640,
        num_classes: 80,
        head: HeadMode::O2m,
        amp: false,
        ema: true,
        optimizer: OptimKind::MuSgd,
        requested_batch: 16,
        nominal_batch: 64,
        target_utilization: DEFAULT_AUTO_BATCH_UTILIZATION,
        max_batch: None,
        val_batch: 0,
        teacher_arch: None,
        teacher_head: HeadMode::O2m,
        teacher_params: None,
        model_config: None,
        teacher_config: None,
        distill_cwd: false,
        distill_vfm_channels: None,
        distill_vfm_p4_channels: None,
        aux_head: false,
    }
}

pub fn json_f32s(v: &serde_json::Value) -> Vec<f32> {
    v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect()
}

pub fn json_bbox(b: &[serde_json::Value]) -> Xyxy {
    let f = |i: usize| b[i].as_f64().expect("number") as f32;
    Xyxy::new(f(0), f(1), f(2), f(3))
}

pub fn json_preds(v: &serde_json::Value) -> Vec<Detection> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|p| {
            let p = p.as_array().unwrap();
            Detection {
                bbox: json_bbox(p),
                score: p[4].as_f64().unwrap() as f32,
                class: p[5].as_u64().unwrap() as u32,
            }
        })
        .collect()
}

pub fn sorted_json_paths(dir: &Path) -> Vec<PathBuf> {
    let mut paths: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "json"))
        .collect();
    paths.sort();
    paths
}

/// Build a full Frontier `folo2-n` model (`wide_p5`, `spatial_pe`, `area_attn`, `aifi_layers=1`,
/// `fdr_loops=2`, `fdr_cls_ctx`, `mhc_neck`, `iou_head`, `o2o`) with active zero-init gates,
/// shrunken `ConvBnAct` & `WsQARepConv3x3` filters (covering dead, capped, lifted, and healthy
/// channels), and randomized BN parameters/running stats for Floor Gauge Normalization tests.
pub fn frontier_v2_gauge_fixture(seed: u64) -> FoloV2Model {
    let mut rng = CoreRng::seed(seed);
    let cfg = FoloV2Config::new("n", 4)
        .unwrap()
        .with_head(HeadMode::O2o)
        .with_wide_p5(true)
        .with_spatial_pe(true)
        .with_area_attn(true)
        .with_aifi_layers(1)
        .with_fdr_loops(2)
        .with_fdr_cls_ctx(true)
        .with_mhc_neck(true)
        .with_iou_head(true);
    let model = FoloV2Model::with_rng(cfg, &mut rng).unwrap();
    let mut fill = |t: &Tensor, lim: f32| {
        init::copy_(t, &Tensor::rand_uniform(t.shape().clone(), -lim, lim, &mut rng)).unwrap();
    };
    {
        let _g = no_grad();
        if let Some(aa) = &model.backbone.area_attn {
            [&aa.gamma1, &aa.gamma2].into_iter().for_each(|t| fill(t, 0.2));
        }
        for blk in model.backbone.aifi.items() {
            [&blk.gamma1, &blk.gamma2].into_iter().for_each(|t| fill(t, 0.2));
        }
        for pad in [&model.neck.pad_p3, &model.neck.pad_p4].into_iter().flatten() {
            fill(&pad.proj.weight, 0.1);
        }
        if let Some(mhc) = &model.neck.mhc_mix {
            fill(&mhc.mix_logits, 1.0);
            for lin in &mhc.proj_out {
                fill(&lin.weight, 0.1);
                if let Some(b) = &lin.bias {
                    fill(b, 0.1);
                }
            }
        }
        if let Some(fdr) = &model.head.fdr {
            if let Some(cp) = &fdr.cls_proj {
                fill(&cp.weight, 0.15);
            }
            for c in [&fdr.box_delta, &fdr.cls_delta].into_iter().chain(fdr.iou_delta.as_ref()) {
                fill(&c.weight, 0.1);
                fill(c.bias.as_ref().unwrap(), 0.1);
            }
            for s in fdr.steps.items() {
                fill(&s.step_gamma, 0.2);
                fill(&s.bias, 0.1);
            }
        }
        let rand_bn = |bn: &folo_nn::BatchNorm2d, rng: &mut CoreRng| {
            for (t, lo, hi) in [
                (&bn.weight, 0.5, 1.5),
                (&bn.bias, -0.3, 0.3),
                (&bn.running_mean, -0.4, 0.4),
                (&bn.running_var, 0.15, 1.25),
            ] {
                t.copy_from(&Tensor::rand_uniform(t.shape().clone(), lo, hi, rng)).unwrap();
            }
        };
        model.for_each_module(&mut |name, m| {
            let any = m as &dyn std::any::Any;
            if let Some(block) = any.downcast_ref::<folo_nn::ConvBnAct>()
                && !name.contains("stem")
                && let Some(bn) = &block.bn
            {
                block.conv.weight.copy_from(&block.conv.weight.mul_scalar(0.4).unwrap()).unwrap();
                rand_bn(bn, &mut rng);
            } else if let Some(rep) = any.downcast_ref::<folo_vision::model::v2::WsQARepConv3x3>()
                && let (Some(b), Some(bn)) = (&rep.branches, &rep.bn)
            {
                let c_out = rep.out_channels;
                for w in [&b.w3x3, &b.w1x3, &b.w3x1, &b.w1x1] {
                    let mut vals = f32s(w);
                    let fan = vals.len() / c_out;
                    for c in 0..c_out {
                        let scale = match c % 8 {
                            0 => 0.0,
                            1 => 0.12,
                            2 => 1.9,
                            _ => 0.38,
                        };
                        vals[c * fan..(c + 1) * fan].iter_mut().for_each(|v| *v *= scale);
                    }
                    w.copy_from(&Tensor::from_vec(vals, w.shape()).unwrap()).unwrap();
                }
                if let Some(g) = &b.gamma_id {
                    let g_vals: Vec<f32> = (0..c_out)
                        .map(|c| match c % 8 {
                            0 => 0.0,
                            1 => 0.12,
                            2 => 1.8,
                            3 => -0.35,
                            _ => 0.32,
                        })
                        .collect();
                    g.copy_from(&Tensor::from_vec(g_vals, [c_out]).unwrap()).unwrap();
                }
                rand_bn(bn, &mut rng);
            }
        });
    }
    model.eval();
    model
}

/// Collect per-output-channel L2 norms for every unfused bias-free `ConvBnAct` and `WsQARepConv3x3`
/// (`effective_weight`) inside `model`.
pub fn gauge_channel_norms(model: &dyn Module) -> (Vec<f32>, Vec<f32>) {
    let push_norms = |dst: &mut Vec<f32>, t: &Tensor, c_out: usize| {
        let w = f32s(t);
        let fan = w.len() / c_out;
        dst.extend((0..c_out).map(|c| {
            w[c * fan..(c + 1) * fan].iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>().sqrt() as f32
        }));
    };
    let (mut cba, mut rep) = (Vec::new(), Vec::new());
    let mut visit = |m: &dyn Module| {
        let any = m as &dyn std::any::Any;
        if let Some(block) = any.downcast_ref::<folo_nn::ConvBnAct>()
            && block.conv.bias.is_none()
            && block.bn.is_some()
        {
            push_norms(&mut cba, &block.conv.weight, block.conv.weight.dims()[0]);
        } else if let Some(block) = any.downcast_ref::<folo_vision::model::v2::WsQARepConv3x3>()
            && !block.is_fused()
            && block.branches.is_some()
            && block.bn.is_some()
        {
            push_norms(&mut rep, &block.effective_weight().unwrap(), block.out_channels);
        }
    };
    visit(model);
    model.for_each_module(&mut |_, m| visit(m));
    (cba, rep)
}

/// Check the expected norm changes after gauge transformation.
#[track_caller]
pub fn assert_gauge_norms_lifted(before: &[f32], after: &[f32], tag: &str) {
    assert_eq!(before.len(), after.len(), "{tag}: len mismatch");
    for (i, (&b, &a)) in before.iter().zip(after).enumerate() {
        assert!(b.is_finite() && a.is_finite(), "{tag}[{i}]: non-finite ({b} -> {a})");
        let target = folo_vision::train::GAUGE_TARGET_NORM;
        let want = if b <= 1e-4 || b >= target { b } else { (b * 4.0).min(target) };
        assert!((a - want).abs() <= 1e-4 * want.max(1.0), "{tag}[{i}]: before={b}, after={a}, want={want}");
    }
}

/// Apply Floor Gauge Normalization to a frontier `FoloV2Model` on CPU or GPU, verifying `eval()` parity
/// (`< 1e-5`), per-channel L2 norm lifting for both `ConvBnAct` and `WsQARepConv3x3`, and `fuse()` parity
/// (`< 1e-5`) while leaving `model` fused at exit.
#[track_caller]
pub fn assert_frontier_v2_gauge_norm_and_fuse(
    model: &mut FoloV2Model,
    x: &Tensor,
    tag: &str,
) -> folo_vision::train::GaugeNormReport {
    let ids: Vec<_> = model.parameters().iter().map(Tensor::id).collect();
    let device = x.device();
    if !device.is_cpu() {
        model.to_device(device).unwrap();
    }
    let fused_before = model.fused_eval_clone().unwrap();
    let eval_snapshot = |m: &FoloV2Model| {
        let _g = no_grad();
        (
            m.forward_head(x, HeadMode::O2m).unwrap(),
            m.forward_head(x, HeadMode::O2o).unwrap(),
            gauge_channel_norms(m),
        )
    };
    let (o2m_before, o2o_before, (cba_before, rep_before)) = eval_snapshot(model);
    let report = folo_vision::train::apply_floor_gauge_norm(model).unwrap();
    assert!(
        report.rep_layers_visited >= 22 && report.rep_layers_rescaled == report.rep_layers_visited,
        "{tag}: {report:?}"
    );
    // The in-place transformation must preserve parameter identity. Fusion below
    // deliberately replaces parameters, so verify both invariants before fusing.
    assert_eq!(model.parameters().iter().map(Tensor::id).collect::<Vec<_>>(), ids, "{tag}: parameter IDs");
    assert!(model.named_tensors().iter().all(|nt| nt.tensor.device() == device), "{tag}: device");
    let (o2m_after, o2o_after, (cba_after, rep_after)) = eval_snapshot(model);
    for (name, a, b) in [
        ("o2m box", &o2m_after.box_raw, &o2m_before.box_raw),
        ("o2m cls", &o2m_after.cls_raw, &o2m_before.cls_raw),
        ("o2m iou", o2m_after.iou_raw.as_ref().unwrap(), o2m_before.iou_raw.as_ref().unwrap()),
        ("o2o cls", &o2o_after.cls_raw, &o2o_before.cls_raw),
    ] {
        let diff = max_abs_diff(a, b);
        assert!(diff < 1e-5, "{tag} {name} eval diff {diff:.3e} >= 1e-5");
    }
    assert!(!cba_before.is_empty() && !rep_before.is_empty());
    assert_gauge_norms_lifted(&cba_before, &cba_after, &format!("{tag} ConvBnAct"));
    assert_gauge_norms_lifted(&rep_before, &rep_after, &format!("{tag} WsQARepConv3x3"));
    model.fuse().unwrap();
    for (before_t, after_t) in fused_before.named_tensors().iter().zip(model.named_tensors()) {
        assert_eq!(before_t.name, after_t.name);
        let diff = max_abs_diff(&before_t.tensor, &after_t.tensor);
        assert!(diff < 1e-5, "{tag} fused tensor `{}` diff {diff:.3e} >= 1e-5", before_t.name);
    }
    report
}

/// Write a tiny 2-class synthetic YOLO dataset into `dir`, open it unweighted, then write a
/// `soft_scores.jsonl` marking odd training entries as pseudo with `pseudo_score` and reopen it.
/// Return both datasets and the counts of pseudo-labeled and total training boxes.
pub fn write_soft_yolo_dataset(
    dir: &std::path::Path,
    images: usize,
    val_fraction: f32,
    seed: u64,
    pseudo_score: f32,
) -> (TrainData, TrainData, usize, usize) {
    let to_td = |d: folo_data::LoadedDataset| TrainData {
        train: std::sync::Arc::new(d.train),
        val: std::sync::Arc::new(d.val),
        classes: d.classes,
    };
    folo_data::synthetic::write_yolo(
        &folo_data::synthetic::SyntheticConfig {
            images,
            val_fraction,
            imgsz: 64,
            seed,
            classes: vec!["circle".into(), "square".into()],
            ..Default::default()
        },
        dir,
        folo_data::ImageFormat::Png,
    )
    .unwrap();
    let plain = folo_data::open(dir).unwrap();
    let mut lines = String::new();
    let (mut pseudo_boxes, mut total) = (0, 0);
    for (i, e) in plain.train.entries().iter().enumerate() {
        let name = e.image.file_name().unwrap().to_str().unwrap();
        let is_pseudo = i % 2 == 1;
        total += e.boxes.len();
        if is_pseudo {
            pseudo_boxes += e.boxes.len();
        }
        let sc = if is_pseudo { pseudo_score } else { 1.0f32 };
        lines.push_str(&format!(
            "{{\"file\":\"{name}\",\"is_pseudo\":{is_pseudo},\"scores\":{}}}\n",
            serde_json::to_string(&vec![sc; e.boxes.len()]).unwrap()
        ));
    }
    std::fs::write(dir.join("soft_scores.jsonl"), lines).unwrap();
    let soft = folo_data::open(dir).unwrap();
    assert!(soft.train.entries().iter().any(|e| e.weights.is_some()));
    (to_td(plain), to_td(soft), pseudo_boxes, total)
}
