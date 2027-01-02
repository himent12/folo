//! Shared GPU test helpers: adapter setup, tolerance checks, model/input/dataset builders, and resume checks.
#![allow(dead_code)]

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

pub use super::detections::det_bits;
use folo_api::{RunEvent, RunStatus};
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::Image;
use folo_gpu::GpuContext;
use folo_nn::io::ModelFile;
use folo_nn::{GradScaler, Module};
use folo_test_support::TestFile;
use folo_vision::model::{FoloModel, ModelConfig};
use folo_vision::nms::NmsConfig;
use folo_vision::predict::{PredictConfig, Predictor, f16_unavailable};
use folo_vision::train::ResumeOverrides;
use folo_vision::{Precision, TrainConfig, TrainData, TrainOptions, Trainer};

pub fn gpu_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|p| p.into_inner())
}

fn shared_ctx() -> Option<GpuContext> {
    folo_gpu::request_tensor_cores();
    match GpuContext::shared() {
        Ok(c) => Some(c),
        Err(e) => {
            eprintln!("note: skipping GPU test, no adapter: {e}");
            None
        }
    }
}

pub fn gpu() -> Option<(Device, GpuContext)> {
    folo_gpu::poison_uninit(false);
    let ctx = shared_ctx()?;
    if ctx.summary().device_type == "Cpu" && std::env::var("FOLO_GPU_TEST_SOFTWARE").is_err() {
        eprintln!("note: skipping GPU test on software adapter {}", ctx.summary().name);
        return None;
    }
    ctx.set_tensor_cores(false);
    Some((folo_gpu::init().ok()?, ctx))
}

pub fn gpu_dev() -> Option<Device> {
    gpu().map(|(d, _)| d)
}

pub fn with_locked_gpu(f: impl FnOnce(Device, GpuContext)) {
    let _g = gpu_lock();
    if let Some((dev, ctx)) = gpu() {
        f(dev, ctx);
    }
}

pub fn gpu_f16() -> Option<Device> {
    let dev = gpu_dev()?;
    if let Some(why) = f16_unavailable(dev) {
        eprintln!("note: skipping f16 test: {why}");
        return None;
    }
    Some(dev)
}

pub fn gpu_tc_only() -> Option<(Device, GpuContext, MutexGuard<'static, ()>)> {
    let guard = gpu_lock();
    folo_gpu::poison_uninit(false);
    let ctx = shared_ctx()?;
    if !ctx.caps().coop_f16 {
        let why = folo_gpu::kernels::coop::adapter_unavailable_reason(ctx.adapter());
        let no_f16 = std::env::var("FOLO_GPU_NO_F16").is_ok_and(|v| v != "0" && !v.is_empty());
        assert!(why.is_some() || no_f16, "adapter qualifies but: {}", ctx.tensor_cores_status());
        eprintln!("note: skipping tensor-core test: {}", ctx.tensor_cores_status());
        return None;
    }
    let dev = folo_gpu::init().ok()?;
    ctx.set_tensor_cores(true);
    Some((dev, ctx, guard))
}

pub fn gpu_with_tc(poison: bool) -> Option<(Device, GpuContext, MutexGuard<'static, ()>)> {
    let guard = gpu_lock();
    let (dev, ctx) = gpu()?;
    if poison {
        folo_gpu::poison_uninit(true);
    }
    if ctx.caps().coop_f16 {
        ctx.set_tensor_cores(true);
    }
    Some((dev, ctx, guard))
}

pub fn gpu_modes(ctx: &GpuContext, dev: Option<Device>) -> Vec<(DType, bool)> {
    let mut modes = vec![(DType::F32, false)];
    let (f16, tc) = match dev {
        Some(d) => (f16_unavailable(d).is_none(), ctx.can_enable_tensor_cores()),
        None => (ctx.caps().shader_f16, ctx.caps().coop_f16),
    };
    if f16 {
        modes.push((DType::F16, false));
        if tc {
            modes.push((DType::F16, true));
        }
    }
    modes
}

/// RAII guard restoring the process-wide storage preflight cap on drop.
pub struct PreflightCapGuard(Option<u64>);
impl PreflightCapGuard {
    /// Set a temporary storage preflight cap in bytes.
    pub fn set(cap: u64) -> Self {
        Self(folo_gpu::set_storage_preflight_cap(Some(cap)))
    }
}
impl Drop for PreflightCapGuard {
    fn drop(&mut self) {
        folo_gpu::set_storage_preflight_cap(self.0);
    }
}

/// RAII guard restoring the process-wide storage slot cap on drop.
pub struct SlotsCapGuard(Option<u32>);
impl SlotsCapGuard {
    /// Set a temporary storage slot cap.
    pub fn set(cap: Option<u32>) -> Self {
        Self(folo_gpu::set_storage_slots_cap(cap))
    }
}
impl Drop for SlotsCapGuard {
    fn drop(&mut self) {
        folo_gpu::set_storage_slots_cap(self.0);
    }
}

/// Copy all named tensors from `src` into `dst` without tracking gradients.
pub fn copy_module_state(dst: &dyn Module, src: &dyn Module) {
    let _g = no_grad();
    dst.named_tensors()
        .iter()
        .zip(src.named_tensors())
        .for_each(|(d, s)| d.tensor.copy_from(&s.tensor).unwrap());
}

/// Assert that every kernel name in `required` appears in `ops`.
#[track_caller]
pub fn assert_has_ops(ops: &[&str], required: &[&str], tag: &str) {
    for &op in required {
        assert!(ops.contains(&op), "{tag}: missing {op} in {ops:?}");
    }
}

/// Run `f` while tracing GPU kernel dispatches on `ctx`, returning `(output, op_names)`.
pub fn trace_ops<T>(ctx: &GpuContext, f: impl FnOnce() -> T) -> (T, Vec<&'static str>) {
    ctx.trace_begin();
    let out = f();
    (out, ctx.trace_end().into_iter().map(|o| o.name).collect())
}

pub fn f32s(t: &Tensor) -> Vec<f32> {
    t.to_vec::<f32>().unwrap()
}

pub fn on_dev(t: &Tensor, dev: Device) -> Tensor {
    t.to_device(dev).unwrap()
}

#[track_caller]
pub fn close_slice(got: &[f32], want: &[f32], atol: f32, rtol: f32, what: &str) {
    assert!(!got.is_empty() && got.len() == want.len(), "{what}: len {} vs {}", got.len(), want.len());
    let (i, e) = got.iter().zip(want).enumerate().fold((0usize, f32::NEG_INFINITY), |w, (i, (&a, &b))| {
        assert!(a.is_finite() && b.is_finite(), "{what}[{i}]: {a} vs {b}");
        let d = (a - b).abs() - rtol * b.abs();
        if d > w.1 { (i, d) } else { w }
    });
    assert!(e <= atol, "{what}[{i}]: {} vs {} (atol {atol}, rtol {rtol})", got[i], want[i]);
}

#[track_caller]
pub fn close_tensor(got: &Tensor, want: &Tensor, atol: f32, rtol: f32, what: &str) {
    assert_eq!(got.dims(), want.dims(), "{what}: shape");
    close_slice(&f32s(got), &f32s(want), atol, rtol, what);
}

#[track_caller]
pub fn close_scale(got: &[f32], want: &[f32], atol: f32, rel: f32, nonzero: bool, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    assert!(got.iter().chain(want).all(|v| v.is_finite()), "{what}: finite");
    let scale = want.iter().fold(0f32, |m, v| m.max(v.abs()));
    assert!(!nonzero || scale > 0.0, "{what}: content");
    let worst = got.iter().zip(want).map(|(g, w)| (g - w).abs()).fold(0f32, f32::max);
    assert!(worst <= atol + rel * scale, "{what}: diff {worst} vs scale {scale}");
}

fn randomize_bn(m: &dyn Module, seed: u64, cls_bias: Option<f32>) {
    let (rng, _g) = (&mut Rng::seed(seed), no_grad());
    for t in m.named_tensors() {
        let n = t.tensor.numel();
        if t.name.ends_with("running_mean") {
            t.tensor.copy_from(&Tensor::rand_uniform([n], -0.2, 0.2, rng)).unwrap();
        } else if t.name.ends_with("running_var") {
            t.tensor.copy_from(&Tensor::rand_uniform([n], 0.5, 1.5, rng)).unwrap();
        } else if let Some(bias) = cls_bias
            && t.name.contains("cls.")
            && t.name.ends_with(".out.bias")
        {
            t.tensor.copy_from(&t.tensor.zeros_like().unwrap().add_scalar(bias).unwrap()).unwrap();
        }
    }
}

pub fn folo_model(nc: usize, head: &str, cls_bias: Option<f32>) -> FoloModel {
    let mut cfg = ModelConfig::new("n", nc).unwrap();
    cfg.head = head.into();
    let m = FoloModel::new(cfg).unwrap();
    randomize_bn(&m, 3, cls_bias);
    m
}

pub fn folo_infer(nc: usize, head: &str, dev: Device, dt: DType, bias: f32, tag: &str) -> FoloModel {
    let path = TestFile::new(&format!("{tag}-{head}-{nc}"), "m.folo");
    folo_model(nc, head, Some(bias)).save(&path).unwrap();
    FoloModel::from_file_for_inference(&ModelFile::open(&path).unwrap(), dev, dt).unwrap()
}

pub fn rand_input(dims: [usize; 4], seed: u64, dev: Device, dt: DType) -> Tensor {
    on_dev(&Tensor::rand_uniform(dims, 0.0, 1.0, &mut Rng::seed(seed)), dev).to_dtype(dt).unwrap()
}

pub fn noisy_image(w: u32, h: u32, seed: u32) -> Image {
    let data = (0..w * h * 3)
        .map(|i| {
            let (p, c) = (i / 3, i % 3);
            let n = (i.wrapping_mul(2654435761).wrapping_add(seed) >> 24) & 63;
            (((p % w) * 7 + (p / w) * 3 + c * 50 + n) % 256) as u8
        })
        .collect();
    Image::from_raw(w, h, data).unwrap()
}

#[track_caller]
pub fn assert_decode_gap(
    a: &FoloModel,
    b: &FoloModel,
    x: &Tensor,
    tc: Option<(&GpuContext, bool, bool)>,
    what: &str,
) {
    let nms = NmsConfig { conf: 0.0, ..NmsConfig::default() };
    let run = |m: &FoloModel, on: Option<(&GpuContext, bool)>| {
        if let Some((ctx, flag)) = on {
            ctx.set_tensor_cores(flag);
        }
        m.predict_raw(&x.to_dtype(m.dtype()).unwrap(), &nms).unwrap()
    };
    let (want, got) = (run(a, tc.map(|(c, fa, _)| (c, fa))), run(b, tc.map(|(c, _, fb)| (c, fb))));
    if let Some((ctx, _, _)) = tc {
        ctx.set_tensor_cores(true);
    }
    let (mut ds, mut db) = (0f32, 0f32);
    assert_eq!(want.images.len(), got.images.len(), "{what}: batch len");
    for (w, g) in want.images.iter().zip(&got.images) {
        assert_eq!((w.scores.len(), w.boxes.len()), (g.scores.len(), g.boxes.len()));
        for (p, q) in w.scores.iter().zip(&g.scores) {
            assert!(p.is_finite() && q.is_finite(), "{what}: non-finite score ({p} vs {q})");
            ds = ds.max((p - q).abs());
        }
        for (p, q) in w.boxes.iter().zip(&g.boxes) {
            for (u, v) in p.to_array().into_iter().zip(q.to_array()) {
                assert!(u.is_finite() && v.is_finite(), "{what}: non-finite box ({u} vs {v})");
                db = db.max((u - v).abs() - 0.01 * u.abs());
            }
        }
    }
    assert!(ds <= 2e-2 && db <= 1.5, "{what}: score gap {ds:.2e}, box gap {db:.3}");
}

#[track_caller]
pub fn assert_f16_predictor_matches_f32(
    dev: Device,
    ctx: Option<&GpuContext>,
    tag: &str,
) -> (Predictor, Image) {
    let path = TestFile::new(tag, "m.folo");
    folo_model(3, "o2m", Some(0.0)).save(&path).unwrap();
    let cfg = PredictConfig { imgsz: 96, conf: 0.3, max_det: 7, ..PredictConfig::default() };
    let (p32, p16) = (
        Predictor::open_on(&path, cfg.clone(), dev, Precision::F32).unwrap(),
        Predictor::open_on(&path, cfg, dev, Precision::F16).unwrap(),
    );
    assert!(
        p32.precision() == Precision::F32 && p16.precision() == Precision::F16 && p16.fallback().is_none()
    );
    let img = Image::from_raw(
        120,
        80,
        (0..120u32 * 80 * 3).map(|i| ((i * 37 + i / 360 * 11) % 256) as u8).collect(),
    )
    .unwrap();
    if let Some(c) = ctx {
        c.set_tensor_cores(false);
    }
    let a = p32.predict(&img).unwrap();
    if let Some(c) = ctx {
        c.set_tensor_cores(true);
    }
    let b = p16.predict(&img).unwrap();
    assert!(!a.detections.is_empty() && a.detections.len() == b.detections.len());
    for w in &a.detections {
        assert!(
            b.detections.iter().any(|d| d.class == w.class
                && (d.score - w.score).abs() < 2e-2
                && d.bbox.to_array().iter().zip(w.bbox.to_array()).all(|(g, t)| (g - t).abs() < 2.0)),
            "{tag}: no match {w:?}"
        );
    }
    (p16, img)
}

pub fn synth_data(images: usize, val: usize, imgsz: u32, seed: u64, max_obj: usize) -> TrainData {
    let mut cfg = super::shapes_cfg(images - val, val, imgsz, seed, &["circle", "square"]);
    cfg.max_objects = max_obj;
    super::synth_train_data(&cfg)
}

pub fn gpu_train_cfg(epochs: u32, batch: usize, nbs: usize, amp: bool) -> TrainConfig {
    TrainConfig { batch, nbs, imgsz: 128, device: "gpu:0".into(), amp, ..super::micro_train_cfg(epochs) }
}

pub fn stopping_opts(stop_after: Option<u32>, log: Option<Arc<Mutex<Vec<RunEvent>>>>) -> TrainOptions {
    let o = TrainOptions { step_interval: std::time::Duration::ZERO, ..TrainOptions::default() };
    let stop = o.stop.clone();
    TrainOptions {
        events: Some(Box::new(move |e| {
            if let RunEvent::Epoch(x) = e
                && Some(x.epoch) == stop_after
            {
                stop.store(true, Ordering::Relaxed);
            }
            if let Some(log) = &log {
                log.lock().unwrap().push(e.clone());
            }
        })),
        ..o
    }
}

pub fn log_messages(log: &Mutex<Vec<RunEvent>>) -> Vec<String> {
    log.lock()
        .unwrap()
        .iter()
        .filter_map(|e| if let RunEvent::Log(l) = e { Some(l.message.clone()) } else { None })
        .collect()
}

pub fn ckpt_tensors(path: &Path) -> Vec<(String, Vec<u8>)> {
    let f = ModelFile::open(path).unwrap();
    let mut names: Vec<String> = f.tensor_infos().iter().map(|i| i.name.clone()).collect();
    names.sort();
    names
        .into_iter()
        .map(|n| {
            let t = f.tensor(&n).unwrap();
            let bytes = match t.dtype() {
                DType::I64 => t.to_vec::<i64>().unwrap().iter().flat_map(|v| v.to_le_bytes()).collect(),
                _ => f32s(&t).iter().flat_map(|v| v.to_le_bytes()).collect(),
            };
            (n, bytes)
        })
        .collect()
}

#[track_caller]
pub fn assert_ckpts_eq(a: &Path, b: &Path, msg: &str) {
    let (ta, tb) = (ckpt_tensors(a), ckpt_tensors(b));
    assert_eq!(ta.len(), tb.len(), "{msg}: tensor count");
    for ((na, va), (nb, vb)) in ta.iter().zip(&tb) {
        assert!(na == nb && va == vb, "{msg}: tensor {na} differs");
    }
}

/// Run an uninterrupted 2-epoch GPU training run and a 1+1 resumed run, asserting bit-exact final checkpoints.
#[track_caller]
pub fn assert_gpu_resume_bit_exact(
    dev: Device,
    cfg: TrainConfig,
    td: TrainData,
    root: &Path,
    tag: &str,
) -> (Trainer, Trainer, PathBuf, PathBuf, Vec<String>) {
    assert_gpu_resume_bit_exact_with(dev, cfg, td, root, tag, None, |_| {}, |_| {})
}

/// Run an uninterrupted 2-epoch GPU training run and a 1+1 resumed run with optional initial
/// weights and trainer inspection hooks, asserting bit-exact final checkpoints.
#[allow(clippy::too_many_arguments)]
#[track_caller]
pub fn assert_gpu_resume_bit_exact_with(
    dev: Device,
    cfg: TrainConfig,
    td: TrainData,
    root: &Path,
    tag: &str,
    weights: Option<PathBuf>,
    check_init: impl FnOnce(&Trainer),
    check_resumed: impl FnOnce(&Trainer),
) -> (Trainer, Trainer, PathBuf, PathBuf, Vec<String>) {
    let log: Arc<Mutex<Vec<RunEvent>>> = Arc::default();
    let is_amp = cfg.amp;
    let opts = |stop, l| TrainOptions { weights: weights.clone(), ..stopping_opts(stop, l) };
    let mut a = Trainer::new(cfg.clone(), td.clone(), opts(None, Some(Arc::clone(&log)))).unwrap();
    assert_eq!(a.device(), dev);
    if is_amp {
        assert_eq!(a.loss_scaler().map(GradScaler::scale), Some(65536.0));
    }
    check_init(&a);
    let sa = a.run().unwrap();
    assert_eq!((sa.status, sa.epochs_completed), (RunStatus::Completed, 2));
    assert!(sa.epochs.iter().all(|e| e.train_loss.total.is_finite() && e.val.map50.is_finite()));
    std::fs::create_dir_all(root).unwrap();
    let (pa, ckpt, pb) = (
        root.join(format!("{tag}-a.folo")),
        root.join(format!("{tag}-b1.folo")),
        root.join(format!("{tag}-b2.folo")),
    );
    a.save_checkpoint(&pa).unwrap();

    let mut b = Trainer::new(cfg, td.clone(), opts(Some(1), None)).unwrap();
    let sb = b.run().unwrap();
    assert_eq!((sb.status, sb.epochs_completed), (RunStatus::Stopped, 1));
    b.save_checkpoint(&ckpt).unwrap();
    let over = ResumeOverrides { device: Some("gpu:0".into()), ..Default::default() };
    let mut r = Trainer::resume(&ckpt, td, stopping_opts(None, None), over).unwrap();
    assert_eq!((r.device(), r.epochs_completed()), (dev, 1));
    check_resumed(&r);
    assert_eq!(r.run().unwrap().epochs_completed, 2);
    r.save_checkpoint(&pb).unwrap();
    assert_ckpts_eq(&pa, &pb, tag);
    (a, r, ckpt, pb, log_messages(&log))
}

pub fn poison_restore_opts(
    slot: Arc<Mutex<Option<(Tensor, Tensor)>>>,
    warns: Arc<AtomicUsize>,
    trigger: impl Fn(u32, u64) -> bool + Send + 'static,
) -> TrainOptions {
    TrainOptions {
        step_interval: std::time::Duration::ZERO,
        events: Some(Box::new(move |ev| match ev {
            RunEvent::Step(s) if trigger(s.epoch, s.step) => {
                if let Some((w, _)) = slot.lock().unwrap().as_ref() {
                    let _g = no_grad();
                    w.fill_assign(f32::NAN).unwrap();
                }
            }
            RunEvent::Log(l) if l.message.contains("non-finite loss") => {
                warns.fetch_add(1, Ordering::SeqCst);
                if let Some((w, saved)) = slot.lock().unwrap().as_ref() {
                    let _g = no_grad();
                    w.copy_from(saved).unwrap();
                }
            }
            _ => {}
        })),
        ..TrainOptions::default()
    }
}

pub fn capture_stem_weight(slot: &Mutex<Option<(Tensor, Tensor)>>, m: &FoloModel) {
    let _g = no_grad();
    let w = m.backbone.stem.conv.weight.clone();
    *slot.lock().unwrap() = Some((w.clone(), w.mul_scalar(1.0).unwrap()));
}
