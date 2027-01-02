//! Shared unit-test helpers for `folo-vision` internal tests (`#[cfg(test)]`).

use std::collections::HashMap;
use std::fmt::Debug;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use folo_core::rng::Rng;
use folo_core::testing::GradCheck;
use folo_core::{DType, Device, Grads, Tensor, no_grad};
use folo_data::synthetic::{SyntheticConfig, SyntheticDataset};
use folo_data::{Dataset, Split};
use folo_nn::{Linear, Module, init};
use serde::{Serialize, de::DeserializeOwned};

use crate::boxes::Xyxy;
use crate::metrics::Truth;
use crate::model::v2::{FoloV2Config, FoloV2Model};
use crate::nms::{Detection, NmsConfig};

/// Copy any CPU/GPU `F32`/`F16` tensor to a host `Vec<f32>`.
pub(crate) fn f32v(t: &Tensor) -> Vec<f32> {
    let t = if t.dtype() == DType::F32 { t.clone() } else { t.to_dtype(DType::F32).unwrap() };
    let t = if t.device().is_cpu() { t } else { t.to_device(Device::Cpu).unwrap() };
    t.to_vec::<f32>().unwrap()
}

/// Maximum absolute difference between two equal-length finite slices (panics on non-finite values).
#[track_caller]
pub(crate) fn max_abs_diff(x: &[f32], y: &[f32]) -> f32 {
    assert_eq!(x.len(), y.len());
    assert!(x.iter().chain(y).all(|v| v.is_finite()), "non-finite value");
    x.iter().zip(y).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max)
}

/// Check equal lengths, finite values and the requested absolute tolerance.
#[track_caller]
pub(crate) fn assert_slice_close(got: &[f32], want: &[f32], tol: f32, tag: &str) {
    assert_eq!(got.len(), want.len(), "{tag}: length mismatch {} != {}", got.len(), want.len());
    for (i, (&a, &b)) in got.iter().zip(want).enumerate() {
        assert!(a.is_finite() && b.is_finite() && (a - b).abs() < tol, "{tag}[{i}]: {a} vs {b} (tol={tol})");
    }
}

/// Read both tensors as f32 and compare every element within tolerance.
#[track_caller]
pub(crate) fn assert_tensors_close(got: &Tensor, want: &Tensor, tol: f32, tag: &str) {
    assert_eq!(got.dims(), want.dims(), "{tag}: shape mismatch");
    assert_slice_close(&f32v(got), &f32v(want), tol, tag);
}

/// Require a finite gradient of sufficient magnitude for each parameter.
#[track_caller]
pub(crate) fn assert_all_params_finite_nonzero(m: &dyn Module, grads: &Grads, min_abs: f32) {
    for (name, p) in m.named_parameters() {
        let g = grads.get(&p).unwrap_or_else(|| panic!("missing grad for {name}"));
        let vals = f32v(g);
        assert!(
            vals.iter().all(|v| v.is_finite()) && vals.iter().any(|v| v.abs() > min_abs),
            "non-finite or zero grad on {name}"
        );
    }
}

/// Compare the autograd gradient of every parameter of `m` with central finite differences of `f`, which must run `m`.
///
/// Like [`grad_check_with`](folo_core::testing::grad_check_with), this weights every output element at random, so `f`
/// returns its outputs as they are: a mean would shrink the gradients below `atol`. A parameter whose largest gradient
/// is not well above `atol` fails, because a wrong gradient could pass there. The largest gradient is always checked.
pub(crate) fn assert_param_grads_match_finite_differences(
    m: &dyn Module,
    f: impl Fn() -> folo_core::Result<Tensor>,
    opts: &GradCheck,
) {
    let mut rng = Rng::seed(opts.seed);
    let y = f().unwrap();
    let weights = Tensor::rand_uniform(y.shape().clone(), -1.0, 1.0, &mut rng);
    let grads = y.mul(&weights).unwrap().sum_all().unwrap().backward().unwrap();
    drop(y);
    let weights = f32v(&weights);
    let loss = || -> f64 {
        let _g = no_grad();
        f32v(&f().unwrap()).iter().zip(&weights).map(|(&y, &w)| f64::from(y) * f64::from(w)).sum()
    };
    for (name, p) in m.named_parameters() {
        let base = f32v(&p);
        let analytic = f32v(grads.get(&p).unwrap_or_else(|| panic!("missing grad for {name}")));
        assert!(analytic.iter().all(|v| v.is_finite()), "the gradient of {name} is not finite");
        let largest =
            (0..base.len()).max_by(|&a, &b| analytic[a].abs().total_cmp(&analytic[b].abs())).unwrap();
        let peak = f64::from(analytic[largest].abs());
        assert!(peak > 5.0 * opts.atol, "the gradient of {name} is too small to check: {peak}");
        let mut elems: Vec<usize> = (0..base.len()).collect();
        if opts.max_checks > 0 && elems.len() > opts.max_checks {
            rng.shuffle(&mut elems);
            elems.truncate(opts.max_checks);
            elems.push(largest);
        }
        let write = |v: Vec<f32>| init::copy_(&p, &Tensor::from_vec(v, p.shape()).unwrap()).unwrap();
        for e in elems {
            let probe = |delta: f64| {
                let mut v = base.clone();
                v[e] = (f64::from(v[e]) + delta) as f32;
                write(v);
                loss()
            };
            let (numeric, a) =
                ((probe(opts.eps) - probe(-opts.eps)) / (2.0 * opts.eps), f64::from(analytic[e]));
            assert!(
                numeric.is_finite()
                    && (a - numeric).abs() <= opts.atol + opts.rtol * a.abs().max(numeric.abs()),
                "{name}[{e}]: analytic {a:.6} vs numeric {numeric:.6}"
            );
        }
        write(base);
    }
}

/// Fill an existing test tensor from the seeded uniform stream.
pub(crate) fn copy_uniform(t: &Tensor, lo: f32, hi: f32, rng: &mut Rng) {
    init::copy_(t, &Tensor::rand_uniform(t.shape().clone(), lo, hi, rng)).unwrap();
}

/// Fill the linear weights and bias using their separate bounds.
pub(crate) fn randomize_linear(lin: &Linear, w_bound: f32, b_bound: f32, rng: &mut Rng) {
    copy_uniform(&lin.weight, -w_bound, w_bound, rng);
    if let Some(b) = &lin.bias {
        copy_uniform(b, -b_bound, b_bound, rng);
    }
}

/// Copy matching named tensors between test modules.
pub(crate) fn copy_matching_state(src: &dyn Module, dst: &dyn Module) {
    let _g = no_grad();
    let map: HashMap<String, Tensor> = src.named_tensors().into_iter().map(|t| (t.name, t.tensor)).collect();
    for t in dst.named_tensors() {
        if let Some(s) = map.get(&t.name) {
            t.tensor.copy_from(s).unwrap();
        }
    }
}

/// Return `(Device, GpuContext)` when a non-CPU hardware GPU adapter is available.
pub(crate) fn hardware_gpu() -> Option<(Device, folo_gpu::GpuContext)> {
    let ctx = folo_gpu::GpuContext::shared().ok()?;
    if ctx.summary().device_type == "Cpu" {
        return None;
    }
    Some((folo_gpu::init().ok()?, ctx))
}

/// Use a software adapter for parity tests only when explicitly requested.
pub(crate) fn test_gpu_context() -> Option<(Device, folo_gpu::GpuContext)> {
    let ctx = folo_gpu::GpuContext::shared().ok()?;
    if ctx.summary().device_type == "Cpu" && std::env::var("FOLO_GPU_TEST_SOFTWARE").is_err() {
        return None;
    }
    Some((folo_gpu::init().ok()?, ctx))
}

/// The context behind [`private_gpu_context`], lent to one test until this drops, which also frees its cached
/// buffers.
pub(crate) struct PrivateGpu {
    ctx: folo_gpu::GpuContext,
    _turn: MutexGuard<'static, ()>,
}

impl std::ops::Deref for PrivateGpu {
    type Target = folo_gpu::GpuContext;
    fn deref(&self) -> &Self::Target {
        &self.ctx
    }
}

impl Drop for PrivateGpu {
    fn drop(&mut self) {
        let _ = self.ctx.release_memory();
    }
}

/// Like [`test_gpu_context`], but on a second context that tests use one at a time: a dispatch trace sees
/// everything a context runs, so tests that count dispatches cannot share one with tests in other threads.
pub(crate) fn private_gpu_context() -> Option<(Device, PrivateGpu)> {
    static TURN: Mutex<()> = Mutex::new(());
    static CTX: OnceLock<Option<folo_gpu::GpuContext>> = OnceLock::new();
    test_gpu_context()?;
    let turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let dev = Device::Gpu(60);
    let ctx = CTX.get_or_init(|| {
        let ctx = folo_gpu::GpuContext::with_options(&folo_gpu::GpuOptions::from_env()).ok()?;
        folo_gpu::register(ctx.clone(), dev).ok()?;
        Some(ctx)
    });
    Some((dev, PrivateGpu { ctx: ctx.clone()?, _turn: turn }))
}

/// Select a test device using the same adapter rules as [`test_gpu_context`].
pub(crate) fn test_gpu() -> Option<Device> {
    test_gpu_context().map(|(dev, _)| dev)
}

/// Set the IoU prediction bias used by the v2 test heads.
pub(crate) fn set_v2_iou_bias(m: &FoloV2Model, val: f32) {
    let _g = no_grad();
    for lv in &m.head.levels {
        if let Some(iou_out) = &lv.box_branch.iou_out
            && let Some(bias) = &iou_out.bias
        {
            bias.copy_from(&Tensor::from_vec(vec![val], [1]).unwrap()).unwrap();
        }
    }
}

/// Capture exact score and coordinate bits with the class of each detection.
pub(crate) fn det_bits(d: &[Detection]) -> Vec<(u32, u32, [u32; 4])> {
    d.iter().map(|x| (x.class, x.score.to_bits(), x.bbox.to_array().map(f32::to_bits))).collect()
}

/// Compare all detections bit for bit, in output order.
#[track_caller]
pub(crate) fn assert_det_bits_eq(a: &[Detection], b: &[Detection], tag: &str) {
    assert_eq!(det_bits(a), det_bits(b), "{tag}");
}

/// Check class identity, scores and coordinates within their separate tolerances.
#[track_caller]
pub(crate) fn assert_dets_close(a: &[Detection], b: &[Detection], score_tol: f32, box_tol: f32, tag: &str) {
    assert_eq!(a.len(), b.len(), "{tag}: len {} != {}", a.len(), b.len());
    for (da, db) in a.iter().zip(b) {
        assert_eq!(da.class, db.class, "{tag}: class mismatch");
        assert!(
            da.score.is_finite() && db.score.is_finite() && (da.score - db.score).abs() < score_tol,
            "{tag}: score {} vs {}",
            da.score,
            db.score
        );
        for (ca, cb) in da.bbox.to_array().iter().zip(db.bbox.to_array()) {
            assert!(ca.is_finite() && cb.is_finite() && (ca - cb).abs() < box_tol, "{tag}: box {ca} vs {cb}");
        }
    }
}

/// Exercise candidate-first inference for a v2 test model.
pub(crate) fn run_lazy_v2(m: &FoloV2Model, x: &Tensor, nms: &NmsConfig) -> Vec<Vec<Detection>> {
    m.predict_candidates(x, nms).unwrap().iter().map(|c| m.finish_candidates(c, nms)).collect()
}

/// Build a seeded v2 detector with explicit classification and IoU settings.
pub(crate) fn make_v2_test_model(
    cfg: FoloV2Config,
    seed: u64,
    cls_bias: f32,
    iou_bias: Option<f32>,
    randomize_extras: bool,
) -> FoloV2Model {
    let mut rng = Rng::seed(seed);
    let mut m = FoloV2Model::with_rng(cfg, &mut rng).unwrap();
    {
        let _g = no_grad();
        for t in m.named_tensors() {
            let n = t.tensor.numel();
            let v = if t.name.ends_with("running_mean") {
                Some(Tensor::rand_uniform([n], -0.2, 0.2, &mut rng))
            } else if t.name.ends_with("running_var") {
                Some(Tensor::rand_uniform([n], 0.5, 1.5, &mut rng))
            } else if (t.name.contains("head.cls.") || t.name.contains("head.o2o."))
                && t.name.ends_with(".out.bias")
            {
                Some(t.tensor.zeros_like().unwrap().add_scalar(cls_bias).unwrap())
            } else if let Some(ib) = iou_bias
                && t.name.ends_with(".iou_out.bias")
            {
                Some(t.tensor.zeros_like().unwrap().add_scalar(ib).unwrap())
            } else if (!randomize_extras && t.name.contains("pad_p") && t.name.ends_with(".weight"))
                || (randomize_extras
                    && t.name.contains("head.fdr.")
                    && (t.name.ends_with(".weight")
                        || t.name.ends_with(".bias")
                        || t.name.ends_with(".step_gamma")))
            {
                Some(Tensor::rand_uniform(t.tensor.shape().clone(), -0.15, 0.15, &mut rng))
            } else if randomize_extras
                && t.name.contains("neck.mhc_mix.")
                && (t.name.ends_with(".weight")
                    || t.name.ends_with(".bias")
                    || t.name.ends_with("mix_logits"))
            {
                Some(Tensor::rand_uniform(t.tensor.shape().clone(), -0.25, 0.25, &mut rng))
            } else {
                None
            };
            if let Some(src) = v {
                t.tensor.copy_from(&src).unwrap();
            }
        }
    }
    m.eval();
    m.fuse().unwrap();
    m
}

/// Check the LayerScale identity initialization and its gradients.
#[track_caller]
pub(crate) fn check_layerscale_block_identity_and_grad<M: Module + folo_nn::Forward>(
    blk: &M,
    gamma1: &Tensor,
    gamma2: &Tensor,
    id_shapes: &[(usize, usize)],
    grad_hw: (usize, usize),
    grad_seed: u64,
    rng: &mut Rng,
) -> Tensor {
    for &(h, w) in id_shapes {
        let x = folo_nn::init::uniform([1, 8, h, w], 0.5, rng);
        let y = {
            let _g = no_grad();
            blk.forward(&x).unwrap()
        };
        assert_eq!(f32v(&y), f32v(&x), "{h}x{w}");
    }
    folo_nn::init::copy_(gamma1, &folo_nn::init::uniform([8], 0.3, rng)).unwrap();
    folo_nn::init::copy_(gamma2, &folo_nn::init::uniform([8], 0.3, rng)).unwrap();
    let x_g = folo_nn::init::uniform([1, 8, grad_hw.0, grad_hw.1], 0.3, rng);
    let w_g = folo_nn::init::uniform([1, 8, grad_hw.0, grad_hw.1], 0.5, rng);
    let cfg =
        folo_core::testing::GradCheck { eps: 5e-3, atol: 3e-3, rtol: 2e-2, max_checks: 32, seed: grad_seed };
    folo_core::testing::grad_check_with(
        |v| blk.forward(&v[0]).map_err(|e| folo_core::Error::Autograd(e.to_string()))?.mul(&w_g)?.mean_all(),
        std::slice::from_ref(&x_g),
        &cfg,
    )
    .unwrap();
    let loss = blk.forward(&x_g.clone().requires_grad_()).unwrap().mul(&w_g).unwrap().mean_all().unwrap();
    assert_all_params_finite_nonzero(blk, &loss.backward().unwrap(), 1e-8);
    let y_amp = folo_core::with_autocast(true, || blk.forward(&x_g)).unwrap();
    assert!(f32v(&y_amp).iter().all(|v| v.is_finite()));
    x_g
}

/// Build a small seeded detection dataset for CPU tests.
pub(crate) fn tiny_synth_dataset(images: usize, classes: &[&str], imgsz: u32, seed: u64) -> Arc<dyn Dataset> {
    Arc::new(
        SyntheticDataset::new(
            SyntheticConfig {
                images,
                classes: classes.iter().map(|&s| s.into()).collect(),
                imgsz,
                seed,
                val_fraction: 0.0,
                ..SyntheticConfig::default()
            },
            Split::Train,
        )
        .unwrap(),
    )
}

/// Shorthand `Xyxy` box builder for unit tests.
pub(crate) fn xyxy(x1: f32, y1: f32, x2: f32, y2: f32) -> Xyxy {
    Xyxy::new(x1, y1, x2, y2)
}

/// Shorthand `Detection` builder for unit tests.
pub(crate) fn det(x1: f32, y1: f32, x2: f32, y2: f32, score: f32, class: u32) -> Detection {
    Detection { bbox: Xyxy::new(x1, y1, x2, y2), score, class }
}

/// Shorthand `Truth` builder for unit tests.
pub(crate) fn truth(class: u32, x1: f32, y1: f32, x2: f32, y2: f32) -> Truth {
    Truth { bbox: Xyxy::new(x1, y1, x2, y2), class }
}

/// Verify a value round-trips through JSON identically.
#[track_caller]
pub(crate) fn assert_serde_rt<T: Serialize + DeserializeOwned + PartialEq + Debug>(val: &T) {
    let json = serde_json::to_string(val).unwrap();
    let back: T = serde_json::from_str(&json).unwrap();
    assert_eq!(&back, val, "serde round-trip mismatch: {json}");
}

/// Zero-weight unit-gain `RankTable<F>` with the given `shift`, for unit tests.
pub(crate) fn test_rank_table<const F: usize>(shift: f32) -> crate::fusion::RankTable<F> {
    crate::fusion::RankTable {
        center: [0.0; F],
        gain: [1.0; F],
        bias: [0.0; 12],
        output: [0.0; 12],
        linear: [0.0; F],
        shift,
        input: [[0.0; 12]; F],
    }
}

/// Build a FIFO (breadth-first) Rayon pool for deadlock-regression unit tests.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn breadth_first_pool(threads: usize) -> rayon::ThreadPool {
    #[allow(deprecated)]
    rayon::ThreadPoolBuilder::new().num_threads(threads).breadth_first().build().unwrap()
}

#[cfg(test)]
mod tests {
    use std::panic::{AssertUnwindSafe, catch_unwind};

    use super::*;

    /// Whether the check accepts an identity whose backward multiplies the gradient of each element by `scale`.
    fn accepts(scale: Vec<f32>, max_checks: usize) -> bool {
        let m = Linear::new(8, 5, false, &mut Rng::seed(1));
        let scale = Tensor::from_vec(scale, [5, 8]).unwrap();
        let f = || {
            let scale = scale.clone();
            Tensor::custom_op("scaled", &[&m.weight], m.weight.detach(), move |g| {
                Ok(vec![Some(g.mul(&scale)?)])
            })
        };
        let opts = GradCheck { max_checks, ..GradCheck::default() };
        catch_unwind(AssertUnwindSafe(|| assert_param_grads_match_finite_differences(&m, f, &opts))).is_ok()
    }

    #[test]
    fn parameter_gradient_check_rejects_wrong_and_non_finite_gradients() {
        assert!(accepts(vec![1.0; 40], 4) && accepts(vec![1.0; 40], 0));
        for wrong in [0.5, 1.05, -1.0, 0.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
            assert!(!accepts(vec![wrong; 40], 4), "all gradients times {wrong}");
        }
        for e in [3, 17] {
            let one = |v: f32| (0..40).map(|i| if i == e { v } else { 1.0 }).collect::<Vec<_>>();
            assert!(!accepts(one(f32::INFINITY), 1) && !accepts(one(f32::NAN), 1), "element {e} not finite");
            // `max_checks: 0` checks every element, as in `GradCheck`.
            assert!(!accepts(one(-1.0), 0), "element {e} has the wrong sign");
        }
    }
}
