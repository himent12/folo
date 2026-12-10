//! GPU parity, Tensor-Core / portable / `!shader_f16` fallback, finite-difference gradient check,
//! `GradScaler(65536)` AMP safety, `ForwardPlans` 100% replay, NaN / zero-dim (`poison_uninit(true)`)
//! / `ModifiedInPlace` / aliasing edge cases, and tape VRAM tests for:
//! - Algebraically exact 4-quadrant `Tensor::conv2d_up2x` (forward + backward),
//! - Fused residual epilogue `Tensor::conv2d_add` (forward + backward),
//! - 3×3 & differentiable `Tensor::conv2d_act_cat` (inference + training).

mod add;
mod cat_train;
mod up2x;

use std::sync::RwLock;

use folo_core::backend::Conv2dParams;
use folo_core::{DType, Device, Shape, Tensor, with_no_grad};
use folo_gpu::{GpuContext, GpuOptions};

pub(crate) fn conv_params(stride: usize, pad: usize, dilation: usize, groups: usize) -> Conv2dParams {
    Conv2dParams { stride: [stride, stride], padding: [pad, pad], dilation: [dilation, dilation], groups }
}

pub(crate) fn zeros_on(shape: impl Into<Shape>, dt: DType, dev: Device) -> Tensor {
    Tensor::zeros(shape).to_device(dev).unwrap().to_dtype(dt).unwrap()
}

/// Shared read lock for ordinary tests; `poison_uninit(true)` sections acquire a write lock so
/// injected poison-fill dispatches never race concurrent `trace_ops` / `ForwardPlans` assertions.
pub(crate) static TEST_LOCK: RwLock<()> = RwLock::new(());

pub(crate) struct PoisonGuard;
impl PoisonGuard {
    pub(crate) fn on() -> Self {
        folo_gpu::poison_uninit(true);
        Self
    }
}
impl Drop for PoisonGuard {
    fn drop(&mut self) {
        folo_gpu::poison_uninit(false);
    }
}

pub(crate) fn private_dev(ord: usize) -> Option<(Device, GpuContext)> {
    private_dev_opts(ord, GpuOptions::from_env())
}

pub(crate) fn private_dev_opts(ord: usize, opts: GpuOptions) -> Option<(Device, GpuContext)> {
    let ctx = match GpuContext::with_options(&opts) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("note: skipping GPU test, no adapter: {e}");
            return None;
        }
    };
    if ctx.summary().device_type == "Cpu" && std::env::var("FOLO_GPU_TEST_SOFTWARE").is_err() {
        eprintln!("note: skipping GPU test on software adapter {}", ctx.summary().name);
        return None;
    }
    let dev = Device::Gpu(ord);
    folo_gpu::register(ctx.clone(), dev).ok()?;
    Some((dev, ctx))
}

pub(crate) fn check_tc_enabled(ctx: &GpuContext) {
    if folo_gpu::kernels::coop::adapter_unavailable_reason(ctx.adapter()).is_none() && ctx.caps().shader_f16 {
        assert!(
            ctx.tensor_cores(),
            "adapter supports tensor cores but context disabled them: {}",
            ctx.tensor_cores_status()
        );
    }
}

pub(crate) fn f32s(t: &Tensor) -> Vec<f32> {
    let t32 = if t.dtype() == DType::F32 { t.clone() } else { t.to_dtype(DType::F32).unwrap() };
    t32.to_vec::<f32>().unwrap()
}

pub(crate) fn f32_bits(t: &Tensor) -> Vec<u32> {
    f32s(t).into_iter().map(f32::to_bits).collect()
}

pub(crate) fn quant_f16(t: &Tensor) -> Tensor {
    t.to_dtype(DType::F16).unwrap().to_dtype(DType::F32).unwrap()
}

#[track_caller]
pub(crate) fn assert_close(got: &Tensor, want: &Tensor, atol: f32, rtol: f32, label: &str) {
    assert_eq!(got.dims(), want.dims(), "{label}: shape mismatch");
    let (g, w) = (f32s(got), f32s(want));
    let mut worst = (0usize, 0.0f32, 0.0f32, 0.0f32);
    for (i, (&a, &b)) in g.iter().zip(&w).enumerate() {
        let diff = (a - b).abs();
        if (!(a.is_finite() && b.is_finite()) || diff > atol + rtol * b.abs())
            && (!a.is_finite() || !b.is_finite() || diff > worst.3)
        {
            worst = (i, a, b, diff);
        }
    }
    if !g.is_empty() && (worst.3 > 0.0 || !g[worst.0].is_finite() || !w[worst.0].is_finite()) {
        let (i, a, b, diff) = worst;
        if !(a.is_finite() && b.is_finite()) || diff > atol + rtol * b.abs() {
            panic!("{label}[{i}]: got {a}, want {b}, diff {diff} (atol={atol}, rtol={rtol})");
        }
    }
}

#[track_caller]
pub(crate) fn assert_nan_pattern_matches(got: &Tensor, want: &Tensor, atol: f32, rtol: f32, label: &str) {
    assert_eq!(got.dims(), want.dims(), "{label}: shape mismatch");
    let (g, w) = (f32s(got), f32s(want));
    for (i, (&a, &b)) in g.iter().zip(&w).enumerate() {
        if b.is_nan() {
            assert!(a.is_nan(), "{label}[{i}]: expected NaN, got {a}");
        } else {
            assert!(
                a.is_finite() && (a - b).abs() <= atol + rtol * b.abs(),
                "{label}[{i}]: got {a}, want {b} (atol={atol}, rtol={rtol})"
            );
        }
    }
}

pub(crate) fn trace_ops<R>(ctx: &GpuContext, f: impl FnOnce() -> R) -> (R, Vec<folo_gpu::TracedOp>) {
    ctx.trace_begin();
    let r = f();
    let ops = ctx.trace_end();
    (r, ops)
}

/// Finite-difference gradient check on GPU (`F32`, central differences `eps = 1e-3`, `f64` sum).
#[track_caller]
pub(crate) fn gpu_finite_diff_check(
    inputs: &[Tensor],
    eval_weighted: impl Fn(&[Tensor]) -> Tensor,
    tol: f32,
    label: &str,
) {
    let leaves: Vec<Tensor> = inputs.iter().map(|t| t.detach().requires_grad_()).collect();
    let loss = eval_weighted(&leaves).sum_all().unwrap();
    let grads = loss.backward().unwrap();
    let eps = 1e-3f32;
    let dev = inputs[0].device();
    for (idx, leaf) in leaves.iter().enumerate() {
        let analytic = grads.get(leaf).unwrap().to_vec::<f32>().unwrap();
        let base = leaf.detach().to_vec::<f32>().unwrap();
        let shape = leaf.dims().to_vec();
        let mut max_abs = 0.0f32;
        for j in 0..base.len() {
            let mut plus = base.clone();
            let mut minus = base.clone();
            plus[j] += eps;
            minus[j] -= eps;
            let eval_at = |buf: Vec<f32>| -> f64 {
                let mut args: Vec<Tensor> = inputs.iter().map(|t| t.detach()).collect();
                args[idx] = Tensor::from_vec(buf, shape.as_slice()).unwrap().to_device(dev).unwrap();
                with_no_grad(|| eval_weighted(&args).to_vec::<f32>().unwrap().iter().map(|&v| v as f64).sum())
            };
            let num = ((eval_at(plus) - eval_at(minus)) / (2.0 * eps as f64)) as f32;
            max_abs = max_abs.max((analytic[j] - num).abs());
            assert!(
                (analytic[j] - num).abs() <= tol,
                "{label} input {idx}[{j}]: analytic={}, numeric={num}, diff={} > tol={tol}",
                analytic[j],
                (analytic[j] - num).abs()
            );
        }
        let _ = max_abs;
    }
}
