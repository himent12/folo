//! GPU integration tests for Wave 5 PR B:
//! - Fused IoU score fusion in `detect.wgsl` (`Tensor::detect_candidates_with_iou`): exact parity vs
//!   CPU reference across `iou_alpha ∈ {0.0, 0.5, 0.7, 1.0}`, `nc ∈ {1, 4, 80}`, equal-logit &
//!   post-fusion first-class tie-breaking, `NaN`/`±Inf`, `F32`/`F16`/`!shader_f16`, zero & saturated
//!   candidates, and `ForwardPlans` dispatch-count check (zero `runner_up` dispatches).
//! - Fused `Tensor::peak_suppress` forward + atomic-free backward: CPU/GPU `F32`/`F16`/mixed/
//!   `!shader_f16` parity across all `need` subsets, finite-difference gradient check (`< 1e-3`),
//!   spatial ties, `1×1`/odd/multi-tile shapes, extreme `±alpha`/`±gate_logit`, `NaN`/`±Inf`,
//!   `GradScaler(65536)` AMP safety, `ForwardPlans` 100% replay + 3-level dispatch collapse, and
//!   zero-dim `poison_uninit(true)` hygiene.

mod detect_iou;
mod peak_suppress;

use std::sync::RwLock;

use folo_core::{DType, Device, Tensor};
use folo_gpu::{GpuContext, GpuOptions, TracedOp};

/// Shared read lock for normal tests; `poison_uninit(true)` acquires a write lock so injected
/// poison-fill dispatches never race concurrent `trace_ops` / `ForwardPlans` assertions.
pub(crate) static TEST_LOCK: RwLock<()> = RwLock::new(());

pub(crate) fn private_dev(ord: usize) -> Option<(Device, GpuContext)> {
    private_dev_opts(ord, GpuOptions::default())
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

pub(crate) fn f32s(t: &Tensor) -> Vec<f32> {
    let t32 = if t.dtype() == DType::F32 { t.clone() } else { t.to_dtype(DType::F32).unwrap() };
    t32.to_vec::<f32>().unwrap()
}

pub(crate) fn quant_f16(t: &Tensor) -> Tensor {
    t.to_dtype(DType::F16).unwrap().to_dtype(DType::F32).unwrap()
}

#[track_caller]
pub(crate) fn assert_close(got: &Tensor, want: &Tensor, atol: f32, rtol: f32, label: &str) {
    assert_eq!(got.dims(), want.dims(), "{label}: shape mismatch");
    let (g, w) = (f32s(got), f32s(want));
    for (i, (&a, &b)) in g.iter().zip(&w).enumerate() {
        if a.is_nan() && b.is_nan() {
            continue;
        }
        if a == b {
            continue;
        }
        let diff = (a - b).abs();
        if !(a.is_finite() && b.is_finite()) || diff > atol + rtol * b.abs() {
            panic!("{label}[{i}]: got {a}, want {b}, diff {diff} (atol={atol}, rtol={rtol})");
        }
    }
}

pub(crate) fn trace_ops<R>(ctx: &GpuContext, f: impl FnOnce() -> R) -> (R, Vec<TracedOp>) {
    ctx.trace_begin();
    let r = f();
    let ops = ctx.trace_end();
    (r, ops)
}
