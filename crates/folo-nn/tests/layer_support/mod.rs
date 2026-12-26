//! Seeded inputs, gradient checks, comparisons, and GPU transfer for layer tests.

use folo_core::rng::Rng;
use folo_core::testing::{GradCheck, grad_check_with};
use folo_core::{DType, Device, Tensor, no_grad};
use folo_nn::{Error, Module, Result};

pub(super) fn core(e: Error) -> folo_core::Error {
    match e {
        Error::Core(c) => c,
        other => folo_core::Error::InvalidArgument { op: "test", msg: other.to_string() },
    }
}

pub(super) fn f32s(t: &Tensor) -> Vec<f32> {
    if t.dtype() == DType::F32 {
        t.to_vec::<f32>().unwrap()
    } else {
        t.to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap()
    }
}

pub(super) fn bits(t: &Tensor) -> Vec<u32> {
    f32s(t).into_iter().map(f32::to_bits).collect()
}

pub(super) fn group_names(v: &[(String, Tensor)]) -> Vec<&str> {
    v.iter().map(|(n, _)| n.as_str()).collect()
}

pub(super) fn randn(dims: &[usize], rng: &mut Rng) -> Tensor {
    Tensor::randn(dims, 0.0, 1.0, rng)
}

#[track_caller]
pub(super) fn close(got: &Tensor, want: &Tensor, tol: f32, label: &str) {
    assert_eq!(got.dims(), want.dims(), "{label}: shape");
    for (i, (&a, &b)) in f32s(got).iter().zip(&f32s(want)).enumerate() {
        assert!(a.is_finite() && (a - b).abs() <= tol * (1.0 + b.abs()), "{label}[{i}]: {a} vs {b}");
    }
}

#[track_caller]
pub(super) fn gc(ins: &[Tensor], opts: &GradCheck, f: impl Fn(&[Tensor]) -> Result<Tensor>) {
    grad_check_with(|v| f(v).map_err(core), ins, opts).unwrap();
}

pub(super) fn gpu() -> Option<Device> {
    let ctx = folo_gpu::GpuContext::shared().ok()?;
    if ctx.summary().device_type == "Cpu" && std::env::var("FOLO_GPU_TEST_SOFTWARE").is_err() {
        return None;
    }
    folo_gpu::init().ok()
}

pub(super) fn copy_module(dst: &dyn Module, src: &dyn Module) {
    let _g = no_grad();
    for (d, s) in dst.named_tensors().iter().zip(src.named_tensors()) {
        d.tensor.copy_from(&s.tensor).unwrap();
    }
}
