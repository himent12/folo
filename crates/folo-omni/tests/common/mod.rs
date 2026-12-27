//! Shared test fixtures, assertions, engine pairs, training helpers, and GPU utilities for
//! `folo-omni` integration tests.
#![allow(dead_code, unused_imports)]

pub mod asserts;
pub mod engines;
pub mod models;
pub mod train;

pub use asserts::*;
pub use engines::*;
pub use models::*;
pub use train::*;

use std::sync::{Mutex, MutexGuard};

use folo_core::{DType, Device, Tensor, no_grad};
use folo_nn::Module;

/// Serialize GPU tests that assert exact `ForwardPlans` replay counts against the process-global
/// `GpuContext` plan store (`MAX_PLANS = 8`, single active recorder).
pub fn gpu_plan_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

pub fn gpu() -> Option<Device> {
    let ctx = match folo_gpu::GpuContext::shared() {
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
    folo_gpu::init().ok()
}

pub fn private_gpu(ord: usize) -> Option<(Device, folo_gpu::GpuContext)> {
    let ctx = match folo_gpu::GpuContext::with_options(&folo_gpu::GpuOptions::from_env()) {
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

pub fn gpu_supports_f16(dev: Device) -> bool {
    folo_gpu::context_for(dev).is_some_and(|ctx| ctx.caps().shader_f16)
}

/// Exercise F32 first and include F16 only on capable hardware.
pub fn gpu_dtypes(dev: Device) -> impl Iterator<Item = DType> {
    [DType::F32, DType::F16].into_iter().filter(move |&dt| dt != DType::F16 || gpu_supports_f16(dev))
}

pub fn devices() -> impl Iterator<Item = Device> {
    std::iter::once(Device::Cpu).chain(gpu())
}

pub fn map_err(op: &'static str, e: impl std::fmt::Display) -> folo_core::Error {
    folo_core::Error::InvalidArgument { op, msg: e.to_string() }
}

pub fn with_named_params(m: &dyn Module, mut f: impl FnMut(&str, &Tensor)) {
    let _ng = no_grad();
    for (name, p) in m.named_parameters() {
        f(&name, &p);
    }
}

pub fn to_dev_dt(t: &Tensor, dev: Device, dt: DType) -> Tensor {
    let t = if t.dtype().is_float() && t.dtype() != dt { t.to_dtype(dt).unwrap() } else { t.clone() };
    if t.device() == dev { t } else { t.to_device(dev).unwrap() }
}

pub fn copy_no_grad(dst: &Tensor, src: &Tensor) {
    let _ng = no_grad();
    dst.copy_from(src).unwrap();
}

#[track_caller]
pub fn assert_err_invalid<T>(res: folo_omni::Result<T>) {
    assert!(matches!(res, Err(folo_omni::OmniError::Invalid(_))));
}
