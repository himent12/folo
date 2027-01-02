//! Shared test fixtures, assertions, engine pairs, training helpers, and GPU utilities for
//! `folo-omni` integration tests.
#![allow(dead_code, unused_imports)]

mod asserts;
mod engines;
mod models;
mod train;

pub use asserts::*;
pub use engines::*;
pub use models::*;
pub use train::*;

/// Re-exports of ubiquitous external and `folo_omni` types used across integration test modules.
pub mod prelude {
    pub use std::sync::Arc;

    pub use folo_api::{OmniAxis, OmniPlanObjective, OmniTrainMode};
    pub use folo_core::rng::Rng;
    pub use folo_core::{DType, Device, Tensor, autocast, no_grad, with_autocast};
    pub use folo_data::Image;
    pub use folo_data::world::{Action, ActionSpace, DoneFlag, FrameBox, WorldDataset};
    pub use folo_nn::Module;
    pub use folo_omni::*;
    pub use folo_test_support::TestDir;
    pub use folo_vision::boxes::Xyxy;
    pub use folo_vision::model::v2::DEFAULT_IOU_FUSION_ALPHA;
    pub use folo_vision::nms::{Detection, NmsConfig};
    pub use folo_world::{OdeSolver, SampleConfig, WorldActionConfig};
}

/// Mutate selected fields on `$base` concisely (avoids vertical multi-line struct-update bloat).
#[allow(unused_macros)]
macro_rules! set_fields {
    ($base:expr; $($($field:ident).+ = $val:expr),+ $(,)?) => {{
        let mut _v = std::convert::identity($base);
        $(_v.$($field).+ = $val;)+
        _v
    }};
}
pub(crate) use set_fields;

/// Forward `WorldModel` and `OmniModel` from a test wrapper struct to an inner field.
#[allow(unused_macros)]
macro_rules! delegate_omni_model {
    ($ty:ty, $inner:tt $(, codec = $codec:tt)?) => {
        impl folo_world::WorldModel for $ty {
            fn config(&self) -> &folo_world::WorldModelConfig {
                folo_world::WorldModel::config(&self.$inner)
            }
            $(fn codec(&self) -> &dyn folo_world::SpatialCodec { &self.$codec })?
            fn supports_action_history(&self) -> bool {
                self.$inner.supports_action_history()
            }
            fn memory_shape(&self, batch: usize, latent_hw: [usize; 2]) -> Option<[usize; 4]> {
                self.$inner.memory_shape(batch, latent_hw)
            }
            fn predict_velocity(
                &self,
                x_t: &folo_core::Tensor,
                context: &folo_core::Tensor,
                t: &folo_core::Tensor,
                tau: &folo_core::Tensor,
                action: &folo_core::Tensor,
            ) -> folo_world::Result<folo_world::VelocityOutput> {
                self.$inner.predict_velocity(x_t, context, t, tau, action)
            }
            fn predict_velocity_with_memory(
                &self,
                x_t: &folo_core::Tensor,
                context: &folo_core::Tensor,
                t: &folo_core::Tensor,
                tau: &folo_core::Tensor,
                action: &folo_core::Tensor,
                memory: Option<&folo_core::Tensor>,
            ) -> folo_world::Result<folo_world::VelocityOutput> {
                self.$inner.predict_velocity_with_memory(x_t, context, t, tau, action, memory)
            }
        }
        impl folo_omni::OmniModel for $ty {
            fn omni_model(&self) -> &folo_omni::FoloOmniModel {
                folo_omni::OmniModel::omni_model(&self.$inner)
            }
        }
    };
}
pub(crate) use delegate_omni_model;

use std::sync::{Mutex, MutexGuard};

use folo_core::{DType, Device, Tensor, no_grad};
use folo_nn::Module;

/// Serialize GPU tests that assert exact `ForwardPlans` replay counts against the process-global
/// `GpuContext` plan store (`MAX_PLANS = 8`, single active recorder).
pub fn gpu_plan_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn usable_gpu(res: folo_gpu::Result<folo_gpu::GpuContext>) -> Option<folo_gpu::GpuContext> {
    let ctx = res.map_err(|e| eprintln!("note: skipping GPU test, no adapter: {e}")).ok()?;
    if ctx.summary().device_type == "Cpu" && std::env::var("FOLO_GPU_TEST_SOFTWARE").is_err() {
        eprintln!("note: skipping GPU test on software adapter {}", ctx.summary().name);
        return None;
    }
    Some(ctx)
}

pub fn gpu() -> Option<Device> {
    usable_gpu(folo_gpu::GpuContext::shared())?;
    folo_gpu::init().ok()
}

pub fn private_gpu(ord: usize) -> Option<(Device, folo_gpu::GpuContext)> {
    let ctx = usable_gpu(folo_gpu::GpuContext::with_options(&folo_gpu::GpuOptions::from_env()))?;
    let dev = Device::Gpu(ord);
    folo_gpu::register(ctx.clone(), dev).ok()?;
    Some((dev, ctx))
}

pub fn to_dev_eval<M: Module>(mut m: M, dev: Device) -> M {
    if !dev.is_cpu() {
        m.to_device(dev).unwrap();
    }
    m.eval();
    m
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

pub fn targets() -> Vec<(Device, DType)> {
    let mut out = vec![(Device::Cpu, DType::F32)];
    out.extend(gpu().into_iter().flat_map(|dev| gpu_dtypes(dev).map(move |dt| (dev, dt))));
    out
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

#[track_caller]
pub fn t_f32<S: Into<folo_core::Shape>>(vals: &[f32], shape: S) -> Tensor {
    Tensor::from_slice(vals, shape).unwrap()
}

#[track_caller]
pub fn t_u32<S: Into<folo_core::Shape>>(vals: &[u32], shape: S) -> Tensor {
    Tensor::from_slice(vals, shape).unwrap()
}

/// Sample a zero-mean normal tensor with standard deviation `std`.
#[track_caller]
pub fn randn<S: Into<folo_core::Shape>>(shape: S, std: f32, rng: &mut folo_core::rng::Rng) -> Tensor {
    Tensor::randn(shape, 0.0, std, rng)
}

/// Sample a zero-mean normal tensor clamped to `[-1.0, 1.0]`.
#[track_caller]
pub fn randn_clamped<S: Into<folo_core::Shape>>(shape: S, std: f32, rng: &mut folo_core::rng::Rng) -> Tensor {
    Tensor::randn(shape, 0.0, std, rng).clamp(-1.0, 1.0).unwrap()
}

/// Read a tensor's host `f32` elements.
#[track_caller]
pub fn f32_vec(t: &Tensor) -> Vec<f32> {
    t.to_vec::<f32>().unwrap()
}

/// Read a tensor's host `u32` elements.
#[track_caller]
pub fn u32_vec(t: &Tensor) -> Vec<u32> {
    t.to_vec::<u32>().unwrap()
}

/// Construct a discrete [`folo_data::world::Action`].
pub fn act_d(id: u32) -> folo_data::world::Action {
    folo_data::world::Action::Discrete(id)
}

#[track_caller]
pub fn close(a: &Tensor, b: &Tensor, tol: f32, label: &str) {
    assert_close(a, b, tol, tol, label);
}

#[track_caller]
pub fn pairs_close(pairs: &[(&Tensor, &Tensor, &str)], tol: f32) {
    assert_pairs_close(pairs, tol, tol);
}

pub type F32Setter<C> = fn(&mut C, f32);

#[track_caller]
pub fn check_bad_f32<C: Clone, T>(
    base: &C,
    mut validate: impl FnMut(&C) -> folo_omni::Result<T>,
    cases: &[(F32Setter<C>, &[f32])],
) {
    for &(set, vals) in cases {
        for &v in vals {
            let mut c = base.clone();
            set(&mut c, v);
            assert!(validate(&c).is_err(), "expected validation error for value {v}");
        }
    }
}

#[track_caller]
pub fn check_bad_cases<C, T>(
    cases: impl IntoIterator<Item = C>,
    mut validate: impl FnMut(&C) -> folo_omni::Result<T>,
) {
    for (i, c) in cases.into_iter().enumerate() {
        assert!(validate(&c).is_err(), "invalid config case #{i} should fail");
    }
}
