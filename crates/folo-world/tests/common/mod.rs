//! Shared fixtures, NaN-safe assertions, model/dataset builders, GPU parity harnesses, and
//! trainer/resume helpers reused across `crates/folo-world/tests/*`.
#![allow(dead_code)]

pub mod asserts;
pub mod builders;
pub mod datasets;
pub mod full_forward;
pub mod gpu;
pub mod train;

#[allow(unused_imports)]
pub use {asserts::*, builders::*, datasets::*, full_forward::FullForward, gpu::*, train::*};

use std::sync::Mutex;

use folo_core::{Tensor, is_grad_enabled};
use folo_nn::{Module, TensorKind};
use folo_world::{Result, VelocityOutput, WorldModel, WorldModelConfig};

#[derive(Clone)]
pub struct SpyCall {
    pub batch: usize,
    pub grad: bool,
    pub t: Vec<f32>,
    pub x: Vec<f32>,
}

pub struct LinearVelSpy {
    pub cfg: WorldModelConfig,
    pub a: Tensor,
    pub b: Option<Tensor>,
    pub state_gain: f32,
    pub curve: f32,
    pub calls: Mutex<Vec<SpyCall>>,
}

impl LinearVelSpy {
    pub fn scalar(cfg: &WorldModelConfig, a: f32, state_gain: f32, curve: f32, grad: bool) -> Self {
        let t = Tensor::from_slice(&[a], [1, 1, 1, 1]).unwrap();
        Self {
            cfg: cfg.clone(),
            a: if grad { t.requires_grad_() } else { t },
            b: None,
            state_gain,
            curve,
            calls: Mutex::new(Vec::new()),
        }
    }

    pub fn affine(cfg: &WorldModelConfig, a: Tensor, b: Option<Tensor>) -> Self {
        Self { cfg: cfg.clone(), a, b, state_gain: 0.0, curve: 0.0, calls: Mutex::new(Vec::new()) }
    }
}

impl Module for LinearVelSpy {
    fn visit_tensors(&self, f: &mut dyn FnMut(&str, &Tensor, TensorKind)) {
        f("a", &self.a, TensorKind::Parameter);
        if let Some(ref b) = self.b {
            f("b", b, TensorKind::Parameter);
        }
    }
}

impl WorldModel for LinearVelSpy {
    fn config(&self) -> &WorldModelConfig {
        &self.cfg
    }
    fn predict_velocity(
        &self,
        x: &Tensor,
        _: &Tensor,
        t: &Tensor,
        _: &Tensor,
        _: &Tensor,
    ) -> Result<VelocityOutput> {
        let (bs, c, h, w) = x.dims4()?;
        self.calls.lock().unwrap().push(SpyCall {
            batch: bs,
            grad: is_grad_enabled(),
            t: t.detach().to_vec::<f32>()?,
            x: x.detach().to_vec::<f32>()?,
        });
        let t4 = t.reshape([bs, 1, 1, 1])?;
        let mut v = match &self.b {
            Some(b) => self.a.add(&b.mul(&t4)?)?.broadcast_to([bs, c, h, w])?.contiguous()?,
            None => self.a.broadcast_to([bs, c, h, w])?.contiguous()?,
        };
        if self.state_gain != 0.0 {
            v = v.add(&x.mul_scalar(self.state_gain)?)?;
        }
        if self.curve != 0.0 {
            v = v.add(&t4.broadcast_to([bs, c, h, w])?.mul_scalar(self.curve)?)?;
        }
        Ok(vel_only(v))
    }
}

pub struct FnWorldModel<F> {
    pub cfg: WorldModelConfig,
    pub action_history: bool,
    pub f: F,
}

impl<F> FnWorldModel<F>
where
    F: Fn(&Tensor, &Tensor, &Tensor, &Tensor, &Tensor) -> Result<VelocityOutput> + Send + Sync + 'static,
{
    pub fn new(cfg: WorldModelConfig, f: F) -> Self {
        Self { cfg, action_history: false, f }
    }
}

impl<F: Send + Sync + 'static> Module for FnWorldModel<F> {}

impl<F> WorldModel for FnWorldModel<F>
where
    F: Fn(&Tensor, &Tensor, &Tensor, &Tensor, &Tensor) -> Result<VelocityOutput> + Send + Sync + 'static,
{
    fn config(&self) -> &WorldModelConfig {
        &self.cfg
    }
    fn supports_action_history(&self) -> bool {
        self.action_history
    }
    fn predict_velocity(
        &self,
        x: &Tensor,
        ctx: &Tensor,
        t: &Tensor,
        tau: &Tensor,
        a: &Tensor,
    ) -> Result<VelocityOutput> {
        (self.f)(x, ctx, t, tau, a)
    }
}

pub fn vel_only(velocity: Tensor) -> VelocityOutput {
    VelocityOutput { velocity, reward: None, done_logits: None, memory_out: None }
}

/// Callback computing recurrent memory shape `[B, C_m, H_m, W_m]` from `(batch, hw)`.
pub type MemShapeFn = fn(usize, [usize; 2]) -> [usize; 4];

/// Flexible closure-backed [`WorldModel`] supporting optional recurrent memory, action history,
/// target device, and variable batch sizes.
pub struct FnMemWorldModel<F> {
    cfg: WorldModelConfig,
    mem_shape: Option<MemShapeFn>,
    /// Value returned by [`WorldModel::supports_action_history`].
    pub action_history: bool,
    variable_batch: bool,
    device: folo_core::Device,
    f: F,
}

impl<F> FnMemWorldModel<F>
where
    F: Fn(&Tensor, &Tensor, &Tensor, &Tensor, &Tensor, Option<&Tensor>) -> Result<VelocityOutput>
        + Send
        + Sync
        + 'static,
{
    /// Construct a [`FnMemWorldModel`] with default CPU device and no recurrent memory.
    pub fn new(cfg: WorldModelConfig, f: F) -> Self {
        Self {
            cfg,
            mem_shape: None,
            action_history: false,
            variable_batch: false,
            device: folo_core::Device::Cpu,
            f,
        }
    }
    /// Configure the recurrent memory shape callback.
    pub fn with_mem_shape(mut self, mem_shape: MemShapeFn) -> Self {
        self.mem_shape = Some(mem_shape);
        self
    }
    /// Configure the model device reported by [`WorldModel::device`].
    pub fn with_device(mut self, device: folo_core::Device) -> Self {
        self.device = device;
        self
    }
    /// Configure whether variable batch packing is advertised.
    pub fn with_variable_batch(mut self, variable_batch: bool) -> Self {
        self.variable_batch = variable_batch;
        self
    }
}

impl<F: Send + Sync + 'static> Module for FnMemWorldModel<F> {}

impl<F> WorldModel for FnMemWorldModel<F>
where
    F: Fn(&Tensor, &Tensor, &Tensor, &Tensor, &Tensor, Option<&Tensor>) -> Result<VelocityOutput>
        + Send
        + Sync
        + 'static,
{
    fn config(&self) -> &WorldModelConfig {
        &self.cfg
    }
    fn device(&self) -> folo_core::Device {
        self.device
    }
    fn supports_action_history(&self) -> bool {
        self.action_history
    }
    fn supports_variable_batch(&self) -> bool {
        self.variable_batch
    }
    fn memory_shape(&self, batch: usize, hw: [usize; 2]) -> Option<[usize; 4]> {
        self.mem_shape.map(|s| s(batch, hw))
    }
    fn predict_velocity(
        &self,
        x: &Tensor,
        c: &Tensor,
        t: &Tensor,
        tau: &Tensor,
        a: &Tensor,
    ) -> Result<VelocityOutput> {
        (self.f)(x, c, t, tau, a, None)
    }
    fn predict_velocity_with_memory(
        &self,
        x: &Tensor,
        c: &Tensor,
        t: &Tensor,
        tau: &Tensor,
        a: &Tensor,
        mem: Option<&Tensor>,
    ) -> Result<VelocityOutput> {
        (self.f)(x, c, t, tau, a, mem)
    }
}
