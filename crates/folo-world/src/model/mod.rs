//! World-model trait ([`WorldModel`]), velocity prediction outputs ([`VelocityOutput`]), symlog helpers,
//! the flow-matching UNet ([`FlowWorldModel`]), the native Diffusion Transformer ([`DiTWorldModel`]),
//! and latent-space wrappers ([`LatentFlowWorldModel`], [`LatentDiTWorldModel`]).

mod blocks;
pub mod dit;
mod latent;
mod memory;
mod unet;
pub mod value_head;

use folo_core::{DType, Device, Tensor};
use folo_nn::Module;

use crate::codec::{PIXEL_IDENTITY_CODEC, SpatialCodec};
use crate::config::WorldModelConfig;
use crate::error::Result;

pub use blocks::{AdaGnResBlock, BottleneckAttnBlock, CondEmbed, RewardDoneHead};
pub use dit::{
    DEFAULT_DIT_MLP_RATIO, DiTBlock, DiTRewardDoneHead, DiTScale, DiTWorldConfig, DiTWorldModel,
    LatentDiTWorldModel, SwiGluFfn,
};
pub use latent::LatentFlowWorldModel;
pub use memory::SpatialMemoryCell;
pub use unet::FlowWorldModel;
#[cfg(not(target_arch = "wasm32"))]
pub use value_head::inspect_world_value_head_meta;
pub use value_head::{
    DEFAULT_VALUE_MAX_SYMLOG, DEFAULT_VALUE_NUM_BINS, SymlogTwoHot, WORLD_VALUE_FAMILY,
    WORLD_VALUE_FORMAT_SPEC, WORLD_VALUE_TASK, WorldValueHead, WorldValueHeadConfig, WorldValueHeadMeta,
    world_value_task_kind,
};

/// Output of one velocity-field evaluation (`v_theta(x_t, context, t, tau, action[, memory])`).
#[derive(Debug, Clone)]
pub struct VelocityOutput {
    /// Predicted rectified-flow velocity `[B, C_z, H_z, W_z]` (`[B, 3, H, W]` in pixel space).
    pub velocity: Tensor,
    /// Optional predicted scalar reward in symlog space `[B, 1]`.
    pub reward: Option<Tensor>,
    /// Optional 2-class termination logits `[B, 2]` (`[running, done]`).
    pub done_logits: Option<Tensor>,
    /// Optional updated recurrent spatial memory state `[B, C_mem, H_b, W_b]`.
    pub memory_out: Option<Tensor>,
}

/// Trait implemented by action-conditioned flow-matching world models.
pub trait WorldModel: Module {
    /// Model configuration.
    fn config(&self) -> &WorldModelConfig;

    /// Predict the rectified-flow velocity (and optional reward/done heads) at flow time `t` and context
    /// noise level `tau`.
    ///
    /// Shapes:
    /// - `x_t`: `[B, C_z, H_z, W_z]` noisy target frame in latent or pixel space (`C_z = config().latent_channels`).
    /// - `context`: `[B, C_z * L, H_z, W_z]` stacked context frames.
    /// - `t`: `[B]` or `[B, 1]` flow time in `[0, 1]`.
    /// - `tau`: `[B]` or `[B, 1]` context noise level in `[0, 1]`.
    /// - `action`: single-step `[B]` (`U32` or `I64`, null index `num_actions` for CFG) for discrete
    ///   actions or `[B, A]` / `[B, A + 1]` float (explicit trailing conditioning flag `1.0` real / `0.0`
    ///   null for CFG) for continuous actions. Models returning `true` from
    ///   [`Self::supports_action_history`] additionally accept full `L`-step action histories (`[B, L]`
    ///   discrete or `[B, L, A]` / `[B, L, A + 1]` continuous, ordered oldest-to-current).
    fn predict_velocity(
        &self,
        x_t: &Tensor,
        context: &Tensor,
        t: &Tensor,
        tau: &Tensor,
        action: &Tensor,
    ) -> Result<VelocityOutput>;

    /// Shape `[batch, C_mem, H_b, W_b]` of the recurrent spatial memory state for a latent frame of
    /// spatial size `latent_hw = [H_z, W_z]`, or `None` for stateless Markov models.
    fn memory_shape(&self, _batch: usize, _latent_hw: [usize; 2]) -> Option<[usize; 4]> {
        None
    }

    /// Predict velocity conditioned on an optional incoming recurrent spatial memory state `memory`.
    ///
    /// Stateless models ignore `memory` and delegate to [`Self::predict_velocity`]. Models with
    /// recurrent memory return the next state in [`VelocityOutput::memory_out`]; passing `memory = None`
    /// starts from an on-device zero memory state.
    fn predict_velocity_with_memory(
        &self,
        x_t: &Tensor,
        context: &Tensor,
        t: &Tensor,
        tau: &Tensor,
        action: &Tensor,
        _memory: Option<&Tensor>,
    ) -> Result<VelocityOutput> {
        self.predict_velocity(x_t, context, t, tau, action)
    }

    /// Whether this model accepts `context_len`-step action histories (`[B, L]` discrete or
    /// `[B, L, A]` / `[B, L, A + 1]` continuous) in [`Self::predict_velocity`].
    ///
    /// Defaults to `false` so custom single-action implementations keep receiving `[B]` / `[B, A]` /
    /// `[B, A + 1]` from [`crate::RolloutEngine`]. [`FlowWorldModel`] (`spec >= 2`) overrides this to `true`.
    fn supports_action_history(&self) -> bool {
        false
    }

    /// Spatial codec associated with this model (defaults to [`PIXEL_IDENTITY_CODEC`]).
    fn codec(&self) -> &dyn SpatialCodec {
        &PIXEL_IDENTITY_CODEC
    }

    /// Device on which the model's parameters reside (`Device::Cpu` if parameterless).
    fn device(&self) -> Device {
        self.named_tensors().first().map_or(Device::Cpu, |nt| nt.tensor.device())
    }

    /// Floating dtype of the model's parameters (`F32` or `F16`).
    fn weight_dtype(&self) -> DType {
        Module::dtype(self)
    }
}

/// Scalar symmetric logarithm: `sign(x) * ln(1 + |x|)` (compresses multi-order reward magnitudes).
#[inline]
pub fn symlog_f32(x: f32) -> f32 {
    if x == 0.0 { 0.0 } else { x.signum() * x.abs().ln_1p() }
}

/// Inverse of [`symlog_f32`]: `sign(y) * (exp(|y|) - 1)`.
#[inline]
pub fn symexp_f32(y: f32) -> f32 {
    if y == 0.0 { 0.0 } else { y.signum() * y.abs().exp_m1() }
}

/// Elementwise tensor symmetric logarithm: `sign(x) * ln(1 + |x|)`.
pub fn symlog(x: &Tensor) -> Result<Tensor> {
    let abs_p1 = x.abs()?.add_scalar(1.0)?;
    Ok(x.sign()?.mul(&abs_p1.log()?)?)
}

/// Elementwise inverse of [`symlog`]: `sign(y) * (exp(|y|) - 1)`.
pub fn symexp(y: &Tensor) -> Result<Tensor> {
    let exp_m1 = y.abs()?.exp()?.sub_scalar(1.0)?;
    Ok(y.sign()?.mul(&exp_m1)?)
}

/// Cast `t` to `target` dtype if it differs (no-op clone when already matching).
#[inline]
pub(crate) fn match_dtype(t: &Tensor, target: DType) -> Result<Tensor> {
    if t.dtype() == target { Ok(t.clone()) } else { Ok(t.to_dtype(target)?) }
}
