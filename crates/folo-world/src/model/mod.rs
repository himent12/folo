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
use crate::error::{Result, WorldError};
use crate::vae::WorldVae;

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

pub(crate) fn world_to_nn_err(e: WorldError) -> folo_nn::Error {
    match e {
        WorldError::Core(c) => folo_nn::Error::Core(c),
        WorldError::Nn(n) => n,
        other => folo_nn::Error::Invalid(other.to_string()),
    }
}

/// Rectified-Flow x1-residual parameterization shared by [`FlowWorldModel`] and [`DiTWorldModel`]:
/// `x1_hat = (1 - tau) * c_last + delta`, `velocity = (x1_hat - x_t) / max(1 - t, 0.05)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn x1_residual_velocity(
    delta: &Tensor,
    context: &Tensor,
    x_t: &Tensor,
    t: &Tensor,
    tau: &Tensor,
    b: usize,
    c_z: usize,
    context_len: usize,
) -> Result<Tensor> {
    let out_dt = delta.dtype();
    let c_last = match_dtype(&context.narrow(1, c_z * (context_len - 1), c_z)?, out_dt)?;
    let x_t_c = match_dtype(x_t, out_dt)?;
    let keep_ctx = match_dtype(&tau.reshape([b, 1, 1, 1])?.rsub_scalar(1.0)?, out_dt)?;
    let x1_hat = c_last.mul(&keep_ctx)?.add(delta)?;
    let denom = match_dtype(&t.reshape([b, 1, 1, 1])?.rsub_scalar(1.0)?.maximum_scalar(0.05)?, out_dt)?;
    Ok(x1_hat.sub(&x_t_c)?.div(&denom)?)
}

/// Validate or zero-initialize incoming recurrent spatial memory for a stateful backbone.
pub(crate) fn prepare_spatial_memory_input(
    memory: Option<&Tensor>,
    expected: [usize; 4],
    dtype: DType,
    device: Device,
    caller: &str,
) -> Result<Tensor> {
    match memory {
        Some(h_prev) => {
            if h_prev.dims() != expected {
                return Err(WorldError::Invalid(format!(
                    "{caller}: memory shape {:?} does not match expected {expected:?}",
                    h_prev.dims()
                )));
            }
            if h_prev.device() != device {
                return Err(WorldError::Invalid(format!(
                    "{caller}: memory device {:?} does not match model device {device:?}",
                    h_prev.device(),
                )));
            }
            Ok(h_prev.clone())
        }
        None => Ok(Tensor::zeros_with(expected, dtype, device)?),
    }
}

/// Shared compatibility validation for latent world-model wrappers ([`LatentFlowWorldModel`],
/// [`LatentDiTWorldModel`]), returning `(latent_w, latent_h)`.
pub(crate) fn validate_latent_vae_pair(
    fcfg: &WorldModelConfig,
    model_dev: Device,
    model_dt: DType,
    vae: &WorldVae,
    wrapper: &str,
    backbone: &str,
) -> Result<(usize, usize)> {
    let vcfg = vae.config();
    if !fcfg.latent_space {
        return Err(WorldError::Invalid(format!(
            "{wrapper}: {backbone} config must have latent_space = true (use with_latent_channels or with_latent_space(true))"
        )));
    }
    if fcfg.latent_channels != vcfg.latent_channels {
        return Err(WorldError::Invalid(format!(
            "{wrapper}: {backbone} latent_channels ({}) != WorldVae latent_channels ({})",
            fcfg.latent_channels, vcfg.latent_channels
        )));
    }
    let ds = vae.spatial_downsample();
    let [w, h] = fcfg.image_size;
    if !(w as usize).is_multiple_of(ds) || !(h as usize).is_multiple_of(ds) {
        return Err(WorldError::Invalid(format!(
            "{wrapper}: image_size [{w}, {h}] must be divisible by WorldVae downsample {ds}"
        )));
    }
    if model_dev != vae.device() {
        return Err(WorldError::Invalid(format!(
            "{wrapper}: {backbone} device ({model_dev:?}) != WorldVae device ({:?})",
            vae.device()
        )));
    }
    if model_dt != vae.weight_dtype() {
        return Err(WorldError::Invalid(format!(
            "{wrapper}: {backbone} dtype ({model_dt}) != WorldVae dtype ({})",
            vae.weight_dtype()
        )));
    }
    Ok(((w as usize) / ds, (h as usize) / ds))
}
