//! World-model trait ([`WorldModel`]), velocity prediction outputs ([`VelocityOutput`]), symlog helpers,
//! the flow-matching UNet ([`FlowWorldModel`]), the native Diffusion Transformer ([`DiTWorldModel`]),
//! and latent-space wrappers ([`LatentFlowWorldModel`], [`LatentDiTWorldModel`]).

mod blocks;
mod delta_memory;
pub mod dit;
pub(crate) mod fused_ops;
mod latent;
mod memory;
mod sampling;
mod unet;
pub mod value_head;

use std::sync::Arc;

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor};
use folo_nn::{Conv2d, Conv2dConfig, Forward, GroupNorm, Linear, Module, RoPE2d, checkpoint_module};

use crate::codec::{PIXEL_IDENTITY_CODEC, SpatialCodec};
use crate::config::{MemoryKind, WorldModelConfig};
use crate::error::{Result, WorldError};
use crate::vae::WorldVae;

pub(crate) use blocks::residual_conv;
pub use blocks::{AdaGnResBlock, BottleneckAttnBlock, CondEmbed, RewardDoneHead};
pub use delta_memory::{DeltaMemoryCell, default_delta_heads};
pub use dit::{
    DEFAULT_DIT_MLP_RATIO, DiTAttention, DiTBlock, DiTRewardDoneHead, DiTScale, DiTWorldConfig,
    DiTWorldModel, LatentDiTWorldModel, SwiGluFfn,
};
#[doc(hidden)]
pub use fused_ops::{
    qk_rope2d_gpu_eligible, set_force_mha_qk_rope_override, set_fused_world_ops_override,
    try_gpu_adagn_act_with_policy,
};
pub use latent::LatentFlowWorldModel;
pub use memory::SpatialMemoryCell;
pub use sampling::NativeSampler;
pub(crate) use sampling::{EvaluationCache, SolveCache, VelocityRequest};
pub use unet::FlowWorldModel;
#[doc(hidden)]
pub use unet::{UnetDownLevel, build_unet_down_levels, build_unet_up_blocks};
#[cfg(not(target_arch = "wasm32"))]
pub use value_head::inspect_world_value_head_meta;
pub use value_head::{
    DEFAULT_VALUE_MAX_SYMLOG, DEFAULT_VALUE_NUM_BINS, SymlogTwoHot, WORLD_VALUE_FAMILY,
    WORLD_VALUE_FORMAT_SPEC, WORLD_VALUE_TASK, WorldValueHead, WorldValueHeadConfig, WorldValueHeadMeta,
    world_value_task_kind,
};

folo_data::data_structs! {
    /// Output of one velocity-field evaluation (`v_theta(x_t, context, t, tau, action[, memory])`).
    @plain Debug, Clone VelocityOutput {
        pub velocity: Tensor => "Predicted rectified-flow velocity `[B, C_z, H_z, W_z]` (`[B, 3, H, W]` in pixel space).",
        pub reward: Option<Tensor> => "Optional predicted scalar reward in symlog space `[B, 1]`.",
        pub done_logits: Option<Tensor> => "Optional 2-class termination logits `[B, 2]` (`[running, done]`).",
        pub memory_out: Option<Tensor> => "Optional updated recurrent spatial memory state (`[B, C_mem, H_b, W_b]` for `ConvGru` or `[B, C_mem, head_dim, 1]` for `DeltaNet`).",
    }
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

    /// Shape of the recurrent spatial memory state for a latent frame of spatial size
    /// `latent_hw = [H_z, W_z]` (`[batch, C_mem, H_b, W_b]` for `ConvGru`,
    /// `[batch, C_mem, head_dim, 1]` for `DeltaNet`), or `None` for stateless Markov models.
    fn memory_shape(&self, _batch: usize, _latent_hw: [usize; 2]) -> Option<[usize; 4]> {
        None
    }

    /// Storage dtype of the recurrent spatial memory state when running at `default_dtype`.
    ///
    /// Models whose memory cell requires higher precision (such as `MemoryKind::DeltaNet`, which
    /// carries its associative matrix in strict `F32` even under `F16` model weights) override this
    /// to preserve state precision across rollout steps and `restore_state`.
    fn memory_dtype(&self, default_dtype: DType) -> DType {
        default_dtype
    }

    /// Predict velocity conditioned on an optional incoming recurrent spatial memory state `memory`.
    ///
    /// Stateless models ignore `memory` and delegate to [`Self::predict_velocity`]. Models with
    /// recurrent memory return the next state in [`VelocityOutput::memory_out`]; passing `memory = None`
    /// starts from an on-device zero memory state.
    ///
    /// Outside autograd, `memory_out` may live in a buffer that later calls write again: samplers and planners
    /// copy the memory they still need. The velocity and the reward and done heads must stay valid until
    /// the solve ends.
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

    /// Opt into a single native backbone for the entire no-grad solve. Only transparent
    /// wrappers that always use that backbone should delegate this method. A model that
    /// routes or changes any request should keep the default full forwards.
    fn native_sampler(&self) -> Option<NativeSampler<'_>> {
        None
    }

    /// Allow the GPU planner to run later transitions before reading reward and done scores.
    ///
    /// Opt in only when both heads stay valid and unchanged on the rollout device across
    /// subsequent forwards, and running ahead of score validation has no observable side effects.
    /// This includes single-step forwards that bypass [`Self::native_sampler`]. Models that
    /// reuse mutable output buffers must keep the default immediate scoring.
    fn supports_deferred_scoring(&self) -> bool {
        false
    }

    /// Allow the planner to call this model with fewer samples than the engine's batch size.
    ///
    /// Under shared noise a planner gives trajectories that agree so far one sample and leaves out unused
    /// ones. Opt in only if the model accepts every batch size up to the engine's and predicts each
    /// sample from its own inputs, up to rounding. Models that keep buffers of a fixed batch size must keep
    /// the default.
    fn supports_variable_batch(&self) -> bool {
        false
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

/// Define a crate-local, reference-counted handle that delegates every [`WorldModel`] operation.
///
/// The CLI and WebAssembly runtime each need a local type to implement `OmniModel` with their own
/// image detection behavior. Cloning a handle shares the underlying weights, even for a model
/// without a `Clone` implementation. The empty child name preserves its original checkpoint paths.
#[doc(hidden)]
#[macro_export]
macro_rules! define_shared_world_model {
    ($name:ident) => {
        /// A shared model for rollout, detection and planning engines.
        pub(crate) struct $name<W>(::std::sync::Arc<W>);

        impl<W> $name<W> {
            /// Store the model once, sharing its weights across engine handles.
            pub(crate) fn new(model: W) -> Self {
                Self(::std::sync::Arc::new(model))
            }

            /// Borrow the original model without cloning its parameters.
            pub(crate) fn inner(&self) -> &W {
                self.0.as_ref()
            }
        }

        impl<W> Clone for $name<W> {
            fn clone(&self) -> Self {
                Self(::std::sync::Arc::clone(&self.0))
            }
        }

        impl<W: $crate::WorldModel + 'static> ::folo_nn::Module for $name<W> {
            fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn ::folo_nn::Module)) {
                f("", self.inner());
            }
        }

        impl<W: $crate::WorldModel + 'static> $crate::WorldModel for $name<W> {
            fn config(&self) -> &$crate::WorldModelConfig {
                self.0.config()
            }
            fn predict_velocity(
                &self,
                x_t: &::folo_core::Tensor,
                context: &::folo_core::Tensor,
                t: &::folo_core::Tensor,
                tau: &::folo_core::Tensor,
                action: &::folo_core::Tensor,
            ) -> $crate::Result<$crate::VelocityOutput> {
                self.0.predict_velocity(x_t, context, t, tau, action)
            }
            fn memory_shape(&self, batch: usize, latent_hw: [usize; 2]) -> Option<[usize; 4]> {
                self.0.memory_shape(batch, latent_hw)
            }
            fn memory_dtype(&self, default_dtype: ::folo_core::DType) -> ::folo_core::DType {
                self.0.memory_dtype(default_dtype)
            }
            fn predict_velocity_with_memory(
                &self,
                x_t: &::folo_core::Tensor,
                context: &::folo_core::Tensor,
                t: &::folo_core::Tensor,
                tau: &::folo_core::Tensor,
                action: &::folo_core::Tensor,
                memory: Option<&::folo_core::Tensor>,
            ) -> $crate::Result<$crate::VelocityOutput> {
                self.0.predict_velocity_with_memory(x_t, context, t, tau, action, memory)
            }
            fn native_sampler(&self) -> Option<$crate::NativeSampler<'_>> {
                self.0.native_sampler()
            }
            fn supports_deferred_scoring(&self) -> bool {
                self.0.supports_deferred_scoring()
            }
            fn supports_variable_batch(&self) -> bool {
                self.0.supports_variable_batch()
            }
            fn supports_action_history(&self) -> bool {
                self.0.supports_action_history()
            }
            fn codec(&self) -> &dyn $crate::SpatialCodec {
                self.0.codec()
            }
            fn device(&self) -> ::folo_core::Device {
                self.0.device()
            }
            fn weight_dtype(&self) -> ::folo_core::DType {
                self.0.weight_dtype()
            }
        }
    };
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

/// Cast owned `t` to `target` dtype if it differs, moving `t` directly when matching so any
/// temporary input tensor drops immediately on cast.
#[inline]
pub(crate) fn match_dtype_into(t: Tensor, target: DType) -> Result<Tensor> {
    if t.dtype() == target { Ok(t) } else { Ok(t.to_dtype(target)?) }
}

pub(crate) fn world_to_nn_err(e: WorldError) -> folo_nn::Error {
    match e {
        WorldError::Core(c) => folo_nn::Error::Core(c),
        WorldError::Nn(n) => n,
        other => folo_nn::Error::Invalid(other.to_string()),
    }
}

/// Recurrent bottleneck memory cell selected by [`MemoryKind`] for [`FlowWorldModel`] and
/// [`DiTWorldModel`].
pub(crate) enum BottleneckMemory {
    ConvGru(SpatialMemoryCell),
    DeltaNet(DeltaMemoryCell),
}

impl BottleneckMemory {
    pub(crate) fn new(
        kind: MemoryKind,
        in_channels: usize,
        mem_channels: usize,
        rng: &mut Rng,
    ) -> Result<Self> {
        match kind {
            MemoryKind::ConvGru => Ok(Self::ConvGru(SpatialMemoryCell::new(in_channels, mem_channels, rng)?)),
            MemoryKind::DeltaNet => Ok(Self::DeltaNet(DeltaMemoryCell::new(in_channels, mem_channels, rng)?)),
        }
    }

    pub(crate) const fn state_shape(&self, batch: usize, h_b: usize, w_b: usize) -> [usize; 4] {
        match self {
            Self::ConvGru(cell) => [batch, cell.mem_channels(), h_b, w_b],
            Self::DeltaNet(cell) => cell.state_shape(batch),
        }
    }

    pub(crate) const fn init_dtype(&self, fallback: DType) -> DType {
        match self {
            Self::ConvGru(_) => fallback,
            Self::DeltaNet(_) => DType::F32,
        }
    }

    pub(crate) fn forward(&self, feat: &Tensor, h_prev: &Tensor) -> Result<(Tensor, Tensor)> {
        match self {
            Self::ConvGru(cell) => cell.forward(feat, h_prev),
            Self::DeltaNet(cell) => cell.forward(feat, h_prev),
        }
    }
}

impl Module for BottleneckMemory {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        match self {
            Self::ConvGru(cell) => cell.visit_children(f),
            Self::DeltaNet(cell) => cell.visit_children(f),
        }
    }
}

/// Validate/zero-init recurrent memory and run `req.memory_step(cell, feat, &h_in)`.
pub(crate) fn step_bottleneck_memory(
    cell: &BottleneckMemory,
    req: &VelocityRequest<'_>,
    feat: &Tensor,
    memory: Option<&Tensor>,
    batch: usize,
    [h_b, w_b]: [usize; 2],
    caller: &str,
) -> Result<(Tensor, Tensor)> {
    let h_in = prepare_spatial_memory_input(
        memory,
        cell.state_shape(batch, h_b, w_b),
        cell.init_dtype(feat.dtype()),
        feat.device(),
        caller,
    )?;
    req.memory_step(cell, feat, &h_in)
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
            invalid_if!(
                h_prev.dims() != expected,
                "{caller}: memory shape {:?} does not match expected {expected:?}",
                h_prev.dims()
            );
            invalid_if!(
                h_prev.device() != device,
                "{caller}: memory device {:?} does not match model device {device:?}",
                h_prev.device(),
            );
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
    invalid_if!(
        !fcfg.latent_space,
        "{wrapper}: {backbone} config must have latent_space = true (use with_latent_channels or with_latent_space(true))"
    );
    invalid_if!(
        fcfg.latent_channels != vcfg.latent_channels,
        "{wrapper}: {backbone} latent_channels ({}) != WorldVae latent_channels ({})",
        fcfg.latent_channels,
        vcfg.latent_channels
    );
    let ds = vae.spatial_downsample();
    let [w, h] = fcfg.image_size;
    invalid_if!(
        !(w as usize).is_multiple_of(ds) || !(h as usize).is_multiple_of(ds),
        "{wrapper}: image_size [{w}, {h}] must be divisible by WorldVae downsample {ds}"
    );
    invalid_if!(
        model_dev != vae.device(),
        "{wrapper}: {backbone} device ({model_dev:?}) != WorldVae device ({:?})",
        vae.device()
    );
    invalid_if!(
        model_dt != vae.weight_dtype(),
        "{wrapper}: {backbone} dtype ({model_dt}) != WorldVae dtype ({})",
        vae.weight_dtype()
    );
    Ok(((w as usize) / ds, (h as usize) / ds))
}

/// Helper module pairing an attention/transformer block with its shared [`RoPE2d`] tables for
/// [`folo_nn::checkpoint_module`] so storage versions of both weights and RoPE buffers are tracked.
pub(crate) struct BlockRopePair<B: Module> {
    pub block: Arc<B>,
    pub rope: Arc<RoPE2d>,
}

impl<B: Module> Module for BlockRopePair<B> {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("block", self.block.as_ref());
        f("rope", self.rope.as_ref());
    }
}

/// Execute `fwd` under [`checkpoint_module`] tracking both `block` and `rope` storage versions.
pub(crate) fn checkpoint_block_rope<B: Module + Send + Sync + 'static>(
    block: &Arc<B>,
    rope: &Arc<RoPE2d>,
    inputs: &[&Tensor],
    fwd: impl Fn(&B, &RoPE2d, &[Tensor]) -> Result<Tensor> + Send + Sync + 'static,
) -> Result<Tensor> {
    let pair = BlockRopePair { block: Arc::clone(block), rope: Arc::clone(rope) };
    let (b, r) = (Arc::clone(block), Arc::clone(rope));
    Ok(checkpoint_module(&pair, inputs, move |xs| fwd(b.as_ref(), r.as_ref(), xs).map_err(world_to_nn_err))?)
}

/// Shared residual memory readout fusion: `feat + fuse_out(out_norm(h_norm_in))`.
pub(crate) fn residual_fuse_out(
    out_norm: &GroupNorm,
    fuse_out: &Conv2d,
    h_norm_in: &Tensor,
    feat: &Tensor,
) -> Result<Tensor> {
    let h_norm = out_norm.forward(h_norm_in)?;
    let feat_c = match_dtype(feat, h_norm.dtype())?;
    let fuse_p = fuse_out.config().params();
    Ok(h_norm.conv2d_add(&fuse_out.weight, fuse_out.bias.as_ref(), &feat_c, &fuse_p)?)
}

/// Shared auxiliary head projection: `h = gelu(fc1(joined)) -> (reward_out(h), done_out(h))`.
pub(crate) fn project_reward_done(
    fc1: &Linear,
    reward_out: &Linear,
    done_out: &Linear,
    joined: &Tensor,
) -> Result<(Tensor, Tensor)> {
    let h = fc1.forward(joined)?.gelu()?;
    Ok((reward_out.forward(&h)?, done_out.forward(&h)?))
}

/// Construct a zero-initialised [`Linear`] (`in_dim -> out_dim`) with bias and `requires_grad`.
pub(crate) fn zero_linear(in_dim: usize, out_dim: usize) -> Result<Linear> {
    Ok(Linear::from_tensors(
        Tensor::zeros([out_dim, in_dim]).requires_grad_(),
        Some(Tensor::zeros([out_dim]).requires_grad_()),
    )?)
}

/// Construct a zero-initialised [`Conv2d`] matching `cfg` with bias and `requires_grad`.
#[doc(hidden)]
pub fn zero_conv2d(cfg: Conv2dConfig) -> Result<Conv2d> {
    let k = cfg.kernel;
    Ok(Conv2d::from_tensors(
        cfg,
        Tensor::zeros([cfg.out_channels, cfg.in_channels, k, k]).requires_grad_(),
        Some(Tensor::zeros([cfg.out_channels]).requires_grad_()),
    )?)
}

/// Validate `x_t`, `context`, spatial divisibility, and stateless memory rejection shared by
/// [`FlowWorldModel`] and [`DiTWorldModel`], returning `(batch, h, w)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn validate_xt_and_context(
    x_t: &Tensor,
    context: &Tensor,
    c_z: usize,
    expected_cc: usize,
    align: usize,
    align_label: impl std::fmt::Display,
    stateless_has_memory: bool,
    caller: &str,
) -> Result<(usize, usize, usize)> {
    let (b, cx, h, w) = expect_dims!(x_t, dims4, "{caller}: x_t must be [B, {c_z}, H, W]")?;
    invalid_if!(cx != c_z, "{caller}: x_t must have {c_z} channels, got {cx}");
    invalid_if!(
        h < align || w < align || !h.is_multiple_of(align) || !w.is_multiple_of(align),
        "{caller}: spatial size {h}x{w} must be >= {align_label} and divisible by {align}"
    );
    let (bc, cc, hc, wc) =
        expect_dims!(context, dims4, "{caller}: context must be [B, {expected_cc}, H, W]")?;
    invalid_if!(
        (bc, cc, hc, wc) != (b, expected_cc, h, w),
        "{caller}: context shape [{bc}, {cc}, {hc}, {wc}] does not match expected [{b}, {expected_cc}, {h}, {w}]"
    );
    invalid_if!(
        stateless_has_memory,
        "{caller}: received memory tensor for stateless model (memory_channels = 0)"
    );
    Ok((b, h, w))
}

macro_rules! impl_native_world_model {
    ($ty:ty, $variant:ident, config($sc:ident) => $cfg:expr, supports_action_history($sa:ident) => $ah:expr, memory_shape($sm:ident, $b:ident, $hw:ident) => $ms:expr) => {
        impl crate::model::WorldModel for $ty {
            fn config(&$sc) -> &crate::config::WorldModelConfig { $cfg }
            fn supports_action_history(&$sa) -> bool { $ah }
            fn memory_shape(&$sm, $b: usize, $hw: [usize; 2]) -> Option<[usize; 4]> { $ms }
            fn memory_dtype(&self, dt: folo_core::DType) -> folo_core::DType {
                self.spatial_memory.as_ref().map_or(dt, |c| c.init_dtype(dt))
            }
            fn predict_velocity(&self, x_t: &folo_core::Tensor, ctx: &folo_core::Tensor, t: &folo_core::Tensor, tau: &folo_core::Tensor, act: &folo_core::Tensor) -> crate::error::Result<crate::model::VelocityOutput> {
                self.predict_velocity_with_memory(x_t, ctx, t, tau, act, None)
            }
            fn predict_velocity_with_memory(&self, x_t: &folo_core::Tensor, ctx: &folo_core::Tensor, t: &folo_core::Tensor, tau: &folo_core::Tensor, act: &folo_core::Tensor, mem: Option<&folo_core::Tensor>) -> crate::error::Result<crate::model::VelocityOutput> {
                self.forward_velocity(crate::model::VelocityRequest::single(x_t, ctx, t, tau, act, mem))
            }
            fn native_sampler(&self) -> Option<crate::model::NativeSampler<'_>> { Some(crate::model::NativeSampler::$variant(self)) }
            fn supports_deferred_scoring(&self) -> bool { true }
            fn supports_variable_batch(&self) -> bool { true }
        }
    };
}
pub(crate) use impl_native_world_model;

macro_rules! impl_world_module_common {
    ($ty:ty, $cfg:ty, device($sd:ident) => $dev:expr) => {
        impl $ty {
            /// Model configuration.
            pub fn config(&self) -> &$cfg { &self.config }
            /// Device on which this model's parameters reside.
            pub fn device(&$sd) -> folo_core::Device { $dev }
            /// Floating dtype of this model's parameters (`F32` or `F16`).
            pub fn weight_dtype(&self) -> folo_core::DType { folo_nn::Module::dtype(self) }
            /// Allocate a fresh instance with the exact same architecture, device, and dtype.
            pub fn clone_structure(&self, seed: u64) -> crate::error::Result<Self> {
                crate::codec::clone_module_structure(|| Self::new(self.config.clone(), &mut folo_core::rng::Rng::seed(seed)), self.weight_dtype(), self.device())
            }
            /// Deep-copy this model's structure and parameter weights onto the same device and dtype.
            pub fn clone_weights(&self) -> crate::error::Result<Self> {
                let copy = self.clone_structure(0)?;
                crate::codec::copy_module_weights(&copy, self)?;
                Ok(copy)
            }
        }
    };
}
pub(crate) use impl_world_module_common;

macro_rules! impl_latent_world_model {
    ($wrapper:ty, $field:ident, $child_name:literal, $inner:ty) => {
        impl $wrapper {
            /// Borrow the underlying [`crate::vae::WorldVae`] spatial codec.
            pub fn vae(&self) -> &crate::vae::WorldVae {
                &self.vae
            }

            /// Consume `self` and return the inner world model and [`crate::vae::WorldVae`].
            pub fn into_parts(self) -> ($inner, crate::vae::WorldVae) {
                (self.$field, self.vae)
            }
        }

        impl folo_nn::Module for $wrapper {
            fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn folo_nn::Module)) {
                f($child_name, &self.$field);
                f("vae", &self.vae);
            }
        }

        impl crate::model::WorldModel for $wrapper {
            fn config(&self) -> &crate::config::WorldModelConfig {
                self.$field.config()
            }
            fn codec(&self) -> &dyn crate::codec::SpatialCodec {
                &self.vae
            }
            fn supports_action_history(&self) -> bool {
                self.$field.supports_action_history()
            }
            fn memory_shape(&self, batch: usize, latent_hw: [usize; 2]) -> Option<[usize; 4]> {
                self.$field.memory_shape(batch, latent_hw)
            }
            fn memory_dtype(&self, default_dtype: folo_core::DType) -> folo_core::DType {
                self.$field.memory_dtype(default_dtype)
            }
            fn predict_velocity(
                &self,
                x_t: &folo_core::Tensor,
                context: &folo_core::Tensor,
                t: &folo_core::Tensor,
                tau: &folo_core::Tensor,
                action: &folo_core::Tensor,
            ) -> crate::error::Result<crate::model::VelocityOutput> {
                self.$field.predict_velocity(x_t, context, t, tau, action)
            }
            fn predict_velocity_with_memory(
                &self,
                x_t: &folo_core::Tensor,
                context: &folo_core::Tensor,
                t: &folo_core::Tensor,
                tau: &folo_core::Tensor,
                action: &folo_core::Tensor,
                memory: Option<&folo_core::Tensor>,
            ) -> crate::error::Result<crate::model::VelocityOutput> {
                self.$field.predict_velocity_with_memory(x_t, context, t, tau, action, memory)
            }
            fn native_sampler(&self) -> Option<crate::model::NativeSampler<'_>> {
                self.$field.native_sampler()
            }
            fn supports_deferred_scoring(&self) -> bool {
                self.$field.supports_deferred_scoring()
            }
            fn supports_variable_batch(&self) -> bool {
                self.$field.supports_variable_batch()
            }
        }
    };
}
pub(crate) use impl_latent_world_model;

#[cfg(all(test, not(target_arch = "wasm32")))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn assert_pooled_and_checkpoint_parity<M: WorldModel>(
    model: &mut M,
    set_ckpt: impl FnOnce(&mut M, bool),
    hw: usize,
    t_val: f32,
    act_vals: [u32; 2],
    include_reward_in_loss: bool,
    rng: &mut Rng,
    tag: &str,
) -> Result<()> {
    let bits = crate::test_util::bits;
    let x1 = Tensor::randn([1, 3, hw, hw], 0.0, 0.5, rng);
    let ctx1 = Tensor::randn([1, 6, hw, hw], 0.0, 0.5, rng);
    let (t, tau) = (Tensor::from_slice(&[t_val], [1])?, Tensor::zeros([1]));
    let act = Tensor::from_slice(&act_vals, [1, 2])?;
    let mem1 = model.memory_shape(1, [hw, hw]).map(|s| Tensor::randn(s, 0.0, 0.2, rng));

    // Verify no_grad pooled execution matches grad forward bit-identically and retains live outputs
    // across a subsequent pooled forward with different inputs.
    let out_grad = model.predict_velocity_with_memory(&x1, &ctx1, &t, &tau, &act, mem1.as_ref())?;
    let (out_ng, snap) = {
        let _ng = folo_core::no_grad();
        let out = folo_core::cpu::in_pool(|| {
            model.predict_velocity_with_memory(&x1, &ctx1, &t, &tau, &act, mem1.as_ref())
        })?;
        let snap = (
            bits(&out.velocity),
            out.reward.as_ref().map(bits),
            out.done_logits.as_ref().map(bits),
            out.memory_out.as_ref().map(bits),
        );
        assert_eq!(snap.0, bits(&out_grad.velocity), "{tag}: velocity");
        assert_eq!(snap.1, out_grad.reward.as_ref().map(bits), "{tag}: reward");
        assert_eq!(snap.2, out_grad.done_logits.as_ref().map(bits), "{tag}: done");
        assert_eq!(snap.3, out_grad.memory_out.as_ref().map(bits), "{tag}: mem");
        let x2 = Tensor::randn([1, 3, hw, hw], 0.0, 0.5, rng);
        let ctx2 = Tensor::randn([1, 6, hw, hw], 0.0, 0.5, rng);
        let _ = folo_core::cpu::in_pool(|| {
            model.predict_velocity_with_memory(&x2, &ctx2, &t, &tau, &act, mem1.as_ref())
        })?;
        (out, snap)
    };
    assert_eq!(bits(&out_ng.velocity), snap.0, "{tag}: retained velocity");
    assert_eq!(out_ng.reward.as_ref().map(bits), snap.1, "{tag}: retained reward");
    assert_eq!(out_ng.done_logits.as_ref().map(bits), snap.2, "{tag}: retained done");
    assert_eq!(out_ng.memory_out.as_ref().map(bits), snap.3, "{tag}: retained mem");

    // Verify backward pass and grad_checkpoint parity.
    let run_bwd = |m: &M| -> Result<Vec<f32>> {
        let x_leaf = x1.detach().requires_grad_();
        let o = m.predict_velocity_with_memory(&x_leaf, &ctx1, &t, &tau, &act, mem1.as_ref())?;
        let mut loss = o.velocity.square()?.mean_all()?;
        if include_reward_in_loss && let Some(r) = &o.reward {
            loss = loss.add(&r.square()?.mean_all()?)?;
        }
        if let Some(mem) = &o.memory_out {
            loss = loss.add(&mem.square()?.mean_all()?)?;
        }
        Ok(loss.backward()?.get(&x_leaf).unwrap().to_vec::<f32>()?)
    };
    let dx1 = run_bwd(model)?;
    assert!(dx1.iter().all(|v| v.is_finite()) && dx1.iter().any(|&v| v.abs() > 1e-6), "{tag}");
    set_ckpt(model, true);
    let dx2 = run_bwd(model)?;
    for (a, b) in dx1.iter().zip(&dx2) {
        assert!((a - b).abs() <= 1e-5, "{tag} ckpt dx mismatch: {a} vs {b}");
    }
    Ok(())
}
