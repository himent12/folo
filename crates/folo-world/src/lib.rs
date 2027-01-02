//! Action-conditioned flow-matching world models (`folo-world`).
//!
//! `folo-world` is a sibling to `folo-vision` built directly on `folo-core`, `folo-nn`, `folo-gpu`,
//! `folo-data`, and `folo-api`. It provides:
//!
//! - [`FlowWorldModel`]: 4-level AdaGN UNet with 2-D RoPE QK-RMSNorm bottleneck attention,
//!   sinusoidal flow-time and context-noise conditioning, discrete/continuous action encoding,
//!   optional recurrent bottleneck memory ([`SpatialMemoryCell`] ConvGRU or [`DeltaMemoryCell`]
//!   matrix-valued Gated DeltaNet + Titans/MIRAS associative memory), optional symlog reward &
//!   terminal (`done`) heads, and optional activation checkpointing.
//! - [`DiTWorldModel`] & [`LatentDiTWorldModel`]: native Diffusion Transformer (DiT) world model
//!   backbone built on `AdaLNZero`, 2-D RoPE QK-RMSNorm self-attention, SwiGLU FFN, optional midpoint
//!   [`SpatialMemoryCell`] or [`DeltaMemoryCell`], and optional token-pooled symlog reward & terminal
//!   (`done`) heads.
//! - [`SpatialCodec`], [`PixelIdentityCodec`], [`WorldVae`], and [`LatentFlowWorldModel`]: pluggable
//!   pixel/latent spatial codecs enabling 256×256+ real-time latent flow rollouts.
//! - [`FlowObjective`]: Linear Rectified Flow training loss with logit-normal time sampling,
//!   context noise augmentation, CFG action dropout, optional shortcut self-consistency, and optional
//!   first-order Split-MeanFlow interval-splitting consistency ([`split_meanflow_target`]).
//! - [`OdeSolver`], [`TimeSchedule`], [`SampleConfig`], [`sample_next_frame`]: device-resident
//!   Euler/Midpoint/Heun/UniPC-2 ODE integrators with uniform/shifted/cosine schedules, optional CFG
//!   variance rescaling and deterministic zero-noise initialization, and zero per-step host-to-device
//!   uploads.
//! - [`RolloutEngine`] & [`RolloutState`]: interactive autoregressive rollouts with O(1) state branching
//!   and [`folo_gpu::ForwardPlans::run_many`] command-list replay.
//! - [`BatchedRolloutEngine`] & [`BatchedRolloutState`]: parallel batched autoregressive rollouts across
//!   `B` counterfactual trajectories in one GPU pass (with optional latent-only planning steps skipping
//!   VAE decode) for real-time MPC and tree search.
//! - [`WorldPlanner`], [`PlannerConfig`], [`PlannerKind`], [`PlanResult`]: `wasm32`-clean GPU MPC
//!   planner suite (`Exhaustive`, `BeamSearch`, `Cem`, `Mppi`) with discounted survival-weighted
//!   return scoring, optional custom [`BranchScorer`] / [`ValueBootstrappedScorer`] hooks, and
//!   receding-horizon warm-start shifting.
//! - [`SymlogTwoHot`], [`WorldValueHead`], [`WorldValueHeadConfig`], and [`ValueHeadTrainer`]
//!   (native): DreamerV3 symlog two-hot distributional value estimation, TD(λ) value training with an
//!   EMA target network, and terminal horizon bootstrapping for MPC planning.
//! - [`io`]: `.folo` (`TaskKind::World`) weights, F16 export, `wasm32`-safe byte loading, and bit-exact
//!   resumable checkpoints.
//! - [`WorldTrainer`] (native): WSD + `PC-PEMA` + AMP/`GradScaler` + truncated BPTT (`bptt_steps`)
//!   trainer streaming `folo_api::WorldEvent`.
//! - [`WorldEvaluator`]: horizon, counterfactual ACS, entity-tracking, and reward/done evaluation.

crate::short_fns!(#[cold] fn invalid_message(message: std::fmt::Arguments<'_>) -> WorldError => WorldError::Invalid(std::fmt::format(message)););

// Attach the actual dimensions only on failure, borrowing the input once.
macro_rules! expect_dims {
    ($input:expr, $method:ident, $($expected:tt)+) => {{
        let tensor = &$input;
        tensor.$method().map_err(|_| {
            $crate::WorldError::Invalid(format!("{}, got {:?}", format_args!($($expected)+), tensor.dims()))
        })
    }};
}

// Preserve the failure predicate and evaluate diagnostic arguments only on the error path.
macro_rules! invalid_if {
    ($condition:expr, $($message:tt)+) => {
        if $condition {
            return Err($crate::invalid_message(format_args!($($message)+)));
        }
    };
}

macro_rules! impl_with_setters {
    ($ty:ty {
        $(
            $(#[$meta:meta])*
            $fn_name:ident ( $arg:ident : $arg_ty:ty ) => $($field:ident).+ $(: $doc:literal)?
        ),* $(,)?
    }) => {
        impl $ty {
            $(
                $(#[$meta])*
                $(#[doc = $doc])?
                pub fn $fn_name(mut self, $arg: $arg_ty) -> Self {
                    self.$($field).+ = $arg;
                    self
                }
            )*
        }
    };
}

macro_rules! impl_display_from_str {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl std::fmt::Display for $ty {
                fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                    f.write_str(self.as_str())
                }
            }

            impl std::str::FromStr for $ty {
                type Err = $crate::error::WorldError;

                fn from_str(s: &str) -> $crate::error::Result<Self> {
                    Self::parse(s)
                }
            }
        )+
    };
}

/// Compact `Default` implementations preserving attributes and exact initializer expressions.
macro_rules! impl_default {
    () => {};
    ($(#[$m:meta])* $ty:ty => { $($body:tt)* }; $($rest:tt)*) => {
        $(#[$m])*
        impl Default for $ty {
            fn default() -> Self { $($body)* }
        }
        $crate::impl_default!($($rest)*);
    };
    ($(#[$m:meta])* $ty:ty => $body:expr; $($rest:tt)*) => {
        $(#[$m])*
        impl Default for $ty {
            fn default() -> Self { $body }
        }
        $crate::impl_default!($($rest)*);
    };
}

/// Compact struct definitions preserving every struct and field doc comment, derive list, and attribute.
macro_rules! pub_structs {
    () => {};
    ($(#[$meta:meta])* $svis:vis struct $name:ident { $($body:tt)* } $($rest:tt)*) => {
        $crate::pub_structs!(@fields [$(#[$meta])*] $svis $name [] [] $($body)*);
        $crate::pub_structs!($($rest)*);
    };
    ($(#[$meta:meta])* $svis:vis struct $name:ident < $($rest:tt)*) => {
        $crate::pub_structs!(@sgen [$(#[$meta])*] [$svis] [$name] [] $($rest)*);
    };
    (@sgen $m:tt [$sv:vis] [$n:ident] [$($g:tt)*] > { $($body:tt)* } $($rest:tt)*) => {
        $crate::pub_structs!(@fields $m $sv $n [<$($g)*>] [] $($body)*);
        $crate::pub_structs!($($rest)*);
    };
    (@sgen $m:tt $sv:tt $n:tt [$($g:tt)*] $t:tt $($rest:tt)*) => {
        $crate::pub_structs!(@sgen $m $sv $n [$($g)* $t] $($rest)*);
    };
    (@fields [$($meta:tt)*] $svis:vis $name:ident [$($g:tt)*] [$($out:tt)*]) => {
        $($meta)*
        $svis struct $name $($g)* { $($out)* }
    };
    (@fields $m:tt $sv:vis $n:ident $g:tt [$($o:tt)*] @opt $(#[$fm:meta])* $vis:vis $f:ident: $t:ty $(=> $d:literal)? $(, $($r:tt)*)?) => {
        $crate::pub_structs!(@fields $m $sv $n $g [$($o)* $(#[doc = $d])? #[serde(default, skip_serializing_if = "Option::is_none")] $(#[$fm])* $vis $f: $t,] $($($r)*)?);
    };
    (@fields $m:tt $sv:vis $n:ident $g:tt [$($o:tt)*] @skip($s:literal) $(#[$fm:meta])* $vis:vis $f:ident: $t:ty $(=> $d:literal)? $(, $($r:tt)*)?) => {
        $crate::pub_structs!(@fields $m $sv $n $g [$($o)* $(#[doc = $d])? #[serde(default, skip_serializing_if = $s)] $(#[$fm])* $vis $f: $t,] $($($r)*)?);
    };
    (@fields $m:tt $sv:vis $n:ident $g:tt [$($o:tt)*] @def $(#[$fm:meta])* $vis:vis $f:ident: $t:ty $(=> $d:literal)? $(, $($r:tt)*)?) => {
        $crate::pub_structs!(@fields $m $sv $n $g [$($o)* $(#[doc = $d])? #[serde(default)] $(#[$fm])* $vis $f: $t,] $($($r)*)?);
    };
    (@fields $m:tt $sv:vis $n:ident $g:tt [$($o:tt)*] $(#[$fm:meta])* $vis:vis $f:ident: $t:ty $(=> $d:literal)? $(, $($r:tt)*)?) => {
        $crate::pub_structs!(@fields $m $sv $n $g [$($o)* $(#[doc = $d])? $(#[$fm])* $vis $f: $t,] $($($r)*)?);
    };
}

/// Compact enum definitions preserving every enum and variant doc comment, derive list, and attribute.
macro_rules! pub_enums {
    () => {};
    ($(#[$meta:meta])* $svis:vis enum $name:ident { $($body:tt)* } $($rest:tt)*) => {
        $crate::pub_enums!(@v [$(#[$meta])*] $svis $name [] $($body)*);
        $crate::pub_enums!($($rest)*);
    };
    (@v [$($meta:tt)*] $svis:vis $name:ident [$($out:tt)*]) => {
        $($meta)*
        $svis enum $name { $($out)* }
    };
    (@v $m:tt $sv:vis $n:ident [$($o:tt)*] $(#[$vm:meta])* $v:ident { $($(#[$fm:meta])* $f:ident: $ft:ty $(=> $fd:literal)?),* $(,)? } $(=> $d:literal)? $(, $($r:tt)*)?) => {
        $crate::pub_enums!(@v $m $sv $n [$($o)* $(#[doc = $d])? $(#[$vm])* $v { $($(#[doc = $fd])? $(#[$fm])* $f: $ft,)* },] $($($r)*)?);
    };
    (@v $m:tt $sv:vis $n:ident [$($o:tt)*] $(#[$vm:meta])* $v:ident ( $($(#[$fm:meta])* $t:ty),* $(,)? ) $(=> $d:literal)? $(, $($r:tt)*)?) => {
        $crate::pub_enums!(@v $m $sv $n [$($o)* $(#[doc = $d])? $(#[$vm])* $v($($(#[$fm])* $t),*), ] $($($r)*)?);
    };
    (@v $m:tt $sv:vis $n:ident [$($o:tt)*] $(#[$vm:meta])* $v:ident $(= $disc:expr)? $(=> $d:literal)? $(, $($r:tt)*)?) => {
        $crate::pub_enums!(@v $m $sv $n [$($o)* $(#[doc = $d])? $(#[$vm])* $v $(= $disc)?,] $($($r)*)?);
    };
}

/// Compact one-line function/method definitions preserving doc comments, attributes, generics, and `const`.
macro_rules! short_fns {
    () => {};
    ($(#[$m:meta])* $vis:vis const fn $name:ident($($args:tt)*) $(-> $ret:ty)? => { $($body:tt)* } $(=> $doc:literal)?; $($rest:tt)*) => {
        $(#[doc = $doc])? $(#[$m])* $vis const fn $name($($args)*) $(-> $ret)? { $($body)* }
        $crate::short_fns!($($rest)*);
    };
    ($(#[$m:meta])* $vis:vis const fn $name:ident($($args:tt)*) $(-> $ret:ty)? => $body:expr $(=> $doc:literal)?; $($rest:tt)*) => {
        $(#[doc = $doc])? $(#[$m])* $vis const fn $name($($args)*) $(-> $ret)? { $body }
        $crate::short_fns!($($rest)*);
    };
    ($(#[$m:meta])* $vis:vis fn $name:ident($($args:tt)*) $(-> $ret:ty)? => { $($body:tt)* } $(=> $doc:literal)?; $($rest:tt)*) => {
        $(#[doc = $doc])? $(#[$m])* $vis fn $name($($args)*) $(-> $ret)? { $($body)* }
        $crate::short_fns!($($rest)*);
    };
    ($(#[$m:meta])* $vis:vis fn $name:ident($($args:tt)*) $(-> $ret:ty)? => $body:expr $(=> $doc:literal)?; $($rest:tt)*) => {
        $(#[doc = $doc])? $(#[$m])* $vis fn $name($($args)*) $(-> $ret)? { $body }
        $crate::short_fns!($($rest)*);
    };
    ($(#[$m:meta])* $vis:vis const fn $name:ident < $($rest:tt)*) => {
        $crate::short_fns!(@cgen [$(#[$m])*] [$vis] [$name] [] $($rest)*);
    };
    ($(#[$m:meta])* $vis:vis fn $name:ident < $($rest:tt)*) => {
        $crate::short_fns!(@gen [$(#[$m])*] [$vis] [$name] [] $($rest)*);
    };
    (@cgen [$($m:tt)*] [$vis:vis] [$name:ident] [$($g:tt)*] > ($($args:tt)*) $(-> $ret:ty)? => { $($body:tt)* } $(=> $doc:literal)?; $($rest:tt)*) => {
        $(#[doc = $doc])? $($m)* $vis const fn $name<$($g)*>($($args)*) $(-> $ret)? { $($body)* }
        $crate::short_fns!($($rest)*);
    };
    (@cgen [$($m:tt)*] [$vis:vis] [$name:ident] [$($g:tt)*] > ($($args:tt)*) $(-> $ret:ty)? => $body:expr $(=> $doc:literal)?; $($rest:tt)*) => {
        $(#[doc = $doc])? $($m)* $vis const fn $name<$($g)*>($($args)*) $(-> $ret)? { $body }
        $crate::short_fns!($($rest)*);
    };
    (@cgen [$($m:tt)*] [$vis:vis] [$name:ident] [$($g:tt)*] >> ($($args:tt)*) $(-> $ret:ty)? => { $($body:tt)* } $(=> $doc:literal)?; $($rest:tt)*) => {
        $(#[doc = $doc])? $($m)* $vis const fn $name<$($g)* >>($($args)*) $(-> $ret)? { $($body)* }
        $crate::short_fns!($($rest)*);
    };
    (@cgen [$($m:tt)*] [$vis:vis] [$name:ident] [$($g:tt)*] >> ($($args:tt)*) $(-> $ret:ty)? => $body:expr $(=> $doc:literal)?; $($rest:tt)*) => {
        $(#[doc = $doc])? $($m)* $vis const fn $name<$($g)* >>($($args)*) $(-> $ret)? { $body }
        $crate::short_fns!($($rest)*);
    };
    (@cgen $m:tt $vis:tt $name:tt [$($g:tt)*] $t:tt $($rest:tt)*) => {
        $crate::short_fns!(@cgen $m $vis $name [$($g)* $t] $($rest)*);
    };
    (@gen [$($m:tt)*] [$vis:vis] [$name:ident] [$($g:tt)*] > ($($args:tt)*) $(-> $ret:ty)? => { $($body:tt)* } $(=> $doc:literal)?; $($rest:tt)*) => {
        $(#[doc = $doc])? $($m)* $vis fn $name<$($g)*>($($args)*) $(-> $ret)? { $($body)* }
        $crate::short_fns!($($rest)*);
    };
    (@gen [$($m:tt)*] [$vis:vis] [$name:ident] [$($g:tt)*] > ($($args:tt)*) $(-> $ret:ty)? => $body:expr $(=> $doc:literal)?; $($rest:tt)*) => {
        $(#[doc = $doc])? $($m)* $vis fn $name<$($g)*>($($args)*) $(-> $ret)? { $body }
        $crate::short_fns!($($rest)*);
    };
    (@gen [$($m:tt)*] [$vis:vis] [$name:ident] [$($g:tt)*] >> ($($args:tt)*) $(-> $ret:ty)? => { $($body:tt)* } $(=> $doc:literal)?; $($rest:tt)*) => {
        $(#[doc = $doc])? $($m)* $vis fn $name<$($g)* >>($($args)*) $(-> $ret)? { $($body)* }
        $crate::short_fns!($($rest)*);
    };
    (@gen [$($m:tt)*] [$vis:vis] [$name:ident] [$($g:tt)*] >> ($($args:tt)*) $(-> $ret:ty)? => $body:expr $(=> $doc:literal)?; $($rest:tt)*) => {
        $(#[doc = $doc])? $($m)* $vis fn $name<$($g)* >>($($args)*) $(-> $ret)? { $body }
        $crate::short_fns!($($rest)*);
    };
    (@gen $m:tt $vis:tt $name:tt [$($g:tt)*] $t:tt $($rest:tt)*) => {
        $crate::short_fns!(@gen $m $vis $name [$($g)* $t] $($rest)*);
    };
}
pub(crate) use {impl_default, pub_enums, pub_structs, short_fns};

pub mod batched_rollout;
pub mod codec;
pub mod config;
pub mod error;
pub mod eval;
pub mod flow;
pub mod io;
pub mod model;
pub mod planner;
pub mod rollout;
pub mod sampler;
#[cfg(not(target_arch = "wasm32"))]
pub mod train;
pub mod vae;

pub use batched_rollout::{BatchedNoiseMode, BatchedRolloutEngine, BatchedRolloutState, BatchedRolloutStep};
pub use codec::{
    PIXEL_IDENTITY_CODEC, PixelIdentityCodec, SpatialCodec, image_to_neg_one_tensor,
    images_to_context_tensor, neg_one_tensor_to_image,
};
pub use config::{MemoryKind, WorldActionConfig, WorldModelConfig, WorldScale, WorldScaleSpec};
pub use error::{Result, WorldError};
pub use eval::{DEFAULT_EVAL_BATCH_SIZE, WorldEvalConfig, WorldEvalResult, WorldEvaluator};
pub use flow::{FlowLoss, FlowObjective, FlowObjectiveConfig, apply_context_noise, split_meanflow_target};
pub use io::{
    WORLD_FAMILY, WORLD_FORMAT_SPEC, WORLD_FORMAT_SPEC_V1, WORLD_FORMAT_SPEC_V2, WorldWeightsMeta,
    load_world_weights_from_bytes, write_world_weights_to_bytes,
};
#[cfg(not(target_arch = "wasm32"))]
pub use io::{
    WorldCheckpointParts, WorldResumed, export_world_f16, inspect_world_meta, load_world_weights,
    new_model_from_checkpoint_meta, resume_world_checkpoint, save_world_checkpoint, save_world_weights,
};
#[cfg(not(target_arch = "wasm32"))]
pub use model::inspect_world_value_head_meta;
pub use model::{
    AdaGnResBlock, BottleneckAttnBlock, CondEmbed, DEFAULT_DIT_MLP_RATIO, DEFAULT_VALUE_MAX_SYMLOG,
    DEFAULT_VALUE_NUM_BINS, DeltaMemoryCell, DiTAttention, DiTBlock, DiTRewardDoneHead, DiTScale,
    DiTWorldConfig, DiTWorldModel, FlowWorldModel, LatentDiTWorldModel, LatentFlowWorldModel, NativeSampler,
    RewardDoneHead, SpatialMemoryCell, SwiGluFfn, SymlogTwoHot, VelocityOutput, WORLD_VALUE_FAMILY,
    WORLD_VALUE_FORMAT_SPEC, WORLD_VALUE_TASK, WorldModel, WorldValueHead, WorldValueHeadConfig,
    WorldValueHeadMeta, default_delta_heads, symexp, symexp_f32, symlog, symlog_f32, world_value_task_kind,
};
pub use planner::{
    BranchScoreContext, BranchScorer, PlanResult, PlannerConfig, PlannerKind, StepScore,
    TrajectoryAccumulator, ValueBootstrappedScorer, WorldPlanner,
};
pub use rollout::{RolloutEngine, RolloutState, RolloutStep};
pub use sampler::{
    OdeSolver, SampleConfig, SampleOutput, TimeSchedule, sample_next_frame, sample_next_frame_from_noise,
    sample_next_frame_from_noise_with_memory, sample_next_frame_with_memory,
};
#[cfg(not(target_arch = "wasm32"))]
pub use train::{
    CachedLatentEpisode, DEFAULT_LATENT_ENCODE_BATCH, DEFAULT_VALUE_TARGET_EMA_DECAY, LatentEpisodeCache,
    ValueEpisode, ValueHeadLrSchedule, ValueHeadTrainConfig, ValueHeadTrainReport, ValueHeadTrainer,
    WorldOptimizerChoice, WorldTrainConfig, WorldTrainSummary, WorldTrainer, compute_lambda_returns,
};
pub use vae::{
    VaeAugmentConfig, VaeDomainShiftMetrics, VaeLoss, VaeLossConfig, WORLD_VAE_FAMILY, WORLD_VAE_FORMAT_SPEC,
    WORLD_VAE_TASK, WorldVae, WorldVaeConfig, WorldVaeMeta, augment_vae_batch, augment_vae_pair,
    evaluate_vae_domain_shift, evaluate_vae_domain_shift_async, load_world_vae_from_bytes,
    world_vae_task_kind, write_world_vae_to_bytes,
};
#[cfg(not(target_arch = "wasm32"))]
pub use vae::{
    WorldVaeEpochEvent, WorldVaeTrainConfig, WorldVaeTrainSummary, WorldVaeTrainer, export_world_vae_f16,
    inspect_world_vae_meta, load_world_vae, save_world_vae,
};

#[cfg(test)]
pub(crate) mod test_util {
    use folo_core::Tensor;

    use crate::codec::tensor_to_cpu_f32;
    use crate::config::{WorldActionConfig, WorldModelConfig, WorldScale};

    crate::short_fns! {
        pub(crate) fn tiny_cfg(size: u32, l: usize, num_actions: usize) -> WorldModelConfig => WorldModelConfig::new( WorldScale::TinyTest, [size, size], l, WorldActionConfig::Discrete { num_actions }, );
        pub(crate) fn bits(t: &Tensor) -> Vec<u32> => t.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect();
        #[track_caller] pub(crate) fn assert_close(got: &Tensor, want: &Tensor, atol: f32, rtol: f32, label: &str) => { assert_eq!(got.dims(), want.dims(), "{label}: shape mismatch"); for (i, (a, b)) in tensor_to_cpu_f32(got).unwrap().into_iter().zip(tensor_to_cpu_f32(want).unwrap()).enumerate() { assert!( a.is_finite() && b.is_finite() && (a - b).abs() <= atol + rtol * b.abs(), "{label}[{i}]: {a} vs {b} (atol={atol}, rtol={rtol})" ); } };
        #[track_caller] pub(crate) fn assert_close_abs_lt(got: &Tensor, want: &Tensor, atol: f32, label: &str) => { assert_eq!(got.dims(), want.dims(), "{label}: shape mismatch"); for (i, (a, b)) in tensor_to_cpu_f32(got).unwrap().into_iter().zip(tensor_to_cpu_f32(want).unwrap()).enumerate() { assert!( a.is_finite() && b.is_finite() && (a - b).abs() < atol, "{label}[{i}]: {a} vs {b} (atol={atol})" ); } };
        #[cfg(not(target_arch = "wasm32"))] pub(crate) fn test_gpu_device() -> Option<folo_core::Device> => folo_gpu::GpuContext::shared() .ok() .filter(|c| c.summary().device_type != "Cpu" || std::env::var("FOLO_GPU_TEST_SOFTWARE").is_ok()) .and_then(|_| folo_gpu::init().ok());
        #[cfg(target_arch = "wasm32")] pub(crate) fn test_gpu_device() -> Option<folo_core::Device> => None;
        #[cfg(not(target_arch = "wasm32"))] pub(crate) fn test_devices() -> Vec<folo_core::Device> => std::iter::once(folo_core::Device::Cpu).chain(test_gpu_device()).collect();
    }
}
