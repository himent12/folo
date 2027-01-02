//! FOLO neural-network layers, initialisation, optimizers, schedules, EMA, AMP, and `.folo` I/O.
//!
//! ```
//! use folo_core::{rng::Rng, Tensor};
//! use folo_nn::optim::{GradAccumulator, Optimizer, Sgd, StandardGroups};
//! use folo_nn::{Activation, ConvBnAct, DecayKind, Forward, LrSchedule, ModelEma, Module, Sequential};
//!
//! # fn main() -> folo_nn::Result<()> {
//! let build = |rng: &mut Rng| {
//!     Sequential::new()
//!         .push_named("stem", ConvBnAct::new(3, 8, 3, 2, 1, Activation::Silu, rng))
//!         .push_named("out", ConvBnAct::new(8, 4, 1, 1, 1, Activation::Identity, rng))
//! };
//! let mut rng = Rng::seed(0);
//! let model = build(&mut rng);
//! assert_eq!(model.named_parameters()[0].0, "stem.conv.weight");
//!
//! let mut ema = ModelEma::new(build(&mut Rng::seed(1)), &model)?;
//! let mut opt = Sgd::new(StandardGroups::from_module(&model).into_groups(0.01, 0.937, 5e-4))?;
//! let mut sched = LrSchedule::new(DecayKind::Linear, 2, 3, 0.01, 0.0, 0.0, 0.8)?;
//! let mut acc = GradAccumulator::new(&model.parameters());
//!
//! for _ in 0..3 {
//!     let x = Tensor::rand_uniform([2, 3, 16, 16], 0.0, 1.0, &mut rng);
//!     let loss = model.forward(&x)?.square()?.mean_all()?;
//!     acc.add(&loss.backward()?)?;
//!     sched.apply(&mut opt);
//!     acc.clip_grad_norm(10.0)?;
//!     opt.step(&acc)?;
//!     ema.update(&model)?;
//!     sched.advance();
//!     acc.zero();
//! }
//! assert_eq!((opt.step_count(), sched.step(), ema.updates()), (3, 3, 3));
//! # Ok(())
//! # }
//! ```

// Keep validation at the call site and format the diagnostic only when it fails.
macro_rules! invalid_if {
    ($condition:expr, $($message:tt)+) => {
        if $condition {
            return Err($crate::Error::Invalid(format!($($message)+)));
        }
    };
}

/// Compact single-expression function/method definitions preserving doc comments, attributes, generics, and `const`.
/// Multi-statement functions stay outside this macro so `rustfmt` formats them directly.
macro_rules! short_fns {
    () => {};
    ($(#[$m:meta])* $vis:vis const fn $name:ident($($args:tt)*) $(-> $ret:ty)? => $body:expr $(=> $doc:literal)?; $($rest:tt)*) => {
        $(#[doc = $doc])? $(#[$m])* $vis const fn $name($($args)*) $(-> $ret)? { $body }
        $crate::short_fns!($($rest)*);
    };
    ($(#[$m:meta])* $vis:vis fn $name:ident($($args:tt)*) $(-> $ret:ty)? => $body:expr $(=> $doc:literal)?; $($rest:tt)*) => {
        $(#[doc = $doc])? $(#[$m])* $vis fn $name($($args)*) $(-> $ret)? { $body }
        $crate::short_fns!($($rest)*);
    };
    ($(#[$m:meta])* $vis:vis fn $name:ident < $($rest:tt)*) => {
        $crate::short_fns!(@gen [$(#[$m])*] [$vis] [$name] [] $($rest)*);
    };
    (@gen [$($m:tt)*] [$vis:vis] [$name:ident] [$($g:tt)*] > ($($args:tt)*) $(-> $ret:ty)? => $body:expr $(=> $doc:literal)?; $($rest:tt)*) => {
        $(#[doc = $doc])? $($m)* $vis fn $name<$($g)*>($($args)*) $(-> $ret)? { $body }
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
pub(crate) use short_fns;

pub mod amp;
mod copy;
mod ema;
mod error;
pub mod init;
pub mod io;
mod layers;
pub mod lora;
mod module;
pub mod optim;
mod sched;
#[cfg(test)]
mod test_device;

pub use amp::{AmpContract, GradScaler, ScaleUpdate, unscale_, unscale_prepare_device_, usable_scale};
pub use ema::{
    EMA_DECAY, EMA_MAX_WINDOW, EMA_TAU, EmaContract, EmaMode, EmaPowerConfig, EmaState, ModelEma,
    PEMA_GAMMA_0, PEMA_LF_MIN, PEMA_RHO, ema_for_run,
};
pub use error::{Error, Result};
#[doc(hidden)]
pub use layers::attention::WindowAttention;
pub use layers::{
    Activation, AdaLNZero, AdaLNZeroMod, BN_EPS, BN_MOMENTUM, BatchNorm2d, Concat, Conv2d, Conv2dConfig,
    ConvBnAct, DEFAULT_MAX_PERIOD, DEFAULT_MHC_DIAG_INIT, DEFAULT_NORM_GRU_UPDATE_BIAS,
    DEFAULT_SINKHORN_ITERS, DIFF_ATTN_LAMBDA_STD, DiffMultiHeadAttention, DiffMultiHeadAttentionConfig,
    DynamicRouter, EMBEDDING_INIT_STD, Embedding, FiLM, GROUP_NORM_EPS, GRUCell, GroupNorm, Identity,
    KvCache, LAYER_NORM_EPS, LayerNorm, Linear, LiveFiniteCheck, LoopedStepModulator, ManifoldHyperConnect,
    ManifoldHyperConnectConfig, MaxPool2d, ModuleList, MultiHeadAttention, MultiHeadAttentionConfig,
    NoBnStatsGuard, NormGRUCell, PixelShuffle, PixelUnshuffle, RMS_NORM_EPS, ROPE_DEFAULT_BASE, RmsNorm,
    RoPE, RoPE2d, RoutingWeights, RunningStats, Sequential, SinusoidalTimeEmbedding, Upsample,
    diff_attn_lambda_init, fuse_conv_bn, is_bn_stats_update_enabled, no_bn_stats_update, sinkhorn_birkhoff,
};
pub use module::{Forward, Layer, Mode, Module, NamedTensor, TensorKind, checkpoint_module};
pub use sched::{
    DEFAULT_ONE_CYCLE_DIV_FACTOR, DEFAULT_ONE_CYCLE_PCT_START, DEFAULT_POLY_POWER, DEFAULT_RESTART_CYCLES,
    DEFAULT_RESTART_MULT, DecayKind, LrSchedule, SchedContract, SchedUnit, WARMUP_FLOOR,
    WSD_DEFAULT_DECAY_FRACTION, WsdTail, warmup_iters, warmup_iters_floor,
};
