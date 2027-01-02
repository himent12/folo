//! Layers: convolution, normalisation, linear, embeddings, conditioning, RoPE, attention,
//! differential attention, manifold-constrained hyper-connections, looped step modulation, RNNs,
//! activations, pooling, upsampling, pixel shuffle, containers, and `ConvBnAct`.

pub(crate) mod attention;
mod batchnorm;
mod cond;
mod container;
mod conv;
mod conv_bn_act;
mod diff_attn;
mod embed;
mod loop_mod;
mod mhc;
mod norm;
mod rnn;
mod rope;
mod simple;

pub use attention::{KvCache, MultiHeadAttention, MultiHeadAttentionConfig};
pub use batchnorm::{
    BN_EPS, BN_MOMENTUM, BatchNorm2d, LiveFiniteCheck, NoBnStatsGuard, RunningStats,
    is_bn_stats_update_enabled, no_bn_stats_update,
};
pub use cond::{AdaLNZero, AdaLNZeroMod, FiLM};
pub use container::{ModuleList, Sequential};
pub use conv::{Conv2d, Conv2dConfig};
pub use conv_bn_act::{ConvBnAct, fuse_conv_bn};
pub use diff_attn::{
    DIFF_ATTN_LAMBDA_STD, DiffMultiHeadAttention, DiffMultiHeadAttentionConfig, diff_attn_lambda_init,
};
pub use embed::{DEFAULT_MAX_PERIOD, EMBEDDING_INIT_STD, Embedding, SinusoidalTimeEmbedding};
pub use loop_mod::LoopedStepModulator;
pub use mhc::{
    DEFAULT_MHC_DIAG_INIT, DEFAULT_SINKHORN_ITERS, DynamicRouter, ManifoldHyperConnect,
    ManifoldHyperConnectConfig, RoutingWeights, sinkhorn_birkhoff,
};
pub use norm::{GROUP_NORM_EPS, GroupNorm, LAYER_NORM_EPS, LayerNorm, RMS_NORM_EPS, RmsNorm};
pub use rnn::{DEFAULT_NORM_GRU_UPDATE_BIAS, GRUCell, NormGRUCell};
pub use rope::{ROPE_DEFAULT_BASE, RoPE, RoPE2d};
pub use simple::{Activation, Concat, Identity, Linear, MaxPool2d, PixelShuffle, PixelUnshuffle, Upsample};

macro_rules! config_setters {
    ($( $(#[$attr:meta])* $name:ident: $ty:ty; )*) => {
        $(
            $(#[$attr])*
            pub fn $name(mut self, v: $ty) -> Self {
                self.$name = v;
                self
            }
        )*
    };
}
pub(super) use config_setters;

pub(crate) fn match_dtype(
    t: &folo_core::Tensor,
    target: folo_core::DType,
) -> crate::Result<folo_core::Tensor> {
    if t.dtype() == target { Ok(t.clone()) } else { Ok(t.to_dtype(target)?) }
}

/// Multiply `a * b`, returning an overflow error prefixed by `op` and `what`.
pub(super) fn mul_checked(op: &str, a: usize, b: usize, what: &str) -> crate::Result<usize> {
    a.checked_mul(b).ok_or_else(|| crate::Error::Invalid(format!("{op}: {what} overflow")))
}

/// Check that a contiguous F32 buffer fits the allocator's byte and pointer-offset limits.
fn check_f32_alloc(op: &str, what: &str, elems: usize) -> crate::Result<()> {
    invalid_if!(elems > isize::MAX as usize / size_of::<f32>(), "{op}: {what} exceeds allocation limit");
    Ok(())
}
