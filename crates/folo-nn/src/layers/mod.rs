//! Layers: convolution, normalisation, linear, embeddings, conditioning, RoPE, attention, RNNs,
//! activations, pooling, upsampling, pixel shuffle, containers, and `ConvBnAct`.

mod attention;
mod batchnorm;
mod cond;
mod container;
mod conv;
mod conv_bn_act;
mod embed;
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
pub use embed::{DEFAULT_MAX_PERIOD, EMBEDDING_INIT_STD, Embedding, SinusoidalTimeEmbedding};
pub use norm::{GROUP_NORM_EPS, GroupNorm, LAYER_NORM_EPS, LayerNorm, RMS_NORM_EPS, RmsNorm};
pub use rnn::{DEFAULT_NORM_GRU_UPDATE_BIAS, GRUCell, NormGRUCell};
pub use rope::{ROPE_DEFAULT_BASE, RoPE, RoPE2d};
pub use simple::{Activation, Concat, Identity, Linear, MaxPool2d, PixelShuffle, PixelUnshuffle, Upsample};

pub(crate) fn match_dtype(
    t: &folo_core::Tensor,
    target: folo_core::DType,
) -> crate::Result<folo_core::Tensor> {
    if t.dtype() == target { Ok(t.clone()) } else { Ok(t.to_dtype(target)?) }
}
