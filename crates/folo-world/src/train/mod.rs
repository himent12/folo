//! World-model training configuration and trainer ([`WorldTrainConfig`], [`WorldTrainer`]).
//!
//! Native-only (`#[cfg(not(target_arch = "wasm32"))]`) because training uses multi-threaded
//! [`folo_data::world::SequenceLoader`], filesystem checkpoints, and wall-clock timing.

mod batch;
mod config;
mod latent;
mod memory;
mod source;
mod trainer;
pub mod value;

pub use config::{WorldOptimizerChoice, WorldTrainConfig};
pub use latent::{CachedLatentEpisode, DEFAULT_LATENT_ENCODE_BATCH, LatentEpisodeCache};
pub use trainer::{WorldTrainSummary, WorldTrainer};
pub use value::{
    DEFAULT_VALUE_TARGET_EMA_DECAY, ValueEpisode, ValueHeadLrSchedule, ValueHeadTrainConfig,
    ValueHeadTrainReport, ValueHeadTrainer, compute_lambda_returns,
};
