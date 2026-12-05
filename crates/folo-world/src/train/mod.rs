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

pub use config::{WorldOptimizerChoice, WorldTrainConfig};
pub use latent::{CachedLatentEpisode, DEFAULT_LATENT_ENCODE_BATCH, LatentEpisodeCache};
pub use trainer::{WorldTrainSummary, WorldTrainer};
