//! World-model training configuration and trainer ([`WorldTrainConfig`], [`WorldTrainer`]).
//!
//! Native-only (`#[cfg(not(target_arch = "wasm32"))]`) because training uses multi-threaded
//! [`folo_data::world::SequenceLoader`], filesystem checkpoints, and wall-clock timing.

mod config;
mod trainer;

pub use config::{WorldOptimizerChoice, WorldTrainConfig};
pub use trainer::{WorldTrainSummary, WorldTrainer};
