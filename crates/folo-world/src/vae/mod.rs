//! Native compact convolutional VAE ([`WorldVae`]) implementing [`crate::SpatialCodec`],
//! composite reconstruction + gradient + KL loss ([`VaeLoss`]), deterministic domain augmentation
//! and domain-shift evaluation ([`VaeAugmentConfig`], [`augment_vae_batch`], [`augment_vae_pair`],
//! [`evaluate_vae_domain_shift`], [`evaluate_vae_domain_shift_async`]), `.folo` persistence, and
//! native `WorldVaeTrainer`.

pub mod augment;
pub mod config;
pub mod io;
pub mod loss;
pub mod model;
#[cfg(not(target_arch = "wasm32"))]
pub mod train;

pub use augment::{
    VaeAugmentConfig, VaeDomainShiftMetrics, augment_vae_batch, augment_vae_pair, evaluate_vae_domain_shift,
    evaluate_vae_domain_shift_async,
};
pub use config::{VaeUpsample, WorldVaeConfig};
pub use io::{
    WORLD_VAE_FAMILY, WORLD_VAE_FORMAT_SPEC, WORLD_VAE_TASK, WorldVaeMeta, load_world_vae_from_bytes,
    load_world_vae_from_file, world_vae_task_kind, write_world_vae_to_bytes,
};
#[cfg(not(target_arch = "wasm32"))]
pub use io::{export_world_vae_f16, inspect_world_vae_meta, load_world_vae, save_world_vae};
pub use loss::{VaeLoss, VaeLossConfig};
pub use model::WorldVae;
#[cfg(not(target_arch = "wasm32"))]
pub use train::{WorldVaeEpochEvent, WorldVaeTrainConfig, WorldVaeTrainSummary, WorldVaeTrainer};
