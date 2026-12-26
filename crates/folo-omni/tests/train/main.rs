//! Integration tests for `folo_omni::objective` and `folo_omni::train`.

#[path = "../common/mod.rs"]
pub mod common;

mod best_and_val;
mod causal_and_perceptual;
mod co_train_and_rect;
mod diagnose;
mod fast_parity_and_rare;
mod latent_and_transfer;
mod objective_and_losses;
mod occlusion_persistence;
mod p2_head;
mod sub_stride;
mod trainer_core;

pub use common::*;

pub fn perturb_zero_inits(model: &folo_omni::FoloOmniModel, seed: u64) {
    common::perturb_zero_inits(model, &mut folo_core::rng::Rng::seed(seed));
}
