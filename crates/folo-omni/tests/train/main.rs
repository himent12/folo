//! Integration tests for `folo_omni::objective` and `folo_omni::train`:
//! - `objective_grad`: Object-Aware flow `grad_check` + object/background ratio, JEPA & temporal
//!   occlusion gradient checks, pseudo-saliency & corruption determinism, empty-GT zero-NaN safety.
//! - `convergence`: deterministic CPU Joint convergence, temporal occlusion recovery, `VisionOnly`
//!   convergence on synthetic shapes, `WorldSelfSupervised` on unboxed world episodes, weight transfer.
//! - `resume_and_gpu`: bit-exact CPU checkpoint resume (`AdamW` & `MuSgd`, BPTT + memory +
//!   Self-Forcing + Diffusion Forcing) and GPU F16 AMP `GradScaler` smoke test.
//! - `vision_transfer`: pretrained `folo-vision` v1/v2 warm-start transfer (BN & WS-QARep folding,
//!   EMA preference, GroupNorm preservation, incomplete/corrupt rejection, broadcast-view rollback).
//! - `rare_class_oversample`: `rare_class_oversample` config validation, strided gap-frame exclusion,
//!   `Split::Train` scoping, `run_steps` + `grad_accum_steps` parity, and bit-exact resume.
//! - `best_and_val_det` & `best_resume_and_val_edges`: `into_best_model()` peak-epoch restoration
//!   (`run_dir = Some`/`None`, crash-recovery staging promotion, stale/corrupt/standalone resume
//!   guards, `run_steps` fallback) and `Joint`-mode `val_det_loss` validation (sparse labels,
//!   all-background episodes, rectangular O2O, non-finite rollout isolation).
//! - `fast_train_parity`: split-neck `forward_p3_only` parity, subset-decoded temporal prior &
//!   clean-row `target_neck` reuse parity, ROI + rayon object weight map parity, zero-clone batched
//!   validation parity, BPTT live `prev_n3` & multi-step Self-Forcing resume, and GPU fused
//!   detection loss + deferred `grad_accum_steps` parity.

mod accuracy_math_and_fast_sota;
mod accuracy_upgrades;
mod best_and_val_det;
mod best_resume_and_val_edges;
mod convergence;
mod fast_train_parity;
mod latent_trainer;
mod objective_grad;
mod perceptual_and_fp_cal;
mod r1_review_regressions;
mod rare_class_oversample;
mod rect_vision;
mod resume_and_gpu;
mod vision_transfer;

use std::sync::Arc;

use folo_data::world::{WorldDataset, WorldSynthConfig, open_world, write_world_synth};
use folo_omni::{OmniModelConfig, OmniScale};
use folo_test_support::TestDir;
use folo_world::WorldActionConfig;

/// Build a compact 32×32 `TinyTest` [`OmniModelConfig`] matching `arena` (4 classes, 9 actions).
pub fn tiny_arena_model_cfg(context_len: usize, memory_channels: usize) -> OmniModelConfig {
    let classes: Vec<String> = folo_data::world::env_entity_classes("arena")
        .expect("arena classes")
        .iter()
        .map(|s| (*s).to_string())
        .collect();
    OmniModelConfig::new(
        OmniScale::TinyTest,
        [32, 32],
        classes.len(),
        context_len,
        WorldActionConfig::Discrete { num_actions: 9 },
    )
    .with_class_names(classes)
    .with_memory_channels(memory_channels)
}

/// Generate a deterministic tiny `arena` 32×32 world dataset inside `dir` and open its train split.
pub fn make_arena_world_ds(
    dir: &TestDir,
    episodes: usize,
    max_steps: u32,
    include_boxes: bool,
    seed: u64,
) -> Arc<dyn WorldDataset> {
    let synth_cfg = WorldSynthConfig {
        environment: "arena".into(),
        episodes,
        val_fraction: 0.0,
        resolution: [32, 32],
        max_steps,
        seed,
        include_boxes,
        ..WorldSynthConfig::default()
    };
    write_world_synth(&synth_cfg, dir.path()).expect("write synthetic arena dataset");
    let loaded = open_world(dir.path()).expect("open synthetic arena dataset");
    Arc::new(loaded.train)
}
