//! Shared `WorldTrainer` / `WorldVaeTrainer` configs, bit-exact resume, legacy checkpoint rewrite,
//! and GPU F16 AMP smoke helpers.
#![allow(dead_code)]

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use folo_api::WorldEvent;
use folo_core::Device;
use folo_core::rng::Rng;
use folo_data::world::InMemoryWorldDataset;
use folo_nn::Module;
use folo_nn::optim::{AdamW, GradAccumulator, Optimizer, StandardGroups};
use folo_world::{
    FlowObjectiveConfig, FlowWorldModel, OdeSolver, SampleConfig, WorldOptimizerChoice,
    WorldCheckpointParts, WorldTrainConfig, WorldTrainSummary, WorldTrainer, WorldVae, WorldVaeTrainConfig,
    resume_world_checkpoint, save_world_checkpoint,
};

use super::asserts::state_bits;
use super::builders::{tiny_cfg, tiny_vae_cfg};

/// Builds a compact deterministic CPU `WorldTrainConfig` for integration tests.
pub fn tiny_train_cfg(size: u32, ctx_len: usize, num_actions: usize, epochs: u32) -> WorldTrainConfig {
    WorldTrainConfig {
        model: tiny_cfg(size, ctx_len, num_actions).with_reward_done(true),
        flow: FlowObjectiveConfig { context_noise_prob: 0.1, cfg_drop_prob: 0.1, ..Default::default() },
        sample: SampleConfig::new(OdeSolver::Euler, 1),
        optimizer: WorldOptimizerChoice::AdamW,
        epochs,
        batch_size: 4,
        lr0: 2e-3,
        lrf: 0.1,
        warmup_iters: 1,
        bptt_steps: 1,
        self_forcing_prob: 0.0,
        use_ema: true,
        seed: 41,
        device: Device::Cpu,
        eval_every: 0,
        loader_workers: 0,
        ..Default::default()
    }
}

/// Builds a compact deterministic CPU `WorldVaeTrainConfig` for integration tests.
pub fn tiny_vae_train_cfg(epochs: u32) -> WorldVaeTrainConfig {
    WorldVaeTrainConfig {
        vae: tiny_vae_cfg(4, 4),
        image_size: [32, 32],
        epochs,
        batch_size: 4,
        lr0: 3e-3,
        use_ema: true,
        seed: 77,
        device: Device::Cpu,
        eval_every: 1,
        eval_max_batches: 4,
        ..WorldVaeTrainConfig::default()
    }
}

/// Runs a `WorldTrainer` and sets its cooperative stop flag once epoch `target` finishes.
pub fn stop_after_epoch(tr: WorldTrainer, target: u32) -> WorldTrainSummary {
    let stop = Arc::new(AtomicBool::new(false));
    let scb = stop.clone();
    tr.with_stop_flag(stop)
        .with_event_callback(move |ev| {
            if let WorldEvent::Epoch(ep) = ev
                && ep.epoch == target
            {
                scb.store(true, Ordering::Release);
            }
        })
        .train()
        .unwrap()
}

/// Creates a pixel or latent `WorldTrainer` depending on `vae`.
pub fn make_world_trainer(
    cfg: WorldTrainConfig,
    ds: Arc<InMemoryWorldDataset>,
    vae: Option<&WorldVae>,
) -> WorldTrainer {
    match vae {
        Some(v) => WorldTrainer::new_latent(cfg, v.clone_weights().unwrap(), ds, None).unwrap(),
        None => WorldTrainer::new(cfg, ds, None).unwrap(),
    }
}

/// Trains a `WorldTrainer` to completion and returns `(final_total_loss, live_state_bits, ema_state_bits)`.
pub fn train_world_bits(
    cfg: WorldTrainConfig,
    ds: Arc<InMemoryWorldDataset>,
    vae: Option<&WorldVae>,
) -> (WorldTrainSummary, Vec<(String, Vec<u32>)>, Option<Vec<(String, Vec<u32>)>>) {
    let mut tr = make_world_trainer(cfg, ds, vae);
    let sum = tr.train().unwrap();
    let live = state_bits(tr.model());
    let ema = tr.ema_model().map(|m| state_bits(m));
    (sum, live, ema)
}

/// Verifies uninterrupted training matches stop-at-epoch-1 + checkpoint resume bit-for-bit.
#[track_caller]
pub fn verify_bit_exact_resume(
    dir: &Path,
    cfg: WorldTrainConfig,
    ds: Arc<InMemoryWorldDataset>,
    vae: Option<&WorldVae>,
) -> Vec<(String, Vec<u32>)> {
    let (sf, fl, fe) = train_world_bits(cfg.clone(), ds.clone(), vae);
    assert!(sf.final_train_loss.total.is_finite());
    let s1 = stop_after_epoch(
        make_world_trainer(WorldTrainConfig { save_dir: Some(dir.to_path_buf()), ..cfg.clone() }, ds.clone(), vae),
        1,
    );
    assert!(s1.epochs_completed == 1 && s1.stopped);
    let ckpt = dir.join("weights/last.folo");
    let mut res = match vae {
        Some(v) => WorldTrainer::resume_latent(&ckpt, cfg, v.clone_weights().unwrap(), ds, None).unwrap(),
        None => WorldTrainer::resume(&ckpt, cfg, ds, None).unwrap(),
    };
    let sr = res.train().unwrap();
    assert_eq!(
        (
            sr.steps_completed,
            sr.final_train_loss.total.to_bits(),
            state_bits(res.model()),
            res.ema_model().map(|m| state_bits(m)),
        ),
        (sf.steps_completed, sf.final_train_loss.total.to_bits(), fl.clone(), fe)
    );
    fl
}

/// Rewrites the serialized `train_config` JSON inside a `WorldTrainer` checkpoint file.
pub fn rewrite_ckpt_train_json(
    src: &Path,
    dst: &Path,
    cfg: &WorldTrainConfig,
    mutate: impl FnOnce(&mut serde_json::Value),
) {
    let tm = FlowWorldModel::new(cfg.model.clone(), &mut Rng::seed(1)).unwrap();
    let mut to = cfg.build_optimizer(&tm).unwrap();
    let mut te = folo_nn::ModelEma::with_power(tm.clone_structure(2).unwrap(), &tm, cfg.ema_power).unwrap();
    let raw = resume_world_checkpoint(src, &tm, to.as_mut(), Some(&mut te)).unwrap();
    let mut json = raw.resumed.train_config.clone();
    mutate(&mut json);
    save_world_checkpoint(
        dst,
        &WorldCheckpointParts {
            model: &tm,
            meta: &raw.meta,
            ema: Some(&te),
            optimizer: to.as_ref(),
            schedule: &raw.resumed.schedule,
            scaler: raw.scaler.as_ref(),
            rng: &raw.resumed.rng,
            epoch: raw.resumed.epoch,
            best: raw.resumed.best,
            best_from_val: raw.best_from_val.unwrap_or(false),
            train_config: &json,
            metrics: None,
        },
    )
    .unwrap();
}

/// Saves an epoch-1 checkpoint under `dir/ep1` and rewrites its JSON into `dir/legacy.folo`.
#[track_caller]
pub fn make_legacy_ckpt(
    dir: &Path,
    cfg: &WorldTrainConfig,
    ds: Arc<InMemoryWorldDataset>,
    mutate: impl FnOnce(&mut serde_json::Value),
) -> PathBuf {
    let ep1 = dir.join("ep1");
    let s1 = stop_after_epoch(
        WorldTrainer::new(WorldTrainConfig { save_dir: Some(ep1.clone()), ..cfg.clone() }, ds, None).unwrap(),
        1,
    );
    assert_eq!(s1.epochs_completed, 1);
    let leg = dir.join("legacy.folo");
    rewrite_ckpt_train_json(&ep1.join("weights/last.folo"), &leg, cfg, mutate);
    leg
}

/// Asserts two trainer configs produce bit-identical loss and live weights (e.g. during warmup gating).
#[track_caller]
pub fn assert_warmup_gate_parity(
    cfg_off: WorldTrainConfig,
    cfg_on: WorldTrainConfig,
    ds: Arc<InMemoryWorldDataset>,
) {
    let (s0, b0, _) = train_world_bits(cfg_off, ds.clone(), None);
    let (s1, b1, _) = train_world_bits(cfg_on, ds, None);
    assert_eq!((s1.final_train_loss.total.to_bits(), b1), (s0.final_train_loss.total.to_bits(), b0));
}

/// Smoke-tests a 1-epoch GPU AMP `WorldTrainer` run and asserts finite loss plus weight updates.
#[track_caller]
pub fn assert_gpu_amp_train_smoke(
    cfg: WorldTrainConfig,
    ds: Arc<InMemoryWorldDataset>,
    vae: Option<&WorldVae>,
) {
    let mut tr = make_world_trainer(cfg, ds, vae);
    let before = state_bits(tr.model());
    assert!(tr.train().unwrap().final_train_loss.total.is_finite());
    assert_ne!(state_bits(tr.model()), before);
}

/// Runs `steps` AdamW optimization steps on `model` using `loss_fn`, returning each step's scalar loss.
pub fn run_adamw_steps<M: Module>(
    model: &M,
    steps: usize,
    lr: f32,
    wd: f32,
    clip_norm: Option<f32>,
    mut loss_fn: impl FnMut(usize) -> (folo_core::Tensor, f32),
) -> Vec<f32> {
    let mut opt = AdamW::new(StandardGroups::from_module(model).into_groups(lr, 0.9, wd)).unwrap();
    let mut acc = GradAccumulator::new(&model.parameters());
    let mut losses = Vec::with_capacity(steps);
    for i in 0..steps {
        let (loss, val) = loss_fn(i);
        assert!(val.is_finite(), "non-finite loss at step {i}: {val}");
        losses.push(val);
        acc.add(&loss.backward().unwrap()).unwrap();
        if let Some(c) = clip_norm {
            acc.clip_grad_norm(c).unwrap();
        }
        opt.step(&acc).unwrap();
        acc.zero();
    }
    losses
}
