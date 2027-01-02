//! Shared training configuration, bit-exact resume checks, checkpoint metadata and optimizer steps.
#![allow(dead_code)]

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use folo_api::WorldEvent;
use folo_core::Device;
use folo_core::rng::Rng;
use folo_data::world::InMemoryWorldDataset;
use folo_nn::Module;
use folo_nn::optim::{AdamW, GradAccumulator, Optimizer, StandardGroups};
use folo_world::{
    FlowObjectiveConfig, FlowWorldModel, OdeSolver, SampleConfig, WorldCheckpointParts, WorldModel,
    WorldOptimizerChoice, WorldTrainConfig, WorldTrainSummary, WorldTrainer, WorldVae, WorldVaeTrainConfig,
    WorldWeightsMeta, export_world_f16, load_world_weights, load_world_weights_from_bytes,
    resume_world_checkpoint, save_world_checkpoint, save_world_weights, write_world_weights_to_bytes,
};

use super::asserts::{assert_close, bits, state_bits};
use super::builders::{tiny_cfg, tiny_vae_cfg};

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

pub fn stop_after_epoch(tr: WorldTrainer, target: u32) -> (WorldTrainSummary, usize, usize) {
    let (stop, steps, epochs) = (
        Arc::new(AtomicBool::new(false)),
        Arc::new(std::sync::atomic::AtomicUsize::new(0)),
        Arc::new(std::sync::atomic::AtomicUsize::new(0)),
    );
    let (scb, stcb, ecb) = (stop.clone(), steps.clone(), epochs.clone());
    let sum = tr
        .with_stop_flag(stop)
        .with_event_callback(move |ev| match ev {
            WorldEvent::Step(_) => {
                stcb.fetch_add(1, Ordering::Relaxed);
            }
            WorldEvent::Epoch(ep) => {
                ecb.fetch_add(1, Ordering::Relaxed);
                if ep.epoch == target {
                    scb.store(true, Ordering::Release);
                }
            }
            _ => {}
        })
        .train()
        .unwrap();
    (sum, steps.load(Ordering::Relaxed), epochs.load(Ordering::Relaxed))
}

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

#[track_caller]
fn train_ref_and_ep1(
    ep1_dir: &Path,
    cfg: &WorldTrainConfig,
    ds: &Arc<InMemoryWorldDataset>,
    vae: Option<&WorldVae>,
) -> (WorldTrainSummary, StateBits, Option<StateBits>, std::path::PathBuf) {
    let mut full = make_world_trainer(cfg.clone(), ds.clone(), vae);
    let sf = full.train().unwrap();
    assert!(sf.final_train_loss.total.is_finite());
    let (live, ema) = (state_bits(full.model()), full.ema_model().map(|m| state_bits(m)));
    let ep1_cfg = WorldTrainConfig { save_dir: Some(ep1_dir.to_path_buf()), ..cfg.clone() };
    let (s1, step_evs, ep_evs) = stop_after_epoch(make_world_trainer(ep1_cfg, ds.clone(), vae), 1);
    assert!(s1.epochs_completed == 1 && s1.stopped && step_evs >= 1 && ep_evs == 1);
    let ckpt = ep1_dir.join("weights/last.folo");
    assert!(ckpt.is_file() && ep1_dir.join("weights/best.folo").is_file());
    (sf, live, ema, ckpt)
}

#[track_caller]
pub fn verify_bit_exact_resume(
    dir: &Path,
    cfg: WorldTrainConfig,
    ds: Arc<InMemoryWorldDataset>,
    vae: Option<&WorldVae>,
) -> (StateBits, std::path::PathBuf) {
    let (sf, live, ema, ckpt) = train_ref_and_ep1(dir, &cfg, &ds, vae);
    let mut res = match vae {
        Some(v) => WorldTrainer::resume_latent(&ckpt, cfg, v.clone_weights().unwrap(), ds, None).unwrap(),
        None => WorldTrainer::resume(&ckpt, cfg, ds, None).unwrap(),
    };
    let sr = res.train().unwrap();
    assert_eq!(
        (sr.epochs_completed, sr.steps_completed, sr.final_train_loss.total.to_bits()),
        (sf.epochs_completed, sf.steps_completed, sf.final_train_loss.total.to_bits())
    );
    assert_eq!((state_bits(res.model()), res.ema_model().map(|m| state_bits(m))), (live.clone(), ema));
    (live, ckpt)
}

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

pub fn run_adamw_steps<M: Module>(
    model: &M,
    steps: usize,
    lr: f64,
    wd: f64,
    clip_norm: Option<f64>,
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

pub type StateBits = Vec<(String, Vec<u32>)>;

#[track_caller]
pub fn verify_legacy_ckpt_compat(
    dir: &Path,
    ref_cfg: WorldTrainConfig,
    ds: Arc<InMemoryWorldDataset>,
    mutate: impl FnOnce(&mut serde_json::Value),
    bad_cfgs: Vec<WorldTrainConfig>,
) -> (u32, StateBits, StateBits) {
    let (sfull, fl, fe_opt, ckpt) = train_ref_and_ep1(&dir.join("ep1"), &ref_cfg, &ds, None);
    let fe = fe_opt.unwrap();
    let leg = dir.join("legacy.folo");
    rewrite_ckpt_train_json(&ckpt, &leg, &ref_cfg, mutate);
    for bad in bad_cfgs {
        assert!(WorldTrainer::resume(&leg, bad, ds.clone(), None).is_err());
    }
    let mut res = WorldTrainer::resume(&leg, ref_cfg, ds, None).unwrap();
    let sr_bits = res.train().unwrap().final_train_loss.total.to_bits();
    let want_bits = sfull.final_train_loss.total.to_bits();
    assert_eq!(
        (sr_bits, state_bits(res.model()), state_bits(res.ema_model().unwrap())),
        (want_bits, fl.clone(), fe.clone())
    );
    (want_bits, fl, fe)
}

/// Build a [`WorldTrainer`], run `train()`, assert finite final loss, and return its model's `state_bits`.
#[track_caller]
pub fn train_state_bits(
    cfg: WorldTrainConfig,
    ds: Arc<InMemoryWorldDataset>,
    vae: Option<&WorldVae>,
) -> StateBits {
    let mut tr = make_world_trainer(cfg, ds, vae);
    assert!(tr.train().unwrap().final_train_loss.total.is_finite());
    state_bits(tr.model())
}

#[track_caller]
pub fn assert_trainer_smoke(cfg: WorldTrainConfig, ds: Arc<InMemoryWorldDataset>, vae: Option<&WorldVae>) {
    let mut tr = make_world_trainer(cfg, ds, vae);
    let before = state_bits(tr.model());
    assert!(tr.train().unwrap().final_train_loss.total.is_finite() && state_bits(tr.model()) != before);
}

#[track_caller]
pub fn assert_warmup_gates_sf(
    w_off: WorldTrainConfig,
    w_on: WorldTrainConfig,
    ds: Arc<InMemoryWorldDataset>,
) {
    let (mut t0, mut t1) =
        (WorldTrainer::new(w_off, ds.clone(), None).unwrap(), WorldTrainer::new(w_on, ds, None).unwrap());
    assert_eq!(
        (t1.train().unwrap().final_train_loss.total.to_bits(), state_bits(t1.model())),
        (t0.train().unwrap().final_train_loss.total.to_bits(), state_bits(t0.model()))
    );
}

#[track_caller]
#[allow(clippy::too_many_arguments)]
pub fn verify_world_io_and_f16(
    dir: &Path,
    stem: &str,
    model: &FlowWorldModel,
    meta: &WorldWeightsMeta,
    x: &folo_core::Tensor,
    ctx: &folo_core::Tensor,
    t: &folo_core::Tensor,
    tau: &folo_core::Tensor,
    act: &folo_core::Tensor,
    mem: Option<&folo_core::Tensor>,
    tol: f32,
) -> (FlowWorldModel, folo_world::VelocityOutput) {
    let want = model.predict_velocity_with_memory(x, ctx, t, tau, act, mem).unwrap();
    let wpath = dir.join(format!("{stem}.folo"));
    let f16path = dir.join(format!("{stem}_f16.folo"));
    save_world_weights(&wpath, model, meta, None).unwrap();
    export_world_f16(&f16path, model, meta, None).unwrap();
    for (loaded, lm) in [
        load_world_weights(&wpath).unwrap(),
        load_world_weights_from_bytes(write_world_weights_to_bytes(model, meta, None).unwrap()).unwrap(),
    ] {
        assert_eq!(lm, *meta);
        assert_eq!(state_bits(&loaded), state_bits(model));
        let got = loaded.predict_velocity_with_memory(x, ctx, t, tau, act, mem).unwrap();
        assert_eq!(bits(&got.velocity), bits(&want.velocity));
        if let Some(ref wm) = want.memory_out {
            assert_eq!(bits(got.memory_out.as_ref().unwrap()), bits(wm));
        }
    }
    assert!(!folo_nn::io::FoloFile::open(&f16path).unwrap().file_metadata().fused());
    assert!(std::fs::metadata(&f16path).unwrap().len() < std::fs::metadata(&wpath).unwrap().len());
    let (loaded_f16, meta_f16) = load_world_weights(&f16path).unwrap();
    assert_eq!(meta_f16, *meta);
    let f16_out = loaded_f16.predict_velocity_with_memory(x, ctx, t, tau, act, mem).unwrap();
    assert_close(&f16_out.velocity, &want.velocity, tol, tol, "f16 vel");
    if let Some(ref wm) = want.memory_out {
        assert_close(f16_out.memory_out.as_ref().unwrap(), wm, tol, tol, "f16 mem");
    }
    (loaded_f16, want)
}
