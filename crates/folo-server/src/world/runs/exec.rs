//! World trainer execution, trainer event handling, and validation rollout filmstrip generation.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::Ordering;

use folo_api::{LogLevel, Optimizer, RunStatus, WorldBestEpoch, WorldEvent, WorldRunSamples, WorldSample};
use folo_data::world::{
    Action, ActionSpace, LoadedWorldDataset, ResizeMode, SequenceAugmentConfig,
    WorldDataset as DataWorldDataset, infer_flip_action_map, psnr, resize_frame, world_ram_cache_bytes,
};
use folo_nn::Module;
use folo_world::{
    FlowObjectiveConfig, LatentFlowWorldModel, RolloutEngine, SampleConfig, SpatialCodec, WorldActionConfig,
    WorldModel, WorldModelConfig, WorldOptimizerChoice, WorldScale, WorldTrainConfig as EngineTrainConfig,
    WorldTrainer, load_world_vae, load_world_weights_from_bytes,
};

use crate::engine;
use crate::error::{Error, Result};
use crate::index::write_atomic;
use crate::runs::append_line;

use super::super::{
    err_invalid_config, parse_solver, render_filmstrip_png, validate_latent_size, world_error,
};
use super::{MetricRecord, WorldRunEntry, WorldRuns, now};

impl WorldRuns {
    pub(super) fn execute_run(
        &self,
        entry: &Arc<WorldRunEntry>,
        loaded: Arc<LoadedWorldDataset>,
        vae_path: Option<PathBuf>,
    ) {
        let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.train_inner(entry, loaded, vae_path)
        }));
        let mut st = entry.state.lock().unwrap_or_else(|p| p.into_inner());
        st.claimed = false;
        match ran {
            Ok(Ok(stopped)) => {
                let status = if stopped { RunStatus::Stopped } else { RunStatus::Completed };
                entry.finish(&mut st, status, None, None);
            }
            Ok(Err(err)) => {
                let msg = err.body.message.clone();
                let code = Some(err.body.code.clone());
                entry.finish(&mut st, RunStatus::Failed, Some(msg.clone()), code);
                drop(st);
                entry.log(LogLevel::Error, msg);
            }
            Err(_) => {
                let msg = "world trainer panicked (a bug)".to_string();
                entry.finish(&mut st, RunStatus::Failed, Some(msg.clone()), Some("internal".into()));
                drop(st);
                entry.log(LogLevel::Error, msg);
            }
        }
    }

    fn train_inner(
        &self,
        entry: &Arc<WorldRunEntry>,
        loaded: Arc<LoadedWorldDataset>,
        vae_path: Option<PathBuf>,
    ) -> Result<bool> {
        let cfg = {
            let mut st = entry.state.lock().unwrap_or_else(|p| p.into_inner());
            if entry.stop.load(Ordering::Acquire) {
                return Ok(true);
            }
            st.file.run.status = RunStatus::Running;
            st.file.run.started = Some(now());
            st.file.run.queue_position = None;
            entry.persist(&st);
            entry.broadcast(&WorldEvent::Status(WorldRunEntry::status_event(&st.file.run)));
            st.file.run.config.clone()
        };

        let device = engine::resolve(&cfg.device)?;
        if cfg.amp {
            folo_vision::train::amp_available(device).map_err(engine::engine_error)?;
        }
        let scale = if self.tiny_scale.load(Ordering::Acquire) {
            WorldScale::TinyTest
        } else {
            WorldScale::from_arch(cfg.arch).map_err(world_error)?
        };
        let solver = parse_solver(cfg.solver)?;
        let action_cfg =
            WorldActionConfig::from_action_space(&loaded.manifest.action_space).map_err(world_error)?;
        let ctx_len = cfg.context_frames as usize;
        let target_size = cfg.resolved_size();
        let mut model_cfg = WorldModelConfig::new(scale, target_size, ctx_len, action_cfg)
            .with_reward_done(cfg.predict_reward || cfg.predict_done)
            .with_memory_channels(cfg.memory_channels as usize);
        let sample_cfg = SampleConfig::new(solver, cfg.denoise_steps as usize);

        let augment = if cfg.flip_augment {
            let map = infer_flip_action_map(&loaded.manifest.action_space).ok_or_else(|| {
                err_invalid_config(
                    "flip_augment: horizontal flip augmentation could not be inferred for this dataset's action space",
                )
            })?;
            SequenceAugmentConfig { hsv: [0.0; 3], flip_lr: 0.5, flip_action_map: Some(map) }
        } else {
            SequenceAugmentConfig::default()
        };

        let run_vae = entry.dir.join("weights").join("vae.folo");
        let effective_vae_path = if std::fs::symlink_metadata(&run_vae).is_ok_and(|m| m.file_type().is_file())
        {
            Some(run_vae)
        } else if let Some(vp) = vae_path {
            Some(vp)
        } else if let Some(ref vae_id) = cfg.vae_id {
            Some(self.resolve_vae(vae_id)?.0)
        } else {
            None
        };

        let loaded_vae = if let Some(ref vp) = effective_vae_path {
            let (vae, vae_meta) = load_world_vae(vp).map_err(world_error)?;
            validate_latent_size(target_size, &vae_meta.vae)?;
            model_cfg = model_cfg.with_latent_channels(vae.latent_channels());
            Some((vae, vae_meta))
        } else {
            None
        };

        let train_ds: Arc<dyn DataWorldDataset> = Arc::new(loaded.train.clone());
        if cfg.cache_ram && loaded_vae.is_none() {
            let mb = world_ram_cache_bytes(&loaded.train, target_size) as f64 / (1024.0 * 1024.0);
            entry.log(
                LogLevel::Info,
                format!(
                    "caching {} training episode(s) in RAM ({}x{}, {:.1} MiB)",
                    loaded.train.len(),
                    target_size[0],
                    target_size[1],
                    mb
                ),
            );
        }

        let max_val_len = (0..loaded.val.len()).map(|i| loaded.val.episode_len(i)).max().unwrap_or(0);
        let val_horizon = (cfg.rollout_horizon as usize).min(max_val_len.saturating_sub(ctx_len));
        let val_split_arc: Option<Arc<folo_data::world::WorldSplitDataset>> =
            (val_horizon >= 1 && !loaded.val.is_empty()).then(|| Arc::new(loaded.val.clone()));
        let val_ds: Option<Arc<dyn DataWorldDataset>> =
            val_split_arc.clone().map(|v| v as Arc<dyn DataWorldDataset>);

        let optimizer = match cfg.optimizer {
            Optimizer::Musgd => WorldOptimizerChoice::MuSgd,
            _ => WorldOptimizerChoice::AdamW,
        };
        let eval_every =
            if val_ds.is_some() { if cfg.epochs <= 10 { 1 } else { (cfg.epochs / 10).max(1) } } else { 0 };
        let mut engine_cfg = EngineTrainConfig {
            model: model_cfg,
            flow: FlowObjectiveConfig::default(),
            sample: sample_cfg,
            optimizer,
            epochs: cfg.epochs,
            batch_size: cfg.batch as usize,
            bptt_steps: cfg.bptt_steps as usize,
            lr0: cfg.lr0 as f64,
            amp: cfg.amp,
            seed: cfg.seed,
            device,
            eval_every,
            eval_episodes: loaded.val.len().clamp(1, 2),
            eval_horizon: val_horizon.max(1),
            loader_workers: 0,
            cache_ram: cfg.cache_ram,
            augment,
            save_dir: Some(entry.dir.clone()),
            ..EngineTrainConfig::default()
        };
        if let Some(sf) = cfg.self_forcing_prob {
            engine_cfg.self_forcing_prob = sf;
        }
        if let Some(ov) = cfg.terminal_oversample {
            engine_cfg.terminal_oversample = ov as usize;
        }

        let extras = {
            let mut parts = Vec::new();
            if let Some((_, ref vmeta)) = loaded_vae {
                parts.push(format!("latent=d{}c{}", vmeta.vae.downsample, vmeta.vae.latent_channels));
            }
            if cfg.memory_channels > 0 {
                parts.push(format!("mem={}", cfg.memory_channels));
            }
            if cfg.bptt_steps > 1 {
                parts.push(format!("bptt={}", cfg.bptt_steps));
            }
            if cfg.flip_augment {
                parts.push("flip_augment".to_string());
            }
            if parts.is_empty() { String::new() } else { format!(", {}", parts.join(", ")) }
        };
        entry.log(
            LogLevel::Info,
            format!(
                "starting world training: {} ({}, {} epochs, batch {}, {}x{}{extras}, {})",
                cfg.name,
                scale.as_str(),
                cfg.epochs,
                cfg.batch,
                target_size[0],
                target_size[1],
                device
            ),
        );

        let entry_cb = entry.clone();
        let val_for_samples = val_split_arc.clone();
        let vae_for_samples = effective_vae_path.clone();
        let total_epochs = cfg.epochs;
        let run_seed = cfg.seed;
        let trainer = match loaded_vae {
            Some((vae, _)) => WorldTrainer::new_latent(engine_cfg, vae, train_ds, val_ds),
            None => WorldTrainer::new(engine_cfg, train_ds, val_ds),
        }
        .map_err(world_error)?
        .with_stop_flag(entry.stop.clone())
        .with_event_callback(move |ev| {
            handle_trainer_event(
                &entry_cb,
                ev,
                val_for_samples.as_deref(),
                vae_for_samples.as_deref(),
                sample_cfg,
                val_horizon,
                total_epochs,
                run_seed,
                device,
            );
        });

        let mut trainer = trainer;
        let summary = trainer.train().map_err(world_error)?;
        if !device.is_cpu() {
            engine::release_gpu_memory(device);
        }
        entry.log(
            LogLevel::Info,
            if summary.stopped {
                format!("stopped after {} epoch(s)", summary.epochs_completed)
            } else {
                format!(
                    "completed {} epoch(s) ({} steps, final loss {:.4})",
                    summary.epochs_completed, summary.steps_completed, summary.final_train_loss.total
                )
            },
        );
        Ok(summary.stopped)
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_trainer_event(
    entry: &Arc<WorldRunEntry>,
    ev: WorldEvent,
    val_ds: Option<&folo_data::world::WorldSplitDataset>,
    vae_path: Option<&Path>,
    sample_cfg: SampleConfig,
    val_horizon: usize,
    total_epochs: u32,
    run_seed: u64,
    device: folo_core::Device,
) {
    let mut epoch_for_sample: Option<u32> = None;
    {
        let mut st = entry.state.lock().unwrap_or_else(|p| p.into_inner());
        match &ev {
            WorldEvent::Step(s) => {
                let r = &mut st.file.run;
                r.epoch = s.epoch;
                r.step = s.step;
                if s.steps_per_epoch > 0 {
                    r.steps_per_epoch = s.steps_per_epoch;
                }
                r.eta_s = Some(s.eta_s);
                st.steps.push(*s);
                if let Ok(line) = serde_json::to_string(&MetricRecord::Step(*s)) {
                    append_line(&entry.dir.join("metrics.jsonl"), &line);
                }
            }
            WorldEvent::Epoch(e) => {
                let r = &mut st.file.run;
                r.epoch = e.epoch;
                let better = match (r.best, e.val_psnr_1step) {
                    (None, _) => true,
                    (Some(b), Some(p)) => b.val_psnr_1step.is_none_or(|bp| p > bp),
                    (Some(_), None) => false,
                };
                if better {
                    r.best = Some(WorldBestEpoch {
                        epoch: e.epoch,
                        val_psnr_1step: e.val_psnr_1step,
                        val_ssim_1step: e.val_ssim_1step,
                        acs_acc: e.acs_acc,
                    });
                }
                st.epochs.push(e.clone());
                if let Ok(line) = serde_json::to_string(&MetricRecord::Epoch(e.clone())) {
                    append_line(&entry.dir.join("metrics.jsonl"), &line);
                }
                entry.persist(&st);
                if val_ds.is_some() && (e.val_psnr_1step.is_some() || e.epoch == total_epochs) {
                    epoch_for_sample = Some(e.epoch);
                }
            }
            _ => {}
        }
    }
    entry.broadcast(&ev);

    if let Some(ep) = epoch_for_sample
        && let Some(vds) = val_ds
        && let Err(err) =
            generate_epoch_sample(entry, vds, vae_path, ep, sample_cfg, val_horizon, run_seed, device)
    {
        tracing::warn!("generating world sample for {} epoch {ep}: {err}", entry.id);
    }
}

#[allow(clippy::too_many_arguments)]
fn generate_epoch_sample(
    entry: &Arc<WorldRunEntry>,
    val_ds: &folo_data::world::WorldSplitDataset,
    vae_path: Option<&Path>,
    epoch: u32,
    sample_cfg: SampleConfig,
    val_horizon: usize,
    run_seed: u64,
    device: folo_core::Device,
) -> Result<()> {
    let wdir = entry.dir.join("weights");
    // Prefer `last.folo` so epoch E's sample filmstrip reflects epoch E's weights rather than an earlier `best.folo`.
    let weights_path = if wdir.join("last.folo").is_file() {
        wdir.join("last.folo")
    } else if wdir.join("best.folo").is_file() {
        wdir.join("best.folo")
    } else {
        return Ok(());
    };
    let bytes = std::fs::read(&weights_path)
        .map_err(|e| Error::io(format!("reading {}: {e}", weights_path.display())))?;
    let (mut model, meta) = load_world_weights_from_bytes(bytes).map_err(world_error)?;
    let seed = run_seed ^ epoch as u64;

    if meta.model.latent_space {
        let local_vae = wdir.join("vae.folo");
        let vp = if std::fs::symlink_metadata(&local_vae).is_ok_and(|m| m.file_type().is_file()) {
            local_vae.as_path()
        } else {
            vae_path.ok_or_else(|| {
                Error::internal(format!("latent run {} missing vae_path for epoch sample", entry.id))
            })?
        };
        let (mut vae, _) = load_world_vae(vp).map_err(world_error)?;
        if vae.weight_dtype() != model.weight_dtype() {
            vae.to_dtype(model.weight_dtype()).map_err(engine::nn_error)?;
        }
        if !device.is_cpu() {
            model.to_device(device).map_err(engine::nn_error)?;
            vae.to_device(device).map_err(engine::nn_error)?;
        }
        let latent = LatentFlowWorldModel::new(model, vae).map_err(world_error)?;
        let mut rollout = RolloutEngine::new(latent, sample_cfg, seed).map_err(world_error)?;
        write_epoch_sample(entry, val_ds, epoch, val_horizon, seed, &mut rollout)
    } else {
        if !device.is_cpu() {
            model.to_device(device).map_err(engine::nn_error)?;
        }
        let mut rollout = RolloutEngine::new(model, sample_cfg, seed).map_err(world_error)?;
        write_epoch_sample(entry, val_ds, epoch, val_horizon, seed, &mut rollout)
    }
}

fn write_epoch_sample<W: WorldModel>(
    entry: &Arc<WorldRunEntry>,
    val_ds: &folo_data::world::WorldSplitDataset,
    epoch: u32,
    val_horizon: usize,
    seed: u64,
    engine: &mut RolloutEngine<W>,
) -> Result<()> {
    let ctx_len = engine.model().config().context_len;
    let target_size = engine.model().config().image_size;
    let horizon = val_horizon.clamp(1, 4);

    let Some(ep_idx) = (0..val_ds.len()).find(|&i| val_ds.episode_len(i) >= ctx_len + horizon) else {
        return Ok(());
    };
    let mut ctx_frames = Vec::with_capacity(ctx_len);
    for k in 0..ctx_len {
        let img = val_ds.get_frame(ep_idx, k).map_err(|e| Error::internal(e.to_string()))?;
        ctx_frames.push(fit_img(img, target_size));
    }
    let trans = val_ds.get_transitions(ep_idx).map_err(|e| Error::internal(e.to_string()))?;
    let space = val_ds.action_space();
    let mut ctx_actions = Vec::with_capacity(ctx_len.saturating_sub(1));
    for t_idx in 0..ctx_len.saturating_sub(1) {
        let act = match space {
            ActionSpace::Discrete { .. } => Action::Discrete(trans.actions_discrete[t_idx]),
            ActionSpace::Continuous { dim, .. } => {
                Action::Continuous(trans.actions_continuous[t_idx * dim..(t_idx + 1) * dim].to_vec())
            }
        };
        ctx_actions.push(act);
    }

    engine.reset_frames_with_actions(&ctx_frames, &ctx_actions, Some(seed)).map_err(world_error)?;

    let mut gt_frames = Vec::with_capacity(horizon);
    let mut pred_frames = Vec::with_capacity(horizon);
    let mut psnr_per_step = Vec::with_capacity(horizon);
    for step_i in 0..horizon {
        let t_idx = ctx_len - 1 + step_i;
        let act = match space {
            ActionSpace::Discrete { .. } => Action::Discrete(trans.actions_discrete[t_idx]),
            ActionSpace::Continuous { dim, .. } => {
                Action::Continuous(trans.actions_continuous[t_idx * dim..(t_idx + 1) * dim].to_vec())
            }
        };
        let gt = fit_img(
            val_ds.get_frame(ep_idx, ctx_len + step_i).map_err(|e| Error::internal(e.to_string()))?,
            target_size,
        );
        let out = engine.step(&act).map_err(world_error)?;
        let pred = out.frame_image().map_err(world_error)?;
        let p = psnr(&pred, &gt).ok().filter(|v| v.is_finite()).map(|v| v as f32);
        psnr_per_step.push(p);
        gt_frames.push(gt);
        pred_frames.push(pred);
    }

    let png = render_filmstrip_png(&gt_frames, &pred_frames)?;
    let sample_id = format!("ep{epoch}_s0");
    let samples_dir = entry.dir.join("samples");
    write_atomic(&samples_dir.join(format!("{sample_id}.png")), &png)
        .map_err(|e| Error::io(format!("writing sample png: {e}")))?;

    let sample = WorldSample {
        epoch,
        sample_id: sample_id.clone(),
        episode_id: val_ds.episode_id(ep_idx).to_string(),
        start_frame: ctx_len as u32,
        horizon: horizon as u32,
        psnr_per_step,
        filmstrip_url: format!("/api/world/runs/{}/samples/{sample_id}.png", entry.id),
    };
    let manifest = WorldRunSamples { epoch, samples: vec![sample.clone()] };
    let json_bytes = serde_json::to_vec_pretty(&manifest)
        .map_err(|e| Error::internal(format!("serializing world samples: {e}")))?;
    write_atomic(&samples_dir.join(format!("epoch_{epoch:03}.json")), &json_bytes)
        .map_err(|e| Error::io(format!("writing sample manifest: {e}")))?;
    entry.broadcast(&WorldEvent::Sample(sample));
    Ok(())
}

fn fit_img(img: folo_data::Image, size: [u32; 2]) -> folo_data::Image {
    if [img.width, img.height] == size { img } else { resize_frame(&img, size, ResizeMode::default()) }
}
