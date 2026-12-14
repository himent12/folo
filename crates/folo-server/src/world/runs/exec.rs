//! World trainer execution, trainer event handling, and validation rollout filmstrip generation.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::Ordering;

use folo_api::{LogLevel, Optimizer, RunStatus, WorldEvent, WorldSample};
use folo_data::world::{
    Action, ActionSpace, LoadedWorldDataset, ResizeMode, SequenceAugmentConfig,
    WorldDataset as DataWorldDataset, infer_flip_action_map, psnr, resize_frame, world_ram_cache_bytes,
};
use folo_nn::Module;
use folo_world::{
    FlowObjectiveConfig, RolloutEngine, SampleConfig, SpatialCodec, WorldActionConfig, WorldModel,
    WorldModelConfig, WorldOptimizerChoice, WorldScale, WorldTrainConfig as EngineTrainConfig, WorldTrainer,
    load_world_vae, load_world_weights_from_bytes,
};

use crate::engine;
use crate::error::{Error, Result};

use super::super::models::{is_regular_file, load_latent_world_model};
use super::super::{
    err_invalid_config, parse_solver, render_filmstrip_png, validate_latent_size, world_error,
};
use super::{WorldRunEntry, WorldRuns, now};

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
                entry.finish(
                    &mut st,
                    if stopped { RunStatus::Stopped } else { RunStatus::Completed },
                    None,
                    None,
                );
            }
            Ok(Err(err)) => {
                let (msg, code) = (err.body.message.clone(), Some(err.body.code.clone()));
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
            SequenceAugmentConfig {
                flip_lr: 0.5,
                flip_action_map: Some(map),
                ..SequenceAugmentConfig::default()
            }
        } else {
            SequenceAugmentConfig::default()
        };

        let run_vae = entry.dir.join("weights").join("vae.folo");
        let effective_vae_path = if is_regular_file(&run_vae) {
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
        let extras = if parts.is_empty() { String::new() } else { format!(", {}", parts.join(", ")) };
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

        let (entry_cb, val_for_samples, vae_for_samples) =
            (entry.clone(), val_split_arc.clone(), effective_vae_path.clone());
        let (total_epochs, run_seed) = (cfg.epochs, cfg.seed);
        let mut trainer = match loaded_vae {
            Some((vae, _)) => WorldTrainer::new_latent(engine_cfg, vae, train_ds, val_ds),
            None => WorldTrainer::new(engine_cfg, train_ds, val_ds),
        }
        .map_err(world_error)?
        .with_stop_flag(entry.stop.clone())
        .with_event_callback(move |ev| match ev {
            WorldEvent::Step(s) => entry_cb.record_step(s),
            WorldEvent::Epoch(e) => {
                let make_sample =
                    val_for_samples.is_some() && (e.val_psnr_1step.is_some() || e.epoch == total_epochs);
                let ep = e.epoch;
                entry_cb.record_epoch(e);
                if make_sample
                    && let Some(vds) = val_for_samples.as_deref()
                    && let Err(err) = generate_epoch_sample(
                        &entry_cb,
                        vds,
                        vae_for_samples.as_deref(),
                        ep,
                        sample_cfg,
                        val_horizon,
                        run_seed,
                        device,
                    )
                {
                    tracing::warn!("generating world sample for {} epoch {ep}: {err}", entry_cb.id);
                }
            }
            other => entry_cb.broadcast(&other),
        });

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
        let vp = if is_regular_file(&local_vae) {
            local_vae.as_path()
        } else {
            vae_path.ok_or_else(|| {
                Error::internal(format!("latent run {} missing vae_path for epoch sample", entry.id))
            })?
        };
        let latent = load_latent_world_model(model, vp, device)?;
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
    let fit = |img: folo_data::Image| {
        if [img.width, img.height] == target_size {
            img
        } else {
            resize_frame(&img, target_size, ResizeMode::default())
        }
    };
    let mut ctx_frames = Vec::with_capacity(ctx_len);
    for k in 0..ctx_len {
        ctx_frames.push(fit(val_ds.get_frame(ep_idx, k).map_err(|e| Error::internal(e.to_string()))?));
    }
    let trans = val_ds.get_transitions(ep_idx).map_err(|e| Error::internal(e.to_string()))?;
    let space = val_ds.action_space();
    let action_at = |t_idx: usize| match space {
        ActionSpace::Discrete { .. } => Action::Discrete(trans.actions_discrete[t_idx]),
        ActionSpace::Continuous { dim, .. } => {
            Action::Continuous(trans.actions_continuous[t_idx * dim..(t_idx + 1) * dim].to_vec())
        }
    };
    let ctx_actions: Vec<Action> = (0..ctx_len.saturating_sub(1)).map(action_at).collect();
    engine.reset_frames_with_actions(&ctx_frames, &ctx_actions, Some(seed)).map_err(world_error)?;

    let (mut gt_frames, mut pred_frames, mut psnr_per_step) =
        (Vec::with_capacity(horizon), Vec::with_capacity(horizon), Vec::with_capacity(horizon));
    for step_i in 0..horizon {
        let gt =
            fit(val_ds.get_frame(ep_idx, ctx_len + step_i).map_err(|e| Error::internal(e.to_string()))?);
        let pred = engine
            .step(&action_at(ctx_len - 1 + step_i))
            .map_err(world_error)?
            .frame_image()
            .map_err(world_error)?;
        psnr_per_step.push(psnr(&pred, &gt).ok().filter(|v| v.is_finite()).map(|v| v as f32));
        gt_frames.push(gt);
        pred_frames.push(pred);
    }

    let png = render_filmstrip_png(&gt_frames, &pred_frames)?;
    let sample = WorldSample {
        epoch,
        sample_id: format!("ep{epoch}_s0"),
        episode_id: val_ds.episode_id(ep_idx).to_string(),
        start_frame: ctx_len as u32,
        horizon: horizon as u32,
        psnr_per_step,
        filmstrip_url: String::new(),
    };
    entry.record_sample(sample, &png)
}
