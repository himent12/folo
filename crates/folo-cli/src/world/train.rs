//! `folo world train`: train or resume a `FlowWorldModel` with streaming `WorldEvent` output,
//! Ctrl+C cooperative cancellation, and `folo stop` compatibility when `--out` is set.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

use folo_api::{WorldEvent, json};
use folo_data::world::{SequenceAugmentConfig, WorldDataset, infer_flip_action_map};
use folo_nn::io::{FileKind, FoloFile, TaskKind};
use folo_world::{
    FlowObjectiveConfig, SampleConfig, SpatialCodec, WorldActionConfig, WorldModelConfig, WorldTrainConfig,
    WorldTrainer, WorldVae,
};
use serde_json::json;

use crate::bench::{io_err, not_found_err, rt_err, usage_err};
use crate::cli::{WorldCacheArg, WorldTrainArgs, bounds};
use crate::output::{CliError, Out};
use crate::train::{RunClaim, watch_interrupt, watch_stop_file};

use super::vae::load_world_vae_model;
use super::{
    describe_action_space, device_label, format_schedule, invalid_config, normalize_zero, open_world_dataset,
    parse_schedule, parse_size, resolve_world_device, solver_name, world_error, world_weights_error,
};

pub(super) fn train(args: WorldTrainArgs, out: Out) -> Result<(), CliError> {
    validate_train_args(&args)?;

    let resume_cfg = match &args.resume {
        Some(ckpt) => Some(read_resume_config(ckpt)?),
        None => None,
    };
    if let Some(ref saved) = resume_cfg {
        if saved.model.latent_space && args.vae.is_none() {
            return Err(invalid_config(
                "checkpoint is a latent-space world model; pass `--vae <PATH>` with the matching WorldVae",
            )
            .hint(
                "pass `--vae <PATH>` pointing to the same `.folo` WorldVae used to train this checkpoint",
            ));
        }
        if !saved.model.latent_space && args.vae.is_some() {
            return Err(invalid_config(
                "checkpoint is a pixel-space world model; omit `--vae` when resuming it",
            ));
        }
    }
    let want_amp = args.amp || resume_cfg.as_ref().is_some_and(|c| c.amp);
    if want_amp {
        folo_gpu::context::request_tensor_cores();
    }
    let device = resolve_world_device("world train", &args.device)?;
    if want_amp {
        folo_vision::train::amp_support(device).map_err(|e| crate::engine::engine_error("world train", e))?;
    }

    let vae: Option<WorldVae> = match &args.vae {
        Some(vae_path) => Some(load_world_vae_model(vae_path, device)?.0),
        None => None,
    };

    let train_loaded = open_world_dataset(&args.data)?;
    if train_loaded.train.is_empty() {
        return Err(rt_err(
            "invalid_dataset",
            format!("{} has no training episodes", json::path(&args.data)),
        )
        .hint("generate a world dataset with `folo world synth` or add episodes to the `train` split"));
    }
    let val_ds: Option<Arc<dyn WorldDataset>> = if args.no_val {
        None
    } else if let Some(ref val_path) = args.val {
        let val_loaded = open_world_dataset(val_path)?;
        if !val_loaded.val.is_empty() {
            Some(Arc::new(val_loaded.val))
        } else if !val_loaded.train.is_empty() {
            Some(Arc::new(val_loaded.train))
        } else {
            return Err(rt_err(
                "invalid_dataset",
                format!("validation dataset {} has no episodes", json::path(val_path)),
            ));
        }
    } else if !train_loaded.val.is_empty() {
        Some(Arc::new(train_loaded.val.clone()))
    } else {
        None
    };
    let train_ds: Arc<dyn WorldDataset> = Arc::new(train_loaded.train);

    let cfg = build_train_config(&args, resume_cfg, train_ds.as_ref(), vae.as_ref(), device)?;
    cfg.validate().map_err(|e| world_error("world train", e))?;

    // Preflight validation split length against context_len + eval_horizon before training begins
    // so short auto-detected validation episodes do not fail after burning an epoch.
    if let Some(ref vds) = val_ds
        && cfg.eval_every > 0
    {
        let needed = cfg.model.context_len + cfg.eval_horizon;
        let longest = (0..vds.len()).map(|i| vds.episode_len(i)).max().unwrap_or(0);
        if longest < needed {
            return Err(invalid_config(format!(
                "validation split longest episode has {longest} frames, but context ({}) + eval_horizon ({}) requires at least {needed}",
                cfg.model.context_len, cfg.eval_horizon
            ))
            .hint(format!(
                "lower `--eval-horizon` to at most {}, pass `--no-val` / `--eval-every 0`, or generate longer episodes",
                longest.saturating_sub(cfg.model.context_len).max(1)
            )));
        }
    }

    // Reserve/check `--out` before claiming so fresh runs never overwrite an unrelated run's weights.
    let claim = match &args.out {
        Some(dir) => {
            check_out_dir_safety(dir, args.resume.as_deref())?;
            Some(claim_run_dir(dir)?)
        }
        None => None,
    };
    let stop = Arc::new(AtomicBool::new(false));
    watch_interrupt(
        stop.clone(),
        "stopping world training after the current batch (interrupt again to abort)…",
    );
    if let Some(ref dir) = args.out {
        watch_stop_file(dir, stop.clone());
    }

    let mut trainer = match (&args.resume, vae) {
        (Some(ckpt), Some(vae)) => WorldTrainer::resume_latent(ckpt, cfg.clone(), vae, train_ds, val_ds)
            .map_err(|e| world_error("world train", e))?,
        (Some(ckpt), None) => WorldTrainer::resume(ckpt, cfg.clone(), train_ds, val_ds)
            .map_err(|e| world_error("world train", e))?,
        (None, Some(vae)) => WorldTrainer::new_latent(cfg.clone(), vae, train_ds, val_ds)
            .map_err(|e| world_error("world train", e))?,
        (None, None) => {
            WorldTrainer::new(cfg.clone(), train_ds, val_ds).map_err(|e| world_error("world train", e))?
        }
    };

    let mut last_step_emit = Instant::now() - Duration::from_secs(1);
    let total_epochs = cfg.epochs;
    trainer = trainer.with_stop_flag(stop).with_event_callback(move |ev| match ev {
        WorldEvent::Step(s) => {
            let now = Instant::now();
            let is_boundary =
                s.step <= 1 || (s.steps_per_epoch > 0 && s.step.is_multiple_of(s.steps_per_epoch));
            if is_boundary || now.duration_since(last_step_emit) >= Duration::from_millis(100) {
                last_step_emit = now;
                let mut val = serde_json::to_value(s).unwrap_or_else(|_| json!({}));
                if let Some(obj) = val.as_object_mut() {
                    obj.insert("event".into(), json!("step"));
                }
                out.record(&val);
            }
        }
        WorldEvent::Epoch(ep) => {
            let mut val = serde_json::to_value(&ep).unwrap_or_else(|_| json!({}));
            if let Some(obj) = val.as_object_mut() {
                obj.insert("event".into(), json!("epoch"));
            }
            out.record(&val);
            let val_str = match ep.val_psnr_1step {
                Some(p) => {
                    format!("  val_psnr={p:.2}dB  ssim={:.3}  acs={:.2}", ep.val_ssim_1step, ep.acs_acc)
                }
                None => String::new(),
            };
            out.human(format!(
                "epoch {:>4}/{total_epochs}  loss={:.4} (flow={:.4} rew={:.4} done={:.4}){val_str}  {:.2}s",
                ep.epoch,
                ep.train_loss.total,
                ep.train_loss.flow,
                ep.train_loss.reward,
                ep.train_loss.done,
                ep.duration_s,
            ));
        }
        WorldEvent::Log(l) => {
            out.record(&json!({ "event": "log", "level": l.level, "message": l.message }));
            let lvl = match l.level {
                folo_api::LogLevel::Debug => "debug",
                folo_api::LogLevel::Info => "info",
                folo_api::LogLevel::Warn => "warn",
                folo_api::LogLevel::Error => "error",
            };
            out.human(format!("{lvl}: {}", l.message));
        }
        WorldEvent::Status(st) => {
            out.record(&json!({ "event": "status", "status": st.status }));
        }
        WorldEvent::Sample(sample) => {
            let mut val = serde_json::to_value(&sample).unwrap_or_else(|_| json!({}));
            if let Some(obj) = val.as_object_mut() {
                obj.insert("event".into(), json!("sample"));
            }
            out.record(&val);
        }
        WorldEvent::Cloud(_) => {}
    });

    let mode_tag = if cfg.model.latent_space {
        format!(", latent={}ch", cfg.model.latent_channels)
    } else {
        String::new()
    };
    let mem_tag = if cfg.model.memory_channels > 0 {
        format!(", mem={}ch, bptt={}", cfg.model.memory_channels, cfg.bptt_steps)
    } else if cfg.bptt_steps > 1 {
        format!(", bptt={}", cfg.bptt_steps)
    } else {
        String::new()
    };
    out.human(format!(
        "training {} ({}x{}, ctx={}{mode_tag}{mem_tag}, device={}, epochs={}, batch={}, grad_accum={}, lr={})",
        cfg.model.scale.as_str(),
        cfg.model.image_size[0],
        cfg.model.image_size[1],
        cfg.model.context_len,
        device_label(device),
        cfg.epochs,
        cfg.batch_size,
        cfg.grad_accum_steps,
        cfg.lr0,
    ));
    if let Some(ref dir) = args.out {
        out.human(format!("run dir: {}", json::path(dir)));
    }

    let t0 = Instant::now();
    let summary = trainer.train().map_err(|e| world_error("world train", e))?;
    drop(claim);
    let secs = t0.elapsed().as_secs_f64();

    let status = if summary.stopped { "stopped" } else { "completed" };
    let weights_json = args.out.as_ref().map(|dir| {
        let last = dir.join("weights").join("last.folo");
        let best = dir.join("weights").join("best.folo");
        json!({
            "last_path": last.is_file().then(|| json::path(&last)),
            "best_path": best.is_file().then(|| json::path(&best)),
        })
    });
    out.record(&json!({
        "event": "done",
        "status": status,
        "scale": cfg.model.scale.as_str(),
        "image_size": cfg.model.image_size,
        "context_len": cfg.model.context_len,
        "latent_space": cfg.model.latent_space,
        "latent_channels": cfg.model.latent_channels,
        "vae": args.vae.as_deref().map(json::path),
        "memory_channels": cfg.model.memory_channels,
        "bptt_steps": cfg.bptt_steps,
        "self_forcing_prob": cfg.self_forcing_prob,
        "self_forcing_steps": cfg.self_forcing_steps,
        "self_forcing_ramp_epochs": cfg.self_forcing_ramp_epochs,
        "shortcut_weight": cfg.flow.shortcut_consistency_weight,
        "shortcut_dt": cfg.flow.shortcut_dt,
        "shortcut_fraction": cfg.flow.shortcut_batch_fraction,
        "context_noise_std": cfg.context_noise_std,
        "context_noise_prob": cfg.flow.context_noise_prob,
        "terminal_oversample": cfg.terminal_oversample,
        "cache_ram": cfg.cache_ram,
        "flip_augment": cfg.augment.flip_lr > 0.0,
        "device": device_label(device),
        "solver": solver_name(cfg.sample.solver),
        "denoise_steps": cfg.sample.num_steps,
        "schedule": format_schedule(cfg.sample.schedule),
        "cfg": cfg.sample.cfg_scale,
        "cfg_rescale": cfg.sample.cfg_rescale,
        "epochs_completed": summary.epochs_completed,
        "epochs": cfg.epochs,
        "steps_completed": summary.steps_completed,
        "final_train_loss": summary.final_train_loss,
        "best_val_psnr": summary.best_val_psnr,
        "best_epoch": summary.best_epoch,
        "stopped": summary.stopped,
        "out_dir": args.out.as_deref().map(json::path),
        "weights": weights_json,
        "seconds": secs,
    }));
    out.human(format!(
        "world training {status}: {}/{} epochs, {} steps, final flow loss {:.4} in {secs:.2}s",
        summary.epochs_completed, cfg.epochs, summary.steps_completed, summary.final_train_loss.flow
    ));
    Ok(())
}

fn validate_train_args(args: &WorldTrainArgs) -> Result<(), CliError> {
    if !bounds::TRAIN_EPOCHS.contains_u64(u64::from(args.epochs)) {
        return Err(invalid_config(format!("--epochs must be in 1..=10000, got {}", args.epochs)));
    }
    if !bounds::POSITIVE_INT.contains_u64(args.batch as u64) {
        return Err(invalid_config("--batch must be at least 1"));
    }
    if !bounds::POSITIVE_INT.contains_u64(args.grad_accum as u64) {
        return Err(invalid_config("--grad-accum must be at least 1"));
    }
    if !bounds::POSITIVE_INT.contains_u64(args.context as u64) {
        return Err(invalid_config("--context must be at least 1"));
    }
    if !bounds::TRAIN_LR0.contains_f64(args.lr) {
        return Err(invalid_config(format!("--lr must be finite in (0, 10), got {}", args.lr)));
    }
    if !bounds::POSITIVE_INT.contains_u64(args.eval_episodes as u64) {
        return Err(invalid_config("--eval-episodes must be at least 1"));
    }
    if !bounds::POSITIVE_INT.contains_u64(args.eval_horizon as u64) {
        return Err(invalid_config("--eval-horizon must be at least 1"));
    }
    if !bounds::POSITIVE_INT.contains_u64(args.denoise_steps as u64) {
        return Err(invalid_config("--denoise-steps must be at least 1"));
    }
    if !bounds::WORLD_MEMORY_CHANNELS.contains_u64(args.memory_channels as u64) {
        return Err(invalid_config(format!(
            "--memory-channels must be 0, 4, or a multiple of scale groups (8; 4 for tiny) in 4..=512, got {}",
            args.memory_channels
        )));
    }
    if !bounds::POSITIVE_INT.contains_u64(args.bptt_steps as u64) {
        return Err(invalid_config("--bptt-steps must be at least 1"));
    }
    if let Some(p) = args.self_forcing
        && !bounds::UNIT_INTERVAL.contains_f64(f64::from(p))
    {
        return Err(invalid_config(format!("--self-forcing must be finite in 0..=1, got {p}")));
    }
    if !bounds::POSITIVE_INT.contains_u64(args.self_forcing_steps as u64) {
        return Err(invalid_config("--self-forcing-steps must be at least 1"));
    }
    if !bounds::NON_NEGATIVE_FLOAT.contains_f64(f64::from(args.shortcut_weight)) {
        return Err(invalid_config(format!(
            "--shortcut-weight must be finite and >= 0, got {}",
            args.shortcut_weight
        )));
    }
    if !bounds::WORLD_SHORTCUT_DT.contains_f64(f64::from(args.shortcut_dt)) {
        return Err(invalid_config(format!(
            "--shortcut-dt must be finite in (0, 0.5], got {}",
            args.shortcut_dt
        )));
    }
    if !bounds::WORLD_SHORTCUT_FRACTION.contains_f64(f64::from(args.shortcut_fraction)) {
        return Err(invalid_config(format!(
            "--shortcut-fraction must be finite in (0, 1], got {}",
            args.shortcut_fraction
        )));
    }
    if !bounds::NON_NEGATIVE_FLOAT.contains_f64(f64::from(args.context_noise)) {
        return Err(invalid_config(format!(
            "--context-noise must be finite and >= 0, got {}",
            args.context_noise
        )));
    }
    if !bounds::UNIT_INTERVAL.contains_f64(f64::from(args.context_noise_prob)) {
        return Err(invalid_config(format!(
            "--context-noise-prob must be finite in 0..=1, got {}",
            args.context_noise_prob
        )));
    }
    if let Some(n) = args.terminal_oversample
        && !bounds::WORLD_TERMINAL_OVERSAMPLE.contains_u64(n as u64)
    {
        return Err(invalid_config(format!("--terminal-oversample must be in 1..=64, got {n}")));
    }
    let _ = parse_schedule(&args.schedule)?;
    if !bounds::NON_NEGATIVE_FLOAT.contains_f64(f64::from(args.cfg)) {
        return Err(invalid_config(format!("--cfg must be finite and >= 0, got {}", args.cfg)));
    }
    if !bounds::UNIT_INTERVAL.contains_f64(f64::from(args.cfg_rescale)) {
        return Err(invalid_config(format!(
            "--cfg-rescale must be finite in 0..=1, got {}",
            args.cfg_rescale
        )));
    }
    let _ = parse_size(&args.size, 8, 1024, 8)?;
    if let Some(ref dir) = args.out
        && dir.as_os_str().is_empty()
    {
        return Err(usage_err("--out directory path must not be empty"));
    }
    Ok(())
}

fn read_resume_config(ckpt: &Path) -> Result<WorldTrainConfig, CliError> {
    if !ckpt.exists() {
        return Err(not_found_err(
            "world_model_not_found",
            format!("{} does not exist", json::path(ckpt)),
        )
        .hint("pass a checkpoint `.folo` file written by `folo world train --out <DIR>` (weights/last.folo)"));
    }
    let file = FoloFile::open(ckpt).map_err(|e| world_weights_error(ckpt, e.into()))?;
    if file.task() != TaskKind::World {
        return Err(rt_err(
            "invalid_weights",
            format!("{} has folo.task = `{}`, expected `world`", json::path(ckpt), file.task()),
        ));
    }
    let cm = file
        .as_custom_metadata()
        .ok_or_else(|| rt_err("invalid_weights", "checkpoint is missing custom metadata"))?;
    if cm.kind != FileKind::Checkpoint {
        return Err(rt_err(
            "invalid_weights",
            format!("{} is a weights file, not a resumable training checkpoint", json::path(ckpt)),
        )
        .hint("pass `weights/last.folo` from a previous `folo world train --out <DIR>` run"));
    }
    let cp = file
        .checkpoint()
        .ok_or_else(|| rt_err("invalid_weights", "checkpoint is missing checkpoint metadata"))?;
    serde_json::from_value::<WorldTrainConfig>(cp.train.clone())
        .map_err(|e| rt_err("invalid_weights", format!("invalid checkpoint training config: {e}")))
}

fn apply_resume_self_forcing(saved: &mut f32, requested: f32) {
    // Keep legacy `-0.0` bit patterns compatible when both probabilities are numerically zero.
    if !(*saved == 0.0 && requested == 0.0) {
        *saved = normalize_zero(requested);
    }
}

fn build_flip_augment(train_ds: &dyn WorldDataset) -> Result<SequenceAugmentConfig, CliError> {
    let space = train_ds.action_space();
    let map = infer_flip_action_map(space).ok_or_else(|| {
        invalid_config(format!(
            "cannot infer horizontal flip action map for dataset action space ({})",
            describe_action_space(space)
        ))
        .hint("omit `--flip-augment` for action spaces without left/right symmetry")
    })?;
    Ok(SequenceAugmentConfig { hsv: [0.0; 3], flip_lr: 0.5, flip_action_map: Some(map) })
}

fn build_train_config(
    args: &WorldTrainArgs,
    resume_cfg: Option<WorldTrainConfig>,
    train_ds: &dyn WorldDataset,
    vae: Option<&WorldVae>,
    device: folo_core::Device,
) -> Result<WorldTrainConfig, CliError> {
    let is_explicit = |id: &str| args.explicit.iter().any(|k| k == id);
    if let Some(mut saved) = resume_cfg {
        // Apply explicit overrides so runtime flags take effect and conflicting trajectory flags fail cleanly.
        if is_explicit("scale") {
            saved.model.scale = args.scale.to_world_scale();
        }
        if is_explicit("size") {
            saved.model.image_size = parse_size(&args.size, 8, 1024, 8)?;
        }
        if is_explicit("context") {
            saved.model.context_len = args.context;
        }
        if is_explicit("batch") {
            saved.batch_size = args.batch;
        }
        if is_explicit("grad_accum") {
            saved.grad_accum_steps = args.grad_accum;
        }
        if is_explicit("lr") {
            saved.lr0 = args.lr;
        }
        if is_explicit("optimizer") {
            saved.optimizer = args.optimizer.to_optimizer();
        }
        if is_explicit("amp") {
            saved.amp = args.amp;
        }
        if is_explicit("no_ema") {
            saved.use_ema = !args.no_ema;
        }
        if is_explicit("seed") {
            saved.seed = args.seed;
        }
        if is_explicit("epochs") {
            saved.epochs = args.epochs;
        }
        if is_explicit("grad_checkpoint") {
            saved.model.grad_checkpoint = args.grad_checkpoint;
        }
        if is_explicit("memory_channels") {
            saved.model.memory_channels = args.memory_channels;
        }
        if is_explicit("bptt_steps") {
            saved.bptt_steps = args.bptt_steps;
        }
        if is_explicit("self_forcing")
            && let Some(p) = args.self_forcing
        {
            apply_resume_self_forcing(&mut saved.self_forcing_prob, p);
        }
        if is_explicit("self_forcing_steps") {
            saved.self_forcing_steps = args.self_forcing_steps;
        }
        if is_explicit("self_forcing_ramp_epochs") {
            saved.self_forcing_ramp_epochs = args.self_forcing_ramp_epochs;
        }
        if is_explicit("shortcut_weight") {
            saved.flow.shortcut_consistency_weight = normalize_zero(args.shortcut_weight);
        }
        if is_explicit("shortcut_dt") {
            saved.flow.shortcut_dt = args.shortcut_dt;
        }
        if is_explicit("shortcut_fraction") {
            saved.flow.shortcut_batch_fraction = args.shortcut_fraction;
        }
        if is_explicit("context_noise") {
            saved.context_noise_std = normalize_zero(args.context_noise);
        }
        if is_explicit("context_noise_prob") {
            saved.flow.context_noise_prob = normalize_zero(args.context_noise_prob);
        }
        if is_explicit("terminal_oversample")
            && let Some(n) = args.terminal_oversample
        {
            saved.terminal_oversample = n;
        }
        if is_explicit("cache") {
            saved.cache_ram = matches!(args.cache, WorldCacheArg::Ram);
        }
        if is_explicit("flip_augment") {
            let flip = build_flip_augment(train_ds)?;
            saved.augment.flip_lr = flip.flip_lr;
            saved.augment.flip_action_map = flip.flip_action_map;
        }
        if is_explicit("eval_every") {
            saved.eval_every = args.eval_every;
        }
        if is_explicit("eval_episodes") {
            saved.eval_episodes = args.eval_episodes;
        }
        if is_explicit("eval_horizon") {
            saved.eval_horizon = args.eval_horizon;
        }
        if is_explicit("solver") {
            saved.sample.solver = args.solver.to_solver();
        }
        if is_explicit("denoise_steps") {
            saved.sample.num_steps = args.denoise_steps;
        }
        if is_explicit("schedule") {
            saved.sample.schedule = parse_schedule(&args.schedule)?;
        }
        if is_explicit("cfg") {
            saved.sample.cfg_scale = normalize_zero(args.cfg);
        }
        if is_explicit("cfg_rescale") {
            saved.sample.cfg_rescale = normalize_zero(args.cfg_rescale);
        }
        if is_explicit("reward") || is_explicit("done") {
            if args.reward != args.done {
                return Err(invalid_config(
                    "FlowWorldModel uses a shared reward/done head: pass both `--reward` and `--done`, or neither",
                ));
            }
            if args.reward != saved.model.predict_reward_done {
                return Err(invalid_config(format!(
                    "cannot change `--reward`/`--done` ({}) when resuming a checkpoint trained with predict_reward_done={}",
                    args.reward, saved.model.predict_reward_done
                )));
            }
            // Keep the checkpoint's saved `reward_loss_weight` / `done_loss_weight` untouched so
            // repeating `--reward --done` on spec-1 (0.5/0.5) or custom-weighted checkpoints resumes cleanly.
        }
        saved.device = device;
        saved.save_dir = args.out.clone();
        return Ok(saved);
    }

    if args.reward != args.done {
        return Err(invalid_config(
            "FlowWorldModel uses a shared reward/done head: pass both `--reward` and `--done`, or neither",
        ));
    }

    let image_size = parse_size(&args.size, 8, 1024, 8)?;
    let action_cfg = WorldActionConfig::from_action_space(train_ds.action_space())
        .map_err(|e| world_error("world train", e))?;
    let predict_reward_done = args.reward && args.done;
    let mut model_cfg =
        WorldModelConfig::new(args.scale.to_world_scale(), image_size, args.context, action_cfg)
            .with_reward_done(predict_reward_done)
            .with_grad_checkpoint(args.grad_checkpoint)
            .with_memory_channels(args.memory_channels);
    if let Some(v) = vae {
        model_cfg = model_cfg.with_latent_channels(v.latent_channels());
    }

    let default_flow = FlowObjectiveConfig::default();
    let flow = FlowObjectiveConfig {
        context_noise_prob: normalize_zero(args.context_noise_prob),
        reward_loss_weight: if args.reward { default_flow.reward_loss_weight } else { 0.0 },
        done_loss_weight: if args.done { default_flow.done_loss_weight } else { 0.0 },
        shortcut_consistency_weight: normalize_zero(args.shortcut_weight),
        shortcut_dt: args.shortcut_dt,
        shortcut_batch_fraction: args.shortcut_fraction,
        ..default_flow
    };
    let schedule = parse_schedule(&args.schedule)?;
    let sample = SampleConfig::new(args.solver.to_solver(), args.denoise_steps)
        .with_cfg_scale(normalize_zero(args.cfg))
        .with_schedule(schedule)
        .with_cfg_rescale(normalize_zero(args.cfg_rescale));
    let augment =
        if args.flip_augment { build_flip_augment(train_ds)? } else { SequenceAugmentConfig::default() };
    let defaults = WorldTrainConfig::default();

    Ok(WorldTrainConfig {
        model: model_cfg,
        flow,
        sample,
        optimizer: args.optimizer.to_optimizer(),
        epochs: args.epochs,
        batch_size: args.batch,
        lr0: args.lr,
        grad_accum_steps: args.grad_accum,
        bptt_steps: args.bptt_steps,
        use_ema: !args.no_ema,
        amp: args.amp,
        seed: args.seed,
        device,
        eval_every: args.eval_every,
        eval_episodes: args.eval_episodes,
        eval_horizon: args.eval_horizon,
        cache_ram: matches!(args.cache, WorldCacheArg::Ram),
        augment,
        terminal_oversample: args.terminal_oversample.unwrap_or(defaults.terminal_oversample),
        self_forcing_prob: normalize_zero(args.self_forcing.unwrap_or(defaults.self_forcing_prob)),
        self_forcing_ramp_epochs: args.self_forcing_ramp_epochs,
        self_forcing_steps: args.self_forcing_steps,
        context_noise_std: normalize_zero(args.context_noise),
        save_dir: args.out.clone(),
        ..defaults
    })
}

pub(crate) fn check_out_dir_safety(dir: &Path, resume_ckpt: Option<&Path>) -> Result<(), CliError> {
    let exists = dir.exists() || std::fs::symlink_metadata(dir).is_ok();
    if !exists {
        return Ok(());
    }
    if !dir.is_dir() {
        return Err(rt_err("output_exists", format!("{} exists and is not a directory", json::path(dir)))
            .hint("pick a new --out directory"));
    }
    let is_empty = std::fs::read_dir(dir).map(|mut rd| rd.next().is_none()).unwrap_or(false);
    if is_empty {
        return Ok(());
    }
    if let Some(ckpt) = resume_ckpt
        && let (Ok(canon_dir), Ok(canon_ckpt)) = (std::fs::canonicalize(dir), std::fs::canonicalize(ckpt))
        && canon_ckpt.starts_with(&canon_dir)
    {
        return Ok(());
    }
    Err(rt_err(
        "output_exists",
        format!("{} already exists and is not an empty run directory", json::path(dir)),
    )
    .hint(if resume_ckpt.is_some() {
        "pick a new --out directory, or resume a checkpoint inside that run directory"
    } else {
        "pick a new --out directory, or resume with `--resume <DIR>/weights/last.folo`"
    }))
}

pub(crate) fn claim_run_dir(dir: &Path) -> Result<RunClaim, CliError> {
    std::fs::create_dir_all(dir).map_err(|e| io_err(format!("cannot create {}: {e}", json::path(dir))))?;
    match RunClaim::take(dir) {
        Ok(Some(claim)) => Ok(claim),
        Ok(None) => Err(rt_err(
            "run_active",
            format!("another `folo` training process already owns {}", json::path(dir)),
        )
        .hint("pick another --out directory or stop the active run with `folo stop`")),
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
            Err(usage_err(format!("{}/folo-train.json exists and was not written by FOLO", json::path(dir)))
                .hint("pick another --out directory or move that file aside"))
        }
        Err(e) => Err(io_err(format!("cannot lock {}: {e}", json::path(dir)))),
    }
}

#[cfg(test)]
mod tests {
    use clap::Parser;
    use folo_world::{FlowObjectiveConfig, SampleConfig, WorldEvalConfig, WorldTrainConfig};

    use super::{apply_resume_self_forcing, validate_train_args};
    use crate::cli::{Cli, Command, WorldArgs, WorldCommand};

    fn parse_world_train(extra: &[&str]) -> crate::cli::WorldTrainArgs {
        let mut argv = vec!["folo", "world", "train", "--data", "ds"];
        argv.extend_from_slice(extra);
        let cli = Cli::try_parse_from(argv).expect("world train args parse");
        match cli.command {
            Command::World(WorldArgs { command: WorldCommand::Train(args) }) => args,
            other => panic!("unexpected command: {other:?}"),
        }
    }

    #[test]
    fn world_sota_cli_defaults_match_folo_world_configs() {
        let train = parse_world_train(&[]);
        let train_def = WorldTrainConfig::default();
        let flow_def = FlowObjectiveConfig::default();
        let sample_def = SampleConfig::default();

        assert_eq!(train.self_forcing_steps, train_def.self_forcing_steps);
        assert_eq!(train.self_forcing_ramp_epochs, train_def.self_forcing_ramp_epochs);
        assert_eq!(train.shortcut_weight, flow_def.shortcut_consistency_weight);
        assert_eq!(train.shortcut_dt, flow_def.shortcut_dt);
        assert_eq!(train.shortcut_fraction, flow_def.shortcut_batch_fraction);
        assert_eq!(train.context_noise, train_def.context_noise_std);
        assert_eq!(train.context_noise_prob, flow_def.context_noise_prob);
        assert_eq!(train.schedule, "uniform");
        assert_eq!(train.cfg, sample_def.cfg_scale);
        assert_eq!(train.cfg_rescale, sample_def.cfg_rescale);
        validate_train_args(&train).expect("default train args are valid");

        let eval_cli = Cli::try_parse_from(["folo", "world", "eval", "--model", "m.folo", "--env", "arena"])
            .expect("world eval args parse");
        let Command::World(WorldArgs { command: WorldCommand::Eval(ev) }) = eval_cli.command else {
            panic!("expected eval");
        };
        let eval_def = WorldEvalConfig::default();
        assert_eq!(ev.eval_batch_size, eval_def.eval_batch_size);
        assert_eq!(ev.schedule, "uniform");
        assert_eq!(ev.cfg_rescale, sample_def.cfg_rescale);

        let roll_cli =
            Cli::try_parse_from(["folo", "world", "rollout", "--model", "m.folo", "--env", "arena"])
                .expect("world rollout args parse");
        let Command::World(WorldArgs { command: WorldCommand::Rollout(ro) }) = roll_cli.command else {
            panic!("expected rollout");
        };
        assert_eq!(ro.schedule, "uniform");
        assert_eq!(ro.cfg_rescale, sample_def.cfg_rescale);
    }

    #[test]
    fn world_train_parses_aliases_and_rejects_invalid_sota_bounds() {
        let via_aliases = parse_world_train(&[
            "--self-forcing-steps",
            "3",
            "--self-forcing-warmup-epochs",
            "4",
            "--shortcut-weight",
            "0.25",
            "--shortcut-dt",
            "0.5",
            "--shortcut-fraction",
            "0.5",
            "--context-noise-std",
            "0.1",
            "--context-noise-prob",
            "0.4",
            "--schedule",
            "shifted:2.0",
            "--cfg",
            "1.5",
            "--cfg-rescale",
            "0.7",
        ]);
        assert_eq!(via_aliases.self_forcing_steps, 3);
        assert_eq!(via_aliases.self_forcing_ramp_epochs, 4);
        assert_eq!(via_aliases.shortcut_weight, 0.25);
        assert_eq!(via_aliases.shortcut_dt, 0.5);
        assert_eq!(via_aliases.shortcut_fraction, 0.5);
        assert_eq!(via_aliases.context_noise, 0.1);
        assert_eq!(via_aliases.context_noise_prob, 0.4);
        assert_eq!(via_aliases.schedule, "shifted:2.0");
        assert_eq!(via_aliases.cfg, 1.5);
        assert_eq!(via_aliases.cfg_rescale, 0.7);
        validate_train_args(&via_aliases).expect("valid SOTA flags pass");

        let bad_cases: &[&[&str]] = &[
            &["--self-forcing-steps", "0"],
            &["--shortcut-weight=-0.1"],
            &["--shortcut-dt", "0.0"],
            &["--shortcut-dt", "0.51"],
            &["--shortcut-fraction", "0.0"],
            &["--shortcut-fraction", "1.1"],
            &["--context-noise=-0.05"],
            &["--context-noise-prob", "1.5"],
            &["--schedule", "shifted:0"],
            &["--schedule", "bogus"],
            &["--cfg=-0.1"],
            &["--cfg-rescale", "1.2"],
            &["--cfg-rescale=-0.1"],
        ];
        for extra in bad_cases {
            let args = parse_world_train(extra);
            let err = validate_train_args(&args).expect_err(&format!("expected error for {extra:?}"));
            assert_eq!(err.code, "invalid_config", "{extra:?}: {err:?}");
        }
    }

    #[test]
    fn resume_self_forcing_preserves_legacy_negative_zero_bits() {
        let mut neg_zero = -0.0f32;
        apply_resume_self_forcing(&mut neg_zero, -0.0);
        assert_eq!(neg_zero.to_bits(), (-0.0f32).to_bits());
        apply_resume_self_forcing(&mut neg_zero, 0.0);
        assert_eq!(neg_zero.to_bits(), (-0.0f32).to_bits());
        apply_resume_self_forcing(&mut neg_zero, 0.25);
        assert_eq!(neg_zero, 0.25);
        apply_resume_self_forcing(&mut neg_zero, -0.0);
        assert_eq!(neg_zero.to_bits(), 0.0f32.to_bits());
    }
}
