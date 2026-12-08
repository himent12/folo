//! `folo omni train`: train or resume a unified `FoloOmniModel` via `OmniTrainer` in `joint`,
//! `vision-only`, or `world-self-supervised` mode, with optional `--steps` budget and
//! `--transfer-from` warm-starting.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use folo_api::{OmniTrainMode, json};
use folo_core::Device;
use folo_core::rng::Rng;
use folo_data::world::{
    FrameNormalize, SequenceLoader, SequenceLoaderConfig, StartPadding, WindowSampling, WorldDataset,
    env_entity_classes,
};
use folo_data::{CacheMode, DataLoader, Dataset, Format, LoaderConfig};
use folo_omni::{
    FoloOmniModel, OmniEpochReport, OmniLossValues, OmniModelConfig, OmniTrainConfig, OmniTrainer,
    OmniWeightsMeta, TransferReport, inspect_omni_checkpoint, transfer_from_world_or_vision,
};
use folo_world::WorldActionConfig;
use serde_json::json;

use crate::bench::{not_found_err, rt_err, usage_err};
use crate::cli::{OmniTrainArgs, bounds};
use crate::output::{CliError, Out};
use crate::train::{RUN_LOCK, RUN_MARKER, watch_interrupt, watch_stop_file};
use crate::world::train::{check_out_dir_safety, claim_run_dir};
use crate::world::{device_label, invalid_config, open_world_dataset, parse_size, resolve_world_device};

use super::{omni_error, omni_weights_error};

const DEFAULT_EPOCHS: u32 = 50;

pub(super) fn train(args: OmniTrainArgs, out: Out) -> Result<(), CliError> {
    validate_train_args(&args)?;

    let resume_pair = match &args.resume {
        Some(ckpt) => Some(read_resume_checkpoint(ckpt)?),
        None => None,
    };
    if let Some(ref dir) = args.output {
        check_out_dir_safety(dir, args.resume.as_deref())?;
    }
    let want_amp = args.amp || resume_pair.as_ref().is_some_and(|(_, c)| c.amp);
    if want_amp {
        folo_gpu::context::request_tensor_cores();
    }
    let device = resolve_world_device("omni train", &args.device)?;
    if want_amp {
        folo_vision::train::amp_support(device).map_err(|e| crate::engine::engine_error("omni train", e))?;
    }

    let mode = match &resume_pair {
        Some((_, saved)) => {
            if args.explicit.iter().any(|k| k == "mode") && args.mode.to_api_mode() != saved.mode {
                return Err(invalid_config(format!(
                    "cannot change `--mode` ({:?}) when resuming a checkpoint trained with mode {:?}",
                    args.mode.to_api_mode(),
                    saved.mode,
                )));
            }
            saved.mode
        }
        None => args.mode.to_api_mode(),
    };

    let t0 = Instant::now();
    let (mut trainer, transfer_report, step_source) = match mode {
        OmniTrainMode::Joint | OmniTrainMode::WorldSelfSupervised => {
            build_world_trainer(&args, mode, resume_pair, device)?
        }
        OmniTrainMode::VisionOnly => build_vision_trainer(&args, resume_pair, device)?,
        OmniTrainMode::Unknown => return Err(invalid_config("unsupported omni training mode")),
    };

    // Claim `--output` only after dataset, checkpoint, transfer, and trainer construction succeed
    // so preflight errors never leave an empty run dir or stale lock/marker files behind.
    let out_dir_existed = args.output.as_ref().is_some_and(|d| d.exists());
    let claim = match &args.output {
        Some(dir) => Some(claim_run_dir(dir)?),
        None => None,
    };
    let stop = Arc::new(AtomicBool::new(false));
    watch_interrupt(
        stop.clone(),
        "stopping omni training after the current batch (interrupt again to abort)…",
    );
    if let Some(ref dir) = args.output {
        watch_stop_file(dir, stop.clone());
    }

    if let Some(ref tr) = transfer_report {
        out.record(&json!({
            "event": "transfer",
            "path": args.transfer_from.as_deref().map(json::path),
            "source_task": tr.source_task,
            "loaded": tr.loaded,
            "skipped": tr.skipped_names.len(),
        }));
        out.human(format!(
            "transferred {} of {} tensors from {} (task `{}`)",
            tr.loaded,
            tr.loaded + tr.skipped_names.len(),
            args.transfer_from.as_deref().map(json::path).unwrap_or_default(),
            tr.source_task,
        ));
    }

    let mcfg = trainer.model().config().clone();
    let tcfg = trainer.config().clone();
    out.human(format!(
        "training {} (mode={}, {}x{}, classes={}, ctx={}, device={}, batch={}, lr={})",
        mcfg.scale.as_str(),
        mode.as_str(),
        mcfg.image_size[0],
        mcfg.image_size[1],
        mcfg.num_classes,
        mcfg.context_len,
        device_label(device),
        tcfg.batch_size,
        tcfg.lr0,
    ));
    if let Some(ref dir) = args.output {
        out.human(format!("run dir: {}", json::path(dir)));
    }

    let run_res = match args.steps {
        Some(max_steps) => run_step_budget(&mut trainer, step_source, max_steps, &args.output, &stop, out),
        None => run_epochs(&mut trainer, tcfg.epochs, &stop, out),
    };
    drop(claim);
    if run_res.is_err()
        && let Some(ref dir) = args.output
        && args.resume.is_none()
        && !dir.join("weights").join("last.folo").exists()
    {
        let _ = std::fs::remove_file(dir.join(RUN_MARKER));
        let _ = std::fs::remove_file(dir.join(RUN_LOCK));
        let _ = std::fs::remove_dir(dir.join("weights"));
        if !out_dir_existed {
            let _ = std::fs::remove_dir(dir);
        }
    }
    let run_out = run_res?;
    let secs = t0.elapsed().as_secs_f64();

    let status = if run_out.stopped { "stopped" } else { "completed" };
    let weights_json = args.output.as_ref().map(|dir| {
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
        "mode": mode.as_str(),
        "scale": mcfg.scale.as_str(),
        "image_size": mcfg.image_size,
        "num_classes": mcfg.num_classes,
        "class_names": mcfg.class_names,
        "context_len": mcfg.context_len,
        "memory_channels": mcfg.memory_channels,
        "device": device_label(device),
        "amp": tcfg.amp,
        "epochs_completed": run_out.epochs_completed,
        "epochs": tcfg.epochs,
        "steps_completed": run_out.steps_completed,
        "final_train_loss": run_out.final_train_loss,
        "best_val_psnr": run_out.best_val_psnr,
        "best_val_det_loss": run_out.best_val_det_loss,
        "best_epoch": run_out.best_epoch,
        "stopped": run_out.stopped,
        "transfer": transfer_report.as_ref().map(|tr| json!({
            "source_task": tr.source_task,
            "loaded": tr.loaded,
            "skipped": tr.skipped_names.len(),
        })),
        "output_dir": args.output.as_deref().map(json::path),
        "weights": weights_json,
        "seconds": secs,
    }));
    out.human(format!(
        "omni training {status}: {} epoch(s), {} step(s), final loss {:.4} (flow={:.4} det={:.4}) in {secs:.2}s",
        run_out.epochs_completed,
        run_out.steps_completed,
        run_out.final_train_loss.total,
        run_out.final_train_loss.flow,
        run_out.final_train_loss.det,
    ));
    Ok(())
}

enum StepDataSource {
    World(Arc<dyn WorldDataset>),
    Vision(Arc<dyn Dataset>),
}

struct TrainRunOutcome {
    epochs_completed: u32,
    steps_completed: u64,
    final_train_loss: OmniLossValues,
    best_val_psnr: Option<f32>,
    best_val_det_loss: Option<f32>,
    best_epoch: Option<u32>,
    stopped: bool,
}

fn validate_train_args(args: &OmniTrainArgs) -> Result<(), CliError> {
    if args.dataset.as_os_str().is_empty() {
        return Err(usage_err("--dataset path must not be empty"));
    }
    if let Some(ref out_dir) = args.output
        && out_dir.as_os_str().is_empty()
    {
        return Err(usage_err("--output path must not be empty"));
    }
    if let Some(ep) = args.epochs
        && !bounds::TRAIN_EPOCHS.contains_u64(u64::from(ep))
    {
        return Err(invalid_config(format!("--epochs must be in 1..=10000, got {ep}")));
    }
    if let Some(st) = args.steps
        && !bounds::POSITIVE_INT.contains_u64(st)
    {
        return Err(invalid_config("--steps must be at least 1"));
    }
    if !bounds::POSITIVE_INT.contains_u64(args.batch as u64) {
        return Err(invalid_config("--batch must be at least 1"));
    }
    if !bounds::TRAIN_LR0.contains_f64(args.lr) {
        return Err(invalid_config(format!("--lr must be finite in (0, 10), got {}", args.lr)));
    }
    if !bounds::OMNI_CONTEXT_LEN.contains_u64(args.context as u64) {
        return Err(invalid_config(format!("--context must be in 1..=64, got {}", args.context)));
    }
    if !bounds::WORLD_MEMORY_CHANNELS.contains_u64(args.memory_channels as u64) {
        return Err(invalid_config(format!(
            "--memory-channels must be 0 or in 4..=512, got {}",
            args.memory_channels
        )));
    }
    if let Some(ref sz) = args.size {
        let _ = parse_size(sz, 32, 1024, 32)?;
    }
    Ok(())
}

fn read_resume_checkpoint(path: &Path) -> Result<(OmniWeightsMeta, OmniTrainConfig), CliError> {
    if !path.exists() {
        return Err(not_found_err("model_not_found", format!("{} does not exist", json::path(path)))
            .hint("pass a `.folo` omni checkpoint (`weights/last.folo`) written by `folo omni train`"));
    }
    inspect_omni_checkpoint(path).map_err(|e| omni_weights_error(path, e))
}

fn build_world_trainer(
    args: &OmniTrainArgs,
    mode: OmniTrainMode,
    resume_pair: Option<(OmniWeightsMeta, OmniTrainConfig)>,
    device: Device,
) -> Result<(OmniTrainer, Option<TransferReport>, StepDataSource), CliError> {
    let loaded = open_world_dataset(&args.dataset)?;
    if loaded.train.is_empty() {
        return Err(rt_err(
            "invalid_dataset",
            format!("{} has no training episodes", json::path(&args.dataset)),
        )
        .hint("generate a box-annotated dataset with `folo omni synth`"));
    }
    let val_ds: Option<Arc<dyn WorldDataset>> =
        if args.no_val || args.steps.is_some() || loaded.val.is_empty() {
            None
        } else {
            Some(Arc::new(loaded.val.clone()))
        };
    let train_ds: Arc<dyn WorldDataset> = Arc::new(loaded.train);

    if let Some((ckpt_meta, saved_cfg)) = resume_pair {
        let cfg = apply_resume_overrides(args, saved_cfg, &ckpt_meta.model, device)?;
        if let Some(ref vds) = val_ds
            && cfg.val_every > 0
        {
            check_val_episode_lengths(vds.as_ref(), ckpt_meta.model.context_len, cfg.val_horizon)?;
        }
        let ckpt = args.resume.as_deref().expect("checked");
        let trainer =
            OmniTrainer::resume_with_config(ckpt, cfg, Arc::clone(&train_ds), val_ds, args.output.clone())
                .map_err(|e| omni_error("omni train", e))?;
        return Ok((trainer, None, StepDataSource::World(train_ds)));
    }

    let res = match args.size.as_deref() {
        Some(sz) => parse_size(sz, 32, 1024, 32)?,
        None => {
            let [w, h] = loaded.manifest.resolution;
            if w < 32 || h < 32 || !w.is_multiple_of(32) || !h.is_multiple_of(32) {
                return Err(invalid_config(format!(
                    "dataset resolution {w}x{h} is not a multiple of 32 >= 32 required by FoloOmniModel"
                ))
                .hint("pass `--size 64` (or another multiple of 32) to resize frames during training"));
            }
            [w, h]
        }
    };

    let (num_classes, class_names) = match train_ds
        .load_boxes()
        .map_err(|e| crate::world::world_data_error(e, &args.dataset))?
    {
        Some(sidecar) => {
            if sidecar.classes.is_empty() {
                return Err(rt_err("invalid_dataset", "world box sidecar has zero classes"));
            }
            (sidecar.classes.len(), sidecar.classes)
        }
        None if mode == OmniTrainMode::Joint => {
            return Err(rt_err(
                "invalid_dataset",
                format!(
                    "{} has no bounding-box sidecar (`train_boxes.json`) required for `--mode joint`",
                    json::path(&args.dataset)
                ),
            )
            .hint(
                "generate a box-annotated dataset with `folo omni synth`, or train with `--mode world-self-supervised`",
            ));
        }
        None => {
            if let Some(env_name) = loaded.manifest.environment.as_deref()
                && let Some(classes) = env_entity_classes(env_name)
            {
                let names: Vec<String> = classes.iter().map(|s| (*s).to_string()).collect();
                (names.len(), names)
            } else {
                (1, vec!["object".to_string()])
            }
        }
    };

    let action_cfg = WorldActionConfig::from_action_space(train_ds.action_space())
        .map_err(|e| omni_error("omni train", e.into()))?;
    let model_cfg = OmniModelConfig::new(
        args.scale.to_omni_scale(),
        [res[0] as usize, res[1] as usize],
        num_classes,
        args.context,
        action_cfg,
    )
    .with_class_names(class_names)
    .with_memory_channels(args.memory_channels)
    .with_reward_done(loaded.manifest.has_rewards || loaded.manifest.has_dones);
    model_cfg.validate().map_err(|e| omni_error("omni train", e))?;

    let mut train_cfg = build_fresh_train_config(args, mode, device);
    if args.epochs.is_none()
        && let Some(max_steps) = args.steps
    {
        let steps_per_epoch =
            estimate_world_steps_per_epoch(Arc::clone(&train_ds), &model_cfg, &train_cfg, &args.dataset)?;
        train_cfg.epochs = derive_step_budget_epochs(max_steps, steps_per_epoch);
    }
    if let Some(ref vds) = val_ds
        && train_cfg.val_every > 0
    {
        check_val_episode_lengths(vds.as_ref(), model_cfg.context_len, train_cfg.val_horizon)?;
    }
    let model =
        FoloOmniModel::new(model_cfg, &mut Rng::seed(args.seed)).map_err(|e| omni_error("omni train", e))?;
    let transfer = match &args.transfer_from {
        Some(src) => Some(run_transfer(&model, src)?),
        None => None,
    };

    let trainer =
        OmniTrainer::new_world(model, Arc::clone(&train_ds), val_ds, train_cfg, args.output.clone())
            .map_err(|e| omni_error("omni train", e))?;
    Ok((trainer, transfer, StepDataSource::World(train_ds)))
}

fn build_vision_trainer(
    args: &OmniTrainArgs,
    resume_pair: Option<(OmniWeightsMeta, OmniTrainConfig)>,
    device: Device,
) -> Result<(OmniTrainer, Option<TransferReport>, StepDataSource), CliError> {
    let ds_str = args.dataset.to_string_lossy();
    let (loaded, _name) = crate::engine::open_dataset(&ds_str, Format::Auto)?;
    if loaded.train.is_empty() {
        return Err(rt_err(
            "invalid_dataset",
            format!("{} has no training images", json::path(&args.dataset)),
        ));
    }
    let val_ds: Option<Arc<dyn Dataset>> = if args.no_val || args.steps.is_some() || loaded.val.is_empty() {
        None
    } else {
        Some(Arc::new(loaded.val))
    };
    let train_ds: Arc<dyn Dataset> = Arc::new(loaded.train);

    if let Some((ckpt_meta, saved_cfg)) = resume_pair {
        let cfg = apply_resume_overrides(args, saved_cfg, &ckpt_meta.model, device)?;
        let ckpt = args.resume.as_deref().expect("checked");
        let trainer = OmniTrainer::resume_vision_with_config(
            ckpt,
            cfg,
            Arc::clone(&train_ds),
            val_ds,
            args.output.clone(),
        )
        .map_err(|e| omni_error("omni train", e))?;
        return Ok((trainer, None, StepDataSource::Vision(train_ds)));
    }

    let res = match args.size.as_deref() {
        Some(sz) => parse_size(sz, 32, 1024, 32)?,
        None => [64, 64],
    };
    if res[0] != res[1] {
        return Err(invalid_config(format!(
            "`--mode vision-only` requires a square `--size`, got {}x{}",
            res[0], res[1]
        ))
        .hint("pass a square multiple of 32 such as `--size 64` or `--size 128`"));
    }
    let class_names = train_ds.class_names().to_vec();
    if class_names.is_empty() {
        return Err(rt_err("invalid_dataset", "vision dataset has zero classes"));
    }
    let model_cfg = OmniModelConfig::new(
        args.scale.to_omni_scale(),
        [res[0] as usize, res[1] as usize],
        class_names.len(),
        args.context,
        WorldActionConfig::Discrete { num_actions: 1 },
    )
    .with_class_names(class_names)
    .with_memory_channels(args.memory_channels);
    model_cfg.validate().map_err(|e| omni_error("omni train", e))?;

    let model =
        FoloOmniModel::new(model_cfg, &mut Rng::seed(args.seed)).map_err(|e| omni_error("omni train", e))?;
    let transfer = match &args.transfer_from {
        Some(src) => Some(run_transfer(&model, src)?),
        None => None,
    };

    let mut train_cfg = build_fresh_train_config(args, OmniTrainMode::VisionOnly, device);
    if args.epochs.is_none()
        && let Some(max_steps) = args.steps
    {
        let batches_per_epoch = train_ds.len().div_ceil(train_cfg.batch_size).max(1);
        let steps_per_epoch = batches_per_epoch.div_ceil(train_cfg.grad_accum_steps).max(1) as u64;
        train_cfg.epochs = derive_step_budget_epochs(max_steps, steps_per_epoch);
    }
    let trainer =
        OmniTrainer::new_vision(model, Arc::clone(&train_ds), val_ds, train_cfg, args.output.clone())
            .map_err(|e| omni_error("omni train", e))?;
    Ok((trainer, transfer, StepDataSource::Vision(train_ds)))
}

fn run_transfer(model: &FoloOmniModel, path: &Path) -> Result<TransferReport, CliError> {
    if !path.exists() {
        return Err(not_found_err("model_not_found", format!("{} does not exist", json::path(path)))
            .hint("pass an existing `.folo` weights or checkpoint file for `--transfer-from`"));
    }
    transfer_from_world_or_vision(model, path).map_err(|e| omni_error("omni train", e))
}

fn check_val_episode_lengths(
    val_ds: &dyn WorldDataset,
    context_len: usize,
    val_horizon: usize,
) -> Result<(), CliError> {
    let needed = context_len.saturating_add(val_horizon);
    let longest = (0..val_ds.len()).map(|i| val_ds.episode_len(i)).max().unwrap_or(0);
    if longest < needed {
        return Err(invalid_config(format!(
            "validation split longest episode has {longest} frames, but context ({context_len}) + val_horizon ({val_horizon}) requires at least {needed}"
        ))
        .hint("pass `--no-val` or `--val-every 0`, lower `--context`, or generate longer episodes"));
    }
    Ok(())
}

fn derive_step_budget_epochs(max_steps: u64, steps_per_epoch: u64) -> u32 {
    max_steps.div_ceil(steps_per_epoch.max(1)).clamp(1, u64::from(u32::MAX)) as u32
}

fn estimate_world_steps_per_epoch(
    train_ds: Arc<dyn WorldDataset>,
    mcfg: &OmniModelConfig,
    tcfg: &OmniTrainConfig,
    dataset_path: &Path,
) -> Result<u64, CliError> {
    let effective_oversample =
        if mcfg.predict_reward_done && train_ds.has_dones() { tcfg.terminal_oversample } else { 1 };
    let prefix_offset =
        if tcfg.bptt_steps == 1 && tcfg.self_forcing_prob > 0.0 { tcfg.self_forcing_steps } else { 0 };
    let loader_context_len = mcfg.context_len.checked_add(prefix_offset).ok_or_else(|| {
        invalid_config(format!(
            "context_len ({}) + self_forcing_steps ({prefix_offset}) overflows usize",
            mcfg.context_len
        ))
    })?;
    let loader = SequenceLoader::new(
        train_ds,
        SequenceLoaderConfig {
            batch_size: tcfg.batch_size,
            context_len: loader_context_len,
            rollout_len: tcfg.bptt_steps,
            frame_stride: 1,
            size: [mcfg.image_size[0] as u32, mcfg.image_size[1] as u32],
            start_padding: StartPadding::RepeatFirst,
            sampling: WindowSampling::AllWindows,
            augment: None,
            u8_frames: false,
            normalize: FrameNormalize::NegOneToOne,
            workers: 0,
            shuffle: true,
            drop_last: false,
            seed: tcfg.seed,
            terminal_oversample: effective_oversample,
            load_boxes: false,
            cache: CacheMode::None,
            ..SequenceLoaderConfig::default()
        },
    )
    .map_err(|e| crate::world::world_data_error(e, dataset_path))?;
    Ok(loader.batches_per_epoch().div_ceil(tcfg.grad_accum_steps).max(1) as u64)
}

fn build_fresh_train_config(args: &OmniTrainArgs, mode: OmniTrainMode, device: Device) -> OmniTrainConfig {
    let epochs = args.epochs.unwrap_or(if args.steps.is_some() { 1 } else { DEFAULT_EPOCHS });
    let val_every = if args.no_val || args.steps.is_some() { 0 } else { args.val_every };
    OmniTrainConfig {
        mode,
        epochs,
        batch_size: args.batch,
        lr0: args.lr,
        use_ema: !args.no_ema,
        amp: args.amp,
        val_every,
        seed: args.seed,
        device,
        ..OmniTrainConfig::default()
    }
}

fn apply_resume_overrides(
    args: &OmniTrainArgs,
    mut saved: OmniTrainConfig,
    saved_model: &OmniModelConfig,
    device: Device,
) -> Result<OmniTrainConfig, CliError> {
    let is_explicit = |id: &str| args.explicit.iter().any(|k| k == id);
    if is_explicit("scale") && args.scale.to_omni_scale() != saved_model.scale {
        return Err(invalid_config(format!(
            "cannot change `--scale` ({}) when resuming a `{}` checkpoint",
            args.scale.to_omni_scale().as_str(),
            saved_model.scale.as_str(),
        )));
    }
    if is_explicit("size")
        && let Some(ref sz) = args.size
    {
        let parsed = parse_size(sz, 32, 1024, 32)?;
        if [parsed[0] as usize, parsed[1] as usize] != saved_model.image_size {
            return Err(invalid_config(format!(
                "cannot change `--size` ({}x{}) when resuming a {}x{} checkpoint",
                parsed[0], parsed[1], saved_model.image_size[0], saved_model.image_size[1]
            )));
        }
    }
    if is_explicit("context") && args.context != saved_model.context_len {
        return Err(invalid_config(format!(
            "cannot change `--context` ({}) when resuming a checkpoint with context_len={}",
            args.context, saved_model.context_len
        )));
    }
    if is_explicit("memory_channels") && args.memory_channels != saved_model.memory_channels {
        return Err(invalid_config(format!(
            "cannot change `--memory-channels` ({}) when resuming a checkpoint with memory_channels={}",
            args.memory_channels, saved_model.memory_channels
        )));
    }
    if let Some(ep) = args.epochs {
        saved.epochs = ep;
    }
    if is_explicit("batch") {
        saved.batch_size = args.batch;
    }
    if is_explicit("lr") {
        saved.lr0 = args.lr;
    }
    if is_explicit("no_ema") {
        saved.use_ema = !args.no_ema;
    }
    if is_explicit("amp") {
        saved.amp = args.amp;
    }
    if is_explicit("seed") {
        saved.seed = args.seed;
    }
    if is_explicit("no_val") && args.no_val {
        saved.val_every = 0;
    } else if is_explicit("val_every") {
        saved.val_every = args.val_every;
    }
    saved.device = device;
    Ok(saved)
}

fn run_epochs(
    trainer: &mut OmniTrainer,
    total_epochs: u32,
    stop: &Arc<AtomicBool>,
    out: Out,
) -> Result<TrainRunOutcome, CliError> {
    let mut on_epoch = |ep: &OmniEpochReport| {
        let mut val = serde_json::to_value(ep).unwrap_or_else(|_| json!({}));
        if let Some(obj) = val.as_object_mut() {
            obj.insert("event".into(), json!("epoch"));
        }
        out.record(&val);
        let val_s = match (ep.val_psnr_1step, ep.val_det_loss) {
            (Some(p), _) => format!("  val_psnr={p:.2}dB"),
            (_, Some(dl)) => format!("  val_det={dl:.4}"),
            _ => String::new(),
        };
        out.human(format!(
            "epoch {:>4}/{total_epochs}  step={}  loss={:.4} (flow={:.4} det={:.4}){val_s}  {:.2}s",
            ep.epoch,
            ep.steps_completed,
            ep.train_loss.total,
            ep.train_loss.flow,
            ep.train_loss.det,
            ep.duration_s,
        ));
    };
    let summary =
        trainer.run(Some(Arc::clone(stop)), Some(&mut on_epoch)).map_err(|e| omni_error("omni train", e))?;
    Ok(TrainRunOutcome {
        epochs_completed: summary.epochs_completed,
        steps_completed: summary.steps_completed,
        final_train_loss: summary.final_train_loss,
        best_val_psnr: summary.best_val_psnr,
        best_val_det_loss: summary.best_val_det_loss,
        best_epoch: summary.best_epoch,
        stopped: summary.stopped,
    })
}

fn run_step_budget(
    trainer: &mut OmniTrainer,
    source: StepDataSource,
    max_steps: u64,
    output_dir: &Option<std::path::PathBuf>,
    stop: &Arc<AtomicBool>,
    out: Out,
) -> Result<TrainRunOutcome, CliError> {
    let mcfg = trainer.model().config().clone();
    let tcfg = trainer.config().clone();
    let start_epochs = trainer.epochs_completed();
    let mut completed_full_epochs = 0u32;
    let mut steps_taken = 0u64;
    let mut final_loss = OmniLossValues::default();
    let mut stopped = false;
    let mut epoch_cursor = start_epochs;
    let cache = if tcfg.cache_ram { CacheMode::Ram } else { CacheMode::None };

    match source {
        StepDataSource::World(train_ds) => {
            let effective_oversample =
                if mcfg.predict_reward_done && train_ds.has_dones() { tcfg.terminal_oversample } else { 1 };
            let augment = (tcfg.augment.hsv.iter().any(|&g| g > 0.0) || tcfg.augment.flip_lr > 0.0)
                .then(|| tcfg.augment.clone());
            let loader = SequenceLoader::new(
                train_ds,
                SequenceLoaderConfig {
                    batch_size: tcfg.batch_size,
                    context_len: mcfg.context_len,
                    rollout_len: tcfg.bptt_steps,
                    frame_stride: 1,
                    size: [mcfg.image_size[0] as u32, mcfg.image_size[1] as u32],
                    start_padding: StartPadding::RepeatFirst,
                    sampling: WindowSampling::AllWindows,
                    augment,
                    u8_frames: false,
                    normalize: FrameNormalize::NegOneToOne,
                    workers: tcfg.loader_workers,
                    shuffle: true,
                    drop_last: false,
                    seed: tcfg.seed,
                    terminal_oversample: effective_oversample,
                    load_boxes: tcfg.mode == OmniTrainMode::Joint,
                    cache,
                    ..SequenceLoaderConfig::default()
                },
            )
            .map_err(|e| crate::world::world_data_error(e, Path::new("")))?;

            let expected_batches = loader.batches_per_epoch();
            while steps_taken < max_steps {
                let mut batches_in_epoch = 0usize;
                for batch_res in loader.epoch(epoch_cursor) {
                    if stop.load(Ordering::Acquire) {
                        stopped = true;
                        break;
                    }
                    let batch = batch_res.map_err(|e| crate::world::world_data_error(e, Path::new("")))?;
                    if batch.is_empty() {
                        continue;
                    }
                    let loss = trainer.step_world_batch(&batch).map_err(|e| omni_error("omni train", e))?;
                    batches_in_epoch += 1;
                    steps_taken += 1;
                    final_loss = loss;
                    emit_step(steps_taken, max_steps, trainer.step_count(), &loss, out);
                    if steps_taken >= max_steps {
                        break;
                    }
                }
                if !stopped && expected_batches > 0 && batches_in_epoch >= expected_batches {
                    completed_full_epochs = completed_full_epochs.saturating_add(1);
                    epoch_cursor = epoch_cursor.saturating_add(1);
                }
                if stopped || batches_in_epoch == 0 {
                    break;
                }
            }
        }
        StepDataSource::Vision(train_ds) => {
            let loader = DataLoader::new(
                train_ds,
                LoaderConfig {
                    batch_size: tcfg.batch_size,
                    imgsz: mcfg.image_size[0] as u32,
                    workers: tcfg.loader_workers,
                    shuffle: true,
                    drop_last: false,
                    seed: tcfg.seed,
                    augment: tcfg.vision_augment,
                    epochs: tcfg.epochs,
                    u8_images: false,
                    cache,
                    ..LoaderConfig::default()
                },
            )
            .map_err(|e| crate::world::world_data_error(e, Path::new("")))?;

            let expected_batches = loader.batches_per_epoch();
            while steps_taken < max_steps {
                let mut batches_in_epoch = 0usize;
                for batch_res in loader.epoch(epoch_cursor) {
                    if stop.load(Ordering::Acquire) {
                        stopped = true;
                        break;
                    }
                    let batch = batch_res.map_err(|e| crate::world::world_data_error(e, Path::new("")))?;
                    if batch.is_empty() {
                        continue;
                    }
                    let loss = trainer.step_vision_batch(&batch).map_err(|e| omni_error("omni train", e))?;
                    batches_in_epoch += 1;
                    steps_taken += 1;
                    final_loss = loss;
                    emit_step(steps_taken, max_steps, trainer.step_count(), &loss, out);
                    if steps_taken >= max_steps {
                        break;
                    }
                }
                if !stopped && expected_batches > 0 && batches_in_epoch >= expected_batches {
                    completed_full_epochs = completed_full_epochs.saturating_add(1);
                    epoch_cursor = epoch_cursor.saturating_add(1);
                }
                if stopped || batches_in_epoch == 0 {
                    break;
                }
            }
        }
    }

    let epochs_saved = start_epochs.saturating_add(completed_full_epochs);
    let mut wrote_best = false;
    if steps_taken > 0
        && let Some(dir) = output_dir
    {
        let wdir = dir.join("weights");
        std::fs::create_dir_all(&wdir)
            .map_err(|e| crate::bench::io_err(format!("cannot create {}: {e}", json::path(&wdir))))?;
        let best_path = wdir.join("best.folo");
        if !best_path.exists() {
            trainer.save_weights(&best_path, tcfg.use_ema).map_err(|e| omni_error("omni train", e))?;
            wrote_best = true;
        }
        trainer
            .save_checkpoint(wdir.join("last.folo"), u64::from(epochs_saved))
            .map_err(|e| omni_error("omni train", e))?;
    }

    Ok(TrainRunOutcome {
        epochs_completed: epochs_saved,
        steps_completed: trainer.step_count(),
        final_train_loss: final_loss,
        best_val_psnr: None,
        best_val_det_loss: None,
        best_epoch: wrote_best.then_some(epochs_saved),
        stopped,
    })
}

fn emit_step(step_in_run: u64, target_steps: u64, total_step: u64, loss: &OmniLossValues, out: Out) {
    out.record(&json!({
        "event": "step",
        "step": step_in_run,
        "target_steps": target_steps,
        "total_step": total_step,
        "loss": loss,
    }));
    out.human(format!(
        "  step {:>4}/{target_steps}  loss={:.4} (flow={:.4} det={:.4} fdet={:.4})",
        step_in_run, loss.total, loss.flow, loss.det, loss.future_det,
    ));
}
