//! `folo omni train`: train or resume a unified `FoloOmniModel` via `OmniTrainer` in `joint`,
//! `vision-only`, or `world-self-supervised` mode, with SOTA objectives (`--sota`), interleaved
//! auxiliary static-image co-training (`--aux-vision`), first-class latent-space training
//! (`--vae`), `--steps` budget, and `--transfer-from` warm-starting.

mod config;

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

use folo_api::{OmniTrainMode, json};
use folo_core::Device;
use folo_core::rng::Rng;
use folo_data::world::{WorldDataset, env_entity_classes};
use folo_data::{Dataset, Format};
use folo_omni::{
    FoloOmniModel, OmniEpochReport, OmniLossValues, OmniModelConfig, OmniTrainer, TransferReport,
    transfer_from_world_or_vision,
};
use folo_world::{SpatialCodec, WorldActionConfig, WorldVae};
use serde_json::json;

use crate::bench::{not_found_err, rt_err};
use crate::cli::OmniTrainArgs;
use crate::output::{CliError, Out};
use crate::train::{RUN_LOCK, RUN_MARKER, watch_interrupt, watch_stop_file};
use crate::world::train::{check_out_dir_safety, claim_run_dir};
use crate::world::vae::load_world_vae_model;
use crate::world::{device_label, invalid_config, open_world_dataset, parse_size, resolve_world_device};

use super::omni_error;
use config::{
    ResumeCheckpointInfo, apply_resume_overrides, build_fresh_train_config, check_val_episode_lengths,
    derive_step_budget_epochs, estimate_world_steps_per_epoch, is_sota_objective, is_sota_v2_objective,
    read_resume_checkpoint, validate_train_args,
};

pub(super) fn train(args: OmniTrainArgs, out: Out) -> Result<(), CliError> {
    validate_train_args(&args)?;

    let resume_info = match &args.resume {
        Some(ckpt) => Some(read_resume_checkpoint(ckpt)?),
        None => None,
    };
    if let Some(ref info) = resume_info {
        if info.meta.model.latent_space && args.vae.is_none() {
            return Err(invalid_config(
                "checkpoint is a latent-space omni model; pass `--vae <PATH>` with the matching WorldVae",
            )
            .hint(
                "pass `--vae <PATH>` pointing to the same `.folo` WorldVae used to train this checkpoint",
            ));
        }
        if !info.meta.model.latent_space && args.vae.is_some() {
            return Err(invalid_config(
                "checkpoint is a pixel-space omni model; omit `--vae` when resuming it",
            ));
        }
        if info.used_aux_vision && args.aux_vision.is_none() {
            return Err(invalid_config(
                "checkpoint was trained with --aux-vision; re-pass --aux-vision <DIR> when resuming",
            )
            .hint("pass `--aux-vision <DIR>` pointing to the same static-image dataset used during initial training"));
        }
        if (!info.used_aux_vision || info.train_cfg.aux_vision_every == 0) && args.aux_vision.is_some() {
            return Err(invalid_config(
                "cannot attach --aux-vision when resuming a checkpoint trained without auxiliary vision co-training",
            ));
        }
    }
    if let Some(ref dir) = args.output {
        check_out_dir_safety(dir, args.resume.as_deref())?;
    }
    let want_amp = args.amp || resume_info.as_ref().is_some_and(|i| i.train_cfg.amp);
    if want_amp || args.tensor_cores {
        folo_gpu::context::request_tensor_cores();
    }
    let device = resolve_world_device("omni train", &args.device)?;
    if want_amp {
        folo_vision::train::amp_support(device).map_err(|e| crate::engine::engine_error("omni train", e))?;
    }

    let mode = match &resume_info {
        Some(info) => {
            if args.explicit.iter().any(|k| k == "mode") && args.mode.to_api_mode() != info.train_cfg.mode {
                return Err(invalid_config(format!(
                    "cannot change `--mode` ({:?}) when resuming a checkpoint trained with mode {:?}",
                    args.mode.to_api_mode(),
                    info.train_cfg.mode,
                )));
            }
            info.train_cfg.mode
        }
        None => args.mode.to_api_mode(),
    };
    if mode == OmniTrainMode::VisionOnly {
        if args.vae.is_some() {
            return Err(invalid_config(
                "`--vae` latent-space training is only supported in `joint` or `world-self-supervised` mode, not `vision-only`",
            ));
        }
        if args.aux_vision.is_some() {
            return Err(invalid_config(
                "`--aux-vision` co-training is only supported in `joint` or `world-self-supervised` mode; pass the dataset via `--dataset` in `vision-only` mode",
            ));
        }
    }

    let t0 = Instant::now();
    let (mut trainer, transfer_report) = match mode {
        OmniTrainMode::Joint | OmniTrainMode::WorldSelfSupervised => {
            build_world_trainer(&args, mode, resume_info, device)?
        }
        OmniTrainMode::VisionOnly => build_vision_trainer(&args, resume_info, device)?,
        OmniTrainMode::Unknown => return Err(invalid_config("unsupported omni training mode")),
    };

    // Claim `--output` only after dataset, checkpoint, transfer, and trainer construction succeed
    // so preflight errors never leave an empty run dir or stale lock/marker files behind.
    let out_dir_existed = args.output.as_ref().is_some_and(|d| d.exists());
    let claim = match &args.output {
        Some(dir) => Some(claim_run_dir(dir)?),
        None => None,
    };
    // Publish any deferred pre-resume best weights (e.g. crash-recovered staging or cross-dir
    // carry-over) NOW that we hold the run-directory lock, even if 0 epochs subsequently run.
    if args.resume.is_some() && args.output.is_some() {
        trainer.materialize_best_weights().map_err(|e| omni_error("omni train", e))?;
    }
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
            "coverage": tr.coverage(),
            "low_coverage_warning": tr.low_coverage_warning,
        }));
        out.human(format!(
            "transferred {} of {} tensors ({:.1}%) from {} (task `{}`)",
            tr.loaded,
            tr.loaded + tr.skipped_names.len(),
            tr.coverage() * 100.0,
            args.transfer_from.as_deref().map(json::path).unwrap_or_default(),
            tr.source_task,
        ));
        if let Some(ref warn) = tr.low_coverage_warning {
            out.human(format!("warning: {warn}"));
        }
    }

    let mcfg = trainer.model().config().clone();
    let tcfg = trainer.config().clone();
    out.human(format!(
        "training {} (mode={}, {}x{}, latent={}, classes={}, ctx={}, device={}, batch={}, lr={})",
        mcfg.scale.as_str(),
        mode.as_str(),
        mcfg.image_size[0],
        mcfg.image_size[1],
        mcfg.latent_space,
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
        Some(max_steps) => run_step_budget(&mut trainer, max_steps, &args.output, &stop, out),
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
        let best_verified =
            (trainer.materialized_best_path().is_some() || run_out.best_valid) && best.is_file();
        json!({
            "last_path": last.is_file().then(|| json::path(&last)),
            "best_path": best_verified.then(|| json::path(&best)),
        })
    });

    let transfer_json = transfer_report.as_ref().map(|tr| {
        json!({
            "source_task": tr.source_task,
            "loaded": tr.loaded,
            "skipped": tr.skipped_names.len(),
            "coverage": tr.coverage(),
            "low_coverage_warning": tr.low_coverage_warning,
        })
    });

    let mut done_rec = json!({
        "event": "done",
        "status": status,
        "mode": mode.as_str(),
        "scale": mcfg.scale.as_str(),
        "image_size": mcfg.image_size,
        "latent_space": mcfg.latent_space,
        "latent_channels": mcfg.latent_channels,
        "latent_downsample": mcfg.latent_downsample,
        "num_classes": mcfg.num_classes,
        "class_names": mcfg.class_names,
        "context_len": mcfg.context_len,
        "memory_channels": mcfg.memory_channels,
        "device": device_label(device),
        "amp": tcfg.amp,
        "tensor_cores": want_amp || args.tensor_cores,
        "sota": is_sota_objective(&tcfg.objective),
        "sota_v2": is_sota_v2_objective(&tcfg.objective),
        "adaptive_task_balance": tcfg.adaptive_task_balance,
        "best_metric": tcfg.best_metric,
        "rare_class_oversample": tcfg.rare_class_oversample,
        "freeze_encoder_epochs": tcfg.freeze_encoder_epochs,
        "encoder_lr_scale": tcfg.encoder_lr_scale,
        "dynamics_lr_scale": tcfg.dynamics_lr_scale,
        "aux_vision": args.aux_vision.as_deref().map(json::path),
        "aux_vision_every": tcfg.aux_vision_every,
        "aux_vision_weight": tcfg.aux_vision_weight,
        "vae": args.vae.as_deref().map(json::path),
        "epochs_completed": run_out.epochs_completed,
        "epochs": tcfg.epochs,
        "steps_completed": run_out.steps_completed,
        "steps_skipped": run_out.steps_skipped,
        "final_train_loss": run_out.final_train_loss,
        "best_val_psnr": run_out.best_val_psnr,
        "best_val_det_loss": run_out.best_val_det_loss,
        "best_val_map50": run_out.best_val_map50,
        "best_epoch": run_out.best_epoch,
        "stopped": run_out.stopped,
        "transfer": transfer_json,
        "output_dir": args.output.as_deref().map(json::path),
        "weights": weights_json,
        "seconds": secs,
    });
    folo_api::json::clean_floats(&mut done_rec);
    out.record(&done_rec);
    let map_summary = run_out.best_val_map50.map_or_else(String::new, |m| format!(", best_val_map50={m:.4}"));
    out.human(format!(
        "omni training {status}: {} epoch(s), {} step(s), final loss {:.4} (flow={:.4} det={:.4}){map_summary} in {secs:.2}s",
        run_out.epochs_completed,
        run_out.steps_completed,
        run_out.final_train_loss.total,
        run_out.final_train_loss.flow,
        run_out.final_train_loss.det,
    ));
    Ok(())
}

struct TrainRunOutcome {
    epochs_completed: u32,
    steps_completed: u64,
    steps_skipped: u64,
    final_train_loss: OmniLossValues,
    best_val_psnr: Option<f32>,
    best_val_det_loss: Option<f32>,
    best_val_map50: Option<f32>,
    best_epoch: Option<u32>,
    best_valid: bool,
    stopped: bool,
}

fn build_world_trainer(
    args: &OmniTrainArgs,
    mode: OmniTrainMode,
    resume_info: Option<ResumeCheckpointInfo>,
    device: Device,
) -> Result<(OmniTrainer, Option<TransferReport>), CliError> {
    let loaded = open_world_dataset(&args.dataset)?;
    if loaded.train.is_empty() {
        return Err(rt_err(
            "invalid_dataset",
            format!("{} has no training episodes", json::path(&args.dataset)),
        )
        .hint("generate a box-annotated dataset with `folo omni synth`"));
    }
    let aux_train_ds: Option<Arc<dyn Dataset>> = match &args.aux_vision {
        Some(aux_path) => {
            let aux_str = aux_path.to_string_lossy();
            let (aux_loaded, _name) = crate::engine::open_dataset(&aux_str, Format::Auto)?;
            if aux_loaded.train.is_empty() {
                return Err(rt_err(
                    "invalid_dataset",
                    format!("--aux-vision {} has no training images", json::path(aux_path)),
                ));
            }
            if aux_loaded.train.class_names().is_empty() {
                return Err(rt_err(
                    "invalid_dataset",
                    format!("--aux-vision {} has zero classes", json::path(aux_path)),
                ));
            }
            Some(Arc::new(aux_loaded.train))
        }
        None => None,
    };
    let val_ds: Option<Arc<dyn WorldDataset>> =
        if args.no_val || args.steps.is_some() || loaded.val.is_empty() {
            None
        } else {
            Some(Arc::new(loaded.val.clone()))
        };
    let train_ds: Arc<dyn WorldDataset> = Arc::new(loaded.train);
    let vae: Option<WorldVae> = match &args.vae {
        Some(vae_path) => Some(load_world_vae_model(vae_path, device)?.0),
        None => None,
    };

    let (mut trainer, transfer) = if let Some(info) = resume_info {
        let cfg = apply_resume_overrides(args, info.train_cfg, &info.meta.model, device)?;
        if let Some(ref vds) = val_ds
            && cfg.val_every > 0
        {
            check_val_episode_lengths(vds.as_ref(), info.meta.model.context_len, cfg.val_horizon)?;
        }
        let ckpt = args.resume.as_deref().expect("checked");
        let trainer = match vae {
            Some(vae) => OmniTrainer::resume_latent_with_config(
                ckpt,
                vae,
                cfg,
                Arc::clone(&train_ds),
                val_ds,
                args.output.clone(),
            )
            .map_err(|e| omni_error("omni train", e))?,
            None => {
                OmniTrainer::resume_with_config(ckpt, cfg, Arc::clone(&train_ds), val_ds, args.output.clone())
                    .map_err(|e| omni_error("omni train", e))?
            }
        };
        (trainer, None)
    } else {
        let step_mult = vae.as_ref().map_or(32u32, |v| (32 * v.spatial_downsample()) as u32);
        let res = match args.size.as_deref() {
            Some(sz) => parse_size(sz, step_mult, 1024, step_mult)?,
            None => {
                let [w, h] = loaded.manifest.resolution;
                if w < step_mult
                    || h < step_mult
                    || !w.is_multiple_of(step_mult)
                    || !h.is_multiple_of(step_mult)
                {
                    return Err(invalid_config(format!(
                        "dataset resolution {w}x{h} is not a multiple of {step_mult} >= {step_mult} required by FoloOmniModel"
                    ))
                    .hint(format!(
                        "pass `--size {step_mult}` (or another multiple of {step_mult}) to resize frames during training"
                    )));
                }
                [w, h]
            }
        };

        let (num_classes, class_names) = if mode == OmniTrainMode::WorldSelfSupervised
            && let Some(ref aux_ds) = aux_train_ds
        {
            let names = aux_ds.class_names().to_vec();
            (names.len(), names)
        } else {
            match train_ds.load_boxes().map_err(|e| crate::world::world_data_error(e, &args.dataset))? {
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
            }
        };

        let action_cfg = WorldActionConfig::from_action_space(train_ds.action_space())
            .map_err(|e| omni_error("omni train", e.into()))?;
        let mut model_cfg = OmniModelConfig::new(
            args.scale.to_omni_scale(),
            [res[0] as usize, res[1] as usize],
            num_classes,
            args.context,
            action_cfg,
        )
        .with_class_names(class_names)
        .with_memory_channels(args.memory_channels)
        .with_reward_done(loaded.manifest.has_rewards || loaded.manifest.has_dones);
        if let Some(ref v) = vae {
            model_cfg = model_cfg.with_latent(v.latent_channels(), v.spatial_downsample());
        }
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
        let model = FoloOmniModel::new(model_cfg, &mut Rng::seed(args.seed))
            .map_err(|e| omni_error("omni train", e))?;
        let transfer = match &args.transfer_from {
            Some(src) => Some(run_transfer(&model, src)?),
            None => None,
        };

        let trainer = match vae {
            Some(vae) => OmniTrainer::new_latent(
                model,
                vae,
                Arc::clone(&train_ds),
                val_ds,
                train_cfg,
                args.output.clone(),
            )
            .map_err(|e| omni_error("omni train", e))?,
            None => {
                OmniTrainer::new_world(model, Arc::clone(&train_ds), val_ds, train_cfg, args.output.clone())
                    .map_err(|e| omni_error("omni train", e))?
            }
        };
        (trainer, transfer)
    };

    if let Some(aux_ds) = aux_train_ds {
        trainer = trainer.with_aux_vision_dataset(aux_ds, None).map_err(|e| omni_error("omni train", e))?;
    }

    Ok((trainer, transfer))
}

fn build_vision_trainer(
    args: &OmniTrainArgs,
    resume_info: Option<ResumeCheckpointInfo>,
    device: Device,
) -> Result<(OmniTrainer, Option<TransferReport>), CliError> {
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

    if let Some(info) = resume_info {
        let cfg = apply_resume_overrides(args, info.train_cfg, &info.meta.model, device)?;
        let ckpt = args.resume.as_deref().expect("checked");
        let trainer = OmniTrainer::resume_vision_with_config(
            ckpt,
            cfg,
            Arc::clone(&train_ds),
            val_ds,
            args.output.clone(),
        )
        .map_err(|e| omni_error("omni train", e))?;
        return Ok((trainer, None));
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
    Ok((trainer, transfer))
}

fn run_transfer(model: &FoloOmniModel, path: &Path) -> Result<TransferReport, CliError> {
    if !path.exists() {
        return Err(not_found_err("model_not_found", format!("{} does not exist", json::path(path)))
            .hint("pass an existing `.folo` weights or checkpoint file for `--transfer-from`"));
    }
    transfer_from_world_or_vision(model, path).map_err(|e| omni_error("omni train", e))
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
        folo_api::json::clean_floats(&mut val);
        out.record(&val);
        let mut val_parts = Vec::new();
        if let Some(p) = ep.val_psnr_1step {
            val_parts.push(format!("val_psnr={p:.2}dB"));
        }
        if let Some(dl) = ep.val_det_loss {
            val_parts.push(format!("val_det={dl:.4}"));
        }
        if let Some(m) = ep.val_map50 {
            val_parts.push(format!("val_map50={m:.4}"));
        }
        let val_s = if val_parts.is_empty() { String::new() } else { format!("  {}", val_parts.join("  ")) };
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
        steps_skipped: summary.steps_skipped,
        final_train_loss: summary.final_train_loss,
        best_val_psnr: summary.best_val_psnr,
        best_val_det_loss: summary.best_val_det_loss,
        best_val_map50: summary.best_val_map50,
        best_epoch: summary.best_epoch,
        best_valid: false,
        stopped: summary.stopped,
    })
}

fn run_step_budget(
    trainer: &mut OmniTrainer,
    max_steps: u64,
    output_dir: &Option<std::path::PathBuf>,
    stop: &Arc<AtomicBool>,
    out: Out,
) -> Result<TrainRunOutcome, CliError> {
    let use_ema = trainer.config().use_ema;
    let mut on_step = |step_in_run: u64, total_step: u64, applied: bool, loss: &OmniLossValues| {
        emit_step(step_in_run, max_steps, total_step, !applied, loss, out);
    };
    let outcome = trainer
        .run_steps(max_steps, Some(stop.as_ref()), Some(&mut on_step))
        .map_err(|e| omni_error("omni train", e))?;

    let mut wrote_best = false;
    let mut best_valid = trainer.materialized_best_path().is_some();
    if outcome.steps_taken > 0
        && let Some(dir) = output_dir
    {
        let wdir = dir.join("weights");
        std::fs::create_dir_all(&wdir)
            .map_err(|e| crate::bench::io_err(format!("cannot create {}: {e}", json::path(&wdir))))?;
        let materialized = trainer.materialize_best_weights().map_err(|e| omni_error("omni train", e))?;
        let best_path = wdir.join("best.folo");
        if materialized.is_some() {
            best_valid = true;
        } else {
            // Preserve a valid pre-existing fallback `best.folo` written by an earlier `--steps`
            // run (when no scored epoch best exists), while replacing absent or corrupt files.
            let preserve_step_fallback = trainer.best_epoch().is_none()
                && best_path.is_file()
                && folo_omni::load_omni_weights(&best_path)
                    .is_ok_and(|(_, m)| m.model.same_architecture(trainer.model().config()));
            if preserve_step_fallback {
                best_valid = true;
            } else {
                trainer.save_weights(&best_path, use_ema).map_err(|e| omni_error("omni train", e))?;
                wrote_best = true;
                best_valid = true;
            }
        }
        trainer
            .save_checkpoint(wdir.join("last.folo"), u64::from(outcome.epochs_completed))
            .map_err(|e| omni_error("omni train", e))?;
    }

    Ok(TrainRunOutcome {
        epochs_completed: outcome.epochs_completed,
        steps_completed: outcome.steps_completed,
        steps_skipped: outcome.steps_skipped,
        final_train_loss: outcome.final_train_loss,
        best_val_psnr: None,
        best_val_det_loss: None,
        best_val_map50: None,
        best_epoch: wrote_best.then_some(outcome.epochs_completed),
        best_valid,
        stopped: outcome.stopped,
    })
}

fn emit_step(
    step_in_run: u64,
    target_steps: u64,
    total_step: u64,
    skipped: bool,
    loss: &OmniLossValues,
    out: Out,
) {
    let mut rec = json!({
        "event": "step",
        "step": step_in_run,
        "target_steps": target_steps,
        "total_step": total_step,
        "skipped": skipped,
        "loss": loss,
    });
    folo_api::json::clean_floats(&mut rec);
    out.record(&rec);
    let skip_tag = if skipped { " [skipped]" } else { "" };
    out.human(format!(
        "  step {:>4}/{target_steps}  loss={:.4} (flow={:.4} det={:.4} fdet={:.4}){skip_tag}",
        step_in_run, loss.total, loss.flow, loss.det, loss.future_det,
    ));
}
