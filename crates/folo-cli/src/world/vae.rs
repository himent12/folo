//! `folo world vae`: train, export, and inspect convolutional `WorldVae` spatial codecs (`world-vae`).

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use folo_api::json;
use folo_core::Device;
use folo_data::world::WorldDataset;
use folo_nn::Module;
use folo_nn::io::{FileKind, FileMetadata, FloatDType, FoloFile, rename_over, write_export_any};
use folo_world::{
    WORLD_VAE_TASK, WorldError, WorldVae, WorldVaeConfig, WorldVaeMeta, WorldVaeTrainConfig, WorldVaeTrainer,
    inspect_world_vae_meta, load_world_vae, world_vae_task_kind,
};
use serde_json::json;

use crate::bench::{io_err, not_found_err, rt_err, usage_err};
use crate::cli::{
    WorldCacheArg, WorldExportDtypeArg, WorldVaeCommand, WorldVaeExportArgs, WorldVaeInspectArgs,
    WorldVaeTrainArgs, bounds,
};
use crate::output::{CliError, Out};
use crate::output_file::OutputFile;

use super::train::{check_out_dir_safety, claim_run_dir};
use super::{
    check_bound_f64, check_bound_u64, check_non_empty_path, check_pos, count_model_params, device_label,
    ensure_parent_dir, format_bytes, invalid_config, open_world_dataset, parse_size, require_non_empty_train,
    resolve_world_device, run_weights_json, watch_run_stop, world_error, world_file_error,
};

pub(super) fn run(cmd: WorldVaeCommand, out: Out) -> Result<(), CliError> {
    match cmd {
        WorldVaeCommand::Train(a) => train(a, out),
        WorldVaeCommand::Export(a) => export(a, out),
        WorldVaeCommand::Inspect(a) => inspect(a, out),
    }
}

// ---- vae train ---------------------------------------------------------------------------------------------------

fn train(args: WorldVaeTrainArgs, out: Out) -> Result<(), CliError> {
    check_bound_u64("--downsample", args.downsample as u64, bounds::WORLD_VAE_DOWNSAMPLE, "4 or 8")?;
    check_bound_u64(
        "--latent-channels",
        args.latent_channels as u64,
        bounds::WORLD_VAE_LATENT_CHANNELS,
        "in 1..=512",
    )?;
    check_bound_u64(
        "--base-channels",
        args.base_channels as u64,
        bounds::WORLD_VAE_BASE_CHANNELS,
        "in 1..=1024",
    )?;
    check_pos("--groups", args.groups as u64)?;
    if !args.base_channels.is_multiple_of(args.groups) {
        return Err(invalid_config(format!(
            "--base-channels ({}) must be a multiple of --groups ({})",
            args.base_channels, args.groups
        )));
    }
    check_bound_u64("--epochs", u64::from(args.epochs), bounds::TRAIN_EPOCHS, "in 1..=10000")?;
    check_pos("--batch", args.batch as u64)?;
    check_bound_f64("--lr", args.lr, bounds::TRAIN_LR0, "in (0, 10)")?;
    let ds_u32 = args.downsample as u32;
    let image_size = parse_size(&args.size, ds_u32, 1024, ds_u32)?;
    if let Some(ref dir) = args.out {
        check_non_empty_path("--out directory", dir)?;
    }

    if args.amp {
        folo_gpu::context::request_tensor_cores();
    }
    let device = resolve_world_device("world vae train", &args.device)?;
    if args.amp {
        folo_vision::train::amp_support(device)
            .map_err(|e| crate::engine::engine_error("world vae train", e))?;
    }

    let loaded = open_world_dataset(&args.data)?;
    require_non_empty_train(
        &loaded,
        &args.data,
        "generate a world dataset with `folo world synth` or add episodes to the `train` split",
    )?;
    let val_ds: Option<Arc<dyn WorldDataset>> =
        (!loaded.val.is_empty()).then(|| Arc::new(loaded.val) as Arc<dyn WorldDataset>);
    let train_ds: Arc<dyn WorldDataset> = Arc::new(loaded.train);

    let vae_cfg = WorldVaeConfig::new(args.latent_channels, args.downsample)
        .with_base_channels(args.base_channels)
        .with_groups(args.groups);
    let cfg = WorldVaeTrainConfig {
        vae: vae_cfg.clone(),
        image_size,
        epochs: args.epochs,
        batch_size: args.batch,
        lr0: args.lr,
        amp: args.amp,
        cache_ram: matches!(args.cache, WorldCacheArg::Ram),
        seed: args.seed,
        device,
        save_dir: args.out.clone(),
        ..WorldVaeTrainConfig::default()
    };

    let claim = match &args.out {
        Some(dir) => {
            check_out_dir_safety(dir, None)?;
            Some(claim_run_dir(dir)?)
        }
        None => None,
    };
    let stop = watch_run_stop(
        args.out.as_deref(),
        "stopping world VAE training after the current batch (interrupt again to abort)…",
    );

    let mut trainer = WorldVaeTrainer::new(cfg.clone(), train_ds, val_ds)
        .map_err(|e| world_error("world vae train", e))?
        .with_stop_flag(stop)
        .with_event_callback(move |ev| {
            out.record(&json!({
                "event": "epoch",
                "epoch": ev.epoch,
                "epochs": ev.epochs,
                "train_loss": ev.train_loss,
                "train_psnr": ev.train_psnr,
                "val_psnr": ev.val_psnr,
                "duration_s": ev.duration_s,
            }));
            let loss_str = ev.train_loss.map_or_else(|| "nan".to_string(), |v| format!("{v:.4}"));
            let psnr_str = ev.train_psnr.map_or_else(|| "nan".to_string(), |v| format!("{v:.2} dB"));
            let val_str = ev.val_psnr.map_or_else(String::new, |p| format!("  val_psnr={p:.2} dB"));
            out.human(format!(
                "epoch {}/{}  loss={loss_str}  psnr={psnr_str}{val_str}  {:.2}s",
                ev.epoch, ev.epochs, ev.duration_s,
            ));
        });

    let cache_tag = if cfg.cache_ram { ", cache=ram" } else { "" };
    out.human(format!(
        "training {} ({}x{}, downsample={}, latent_ch={}, base_ch={}, groups={}, device={}, epochs={}, batch={}, lr={}{cache_tag})",
        vae_cfg.arch_name(),
        image_size[0],
        image_size[1],
        vae_cfg.downsample,
        vae_cfg.latent_channels,
        vae_cfg.base_channels,
        vae_cfg.groups,
        device_label(device),
        cfg.epochs,
        cfg.batch_size,
        cfg.lr0,
    ));
    if let Some(ref dir) = args.out {
        out.human(format!("run dir: {}", json::path(dir)));
    }

    let t0 = Instant::now();
    let summary = trainer.train().map_err(|e| world_error("world vae train", e))?;
    if let Some(ref dir) = args.out {
        publish_canonical_vae_weights(dir)?;
    }
    drop(claim);
    let secs = t0.elapsed().as_secs_f64();

    let status = if summary.stopped { "stopped" } else { "completed" };
    let weights_json = args.out.as_deref().map(|d| run_weights_json(d, true));
    out.record(&json!({
        "event": "done",
        "status": status,
        "arch": vae_cfg.arch_name(),
        "downsample": vae_cfg.downsample,
        "latent_channels": vae_cfg.latent_channels,
        "base_channels": vae_cfg.base_channels,
        "groups": vae_cfg.groups,
        "latent_scale": summary.latent_scale,
        "cache_ram": cfg.cache_ram,
        "image_size": image_size,
        "device": device_label(device),
        "epochs_completed": summary.epochs_completed,
        "epochs": cfg.epochs,
        "steps_completed": summary.steps_completed,
        "initial_train_loss": summary.initial_train_loss,
        "final_train_loss": summary.final_train_loss,
        "initial_train_psnr": summary.initial_train_psnr,
        "final_train_psnr": summary.final_train_psnr,
        "best_val_psnr": summary.best_val_psnr,
        "best_epoch": summary.best_epoch,
        "stopped": summary.stopped,
        "out_dir": args.out.as_deref().map(json::path),
        "weights": weights_json,
        "seconds": secs,
    }));
    let val_str = summary.best_val_psnr.map_or_else(String::new, |p| format!(", best val PSNR {p:.2} dB"));
    out.human(format!(
        "world VAE training {status}: {}/{} epochs, {} steps, final loss {:.4}, train PSNR {:.2} dB{val_str}, latent_scale {:.4} in {secs:.2}s",
        summary.epochs_completed,
        cfg.epochs,
        summary.steps_completed,
        summary.final_train_loss,
        summary.final_train_psnr,
        summary.latent_scale,
    ));
    Ok(())
}

/// Renames `WorldVaeTrainer`'s `weights/vae_best.folo` and `weights/vae_last.folo` to the canonical
/// CLI names `weights/best.folo` and `weights/last.folo`.
fn publish_canonical_vae_weights(run_dir: &Path) -> Result<(), CliError> {
    let wdir = run_dir.join("weights");
    for (src_name, dst_name) in [("vae_last.folo", "last.folo"), ("vae_best.folo", "best.folo")] {
        let src = wdir.join(src_name);
        let dst = wdir.join(dst_name);
        if src.is_file() {
            rename_over(&src, &dst).map_err(|e| {
                io_err(format!("failed to publish {} -> {}: {e}", json::path(&src), json::path(&dst)))
            })?;
        }
    }
    Ok(())
}

// ---- vae export --------------------------------------------------------------------------------------------------

fn export(args: WorldVaeExportArgs, out: Out) -> Result<(), CliError> {
    check_non_empty_path("--out", &args.out)?;
    if crate::serve_lock::same_dir(&args.out, &args.model) {
        return Err(usage_err("--out must differ from --model"));
    }
    if !args.model.exists() {
        return Err(not_found_err(
            "world_model_not_found",
            format!("{} does not exist", json::path(&args.model)),
        )
        .hint("pass a `.folo` (`world-vae`) weights file written by `folo world vae train`"));
    }

    let t0 = Instant::now();
    let opened = FoloFile::open(&args.model).map_err(|e| world_vae_weights_error(&args.model, e.into()))?;
    if opened.task() != world_vae_task_kind() {
        return Err(rt_err(
            "invalid_weights",
            format!(
                "{} has folo.task = `{}`, expected `{WORLD_VAE_TASK}`",
                json::path(&args.model),
                opened.task()
            ),
        )
        .hint("pass a `world-vae` `.folo` file written by `folo world vae train`"));
    }
    let metrics = opened.as_custom_metadata().and_then(|cm| cm.metrics.clone());
    drop(opened);

    let (model, meta) = load_world_vae(&args.model).map_err(|e| world_vae_weights_error(&args.model, e))?;
    let (dtype, format_name, dtype_str) = match args.dtype {
        WorldExportDtypeArg::F16 => (FloatDType::F16, "folo-f16", "f16"),
        WorldExportDtypeArg::F32 => (FloatDType::F32, "folo-f32", "f32"),
    };
    let cm = meta
        .to_custom_metadata(FileKind::Weights, metrics)
        .map_err(|e| world_error("world vae export", e))?;
    let fm = FileMetadata::from(cm);
    let tensors: Vec<_> = model.named_tensors().into_iter().map(|nt| (nt.name, nt.tensor)).collect();

    ensure_parent_dir(&args.out)?;
    let mut output = OutputFile::new_explicit("world vae export", args.out.clone())?;
    output.write_with(|w| {
        write_export_any(w, &fm, tensors, dtype, false)
            .map_err(|e| crate::engine::engine_error("world vae export", e.into()))
    })?;
    let out_path = output.publish()?;
    let bytes = std::fs::metadata(&out_path).map(|m| m.len()).unwrap_or(0);
    let secs = t0.elapsed().as_secs_f64();

    out.record(&json!({
        "path": json::path(&out_path),
        "bytes": bytes,
        "format": format_name,
        "dtype": dtype_str,
        "arch": meta.vae.arch_name(),
        "downsample": meta.vae.downsample,
        "latent_channels": meta.vae.latent_channels,
        "base_channels": meta.vae.base_channels,
        "latent_scale": meta.vae.latent_scale,
        "seconds": secs,
    }));
    out.human(format!(
        "exported world VAE {} ({}, {dtype_str}) to {} ({}) in {secs:.2}s",
        json::path(&args.model),
        meta.vae.arch_name(),
        json::path(&out_path),
        format_bytes(bytes),
    ));
    Ok(())
}

// ---- vae inspect -------------------------------------------------------------------------------------------------

fn inspect(args: WorldVaeInspectArgs, out: Out) -> Result<(), CliError> {
    if !args.model.exists() {
        return Err(not_found_err(
            "world_model_not_found",
            format!("{} does not exist", json::path(&args.model)),
        )
        .hint("pass a `.folo` (`world-vae`) weights file written by `folo world vae train` or `folo world vae export`"));
    }
    let meta = inspect_world_vae_meta(&args.model).map_err(|e| world_vae_weights_error(&args.model, e))?;
    let file = FoloFile::open(&args.model).map_err(|e| world_vae_weights_error(&args.model, e.into()))?;
    let cm = file
        .as_custom_metadata()
        .ok_or_else(|| rt_err("invalid_weights", "world-vae `.folo` file is missing custom metadata"))?;
    let bytes = std::fs::metadata(&args.model).map(|m| m.len()).unwrap_or(0);
    let params = count_model_params(&file, |_| false);
    let kind = match cm.kind {
        FileKind::Weights => "weights",
        FileKind::Checkpoint => "checkpoint",
    };
    let precision = cm.dtype.as_str().to_ascii_lowercase();
    let arch = meta.vae.arch_name();

    out.record(&json!({
        "path": json::path(&args.model),
        "task": WORLD_VAE_TASK,
        "kind": kind,
        "arch": arch,
        "family": meta.family,
        "spec": meta.spec,
        "downsample": meta.vae.downsample,
        "latent_channels": meta.vae.latent_channels,
        "base_channels": meta.vae.base_channels,
        "groups": meta.vae.groups,
        "latent_scale": meta.vae.latent_scale,
        "precision": precision,
        "bytes": bytes,
        "params": params,
        "version": cm.version,
        "created": cm.created,
        "metrics": cm.metrics,
    }));
    out.human(format!("{}  ({kind}, {arch}, {precision})", json::path(&args.model)));
    out.human(format!(
        "  arch     downsample {}x   latent_channels {}   base_channels {}   groups {}",
        meta.vae.downsample, meta.vae.latent_channels, meta.vae.base_channels, meta.vae.groups,
    ));
    out.human(format!(
        "  scale    latent_scale {:.4}   params {}   size {}",
        meta.vae.latent_scale,
        params,
        format_bytes(bytes),
    ));
    Ok(())
}

// ---- shared VAE loading helpers ----------------------------------------------------------------------------------

pub(crate) fn load_world_vae_model(
    path: &Path,
    device: Device,
) -> Result<(WorldVae, WorldVaeMeta), CliError> {
    if !path.exists() {
        return Err(not_found_err(
            "world_model_not_found",
            format!("{} does not exist", json::path(path)),
        )
        .hint("pass a `.folo` (`world-vae`) weights file written by `folo world vae train` or `folo world vae export`"));
    }
    let (mut vae, meta) = load_world_vae(path).map_err(|e| world_vae_weights_error(path, e))?;
    if !device.is_cpu() {
        vae.to_device(device).map_err(|e| world_error("world", WorldError::Nn(e)))?;
    }
    vae.eval();
    Ok((vae, meta))
}

pub(super) fn world_vae_weights_error(path: &Path, e: WorldError) -> CliError {
    world_file_error(
        path,
        e,
        "world-vae",
        "pass a `.folo` file with `folo.task = \"world-vae\"` produced by `folo world vae train` or `folo world vae export`",
    )
}
