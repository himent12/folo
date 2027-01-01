//! `folo world vae`: train, export, and inspect convolutional `WorldVae` spatial codecs (`world-vae`).

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use folo_api::json;
use folo_core::Device;
use folo_data::world::WorldDataset;
use folo_nn::io::{FileKind, FileMetadata, rename_over};
use folo_world::{
    WORLD_VAE_TASK, WorldError, WorldVae, WorldVaeConfig, WorldVaeMeta, WorldVaeTrainConfig, WorldVaeTrainer,
    inspect_world_vae_meta, load_world_vae, load_world_vae_from_file, world_vae_task_kind,
};
use serde_json::json;

use crate::bench::io_err;
use crate::cli::{
    WorldCacheArg, WorldExportDtypeArg, WorldVaeCommand, WorldVaeExportArgs, WorldVaeInspectArgs,
    WorldVaeTrainArgs, bounds,
};
use crate::output::{CliError, Out};
use crate::output_file::{
    InspectSummary, OutputFile, export_dtype_info, open_folo_for_export, place_eval, read_inspect_summary,
    require_model_exists, write_folo_to_output,
};

use super::train::{TRAIN_DATA_HINT, claim_output, training_device};
use super::{
    check_bound_f64, check_bound_u64, check_non_empty_path, check_optional_path, check_pos, device_label,
    ensure_parent_dir, format_bytes, open_training_dataset, parse_size, run_weights_json, watch_run_stop,
    world_error, world_file_error,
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
    for (flag, v, b, desc) in [
        ("--downsample", args.downsample as u64, bounds::WORLD_VAE_DOWNSAMPLE, "4 or 8"),
        ("--latent-channels", args.latent_channels as u64, bounds::WORLD_VAE_LATENT_CHANNELS, "in 1..=512"),
        ("--base-channels", args.base_channels as u64, bounds::WORLD_VAE_BASE_CHANNELS, "in 1..=1024"),
        ("--epochs", u64::from(args.epochs), bounds::TRAIN_EPOCHS, "in 1..=10000"),
    ] {
        check_bound_u64(flag, v, b, desc)?;
    }
    check_pos("--groups", args.groups as u64)?;
    invalid_if!(
        !args.base_channels.is_multiple_of(args.groups),
        "--base-channels ({}) must be a multiple of --groups ({})",
        args.base_channels,
        args.groups
    );
    check_pos("--batch", args.batch as u64)?;
    check_bound_f64("--lr", args.lr, bounds::TRAIN_LR0, "in (0, 10)")?;
    let ds_u32 = args.downsample as u32;
    let image_size = parse_size(&args.size, ds_u32, 1024, ds_u32)?;
    check_optional_path("--out directory", args.out.as_deref())?;

    let device = training_device("world vae train", &args.device, args.amp, false)?;
    let loaded = open_training_dataset(&args.data, TRAIN_DATA_HINT)?;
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

    let claim = claim_output(args.out.as_deref(), None)?;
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
        "event": "done", "status": status, "arch": vae_cfg.arch_name(), "downsample": vae_cfg.downsample,
        "latent_channels": vae_cfg.latent_channels, "base_channels": vae_cfg.base_channels,
        "groups": vae_cfg.groups, "latent_scale": summary.latent_scale, "cache_ram": cfg.cache_ram,
        "image_size": image_size, "device": device_label(device),
        "epochs_completed": summary.epochs_completed, "epochs": cfg.epochs,
        "steps_completed": summary.steps_completed, "initial_train_loss": summary.initial_train_loss,
        "final_train_loss": summary.final_train_loss, "initial_train_psnr": summary.initial_train_psnr,
        "final_train_psnr": summary.final_train_psnr, "best_val_psnr": summary.best_val_psnr,
        "best_epoch": summary.best_epoch, "stopped": summary.stopped,
        "out_dir": args.out.as_deref().map(json::path), "weights": weights_json, "seconds": secs,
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
    usage_if!(crate::serve_lock::same_dir(&args.out, &args.model), "--out must differ from --model");
    require_model_exists(
        &args.model,
        true,
        "pass a `.folo` (`world-vae`) weights file written by `folo world vae train`",
    )?;

    let t0 = Instant::now();
    let (file, _, opened_cm) = open_folo_for_export(
        &args.model,
        world_vae_task_kind(),
        WORLD_VAE_TASK,
        "pass a `world-vae` `.folo` file written by `folo world vae train`",
        |e| world_vae_weights_error(&args.model, e.into()),
    )?;
    let metrics = opened_cm.and_then(|cm| cm.metrics);

    let (model, meta) =
        load_world_vae_from_file(&file).map_err(|e| world_vae_weights_error(&args.model, e))?;
    drop(file);
    let (dtype, _, format_name, dtype_str) =
        export_dtype_info(matches!(args.dtype, WorldExportDtypeArg::F16));
    let fm = FileMetadata::from(
        meta.to_custom_metadata(FileKind::Weights, metrics)
            .map_err(|e| world_error("world vae export", e))?,
    );
    ensure_parent_dir(&args.out)?;
    let output = OutputFile::new_explicit("world vae export", args.out.clone())?;
    let (out_path, bytes) = write_folo_to_output(output, "world vae export", &fm, &model, dtype)?;
    let secs = t0.elapsed().as_secs_f64();

    out.record(&json!({
        "path": json::path(&out_path), "bytes": bytes, "format": format_name, "dtype": dtype_str,
        "arch": meta.vae.arch_name(), "downsample": meta.vae.downsample,
        "latent_channels": meta.vae.latent_channels, "base_channels": meta.vae.base_channels,
        "latent_scale": meta.vae.latent_scale, "seconds": secs,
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

const VAE_MISSING_HINT: &str =
    "pass a `.folo` (`world-vae`) weights file written by `folo world vae train` or `folo world vae export`";

fn inspect(args: WorldVaeInspectArgs, out: Out) -> Result<(), CliError> {
    require_model_exists(&args.model, true, VAE_MISSING_HINT)?;
    let meta = inspect_world_vae_meta(&args.model).map_err(|e| world_vae_weights_error(&args.model, e))?;
    let InspectSummary { kind, precision, bytes, params, cm, .. } = read_inspect_summary(
        &args.model,
        "world-vae",
        |_| false,
        |e| world_vae_weights_error(&args.model, e.into()),
    )?;
    let arch = meta.vae.arch_name();

    out.record(&json!({
        "path": json::path(&args.model), "task": WORLD_VAE_TASK, "kind": kind, "arch": arch,
        "family": meta.family, "spec": meta.spec, "downsample": meta.vae.downsample,
        "latent_channels": meta.vae.latent_channels, "base_channels": meta.vae.base_channels,
        "groups": meta.vae.groups, "latent_scale": meta.vae.latent_scale, "precision": precision,
        "bytes": bytes, "params": params, "version": cm.version, "created": cm.created, "metrics": cm.metrics,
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
    require_model_exists(path, true, VAE_MISSING_HINT)?;
    let (mut vae, meta) = load_world_vae(path).map_err(|e| world_vae_weights_error(path, e))?;
    place_eval(&mut vae, device, |e| world_error("world", WorldError::Nn(e)))?;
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
