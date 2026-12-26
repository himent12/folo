//! `folo world export` and `folo world inspect`.

use std::time::Instant;

use folo_api::json;
use folo_nn::io::{FileKind, FileMetadata, TaskKind};
use folo_world::{inspect_world_meta, load_world_weights};
use serde_json::json;

use crate::cli::{WorldExportArgs, WorldExportDtypeArg, WorldInspectArgs};
use crate::output::{CliError, Out};
use crate::output_file::{
    InspectSummary, action_description, export_dtype_info, open_folo_for_export, read_inspect_summary,
    require_model_exists, write_exported_folo,
};

use super::{check_non_empty_path, format_bytes, solver_name, world_error, world_weights_error};

pub(super) fn export(args: WorldExportArgs, out: Out) -> Result<(), CliError> {
    if let Some(ref output) = args.output {
        check_non_empty_path("--output", output)?;
    }
    require_model_exists(
        &args.model,
        true,
        "pass a `.folo` world weights or checkpoint file written by `folo world train`",
    )?;
    let t0 = Instant::now();
    let (source, opened_cm) = open_folo_for_export(
        &args.model,
        TaskKind::World,
        "world",
        "pass a world `.folo` file written by `folo world train` (use `folo export` for detection models)",
        |e| world_weights_error(&args.model, e.into()),
    )?;
    let metrics = opened_cm.and_then(|cm| cm.metrics);

    let (model, meta) = load_world_weights(&args.model).map_err(|e| world_weights_error(&args.model, e))?;
    let (dtype, suffix, format_name, dtype_str) =
        export_dtype_info(matches!(args.dtype, WorldExportDtypeArg::F16));
    let fm = FileMetadata::from(
        meta.to_custom_metadata(FileKind::Weights, metrics).map_err(|e| world_error("world export", e))?,
    );
    let (out_path, bytes) =
        write_exported_folo("world export", &args.model, args.output.clone(), suffix, &fm, &model, dtype)?;
    let secs = t0.elapsed().as_secs_f64();

    out.record(&json!({
        "path": json::path(&out_path), "bytes": bytes, "format": format_name, "dtype": dtype_str,
        "scale": meta.model.scale.as_str(), "source": source, "seconds": secs,
    }));
    out.human(format!(
        "exported {source} weights of {} ({}, {dtype_str}) to {} ({}) in {secs:.2}s",
        json::path(&args.model),
        meta.model.scale.as_str(),
        json::path(&out_path),
        format_bytes(bytes),
    ));
    Ok(())
}

pub(super) fn inspect(args: WorldInspectArgs, out: Out) -> Result<(), CliError> {
    require_model_exists(
        &args.model,
        true,
        "pass a `.folo` world weights or checkpoint file written by `folo world train` or `folo world export`",
    )?;
    let meta = inspect_world_meta(&args.model).map_err(|e| world_weights_error(&args.model, e))?;
    let InspectSummary { kind, precision, has_ema, bytes, params, cm } = read_inspect_summary(
        &args.model,
        "world",
        |_| false,
        |e| world_weights_error(&args.model, e.into()),
    )?;

    out.record(&json!({
        "path": json::path(&args.model),
        "task": "world",
        "kind": kind,
        "scale": meta.model.scale.as_str(),
        "image_size": meta.model.image_size,
        "context_len": meta.model.context_len,
        "latent_space": meta.model.latent_space,
        "latent_channels": meta.model.latent_channels,
        "memory_channels": meta.model.memory_channels,
        "action": meta.model.action,
        "action_space": meta.action_space,
        "default_solver": solver_name(meta.default_solver),
        "default_denoise_steps": meta.default_denoise_steps,
        "predict_reward_done": meta.model.predict_reward_done,
        "precision": precision,
        "has_ema": has_ema,
        "bytes": bytes,
        "params": params,
        "version": cm.version,
        "created": cm.created,
        "metrics": cm.metrics,
    }));
    out.human(format!("{}  ({kind}, {}, {precision})", json::path(&args.model), meta.model.scale.as_str()));
    out.human(format!(
        "  frame    {}x{}   context {}   solver {} ({} steps)",
        meta.model.image_size[0],
        meta.model.image_size[1],
        meta.model.context_len,
        solver_name(meta.default_solver),
        meta.default_denoise_steps,
    ));
    if meta.model.latent_space || meta.model.memory_channels > 0 {
        out.human(format!(
            "  arch     latent {} ({}ch)   memory {}ch",
            if meta.model.latent_space { "yes" } else { "no" },
            meta.model.latent_channels,
            meta.model.memory_channels,
        ));
    }
    out.human(format!("  actions  {}", action_description(meta.action_space.as_ref(), &meta.model.action)));
    out.human(format!(
        "  heads    reward/done {}   ema {}   params {}   size {}",
        if meta.model.predict_reward_done { "on" } else { "off" },
        if has_ema { "yes" } else { "no" },
        params,
        format_bytes(bytes),
    ));
    Ok(())
}
