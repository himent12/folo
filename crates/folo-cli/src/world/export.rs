//! `folo world export` and `folo world inspect`.

use std::time::Instant;

use folo_api::json;
use folo_nn::Module;
use folo_nn::io::{FileKind, FileMetadata, FloatDType, FoloFile, Namespace, TaskKind, write_export_any};
use folo_world::{inspect_world_meta, load_world_weights};
use serde_json::json;

use crate::bench::{not_found_err, rt_err, usage_err};
use crate::cli::{WorldExportArgs, WorldExportDtypeArg, WorldInspectArgs};
use crate::output::{CliError, Out};
use crate::output_file::OutputFile;

use super::{describe_action_space, format_bytes, solver_name, world_error, world_weights_error};

pub(super) fn export(args: WorldExportArgs, out: Out) -> Result<(), CliError> {
    if let Some(ref output) = args.output
        && output.as_os_str().is_empty()
    {
        return Err(usage_err("--output path must not be empty"));
    }
    if !args.model.exists() {
        return Err(not_found_err(
            "world_model_not_found",
            format!("{} does not exist", json::path(&args.model)),
        )
        .hint("pass a `.folo` world weights or checkpoint file written by `folo world train`"));
    }
    let t0 = Instant::now();
    let opened = FoloFile::open(&args.model).map_err(|e| world_weights_error(&args.model, e.into()))?;
    if opened.task() != TaskKind::World {
        return Err(rt_err(
            "invalid_weights",
            format!(
                "{} has folo.task = `{}`, expected `world`",
                json::path(&args.model),
                opened.task()
            ),
        )
        .hint("pass a world `.folo` file written by `folo world train` (use `folo export` for detection models)"));
    }
    let source = if opened.has_ema() { "ema" } else { "model" };
    let metrics = opened.as_custom_metadata().and_then(|cm| cm.metrics.clone());
    drop(opened);

    let (model, meta) = load_world_weights(&args.model).map_err(|e| world_weights_error(&args.model, e))?;
    let (dtype, suffix, format_name, dtype_str) = match args.dtype {
        WorldExportDtypeArg::F16 => (FloatDType::F16, "-f16", "folo-f16", "f16"),
        WorldExportDtypeArg::F32 => (FloatDType::F32, "-f32", "folo-f32", "f32"),
    };
    let cm =
        meta.to_custom_metadata(FileKind::Weights, metrics).map_err(|e| world_error("world export", e))?;
    let fm = FileMetadata::from(cm);
    let tensors: Vec<_> = model.named_tensors().into_iter().map(|nt| (nt.name, nt.tensor)).collect();

    let mut output = OutputFile::new("world export", &args.model, args.output.clone(), suffix, "folo")?;
    output.write_with(|w| {
        write_export_any(w, &fm, tensors, dtype, false)
            .map_err(|e| crate::engine::engine_error("world export", e.into()))
    })?;
    let out_path = output.publish()?;
    let bytes = std::fs::metadata(&out_path).map(|m| m.len()).unwrap_or(0);
    let secs = t0.elapsed().as_secs_f64();

    out.record(&json!({
        "path": json::path(&out_path),
        "bytes": bytes,
        "format": format_name,
        "dtype": dtype_str,
        "scale": meta.model.scale.as_str(),
        "source": source,
        "seconds": secs,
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
    if !args.model.exists() {
        return Err(not_found_err(
            "world_model_not_found",
            format!("{} does not exist", json::path(&args.model)),
        )
        .hint("pass a `.folo` world weights or checkpoint file written by `folo world train` or `folo world export`"));
    }
    let meta = inspect_world_meta(&args.model).map_err(|e| world_weights_error(&args.model, e))?;
    let file = FoloFile::open(&args.model).map_err(|e| world_weights_error(&args.model, e.into()))?;
    let cm = file
        .as_custom_metadata()
        .ok_or_else(|| rt_err("invalid_weights", "world `.folo` file is missing custom metadata"))?;
    let bytes = std::fs::metadata(&args.model).map(|m| m.len()).unwrap_or(0);
    let params: u64 = file
        .tensor_infos()
        .iter()
        .filter(|t| Namespace::of(&t.name) == Namespace::Model)
        .map(|t| t.shape.iter().fold(1u64, |acc, &d| acc.saturating_mul(d as u64)))
        .sum();
    let kind = match cm.kind {
        FileKind::Weights => "weights",
        FileKind::Checkpoint => "checkpoint",
    };
    let precision = cm.dtype.as_str().to_ascii_lowercase();
    let has_ema = file.has_ema();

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
    let action_desc = match &meta.action_space {
        Some(space) => describe_action_space(space),
        None => format!("{:?}", meta.model.action),
    };
    out.human(format!("  actions  {action_desc}"));
    out.human(format!(
        "  heads    reward/done {}   ema {}   params {}   size {}",
        if meta.model.predict_reward_done { "on" } else { "off" },
        if has_ema { "yes" } else { "no" },
        params,
        format_bytes(bytes),
    ));
    Ok(())
}
