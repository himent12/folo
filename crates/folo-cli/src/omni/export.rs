//! `folo omni export`: export `.folo` omni weights in `f16` or `f32`, or inspect `.folo` header
//! metadata when `--info` is set or `--output` is omitted.

use std::time::Instant;

use folo_api::json;
use folo_nn::Module;
use folo_nn::io::{FileKind, FileMetadata, FloatDType, FoloFile, Namespace, write_export_any};
use folo_omni::{inspect_omni_meta, load_omni_weights, omni_task_kind};
use serde_json::json;

use crate::bench::{not_found_err, rt_err, usage_err};
use crate::cli::{OmniExportArgs, OmniExportDtypeArg};
use crate::output::{CliError, Out};
use crate::output_file::OutputFile;
use crate::world::{describe_action_space, format_bytes, solver_name};

use super::{omni_error, omni_weights_error};

pub(super) fn export(args: OmniExportArgs, out: Out) -> Result<(), CliError> {
    if let Some(ref output) = args.output
        && output.as_os_str().is_empty()
    {
        return Err(usage_err("--output path must not be empty"));
    }
    if !args.model.exists() {
        return Err(not_found_err("model_not_found", format!("{} does not exist", json::path(&args.model)))
            .hint("pass a `.folo` omni weights or checkpoint file written by `folo omni train`"));
    }

    if args.info || args.output.is_none() {
        return inspect_only(&args, out);
    }

    let out_path = args.output.clone().expect("checked");
    if crate::serve_lock::same_dir(&out_path, &args.model) {
        return Err(usage_err("--output must differ from --model"));
    }
    if std::fs::symlink_metadata(&out_path).is_ok() {
        return Err(rt_err(
            "output_exists",
            format!("{} exists; omni export never overwrites", json::path(&out_path)),
        )
        .hint("pass another --output path, or delete the existing file first"));
    }
    let t0 = Instant::now();
    let opened = FoloFile::open(&args.model).map_err(|e| omni_weights_error(&args.model, e.into()))?;
    if opened.task() != omni_task_kind() {
        return Err(rt_err(
            "invalid_weights",
            format!("{} has folo.task = `{}`, expected `omni`", json::path(&args.model), opened.task()),
        )
        .hint("pass an omni `.folo` file written by `folo omni train` or `folo omni export`"));
    }
    let source = if opened.has_ema() { "ema" } else { "model" };
    let (metrics, vae_extra) = opened.as_custom_metadata().map_or((None, Vec::new()), |cm| {
        let extra = ["folo.omni.vae_fingerprint", "folo.omni.vae_latent_scale"]
            .into_iter()
            .filter_map(|k| cm.extra.get(k).map(|v| (k.to_string(), v.clone())))
            .collect();
        (cm.metrics.clone(), extra)
    });
    drop(opened);

    let (model, meta) = load_omni_weights(&args.model).map_err(|e| omni_weights_error(&args.model, e))?;
    let (dtype, format_name, dtype_str) = match args.dtype {
        OmniExportDtypeArg::F16 => (FloatDType::F16, "folo-f16", "f16"),
        OmniExportDtypeArg::F32 => (FloatDType::F32, "folo-f32", "f32"),
    };
    let mut cm =
        meta.to_custom_metadata(FileKind::Weights, metrics).map_err(|e| omni_error("omni export", e))?;
    for (k, v) in vae_extra {
        cm.extra.insert(k, v);
    }
    let fm = FileMetadata::from(cm);
    let params = model.param_count();
    let tensors: Vec<_> = model.named_tensors().into_iter().map(|nt| (nt.name, nt.tensor)).collect();

    if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)
            .map_err(|e| crate::bench::io_err(format!("cannot create {}: {e}", json::path(parent))))?;
    }
    let mut output = OutputFile::new("omni export", &args.model, Some(out_path), "", "folo")?;
    output.write_with(|w| {
        write_export_any(w, &fm, tensors, dtype, false)
            .map_err(|e| crate::engine::engine_error("omni export", e.into()))
    })?;
    let published = output.publish()?;
    let bytes = std::fs::metadata(&published).map(|m| m.len()).unwrap_or(0);
    let secs = t0.elapsed().as_secs_f64();

    out.record(&json!({
        "mode": "export",
        "path": json::path(&published),
        "bytes": bytes,
        "format": format_name,
        "dtype": dtype_str,
        "arch": meta.model.scale.as_str(),
        "scale": meta.model.scale.as_str(),
        "source": source,
        "params": params,
        "seconds": secs,
    }));
    out.human(format!(
        "exported {source} omni weights of {} ({}, {dtype_str}) to {} ({}) in {secs:.2}s",
        json::path(&args.model),
        meta.model.scale.as_str(),
        json::path(&published),
        format_bytes(bytes),
    ));
    Ok(())
}

fn inspect_only(args: &OmniExportArgs, out: Out) -> Result<(), CliError> {
    let meta = inspect_omni_meta(&args.model).map_err(|e| omni_weights_error(&args.model, e))?;
    let file = FoloFile::open(&args.model).map_err(|e| omni_weights_error(&args.model, e.into()))?;
    let cm = file
        .as_custom_metadata()
        .ok_or_else(|| rt_err("invalid_weights", "omni `.folo` file is missing custom metadata"))?;
    let bytes = std::fs::metadata(&args.model).map(|m| m.len()).unwrap_or(0);
    let params = count_learnable_params_from_header(&file);
    let kind = match cm.kind {
        FileKind::Weights => "weights",
        FileKind::Checkpoint => "checkpoint",
    };
    let precision = cm.dtype.as_str().to_ascii_lowercase();
    let has_ema = file.has_ema();
    let summary = meta.model.to_api_summary(params);

    out.record(&json!({
        "mode": "inspect",
        "path": json::path(&args.model),
        "task": "omni",
        "kind": kind,
        "arch": meta.model.scale.as_str(),
        "scale": meta.model.scale.as_str(),
        "summary": summary,
        "image_size": meta.model.image_size,
        "num_classes": meta.model.num_classes,
        "class_names": meta.model.class_names,
        "context_len": meta.model.context_len,
        "memory_channels": meta.model.memory_channels,
        "latent_space": meta.model.latent_space,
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
        "  frame    {}x{}   classes {}   context {}   solver {} ({} steps)",
        meta.model.image_size[0],
        meta.model.image_size[1],
        meta.model.num_classes,
        meta.model.context_len,
        solver_name(meta.default_solver),
        meta.default_denoise_steps,
    ));
    let action_desc = match &meta.action_space {
        Some(space) => describe_action_space(space),
        None => format!("{:?}", meta.model.action),
    };
    out.human(format!("  actions  {action_desc}"));
    out.human(format!(
        "  heads    reward/done {}   iou {}   o2o {}   ema {}   params {}   size {}",
        if meta.model.predict_reward_done { "on" } else { "off" },
        if meta.model.iou_head { "on" } else { "off" },
        if meta.model.o2o_head { "on" } else { "off" },
        if has_ema { "yes" } else { "no" },
        params,
        format_bytes(bytes),
    ));
    Ok(())
}

/// Count learnable parameter elements from a `.folo` header without loading tensor payloads,
/// excluding non-learnable [`folo_nn::TensorKind::Buffer`] tensors (2-D/1-D RoPE tables,
/// sinusoidal time-embedding frequencies, and BatchNorm running stats) so `export --info` matches
/// `FoloOmniModel::param_count()` emitted by `export`.
fn count_learnable_params_from_header(file: &FoloFile) -> u64 {
    file.tensor_infos()
        .iter()
        .filter(|t| Namespace::of(&t.name) == Namespace::Model && !is_non_param_buffer(&t.name))
        .map(|t| t.shape.iter().fold(1u64, |acc, &d| acc.saturating_mul(d as u64)))
        .sum()
}

fn is_non_param_buffer(name: &str) -> bool {
    let leaf = name.rsplit('.').next().unwrap_or(name);
    matches!(
        leaf,
        "cos"
            | "sin"
            | "cos_h"
            | "sin_h"
            | "cos_w"
            | "sin_w"
            | "freqs"
            | "running_mean"
            | "running_var"
            | "num_batches_tracked"
    )
}

#[cfg(test)]
mod tests {
    use folo_core::rng::Rng;
    use folo_omni::{FoloOmniModel, OmniModelConfig, OmniScale, OmniWeightsMeta, save_omni_weights};
    use folo_test_support::TestDir;
    use folo_world::{OdeSolver, WorldActionConfig};

    use super::*;

    #[test]
    fn header_param_count_matches_model_param_count() {
        let dir = TestDir::new("omni-export-params");
        let path = dir.join("tiny.folo");
        let cfg = OmniModelConfig::new(
            OmniScale::TinyTest,
            [32, 32],
            4,
            2,
            WorldActionConfig::Discrete { num_actions: 5 },
        )
        .with_reward_done(true);
        let model = FoloOmniModel::new(cfg.clone(), &mut Rng::seed(1)).expect("construct");
        let meta = OmniWeightsMeta::new(cfg, OdeSolver::Euler, 1, None).expect("meta");
        save_omni_weights(&path, &model, &meta, None).expect("save");

        let opened = FoloFile::open(&path).expect("open");
        assert_eq!(count_learnable_params_from_header(&opened), model.param_count());
    }
}
