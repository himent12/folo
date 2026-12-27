//! `folo omni export`: export `.folo` omni weights in `f16` or `f32`, or inspect `.folo` header
//! metadata when `--info` is set or `--output` is omitted.

use std::time::Instant;

use folo_api::json;
use folo_nn::io::{FileKind, FileMetadata};
use folo_omni::{inspect_omni_meta, load_omni_weights, omni_task_kind};
use serde_json::json;

use crate::bench::{rt_err, usage_err};
use crate::cli::{OmniExportArgs, OmniExportDtypeArg};
use crate::output::{CliError, Out};
use crate::output_file::{
    InspectSummary, action_description, export_dtype_info, open_folo_for_export, read_inspect_summary,
    require_model_exists, write_exported_folo,
};
use crate::world::{check_non_empty_path, ensure_parent_dir, format_bytes, solver_name};

use super::{omni_error, omni_weights_error};

pub(super) fn export(args: OmniExportArgs, out: Out) -> Result<(), CliError> {
    if let Some(ref output) = args.output {
        check_non_empty_path("--output", output)?;
    }
    require_model_exists(
        &args.model,
        false,
        "pass a `.folo` omni weights or checkpoint file written by `folo omni train`",
    )?;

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
    let (source, opened_cm) = open_folo_for_export(
        &args.model,
        omni_task_kind(),
        "omni",
        "pass an omni `.folo` file written by `folo omni train` or `folo omni export`",
        |e| omni_weights_error(&args.model, e.into()),
    )?;
    let (metrics, vae_extra) = opened_cm.map_or((None, Vec::new()), |cm| {
        let extra = ["folo.omni.vae_fingerprint", "folo.omni.vae_latent_scale"]
            .into_iter()
            .filter_map(|k| cm.extra.get(k).map(|v| (k.to_string(), v.clone())))
            .collect();
        (cm.metrics, extra)
    });

    let (model, meta) = load_omni_weights(&args.model).map_err(|e| omni_weights_error(&args.model, e))?;
    let (dtype, _, format_name, dtype_str) = export_dtype_info(matches!(args.dtype, OmniExportDtypeArg::F16));
    let mut cm =
        meta.to_custom_metadata(FileKind::Weights, metrics).map_err(|e| omni_error("omni export", e))?;
    cm.extra.extend(vae_extra);
    let fm = FileMetadata::from(cm);
    let params = model.param_count();

    ensure_parent_dir(&out_path)?;
    let (published, bytes) =
        write_exported_folo("omni export", &args.model, Some(out_path), "", &fm, &model, dtype)?;
    let secs = t0.elapsed().as_secs_f64();

    out.record(&json!({
        "mode": "export", "path": json::path(&published), "bytes": bytes, "format": format_name,
        "dtype": dtype_str, "arch": meta.model.scale.as_str(), "scale": meta.model.scale.as_str(),
        "source": source, "params": params, "seconds": secs,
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
    let InspectSummary { kind, precision, has_ema, bytes, params, cm } =
        read_inspect_summary(&args.model, "omni", is_non_param_buffer, |e| {
            omni_weights_error(&args.model, e.into())
        })?;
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
        "dfl_margin": meta.model.dfl_margin,
        "latent_space": meta.model.latent_space,
        "action": meta.model.action,
        "action_space": meta.action_space,
        "default_solver": solver_name(meta.default_solver),
        "default_denoise_steps": meta.default_denoise_steps,
        "predict_reward_done": meta.model.predict_reward_done,
        "p2_head": meta.model.p2_head,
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
    out.human(format!("  actions  {}", action_description(meta.action_space.as_ref(), &meta.model.action)));
    let margin_desc = if meta.model.dfl_margin > 0 {
        format!("   dfl_margin {}", meta.model.dfl_margin)
    } else {
        String::new()
    };
    out.human(format!(
        "  heads    reward/done {}   iou {}   o2o {}   p2 {}{margin_desc}   ema {}   params {}   size {}",
        if meta.model.predict_reward_done { "on" } else { "off" },
        if meta.model.iou_head { "on" } else { "off" },
        if meta.model.o2o_head { "on" } else { "off" },
        if meta.model.p2_head { "on" } else { "off" },
        if has_ema { "yes" } else { "no" },
        params,
        format_bytes(bytes),
    ));
    Ok(())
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

        let opened = folo_nn::io::FoloFile::open(&path).expect("open");
        assert_eq!(crate::world::count_model_params(&opened, is_non_param_buffer), model.param_count());
    }
}
