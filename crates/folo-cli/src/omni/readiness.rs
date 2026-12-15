//! `folo omni readiness`: grade any saved `.folo` omni checkpoint or built-in reference baseline
//! (`oracle`, `copy-last`, `stateless`, `tracker`) across the unified 8-capability real-world readiness
//! suite (`folo-bench::omni::readiness`), emitting a structured [`folo_api::OmniRealWorldScorecard`].

use std::path::Path;
use std::time::Instant;

use folo_api::{OmniRealWorldScorecard, json};
use folo_bench::omni::{
    CopyLastOmniEntry, DetectorKalmanTrackerEntry, OmniBenchError, OmniEntry, OmniOracleEntry,
    OmniReadinessConfig, StatelessOracleVisionEntry, evaluate_omni_readiness,
};
use folo_vision::nms::NmsConfig;
use folo_world::SampleConfig;

use crate::bench::rt_err;
use crate::cli::{OmniReadinessArgs, OmniReadinessBaselineArg};
use crate::output::{CliError, Out};
use crate::output_file::OutputFile;
use crate::world::{
    check_non_empty_path, check_pos, check_unit_f32, ensure_parent_dir, invalid_config, resolve_world_device,
    validate_env_name,
};

use super::bench::{infer_compatible_env, verify_env_compat};
use super::bench_entry::FoloOmniBenchEntry;
use super::{LoadedOmniModel, load_omni_model, omni_error};

pub(super) fn readiness(args: OmniReadinessArgs, out: Out) -> Result<(), CliError> {
    check_pos("--episodes", args.episodes as u64)?;
    if let Some(steps) = args.denoise_steps {
        check_pos("--denoise-steps", steps as u64)?;
    }
    check_unit_f32("--conf", args.conf)?;
    check_unit_f32("--iou", args.iou)?;
    if let Some(ref out_path) = args.out {
        check_non_empty_path("--out", out_path)?;
        if std::fs::symlink_metadata(out_path).is_ok() {
            return Err(rt_err("output_exists", format!("{} already exists", json::path(out_path)))
                .hint("pick a new --out JSON path, or delete the existing file first"));
        }
    }

    let explicit_env = args.env.as_deref().map(validate_env_name).transpose()?;
    let device = resolve_world_device("omni readiness", &args.device)?;
    let t0 = Instant::now();
    let (env_name, scorecard) = if let Some(baseline) = args.baseline {
        let env_name = explicit_env.unwrap_or_else(|| "arena".to_string());
        let cfg = OmniReadinessConfig {
            env_name: env_name.clone(),
            episodes: args.episodes,
            seed: args.seed,
            ..OmniReadinessConfig::default()
        };
        let mut entry: Box<dyn OmniEntry> = match baseline {
            OmniReadinessBaselineArg::Oracle => Box::new(OmniOracleEntry::new()),
            OmniReadinessBaselineArg::CopyLast => Box::new(CopyLastOmniEntry::new()),
            OmniReadinessBaselineArg::Stateless => Box::new(StatelessOracleVisionEntry::new()),
            OmniReadinessBaselineArg::Tracker => Box::new(DetectorKalmanTrackerEntry::new()),
        };
        let card = evaluate_omni_readiness(&cfg, entry.as_mut()).map_err(map_bench_err)?;
        (env_name, card)
    } else {
        let weights_path = args
            .weights
            .as_ref()
            .ok_or_else(|| invalid_config("pass either `--baseline <name>` or `--weights <path>`"))?;
        let (loaded, meta) = load_omni_model(weights_path, None, device, "omni readiness")?;
        let (env_name, action_space, class_remap) = match explicit_env {
            Some(env_id) => {
                let (space, remap) = verify_env_compat(&env_id, &meta)?;
                (env_id, space, remap)
            }
            None => infer_compatible_env(&meta)?,
        };
        let solver = args.solver.map_or(meta.default_solver, |s| s.to_solver());
        let denoise_steps = args.denoise_steps.unwrap_or(meta.default_denoise_steps);
        let sample_cfg = SampleConfig::new(solver, denoise_steps);
        let nms = NmsConfig { conf: args.conf, iou: args.iou, ..NmsConfig::default() };
        let entry_name = weights_path
            .file_stem()
            .map_or_else(|| meta.model.scale.as_str().to_string(), |s| s.to_string_lossy().into_owned());
        let mut entry: Box<dyn OmniEntry> = match loaded {
            LoadedOmniModel::Pixel(model) => Box::new(
                FoloOmniBenchEntry::new(
                    entry_name,
                    model,
                    sample_cfg,
                    nms,
                    &action_space,
                    class_remap,
                    false,
                    args.seed,
                )
                .map_err(|e| omni_error("omni readiness", e))?,
            ),
            LoadedOmniModel::Latent(model) => Box::new(
                FoloOmniBenchEntry::new(
                    entry_name,
                    model,
                    sample_cfg,
                    nms,
                    &action_space,
                    class_remap,
                    false,
                    args.seed,
                )
                .map_err(|e| omni_error("omni readiness", e))?,
            ),
        };
        let cfg = OmniReadinessConfig {
            env_name: env_name.clone(),
            context_len: meta.model.context_len,
            episodes: args.episodes,
            seed: args.seed,
            continuous: meta.model.action.is_continuous(),
            ..OmniReadinessConfig::default()
        };
        let card = evaluate_omni_readiness(&cfg, entry.as_mut()).map_err(map_bench_err)?;
        (env_name, card)
    };
    let secs = t0.elapsed().as_secs_f64();

    if let Some(ref out_path) = args.out {
        write_scorecard_json(out_path, &scorecard)?;
    }

    out.record(&scorecard);
    print_human_table(&out, &env_name, args.episodes, args.seed, secs, &scorecard, args.out.as_deref());
    Ok(())
}

fn map_bench_err(e: OmniBenchError) -> CliError {
    match e {
        OmniBenchError::Config(m) => invalid_config(m),
        other => rt_err("internal", other.to_string()),
    }
}

fn write_scorecard_json(path: &Path, scorecard: &OmniRealWorldScorecard) -> Result<(), CliError> {
    ensure_parent_dir(path)?;
    let bytes = serde_json::to_vec_pretty(scorecard)
        .map_err(|e| rt_err("internal", format!("failed to serialize OmniRealWorldScorecard: {e}")))?;
    let mut output = OutputFile::new_explicit("omni readiness", path.to_path_buf())?;
    output.write_bytes(&bytes)?;
    output.publish()?;
    Ok(())
}

fn print_human_table(
    out: &Out,
    env_name: &str,
    episodes: usize,
    seed: u64,
    secs: f64,
    sc: &OmniRealWorldScorecard,
    out_path: Option<&Path>,
) {
    out.human(format!(
        "omni readiness  {}  env={env_name}  episodes={episodes}  seed={seed}  v{}  in {secs:.2}s",
        sc.entry_name, sc.engine_version
    ));
    out.human(format!(
        "  {:<22}  {:<13}  {:>7}  {:>8}  {:>8}  {}",
        "capability", "grade", "metric", "baseline", "delta", "notes"
    ));
    for cap in &sc.capabilities {
        let base = cap.baseline_metric.map_or_else(|| "-".to_string(), |v| format!("{v:.3}"));
        let delta = cap.delta.map_or_else(|| "-".to_string(), |v| format!("{v:+.3}"));
        out.human(format!(
            "  {:<22}  {:<13}  {:>7.3}  {:>8}  {:>8}  {}",
            cap.capability,
            cap.grade.as_str(),
            cap.primary_metric,
            base,
            delta,
            cap.notes
        ));
    }
    let gaps = sc
        .sustained_occlusion_map50
        .iter()
        .map(|(g, m)| format!("g{g}={m:.3}"))
        .collect::<Vec<_>>()
        .join(" ");
    let res = sc
        .resolution_scaling
        .iter()
        .map(|(r, m, ms)| format!("{}x{}={m:.3} ({ms:.2}ms)", r[0], r[1]))
        .collect::<Vec<_>>()
        .join("  ");
    out.human(format!(
        "  summary  lighting_ret={:.3}  passive={:.3}  cut_drop={:.3}  vs_tracker={:+.3}",
        sc.unseen_lighting_retention,
        sc.passive_action_free_map50,
        sc.scene_cut_drop_map50,
        sc.vs_tracker_delta_map50,
    ));
    out.human(format!("  occlusion  {gaps}"));
    out.human(format!("  scaling    {res}"));
    out.human(format!("  fingerprint  {}", sc.fingerprint));
    if let Some(p) = out_path {
        out.human(format!("  saved        {}", json::path(p)));
    }
}
