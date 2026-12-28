//! `folo omni readiness`: grade any saved `.folo` omni checkpoint or built-in reference baseline
//! (`oracle`, `copy-last`, `stateless`, `tracker`) across the unified 8-capability real-world readiness
//! suite (`folo-bench::omni::readiness`), emitting a structured [`folo_api::OmniRealWorldScorecard`].

use std::path::Path;
use std::time::Instant;

use folo_api::{OmniRealWorldScorecard, json};
use folo_bench::omni::{
    CopyLastOmniEntry, DetectorKalmanTrackerEntry, OmniEntry, OmniOracleEntry, OmniReadinessConfig,
    StatelessOracleVisionEntry, evaluate_omni_readiness,
};
use folo_vision::nms::NmsConfig;
use folo_world::SampleConfig;

use crate::cli::{OmniReadinessArgs, OmniReadinessBaselineArg};
use crate::output::{CliError, Out};
use crate::world::rollout::{check_new_out_file, check_pos_all, check_unit_all, write_pretty_json_atomic};
use crate::world::{check_pos, invalid_config, resolve_world_device, validate_env_name};

use super::bench::{map_bench_err, resolve_bench_env};
use super::bench_entry::FoloOmniBenchEntry;
use super::{entry_name_for, load_omni_model, omni_error, with_omni_model};

pub(super) fn readiness(args: OmniReadinessArgs, out: Out) -> Result<(), CliError> {
    check_pos("--episodes", args.episodes as u64)?;
    check_pos_all(&[("--denoise-steps", args.denoise_steps)])?;
    check_unit_all(&[("--conf", args.conf), ("--iou", args.iou)])?;
    check_new_out_file(args.out.as_deref(), "pick a new --out JSON path, or delete the existing file first")?;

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
        let (env_name, action_space, class_remap) = resolve_bench_env(explicit_env, &meta)?;
        let solver = args.solver.map_or(meta.default_solver, |s| s.to_solver());
        let denoise_steps = args.denoise_steps.unwrap_or(meta.default_denoise_steps);
        let sample_cfg = SampleConfig::new(solver, denoise_steps);
        let nms = NmsConfig { conf: args.conf, iou: args.iou, ..NmsConfig::default() };
        let entry_name = entry_name_for(weights_path, &meta);
        let mut entry: Box<dyn OmniEntry> = with_omni_model!(loaded, |model| {
            Box::new(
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
            )
        });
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
        write_pretty_json_atomic("omni readiness", out_path, &scorecard, "OmniRealWorldScorecard", false)?;
    }

    out.record(&scorecard);
    print_human_table(&out, &env_name, args.episodes, args.seed, secs, &scorecard, args.out.as_deref());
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
    out.human_lines([
        format!(
            "  summary  lighting_ret={:.3}  passive={:.3}  cut_drop={:.3}  vs_tracker={:+.3}",
            sc.unseen_lighting_retention,
            sc.passive_action_free_map50,
            sc.scene_cut_drop_map50,
            sc.vs_tracker_delta_map50
        ),
        format!("  occlusion  {gaps}"),
        format!("  scaling    {res}"),
        format!("  fingerprint  {}", sc.fingerprint),
    ]);
    if let Some(p) = out_path {
        out.human(format!("  saved        {}", json::path(p)));
    }
}
