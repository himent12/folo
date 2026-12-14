//! `folo omni bench`: evaluate a `.folo` omni checkpoint across the 6-axis `folo-bench::omni`
//! benchmark suite, returning the structured [`folo_api::OmniEvalReport`].

use std::path::Path;
use std::time::Instant;

use folo_api::json;
use folo_bench::omni::{
    OmniBenchConfig, OmniBenchError, SUPPORTED_STRESS_CONDITIONS, evaluate_omni_entry,
    validate_stress_condition,
};
use folo_data::world::{ALL_ENV_NAMES, EnvConfig, create_env, env_entity_classes};
use folo_omni::OmniWeightsMeta;
use folo_vision::nms::NmsConfig;
use folo_world::SampleConfig;

use crate::bench::rt_err;
use crate::cli::OmniBenchArgs;
use crate::output::{CliError, Out};
use crate::output_file::OutputFile;
use crate::world::{
    check_non_empty_path, check_pos, check_unit_f32, device_label, ensure_parent_dir, invalid_config,
    resolve_world_device, solver_name, validate_env_name,
};

use super::bench_entry::FoloOmniBenchEntry;
use super::{check_omni_action_space_compat, load_omni_model, model_size_u32, omni_error};

pub(super) fn bench(args: OmniBenchArgs, out: Out) -> Result<(), CliError> {
    check_pos("--episodes", args.episodes as u64)?;
    check_pos("--horizon", args.horizon as u64)?;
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

    let stress_conditions = parse_stress_specs(&args.stress)?;
    let explicit_env = args.env.as_deref().map(validate_env_name).transpose()?;
    let device = resolve_world_device("omni bench", &args.device)?;
    let (model, meta) = load_omni_model(&args.model, device)?;

    let (env_name, action_space, class_remap) = match explicit_env {
        Some(env_id) => {
            let (space, remap) = verify_env_compat(&env_id, &meta)?;
            (env_id, space, remap)
        }
        None => infer_compatible_env(&meta)?,
    };
    let continuous = meta.model.action.is_continuous();

    let solver = args.solver.map_or(meta.default_solver, |s| s.to_solver());
    let denoise_steps = args.denoise_steps.unwrap_or(meta.default_denoise_steps);
    let sample_cfg = SampleConfig::new(solver, denoise_steps);
    let nms = NmsConfig { conf: args.conf, iou: args.iou, ..NmsConfig::default() };
    let entry_name = args
        .model
        .file_stem()
        .map_or_else(|| meta.model.scale.as_str().to_string(), |s| s.to_string_lossy().into_owned());

    let mut entry = FoloOmniBenchEntry::new(
        entry_name,
        model,
        sample_cfg,
        nms,
        &action_space,
        class_remap,
        args.mpc_episodes > 0,
        args.seed,
    )
    .map_err(|e| omni_error("omni bench", e))?;

    let bench_cfg = OmniBenchConfig {
        env_name: env_name.clone(),
        resolution: model_size_u32(&meta),
        episodes: args.episodes,
        context_len: meta.model.context_len,
        horizon: args.horizon,
        stress_conditions,
        counterfactual_pairs: args.counterfactual_pairs.unwrap_or_else(|| args.episodes.min(4)),
        seed: args.seed,
        eval_mpc_episodes: args.mpc_episodes,
        continuous,
        eval_autonomous_forecast: args.eval_autonomous,
        eval_passive_stress: args.eval_passive_stress,
        ..OmniBenchConfig::default()
    };

    let t0 = Instant::now();
    let report = evaluate_omni_entry(&bench_cfg, &mut entry).map_err(|e| match e {
        OmniBenchError::Config(m) => invalid_config(m),
        other => rt_err("internal", other.to_string()),
    })?;
    let secs = t0.elapsed().as_secs_f64();

    if let Some(ref out_path) = args.out {
        write_report_json(out_path, &report)?;
    }

    out.record(&report);
    out.human(format!(
        "omni bench  {}  env={env_name}  ({}x{}, {}, {} {} steps) in {secs:.2}s",
        meta.model.scale.as_str(),
        meta.model.image_size[0],
        meta.model.image_size[1],
        device_label(device),
        solver_name(solver),
        denoise_steps,
    ));
    out.human(format!(
        "  axis 1 detect    mAP50 {:.3}  mAP50-95 {:.3}  P {:.3}  R {:.3}  F1 {:.3} ({} frames)",
        report.detection.map50,
        report.detection.map50_95,
        report.detection.precision,
        report.detection.recall,
        report.detection.f1,
        report.detection.num_frames,
    ));
    for st in &report.stress_detection {
        let delta = st.recovery_delta_map50.map_or_else(|| "n/a".into(), |d| format!("{d:+.3}"));
        out.human(format!(
            "  axis 2 stress    {}:{}  temporal mAP50 {:.3}  delta {delta}  R {:.3}",
            st.condition, st.severity, st.temporal_map50, st.recall
        ));
    }
    for st in &report.passive_stress_detection {
        let delta = st.recovery_delta_map50.map_or_else(|| "n/a".into(), |d| format!("{d:+.3}"));
        out.human(format!(
            "  axis 2b passive  {}:{}  temporal mAP50 {:.3}  delta {delta}  R {:.3}",
            st.condition, st.severity, st.temporal_map50, st.recall
        ));
    }
    for fc in &report.forecast {
        out.human(format!(
            "  axis 3 forecast  +{}  mAP50 {:.3}  mAP50-95 {:.3}  R {:.3}",
            fc.horizon, fc.map50, fc.map50_95, fc.recall
        ));
    }
    if !report.autonomous_forecast.is_empty() || report.autonomous_world.is_some() {
        out.human("  axis 3 vs 3b     Oracle Actions vs Action-Free Autonomous Forecast");
        for afc in &report.autonomous_forecast {
            let oracle_gap = report
                .forecast
                .iter()
                .find(|f| f.horizon == afc.horizon)
                .map(|o| format!("  oracle {:.3}  gap {:+.3}", o.map50, o.map50 - afc.map50))
                .unwrap_or_default();
            out.human(format!(
                "  axis 3b auto     +{}  mAP50 {:.3}  mAP50-95 {:.3}  R {:.3}{oracle_gap}",
                afc.horizon, afc.map50, afc.map50_95, afc.recall
            ));
        }
        if let Some(ref aw) = report.autonomous_world {
            let psnr1 = aw.psnr_1.map_or_else(|| "n/a".into(), |v| format!("{v:.2} dB"));
            let cl_delta = aw.copy_last_delta_psnr.map_or_else(|| "n/a".into(), |v| format!("{v:+.2} dB"));
            let gap_h1 = aw.oracle_gap_map50_h1.map_or_else(|| "n/a".into(), |v| format!("{v:+.3}"));
            let gap_mean = aw.oracle_gap_map50_mean.map_or_else(|| "n/a".into(), |v| format!("{v:+.3}"));
            let act_str = match (aw.action_forecast_accuracy, aw.action_forecast_mae) {
                (Some(acc), _) => format!("  ActAcc {acc:.3}"),
                (None, Some(mae)) => format!("  ActMAE {mae:.3}"),
                (None, None) => String::new(),
            };
            out.human(format!(
                "  axis 3b world    PSNR1 {psnr1}  dCopyLast {cl_delta}  SSIM1 {:.3}  OracleGap(h1 {gap_h1}, mean {gap_mean}){act_str}",
                aw.ssim_1
            ));
        }
    }
    let psnr1 = report.world.psnr_1.map_or_else(|| "n/a".into(), |v| format!("{v:.2} dB"));
    let acs = report.world.acs_accuracy.map_or_else(|| "n/a".into(), |v| format!("{v:.3}"));
    let obj_acs = report.world.object_acs_accuracy.map_or_else(|| "n/a".into(), |v| format!("{v:.3}"));
    out.human(format!(
        "  axis 4 world     PSNR1 {psnr1}  SSIM1 {:.3}  ACS {acs}  ObjACS {obj_acs}",
        report.world.ssim_1
    ));
    out.human(format!(
        "  axis 5 speed     detect {:.2} ms  rollout {:.2} ms ({:.1} FPS)",
        report.speed.detect_ms, report.speed.rollout_step_ms, report.speed.rollout_fps
    ));
    if let Some(ret) = report.mpc_episode_return {
        out.human(format!("  axis 6 mpc       return {ret:.3}"));
    }
    out.human(format!("  fingerprint      {}", report.fingerprint));
    if let Some(ref out_path) = args.out {
        out.human(format!("  saved            {}", json::path(out_path)));
    }
    Ok(())
}

pub(super) fn verify_env_compat(
    env_name: &str,
    meta: &OmniWeightsMeta,
) -> Result<(folo_data::world::ActionSpace, Option<Vec<u32>>), CliError> {
    let want_continuous = meta.model.action.is_continuous();
    let env_cfg = EnvConfig {
        resolution: [64, 64],
        max_steps: 32,
        continuous: want_continuous.then_some(true),
        ..EnvConfig::default()
    };
    let env = create_env(env_name, env_cfg).map_err(|e| invalid_config(e.to_string()))?;
    let space = env.action_space();
    check_omni_action_space_compat(meta, &space, &format!("environment `{env_name}`"))?;
    let remap = build_class_remap(env_name, &meta.model)?;
    Ok((space, remap))
}

fn build_class_remap(
    env_name: &str,
    mcfg: &folo_omni::OmniModelConfig,
) -> Result<Option<Vec<u32>>, CliError> {
    let env_classes = env_entity_classes(env_name).ok_or_else(|| {
        invalid_config(format!("environment `{env_name}` has no registered entity classes"))
    })?;
    if env_classes.len() != mcfg.num_classes {
        return Err(invalid_config(format!(
            "environment `{env_name}` has {} entity classes ({env_classes:?}), but model has num_classes={}",
            env_classes.len(),
            mcfg.num_classes
        )));
    }
    if mcfg.class_names.is_empty() {
        return Ok(None);
    }
    if mcfg.class_names.len() != env_classes.len() {
        return Err(invalid_config(format!(
            "checkpoint class_names ({:?}) length does not match environment `{env_name}` classes ({env_classes:?})",
            mcfg.class_names
        )));
    }
    if mcfg.class_names.iter().map(String::as_str).eq(env_classes.iter().copied()) {
        return Ok(None);
    }
    let mut remap = Vec::with_capacity(env_classes.len());
    let mut used = vec![false; env_classes.len()];
    for ckpt_name in &mcfg.class_names {
        let Some(pos) = env_classes.iter().position(|&c| c == ckpt_name.as_str()) else {
            return Err(invalid_config(format!(
                "checkpoint class_names ({:?}) do not match environment `{env_name}` classes ({env_classes:?})",
                mcfg.class_names
            )));
        };
        if used[pos] {
            return Err(invalid_config(format!(
                "checkpoint class_names ({:?}) contain duplicate class `{ckpt_name}` for environment `{env_name}` ({env_classes:?})",
                mcfg.class_names
            )));
        }
        used[pos] = true;
        remap.push(pos as u32);
    }
    Ok(Some(remap))
}

pub(super) fn infer_compatible_env(
    meta: &OmniWeightsMeta,
) -> Result<(String, folo_data::world::ActionSpace, Option<Vec<u32>>), CliError> {
    let want_continuous = meta.model.action.is_continuous();
    let has_names = !meta.model.class_names.is_empty();
    let mut exact_match = None;
    let mut perm_match = None;
    let mut count_only_match = None;
    for &env_name in &ALL_ENV_NAMES {
        let env_cfg = EnvConfig {
            resolution: [64, 64],
            max_steps: 32,
            continuous: want_continuous.then_some(true),
            ..EnvConfig::default()
        };
        if let Ok(env) = create_env(env_name, env_cfg) {
            let space = env.action_space();
            if check_omni_action_space_compat(meta, &space, env_name).is_ok()
                && let Ok(remap) = build_class_remap(env_name, &meta.model)
            {
                if has_names {
                    if remap.is_none() {
                        exact_match = Some((env_name.to_string(), space, None));
                        break;
                    }
                    if perm_match.is_none() {
                        perm_match = Some((env_name.to_string(), space, remap));
                    }
                } else if count_only_match.is_none() {
                    count_only_match = Some((env_name.to_string(), space, None));
                }
            }
        }
    }
    exact_match.or(perm_match).or(count_only_match).ok_or_else(|| {
        invalid_config(format!(
            "no built-in environment matches model classes ({:?}, num_classes={}) and action {:?}",
            meta.model.class_names, meta.model.num_classes, meta.model.action
        ))
        .hint("pass `--env <ENV>` explicitly with a compatible built-in environment")
    })
}

pub(super) fn parse_stress_specs(specs: &[String]) -> Result<Vec<(String, u8)>, CliError> {
    if specs.is_empty() {
        return Ok(OmniBenchConfig::default().stress_conditions);
    }
    if specs.len() == 1 && specs[0].trim().eq_ignore_ascii_case("none") {
        return Ok(Vec::new());
    }
    let mut out = Vec::with_capacity(specs.len());
    for raw in specs {
        let trimmed = raw.trim();
        if trimmed.eq_ignore_ascii_case("none") {
            return Err(invalid_config("`--stress none` cannot be combined with other stress conditions"));
        }
        let (name_raw, sev) = match trimmed.split_once(':') {
            Some((n, s)) => {
                let sev = s.trim().parse::<u8>().map_err(|_| {
                    invalid_config(format!(
                        "invalid stress severity `{s}` in `--stress {raw}` (expected 1..=5)"
                    ))
                })?;
                (n.trim(), sev)
            }
            None => (trimmed, 3u8),
        };
        let normalized = name_raw.to_ascii_lowercase().replace('-', "_");
        let (cond, valid_sev) = validate_stress_condition(&normalized, sev).map_err(|_| {
            invalid_config(format!(
                "invalid --stress `{raw}` (supported conditions: {}, severity 1..=5)",
                SUPPORTED_STRESS_CONDITIONS.join(", ")
            ))
        })?;
        out.push((cond.as_str().to_string(), valid_sev));
    }
    Ok(out)
}

fn write_report_json(path: &Path, report: &folo_api::OmniEvalReport) -> Result<(), CliError> {
    ensure_parent_dir(path)?;
    let bytes = serde_json::to_vec_pretty(report)
        .map_err(|e| rt_err("internal", format!("failed to serialize OmniEvalReport: {e}")))?;
    let mut output = OutputFile::new_explicit("omni bench", path.to_path_buf())?;
    output.write_bytes(&bytes)?;
    output.publish()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_stress_specs_handles_default_none_aliases_and_errors() {
        assert_eq!(parse_stress_specs(&[]).unwrap().len(), 3);
        assert!(parse_stress_specs(&["none".into()]).unwrap().is_empty());
        assert_eq!(
            parse_stress_specs(&["occlusion:2".into(), "low-light".into(), "motion-blur:5".into()]).unwrap(),
            vec![("occlusion".into(), 2), ("low_light".into(), 3), ("motion_blur".into(), 5)]
        );
        for bad in ["bogus:3", "occlusion:0", "occlusion:6", "occlusion:abc"] {
            assert_eq!(parse_stress_specs(&[bad.into()]).unwrap_err().code, "invalid_config", "{bad}");
        }
    }
}
