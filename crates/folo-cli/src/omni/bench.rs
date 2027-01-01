//! `folo omni bench`: evaluate a `.folo` omni checkpoint across the 6-axis `folo-bench::omni`
//! benchmark suite, returning the structured [`folo_api::OmniEvalReport`].

use std::path::Path;
use std::time::Instant;

use folo_api::json;
use folo_bench::omni::{
    ALL_STRESS_CONDITIONS, CopyLastOmniEntry, DetectorTrackerOmniEntry, OmniBenchConfig, OmniBenchError,
    OmniEntry, PredictorFrameDetector, TrackerComparisonReport, evaluate_omni_entry,
    evaluate_tracker_comparison, validate_stress_condition,
};
use folo_core::{DType, Device};
use folo_data::world::{ALL_ENV_NAMES, EnvConfig, create_env, env_entity_classes};
use folo_nn::io::ModelFile;
use folo_omni::{OmniModel, OmniTrackConfig, OmniWeightsMeta};
use folo_vision::nms::NmsConfig;
use folo_vision::track::TrackConfig;
use folo_vision::{Detector, PredictConfig, Predictor};
use folo_world::SampleConfig;

use crate::bench::rt_err;
use crate::cli::{OmniBenchArgs, OmniBenchBaselineArg};
use crate::output::{CliError, Out};
use crate::world::rollout::{
    check_new_out_file, check_opt_paths, check_pos_all, check_unit_all, fmt_opt, write_pretty_json_atomic,
};
use crate::world::{device_label, invalid_config, resolve_world_device, solver_name, validate_env_name};

use super::bench_entry::FoloOmniBenchEntry;
use super::{
    check_omni_action_space_compat, entry_name_for, load_omni_model, model_size_u32, omni_error,
    with_omni_model,
};

pub(super) fn bench(args: OmniBenchArgs, out: Out) -> Result<(), CliError> {
    check_opt_paths(&[("--vae", args.vae.as_deref()), ("--detector", args.detector.as_deref())])?;
    check_pos_all(&[("--episodes", args.episodes), ("--horizon", args.horizon)])?;
    check_pos_all(&[("--denoise-steps", args.denoise_steps)])?;
    check_unit_all(&[("--conf", args.conf), ("--iou", args.iou)])?;
    invalid_if!(
        args.detector.is_some() && args.baseline != OmniBenchBaselineArg::Tracker,
        "--detector can only be used with `--baseline tracker`"
    );
    check_new_out_file(args.out.as_deref(), "pick a new --out JSON path, or delete the existing file first")?;

    let stress_conditions = parse_stress_specs(&args.stress)?;
    let explicit_env = args.env.as_deref().map(validate_env_name).transpose()?;
    let device = resolve_world_device("omni bench", &args.device)?;
    let (loaded, meta) = load_omni_model(&args.model, args.vae.as_deref(), device, "omni bench")?;
    with_omni_model!(loaded, |model| {
        bench_with_model(model, meta, args, stress_conditions, explicit_env, device, out)
    })
}

fn bench_with_model<M: OmniModel + 'static>(
    model: M,
    meta: OmniWeightsMeta,
    args: OmniBenchArgs,
    stress_conditions: Vec<(String, u8)>,
    explicit_env: Option<String>,
    device: Device,
    out: Out,
) -> Result<(), CliError> {
    let (env_name, action_space, class_remap) = resolve_bench_env(explicit_env, &meta)?;
    let continuous = meta.model.action.is_continuous();

    let solver = args.solver.map_or(meta.default_solver, |s| s.to_solver());
    let denoise_steps = args.denoise_steps.unwrap_or(meta.default_denoise_steps);
    let sample_cfg = SampleConfig::new(solver, denoise_steps);
    let nms = NmsConfig { conf: args.conf, iou: args.iou, ..NmsConfig::default() };
    let entry_name = entry_name_for(&args.model, &meta);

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
    let emit_eval = |report: &folo_api::OmniEvalReport, secs: f64| {
        print_single_report(
            out,
            &meta,
            &env_name,
            device,
            solver,
            denoise_steps,
            secs,
            report,
            args.out.as_deref(),
        );
    };
    if args.baseline == OmniBenchBaselineArg::None {
        let report = evaluate_omni_entry(&bench_cfg, &mut entry).map_err(map_bench_err)?;
        let secs = t0.elapsed().as_secs_f64();
        emit_report_json(out, args.out.as_deref(), &report)?;
        emit_eval(&report, secs);
        return Ok(());
    }

    let comparison = match args.baseline {
        OmniBenchBaselineArg::None => unreachable!(),
        OmniBenchBaselineArg::CopyLast => {
            let mut base = CopyLastOmniEntry::new();
            evaluate_tracker_comparison(&mut entry, &mut base, &bench_cfg).map_err(map_bench_err)?
        }
        OmniBenchBaselineArg::Tracker => {
            let tcfg = aligned_bench_track_config(args.conf);
            entry
                .enable_tracker(OmniTrackConfig { track: tcfg.clone(), ..OmniTrackConfig::default() })
                .map_err(|e| omni_error("omni bench", e))?;
            macro_rules! run_tracker {
                ($name:expr, $det:expr) => {{
                    let mut base = DetectorTrackerOmniEntry::new($name, $det)
                        .with_track_config(tcfg)
                        .map_err(map_bench_err)?;
                    evaluate_tracker_comparison(&mut entry, &mut base, &bench_cfg).map_err(map_bench_err)?
                }};
            }
            if let Some(ref det_path) = args.detector {
                let (det_name, det) =
                    load_external_detector(det_path, &env_name, device, args.conf, args.iou)?;
                run_tracker!(det_name, det)
            } else {
                let det_name = format!("{}+bytetrack", entry.name());
                run_tracker!(det_name, entry.static_frame_detector())
            }
        }
    };
    let secs = t0.elapsed().as_secs_f64();
    emit_report_json(out, args.out.as_deref(), &comparison)?;
    emit_eval(&comparison.omni.report, secs);
    print_comparison_table(out, &comparison);
    Ok(())
}

fn emit_report_json(out: Out, path: Option<&Path>, report: &impl serde::Serialize) -> Result<(), CliError> {
    if let Some(path) = path {
        write_pretty_json_atomic("omni bench", path, report, "report JSON", false)?;
    }
    out.record(report);
    Ok(())
}

/// Report invalid benchmark settings separately from runtime failures.
pub(super) fn map_bench_err(e: OmniBenchError) -> CliError {
    match e {
        OmniBenchError::Config(m) => invalid_config(m),
        other => rt_err("internal", other.to_string()),
    }
}

/// Resolve an explicit or inferred environment, its action space and the class mapping.
pub(super) fn resolve_bench_env(
    explicit_env: Option<String>,
    meta: &OmniWeightsMeta,
) -> Result<(String, folo_data::world::ActionSpace, Option<Vec<u32>>), CliError> {
    match explicit_env {
        Some(id) => {
            let (sp, rm) = verify_env_compat(&id, meta)?;
            Ok((id, sp, rm))
        }
        None => infer_compatible_env(meta),
    }
}

fn aligned_bench_track_config(conf: f32) -> TrackConfig {
    let mut tcfg = TrackConfig::default();
    if conf > tcfg.low_thresh {
        tcfg.low_thresh = conf;
        tcfg.high_thresh = tcfg.high_thresh.max(conf);
        tcfg.new_track_thresh = tcfg.new_track_thresh.max(tcfg.high_thresh);
    }
    tcfg
}

fn load_external_detector(
    path: &Path,
    env_name: &str,
    device: Device,
    conf: f32,
    iou: f32,
) -> Result<(String, PredictorFrameDetector), CliError> {
    let resolved = crate::weights::resolve(path)?;
    let file = ModelFile::open(&resolved).map_err(|e| crate::engine::weights_error("omni bench", path, e))?;
    let det_model = Detector::from_file_for_inference(&file, device, DType::F32)
        .map_err(|e| crate::engine::engine_error("omni bench", e.into()))?;
    let remap =
        build_env_class_remap(ClassSource::Detector, env_name, det_model.classes(), det_model.num_classes())?;
    let pcfg = PredictConfig { imgsz: det_model.imgsz(), conf, iou, ..PredictConfig::default() };
    let predictor = Predictor::from_detector(det_model, pcfg)
        .map_err(|e| crate::engine::engine_error("omni bench", e))?;
    let mut adapter = PredictorFrameDetector::new(predictor);
    if let Some(map) = remap {
        adapter = adapter.with_class_remap(map);
    }
    let stem = path.file_stem().map_or_else(|| "detector".into(), |s| s.to_string_lossy().into_owned());
    Ok((format!("{stem}+bytetrack"), adapter))
}

fn probe_env_cfg(want_continuous: bool) -> EnvConfig {
    EnvConfig {
        resolution: [64, 64],
        max_steps: 32,
        continuous: want_continuous.then_some(true),
        ..EnvConfig::default()
    }
}

enum ClassSource {
    Detector,
    Checkpoint,
}

fn build_env_class_remap(
    source: ClassSource,
    env_name: &str,
    classes: &[String],
    num_classes: usize,
) -> Result<Option<Vec<u32>>, CliError> {
    let env_classes = env_entity_classes(env_name).ok_or_else(|| {
        invalid_config(format!("environment `{env_name}` has no registered entity classes"))
    })?;
    let count = env_classes.len();
    if num_classes != count {
        return Err(invalid_config(match source {
            ClassSource::Detector => format!(
                "--detector has num_classes={num_classes}, but environment `{env_name}` has {count} ({env_classes:?})"
            ),
            ClassSource::Checkpoint => format!(
                "environment `{env_name}` has {count} entity classes ({env_classes:?}), but model has num_classes={num_classes}"
            ),
        }));
    }
    if classes.is_empty() || classes.iter().map(String::as_str).eq(env_classes.iter().copied()) {
        return Ok(None);
    }
    if classes.len() != count {
        return Err(invalid_config(match source {
            ClassSource::Detector => format!(
                "--detector has {} classes ({classes:?}), but environment `{env_name}` has {count} ({env_classes:?})",
                classes.len()
            ),
            ClassSource::Checkpoint => format!(
                "checkpoint class_names ({classes:?}) length does not match environment `{env_name}` classes ({env_classes:?})"
            ),
        }));
    }
    let label = match source {
        ClassSource::Detector => "--detector classes",
        ClassSource::Checkpoint => "checkpoint class_names",
    };
    let mut remap = Vec::with_capacity(env_classes.len());
    let mut used = vec![false; env_classes.len()];
    for name in classes {
        let Some(pos) = env_classes.iter().position(|&c| c == name.as_str()) else {
            return Err(invalid_config(format!(
                "{label} ({classes:?}) do not match environment `{env_name}` classes ({env_classes:?})"
            )));
        };
        if used[pos] {
            return Err(invalid_config(match source {
                ClassSource::Detector => {
                    format!("--detector classes ({classes:?}) contain duplicate `{name}`")
                }
                ClassSource::Checkpoint => format!(
                    "checkpoint class_names ({classes:?}) contain duplicate class `{name}` for environment `{env_name}` ({env_classes:?})"
                ),
            }));
        }
        used[pos] = true;
        remap.push(pos as u32);
    }
    Ok(Some(remap))
}

#[allow(clippy::too_many_arguments)]
fn print_single_report(
    out: Out,
    meta: &OmniWeightsMeta,
    env_name: &str,
    device: Device,
    solver: folo_world::OdeSolver,
    denoise_steps: usize,
    secs: f64,
    report: &folo_api::OmniEvalReport,
    out_path: Option<&Path>,
) {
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
    for (tag, rows) in
        [("axis 2 stress  ", &report.stress_detection), ("axis 2b passive", &report.passive_stress_detection)]
    {
        for st in rows {
            out.human(format!(
                "  {tag}  {}:{}  temporal mAP50 {:.3}  delta {}  R {:.3}",
                st.condition,
                st.severity,
                st.temporal_map50,
                fmt_opt(st.recovery_delta_map50, |d| format!("{d:+.3}")),
                st.recall,
            ));
        }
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
            let act_str = match (aw.action_forecast_accuracy, aw.action_forecast_mae) {
                (Some(acc), _) => format!("  ActAcc {acc:.3}"),
                (None, Some(mae)) => format!("  ActMAE {mae:.3}"),
                (None, None) => String::new(),
            };
            out.human(format!(
                "  axis 3b world    PSNR1 {}  dCopyLast {}  SSIM1 {:.3}  OracleGap(h1 {}, mean {}){act_str}",
                fmt_opt(aw.psnr_1, |v| format!("{v:.2} dB")),
                fmt_opt(aw.copy_last_delta_psnr, |v| format!("{v:+.2} dB")),
                aw.ssim_1,
                fmt_opt(aw.oracle_gap_map50_h1, |v| format!("{v:+.3}")),
                fmt_opt(aw.oracle_gap_map50_mean, |v| format!("{v:+.3}")),
            ));
        }
    }
    out.human(format!(
        "  axis 4 world     PSNR1 {}  SSIM1 {:.3}  ACS {}  ObjACS {}",
        fmt_opt(report.world.psnr_1, |v| format!("{v:.2} dB")),
        report.world.ssim_1,
        fmt_opt(report.world.acs_accuracy, |v| format!("{v:.3}")),
        fmt_opt(report.world.object_acs_accuracy, |v| format!("{v:.3}")),
    ));
    out.human(format!(
        "  axis 5 speed     detect {:.2} ms  rollout {:.2} ms ({:.1} FPS)",
        report.speed.detect_ms, report.speed.rollout_step_ms, report.speed.rollout_fps
    ));
    if let Some(ret) = report.mpc_episode_return {
        out.human(format!("  axis 6 mpc       return {ret:.3}"));
    }
    out.human(format!("  fingerprint      {}", report.fingerprint));
    if let Some(p) = out_path {
        out.human(format!("  saved            {}", json::path(p)));
    }
}

fn print_comparison_table(out: Out, cmp: &TrackerComparisonReport) {
    let (o, b, d) = (&cmp.omni, &cmp.baseline, &cmp.delta);
    let opt = |v: Option<f64>| v.map_or_else(|| "   n/a".into(), |x| format!("{x:6.3}"));
    let opt_d = |v: Option<f64>| v.map_or_else(|| "   n/a".into(), |x| format!("{x:+6.3}"));
    let opt_u = |v: Option<u64>| v.map_or_else(|| "   n/a".into(), |x| format!("{x:8}"));
    let opt_i = |v: Option<i64>| v.map_or_else(|| "   n/a".into(), |x| format!("{x:+8}"));
    out.human(format!("  head-to-head     {} vs {}", o.entry_name, b.entry_name));
    out.human(format!("  {:<24} {:>8} {:>8} {:>8}", "metric", "omni", "baseline", "delta"));
    for (label, ov, bv, dv) in [
        ("clean mAP50", o.clean_map50, b.clean_map50, d.clean_map50),
        (
            "alt occlusion mAP50",
            o.alternating_occlusion_map50,
            b.alternating_occlusion_map50,
            d.alternating_occlusion_map50,
        ),
        (
            "sust occlusion mAP50",
            o.sustained_occlusion_map50,
            b.sustained_occlusion_map50,
            d.sustained_occlusion_map50,
        ),
        (
            "forecast linear mAP50",
            o.forecast_split.linear_map50,
            b.forecast_split.linear_map50,
            d.linear_forecast_map50,
        ),
        (
            "forecast nonlin mAP50",
            o.forecast_split.nonlinear_map50,
            b.forecast_split.nonlinear_map50,
            d.nonlinear_forecast_map50,
        ),
    ] {
        out.human(format!("  {label:<24} {ov:>8.3} {bv:>8.3} {dv:>+8.3}"));
    }
    let (ot, bt) = (o.tracking_identity.as_ref(), b.tracking_identity.as_ref());
    for (label, ov, bv, dv) in [
        ("object ACS", opt(o.object_acs_accuracy), opt(b.object_acs_accuracy), opt_d(d.object_acs_accuracy)),
        ("track IDF1", opt(ot.map(|t| t.idf1)), opt(bt.map(|t| t.idf1)), opt_d(d.idf1)),
        (
            "track ID switches",
            opt_u(ot.map(|t| t.id_switches)),
            opt_u(bt.map(|t| t.id_switches)),
            opt_i(d.id_switches),
        ),
        (
            "post-occ re-ID",
            opt(ot.and_then(|t| t.post_occlusion_reid)),
            opt(bt.and_then(|t| t.post_occlusion_reid)),
            opt_d(d.post_occlusion_reid),
        ),
    ] {
        out.human(format!("  {label:<24} {ov:>8} {bv:>8} {dv:>8}"));
    }
}

/// Check the checkpoint against an environment and return its action space and class remapping.
pub(super) fn verify_env_compat(
    env_name: &str,
    meta: &OmniWeightsMeta,
) -> Result<(folo_data::world::ActionSpace, Option<Vec<u32>>), CliError> {
    let env = create_env(env_name, probe_env_cfg(meta.model.action.is_continuous()))
        .map_err(|e| invalid_config(e.to_string()))?;
    let space = env.action_space();
    check_omni_action_space_compat(meta, &space, &format!("environment `{env_name}`"))?;
    let remap = build_env_class_remap(
        ClassSource::Checkpoint,
        env_name,
        &meta.model.class_names,
        meta.model.num_classes,
    )?;
    Ok((space, remap))
}

pub(super) fn infer_compatible_env(
    meta: &OmniWeightsMeta,
) -> Result<(String, folo_data::world::ActionSpace, Option<Vec<u32>>), CliError> {
    let env_cfg = probe_env_cfg(meta.model.action.is_continuous());
    let has_names = !meta.model.class_names.is_empty();
    let (mut exact_match, mut perm_match, mut count_only_match) = (None, None, None);
    for &env_name in &ALL_ENV_NAMES {
        if let Ok(env) = create_env(env_name, env_cfg.clone()) {
            let space = env.action_space();
            if check_omni_action_space_compat(meta, &space, env_name).is_ok()
                && let Ok(remap) = build_env_class_remap(
                    ClassSource::Checkpoint,
                    env_name,
                    &meta.model.class_names,
                    meta.model.num_classes,
                )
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
        invalid_if!(
            trimmed.eq_ignore_ascii_case("none"),
            "`--stress none` cannot be combined with other stress conditions"
        );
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
                ALL_STRESS_CONDITIONS.join(", ")
            ))
        })?;
        out.push((cond.as_str().to_string(), valid_sev));
    }
    Ok(out)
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
