//! `folo world eval` (`WorldEvaluator`) and `folo world bench` (4-axis `folo-bench::world` suite).

use std::time::Instant;

use folo_api::json;
use folo_bench::world::{
    WorldBenchConfig, WorldBenchError, WorldBenchSummary, WorldEntry, WorldRolloutContext,
    WorldStepPrediction, evaluate_world_suite,
};
use folo_data::Split;
use folo_data::world::{Action, ENV_NAMES, EnvConfig, WorldDataset, create_env};
use folo_world::{
    FlowWorldModel, LatentFlowWorldModel, RolloutEngine, SampleConfig, WorldEvalConfig, WorldEvalResult,
    WorldEvaluator, WorldModel, WorldWeightsMeta,
};
use serde_json::json;

use crate::bench::rt_err;
use crate::cli::{SplitArg, WorldBenchArgs, WorldEvalArgs, bounds};
use crate::output::{CliError, Out};

use super::vae::load_world_vae_model;
use super::{
    check_action_space_compat, device_label, format_schedule, invalid_config, load_world_model,
    normalize_zero, open_world_dataset, parse_schedule, resolve_world_device, solver_name,
    validate_bench_env_name, validate_env_name, world_error,
};

// ---- eval --------------------------------------------------------------------------------------------------------

pub(super) fn eval(args: WorldEvalArgs, out: Out) -> Result<(), CliError> {
    if !bounds::POSITIVE_INT.contains_u64(args.horizon as u64) {
        return Err(invalid_config("--horizon must be at least 1"));
    }
    if !bounds::POSITIVE_INT.contains_u64(args.episodes as u64) {
        return Err(invalid_config("--episodes must be at least 1"));
    }
    if !bounds::POSITIVE_INT.contains_u64(args.eval_batch_size as u64) {
        return Err(invalid_config("--eval-batch-size must be at least 1"));
    }
    if let Some(steps) = args.denoise_steps
        && !bounds::POSITIVE_INT.contains_u64(steps as u64)
    {
        return Err(invalid_config("--denoise-steps must be at least 1"));
    }
    let schedule = parse_schedule(&args.schedule)?;
    if !bounds::NON_NEGATIVE_FLOAT.contains_f64(f64::from(args.cfg)) {
        return Err(invalid_config(format!("--cfg must be finite and >= 0, got {}", args.cfg)));
    }
    if !bounds::UNIT_INTERVAL.contains_f64(f64::from(args.cfg_rescale)) {
        return Err(invalid_config(format!(
            "--cfg-rescale must be finite in 0..=1, got {}",
            args.cfg_rescale
        )));
    }
    let env_name = args.env.as_deref().map(validate_env_name).transpose()?;

    let device = resolve_world_device("world eval", &args.device)?;
    let (model, meta) = load_world_model(&args.model, device)?;
    let solver = args.solver.map_or(meta.default_solver, |s| s.to_solver());
    let denoise_steps = args.denoise_steps.unwrap_or(meta.default_denoise_steps);
    let sample = SampleConfig::new(solver, denoise_steps)
        .with_cfg_scale(normalize_zero(args.cfg))
        .with_schedule(schedule)
        .with_cfg_rescale(normalize_zero(args.cfg_rescale));
    let eval_cfg = WorldEvalConfig {
        sample,
        horizon: args.horizon,
        max_episodes: args.episodes,
        counterfactual_pairs: args.episodes.min(4),
        counterfactual_horizon: args.horizon.min(4),
        entity_color_tol: 36,
        seed: args.seed,
        eval_batch_size: args.eval_batch_size,
    };

    let t0 = Instant::now();
    let (source_kind, split_name, res) = match (meta.model.latent_space, args.vae.as_deref()) {
        (true, None) => {
            return Err(invalid_config(format!(
                "{} is a latent-space world model (latent_channels={}) and requires `--vae <PATH>`",
                json::path(&args.model),
                meta.model.latent_channels,
            ))
            .hint("pass `--vae <PATH>` pointing to the matching `.folo` WorldVae weights"));
        }
        (false, Some(_)) => {
            return Err(invalid_config(format!(
                "{} is a pixel-space world model and cannot be paired with `--vae`",
                json::path(&args.model),
            ))
            .hint("omit `--vae` when evaluating a pixel-space world model"));
        }
        (true, Some(vae_path)) => {
            let (vae, _) = load_world_vae_model(vae_path, device)?;
            let latent_model =
                LatentFlowWorldModel::new(model, vae).map_err(|e| world_error("world eval", e))?;
            let mut engine = RolloutEngine::new(latent_model, sample, args.seed)
                .map_err(|e| world_error("world eval", e))?;
            run_eval(&mut engine, &meta, &args, env_name.as_deref(), &eval_cfg)?
        }
        (false, None) => {
            let mut engine =
                RolloutEngine::new(model, sample, args.seed).map_err(|e| world_error("world eval", e))?;
            run_eval(&mut engine, &meta, &args, env_name.as_deref(), &eval_cfg)?
        }
    };
    let secs = t0.elapsed().as_secs_f64();

    out.record(&json!({
        "model": json::path(&args.model),
        "vae": args.vae.as_deref().map(json::path),
        "latent_space": meta.model.latent_space,
        "scale": meta.model.scale.as_str(),
        "source": source_kind,
        "data": args.data.as_deref().map(json::path),
        "split": split_name,
        "env": env_name,
        "device": device_label(device),
        "solver": solver_name(solver),
        "denoise_steps": denoise_steps,
        "schedule": format_schedule(sample.schedule),
        "cfg": sample.cfg_scale,
        "cfg_rescale": sample.cfg_rescale,
        "eval_batch_size": eval_cfg.eval_batch_size,
        "horizon": args.horizon,
        "episodes": res.episodes_evaluated,
        "seed": args.seed,
        "report": res.report,
        "mean_centroid_err_px": res.mean_centroid_err_px,
        "entity_presence_recall": res.entity_presence_recall,
        "mean_motion_delta_error": res.mean_motion_delta_error,
        "seconds": secs,
    }));

    let r = &res.report;
    let psnr1 = r.psnr_1step.map_or_else(|| "n/a".into(), |v| format!("{v:.2} dB"));
    let cl_delta = r.copy_last_delta_psnr.map_or_else(|| "n/a".into(), |v| format!("{v:+.2} dB"));
    out.human(format!(
        "world eval  {}  ({source_kind}, {}, {}x{}, {} {} steps) in {secs:.2}s",
        meta.model.scale.as_str(),
        device_label(device),
        meta.model.image_size[0],
        meta.model.image_size[1],
        solver_name(solver),
        denoise_steps,
    ));
    out.human(format!("  1-step   PSNR {psnr1}   SSIM {:.3}   vs copy-last {cl_delta}", r.ssim_1step));
    out.human(format!(
        "  ACS      acc {:.3}   div {:.4}   motion_err {:.4}   speed {:.2} ms/step ({:.1} FPS)",
        r.acs_acc, r.acs_div, res.mean_motion_delta_error, r.step_ms, r.fps
    ));
    if res.mean_centroid_err_px.is_some() || res.entity_presence_recall.is_some() {
        let ce = res.mean_centroid_err_px.map_or_else(|| "n/a".into(), |v| format!("{v:.2} px"));
        let vis = res.entity_presence_recall.map_or_else(|| "n/a".into(), |v| format!("{v:.3}"));
        out.human(format!("  entity   centroid_err {ce}   presence_recall {vis}"));
    }
    if r.reward_mae.is_some() || r.done_f1.is_some() {
        let rm = r.reward_mae.map_or_else(|| "n/a".into(), |v| format!("{v:.4}"));
        let df = r.done_f1.map_or_else(|| "n/a".into(), |v| format!("{v:.3}"));
        out.human(format!("  heads    reward_mae {rm}   done_f1 {df}"));
    }
    if !r.rollout.is_empty() {
        out.human(format!("  {:>7} {:>8} {:>7} {:>9} {:>9}", "horizon", "PSNR", "SSIM", "MSE", "delta_L1"));
        for h in &r.rollout {
            let p = h.psnr.map_or_else(|| "n/a".into(), |v| format!("{v:.2}"));
            out.human(format!(
                "  {:>7} {:>8} {:>7.3} {:>9.5} {:>9.4}",
                h.horizon, p, h.ssim, h.mse, h.delta_l1
            ));
        }
    }
    Ok(())
}

fn run_eval<W: WorldModel>(
    engine: &mut RolloutEngine<W>,
    meta: &WorldWeightsMeta,
    args: &WorldEvalArgs,
    env_name: Option<&str>,
    eval_cfg: &WorldEvalConfig,
) -> Result<(&'static str, Option<String>, WorldEvalResult), CliError> {
    if let Some(ref data_path) = args.data {
        let loaded = open_world_dataset(data_path)?;
        let split_arg = args.split.unwrap_or(SplitArg::Val);
        let split: Split = split_arg.into();
        let split_ds = loaded.split(split);
        if split_ds.is_empty() {
            return Err(rt_err(
                "invalid_dataset",
                format!("split `{split}` in {} has no episodes", json::path(data_path)),
            )
            .hint("pass `--split train` or generate a dataset with a non-empty validation split"));
        }
        check_action_space_compat(meta, split_ds.action_space(), "dataset")?;
        let r = WorldEvaluator::evaluate_dataset(engine, split_ds, eval_cfg)
            .map_err(|e| world_error("world eval", e))?;
        Ok(("dataset", Some(split.to_string()), r))
    } else {
        let env_id = env_name.expect("clap group requires --data or --env");
        let env_cfg = EnvConfig {
            resolution: meta.model.image_size,
            fps: 15.0,
            max_steps: u32::try_from(meta.model.context_len.saturating_add(args.horizon).saturating_add(64))
                .unwrap_or(u32::MAX),
            continuous: Some(meta.model.action.is_continuous()),
        };
        let probe = create_env(env_id, env_cfg.clone()).map_err(|e| invalid_config(e.to_string()))?;
        check_action_space_compat(meta, &probe.action_space(), &format!("environment `{env_id}`"))?;
        drop(probe);
        let r = WorldEvaluator::evaluate_env(engine, env_id, env_cfg, eval_cfg)
            .map_err(|e| world_error("world eval", e))?;
        Ok(("env", None, r))
    }
}

// ---- bench -------------------------------------------------------------------------------------------------------

struct FlowWorldBenchEntry {
    name: String,
    engine: RolloutEngine<FlowWorldModel>,
    seed: u64,
    total_step_ms: f64,
    total_steps: u64,
}

impl FlowWorldBenchEntry {
    fn step_ms(&self) -> f64 {
        if self.total_steps == 0 { 0.0 } else { self.total_step_ms / self.total_steps as f64 }
    }

    fn fps(&self) -> f64 {
        let ms = self.step_ms();
        if ms > 0.0 { 1000.0 / ms } else { 0.0 }
    }
}

impl WorldEntry for FlowWorldBenchEntry {
    fn name(&self) -> &str {
        &self.name
    }

    fn reset(&mut self, ctx: &WorldRolloutContext) -> folo_bench::world::Result<()> {
        self.engine
            .reset_frames_with_actions(
                &ctx.context_frames,
                &ctx.context_actions,
                Some(self.seed ^ ctx.episode_seed),
            )
            .map_err(|e| WorldBenchError::Entry(e.to_string()))
    }

    fn step(&mut self, action: &Action) -> folo_bench::world::Result<WorldStepPrediction> {
        let t0 = Instant::now();
        let out = self.engine.step(action).map_err(|e| WorldBenchError::Entry(e.to_string()))?;
        let frame = out.frame_image().map_err(|e| WorldBenchError::Entry(e.to_string()))?;
        let reward = out.reward().map_err(|e| WorldBenchError::Entry(e.to_string()))?;
        let done = out.done().map_err(|e| WorldBenchError::Entry(e.to_string()))?;
        self.total_step_ms += t0.elapsed().as_secs_f64() * 1000.0;
        self.total_steps += 1;
        Ok(WorldStepPrediction { frame, reward, done })
    }
}

pub(super) fn bench(args: WorldBenchArgs, out: Out) -> Result<(), CliError> {
    if !bounds::POSITIVE_INT.contains_u64(u64::from(args.horizon)) {
        return Err(invalid_config("--horizon must be at least 1"));
    }
    if !bounds::POSITIVE_INT.contains_u64(u64::from(args.episodes)) {
        return Err(invalid_config("--episodes must be at least 1"));
    }
    if let Some(steps) = args.denoise_steps
        && !bounds::POSITIVE_INT.contains_u64(steps as u64)
    {
        return Err(invalid_config("--denoise-steps must be at least 1"));
    }
    if !bounds::NON_NEGATIVE_FLOAT.contains_f64(f64::from(args.cfg)) {
        return Err(invalid_config(format!("--cfg must be finite and >= 0, got {}", args.cfg)));
    }

    let explicit_envs: Vec<String> =
        args.envs.iter().map(|e| validate_bench_env_name(e)).collect::<Result<_, _>>()?;
    let device = resolve_world_device("world bench", &args.device)?;
    let (model, meta) = load_world_model(&args.model, device)?;

    let envs = if explicit_envs.is_empty() {
        infer_compatible_envs(&meta)?
    } else {
        for env_name in &explicit_envs {
            check_env_action_compat(env_name, &meta)?;
        }
        explicit_envs
    };

    let solver = args.solver.map_or(meta.default_solver, |s| s.to_solver());
    let denoise_steps = args.denoise_steps.unwrap_or(meta.default_denoise_steps);
    let sample = SampleConfig::new(solver, denoise_steps).with_cfg_scale(args.cfg);
    let engine = RolloutEngine::new(model, sample, args.seed).map_err(|e| world_error("world bench", e))?;
    let entry_name = args
        .model
        .file_stem()
        .map_or_else(|| meta.model.scale.as_str().to_string(), |s| s.to_string_lossy().into_owned());
    let mut entry =
        FlowWorldBenchEntry { name: entry_name, engine, seed: args.seed, total_step_ms: 0.0, total_steps: 0 };

    let bench_cfg = WorldBenchConfig {
        envs,
        resolution: meta.model.image_size,
        context_len: meta.model.context_len as u32,
        horizon: args.horizon,
        episodes_per_env: args.episodes,
        counterfactual_pairs: args.episodes.min(4),
        counterfactual_horizon: args.horizon.min(8),
        seed: args.seed,
        continuous: Some(meta.model.action.is_continuous()),
        ..WorldBenchConfig::default()
    };

    let t0 = Instant::now();
    let report = evaluate_world_suite(&bench_cfg, &mut entry).map_err(|e| match e {
        WorldBenchError::Config(m) => invalid_config(m),
        other => rt_err("internal", other.to_string()),
    })?;
    let secs = t0.elapsed().as_secs_f64();
    let (composite, axes) = composite_score(&report.summary);
    let step_ms = entry.step_ms();
    let fps = entry.fps();
    let fingerprint = report.fingerprint();
    let config_fingerprint = report.config_fingerprint();

    out.record(&json!({
        "model": json::path(&args.model),
        "scale": meta.model.scale.as_str(),
        "device": device_label(device),
        "solver": solver_name(solver),
        "denoise_steps": denoise_steps,
        "cfg": args.cfg,
        "composite_score": composite,
        "axes": axes,
        "step_ms": step_ms,
        "fps": fps,
        "fingerprint": fingerprint,
        "config_fingerprint": config_fingerprint,
        "report": report,
        "seconds": secs,
    }));

    out.human(format!(
        "world bench  {}  score {:.1}/100  ({}x{}, {}, {} {} steps)  {:.2} ms/step ({:.1} FPS)  in {secs:.2}s",
        meta.model.scale.as_str(),
        composite,
        meta.model.image_size[0],
        meta.model.image_size[1],
        device_label(device),
        solver_name(solver),
        denoise_steps,
        step_ms,
        fps,
    ));
    let s = &report.summary;
    out.human(format!(
        "  axis 1 horizon   PSNR {:.2} dB (vs copy-last {:+.2} dB)  SSIM {:.3}  L1 {:.4}  motion_err {:.4}",
        s.mean_psnr, s.mean_copy_last_delta_psnr, s.mean_ssim, s.mean_l1, s.mean_motion_delta_error
    ));
    out.human(format!(
        "  axis 2 ACS       acc {}  div {:.4}  gt_div {:.4}  ratio {:.3}",
        s.acs_accuracy.map_or_else(|| "n/a".into(), |v| format!("{v:.3}")),
        s.acs_divergence,
        s.gt_divergence,
        s.divergence_ratio,
    ));
    out.human(format!(
        "  axis 3 entity    presence_f1 {:.3}  centroid_err {}  tracked {}",
        s.presence_accuracy,
        s.mean_centroid_err_px.map_or_else(|| "n/a".into(), |v| format!("{v:.2} px")),
        s.tracked_samples,
    ));
    if s.reward_mae.is_some() || s.done_f1.is_some() {
        out.human(format!(
            "  axis 4 heads     reward_mae {}  done_f1 {}",
            s.reward_mae.map_or_else(|| "n/a".into(), |v| format!("{v:.4}")),
            s.done_f1.map_or_else(|| "n/a".into(), |v| format!("{v:.3}")),
        ));
    } else {
        out.human("  axis 4 heads     n/a (model has no reward/done heads)");
    }
    out.human(format!("  fingerprint      {fingerprint}"));
    Ok(())
}

fn infer_compatible_envs(meta: &WorldWeightsMeta) -> Result<Vec<String>, CliError> {
    let continuous = Some(meta.model.action.is_continuous());
    let mut matched = Vec::new();
    for env_name in ENV_NAMES {
        let cfg = EnvConfig { resolution: [64, 64], max_steps: 32, continuous, ..EnvConfig::default() };
        if let Ok(env) = create_env(env_name, cfg)
            && check_action_space_compat(meta, &env.action_space(), env_name).is_ok()
        {
            matched.push(env_name.to_string());
        }
    }
    if matched.is_empty() {
        return Err(invalid_config(format!(
            "no built-in environment matches model action space {:?}",
            meta.action_space.as_ref().map(super::describe_action_space).unwrap_or_else(|| format!("{:?}", meta.model.action))
        ))
        .hint("4-axis benchmark envs support discrete(9)=arena, discrete(3)=breakout, discrete(5)=drive, continuous(2)=arena/drive, continuous(1)=breakout; use `folo world eval --env <ENV>` for arcade/3D environments"));
    }
    Ok(matched)
}

fn check_env_action_compat(env_name: &str, meta: &WorldWeightsMeta) -> Result<(), CliError> {
    let cfg = EnvConfig {
        resolution: [64, 64],
        max_steps: 32,
        continuous: Some(meta.model.action.is_continuous()),
        ..EnvConfig::default()
    };
    let env = create_env(env_name, cfg).map_err(|e| invalid_config(e.to_string()))?;
    check_action_space_compat(meta, &env.action_space(), &format!("environment `{env_name}`")).map_err(|e| {
        e.hint(
            "pass a compatible `--envs` list or omit `--envs` to infer compatible environments automatically",
        )
    })
}

/// Deterministic 0..=100 composite score over the 4 benchmark axes.
fn composite_score(s: &WorldBenchSummary) -> (f64, serde_json::Value) {
    let psnr_norm = ((s.mean_psnr - 10.0) / 30.0).clamp(0.0, 1.0);
    let ssim_norm = s.mean_ssim.clamp(0.0, 1.0);
    let axis_horizon = 0.5 * psnr_norm + 0.5 * ssim_norm;

    let axis_acs = {
        let acc = s.acs_accuracy.unwrap_or(0.0).clamp(0.0, 1.0);
        let div = s.divergence_ratio.clamp(0.0, 1.0);
        0.7 * acc + 0.3 * div
    };

    let axis_entity = {
        let pres = s.presence_accuracy.clamp(0.0, 1.0);
        let loc = s.mean_centroid_err_px.map_or(0.0, |e| (1.0 / (1.0 + e.max(0.0) / 8.0)).clamp(0.0, 1.0));
        0.5 * pres + 0.5 * loc
    };

    let axis_heads = match (s.reward_mae, s.done_f1) {
        (Some(mae), Some(f1)) => Some(0.5 * (1.0 / (1.0 + mae.max(0.0))) + 0.5 * f1.clamp(0.0, 1.0)),
        (Some(mae), None) => Some(1.0 / (1.0 + mae.max(0.0))),
        (None, Some(f1)) => Some(f1.clamp(0.0, 1.0)),
        (None, None) => None,
    };

    let raw = match axis_heads {
        Some(h) => 0.40 * axis_horizon + 0.30 * axis_acs + 0.20 * axis_entity + 0.10 * h,
        None => (0.40 * axis_horizon + 0.30 * axis_acs + 0.20 * axis_entity) / 0.90,
    };
    let score = (raw * 100.0).clamp(0.0, 100.0);
    let axes = json!({
        "horizon": axis_horizon,
        "counterfactual": axis_acs,
        "entity_tracking": axis_entity,
        "reward_done": axis_heads,
    });
    (score, axes)
}
