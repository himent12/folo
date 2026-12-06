//! `folo world plan`: GPU/CPU Model Predictive Control planning (`beam`, `cem`, `mppi`, `exhaustive`)
//! over pixel-space or VAE latent-space `.folo` world models, on built-in environments, frame folders,
//! or synthetic initial states, with optional matched-seed random baseline comparison.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use folo_api::json;
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor};
use folo_data::world::{
    ALL_ENV_NAMES, Action, ActionSpace, DoneFlag, EnvConfig, ResizeMode, create_env, resize_frame,
};
use folo_data::{Image, mix_seed};
use folo_nn::Module;
use folo_world::{
    LatentFlowWorldModel, PlannerConfig, PlannerKind, RolloutEngine, SampleConfig, SpatialCodec,
    VelocityOutput, WorldActionConfig, WorldModel, WorldModelConfig, WorldPlanner, WorldWeightsMeta,
};
use serde_json::json;

use crate::bench::{io_err, not_found_err, rt_err};
use crate::cli::{WorldPlanArgs, WorldPlannerArg, bounds};
use crate::output::{CliError, Out};

use super::vae::load_world_vae_model;
use super::{
    check_action_space_compat, device_label, invalid_config, load_world_model, resolve_world_device,
    solver_name, world_error,
};

struct SharedWorldModel<W>(Arc<W>);

impl<W> SharedWorldModel<W> {
    fn new(model: W) -> Self {
        Self(Arc::new(model))
    }
}

impl<W> Clone for SharedWorldModel<W> {
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0))
    }
}

impl<W: WorldModel + 'static> Module for SharedWorldModel<W> {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("", self.0.as_ref());
    }
}

impl<W: WorldModel + 'static> WorldModel for SharedWorldModel<W> {
    fn config(&self) -> &WorldModelConfig {
        self.0.config()
    }

    fn predict_velocity(
        &self,
        x_t: &Tensor,
        context: &Tensor,
        t: &Tensor,
        tau: &Tensor,
        action: &Tensor,
    ) -> folo_world::Result<VelocityOutput> {
        self.0.predict_velocity(x_t, context, t, tau, action)
    }

    fn memory_shape(&self, batch: usize, latent_hw: [usize; 2]) -> Option<[usize; 4]> {
        self.0.memory_shape(batch, latent_hw)
    }

    fn predict_velocity_with_memory(
        &self,
        x_t: &Tensor,
        context: &Tensor,
        t: &Tensor,
        tau: &Tensor,
        action: &Tensor,
        memory: Option<&Tensor>,
    ) -> folo_world::Result<VelocityOutput> {
        self.0.predict_velocity_with_memory(x_t, context, t, tau, action, memory)
    }

    fn supports_action_history(&self) -> bool {
        self.0.supports_action_history()
    }

    fn codec(&self) -> &dyn SpatialCodec {
        self.0.codec()
    }

    fn device(&self) -> Device {
        self.0.device()
    }

    fn weight_dtype(&self) -> DType {
        self.0.weight_dtype()
    }
}

struct PlanSummary {
    planner_name: &'static str,
    episode_returns: Vec<f64>,
    episode_steps: Vec<usize>,
    total_decisions: usize,
    total_planning_ms: f64,
    total_expected_return: f64,
    total_survival_prob: f64,
    total_branches: usize,
    total_imagined_steps: usize,
    random_episode_returns: Option<Vec<f64>>,
}

pub(super) fn plan(args: WorldPlanArgs, out: Out) -> Result<(), CliError> {
    validate_plan_args(&args)?;

    let env_name = args.env.as_deref().map(validate_plan_env_name).transpose()?;
    let frame_files = args.frames.as_deref().map(list_initial_frames).transpose()?;

    let device = resolve_world_device("world plan", &args.device)?;
    let (model, meta) = load_world_model(&args.model, device)?;
    let target_size = meta.model.image_size;

    let solver = args.solver.map_or(meta.default_solver, |s| s.to_solver());
    let denoise_steps = args.denoise_steps.unwrap_or(meta.default_denoise_steps);
    let sample = SampleConfig::new(solver, denoise_steps).with_cfg_scale(args.cfg as f32);

    let vae = match (meta.model.latent_space, args.vae.as_deref()) {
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
            .hint("omit `--vae` when planning with a pixel-space world model"));
        }
        (true, Some(vae_path)) => Some(load_world_vae_model(vae_path, device)?.0),
        (false, None) => None,
    };

    let (action_space, source_kind) = if let Some(ref env_id) = env_name {
        let probe_cfg = EnvConfig {
            resolution: [target_size[0].max(32), target_size[1].max(32)],
            fps: 15.0,
            max_steps: 32,
            continuous: Some(meta.model.action.is_continuous()),
        };
        let probe_env = create_env(env_id, probe_cfg).map_err(|e| invalid_config(e.to_string()))?;
        let space = probe_env.action_space();
        drop(probe_env);
        check_action_space_compat(&meta, &space, &format!("environment `{env_id}`"))?;
        (space, "env")
    } else if frame_files.is_some() {
        (resolve_action_space(&meta), "frames")
    } else {
        (resolve_action_space(&meta), "synthetic")
    };

    let (planner_arg, planner_cfg) = build_planner_config(&args, &action_space)?;

    let seed_frames = match frame_files {
        Some(paths) => Some(load_seed_frames(&paths, meta.model.context_len, target_size)?),
        None => None,
    };

    let summary = match vae {
        Some(vae) => {
            let latent = LatentFlowWorldModel::new(model, vae).map_err(|e| world_error("world plan", e))?;
            run_plan_workload(
                SharedWorldModel::new(latent),
                sample,
                &action_space,
                planner_arg,
                planner_cfg.clone(),
                env_name.as_deref(),
                seed_frames.as_deref(),
                &args,
                out,
            )?
        }
        None => run_plan_workload(
            SharedWorldModel::new(model),
            sample,
            &action_space,
            planner_arg,
            planner_cfg.clone(),
            env_name.as_deref(),
            seed_frames.as_deref(),
            &args,
            out,
        )?,
    };

    emit_summary(
        &args,
        &meta,
        &action_space,
        device,
        solver,
        denoise_steps,
        source_kind,
        env_name.as_deref(),
        &planner_cfg,
        &summary,
        out,
    );
    Ok(())
}

fn validate_plan_args(args: &WorldPlanArgs) -> Result<(), CliError> {
    let check_pos = |name: &str, v: usize| -> Result<(), CliError> {
        if !bounds::POSITIVE_INT.contains_u64(v as u64) {
            return Err(invalid_config(format!("{name} must be at least 1, got {v}")));
        }
        Ok(())
    };
    check_pos("--horizon", args.horizon)?;
    if let Some(b) = args.branches {
        check_pos("--branches", b)?;
    }
    if let Some(k) = args.beam_width {
        check_pos("--beam-width", k)?;
    }
    if let Some(i) = args.iterations {
        check_pos("--iterations", i)?;
    }
    if let Some(e) = args.elites {
        check_pos("--elites", e)?;
    }
    check_pos("--action-repeat", args.action_repeat)?;
    check_pos("--steps", args.steps)?;
    check_pos("--episodes", args.episodes)?;
    if let Some(d) = args.denoise_steps {
        check_pos("--denoise-steps", d)?;
    }
    if !bounds::POSITIVE_FLOAT.contains_f64(args.temperature)
        || (args.temperature as f32) <= 0.0
        || !(args.temperature as f32).is_finite()
    {
        return Err(invalid_config(format!(
            "--temperature must be finite and > 0 in f32, got {}",
            args.temperature
        )));
    }
    if !bounds::WORLD_DISCOUNT.contains_f64(args.discount)
        || (args.discount as f32) <= 0.0
        || (args.discount as f32) > 1.0
    {
        return Err(invalid_config(format!(
            "--discount must be finite and in (0, 1], got {}",
            args.discount
        )));
    }
    if !bounds::NON_NEGATIVE_FLOAT.contains_f64(args.terminal_penalty)
        || !(args.terminal_penalty as f32).is_finite()
    {
        return Err(invalid_config(format!(
            "--terminal-penalty must be finite and >= 0 in f32, got {}",
            args.terminal_penalty
        )));
    }
    if !bounds::NON_NEGATIVE_FLOAT.contains_f64(args.cfg) || !(args.cfg as f32).is_finite() {
        return Err(invalid_config(format!("--cfg must be finite and >= 0 in f32, got {}", args.cfg)));
    }
    Ok(())
}

fn validate_plan_env_name(name: &str) -> Result<String, CliError> {
    let canonical = name.trim().to_ascii_lowercase();
    if ALL_ENV_NAMES.contains(&canonical.as_str()) {
        Ok(canonical)
    } else {
        Err(not_found_err("world_env_not_found", format!("unknown built-in world environment `{name}`"))
            .hint(format!("available environments: {}", ALL_ENV_NAMES.join(", "))))
    }
}

fn list_initial_frames(dir: &Path) -> Result<Vec<PathBuf>, CliError> {
    if !dir.exists() {
        return Err(not_found_err("path_not_found", format!("{} does not exist", json::path(dir)))
            .hint("pass a directory containing `.png` / `.jpg` frames for `--frames`"));
    }
    if !dir.is_dir() {
        return Err(invalid_config(format!("--frames {} is not a directory", json::path(dir)))
            .hint("pass a directory of image frames"));
    }
    let mut files = Vec::new();
    let entries = std::fs::read_dir(dir)
        .map_err(|e| io_err(format!("cannot read --frames {}: {e}", json::path(dir))))?;
    for entry in entries {
        let entry = entry.map_err(|e| io_err(format!("cannot list --frames {}: {e}", json::path(dir))))?;
        let p = entry.path();
        if p.is_file()
            && p.extension().and_then(|e| e.to_str()).is_some_and(|ext| {
                matches!(ext.to_ascii_lowercase().as_str(), "png" | "jpg" | "jpeg" | "bmp" | "webp")
            })
        {
            files.push(p);
        }
    }
    files.sort();
    if files.is_empty() {
        return Err(rt_err(
            "invalid_dataset",
            format!("--frames {} contains no supported image files (.png/.jpg/.jpeg/.bmp/.webp)", json::path(dir)),
        )
        .hint("add at least one PNG/JPEG frame to the directory, or omit `--frames` for a synthetic initial state"));
    }
    Ok(files)
}

fn load_seed_frames(
    paths: &[PathBuf],
    context_len: usize,
    target_size: [u32; 2],
) -> Result<Vec<Image>, CliError> {
    let start = paths.len().saturating_sub(context_len.max(1));
    let mut frames = Vec::with_capacity(paths.len() - start);
    for p in &paths[start..] {
        let dyn_img = image::open(p).map_err(|e| {
            rt_err("image_decode_failed", format!("cannot decode frame {}: {e}", json::path(p)))
        })?;
        let rgb = dyn_img.to_rgb8();
        let img = Image::from_raw(rgb.width(), rgb.height(), rgb.into_raw()).map_err(|e| {
            rt_err("image_decode_failed", format!("invalid RGB frame {}: {e}", json::path(p)))
        })?;
        frames.push(fit_frame(img, target_size));
    }
    Ok(frames)
}

fn synthetic_seed_frame(target_size: [u32; 2], seed: u64) -> Image {
    let [w, h] = target_size;
    let offset = (seed % 251) as u32;
    let mut data = Vec::with_capacity((w as usize) * (h as usize) * 3);
    for y in 0..h {
        for x in 0..w {
            data.push(((x * 255 / w.max(1) + offset) % 256) as u8);
            data.push(((y * 255 / h.max(1) + offset / 2) % 256) as u8);
            data.push((((x + y) * 127 / (w + h).max(1) + offset) % 256) as u8);
        }
    }
    Image::from_raw(w, h, data).expect("synthetic RGB frame dimensions are valid")
}

fn resolve_action_space(meta: &WorldWeightsMeta) -> ActionSpace {
    if let Some(ref space) = meta.action_space {
        return space.clone();
    }
    match meta.model.action {
        WorldActionConfig::Discrete { num_actions } => {
            ActionSpace::Discrete { names: (0..num_actions).map(|i| format!("action_{i}")).collect() }
        }
        WorldActionConfig::Continuous { dim } => ActionSpace::Continuous {
            dim,
            names: (0..dim).map(|i| format!("dim_{i}")).collect(),
            low: vec![-1.0; dim],
            high: vec![1.0; dim],
        },
    }
}

pub(crate) fn build_planner_config(
    args: &WorldPlanArgs,
    action_space: &ActionSpace,
) -> Result<(WorldPlannerArg, PlannerConfig), CliError> {
    let planner_arg = args.planner.unwrap_or(match action_space {
        ActionSpace::Discrete { .. } => WorldPlannerArg::Beam,
        ActionSpace::Continuous { .. } => WorldPlannerArg::Cem,
    });
    let kind = planner_arg.to_planner_kind();
    let defaults = PlannerConfig::default();

    let max_branches = match (kind, args.branches) {
        (PlannerKind::Exhaustive, Some(b)) => b,
        _ => defaults.max_branches,
    };
    let num_samples = match (kind, args.branches) {
        (PlannerKind::Cem | PlannerKind::Mppi, Some(b)) => b,
        _ => defaults.num_samples,
    };
    let num_elites = match args.elites {
        Some(e) => e,
        None => (num_samples / 4).clamp(1, 8).min(num_samples),
    };
    let iterations = match args.iterations {
        Some(i) => i,
        None => match kind {
            PlannerKind::Mppi => 1,
            PlannerKind::Cem => defaults.iterations,
            PlannerKind::Exhaustive | PlannerKind::BeamSearch => 1,
        },
    };
    let continuous_branch_factor = match (kind, args.branches) {
        (PlannerKind::BeamSearch, Some(b)) if matches!(action_space, ActionSpace::Continuous { .. }) => b,
        _ => defaults.continuous_branch_factor,
    };
    let beam_width = match args.beam_width {
        Some(k) => k,
        None => match (kind, args.branches, action_space) {
            (PlannerKind::BeamSearch, Some(b), ActionSpace::Discrete { names }) => {
                (b / names.len().max(1)).max(1)
            }
            _ => defaults.beam_width,
        },
    };

    let cfg = PlannerConfig {
        kind,
        horizon: args.horizon,
        discount: args.discount as f32,
        terminal_penalty: args.terminal_penalty as f32,
        warm_start: !args.no_warm_start,
        seed: args.seed,
        action_repeat: args.action_repeat,
        max_branches,
        beam_width,
        continuous_branch_factor,
        num_samples,
        num_elites,
        iterations,
        temperature: args.temperature as f32,
        ..defaults
    };
    cfg.validate(action_space).map_err(|e| world_error("world plan", e))?;
    Ok((planner_arg, cfg))
}

#[allow(clippy::too_many_arguments)]
fn run_plan_workload<W: WorldModel + 'static>(
    model: SharedWorldModel<W>,
    sample: SampleConfig,
    action_space: &ActionSpace,
    planner_arg: WorldPlannerArg,
    planner_cfg: PlannerConfig,
    env_id: Option<&str>,
    seed_frames: Option<&[Image]>,
    args: &WorldPlanArgs,
    out: Out,
) -> Result<PlanSummary, CliError> {
    let target_size = model.config().image_size;
    let ctx_len = model.config().context_len;
    let mut planner = WorldPlanner::new(model.clone(), sample, action_space.clone(), planner_cfg.clone())
        .map_err(|e| world_error("world plan", e))?;

    let mut episode_returns = Vec::with_capacity(args.episodes);
    let mut episode_steps = Vec::with_capacity(args.episodes);
    let mut random_returns = args.compare_random.then(|| Vec::with_capacity(args.episodes));
    let mut total_decisions = 0usize;
    let mut total_planning_ms = 0.0f64;
    let mut total_expected_return = 0.0f64;
    let mut total_survival_prob = 0.0f64;
    let mut total_branches = 0usize;
    let mut total_imagined_steps = 0usize;

    if let Some(env_id) = env_id {
        let env_cfg = EnvConfig {
            resolution: [target_size[0].max(32), target_size[1].max(32)],
            fps: 15.0,
            max_steps: u32::try_from(args.steps.saturating_add(16)).unwrap_or(u32::MAX),
            continuous: Some(action_space.is_continuous()),
        };
        let mut env = create_env(env_id, env_cfg.clone()).map_err(|e| invalid_config(e.to_string()))?;

        for ep in 0..args.episodes {
            let ep_seed = mix_seed(&[args.seed, ep as u64, 0x504C_414E]);
            let mut ep_cfg = planner_cfg.clone();
            ep_cfg.seed = mix_seed(&[args.seed, ep as u64, 0x4D50_4353]);
            planner.set_config(ep_cfg).map_err(|e| world_error("world plan", e))?;
            planner.reset_warm_start();

            let init = env.reset(ep_seed);
            let mut ctx_frames = vec![fit_frame(init.frame, target_size)];
            let mut ctx_actions: Vec<Action> = Vec::new();
            let mut ep_ret = 0.0f64;
            let mut ep_plan_ms = 0.0f64;
            let mut ep_steps = 0usize;
            let mut ep_decisions = 0usize;

            while ep_steps < args.steps {
                let t0 = Instant::now();
                let res = planner
                    .plan_from_context_frames_with_actions(&ctx_frames, &ctx_actions)
                    .map_err(|e| world_error("world plan", e))?;
                let plan_ms = t0.elapsed().as_secs_f64() * 1000.0;

                total_decisions += 1;
                ep_decisions += 1;
                total_planning_ms += plan_ms;
                ep_plan_ms += plan_ms;
                total_expected_return += f64::from(res.expected_return);
                total_survival_prob += f64::from(res.survival_prob);
                total_branches = total_branches.saturating_add(res.branches_evaluated);
                total_imagined_steps = total_imagined_steps.saturating_add(res.imagined_steps);

                let mut terminated = false;
                let repeat_budget = args.action_repeat.min(args.steps - ep_steps);
                for _ in 0..repeat_budget {
                    let st = env.step(&res.best_action);
                    ep_ret += f64::from(st.reward);
                    ep_steps += 1;

                    ctx_frames.push(fit_frame(st.frame, target_size));
                    ctx_actions.push(res.best_action.clone());
                    while ctx_frames.len() > ctx_len {
                        ctx_frames.remove(0);
                    }
                    while ctx_actions.len() > ctx_frames.len().saturating_sub(1) {
                        ctx_actions.remove(0);
                    }
                    if st.done.is_done() {
                        terminated = true;
                        break;
                    }
                }
                if terminated {
                    break;
                }
            }

            let rand_ret = if let Some(ref mut r_vec) = random_returns {
                let mut rand_env =
                    create_env(env_id, env_cfg.clone()).map_err(|e| invalid_config(e.to_string()))?;
                let _ = rand_env.reset(ep_seed);
                let mut r_rng = Rng::seed(mix_seed(&[args.seed, ep as u64, 0x5241_4E44]));
                let mut r_ret = 0.0f64;
                let mut r_steps = 0usize;
                while r_steps < args.steps {
                    let act = sample_uniform_action(action_space, &mut r_rng);
                    let mut terminated = false;
                    let repeat_budget = args.action_repeat.min(args.steps - r_steps);
                    for _ in 0..repeat_budget {
                        let st = rand_env.step(&act);
                        r_ret += f64::from(st.reward);
                        r_steps += 1;
                        if st.done.is_done() {
                            terminated = true;
                            break;
                        }
                    }
                    if terminated {
                        break;
                    }
                }
                r_vec.push(r_ret);
                Some(r_ret)
            } else {
                None
            };

            episode_returns.push(ep_ret);
            episode_steps.push(ep_steps);
            let mut ep_rec = json!({
                "event": "episode",
                "episode": ep,
                "seed": ep_seed,
                "steps": ep_steps,
                "decisions": ep_decisions,
                "return": ep_ret,
                "mean_planning_ms": if ep_decisions > 0 { ep_plan_ms / ep_decisions as f64 } else { 0.0 },
                "random_return": rand_ret,
                "return_gain": rand_ret.map(|r| ep_ret - r),
            });
            folo_api::json::clean_floats(&mut ep_rec);
            out.record(&ep_rec);
        }
    } else {
        let mut rollout_engine =
            RolloutEngine::new(model, sample, args.seed).map_err(|e| world_error("world plan", e))?;

        for ep in 0..args.episodes {
            let ep_seed = mix_seed(&[args.seed, ep as u64, 0x504C_414E]);
            let mut ep_cfg = planner_cfg.clone();
            ep_cfg.seed = mix_seed(&[args.seed, ep as u64, 0x4D50_4353]);
            planner.set_config(ep_cfg).map_err(|e| world_error("world plan", e))?;
            planner.reset_warm_start();

            let initial_frames: Vec<Image> = match seed_frames {
                Some(fs) => fs.to_vec(),
                None => vec![synthetic_seed_frame(target_size, ep_seed)],
            };
            rollout_engine
                .reset_frames(&initial_frames, Some(ep_seed))
                .map_err(|e| world_error("world plan", e))?;
            let init_state = rollout_engine.fork_state();

            let mut ep_ret = 0.0f64;
            let mut ep_plan_ms = 0.0f64;
            let mut ep_steps = 0usize;
            let mut ep_decisions = 0usize;

            while ep_steps < args.steps {
                let t0 = Instant::now();
                let res = planner
                    .plan_from_state(rollout_engine.state())
                    .map_err(|e| world_error("world plan", e))?;
                let plan_ms = t0.elapsed().as_secs_f64() * 1000.0;

                total_decisions += 1;
                ep_decisions += 1;
                total_planning_ms += plan_ms;
                ep_plan_ms += plan_ms;
                total_expected_return += f64::from(res.expected_return);
                total_survival_prob += f64::from(res.survival_prob);
                total_branches = total_branches.saturating_add(res.branches_evaluated);
                total_imagined_steps = total_imagined_steps.saturating_add(res.imagined_steps);

                let mut terminated = false;
                let repeat_budget = args.action_repeat.min(args.steps - ep_steps);
                for _ in 0..repeat_budget {
                    let st =
                        rollout_engine.step(&res.best_action).map_err(|e| world_error("world plan", e))?;
                    let rew = st.reward().map_err(|e| world_error("world plan", e))?.unwrap_or(0.0);
                    let done = st.done().map_err(|e| world_error("world plan", e))?;
                    ep_ret += f64::from(rew);
                    ep_steps += 1;
                    if matches!(done, Some(DoneFlag::Terminated | DoneFlag::Truncated)) {
                        terminated = true;
                        break;
                    }
                }
                if terminated {
                    break;
                }
            }

            let rand_ret = if let Some(ref mut r_vec) = random_returns {
                rollout_engine.restore_state(init_state).map_err(|e| world_error("world plan", e))?;
                let mut r_rng = Rng::seed(mix_seed(&[args.seed, ep as u64, 0x5241_4E44]));
                let mut r_ret = 0.0f64;
                let mut r_steps = 0usize;
                while r_steps < args.steps {
                    let act = sample_uniform_action(action_space, &mut r_rng);
                    let mut terminated = false;
                    let repeat_budget = args.action_repeat.min(args.steps - r_steps);
                    for _ in 0..repeat_budget {
                        let st = rollout_engine.step(&act).map_err(|e| world_error("world plan", e))?;
                        let rew = st.reward().map_err(|e| world_error("world plan", e))?.unwrap_or(0.0);
                        let done = st.done().map_err(|e| world_error("world plan", e))?;
                        r_ret += f64::from(rew);
                        r_steps += 1;
                        if matches!(done, Some(DoneFlag::Terminated | DoneFlag::Truncated)) {
                            terminated = true;
                            break;
                        }
                    }
                    if terminated {
                        break;
                    }
                }
                r_vec.push(r_ret);
                Some(r_ret)
            } else {
                None
            };

            episode_returns.push(ep_ret);
            episode_steps.push(ep_steps);
            let mut ep_rec = json!({
                "event": "episode",
                "episode": ep,
                "seed": ep_seed,
                "steps": ep_steps,
                "decisions": ep_decisions,
                "return": ep_ret,
                "mean_planning_ms": if ep_decisions > 0 { ep_plan_ms / ep_decisions as f64 } else { 0.0 },
                "random_return": rand_ret,
                "return_gain": rand_ret.map(|r| ep_ret - r),
            });
            folo_api::json::clean_floats(&mut ep_rec);
            out.record(&ep_rec);
        }
    }

    Ok(PlanSummary {
        planner_name: planner_arg.as_str(),
        episode_returns,
        episode_steps,
        total_decisions,
        total_planning_ms,
        total_expected_return,
        total_survival_prob,
        total_branches,
        total_imagined_steps,
        random_episode_returns: random_returns,
    })
}

#[allow(clippy::too_many_arguments)]
fn emit_summary(
    args: &WorldPlanArgs,
    meta: &WorldWeightsMeta,
    action_space: &ActionSpace,
    device: Device,
    solver: folo_world::OdeSolver,
    denoise_steps: usize,
    source_kind: &str,
    env_name: Option<&str>,
    planner_cfg: &PlannerConfig,
    s: &PlanSummary,
    out: Out,
) {
    let ep_n = s.episode_returns.len().max(1) as f64;
    let dec_n = s.total_decisions.max(1) as f64;
    let mean_return = s.episode_returns.iter().sum::<f64>() / ep_n;
    let min_return = s.episode_returns.iter().copied().fold(f64::INFINITY, f64::min);
    let max_return = s.episode_returns.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mean_steps = s.episode_steps.iter().sum::<usize>() as f64 / ep_n;
    let mean_planning_ms = s.total_planning_ms / dec_n;
    let decisions_per_sec = if mean_planning_ms > 0.0 { 1000.0 / mean_planning_ms } else { 0.0 };
    let mean_expected_return = s.total_expected_return / dec_n;
    let mean_survival_prob = s.total_survival_prob / dec_n;
    let mean_branches = s.total_branches as f64 / dec_n;
    let mean_imagined_steps = s.total_imagined_steps as f64 / dec_n;

    let random_mean_return =
        s.random_episode_returns.as_ref().map(|v| v.iter().sum::<f64>() / v.len().max(1) as f64);
    let return_gain = random_mean_return.map(|r| mean_return - r);

    let mut rec = json!({
        "event": "done",
        "model": json::path(&args.model),
        "vae": args.vae.as_deref().map(json::path),
        "latent_space": meta.model.latent_space,
        "source": source_kind,
        "env": env_name,
        "frames": args.frames.as_deref().map(json::path),
        "device": device_label(device),
        "solver": solver_name(solver),
        "denoise_steps": denoise_steps,
        "planner": s.planner_name,
        "horizon": planner_cfg.horizon,
        "action_repeat": planner_cfg.action_repeat,
        "branches": match planner_cfg.kind {
            PlannerKind::Exhaustive => planner_cfg.max_branches,
            PlannerKind::BeamSearch => match action_space {
                ActionSpace::Discrete { names } => planner_cfg.beam_width.saturating_mul(names.len()),
                ActionSpace::Continuous { .. } => planner_cfg.continuous_branch_factor,
            },
            PlannerKind::Cem | PlannerKind::Mppi => planner_cfg.num_samples,
        },
        "branch_factor": match action_space {
            ActionSpace::Discrete { names } => names.len(),
            ActionSpace::Continuous { .. } => planner_cfg.continuous_branch_factor,
        },
        "beam_width": planner_cfg.beam_width,
        "iterations": planner_cfg.iterations,
        "discount": planner_cfg.discount,
        "warm_start": planner_cfg.warm_start,
        "episodes": s.episode_returns.len(),
        "steps": args.steps,
        "total_decisions": s.total_decisions,
        "mean_steps": mean_steps,
        "mean_return": mean_return,
        "min_return": if min_return.is_finite() { min_return } else { 0.0 },
        "max_return": if max_return.is_finite() { max_return } else { 0.0 },
        "mean_expected_return": mean_expected_return,
        "mean_survival_prob": mean_survival_prob,
        "mean_branches_evaluated": mean_branches,
        "mean_imagined_steps": mean_imagined_steps,
        "mean_planning_ms": mean_planning_ms,
        "decisions_per_sec": decisions_per_sec,
        "episode_returns": s.episode_returns,
    });
    if let (Some(rm), Some(gain), Some(r_eps)) =
        (random_mean_return, return_gain, s.random_episode_returns.as_ref())
        && let Some(obj) = rec.as_object_mut()
    {
        obj.insert("random_mean_return".into(), json!(rm));
        obj.insert("return_gain".into(), json!(gain));
        obj.insert("random_episode_returns".into(), json!(r_eps));
    }
    folo_api::json::clean_floats(&mut rec);
    out.record(&rec);

    let target = env_name.unwrap_or(source_kind);
    out.human(format!(
        "folo world plan  planner={}  source={}  device={}  horizon={}  episodes={}  steps={}",
        s.planner_name,
        target,
        device_label(device),
        planner_cfg.horizon,
        s.episode_returns.len(),
        args.steps,
    ));
    out.human(format!(
        "{:<18} {:>12} {:>12} {:>12} {:>12}",
        "policy", "mean_return", "plan_ms", "dec/sec", "branches/dec"
    ));
    out.human(format!(
        "{:<18} {:>12.3} {:>12.2} {:>12.1} {:>12.1}",
        format!("mpc ({})", s.planner_name),
        mean_return,
        mean_planning_ms,
        decisions_per_sec,
        mean_branches,
    ));
    if let (Some(rm), Some(gain)) = (random_mean_return, return_gain) {
        out.human(format!("{:<18} {:>12.3} {:>12} {:>12} {:>12}", "random", rm, "-", "-", "-"));
        out.human(format!("{:<18} {:>+12.3}", "return_gain", gain));
    }
}

fn fit_frame(img: Image, target_size: [u32; 2]) -> Image {
    if [img.width, img.height] == target_size {
        img
    } else {
        resize_frame(&img, target_size, ResizeMode::default())
    }
}

fn sample_uniform_action(space: &ActionSpace, rng: &mut Rng) -> Action {
    match space {
        ActionSpace::Discrete { names } => {
            let idx = (rng.next_u64() % names.len().max(1) as u64) as u32;
            Action::Discrete(idx)
        }
        ActionSpace::Continuous { dim, low, high, .. } => {
            let vals = (0..*dim)
                .map(|d| {
                    let u = rng.next_f64() as f32;
                    (low[d] + u * (high[d] - low[d])).clamp(low[d], high[d])
                })
                .collect();
            Action::Continuous(vals)
        }
    }
}

#[cfg(test)]
mod tests {
    use clap::Parser;
    use folo_data::world::ActionSpace;
    use folo_world::PlannerKind;

    use crate::cli::{Cli, Command, WorldCommand, WorldPlannerArg};

    use super::{build_planner_config, validate_plan_args};

    fn parse_plan(argv: &[&str]) -> crate::cli::WorldPlanArgs {
        let cli = Cli::try_parse_from(argv).expect("parse world plan");
        match cli.command {
            Command::World(w) => match w.command {
                WorldCommand::Plan(a) => a,
                other => panic!("expected WorldCommand::Plan, got {other:?}"),
            },
            other => panic!("expected Command::World, got {other:?}"),
        }
    }

    #[test]
    fn world_plan_arg_parsing_and_smart_defaults() {
        let disc = ActionSpace::Discrete { names: vec!["idle".into(), "left".into(), "right".into()] };
        let cont = ActionSpace::Continuous {
            dim: 2,
            names: vec!["steer".into(), "throttle".into()],
            low: vec![-1.0, 0.0],
            high: vec![1.0, 1.0],
        };

        let a = parse_plan(&[
            "folo",
            "world",
            "plan",
            "--model",
            "w.folo",
            "--env",
            "breakout",
            "--horizon",
            "4",
            "--branches",
            "12",
            "--steps",
            "8",
            "--episodes",
            "2",
            "--compare-random",
            "--device",
            "cpu",
            "--seed",
            "7",
        ]);
        validate_plan_args(&a).unwrap();
        let (p_d, cfg_d) = build_planner_config(&a, &disc).unwrap();
        assert_eq!(
            (p_d, cfg_d.kind, cfg_d.horizon, cfg_d.beam_width),
            (WorldPlannerArg::Beam, PlannerKind::BeamSearch, 4, 4)
        );
        let (p_c, cfg_c) = build_planner_config(&a, &cont).unwrap();
        assert_eq!(
            (p_c, cfg_c.kind, cfg_c.num_samples, cfg_c.num_elites, cfg_c.iterations),
            (WorldPlannerArg::Cem, PlannerKind::Cem, 12, 3, 3)
        );

        let mppi = parse_plan(&[
            "folo",
            "world",
            "plan",
            "--model",
            "w.folo",
            "--planner",
            "mppi",
            "--temperature",
            "0.5",
            "--discount",
            "0.95",
        ]);
        let (p_m, cfg_m) = build_planner_config(&mppi, &disc).unwrap();
        assert_eq!(
            (p_m, cfg_m.kind, cfg_m.iterations, cfg_m.temperature),
            (WorldPlannerArg::Mppi, PlannerKind::Mppi, 1, 0.5)
        );

        // `--env` and `--frames` conflict cleanly at parse time.
        assert!(
            Cli::try_parse_from([
                "folo", "world", "plan", "--model", "w.folo", "--env", "arena", "--frames", "f"
            ])
            .is_err()
        );
    }

    #[test]
    fn world_plan_rejects_invalid_bounds() {
        for bad in [
            &["folo", "world", "plan", "--model", "w.folo", "--horizon", "0"][..],
            &["folo", "world", "plan", "--model", "w.folo", "--steps", "0"],
            &["folo", "world", "plan", "--model", "w.folo", "--episodes", "0"],
            &["folo", "world", "plan", "--model", "w.folo", "--branches", "0"],
            &["folo", "world", "plan", "--model", "w.folo", "--beam-width", "0"],
            &["folo", "world", "plan", "--model", "w.folo", "--iterations", "0"],
            &["folo", "world", "plan", "--model", "w.folo", "--discount", "0.0"],
            &["folo", "world", "plan", "--model", "w.folo", "--discount", "1.00000001"],
            &["folo", "world", "plan", "--model", "w.folo", "--discount", "1.5"],
            &["folo", "world", "plan", "--model", "w.folo", "--temperature", "0.0"],
            &["folo", "world", "plan", "--model", "w.folo", "--temperature", "1e-50"],
            &["folo", "world", "plan", "--model", "w.folo", "--terminal-penalty=-1e-50"],
            &["folo", "world", "plan", "--model", "w.folo", "--terminal-penalty=-0.1"],
            &["folo", "world", "plan", "--model", "w.folo", "--cfg=-1.0"],
            &["folo", "world", "plan", "--model", "w.folo", "--cfg", "1e39"],
        ] {
            let a = parse_plan(bad);
            assert!(validate_plan_args(&a).is_err(), "expected error for {bad:?}");
        }
    }
}
