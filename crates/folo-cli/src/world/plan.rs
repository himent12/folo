//! `folo world plan`: GPU/CPU Model Predictive Control planning (`beam`, `cem`, `mppi`, `exhaustive`)
//! over pixel-space or VAE latent-space `.folo` world models, on built-in environments, frame folders,
//! or synthetic initial states, with optional matched-seed random baseline comparison.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use folo_api::json;
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor};
use folo_data::world::{Action, ActionSpace, DoneFlag, EnvConfig, Environment, create_env};
use folo_data::{Image, mix_seed};
use folo_nn::Module;
use folo_world::{
    LatentFlowWorldModel, PlannerConfig, PlannerKind, RolloutEngine, SampleConfig, SpatialCodec,
    VelocityOutput, WorldModel, WorldModelConfig, WorldPlanner, WorldWeightsMeta,
};
use serde_json::json;

use crate::cli::{WorldPlanArgs, WorldPlannerArg, bounds};
use crate::output::{CliError, Out};

use super::rollout::fit_frame;
use super::{
    check_action_space_compat, check_pos, device_label, invalid_config, list_frame_files, load_rgb_image,
    load_vae_for_world_model, load_world_model, probe_env_action_space, resolve_default_action_space,
    resolve_world_device, solver_name, validate_env_name, world_error,
};

/// Arc-backed [`WorldModel`] wrapper shared across rollout, temporal detection, and MPC planners.
pub(crate) struct SharedWorldModel<W>(Arc<W>);

impl<W> SharedWorldModel<W> {
    pub(crate) fn new(model: W) -> Self {
        Self(Arc::new(model))
    }
    pub(crate) fn inner(&self) -> &W {
        self.0.as_ref()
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
    fn memory_dtype(&self, default_dtype: DType) -> DType {
        self.0.memory_dtype(default_dtype)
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
    fn native_sampler(&self) -> Option<folo_world::NativeSampler<'_>> {
        self.0.native_sampler()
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

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_planner_config_common(
    kind: PlannerKind,
    action_space: &ActionSpace,
    horizon: usize,
    branches: Option<usize>,
    beam_width: Option<usize>,
    default_beam_width: usize,
    iterations: Option<usize>,
    elites: Option<usize>,
    discount: f64,
    terminal_penalty: f64,
    seed: u64,
) -> PlannerConfig {
    let defaults = PlannerConfig::default();
    let max_branches = match (kind, branches) {
        (PlannerKind::Exhaustive, Some(b)) => b,
        _ => defaults.max_branches,
    };
    let num_samples = match (kind, branches) {
        (PlannerKind::Cem | PlannerKind::Mppi, Some(b)) => b,
        _ => defaults.num_samples,
    };
    let num_elites = elites.unwrap_or_else(|| (num_samples / 4).clamp(1, 8).min(num_samples));
    let iterations = iterations.unwrap_or(match kind {
        PlannerKind::Cem => defaults.iterations,
        PlannerKind::Exhaustive | PlannerKind::BeamSearch | PlannerKind::Mppi => 1,
    });
    let continuous_branch_factor = match (kind, branches) {
        (PlannerKind::BeamSearch, Some(b)) if matches!(action_space, ActionSpace::Continuous { .. }) => b,
        _ => defaults.continuous_branch_factor,
    };
    let beam_width = beam_width.unwrap_or(match (kind, branches, action_space) {
        (PlannerKind::BeamSearch, Some(b), ActionSpace::Discrete { names }) => {
            (b / names.len().max(1)).max(1)
        }
        _ => default_beam_width,
    });
    PlannerConfig {
        kind,
        horizon,
        discount: discount as f32,
        terminal_penalty: terminal_penalty as f32,
        seed,
        max_branches,
        beam_width,
        continuous_branch_factor,
        num_samples,
        num_elites,
        iterations,
        ..defaults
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

    let env_name = args.env.as_deref().map(validate_env_name).transpose()?;
    let frame_files = args
        .frames
        .as_deref()
        .map(|d| list_frame_files(d, "add at least one PNG/JPEG frame to the directory, or omit `--frames` for a synthetic initial state"))
        .transpose()?;

    let device = resolve_world_device("world plan", &args.device)?;
    let (model, meta) = load_world_model(&args.model, device)?;
    let target_size = meta.model.image_size;

    let solver = args.solver.map_or(meta.default_solver, |s| s.to_solver());
    let denoise_steps = args.denoise_steps.unwrap_or(meta.default_denoise_steps);
    let sample = SampleConfig::new(solver, denoise_steps).with_cfg_scale(args.cfg as f32);
    let vae = load_vae_for_world_model(&meta, &args.model, args.vae.as_deref(), device, "planning with")?;

    let (action_space, source_kind) = if let Some(ref env_id) = env_name {
        let space = probe_env_action_space(
            env_id,
            [target_size[0].max(32), target_size[1].max(32)],
            meta.model.action.is_continuous(),
        )?;
        check_action_space_compat(&meta, &space, &format!("environment `{env_id}`"))?;
        (space, "env")
    } else {
        let space = resolve_default_action_space(meta.action_space.as_ref(), &meta.model.action);
        (space, if frame_files.is_some() { "frames" } else { "synthetic" })
    };

    let (planner_arg, planner_cfg) = build_planner_config(&args, &action_space)?;
    let seed_frames = frame_files
        .as_deref()
        .map(|paths| load_seed_frames(paths, meta.model.context_len, target_size))
        .transpose()?;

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
    for (flag, val) in [
        ("--horizon", args.horizon),
        ("--action-repeat", args.action_repeat),
        ("--steps", args.steps),
        ("--episodes", args.episodes),
    ] {
        check_pos(flag, val as u64)?;
    }
    for (flag, opt) in [
        ("--branches", args.branches),
        ("--beam-width", args.beam_width),
        ("--iterations", args.iterations),
        ("--elites", args.elites),
        ("--denoise-steps", args.denoise_steps),
    ] {
        if let Some(v) = opt {
            check_pos(flag, v as u64)?;
        }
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
    for (flag, v) in [("--terminal-penalty", args.terminal_penalty), ("--cfg", args.cfg)] {
        if !bounds::NON_NEGATIVE_FLOAT.contains_f64(v) || !(v as f32).is_finite() {
            return Err(invalid_config(format!("{flag} must be finite and >= 0 in f32, got {v}")));
        }
    }
    Ok(())
}

fn load_seed_frames(
    paths: &[PathBuf],
    context_len: usize,
    target_size: [u32; 2],
) -> Result<Vec<Image>, CliError> {
    let start = paths.len().saturating_sub(context_len.max(1));
    paths[start..].iter().map(|p| Ok(fit_frame(load_rgb_image(p)?, target_size))).collect()
}

fn synthetic_seed_frame(target_size: [u32; 2], seed: u64) -> Image {
    let ([w, h], offset) = (target_size, (seed % 251) as u32);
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

pub(crate) fn build_planner_config(
    args: &WorldPlanArgs,
    action_space: &ActionSpace,
) -> Result<(WorldPlannerArg, PlannerConfig), CliError> {
    let planner_arg = args.planner.unwrap_or(match action_space {
        ActionSpace::Discrete { .. } => WorldPlannerArg::Beam,
        ActionSpace::Continuous { .. } => WorldPlannerArg::Cem,
    });
    let mut cfg = build_planner_config_common(
        planner_arg.to_planner_kind(),
        action_space,
        args.horizon,
        args.branches,
        args.beam_width,
        PlannerConfig::default().beam_width,
        args.iterations,
        args.elites,
        args.discount,
        args.terminal_penalty,
        args.seed,
    );
    cfg.warm_start = !args.no_warm_start;
    cfg.action_repeat = args.action_repeat;
    cfg.temperature = args.temperature as f32;
    cfg.validate(action_space).map_err(|e| world_error("world plan", e))?;
    Ok((planner_arg, cfg))
}

enum PlanEnv<W: WorldModel + 'static> {
    Real {
        env_id: String,
        env_cfg: EnvConfig,
        env: Box<dyn Environment>,
        ctx_frames: Vec<Image>,
        ctx_actions: Vec<Action>,
        ctx_len: usize,
        target_size: [u32; 2],
    },
    Imagined {
        engine: Box<RolloutEngine<SharedWorldModel<W>>>,
        target_size: [u32; 2],
        init_state: Option<folo_world::RolloutState>,
    },
}

impl<W: WorldModel + 'static> PlanEnv<W> {
    fn reset(&mut self, ep_seed: u64, seed_frames: Option<&[Image]>) -> Result<(), CliError> {
        match self {
            Self::Real { env, ctx_frames, ctx_actions, target_size, .. } => {
                let init = env.reset(ep_seed);
                *ctx_frames = vec![fit_frame(init.frame, *target_size)];
                ctx_actions.clear();
                Ok(())
            }
            Self::Imagined { engine, target_size, init_state } => {
                let frames = match seed_frames {
                    Some(fs) => fs.to_vec(),
                    None => vec![synthetic_seed_frame(*target_size, ep_seed)],
                };
                engine.reset_frames(&frames, Some(ep_seed)).map_err(|e| world_error("world plan", e))?;
                *init_state = Some(engine.fork_state());
                Ok(())
            }
        }
    }

    fn plan(
        &self,
        planner: &mut WorldPlanner<SharedWorldModel<W>>,
    ) -> Result<folo_world::PlanResult, CliError> {
        match self {
            Self::Real { ctx_frames, ctx_actions, .. } => {
                planner.plan_from_context_frames_with_actions(ctx_frames, ctx_actions)
            }
            Self::Imagined { engine, .. } => planner.plan_from_state(engine.state()),
        }
        .map_err(|e| world_error("world plan", e))
    }

    fn step(&mut self, act: &Action) -> Result<(f64, bool), CliError> {
        match self {
            Self::Real { env, ctx_frames, ctx_actions, ctx_len, target_size, .. } => {
                let st = env.step(act);
                ctx_frames.push(fit_frame(st.frame, *target_size));
                ctx_actions.push(act.clone());
                while ctx_frames.len() > *ctx_len {
                    ctx_frames.remove(0);
                }
                while ctx_actions.len() > ctx_frames.len().saturating_sub(1) {
                    ctx_actions.remove(0);
                }
                Ok((f64::from(st.reward), st.done.is_done()))
            }
            Self::Imagined { engine, .. } => {
                let st = engine.step(act).map_err(|e| world_error("world plan", e))?;
                let rew = st.reward().map_err(|e| world_error("world plan", e))?.unwrap_or(0.0);
                let done = st.done().map_err(|e| world_error("world plan", e))?;
                Ok((f64::from(rew), matches!(done, Some(DoneFlag::Terminated | DoneFlag::Truncated))))
            }
        }
    }

    fn run_random(
        &mut self,
        ep_seed: u64,
        rand_seed: u64,
        action_space: &ActionSpace,
        steps: usize,
        action_repeat: usize,
    ) -> Result<f64, CliError> {
        let mut r_rng = Rng::seed(rand_seed);
        let (mut r_ret, mut r_steps) = (0.0f64, 0usize);
        match self {
            Self::Real { env_id, env_cfg, .. } => {
                let mut env =
                    create_env(env_id, env_cfg.clone()).map_err(|e| invalid_config(e.to_string()))?;
                let _ = env.reset(ep_seed);
                while r_steps < steps {
                    let act = sample_uniform_action(action_space, &mut r_rng);
                    let mut done = false;
                    for _ in 0..action_repeat.min(steps - r_steps) {
                        let st = env.step(&act);
                        r_ret += f64::from(st.reward);
                        r_steps += 1;
                        if st.done.is_done() {
                            done = true;
                            break;
                        }
                    }
                    if done {
                        break;
                    }
                }
            }
            Self::Imagined { engine, init_state, .. } => {
                let st0 = init_state.take().expect("init_state set on reset");
                engine.restore_state(st0).map_err(|e| world_error("world plan", e))?;
                while r_steps < steps {
                    let act = sample_uniform_action(action_space, &mut r_rng);
                    let mut done = false;
                    for _ in 0..action_repeat.min(steps - r_steps) {
                        let st = engine.step(&act).map_err(|e| world_error("world plan", e))?;
                        r_ret +=
                            f64::from(st.reward().map_err(|e| world_error("world plan", e))?.unwrap_or(0.0));
                        r_steps += 1;
                        if matches!(
                            st.done().map_err(|e| world_error("world plan", e))?,
                            Some(DoneFlag::Terminated | DoneFlag::Truncated)
                        ) {
                            done = true;
                            break;
                        }
                    }
                    if done {
                        break;
                    }
                }
            }
        }
        Ok(r_ret)
    }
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
    let mut plan_env = if let Some(env_id) = env_id {
        let env_cfg = EnvConfig {
            resolution: [target_size[0].max(32), target_size[1].max(32)],
            fps: 15.0,
            max_steps: u32::try_from(args.steps.saturating_add(16)).unwrap_or(u32::MAX),
            continuous: Some(action_space.is_continuous()),
        };
        let env = create_env(env_id, env_cfg.clone()).map_err(|e| invalid_config(e.to_string()))?;
        PlanEnv::Real {
            env_id: env_id.to_string(),
            env_cfg,
            env,
            ctx_frames: Vec::new(),
            ctx_actions: Vec::new(),
            ctx_len,
            target_size,
        }
    } else {
        PlanEnv::Imagined {
            engine: Box::new(
                RolloutEngine::new(model, sample, args.seed).map_err(|e| world_error("world plan", e))?,
            ),
            target_size,
            init_state: None,
        }
    };

    let (mut episode_returns, mut episode_steps) =
        (Vec::with_capacity(args.episodes), Vec::with_capacity(args.episodes));
    let mut random_returns = args.compare_random.then(|| Vec::with_capacity(args.episodes));
    let (mut total_decisions, mut total_branches, mut total_imagined_steps) = (0usize, 0usize, 0usize);
    let (mut total_planning_ms, mut total_expected_return, mut total_survival_prob) =
        (0.0f64, 0.0f64, 0.0f64);

    for ep in 0..args.episodes {
        let ep_seed = mix_seed(&[args.seed, ep as u64, 0x504C_414E]);
        let mut ep_cfg = planner_cfg.clone();
        ep_cfg.seed = mix_seed(&[args.seed, ep as u64, 0x4D50_4353]);
        planner.set_config(ep_cfg).map_err(|e| world_error("world plan", e))?;
        planner.reset_warm_start();
        plan_env.reset(ep_seed, seed_frames)?;

        let (mut ep_ret, mut ep_plan_ms, mut ep_steps, mut ep_decisions) = (0.0f64, 0.0f64, 0usize, 0usize);
        while ep_steps < args.steps {
            let t0 = Instant::now();
            let res = plan_env.plan(&mut planner)?;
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
            for _ in 0..args.action_repeat.min(args.steps - ep_steps) {
                let (rew, done) = plan_env.step(&res.best_action)?;
                ep_ret += rew;
                ep_steps += 1;
                if done {
                    terminated = true;
                    break;
                }
            }
            if terminated {
                break;
            }
        }

        let rand_ret = if let Some(ref mut r_vec) = random_returns {
            let r_ret = plan_env.run_random(
                ep_seed,
                mix_seed(&[args.seed, ep as u64, 0x5241_4E44]),
                action_space,
                args.steps,
                args.action_repeat,
            )?;
            r_vec.push(r_ret);
            Some(r_ret)
        } else {
            None
        };

        episode_returns.push(ep_ret);
        episode_steps.push(ep_steps);
        out.record(&json!({
            "event": "episode",
            "episode": ep,
            "seed": ep_seed,
            "steps": ep_steps,
            "decisions": ep_decisions,
            "return": ep_ret,
            "mean_planning_ms": if ep_decisions > 0 { ep_plan_ms / ep_decisions as f64 } else { 0.0 },
            "random_return": rand_ret,
            "return_gain": rand_ret.map(|r| ep_ret - r),
        }));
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
    let (ep_n, dec_n) = (s.episode_returns.len().max(1) as f64, s.total_decisions.max(1) as f64);
    let mean_return = s.episode_returns.iter().sum::<f64>() / ep_n;
    let min_return = s.episode_returns.iter().copied().fold(f64::INFINITY, f64::min);
    let max_return = s.episode_returns.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mean_planning_ms = s.total_planning_ms / dec_n;
    let decisions_per_sec = if mean_planning_ms > 0.0 { 1000.0 / mean_planning_ms } else { 0.0 };
    let mean_branches = s.total_branches as f64 / dec_n;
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
        "mean_steps": s.episode_steps.iter().sum::<usize>() as f64 / ep_n,
        "mean_return": mean_return,
        "min_return": if min_return.is_finite() { min_return } else { 0.0 },
        "max_return": if max_return.is_finite() { max_return } else { 0.0 },
        "mean_expected_return": s.total_expected_return / dec_n,
        "mean_survival_prob": s.total_survival_prob / dec_n,
        "mean_branches_evaluated": mean_branches,
        "mean_imagined_steps": s.total_imagined_steps as f64 / dec_n,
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
    out.record(&rec);

    out.human(format!(
        "folo world plan  planner={}  source={}  device={}  horizon={}  episodes={}  steps={}",
        s.planner_name,
        env_name.unwrap_or(source_kind),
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

fn sample_uniform_action(space: &ActionSpace, rng: &mut Rng) -> Action {
    match space {
        ActionSpace::Discrete { names } => {
            Action::Discrete((rng.next_u64() % names.len().max(1) as u64) as u32)
        }
        ActionSpace::Continuous { dim, low, high, .. } => Action::Continuous(
            (0..*dim)
                .map(|d| (low[d] + (rng.next_f64() as f32) * (high[d] - low[d])).clamp(low[d], high[d]))
                .collect(),
        ),
    }
}

#[cfg(test)]
mod tests {
    use clap::Parser;
    use folo_data::world::ActionSpace;
    use folo_world::PlannerKind;

    use super::{build_planner_config, validate_plan_args};
    use crate::cli::{Cli, Command, WorldCommand, WorldPlannerArg};

    fn parse_plan(cmd: &str) -> crate::cli::WorldPlanArgs {
        let Command::World(w) = Cli::try_parse_from(cmd.split_whitespace()).unwrap().command else {
            panic!()
        };
        let WorldCommand::Plan(a) = w.command else { panic!() };
        a
    }

    #[test]
    fn world_plan_arg_parsing_smart_defaults_and_bounds() {
        let disc = ActionSpace::Discrete { names: vec!["idle".into(), "left".into(), "right".into()] };
        let cont = ActionSpace::Continuous {
            dim: 2,
            names: vec!["steer".into(), "throttle".into()],
            low: vec![-1.0, 0.0],
            high: vec![1.0, 1.0],
        };
        let a = parse_plan(
            "folo world plan --model w.folo --env breakout --horizon 4 --branches 12 --steps 8 --episodes 2 --compare-random --device cpu --seed 7",
        );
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

        let mppi =
            parse_plan("folo world plan --model w.folo --planner mppi --temperature 0.5 --discount 0.95");
        let (p_m, cfg_m) = build_planner_config(&mppi, &disc).unwrap();
        assert_eq!(
            (p_m, cfg_m.kind, cfg_m.iterations, cfg_m.temperature),
            (WorldPlannerArg::Mppi, PlannerKind::Mppi, 1, 0.5)
        );
        assert!(
            Cli::try_parse_from([
                "folo", "world", "plan", "--model", "w.folo", "--env", "arena", "--frames", "f"
            ])
            .is_err()
        );

        for bad in [
            "--horizon 0",
            "--steps 0",
            "--episodes 0",
            "--branches 0",
            "--beam-width 0",
            "--iterations 0",
            "--discount 0.0",
            "--discount 1.00000001",
            "--discount 1.5",
            "--temperature 0.0",
            "--temperature 1e-50",
            "--terminal-penalty=-1e-50",
            "--terminal-penalty=-0.1",
            "--cfg=-1.0",
            "--cfg 1e39",
        ] {
            assert!(
                validate_plan_args(&parse_plan(&format!("folo world plan --model w.folo {bad}"))).is_err(),
                "{bad}"
            );
        }
    }
}
