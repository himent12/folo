//! 4-axis world-model benchmark evaluation engine (`evaluate_world_entry`, `evaluate_world_suite`).
//!
//! All math uses IEEE 754 basic operations (`+ - * / sqrt`) and [`folo_data::world::metrics`] (zero `libm`).
//! Parallel work (ground-truth episode simulation, per-step SSIM/PSNR/L1/tracking) collects into fixed-order
//! vectors and accumulates sequentially in `f64`, guaranteeing bit-identical outputs across OS, build profile,
//! and rayon thread count.

mod counterfactual;
mod horizon;
mod tracking;

use super::WorldRolloutContext;
use folo_data::world::{
    Action, DoneFlag, EnvConfig, Environment, FrameBox, Policy, PolicyKind, ScriptedPolicy, StepInfo,
    StepOut, create_env, psnr,
};
use folo_data::{DataError, Image, Rng, mix_seed};

pub(crate) use counterfactual::{CounterfactualCase, run_cf_pair, score_pixel_cf_frames};
pub(crate) use horizon::RewardDoneAccum;
pub(crate) use tracking::{EntityStepCounts, finalize_entity_tracking, score_step_entities_impl};

/// Tracks whether an optional contestant output (`frame`, `reward`, `done`, `predicted_action`,
/// `step_observe_tracked`) stays consistently `Some` or consistently `None` across steps.
#[derive(Default, Clone, Copy)]
pub(crate) struct OptionConsistency {
    pub(crate) seen_some: bool,
    pub(crate) seen_none: bool,
}

impl OptionConsistency {
    #[inline]
    pub(crate) fn record(&mut self, is_some: bool) {
        if is_some {
            self.seen_some = true;
        } else {
            self.seen_none = true;
        }
    }

    #[inline]
    pub(crate) fn check(&self, msg: &str) -> std::result::Result<(), String> {
        if self.seen_some && self.seen_none { Err(msg.to_owned()) } else { Ok(()) }
    }
}

use super::config::WorldBenchConfig;
use super::report::{WorldBenchReport, WorldEnvReport, clean_f64};
use super::{MAX_PSNR_DB, Result, WorldBenchError, WorldEntry, WorldStepPrediction};

impl WorldBenchConfig {
    fn episode_spec<'a>(&'a self, env_name: &'a str, env_tag: u64) -> EpisodeSpec<'a> {
        EpisodeSpec {
            env_name,
            env_tag,
            context_len: self.context_len as usize,
            resolution: self.resolution,
            seed: self.seed,
            policy: &self.policy,
            continuous: self.continuous,
        }
    }
}

/// Inputs shared by a suite's rollout, counterfactual and planning probes.
pub(crate) struct EpisodeSpec<'a> {
    pub(crate) env_name: &'a str,
    pub(crate) env_tag: u64,
    pub(crate) context_len: usize,
    pub(crate) resolution: [u32; 2],
    pub(crate) seed: u64,
    pub(crate) policy: &'a PolicyKind,
    pub(crate) continuous: Option<bool>,
}

/// The simulator and policy RNG must advance together, including across warmup.
pub(crate) struct Warmup {
    pub(crate) ctx: WorldRolloutContext,
    pub(crate) env: Box<dyn Environment>,
    pub(crate) done: DoneFlag,
    info: StepInfo,
    policy: ScriptedPolicy,
    rng: Rng,
    terminated: bool,
    boxes: Vec<Vec<FrameBox>>,
}

/// Labels to collect alongside frames. World evaluation does not render any boxes.
pub(crate) enum Targets {
    Frames,
    Boxes,
    Readiness { force_neutral_at: Option<usize> },
}

/// Immutable simulator output in episode order, shared by all axes of a suite.
pub(crate) struct GroundTruthEpisode {
    pub(crate) ctx: WorldRolloutContext,
    pub(crate) actions: Vec<Action>,
    pub(crate) steps: Vec<StepOut>,
    /// Natural termination at any point in the prefix, excluding time limits.
    pub(crate) prefix_terminated: bool,
    pub(crate) context_boxes: Vec<Vec<FrameBox>>,
    pub(crate) step_boxes: Vec<Vec<FrameBox>>,
    pub(crate) neutral_forecast_boxes: Vec<Vec<FrameBox>>,
}

impl EpisodeSpec<'_> {
    /// Always fill the requested context, stopping only optional extra steps on done.
    pub(crate) fn warmup(
        &self,
        index: usize,
        [episode, policy_domain]: [u64; 2],
        extra: usize,
        remaining: usize,
        render_boxes: bool,
    ) -> std::result::Result<Warmup, DataError> {
        let required = self.context_len - 1;
        let warmup = required + extra;
        let env_config = EnvConfig {
            resolution: self.resolution,
            fps: 15.0,
            max_steps: (warmup + remaining) as u32,
            continuous: self.continuous,
        };
        let mut env = create_env(self.env_name, env_config.clone())?;
        let action_space = env.action_space();
        let seeds = |domain| [self.seed, self.env_tag, domain, index as u64];
        let episode_seed = mix_seed(&seeds(episode));
        let mut rng = Rng::derive(&seeds(policy_domain));
        let mut policy = ScriptedPolicy::new(self.policy.clone());
        policy.reset();

        let mut out = env.reset(episode_seed);
        let mut terminated = out.done == DoneFlag::Terminated;
        let mut frames = Vec::with_capacity(warmup + 1);
        let mut boxes = Vec::with_capacity(if render_boxes { self.context_len } else { 0 });
        let mut prefix_actions = Vec::with_capacity(warmup);
        frames.push(out.frame);
        if render_boxes {
            boxes.push(env.render_boxes());
        }
        for step in 0..warmup {
            if step >= required && out.done.is_done() {
                break;
            }
            let action = policy.act(self.env_name, &action_space, &out.info, &mut rng);
            out = env.step(&action);
            terminated |= out.done == DoneFlag::Terminated;
            prefix_actions.push(action);
            frames.push(out.frame);
            if render_boxes {
                boxes.push(env.render_boxes());
            }
        }
        // The replay prefix retains every action. Only the most recent window is observable.
        let start = frames.len() - self.context_len;
        frames.drain(..start);
        if render_boxes {
            boxes.drain(..start);
        }
        let ctx = WorldRolloutContext {
            env_name: self.env_name.to_owned(),
            env_config,
            action_space,
            episode_seed,
            context_frames: frames,
            context_actions: prefix_actions[start..].to_vec(),
            prefix_actions,
        };
        Ok(Warmup { ctx, env, done: out.done, info: out.info, policy, rng, terminated, boxes })
    }

    pub(crate) fn episode(
        &self,
        index: usize,
        domains: [u64; 2],
        horizon: usize,
        targets: Targets,
    ) -> std::result::Result<GroundTruthEpisode, DataError> {
        let render_boxes = !matches!(targets, Targets::Frames);
        let Warmup { ctx, mut env, info, mut policy, mut rng, terminated, boxes, .. } =
            self.warmup(index, domains, 0, horizon + 64, render_boxes)?;
        let mut neutral_forecast_boxes = Vec::new();
        let mut forced = None;
        if let Targets::Readiness { force_neutral_at } = targets {
            // Passive targets come from a separate clone, never the scripted future.
            let neutral = ctx.action_space.default_action();
            let mut branch = env.clone_box();
            for _ in 0..horizon.min(4) {
                branch.step(&neutral);
                neutral_forecast_boxes.push(branch.render_boxes());
            }
            forced = force_neutral_at.map(|t| (t, neutral));
        }
        let mut actions = Vec::with_capacity(horizon);
        let mut steps: Vec<StepOut> = Vec::with_capacity(horizon);
        let mut step_boxes = Vec::with_capacity(if render_boxes { horizon } else { 0 });
        for t in 0..horizon {
            let previous = steps.last().map_or(&info, |step| &step.info);
            let action = match &forced {
                Some((at, neutral)) if t == *at => neutral.clone(),
                _ => policy.act(self.env_name, &ctx.action_space, previous, &mut rng),
            };
            steps.push(env.step(&action));
            actions.push(action);
            if render_boxes {
                step_boxes.push(env.render_boxes());
            }
        }
        Ok(GroundTruthEpisode {
            ctx,
            actions,
            steps,
            prefix_terminated: terminated,
            context_boxes: boxes,
            step_boxes,
            neutral_forecast_boxes,
        })
    }
}

/// Evaluates `entry` across every configured environment in `cfg` and returns an aggregate [`WorldBenchReport`].
pub fn evaluate_world_suite<E: WorldEntry + ?Sized>(
    cfg: &WorldBenchConfig,
    entry: &mut E,
) -> Result<WorldBenchReport> {
    cfg.validate()?;
    let canonical_envs = cfg.canonical_envs();
    let mut env_reports = Vec::with_capacity(canonical_envs.len());
    let mut expected_heads: Option<(bool, bool)> = None;
    for env_name in &canonical_envs {
        let (report, has_reward, has_done) = evaluate_world_entry_inner(env_name, cfg, entry)?;
        match expected_heads {
            None => expected_heads = Some((has_reward, has_done)),
            Some((exp_r, exp_d)) => {
                if has_reward != exp_r {
                    return Err(WorldBenchError::Entry(
                        "inconsistent reward head across environments: entry must emit Some(reward) or None consistently across the suite".into(),
                    ));
                }
                if has_done != exp_d {
                    return Err(WorldBenchError::Entry(
                        "inconsistent done head across environments: entry must emit Some(done) or None consistently across the suite".into(),
                    ));
                }
            }
        }
        env_reports.push(report);
    }
    let mut normalized_cfg = cfg.clone();
    normalized_cfg.envs = canonical_envs;
    WorldBenchReport::new(entry.name().to_string(), normalized_cfg, env_reports)
}

/// Evaluates `entry` on a single built-in environment (`"arena"`, `"breakout"`, or `"drive"`).
pub fn evaluate_world_entry<E: WorldEntry + ?Sized>(
    env_name: &str,
    cfg: &WorldBenchConfig,
    entry: &mut E,
) -> Result<WorldEnvReport> {
    let canonical = cfg.validate_for_single_env(env_name)?;
    let (report, _, _) = evaluate_world_entry_inner(&canonical, cfg, entry)?;
    if !report.is_finite() {
        return Err(WorldBenchError::Entry(format!(
            "world environment report for {canonical:?} contains a non-finite float"
        )));
    }
    Ok(report)
}

fn evaluate_world_entry_inner<E: WorldEntry + ?Sized>(
    env_name: &str,
    cfg: &WorldBenchConfig,
    entry: &mut E,
) -> Result<(WorldEnvReport, bool, bool)> {
    let env_tag = env_domain_tag(env_name);

    // 1. Axes 1, 3 & 4 — Horizon rollout, per-step entity tracking, and reward/done calibration.
    let rollout = horizon::evaluate_horizon_episodes(env_name, env_tag, cfg, entry)?;

    // 2. Axis 2 — Counterfactual Action Sensitivity.
    let counterfactual = counterfactual::evaluate_counterfactuals(env_name, env_tag, cfg, entry)?;

    // 3. Axis 3 — Entity Tracking & Object Permanence summary.
    let entity_tracking = tracking::finalize_entity_tracking(rollout.entity_counts);

    Ok((
        WorldEnvReport {
            env: env_name.to_string(),
            entry_name: entry.name().to_string(),
            resolution: cfg.resolution,
            episodes: cfg.episodes_per_env,
            horizon: rollout.horizon,
            counterfactual,
            entity_tracking,
            reward_done: rollout.reward_done,
        },
        rollout.seen_reward_some,
        rollout.seen_done_some,
    ))
}

pub(crate) fn validate_frame_and_reward(
    frame: Option<&Image>,
    reward: Option<f32>,
    resolution: [u32; 2],
) -> std::result::Result<(), String> {
    if let Some(frame) = frame {
        let [w, h] = resolution;
        if frame.width != w || frame.height != h {
            return Err(format!(
                "predicted frame size {}x{} does not match environment resolution {w}x{h}",
                frame.width, frame.height
            ));
        }
        let need = w as usize * h as usize * 3;
        if frame.data.len() != need {
            return Err(format!("predicted frame buffer has {} bytes, expected {need}", frame.data.len()));
        }
    }
    if let Some(r) = reward
        && !r.is_finite()
    {
        return Err(format!("predicted reward must be finite, got {r}"));
    }
    Ok(())
}

pub(super) fn validate_prediction(pred: &WorldStepPrediction, resolution: [u32; 2]) -> Result<()> {
    validate_frame_and_reward(Some(&pred.frame), pred.reward, resolution).map_err(WorldBenchError::Entry)
}

pub(crate) fn finite_psnr(a: &Image, b: &Image) -> std::result::Result<f64, folo_data::DataError> {
    let raw = psnr(a, b)?;
    Ok(if raw.is_finite() { clean_f64(raw.clamp(0.0, MAX_PSNR_DB)) } else { MAX_PSNR_DB })
}

pub(crate) fn env_domain_tag(env_name: &str) -> u64 {
    match env_name {
        "arena" => 0xA8E4_A000,
        "breakout" => 0xB8EA_0000,
        "drive" => 0xD817_E000,
        other => crate::pixels::fnv1a_64(other.as_bytes()),
    }
}

pub(super) fn env_err(err: folo_data::DataError) -> WorldBenchError {
    WorldBenchError::Env(err.to_string())
}
