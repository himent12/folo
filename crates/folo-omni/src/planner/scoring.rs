//! Discounted survival-weighted trajectory accumulation, smart detection fast-path, optional
//! [`WorldValueHead`] or [`OmniActorCritic`] terminal bootstrapping, TD-MPC2 policy rollout
//! proposals, and chunked batched rollout evaluation for [`super::OmniPlanner`].

use folo_core::{Device, Tensor, no_grad, with_autocast};
use folo_data::mix_seed;
use folo_data::world::Action;
use folo_world::{BatchedNoiseMode, PlannerConfig, WorldValueHead};

use crate::engine::helpers::{check_wasm_gpu_readback, future_pyramid_pixel_hw};
use crate::engine::{
    BatchedOmniRolloutEngine, BatchedOmniState, BatchedOmniStep, BatchedPriorMode, OmniModel,
};
use crate::error::{OmniError, Result};
use crate::rl::{OmniActorCritic, OmniActorCriticConfig};

use super::OmniPlannerConfig;
use super::mixed::extract_batched_rl_features;
use super::objectives::ObjectAwareBranchScorer;

/// Whether batched rollout steps should emit [`crate::FuturePyramid`]:
/// - Always when `scorer.needs_detections()` (object-aware objectives).
/// - When [`BatchedPriorMode::FuturePyramidReuse`] is active across multi-step imagination
///   (`horizon * action_repeat > 1`) with an active `object_prior` and compatible scale.
/// - When `config.fast_future_rl_features` is enabled with an attached [`OmniActorCritic`] that
///   needs intermediate policy/beam RL features (`need_mid_rl_features`) or terminal critic
///   bootstrapping (`value_head.is_none() && config.value_weight > 0.0`).
pub(crate) fn should_emit_future<M: OmniModel>(
    engine: &BatchedOmniRolloutEngine<M>,
    config: &OmniPlannerConfig,
    scorer: &ObjectAwareBranchScorer,
    value_head: Option<&WorldValueHead>,
    actor_critic: Option<&OmniActorCritic>,
    need_mid_rl_features: bool,
) -> bool {
    if scorer.needs_detections() {
        return true;
    }
    let total_steps = config.planner.horizon.saturating_mul(config.planner.action_repeat);
    let omni = engine.omni_model();
    if engine.prior_mode() == BatchedPriorMode::FuturePyramidReuse
        && total_steps > 1
        && omni.object_prior.is_some()
        && omni.can_reuse_future_pyramid_as_prior()
    {
        return true;
    }
    if config.fast_future_rl_features
        && actor_critic.is_some()
        && (omni.config().context_len < 2 || omni.object_prior.is_some())
    {
        let need_terminal_critic = value_head.is_none() && config.value_weight > 0.0;
        if need_mid_rl_features || need_terminal_critic {
            return true;
        }
    }
    false
}

/// Narrow a finite `f64` to `f32`, failing if non-finite.
#[inline]
pub(crate) fn checked_f64_to_f32(val: f64, label: &str) -> Result<f32> {
    let f = val as f32;
    if !f.is_finite() {
        return Err(OmniError::Invalid(format!("{label} ({val}) is non-finite in f32")));
    }
    Ok(f)
}

/// Validate a [`WorldValueHead`] against the active model and planner config before rolling out.
pub(crate) fn validate_value_head<M: OmniModel>(
    engine: &BatchedOmniRolloutEngine<M>,
    value_head: &WorldValueHead,
    config: &OmniPlannerConfig,
) -> Result<()> {
    let mcfg = engine.model().config();
    let need_c = value_head.config().in_channels;
    let max_c = mcfg.latent_channels.saturating_mul(mcfg.context_len);
    if mcfg.latent_channels == 0 || !need_c.is_multiple_of(mcfg.latent_channels) || need_c > max_c {
        return Err(OmniError::Invalid(format!(
            "OmniPlanner: value_head expects {need_c} input channels, incompatible with model latent_channels={} and context_len={} (max {max_c})",
            mcfg.latent_channels, mcfg.context_len
        )));
    }
    if value_head.device() != engine.device() {
        return Err(OmniError::Invalid(format!(
            "OmniPlanner: value_head device {:?} != model device {:?}",
            value_head.device(),
            engine.device()
        )));
    }
    if !config.value_weight.is_finite() || config.value_weight < 0.0 {
        return Err(OmniError::Invalid(format!(
            "OmniPlanner: value_weight ({}) must be finite and >= 0.0",
            config.value_weight
        )));
    }
    Ok(())
}

/// Validate an [`OmniActorCritic`] against the active model and planner config before rolling out.
pub(crate) fn validate_actor_critic<M: OmniModel>(
    engine: &BatchedOmniRolloutEngine<M>,
    actor_critic: &OmniActorCritic,
    config: &OmniPlannerConfig,
) -> Result<()> {
    actor_critic.config().validate()?;
    let mcfg = engine.omni_model().config();
    let expected_feat =
        OmniActorCriticConfig::feature_dim_for_model_mode(mcfg, actor_critic.config().feature_mode);
    if actor_critic.config().feature_dim != expected_feat {
        return Err(OmniError::Invalid(format!(
            "OmniPlanner: actor_critic feature_dim ({}) != model feature_dim ({expected_feat}) for feature_mode {:?}",
            actor_critic.config().feature_dim,
            actor_critic.config().feature_mode
        )));
    }
    if actor_critic.config().action != mcfg.action {
        return Err(OmniError::Invalid(format!(
            "OmniPlanner: actor_critic action ({:?}) != model action ({:?})",
            actor_critic.config().action,
            mcfg.action
        )));
    }
    if actor_critic.device() != engine.device() {
        return Err(OmniError::Invalid(format!(
            "OmniPlanner: actor_critic device {:?} != model device {:?}",
            actor_critic.device(),
            engine.device()
        )));
    }
    if !config.value_weight.is_finite() || config.value_weight < 0.0 {
        return Err(OmniError::Invalid(format!(
            "OmniPlanner: value_weight ({}) must be finite and >= 0.0",
            config.value_weight
        )));
    }
    if !config.policy_prior_fraction.is_finite() || !(0.0..=1.0).contains(&config.policy_prior_fraction) {
        return Err(OmniError::Invalid(format!(
            "OmniPlanner: policy_prior_fraction ({}) must be finite and in [0.0, 1.0]",
            config.policy_prior_fraction
        )));
    }
    if !config.policy_prior_weight.is_finite() || config.policy_prior_weight < 0.0 {
        return Err(OmniError::Invalid(format!(
            "OmniPlanner: policy_prior_weight ({}) must be finite and >= 0.0",
            config.policy_prior_weight
        )));
    }
    Ok(())
}

/// Discounted, optionally survival-weighted `f64` trajectory accumulator with optional terminal
/// [`WorldValueHead`] or [`OmniActorCritic`] critic bootstrapping.
#[derive(Debug, Clone)]
pub(crate) struct OmniTrajectoryAccumulator {
    returns: Vec<f64>,
    survivals: Vec<f64>,
    discount: f64,
    terminal_penalty: f64,
    survival_weighting: bool,
    terminal_horizon_steps: usize,
    value_weight: f64,
}

impl OmniTrajectoryAccumulator {
    pub(crate) fn new(count: usize, config: &OmniPlannerConfig) -> Result<Self> {
        Self::from_initial(vec![0.0; count], vec![1.0; count], config)
    }

    pub(crate) fn from_initial(
        returns: Vec<f64>,
        survivals: Vec<f64>,
        config: &OmniPlannerConfig,
    ) -> Result<Self> {
        if returns.len() != survivals.len() {
            return Err(OmniError::Invalid(format!(
                "OmniTrajectoryAccumulator: returns len {} != survivals len {}",
                returns.len(),
                survivals.len()
            )));
        }
        let terminal_horizon_steps =
            config.planner.horizon.checked_mul(config.planner.action_repeat).ok_or_else(|| {
                OmniError::Invalid("OmniTrajectoryAccumulator: horizon * action_repeat overflows".into())
            })?;
        Ok(Self {
            returns,
            survivals,
            discount: f64::from(config.planner.discount),
            terminal_penalty: f64::from(config.planner.terminal_penalty),
            survival_weighting: config.planner.survival_weighting,
            terminal_horizon_steps,
            value_weight: f64::from(config.value_weight),
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn accumulate_step<M: OmniModel>(
        &mut self,
        engine: &BatchedOmniRolloutEngine<M>,
        step: &BatchedOmniStep,
        active_branches: usize,
        rollout_step: usize,
        scorer: &ObjectAwareBranchScorer,
        config: &OmniPlannerConfig,
        value_head: Option<&WorldValueHead>,
        actor_critic: Option<&OmniActorCritic>,
    ) -> Result<()> {
        let n = self.returns.len();
        if active_branches != n {
            return Err(OmniError::Invalid(format!(
                "OmniTrajectoryAccumulator::accumulate_step: active_branches ({active_branches}) != len ({n})"
            )));
        }

        let active_scores = step.extract_active_scores(active_branches, scorer.uses_neural_reward())?;
        let step_rewards: Vec<f64> = if scorer.needs_detections() {
            let fp = step.future_pyramid.as_ref().ok_or_else(|| {
                OmniError::Invalid(
                    "OmniPlanner: object-centric objectives require FuturePyramid from BatchedOmniRolloutEngine"
                        .into(),
                )
            })?;
            let image_hw = future_pyramid_pixel_hw(fp, engine.omni_model())?;
            let dets =
                engine.decode_active_branch_detections(fp, active_branches, &config.nms, config.iou_alpha)?;
            scorer.score_batch(Some(&dets), image_hw, &active_scores.rewards)?
        } else {
            // Fast path: pure `NeuralReward` skips `decode_future_head` completely!
            scorer.score_batch(None, [0, 0], &active_scores.rewards)?
        };

        let is_terminal = rollout_step.saturating_add(1) == self.terminal_horizon_steps;
        let terminal_values: Option<Vec<f64>> = if is_terminal && self.value_weight > 0.0 {
            if let Some(vh) = value_head {
                Some(evaluate_terminal_values(vh, &engine.state().context, active_branches)?)
            } else if let Some(ac) = actor_critic {
                Some(evaluate_terminal_critic_values(
                    engine,
                    step,
                    ac,
                    active_branches,
                    config.fast_future_rl_features,
                )?)
            } else {
                None
            }
        } else {
            None
        };

        let gamma_t = self.discount.powf(rollout_step as f64);
        let gamma_term = gamma_t * self.discount;
        let mut next_returns = Vec::with_capacity(n);
        let mut next_survivals = Vec::with_capacity(n);

        for b in 0..n {
            let r = step_rewards[b];
            let d = active_scores.done_probs_f64[b].clamp(0.0, 1.0);
            let a = active_scores.alive_probs_f64[b].clamp(0.0, 1.0);
            if !r.is_finite() || !d.is_finite() || !a.is_finite() {
                return Err(OmniError::Invalid(format!(
                    "OmniTrajectoryAccumulator: branch {b} step {rollout_step} produced non-finite score ({r}) or done_prob ({d})"
                )));
            }
            let s = self.survivals[b];
            let next_surv = (s * a).clamp(0.0, 1.0);
            let step_val = if self.survival_weighting {
                s * r - self.terminal_penalty * s * d
            } else {
                r - self.terminal_penalty * d
            };
            let term_val = match &terminal_values {
                Some(vs) => {
                    let v = vs[b];
                    if self.survival_weighting {
                        gamma_term * next_surv * self.value_weight * v
                    } else {
                        gamma_term * self.value_weight * v
                    }
                }
                None => 0.0,
            };
            let next_ret = self.returns[b] + gamma_t * step_val + term_val;
            if !next_ret.is_finite() {
                return Err(OmniError::Invalid(format!(
                    "OmniTrajectoryAccumulator: branch {b} step {rollout_step} return overflowed"
                )));
            }
            next_returns.push(next_ret);
            next_survivals.push(next_surv);
        }

        self.returns = next_returns;
        self.survivals = next_survivals;
        Ok(())
    }

    pub(crate) fn returns_f64(&self) -> &[f64] {
        &self.returns
    }

    pub(crate) fn survivals_f64(&self) -> &[f64] {
        &self.survivals
    }

    pub(crate) fn finish_f64(self) -> Result<(Vec<f64>, Vec<f64>)> {
        for (b, (&r, &s)) in self.returns.iter().zip(&self.survivals).enumerate() {
            if !r.is_finite() || !s.is_finite() {
                return Err(OmniError::Invalid(format!(
                    "OmniTrajectoryAccumulator: branch {b} non-finite return ({r}) or survival ({s})"
                )));
            }
        }
        Ok((self.returns, self.survivals))
    }
}

fn evaluate_terminal_values(
    value_head: &WorldValueHead,
    post_context: &Tensor,
    active_branches: usize,
) -> Result<Vec<f64>> {
    check_wasm_gpu_readback(value_head.device(), "OmniPlanner::evaluate_terminal_values")?;
    let (ctx_b, ctx_c, _, _) = post_context.dims4()?;
    if active_branches > ctx_b {
        return Err(OmniError::Invalid(format!(
            "OmniPlanner: active_branches ({active_branches}) > context batch ({ctx_b})"
        )));
    }
    let need_c = value_head.config().in_channels;
    if need_c > ctx_c {
        return Err(OmniError::Invalid(format!(
            "OmniPlanner: value_head in_channels ({need_c}) > context channels ({ctx_c})"
        )));
    }
    let _ng = no_grad();
    let active_ctx = if active_branches == ctx_b {
        post_context.clone()
    } else {
        post_context.narrow(0, 0, active_branches)?
    };
    let input = if need_c == ctx_c { active_ctx } else { active_ctx.narrow(1, ctx_c - need_c, need_c)? };
    let v = with_autocast(false, || value_head.predict_value(&input))?;
    download_f64_values(&v, active_branches, "value_head")
}

fn evaluate_terminal_critic_values<M: OmniModel>(
    engine: &BatchedOmniRolloutEngine<M>,
    step: &BatchedOmniStep,
    actor_critic: &OmniActorCritic,
    active_branches: usize,
    fast_future_rl_features: bool,
) -> Result<Vec<f64>> {
    check_wasm_gpu_readback(actor_critic.device(), "OmniPlanner::evaluate_terminal_critic_values")?;
    let _ng = no_grad();
    let v = with_autocast(false, || {
        let feats = extract_batched_rl_features(
            engine.omni_model(),
            engine.state(),
            step.future_pyramid.as_ref(),
            active_branches,
            fast_future_rl_features,
            actor_critic.config().feature_mode,
        )?;
        actor_critic.predict_value(feats.as_tensor())
    })?;
    download_f64_values(&v, active_branches, "actor_critic")
}

fn download_f64_values(v: &Tensor, active_branches: usize, label: &str) -> Result<Vec<f64>> {
    let v_cpu = if v.device().is_cpu() { v.clone() } else { v.to_device(Device::Cpu)? };
    let vals = v_cpu.to_vec::<f32>()?;
    if vals.len() != active_branches {
        return Err(OmniError::Invalid(format!(
            "OmniPlanner: {label} returned {} values, expected {active_branches}",
            vals.len()
        )));
    }
    let mut out = Vec::with_capacity(active_branches);
    for (b, val) in vals.into_iter().enumerate() {
        if !val.is_finite() {
            return Err(OmniError::Invalid(format!(
                "OmniPlanner: branch {b} produced non-finite terminal value from {label} ({val})"
            )));
        }
        out.push(f64::from(val));
    }
    Ok(out)
}

pub(crate) struct BatchEvalOutput {
    pub returns: Vec<f64>,
    pub survivals: Vec<f64>,
    pub imagined_steps: usize,
}

/// Evaluate candidate `sequences` in chunks of `engine.batch_size()` starting from `root_state`,
/// skipping `SpatialCodec::decode` (latent-only lookahead) AND skipping `FuturePyramidAdapter` +
/// `decode_future_head` completely when `!scorer.needs_detections()`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn evaluate_omni_trajectories<M: OmniModel>(
    engine: &mut BatchedOmniRolloutEngine<M>,
    root_state: &BatchedOmniState,
    sequences: &[Vec<Action>],
    config: &OmniPlannerConfig,
    scorer: &ObjectAwareBranchScorer,
    value_head: Option<&WorldValueHead>,
    actor_critic: Option<&OmniActorCritic>,
    iter_tag: u64,
) -> Result<BatchEvalOutput> {
    let total = sequences.len();
    if total == 0 {
        return Ok(BatchEvalOutput { returns: Vec::new(), survivals: Vec::new(), imagined_steps: 0 });
    }
    let batch_size = engine.batch_size();
    let pcfg: &PlannerConfig = &config.planner;
    let horizon = pcfg.horizon;
    let repeat = pcfg.action_repeat;
    let emit_future = should_emit_future(engine, config, scorer, value_head, actor_critic, false);
    let sample_cfg = *engine.sample_config();

    let mut returns = Vec::with_capacity(total);
    let mut survivals = Vec::with_capacity(total);
    let mut imagined_steps = 0usize;
    let mut step_actions: Vec<Action> = Vec::with_capacity(batch_size);

    for (chunk_idx, chunk) in sequences.chunks(batch_size).enumerate() {
        let chunk_len = chunk.len();
        let mut chunk_root = root_state.clone();
        if matches!(engine.noise_mode(), BatchedNoiseMode::Independent) && (chunk_idx > 0 || iter_tag > 0) {
            chunk_root.seed = mix_seed(&[root_state.seed, iter_tag, chunk_idx as u64, 0x4D50_4349]);
        }
        engine.restore_state(&chunk_root)?;

        let mut acc = OmniTrajectoryAccumulator::new(chunk_len, config)?;

        for h in 0..horizon {
            step_actions.clear();
            for seq in chunk {
                step_actions.push(seq[h].clone());
            }
            let pad_action = step_actions[0].clone();
            while step_actions.len() < batch_size {
                step_actions.push(pad_action.clone());
            }
            for r in 0..repeat {
                let rollout_step = h * repeat + r;
                let step = engine.step_batch_latents_with_options(&step_actions, &sample_cfg, emit_future)?;
                imagined_steps = imagined_steps.saturating_add(chunk_len);
                acc.accumulate_step(
                    engine,
                    &step,
                    chunk_len,
                    rollout_step,
                    scorer,
                    config,
                    value_head,
                    actor_critic,
                )?;
            }
        }

        let (chunk_r, chunk_s) = acc.finish_f64()?;
        returns.extend(chunk_r);
        survivals.extend(chunk_s);
    }

    Ok(BatchEvalOutput { returns, survivals, imagined_steps })
}

pub(crate) struct PolicyRolloutOutput {
    pub sequences: Vec<Vec<Action>>,
    pub returns: Vec<f64>,
    pub survivals: Vec<f64>,
    pub imagined_steps: usize,
}
