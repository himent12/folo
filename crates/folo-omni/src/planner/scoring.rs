//! Discounted survival-weighted trajectory accumulation, smart detection fast-path, optional
//! [`WorldValueHead`] or [`OmniActorCritic`] terminal bootstrapping, TD-MPC2 policy rollout
//! proposals, and chunked batched rollout evaluation for [`super::OmniPlanner`].

use folo_core::{Device, Tensor, no_grad, with_autocast};
use folo_data::mix_seed;
use folo_data::world::Action;
use folo_world::{BatchedNoiseMode, PlannerConfig, WorldValueHead, symexp_f32};

use crate::engine::helpers::{check_wasm_gpu_readback, done_and_alive_probs_f64, future_pyramid_pixel_hw};
use crate::engine::{
    BatchedOmniRolloutEngine, BatchedOmniState, BatchedOmniStep, BatchedPriorMode, OmniModel,
};
use crate::error::{OmniError, Result};
use crate::model::fast_infer::host_tensor_to_f32_vec;
use crate::model::ops::match_dtype;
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

        let is_terminal = rollout_step.saturating_add(1) == self.terminal_horizon_steps;
        let has_terminal_value =
            is_terminal && self.value_weight > 0.0 && (value_head.is_some() || actor_critic.is_some());

        let (rewards, done_probs_f64, alive_probs_f64, terminal_values) = if has_terminal_value {
            // Prepare active reward, done_logits, AND terminal value tensors on device first
            // so all three transfer to host in ONE single `folo_gpu::download_many` submission!
            let (active_rew, active_done) =
                extract_step_score_tensors(step, active_branches, scorer.uses_neural_reward())?;
            let (term_tensor, term_label) = if let Some(vh) = value_head {
                (evaluate_terminal_values_tensor(vh, &engine.state().context, active_branches)?, "value_head")
            } else {
                let ac = actor_critic.expect("checked has_terminal_value");
                (
                    evaluate_terminal_critic_values_tensor(
                        engine,
                        step,
                        ac,
                        active_branches,
                        config.fast_future_rl_features,
                    )?,
                    "actor_critic",
                )
            };

            let mut to_download: Vec<&Tensor> = Vec::with_capacity(3);
            let rew_idx = active_rew.as_ref().map(|t| {
                let i = to_download.len();
                to_download.push(t);
                i
            });
            let done_idx = active_done.as_ref().map(|t| {
                let i = to_download.len();
                to_download.push(t);
                i
            });
            let term_idx = to_download.len();
            to_download.push(&term_tensor);
            let downloaded = download_many_to_host(&to_download)?;

            let rewards = match rew_idx {
                Some(i) => decode_symexp_rewards(&host_tensor_to_f32_vec(&downloaded[i])?, active_branches)?,
                None => vec![0.0f32; active_branches],
            };
            let (done_probs_f64, alive_probs_f64) = match done_idx {
                Some(i) => {
                    decode_done_alive_probs(&host_tensor_to_f32_vec(&downloaded[i])?, active_branches)?
                }
                None => (vec![0.0; active_branches], vec![1.0; active_branches]),
            };
            let term_vals = decode_f64_values(&downloaded[term_idx], active_branches, term_label)?;
            (rewards, done_probs_f64, alive_probs_f64, Some(term_vals))
        } else {
            let active_scores = step.extract_active_scores(active_branches, scorer.uses_neural_reward())?;
            (active_scores.rewards, active_scores.done_probs_f64, active_scores.alive_probs_f64, None)
        };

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
            scorer.score_batch(Some(&dets), image_hw, &rewards)?
        } else {
            // Fast path: pure `NeuralReward` skips `decode_future_head` completely!
            scorer.score_batch(None, [0, 0], &rewards)?
        };

        self.accumulate_decoded_step(
            rollout_step,
            &step_rewards,
            &done_probs_f64,
            &alive_probs_f64,
            terminal_values.as_deref(),
        )
    }

    fn accumulate_decoded_step(
        &mut self,
        rollout_step: usize,
        step_rewards: &[f64],
        done_probs_f64: &[f64],
        alive_probs_f64: &[f64],
        terminal_values: Option<&[f64]>,
    ) -> Result<()> {
        let n = self.returns.len();
        let gamma_t = self.discount.powf(rollout_step as f64);
        let gamma_term = gamma_t * self.discount;
        let mut next_returns = Vec::with_capacity(n);
        let mut next_survivals = Vec::with_capacity(n);

        for b in 0..n {
            let r = step_rewards[b];
            let d = done_probs_f64[b].clamp(0.0, 1.0);
            let a = alive_probs_f64[b].clamp(0.0, 1.0);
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
            let term_val = match terminal_values {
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

fn extract_step_score_tensors(
    step: &BatchedOmniStep,
    active_branches: usize,
    decode_rewards: bool,
) -> Result<(Option<Tensor>, Option<Tensor>)> {
    let b = step.batch_size();
    if active_branches > b {
        return Err(OmniError::Invalid(format!(
            "BatchedOmniStep::extract_active_scores: active_branches ({active_branches}) > batch_size ({b})"
        )));
    }
    if active_branches == 0 {
        return Ok((None, None));
    }
    let active_rew = if decode_rewards {
        match &step.reward_tensor {
            Some(t) => {
                check_wasm_gpu_readback(t.device(), "BatchedOmniStep::extract_active_scores")?;
                if t.dims() != [b, 1] && t.dims() != [b] {
                    return Err(OmniError::Invalid(format!(
                        "BatchedOmniStep: reward_tensor shape {:?} != [{b}, 1] or [{b}]",
                        t.dims()
                    )));
                }
                let sub = if active_branches == b {
                    t.detach()
                } else {
                    t.detach().narrow(0, 0, active_branches)?
                };
                Some(sub.contiguous()?.reshape([1, active_branches])?)
            }
            None => None,
        }
    } else {
        None
    };
    let active_done = match &step.done_logits {
        Some(t) => {
            check_wasm_gpu_readback(t.device(), "BatchedOmniStep::extract_active_scores")?;
            if t.dims() != [b, 2] {
                return Err(OmniError::Invalid(format!(
                    "BatchedOmniStep: done_logits shape {:?} != [{b}, 2]",
                    t.dims()
                )));
            }
            let sub =
                if active_branches == b { t.detach() } else { t.detach().narrow(0, 0, active_branches)? };
            Some(sub.contiguous()?.reshape([1, active_branches, 2])?)
        }
        None => None,
    };
    Ok((active_rew, active_done))
}

fn cat_optional_step_tensors(steps: &[Option<Tensor>]) -> Result<Option<Tensor>> {
    let mut present: Vec<Tensor> = Vec::with_capacity(steps.len());
    for t in steps.iter().flatten() {
        if let Some(first) = present.first()
            && t.dtype() != first.dtype()
        {
            present.push(match_dtype(t, first.dtype())?);
        } else {
            present.push(t.clone());
        }
    }
    if present.is_empty() {
        Ok(None)
    } else if present.len() == 1 {
        Ok(present.pop())
    } else {
        Ok(Some(Tensor::cat(&present, 0)?))
    }
}

fn download_many_to_host(tensors: &[&Tensor]) -> Result<Vec<Tensor>> {
    if tensors.is_empty() {
        return Ok(Vec::new());
    }
    let dev = tensors[0].device();
    if !dev.is_cpu()
        && tensors.iter().all(|t| t.device() == dev)
        && let Some(ctx) = folo_gpu::context_for(dev)
    {
        return Ok(folo_gpu::download_many(&ctx, tensors)?);
    }
    let mut out = Vec::with_capacity(tensors.len());
    for t in tensors {
        out.push(if t.device().is_cpu() { (*t).clone() } else { t.to_device(Device::Cpu)? });
    }
    Ok(out)
}

fn decode_symexp_rewards(vals: &[f32], active_branches: usize) -> Result<Vec<f32>> {
    let mut out = Vec::with_capacity(active_branches);
    for (branch, &raw) in vals.iter().enumerate() {
        if !raw.is_finite() {
            return Err(OmniError::Invalid(format!(
                "BatchedOmniStep: branch {branch} non-finite symlog reward ({raw})"
            )));
        }
        let decoded = symexp_f32(raw);
        if !decoded.is_finite() {
            return Err(OmniError::Invalid(format!(
                "BatchedOmniStep: branch {branch} symexp({raw}) overflowed"
            )));
        }
        out.push(decoded);
    }
    Ok(out)
}

fn decode_done_alive_probs(vals: &[f32], active_branches: usize) -> Result<(Vec<f64>, Vec<f64>)> {
    let mut dones = Vec::with_capacity(active_branches);
    let mut alives = Vec::with_capacity(active_branches);
    for &[l0, l1] in vals.as_chunks::<2>().0 {
        let (pd, pa) = done_and_alive_probs_f64(l0, l1, "BatchedOmniStep::extract_active_scores")?;
        dones.push(pd);
        alives.push(pa);
    }
    Ok((dones, alives))
}

fn evaluate_terminal_values_tensor(
    value_head: &WorldValueHead,
    post_context: &Tensor,
    active_branches: usize,
) -> Result<Tensor> {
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
    Ok(with_autocast(false, || value_head.predict_value(&input))?.detach())
}

fn evaluate_terminal_critic_values_tensor<M: OmniModel>(
    engine: &BatchedOmniRolloutEngine<M>,
    step: &BatchedOmniStep,
    actor_critic: &OmniActorCritic,
    active_branches: usize,
    fast_future_rl_features: bool,
) -> Result<Tensor> {
    check_wasm_gpu_readback(actor_critic.device(), "OmniPlanner::evaluate_terminal_critic_values")?;
    let _ng = no_grad();
    Ok(with_autocast(false, || {
        let feats = extract_batched_rl_features(
            engine.omni_model(),
            engine.state(),
            step.future_pyramid.as_ref(),
            active_branches,
            fast_future_rl_features,
            actor_critic.config().feature_mode,
        )?;
        actor_critic.predict_value(feats.as_tensor())
    })?
    .detach())
}

fn decode_f64_values(v_cpu: &Tensor, active_branches: usize, label: &str) -> Result<Vec<f64>> {
    let vals = host_tensor_to_f32_vec(v_cpu)?;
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

        if scorer.needs_detections() {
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
                    let step =
                        engine.step_batch_latents_with_options(&step_actions, &sample_cfg, emit_future)?;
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
        } else {
            // Fast device-resident path: keep reward, done_logits, and optional terminal values on
            // GPU across all `horizon * repeat` rollout steps and download them in ONE single
            // `folo_gpu::download_many` submission per chunk!
            let total_steps = horizon.saturating_mul(repeat);
            let uses_neural_rew = scorer.uses_neural_reward();
            let mut deferred_rews: Vec<Option<Tensor>> = Vec::with_capacity(total_steps);
            let mut deferred_dones: Vec<Option<Tensor>> = Vec::with_capacity(total_steps);
            let mut term_tensor_opt: Option<(Tensor, &'static str)> = None;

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
                    let step =
                        engine.step_batch_latents_with_options(&step_actions, &sample_cfg, emit_future)?;
                    imagined_steps = imagined_steps.saturating_add(chunk_len);
                    let (rew_t, done_t) = extract_step_score_tensors(&step, chunk_len, uses_neural_rew)?;
                    deferred_rews.push(rew_t);
                    deferred_dones.push(done_t);
                    if rollout_step.saturating_add(1) == total_steps && f64::from(config.value_weight) > 0.0 {
                        if let Some(vh) = value_head {
                            term_tensor_opt = Some((
                                evaluate_terminal_values_tensor(vh, &engine.state().context, chunk_len)?,
                                "value_head",
                            ));
                        } else if let Some(ac) = actor_critic {
                            term_tensor_opt = Some((
                                evaluate_terminal_critic_values_tensor(
                                    engine,
                                    &step,
                                    ac,
                                    chunk_len,
                                    config.fast_future_rl_features,
                                )?,
                                "actor_critic",
                            ));
                        }
                    }
                }
            }

            let (rew_cat_opt, done_cat_opt) = {
                let _ng = no_grad();
                (cat_optional_step_tensors(&deferred_rews)?, cat_optional_step_tensors(&deferred_dones)?)
            };
            let mut to_download: Vec<&Tensor> = Vec::with_capacity(3);
            let rew_idx = rew_cat_opt.as_ref().map(|t| {
                let i = to_download.len();
                to_download.push(t);
                i
            });
            let done_idx = done_cat_opt.as_ref().map(|t| {
                let i = to_download.len();
                to_download.push(t);
                i
            });
            let term_idx = term_tensor_opt.as_ref().map(|(t, _)| {
                let i = to_download.len();
                to_download.push(t);
                i
            });
            let downloaded = download_many_to_host(&to_download)?;

            let rew_vals = match rew_idx {
                Some(i) => Some(host_tensor_to_f32_vec(&downloaded[i])?),
                None => None,
            };
            let done_vals = match done_idx {
                Some(i) => Some(host_tensor_to_f32_vec(&downloaded[i])?),
                None => None,
            };
            let terminal_values = match (term_idx, &term_tensor_opt) {
                (Some(i), Some((_, label))) => Some(decode_f64_values(&downloaded[i], chunk_len, label)?),
                _ => None,
            };

            let mut rew_cursor = 0usize;
            let mut done_cursor = 0usize;
            let zero_rewards = vec![0.0f32; chunk_len];
            let zero_dones = vec![0.0f64; chunk_len];
            let one_alives = vec![1.0f64; chunk_len];
            for rollout_step in 0..total_steps {
                let rewards = if deferred_rews[rollout_step].is_some() {
                    let slice = &rew_vals.as_ref().expect("rew downloaded")
                        [rew_cursor * chunk_len..(rew_cursor + 1) * chunk_len];
                    rew_cursor += 1;
                    decode_symexp_rewards(slice, chunk_len)?
                } else {
                    zero_rewards.clone()
                };
                let (done_probs, alive_probs) = if deferred_dones[rollout_step].is_some() {
                    let slice = &done_vals.as_ref().expect("done downloaded")
                        [done_cursor * 2 * chunk_len..(done_cursor + 1) * 2 * chunk_len];
                    done_cursor += 1;
                    decode_done_alive_probs(slice, chunk_len)?
                } else {
                    (zero_dones.clone(), one_alives.clone())
                };
                let step_rewards = scorer.score_batch(None, [0, 0], &rewards)?;
                let is_terminal = rollout_step.saturating_add(1) == total_steps;
                acc.accumulate_decoded_step(
                    rollout_step,
                    &step_rewards,
                    &done_probs,
                    &alive_probs,
                    if is_terminal { terminal_values.as_deref() } else { None },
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
