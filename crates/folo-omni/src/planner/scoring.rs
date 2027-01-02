//! Discounted survival-weighted trajectory accumulation, smart detection fast-path, optional
//! [`WorldValueHead`] or [`OmniActorCritic`] terminal bootstrapping, TD-MPC2 policy rollout
//! proposals, and chunked batched rollout evaluation for [`super::OmniPlanner`].

use folo_core::{Tensor, no_grad, with_autocast};
use folo_data::mix_seed;
use folo_data::world::Action;
use folo_world::{BatchedNoiseMode, PlannerConfig, WorldValueHead};

use crate::engine::helpers::check_wasm_gpu_readback;
use crate::engine::{
    BatchedOmniRolloutEngine, BatchedOmniState, BatchedOmniStep, BatchedPriorMode, ImaginationPrior,
    OmniModel,
};
use crate::error::{OmniError, Result, check_fields, check_mul_usize, check_nonneg_f32, ensure_omni};
use crate::model::fast_infer::host_tensor_to_f32_vec;
use crate::rl::{OmniActorCritic, OmniActorCriticConfig};

use super::OmniPlannerConfig;
use super::deferred::{ScoreQueue, ScoreSpec, StepScores};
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
        let need_terminal_critic = value_head.is_none()
            && (config.value_weight > 0.0
                || config.critic_uncertainty_beta > 0.0
                || config.max_plan_uncertainty.is_some());
        if need_mid_rl_features || need_terminal_critic {
            return true;
        }
    }
    false
}

pub(crate) use super::uncertainty::{
    BatchEvalOutput, PolicyRolloutOutput, aggregate_replica_outputs, checked_f64_to_f32,
    compute_mean_horizon_reliability, compute_plan_reliable, replica_seed, step_reliability,
};

/// Validate a [`WorldValueHead`] against the active model and planner config before rolling out.
pub(crate) fn validate_value_head<M: OmniModel>(
    engine: &BatchedOmniRolloutEngine<M>,
    value_head: &WorldValueHead,
    config: &OmniPlannerConfig,
) -> Result<()> {
    let mcfg = engine.model().config();
    let need_c = value_head.config().in_channels;
    let max_c = mcfg.latent_channels.saturating_mul(mcfg.context_len);
    ensure_omni!(
        mcfg.latent_channels > 0 && need_c.is_multiple_of(mcfg.latent_channels) && need_c <= max_c,
        "OmniPlanner: value_head expects {need_c} input channels, incompatible with model latent_channels={} and context_len={} (max {max_c})",
        mcfg.latent_channels,
        mcfg.context_len
    );
    ensure_omni!(
        value_head.device() == engine.device(),
        "OmniPlanner: value_head device {:?} != model device {:?}",
        value_head.device(),
        engine.device()
    );
    check_nonneg_f32("OmniPlanner", "value_weight", config.value_weight)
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
    ensure_omni!(
        actor_critic.config().feature_dim == expected_feat,
        "OmniPlanner: actor_critic feature_dim ({}) != model feature_dim ({expected_feat}) for feature_mode {:?}",
        actor_critic.config().feature_dim,
        actor_critic.config().feature_mode
    );
    ensure_omni!(
        actor_critic.config().action == mcfg.action,
        "OmniPlanner: actor_critic action ({:?}) != model action ({:?})",
        actor_critic.config().action,
        mcfg.action
    );
    ensure_omni!(
        actor_critic.device() == engine.device(),
        "OmniPlanner: actor_critic device {:?} != model device {:?}",
        actor_critic.device(),
        engine.device()
    );
    check_fields!(
        config, "OmniPlanner",
        nonneg: [value_weight],
        prob: [policy_prior_fraction],
        nonneg: [policy_prior_weight],
    );
    Ok(())
}

/// Discounted, optionally survival-weighted `f64` trajectory accumulator with optional terminal
/// [`WorldValueHead`] or [`OmniActorCritic`] critic bootstrapping and risk-averse LCB uncertainty
/// penalties.
#[derive(Debug, Clone)]
pub(crate) struct OmniTrajectoryAccumulator {
    returns: Vec<f64>,
    survivals: Vec<f64>,
    critic_stds: Option<Vec<f64>>,
    discount: f64,
    terminal_penalty: f64,
    survival_weighting: bool,
    value_weight: f64,
    critic_uncertainty_beta: f64,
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
        ensure_omni!(
            returns.len() == survivals.len(),
            "OmniTrajectoryAccumulator: returns len {} != survivals len {}",
            returns.len(),
            survivals.len()
        );
        check_mul_usize(
            "OmniTrajectoryAccumulator",
            "horizon * action_repeat",
            config.planner.horizon,
            config.planner.action_repeat,
        )?;
        Ok(Self {
            returns,
            survivals,
            critic_stds: None,
            discount: f64::from(config.planner.discount),
            terminal_penalty: f64::from(config.planner.terminal_penalty),
            survival_weighting: config.planner.survival_weighting,
            value_weight: f64::from(config.value_weight),
            critic_uncertainty_beta: f64::from(config.critic_uncertainty_beta),
        })
    }

    /// Add one imagined step. `terminal` holds the critic outputs of the last planned step.
    fn accumulate_scores(
        &mut self,
        rollout_step: usize,
        step: &StepScores,
        scorer: &ObjectAwareBranchScorer,
        config: &OmniPlannerConfig,
        terminal: Option<&TerminalHostValues>,
    ) -> Result<()> {
        let step_rewards = match &step.detections {
            Some((dets, image_hw)) => scorer.score_batch_with_reliability(
                Some(dets),
                *image_hw,
                &step.rewards,
                step_reliability(config.horizon_reliability_decay, rollout_step),
                config.confidence_weighted_objectives,
            )?,
            None => scorer.score_batch(None, [0, 0], &step.rewards)?,
        };
        self.accumulate_decoded_step(
            rollout_step,
            &step_rewards,
            &step.done_probs,
            &step.alive_probs,
            terminal.and_then(|t| t.values.as_deref()),
            terminal.and_then(|t| t.critic_stds.as_deref()),
        )
    }

    fn accumulate_decoded_step(
        &mut self,
        rollout_step: usize,
        step_rewards: &[f64],
        done_probs_f64: &[f64],
        alive_probs_f64: &[f64],
        terminal_values: Option<&[f64]>,
        terminal_critic_stds: Option<&[f64]>,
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
            ensure_omni!(
                r.is_finite() && d.is_finite() && a.is_finite(),
                "OmniTrajectoryAccumulator: branch {b} step {rollout_step} produced non-finite score ({r}) or done_prob ({d})"
            );
            let s = self.survivals[b];
            let next_surv = (s * a).clamp(0.0, 1.0);
            let step_val = if self.survival_weighting {
                s * r - self.terminal_penalty * s * d
            } else {
                r - self.terminal_penalty * d
            };
            let surv_factor = if self.survival_weighting { next_surv } else { 1.0 };
            let term_val = match terminal_values {
                Some(vs) if self.value_weight > 0.0 => gamma_term * surv_factor * self.value_weight * vs[b],
                _ => 0.0,
            };
            let term_unc_pen = match terminal_critic_stds {
                Some(stds) if self.critic_uncertainty_beta > 0.0 => {
                    -gamma_term * surv_factor * self.critic_uncertainty_beta * stds[b]
                }
                _ => 0.0,
            };
            let next_ret = self.returns[b] + gamma_t * step_val + term_val + term_unc_pen;
            ensure_omni!(
                next_ret.is_finite(),
                "OmniTrajectoryAccumulator: branch {b} step {rollout_step} return overflowed"
            );
            next_returns.push(next_ret);
            next_survivals.push(next_surv);
        }

        self.returns = next_returns;
        self.survivals = next_survivals;
        if let Some(stds) = terminal_critic_stds {
            self.critic_stds = Some(stds.to_vec());
        }
        Ok(())
    }

    pub(crate) fn returns_f64(&self) -> &[f64] {
        &self.returns
    }

    pub(crate) fn survivals_f64(&self) -> &[f64] {
        &self.survivals
    }

    pub(crate) fn critic_stds_f64(&self) -> Option<&[f64]> {
        self.critic_stds.as_deref()
    }

    /// Concatenate the results of consecutive candidate chunks.
    pub(crate) fn finish_all(accs: Vec<Self>, imagined_steps: usize) -> Result<BatchEvalOutput> {
        let total = accs.iter().map(|a| a.returns.len()).sum();
        let (mut returns, mut survivals) = (Vec::with_capacity(total), Vec::with_capacity(total));
        let mut critic_stds: Option<Vec<f64>> = None;
        for acc in accs {
            acc.check_finite()?;
            returns.extend(acc.returns);
            survivals.extend(acc.survivals);
            if let Some(stds) = acc.critic_stds {
                critic_stds.get_or_insert_with(|| Vec::with_capacity(total)).extend(stds);
            }
        }
        Ok(BatchEvalOutput { returns, survivals, critic_stds, flow_return_stds: None, imagined_steps })
    }

    fn check_finite(&self) -> Result<()> {
        for (b, (&r, &s)) in self.returns.iter().zip(&self.survivals).enumerate() {
            ensure_omni!(
                r.is_finite() && s.is_finite(),
                "OmniTrajectoryAccumulator: branch {b} non-finite return ({r}) or survival ({s})"
            );
        }
        if let Some(ref stds) = self.critic_stds {
            for (b, &sd) in stds.iter().enumerate() {
                ensure_omni!(
                    sd.is_finite() && sd >= 0.0,
                    "OmniTrajectoryAccumulator: branch {b} invalid critic_std ({sd})"
                );
            }
        }
        Ok(())
    }
}

/// Rolls out candidate chunks and adds up their scores. Steps and terminal critics stay on the device until
/// the queue is full or the search needs the returns.
pub(super) struct RolloutScores<'a> {
    config: &'a OmniPlannerConfig,
    scorer: &'a ObjectAwareBranchScorer,
    value_head: Option<&'a WorldValueHead>,
    actor_critic: Option<&'a OmniActorCritic>,
    queue: ScoreQueue<'a>,
    /// One entry per queued step.
    pending: Vec<PendingStep>,
    chunks: Vec<OmniTrajectoryAccumulator>,
}

struct PendingStep {
    chunk: usize,
    rollout_step: usize,
    terminal: Option<TerminalEvalTensors>,
}

impl<'a> RolloutScores<'a> {
    pub(super) fn new<M: OmniModel>(ctx: &super::PlanCtx<'a, M>) -> Self {
        let spec = ScoreSpec::new(ctx.scorer, &ctx.config.nms, ctx.config.iou_alpha);
        Self {
            config: ctx.config,
            scorer: ctx.scorer,
            value_head: ctx.value_head,
            actor_critic: ctx.actor_critic,
            queue: ScoreQueue::new(spec),
            pending: Vec::new(),
            chunks: Vec::new(),
        }
    }

    /// Add the scores of the following steps to `acc`. Its branches occupy the leading engine lanes.
    pub(super) fn begin_chunk(&mut self, acc: OmniTrajectoryAccumulator) {
        self.chunks.push(acc);
    }

    /// Imagine one step of the current chunk and queue its scores.
    pub(super) fn step<M: OmniModel>(
        &mut self,
        engine: &mut BatchedOmniRolloutEngine<M>,
        actions: &[Action],
        emit_future: bool,
        prior: Option<ImaginationPrior>,
        rollout_step: usize,
    ) -> Result<()> {
        // A bad score must surface before a step that would overflow a caller-supplied counter.
        if self.queue.is_full()
            || engine.state().step == u64::MAX
            || engine.state().philox_counter == u64::MAX
        {
            self.flush()?;
        }
        let queued = self.step_and_queue(engine, actions, emit_future, prior, rollout_step);
        self.settle(queued)
    }

    fn step_and_queue<M: OmniModel>(
        &mut self,
        engine: &mut BatchedOmniRolloutEngine<M>,
        actions: &[Action],
        emit_future: bool,
        prior: Option<ImaginationPrior>,
        rollout_step: usize,
    ) -> Result<()> {
        let sample_cfg = *engine.sample_config();
        let step = engine.step_imagination(actions, &sample_cfg, emit_future, prior)?;
        let chunk = self.chunks.len() - 1;
        let branches = self.chunks[chunk].returns.len();
        let planner = &self.config.planner;
        let terminal =
            if rollout_step.saturating_add(1) == planner.horizon.saturating_mul(planner.action_repeat) {
                evaluate_terminal_eval_opt(
                    engine,
                    &step,
                    branches,
                    self.config,
                    self.value_head,
                    self.actor_critic,
                )?
            } else {
                None
            };
        self.queue.push(engine, &step, branches)?;
        self.pending.push(PendingStep { chunk, rollout_step, terminal });
        Ok(())
    }

    /// Pass `result` on, but report a bad score of an earlier step before a failure that followed it.
    pub(super) fn settle<T>(&mut self, result: Result<T>) -> Result<T> {
        if result.is_err() {
            self.flush()?;
        }
        result
    }

    /// Wait for the queued steps and add them up in order.
    fn flush(&mut self) -> Result<()> {
        let pending = std::mem::take(&mut self.pending);
        let extra: Vec<&Tensor> = pending
            .iter()
            .filter_map(|s| s.terminal.as_ref())
            .flat_map(TerminalEvalTensors::tensors)
            .collect();
        let (scores, extra) = self.queue.drain(&extra)?;
        let mut extra = extra.into_iter();
        for (step, scores) in pending.iter().zip(scores) {
            let (scores, acc) = (scores?, &mut self.chunks[step.chunk]);
            let terminal =
                step.terminal.as_ref().map(|t| t.decode(&mut extra, acc.returns.len())).transpose()?;
            acc.accumulate_scores(step.rollout_step, &scores, self.scorer, self.config, terminal.as_ref())?;
        }
        Ok(())
    }

    /// Accumulators of every chunk in the order they began.
    pub(super) fn finish(mut self) -> Result<Vec<OmniTrajectoryAccumulator>> {
        self.flush()?;
        Ok(self.chunks)
    }
}

struct TerminalEvalTensors {
    value: Option<(Tensor, &'static str)>,
    critic_members: Option<(Tensor, usize)>,
}

struct TerminalHostValues {
    values: Option<Vec<f64>>,
    critic_stds: Option<Vec<f64>>,
}

impl TerminalEvalTensors {
    fn tensors(&self) -> impl Iterator<Item = &Tensor> {
        self.value.iter().map(|(t, _)| t).chain(self.critic_members.iter().map(|(t, _)| t))
    }

    /// `host` yields the downloads of [`Self::tensors`] in order.
    fn decode(&self, host: &mut impl Iterator<Item = Tensor>, branches: usize) -> Result<TerminalHostValues> {
        let mut next = || host.next().expect("one download per terminal tensor");
        let values = match &self.value {
            Some((_, label)) => Some(decode_f64_values(&next(), branches, label)?),
            None => None,
        };
        let critic_stds = match &self.critic_members {
            Some((_, k)) => Some(decode_critic_member_stds(&next(), *k, branches)?),
            None => None,
        };
        Ok(TerminalHostValues { values, critic_stds })
    }
}

fn evaluate_terminal_eval_opt<M: OmniModel>(
    engine: &BatchedOmniRolloutEngine<M>,
    step: &BatchedOmniStep,
    active_branches: usize,
    config: &OmniPlannerConfig,
    value_head: Option<&WorldValueHead>,
    actor_critic: Option<&OmniActorCritic>,
) -> Result<Option<TerminalEvalTensors>> {
    let need_val = f64::from(config.value_weight) > 0.0;
    let need_ac_std = actor_critic.is_some()
        && (f64::from(config.critic_uncertainty_beta) > 0.0 || config.max_plan_uncertainty.is_some());
    if !need_val && !need_ac_std {
        return Ok(None);
    }
    let vh_value = value_head
        .filter(|_| need_val)
        .map(|vh| -> Result<(Tensor, &'static str)> {
            Ok((evaluate_terminal_values_tensor(vh, &engine.state().context, active_branches)?, "value_head"))
        })
        .transpose()?;
    let need_ac = actor_critic.is_some() && (need_ac_std || (value_head.is_none() && need_val));
    if !need_ac {
        return Ok(vh_value.map(|v| TerminalEvalTensors { value: Some(v), critic_members: None }));
    }
    let ac = actor_critic.expect("checked");
    check_wasm_gpu_readback(ac.device(), "OmniPlanner::evaluate_terminal_critic_values")?;
    let _ng = no_grad();
    with_autocast(false, || -> Result<Option<TerminalEvalTensors>> {
        let feats = extract_batched_rl_features(
            engine.omni_model(),
            engine.state(),
            step.future_pyramid.as_ref(),
            active_branches,
            config.fast_future_rl_features,
            ac.config().feature_mode,
        )?;
        let need_ac_val = value_head.is_none() && need_val;
        let (members, ac_val) = if need_ac_val && ac.config().use_q_critic {
            // Single forward pass of actor + Q-critics supplies both per-member values and the
            // exact policy expectation `sum_a pi(a|s) * agg_k(Q_k(s, a))`.
            let probs = ac.forward_actor(feats.as_tensor())?.discrete_probs()?.detach();
            let logits_list = ac.forward_q_critic_logits(feats.as_tensor())?;
            let qs: Vec<Tensor> = logits_list
                .iter()
                .map(|logits| ac.decode_q_critic_logits(logits))
                .collect::<Result<Vec<_>>>()?;
            let members: Vec<Tensor> =
                qs.iter().map(|qk| Ok(probs.mul(qk)?.sum(1, false)?)).collect::<Result<Vec<_>>>()?;
            let q_agg = ac.aggregate_values(&qs)?;
            let v = probs.mul(&q_agg)?.sum(1, false)?.detach();
            (members, Some((v, "actor_critic")))
        } else {
            let members = ac.predict_critic_values_per_member(feats.as_tensor())?;
            let v = need_ac_val
                .then(|| Ok::<_, OmniError>((ac.aggregate_values(&members)?.detach(), "actor_critic")))
                .transpose()?;
            (members, v)
        };
        let k = members.len();
        let critic_members =
            (k > 0).then(|| Ok::<_, OmniError>((Tensor::stack(&members, 0)?.detach(), k))).transpose()?;
        Ok(Some(TerminalEvalTensors { value: vh_value.or(ac_val), critic_members }))
    })
}

fn fill_step_actions(step_actions: &mut Vec<Action>, chunk: &[Vec<Action>], h: usize, batch_size: usize) {
    step_actions.clear();
    for seq in chunk {
        step_actions.push(seq[h].clone());
    }
    let pad = step_actions[0].clone();
    step_actions.resize(batch_size, pad);
}

fn evaluate_terminal_values_tensor(
    value_head: &WorldValueHead,
    post_context: &Tensor,
    active_branches: usize,
) -> Result<Tensor> {
    check_wasm_gpu_readback(value_head.device(), "OmniPlanner::evaluate_terminal_values")?;
    let (ctx_b, ctx_c, _, _) = post_context.dims4()?;
    ensure_omni!(
        active_branches <= ctx_b,
        "OmniPlanner: active_branches ({active_branches}) > context batch ({ctx_b})"
    );
    let need_c = value_head.config().in_channels;
    ensure_omni!(
        need_c <= ctx_c,
        "OmniPlanner: value_head in_channels ({need_c}) > context channels ({ctx_c})"
    );
    let _ng = no_grad();
    let active_ctx = if active_branches == ctx_b {
        post_context.clone()
    } else {
        post_context.narrow(0, 0, active_branches)?
    };
    let input = if need_c == ctx_c { active_ctx } else { active_ctx.narrow(1, ctx_c - need_c, need_c)? };
    Ok(with_autocast(false, || value_head.predict_value(&input))?.detach())
}

fn decode_f64_values(v_cpu: &Tensor, active_branches: usize, label: &str) -> Result<Vec<f64>> {
    let vals = host_tensor_to_f32_vec(v_cpu)?;
    ensure_omni!(
        vals.len() == active_branches,
        "OmniPlanner: {label} returned {} values, expected {active_branches}",
        vals.len()
    );
    vals.into_iter()
        .enumerate()
        .map(|(b, val)| {
            ensure_omni!(
                val.is_finite(),
                "OmniPlanner: branch {b} produced non-finite terminal value from {label} ({val})"
            );
            Ok(f64::from(val))
        })
        .collect()
}

fn decode_critic_member_stds(members_cpu: &Tensor, k: usize, active_branches: usize) -> Result<Vec<f64>> {
    let flat = host_tensor_to_f32_vec(members_cpu)?;
    let expected = k.saturating_mul(active_branches);
    ensure_omni!(
        flat.len() == expected,
        "OmniPlanner: critic ensemble returned {} values, expected {expected} ({k}x{active_branches})",
        flat.len()
    );
    let inv_k = 1.0 / (k.max(1) as f64);
    (0..active_branches)
        .map(|b| {
            let mut mean = 0.0f64;
            for m in 0..k {
                let v = flat[m * active_branches + b];
                ensure_omni!(v.is_finite(), "OmniPlanner: branch {b} non-finite critic member value ({v})");
                mean += f64::from(v);
            }
            if k <= 1 {
                return Ok(0.0);
            }
            mean *= inv_k;
            let var: f64 = (0..k).map(|m| (f64::from(flat[m * active_branches + b]) - mean).powi(2)).sum();
            Ok((var * inv_k).max(0.0).sqrt())
        })
        .collect()
}

pub(super) fn run_replicas<M: OmniModel>(
    ctx: &mut super::PlanCtx<'_, M>,
    short_circuit: bool,
    mut eval_one: impl FnMut(&mut super::PlanCtx<'_, M>, &BatchedOmniState) -> Result<BatchEvalOutput>,
) -> Result<BatchEvalOutput> {
    let replicas = ctx.config.uncertainty_replicas.max(1);
    ensure_omni!(
        replicas == 1 || matches!(ctx.engine.noise_mode(), BatchedNoiseMode::Shared),
        "OmniPlanner: uncertainty_replicas ({replicas}) > 1 requires BatchedNoiseMode::Shared for Common Random Numbers within each replica"
    );
    let root_state = ctx.root_state;
    if replicas == 1 || short_circuit {
        return eval_one(ctx, root_state);
    }
    let outputs = (0..replicas)
        .map(|rep| {
            let mut rep_root = root_state.clone();
            rep_root.seed = replica_seed(root_state.seed, rep);
            eval_one(ctx, &rep_root)
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(aggregate_replica_outputs(&outputs, ctx.config.flow_uncertainty_beta))
}

/// Evaluate candidate `sequences` across `config.uncertainty_replicas` independent noise replicas
/// (Common Random Numbers across candidates within each replica, independent across replicas),
/// scoring each sequence by LCB `mu_R - flow_uncertainty_beta * sigma_R` when `R > 1`.
pub(super) fn evaluate_omni_trajectories<M: OmniModel>(
    ctx: &mut super::PlanCtx<'_, M>,
    sequences: &[Vec<Action>],
    iter_tag: u64,
) -> Result<BatchEvalOutput> {
    run_replicas(ctx, sequences.is_empty(), |ctx, root| {
        evaluate_omni_trajectories_single_replica(ctx, root, sequences, iter_tag)
    })
}

/// Single-replica evaluation of candidate `sequences` (of length `eval_horizon <= config.planner.horizon`)
/// in chunks of `engine.batch_size()`.
pub(super) fn evaluate_omni_trajectories_single_replica<M: OmniModel>(
    ctx: &mut super::PlanCtx<'_, M>,
    root_state: &BatchedOmniState,
    sequences: &[Vec<Action>],
    iter_tag: u64,
) -> Result<BatchEvalOutput> {
    let (config, scorer, value_head, actor_critic) =
        (ctx.config, ctx.scorer, ctx.value_head, ctx.actor_critic);
    if sequences.is_empty() {
        return Ok(BatchEvalOutput {
            returns: Vec::new(),
            survivals: Vec::new(),
            critic_stds: None,
            flow_return_stds: None,
            imagined_steps: 0,
        });
    }
    let mut scores = RolloutScores::new(ctx);
    let engine = &mut *ctx.engine;
    let batch_size = engine.batch_size();
    let pcfg: &PlannerConfig = &config.planner;
    let horizon = sequences[0].len();
    let repeat = pcfg.action_repeat;
    let emit_future = should_emit_future(engine, config, scorer, value_head, actor_critic, false);

    let mut imagined_steps = 0usize;
    let mut step_actions: Vec<Action> = Vec::with_capacity(batch_size);

    for (chunk_idx, chunk) in sequences.chunks(batch_size).enumerate() {
        let mut chunk_root = root_state.clone();
        if matches!(engine.noise_mode(), BatchedNoiseMode::Independent) && (chunk_idx > 0 || iter_tag > 0) {
            chunk_root.seed = mix_seed(&[root_state.seed, iter_tag, chunk_idx as u64, 0x4D50_4349]);
        }
        engine.restore_state(&chunk_root)?;
        scores.begin_chunk(OmniTrajectoryAccumulator::new(chunk.len(), config)?);

        for h in 0..horizon {
            fill_step_actions(&mut step_actions, chunk, h, batch_size);
            for r in 0..repeat {
                scores.step(engine, &step_actions, emit_future, None, h * repeat + r)?;
                imagined_steps = imagined_steps.saturating_add(chunk.len());
            }
        }
    }
    OmniTrajectoryAccumulator::finish_all(scores.finish()?, imagined_steps)
}
