//! Discounted survival-weighted trajectory accumulation, smart detection fast-path, optional
//! [`WorldValueHead`] or [`OmniActorCritic`] terminal bootstrapping, TD-MPC2 policy rollout
//! proposals, and chunked batched rollout evaluation for [`super::OmniPlanner`].

use folo_core::{DType, Device, Tensor, no_grad, with_autocast};
use folo_data::mix_seed;
use folo_data::world::Action;
use folo_world::{BatchedNoiseMode, PlannerConfig, WorldValueHead, symexp_f32};

use crate::engine::helpers::{check_wasm_gpu_readback, done_and_alive_probs_f64, future_pyramid_pixel_hw};
use crate::engine::{
    BatchedOmniRolloutEngine, BatchedOmniState, BatchedOmniStep, BatchedPriorMode, OmniModel,
};
use crate::error::{OmniError, Result, check_nonneg_f32, check_prob_f32, ensure_omni};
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

/// Per-step horizon reliability factor `exp(-decay * (rollout_step + 1))` in `(0.0, 1.0]`
/// (`1.0` when `decay == 0.0`).
#[inline]
pub(crate) fn step_reliability(decay: f32, rollout_step: usize) -> f64 {
    if decay == 0.0 { 1.0 } else { (-f64::from(decay) * ((rollout_step + 1) as f64)).exp() }
}

/// Mean horizon reliability across all `horizon * action_repeat` imagined steps.
pub(crate) fn compute_mean_horizon_reliability(config: &OmniPlannerConfig) -> f32 {
    let total_steps = config.planner.horizon.saturating_mul(config.planner.action_repeat);
    if total_steps == 0 || config.horizon_reliability_decay == 0.0 {
        return 1.0;
    }
    let sum: f64 = (0..total_steps).map(|s| step_reliability(config.horizon_reliability_decay, s)).sum();
    (sum / total_steps as f64) as f32
}

/// Check whether observed plan uncertainties stay within `config.max_plan_uncertainty`.
pub(crate) fn compute_plan_reliable(
    config: &OmniPlannerConfig,
    critic_std: Option<f32>,
    flow_return_std: Option<f32>,
) -> bool {
    let Some(limit) = config.max_plan_uncertainty else {
        return true;
    };
    critic_std.is_none_or(|s| s <= limit) && flow_return_std.is_none_or(|s| s <= limit)
}

/// Deterministic flow-replica seed (`replica == 0` preserves `base_seed` for exact `replicas = 1` parity).
#[inline]
pub(crate) fn replica_seed(base_seed: u64, iter_tag: u64, replica: usize) -> u64 {
    if replica == 0 { base_seed } else { mix_seed(&[base_seed, iter_tag, replica as u64, 0x464C_4F57]) }
}

/// Narrow a finite `f64` to `f32`, failing if non-finite.
#[inline]
pub(crate) fn checked_f64_to_f32(val: f64, label: &str) -> Result<f32> {
    let f = val as f32;
    ensure_omni!(f.is_finite(), "{label} ({val}) is non-finite in f32");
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
    check_nonneg_f32("OmniPlanner", "value_weight", config.value_weight)?;
    check_prob_f32("OmniPlanner", "policy_prior_fraction", config.policy_prior_fraction)?;
    check_nonneg_f32("OmniPlanner", "policy_prior_weight", config.policy_prior_weight)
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
    terminal_horizon_steps: usize,
    value_weight: f64,
    critic_uncertainty_beta: f64,
}

pub(crate) struct TrajectoryFinish {
    pub returns: Vec<f64>,
    pub survivals: Vec<f64>,
    pub critic_stds: Option<Vec<f64>>,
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
            critic_stds: None,
            discount: f64::from(config.planner.discount),
            terminal_penalty: f64::from(config.planner.terminal_penalty),
            survival_weighting: config.planner.survival_weighting,
            terminal_horizon_steps,
            value_weight: f64::from(config.value_weight),
            critic_uncertainty_beta: f64::from(config.critic_uncertainty_beta),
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
        let term_eval = if is_terminal {
            evaluate_terminal_eval_opt(engine, step, active_branches, config, value_head, actor_critic)?
        } else {
            None
        };

        let (rewards, done_probs_f64, alive_probs_f64, terminal_values, terminal_critic_stds) =
            if let Some(te) = term_eval {
                // Prepare active reward, done_logits, AND terminal value/critic-member tensors on
                // device first so all transfer to host in ONE single `folo_gpu::download_many`!
                let (active_rew, active_done) =
                    extract_step_score_tensors(step, active_branches, scorer.uses_neural_reward())?;
                let [rew_host, done_host, val_host, mem_host] = download_optional_4([
                    active_rew.as_ref(),
                    active_done.as_ref(),
                    te.value.as_ref().map(|(t, _)| t),
                    te.critic_members.as_ref().map(|(t, _)| t),
                ])?;
                let rewards = match rew_host {
                    Some(ref t) => decode_symexp_rewards(&host_tensor_to_f32_vec(t)?, active_branches)?,
                    None => vec![0.0f32; active_branches],
                };
                let (done_probs_f64, alive_probs_f64) = match done_host {
                    Some(ref t) => decode_done_alive_probs(&host_tensor_to_f32_vec(t)?, active_branches)?,
                    None => (vec![0.0; active_branches], vec![1.0; active_branches]),
                };
                let term_vals = match (val_host.as_ref(), te.value.as_ref()) {
                    (Some(t), Some((_, label))) => Some(decode_f64_values(t, active_branches, label)?),
                    _ => None,
                };
                let term_stds = match (mem_host.as_ref(), te.critic_members.as_ref()) {
                    (Some(t), Some((_, k))) => Some(decode_critic_member_stds(t, *k, active_branches)?),
                    _ => None,
                };
                (rewards, done_probs_f64, alive_probs_f64, term_vals, term_stds)
            } else {
                let active_scores =
                    step.extract_active_scores(active_branches, scorer.uses_neural_reward())?;
                (
                    active_scores.rewards,
                    active_scores.done_probs_f64,
                    active_scores.alive_probs_f64,
                    None,
                    None,
                )
            };

        let reliability = step_reliability(config.horizon_reliability_decay, rollout_step);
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
            scorer.score_batch_with_reliability(
                Some(&dets),
                image_hw,
                &rewards,
                reliability,
                config.confidence_weighted_objectives,
            )?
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
            terminal_critic_stds.as_deref(),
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

    pub(crate) fn finish_f64(self) -> Result<TrajectoryFinish> {
        for (b, (&r, &s)) in self.returns.iter().zip(&self.survivals).enumerate() {
            if !r.is_finite() || !s.is_finite() {
                return Err(OmniError::Invalid(format!(
                    "OmniTrajectoryAccumulator: branch {b} non-finite return ({r}) or survival ({s})"
                )));
            }
        }
        if let Some(ref stds) = self.critic_stds {
            for (b, &sd) in stds.iter().enumerate() {
                ensure_omni!(
                    sd.is_finite() && sd >= 0.0,
                    "OmniTrajectoryAccumulator: branch {b} invalid critic_std ({sd})"
                );
            }
        }
        Ok(TrajectoryFinish {
            returns: self.returns,
            survivals: self.survivals,
            critic_stds: self.critic_stds,
        })
    }
}

pub(crate) fn extract_step_score_tensors(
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

pub(crate) fn cat_optional_step_tensors(steps: &[Option<Tensor>]) -> Result<Option<Tensor>> {
    let mut present: Vec<Tensor> = steps.iter().flatten().cloned().collect();
    if present.is_empty() {
        return Ok(None);
    }
    if present.len() == 1 {
        return Ok(present.pop());
    }
    let first_dt = present[0].dtype();
    if present.iter().any(|t| t.dtype() != first_dt) {
        for t in &mut present {
            *t = match_dtype(t, DType::F32)?;
        }
    }
    Ok(Some(Tensor::cat(&present, 0)?))
}

fn download_optional_4(slots: [Option<&Tensor>; 4]) -> Result<[Option<Tensor>; 4]> {
    let mut to_dl: Vec<&Tensor> = Vec::with_capacity(4);
    let idx: [Option<usize>; 4] = slots.map(|opt| {
        opt.map(|t| {
            let i = to_dl.len();
            to_dl.push(t);
            i
        })
    });
    let downloaded = download_many_to_host(&to_dl)?;
    Ok(idx.map(|o| o.map(|i| downloaded[i].clone())))
}

struct TerminalEvalTensors {
    value: Option<(Tensor, &'static str)>,
    critic_members: Option<(Tensor, usize)>,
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
    if let Some(vh) = value_head {
        if !need_val {
            return Ok(None);
        }
        let val = evaluate_terminal_values_tensor(vh, &engine.state().context, active_branches)?;
        return Ok(Some(TerminalEvalTensors { value: Some((val, "value_head")), critic_members: None }));
    }
    let Some(ac) = actor_critic else {
        return Ok(None);
    };
    let need_std =
        need_val || f64::from(config.critic_uncertainty_beta) > 0.0 || config.max_plan_uncertainty.is_some();
    if !need_val && !need_std {
        return Ok(None);
    }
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
        let members = ac.predict_critic_values_per_member(feats.as_tensor())?;
        let k = members.len();
        let value = if need_val {
            let v = if ac.config().use_q_critic {
                ac.predict_value(feats.as_tensor())?
            } else {
                ac.aggregate_values(&members)?
            };
            Some((v.detach(), "actor_critic"))
        } else {
            None
        };
        let critic_members = if k > 0 { Some((Tensor::stack(&members, 0)?.detach(), k)) } else { None };
        Ok(Some(TerminalEvalTensors { value, critic_members }))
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

pub(crate) fn download_many_to_host(tensors: &[&Tensor]) -> Result<Vec<Tensor>> {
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

pub(crate) fn decode_symexp_rewards(vals: &[f32], active_branches: usize) -> Result<Vec<f32>> {
    let mut out = Vec::with_capacity(active_branches);
    for (branch, &raw) in vals.iter().enumerate() {
        ensure_omni!(raw.is_finite(), "BatchedOmniStep: branch {branch} non-finite symlog reward ({raw})");
        let decoded = symexp_f32(raw);
        ensure_omni!(decoded.is_finite(), "BatchedOmniStep: branch {branch} symexp({raw}) overflowed");
        out.push(decoded);
    }
    Ok(out)
}

pub(crate) fn decode_done_alive_probs(vals: &[f32], active_branches: usize) -> Result<(Vec<f64>, Vec<f64>)> {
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

fn decode_critic_member_stds(members_cpu: &Tensor, k: usize, active_branches: usize) -> Result<Vec<f64>> {
    let flat = host_tensor_to_f32_vec(members_cpu)?;
    let expected = k.saturating_mul(active_branches);
    ensure_omni!(
        flat.len() == expected,
        "OmniPlanner: critic ensemble returned {} values, expected {expected} ({k}x{active_branches})",
        flat.len()
    );
    let mut out = Vec::with_capacity(active_branches);
    let inv_k = 1.0 / (k.max(1) as f64);
    for b in 0..active_branches {
        if k <= 1 {
            let v = flat[b];
            ensure_omni!(v.is_finite(), "OmniPlanner: branch {b} non-finite critic member value ({v})");
            out.push(0.0);
            continue;
        }
        let mut mean = 0.0f64;
        for m in 0..k {
            let v = flat[m * active_branches + b];
            ensure_omni!(v.is_finite(), "OmniPlanner: branch {b} non-finite critic member value ({v})");
            mean += f64::from(v);
        }
        mean *= inv_k;
        let mut var = 0.0f64;
        for m in 0..k {
            let d = f64::from(flat[m * active_branches + b]) - mean;
            var += d * d;
        }
        out.push((var * inv_k).max(0.0).sqrt());
    }
    Ok(out)
}

pub(crate) struct BatchEvalOutput {
    pub returns: Vec<f64>,
    pub survivals: Vec<f64>,
    pub critic_stds: Option<Vec<f64>>,
    pub flow_return_stds: Option<Vec<f64>>,
    pub imagined_steps: usize,
}

/// Combine `R >= 2` independent flow-noise replica evaluations into LCB returns
/// (`mu_R - flow_beta * sigma_R`), mean survivals, mean critic stds, and per-candidate `sigma_R`.
pub(crate) fn aggregate_replica_outputs(replicas: &[BatchEvalOutput], flow_beta: f32) -> BatchEvalOutput {
    let r = replicas.len();
    let n = replicas.first().map_or(0, |o| o.returns.len());
    let inv_r = 1.0 / (r.max(1) as f64);
    let beta = f64::from(flow_beta);
    let has_critic = !replicas.is_empty() && replicas.iter().all(|o| o.critic_stds.is_some());

    let mut returns = Vec::with_capacity(n);
    let mut survivals = Vec::with_capacity(n);
    let mut flow_stds = Vec::with_capacity(n);
    let mut critic_stds = has_critic.then(|| Vec::with_capacity(n));

    for i in 0..n {
        let mean_r = replicas.iter().map(|o| o.returns[i]).sum::<f64>() * inv_r;
        let var_r = replicas
            .iter()
            .map(|o| {
                let d = o.returns[i] - mean_r;
                d * d
            })
            .sum::<f64>()
            * inv_r;
        let std_r = var_r.max(0.0).sqrt();
        returns.push(mean_r - beta * std_r);
        flow_stds.push(std_r);
        survivals.push(replicas.iter().map(|o| o.survivals[i]).sum::<f64>() * inv_r);
        if let Some(ref mut cs) = critic_stds {
            let mean_cs =
                replicas.iter().map(|o| o.critic_stds.as_ref().expect("checked")[i]).sum::<f64>() * inv_r;
            cs.push(mean_cs);
        }
    }
    let imagined_steps = replicas.iter().fold(0usize, |acc, o| acc.saturating_add(o.imagined_steps));
    BatchEvalOutput { returns, survivals, critic_stds, flow_return_stds: Some(flow_stds), imagined_steps }
}

/// Evaluate candidate `sequences` across `config.uncertainty_replicas` independent noise replicas
/// (Common Random Numbers across candidates within each replica, independent across replicas),
/// scoring each sequence by LCB `mu_R - flow_uncertainty_beta * sigma_R` when `R > 1`.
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
    let replicas = config.uncertainty_replicas.max(1);
    if replicas == 1 || sequences.is_empty() {
        return evaluate_omni_trajectories_single_replica(
            engine,
            root_state,
            sequences,
            config,
            scorer,
            value_head,
            actor_critic,
            iter_tag,
        );
    }
    let mut outputs = Vec::with_capacity(replicas);
    for rep in 0..replicas {
        let mut rep_root = root_state.clone();
        rep_root.seed = replica_seed(root_state.seed, iter_tag, rep);
        outputs.push(evaluate_omni_trajectories_single_replica(
            engine,
            &rep_root,
            sequences,
            config,
            scorer,
            value_head,
            actor_critic,
            iter_tag,
        )?);
    }
    Ok(aggregate_replica_outputs(&outputs, config.flow_uncertainty_beta))
}

/// Single-replica evaluation of candidate `sequences` in chunks of `engine.batch_size()`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn evaluate_omni_trajectories_single_replica<M: OmniModel>(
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
        return Ok(BatchEvalOutput {
            returns: Vec::new(),
            survivals: Vec::new(),
            critic_stds: None,
            flow_return_stds: None,
            imagined_steps: 0,
        });
    }
    let batch_size = engine.batch_size();
    let pcfg: &PlannerConfig = &config.planner;
    let horizon = pcfg.horizon;
    let repeat = pcfg.action_repeat;
    let emit_future = should_emit_future(engine, config, scorer, value_head, actor_critic, false);
    let sample_cfg = *engine.sample_config();

    let mut returns = Vec::with_capacity(total);
    let mut survivals = Vec::with_capacity(total);
    let mut critic_stds_all: Option<Vec<f64>> = None;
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
                fill_step_actions(&mut step_actions, chunk, h, batch_size);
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
            // Fast device-resident path: keep reward, done_logits, and optional terminal value /
            // critic-member tensors on GPU across all `horizon * repeat` rollout steps and
            // download them in ONE single `folo_gpu::download_many` submission per chunk!
            let total_steps = horizon.saturating_mul(repeat);
            let uses_neural_rew = scorer.uses_neural_reward();
            let mut deferred_rews: Vec<Option<Tensor>> = Vec::with_capacity(total_steps);
            let mut deferred_dones: Vec<Option<Tensor>> = Vec::with_capacity(total_steps);
            let mut term_eval_opt: Option<TerminalEvalTensors> = None;

            for h in 0..horizon {
                fill_step_actions(&mut step_actions, chunk, h, batch_size);
                for r in 0..repeat {
                    let rollout_step = h * repeat + r;
                    let step =
                        engine.step_batch_latents_with_options(&step_actions, &sample_cfg, emit_future)?;
                    imagined_steps = imagined_steps.saturating_add(chunk_len);
                    let (rew_t, done_t) = extract_step_score_tensors(&step, chunk_len, uses_neural_rew)?;
                    deferred_rews.push(rew_t);
                    deferred_dones.push(done_t);
                    if rollout_step.saturating_add(1) == total_steps {
                        term_eval_opt = evaluate_terminal_eval_opt(
                            engine,
                            &step,
                            chunk_len,
                            config,
                            value_head,
                            actor_critic,
                        )?;
                    }
                }
            }

            let (rew_cat_opt, done_cat_opt) = {
                let _ng = no_grad();
                (cat_optional_step_tensors(&deferred_rews)?, cat_optional_step_tensors(&deferred_dones)?)
            };
            let [rew_host, done_host, val_host, mem_host] = download_optional_4([
                rew_cat_opt.as_ref(),
                done_cat_opt.as_ref(),
                term_eval_opt.as_ref().and_then(|te| te.value.as_ref()).map(|(t, _)| t),
                term_eval_opt.as_ref().and_then(|te| te.critic_members.as_ref()).map(|(t, _)| t),
            ])?;
            let rew_vals = rew_host.as_ref().map(host_tensor_to_f32_vec).transpose()?;
            let done_vals = done_host.as_ref().map(host_tensor_to_f32_vec).transpose()?;
            let terminal_values =
                match (val_host.as_ref(), term_eval_opt.as_ref().and_then(|te| te.value.as_ref())) {
                    (Some(t), Some((_, label))) => Some(decode_f64_values(t, chunk_len, label)?),
                    _ => None,
                };
            let terminal_critic_stds =
                match (mem_host.as_ref(), term_eval_opt.as_ref().and_then(|te| te.critic_members.as_ref())) {
                    (Some(t), Some((_, k))) => Some(decode_critic_member_stds(t, *k, chunk_len)?),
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
                    if is_terminal { terminal_critic_stds.as_deref() } else { None },
                )?;
            }
        }

        let done = acc.finish_f64()?;
        returns.extend(done.returns);
        survivals.extend(done.survivals);
        if let Some(cs) = done.critic_stds {
            critic_stds_all.get_or_insert_with(|| Vec::with_capacity(total)).extend(cs);
        }
    }

    Ok(BatchEvalOutput {
        returns,
        survivals,
        critic_stds: critic_stds_all,
        flow_return_stds: None,
        imagined_steps,
    })
}

pub(crate) struct PolicyRolloutOutput {
    pub sequences: Vec<Vec<Action>>,
    pub returns: Vec<f64>,
    pub survivals: Vec<f64>,
    pub critic_stds: Option<Vec<f64>>,
    pub flow_return_stds: Option<Vec<f64>>,
    pub imagined_steps: usize,
}
