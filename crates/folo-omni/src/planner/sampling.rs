//! Sampling-based MPC optimization strategies (`Cem` and `Mppi`) with TD-MPC2 Policy-Guided
//! proposal trajectories and warm-start state shifting over [`BatchedOmniRolloutEngine`].

use std::cmp::Ordering;

use folo_core::rng::Rng;
use folo_data::world::{Action, ActionSpace};
use folo_world::{PlanResult, WorldValueHead};

use crate::engine::{BatchedOmniRolloutEngine, BatchedOmniState, OmniModel};
use crate::error::Result;
use crate::rl::OmniActorCritic;

use super::OmniPlannerConfig;
use super::mixed::{RootPolicyCache, evaluate_mixed_omni_trajectories};
use super::objectives::ObjectAwareBranchScorer;
use super::scoring::{PolicyRolloutOutput, checked_f64_to_f32, evaluate_omni_trajectories};

#[derive(Debug, Clone)]
pub(crate) enum OmniWarmStart {
    Beam { nominal: Vec<Action> },
    CemDiscrete { probs: Vec<Vec<f32>> },
    CemContinuous { means: Vec<Vec<f32>> },
    MppiDiscrete { probs: Vec<Vec<f32>> },
    MppiContinuous { nominal: Vec<Vec<f32>> },
}

impl OmniWarmStart {
    pub(crate) fn shift(&mut self, action_space: &ActionSpace) {
        match (self, action_space) {
            (Self::Beam { nominal }, _) if !nominal.is_empty() => {
                nominal.rotate_left(1);
                if let Some(last) = nominal.last_mut() {
                    *last = midpoint_action(action_space);
                }
            }
            (Self::CemDiscrete { probs } | Self::MppiDiscrete { probs }, ActionSpace::Discrete { names })
                if !probs.is_empty() =>
            {
                probs.rotate_left(1);
                let u = 1.0 / names.len() as f32;
                if let Some(last) = probs.last_mut() {
                    *last = vec![u; names.len()];
                }
            }
            (
                Self::CemContinuous { means: vecs } | Self::MppiContinuous { nominal: vecs },
                ActionSpace::Continuous { dim, low, high, .. },
            ) if !vecs.is_empty() => {
                vecs.rotate_left(1);
                if let Some(last) = vecs.last_mut() {
                    *last = (0..*dim).map(|d| midpoint_f32(low[d], high[d])).collect();
                }
            }
            _ => {}
        }
    }

    pub(crate) fn nominal_sequence(&self) -> Vec<Action> {
        match self {
            Self::Beam { nominal } => nominal.clone(),
            Self::CemDiscrete { probs } | Self::MppiDiscrete { probs } => {
                probs.iter().map(|p| Action::Discrete(argmax_prob(p) as u32)).collect()
            }
            Self::CemContinuous { means: vecs } | Self::MppiContinuous { nominal: vecs } => {
                vecs.iter().map(|m| Action::Continuous(m.clone())).collect()
            }
        }
    }
}

#[inline]
pub(crate) fn midpoint_f32(lo: f32, hi: f32) -> f32 {
    (0.5 * (f64::from(lo) + f64::from(hi))) as f32
}

fn midpoint_action(action_space: &ActionSpace) -> Action {
    match action_space {
        ActionSpace::Discrete { .. } => Action::Discrete(0),
        ActionSpace::Continuous { dim, low, high, .. } => {
            Action::Continuous((0..*dim).map(|d| midpoint_f32(low[d], high[d])).collect())
        }
    }
}

fn sample_categorical(probs: &[f32], rng: &mut Rng) -> usize {
    let u = rng.uniform(0.0, 1.0) as f64;
    let mut cdf = 0.0f64;
    for (i, &p) in probs.iter().enumerate() {
        cdf += f64::from(p.max(0.0));
        if u < cdf {
            return i;
        }
    }
    probs.len().saturating_sub(1)
}

fn argmax_prob(probs: &[f32]) -> usize {
    let mut best = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &p) in probs.iter().enumerate() {
        if p > best_v {
            best_v = p;
            best = i;
        }
    }
    best
}

fn normalize_probs(probs: &mut [f32]) {
    let sum: f64 = probs.iter().map(|&p| f64::from(p.max(0.0))).sum();
    if sum > 0.0 && sum.is_finite() {
        for p in probs.iter_mut() {
            *p = (f64::from(p.max(0.0)) / sum) as f32;
        }
    } else if !probs.is_empty() {
        let u = 1.0 / probs.len() as f32;
        probs.fill(u);
    }
}

fn softmax_importance_weights(returns: &[f64], temperature: f32) -> Vec<f64> {
    if returns.is_empty() {
        return Vec::new();
    }
    let max_r = returns.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let temp = f64::from(temperature);
    let mut weights = Vec::with_capacity(returns.len());
    let mut sum = 0.0f64;
    for &r in returns {
        let w = ((r - max_r) / temp).exp();
        weights.push(w);
        sum += w;
    }
    if sum > 0.0 && sum.is_finite() {
        for w in &mut weights {
            *w /= sum;
        }
    } else {
        let u = 1.0 / returns.len() as f64;
        weights.fill(u);
    }
    weights
}

#[inline]
pub(crate) fn cmp_desc_f64(a: f64, b: f64) -> Ordering {
    b.partial_cmp(&a).unwrap_or(Ordering::Equal)
}

/// Number of TD-MPC2 policy-guided trajectories to seed on iteration `iter` out of `num_samples`.
fn policy_proposal_count(num_samples: usize, fraction: f32, iter: usize, has_policy: bool) -> usize {
    if !has_policy || fraction <= 0.0 || num_samples == 0 {
        return 0;
    }
    if fraction >= 1.0 {
        return num_samples;
    }
    if num_samples == 1 {
        return if iter == 0 { 1 } else { 0 };
    }
    if iter == 0 {
        ((num_samples as f32 * fraction).round() as usize).clamp(1, num_samples - 1)
    } else if num_samples <= 2 {
        0
    } else {
        ((num_samples as f32 * fraction * 0.5).round() as usize).clamp(1, num_samples - 2)
    }
}

/// Evaluate `n_policy` actor-guided proposals plus `exp_sequences` exploratory trajectories in a
/// single unified `engine.batch_size()` GPU rollout pass, reusing `root_cache` at `h = 0`.
#[allow(clippy::too_many_arguments)]
fn eval_mixed_candidates<M: OmniModel>(
    engine: &mut BatchedOmniRolloutEngine<M>,
    root_state: &BatchedOmniState,
    action_space: &ActionSpace,
    config: &OmniPlannerConfig,
    scorer: &ObjectAwareBranchScorer,
    value_head: Option<&WorldValueHead>,
    actor_critic: Option<&OmniActorCritic>,
    root_cache: Option<&RootPolicyCache>,
    n_policy: usize,
    exp_sequences: Vec<Vec<Action>>,
    rng: &mut Rng,
    iter_tag: u64,
) -> Result<PolicyRolloutOutput> {
    evaluate_mixed_omni_trajectories(
        engine,
        root_state,
        action_space,
        config,
        scorer,
        value_head,
        actor_critic,
        root_cache,
        n_policy,
        exp_sequences,
        rng,
        iter_tag,
    )
}

fn build_root_policy_cache<M: OmniModel>(
    engine: &BatchedOmniRolloutEngine<M>,
    root_state: &BatchedOmniState,
    action_space: &ActionSpace,
    config: &OmniPlannerConfig,
    actor_critic: Option<&OmniActorCritic>,
) -> Result<Option<RootPolicyCache>> {
    if let Some(ac) = actor_critic
        && config.policy_prior_fraction > 0.0
        && root_state.broadcast_root
    {
        Ok(Some(RootPolicyCache::build(engine, root_state, action_space, ac)?))
    } else {
        Ok(None)
    }
}

/// Cross-Entropy Method (CEM) for discrete categorical or bounded continuous action spaces,
/// supporting TD-MPC2 policy-guided candidate proposals when `actor_critic` is attached.
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_cem<M: OmniModel>(
    engine: &mut BatchedOmniRolloutEngine<M>,
    root_state: &BatchedOmniState,
    action_space: &ActionSpace,
    config: &OmniPlannerConfig,
    scorer: &ObjectAwareBranchScorer,
    value_head: Option<&WorldValueHead>,
    actor_critic: Option<&OmniActorCritic>,
    rng: &mut Rng,
    warm_start: Option<&OmniWarmStart>,
) -> Result<(PlanResult, OmniWarmStart)> {
    match action_space {
        ActionSpace::Discrete { names } => plan_cem_discrete(
            engine,
            root_state,
            action_space,
            names.len(),
            config,
            scorer,
            value_head,
            actor_critic,
            rng,
            warm_start,
        ),
        ActionSpace::Continuous { dim, low, high, .. } => plan_cem_continuous(
            engine,
            root_state,
            action_space,
            *dim,
            low,
            high,
            config,
            scorer,
            value_head,
            actor_critic,
            rng,
            warm_start,
        ),
    }
}

#[allow(clippy::too_many_arguments)]
fn plan_cem_discrete<M: OmniModel>(
    engine: &mut BatchedOmniRolloutEngine<M>,
    root_state: &BatchedOmniState,
    action_space: &ActionSpace,
    num_actions: usize,
    config: &OmniPlannerConfig,
    scorer: &ObjectAwareBranchScorer,
    value_head: Option<&WorldValueHead>,
    actor_critic: Option<&OmniActorCritic>,
    rng: &mut Rng,
    warm_start: Option<&OmniWarmStart>,
) -> Result<(PlanResult, OmniWarmStart)> {
    let pcfg = &config.planner;
    let horizon = pcfg.horizon;
    let num_samples = pcfg.num_samples;
    let num_elites = pcfg.num_elites;
    let uniform = 1.0 / num_actions as f32;

    let mut probs: Vec<Vec<f32>> = match warm_start {
        Some(OmniWarmStart::CemDiscrete { probs: prev })
            if prev.len() == horizon && prev.iter().all(|p| p.len() == num_actions) =>
        {
            const EXPLORE_MIX: f32 = 0.15;
            prev.iter()
                .map(|p| {
                    let mut mixed: Vec<f32> =
                        p.iter().map(|&v| (1.0 - EXPLORE_MIX) * v + EXPLORE_MIX * uniform).collect();
                    normalize_probs(&mut mixed);
                    mixed
                })
                .collect()
        }
        _ => vec![vec![uniform; num_actions]; horizon],
    };

    let root_cache = build_root_policy_cache(engine, root_state, action_space, config, actor_critic)?;

    let mut best_return = f64::NEG_INFINITY;
    let mut best_survival = 1.0f64;
    let mut best_seq: Vec<Action> = Vec::new();
    let mut imagined_steps = 0usize;
    let mut branches_evaluated = 0usize;

    for iter in 0..pcfg.iterations {
        let n_pol =
            policy_proposal_count(num_samples, config.policy_prior_fraction, iter, actor_critic.is_some());
        let n_exp = num_samples.saturating_sub(n_pol);
        let mut exp_sequences = Vec::with_capacity(n_exp);
        if n_exp > 0 {
            exp_sequences
                .push((0..horizon).map(|t| Action::Discrete(argmax_prob(&probs[t]) as u32)).collect());
            for _ in 1..n_exp {
                exp_sequences.push(
                    probs.iter().map(|p_t| Action::Discrete(sample_categorical(p_t, rng) as u32)).collect(),
                );
            }
        }

        let PolicyRolloutOutput { sequences, returns, survivals, imagined_steps: steps } =
            eval_mixed_candidates(
                engine,
                root_state,
                action_space,
                config,
                scorer,
                value_head,
                actor_critic,
                root_cache.as_ref(),
                n_pol,
                exp_sequences,
                rng,
                iter as u64,
            )?;
        imagined_steps = imagined_steps.saturating_add(steps);
        branches_evaluated = branches_evaluated.saturating_add(sequences.len());

        let mut order: Vec<usize> = (0..sequences.len()).collect();
        order.sort_by(|&a, &b| cmp_desc_f64(returns[a], returns[b]).then_with(|| a.cmp(&b)));

        let iter_best = order[0];
        if best_seq.is_empty() || returns[iter_best] > best_return {
            best_return = returns[iter_best];
            best_survival = survivals[iter_best];
            best_seq = sequences[iter_best].clone();
        }

        let alpha = 1.0 - pcfg.momentum;
        let inv_elites = 1.0 / num_elites as f32;
        let floor = if iter + 1 < pcfg.iterations { 0.15 * uniform } else { 1e-4 * uniform };
        for t in 0..horizon {
            let mut counts = vec![0.0f32; num_actions];
            for &idx in &order[..num_elites] {
                if let Action::Discrete(a) = sequences[idx][t] {
                    counts[a as usize] += inv_elites;
                }
            }
            for a in 0..num_actions {
                probs[t][a] = (pcfg.momentum * probs[t][a] + alpha * counts[a]).max(floor);
            }
            normalize_probs(&mut probs[t]);
        }
    }

    let expected_return = checked_f64_to_f32(best_return, "Cem expected_return")?;
    let survival_prob = checked_f64_to_f32(best_survival.clamp(0.0, 1.0), "Cem survival_prob")?;
    Ok((
        PlanResult {
            best_action: best_seq[0].clone(),
            action_sequence: best_seq,
            expected_return,
            survival_prob,
            branches_evaluated,
            imagined_steps,
        },
        OmniWarmStart::CemDiscrete { probs },
    ))
}

#[allow(clippy::too_many_arguments)]
fn plan_cem_continuous<M: OmniModel>(
    engine: &mut BatchedOmniRolloutEngine<M>,
    root_state: &BatchedOmniState,
    action_space: &ActionSpace,
    dim: usize,
    low: &[f32],
    high: &[f32],
    config: &OmniPlannerConfig,
    scorer: &ObjectAwareBranchScorer,
    value_head: Option<&WorldValueHead>,
    actor_critic: Option<&OmniActorCritic>,
    rng: &mut Rng,
    warm_start: Option<&OmniWarmStart>,
) -> Result<(PlanResult, OmniWarmStart)> {
    let pcfg = &config.planner;
    let horizon = pcfg.horizon;
    let num_samples = pcfg.num_samples;
    let num_elites = pcfg.num_elites;

    let mut means: Vec<Vec<f32>> = match warm_start {
        Some(OmniWarmStart::CemContinuous { means: prev })
            if prev.len() == horizon && prev.iter().all(|m| m.len() == dim) =>
        {
            prev.iter().map(|m| (0..dim).map(|d| m[d].clamp(low[d], high[d])).collect()).collect()
        }
        _ => (0..horizon).map(|_| (0..dim).map(|d| midpoint_f32(low[d], high[d])).collect()).collect(),
    };
    let mut stds: Vec<Vec<f32>> = vec![vec![pcfg.init_std; dim]; horizon];

    let root_cache = build_root_policy_cache(engine, root_state, action_space, config, actor_critic)?;

    let mut best_return = f64::NEG_INFINITY;
    let mut best_survival = 1.0f64;
    let mut best_seq: Vec<Action> = Vec::new();
    let mut imagined_steps = 0usize;
    let mut branches_evaluated = 0usize;

    for iter in 0..pcfg.iterations {
        let n_pol =
            policy_proposal_count(num_samples, config.policy_prior_fraction, iter, actor_critic.is_some());
        let n_exp = num_samples.saturating_sub(n_pol);
        let mut exp_sequences = Vec::with_capacity(n_exp);
        if n_exp > 0 {
            exp_sequences.push(means.iter().map(|m| Action::Continuous(m.clone())).collect());
            for _ in 1..n_exp {
                let mut seq = Vec::with_capacity(horizon);
                for t in 0..horizon {
                    let mut vals = Vec::with_capacity(dim);
                    for d in 0..dim {
                        let v = f64::from(means[t][d]) + f64::from(stds[t][d]) * f64::from(rng.normal());
                        vals.push((v as f32).clamp(low[d], high[d]));
                    }
                    seq.push(Action::Continuous(vals));
                }
                exp_sequences.push(seq);
            }
        }

        let PolicyRolloutOutput { sequences, returns, survivals, imagined_steps: steps } =
            eval_mixed_candidates(
                engine,
                root_state,
                action_space,
                config,
                scorer,
                value_head,
                actor_critic,
                root_cache.as_ref(),
                n_pol,
                exp_sequences,
                rng,
                iter as u64,
            )?;
        imagined_steps = imagined_steps.saturating_add(steps);
        branches_evaluated = branches_evaluated.saturating_add(sequences.len());

        let mut order: Vec<usize> = (0..sequences.len()).collect();
        order.sort_by(|&a, &b| cmp_desc_f64(returns[a], returns[b]).then_with(|| a.cmp(&b)));

        let iter_best = order[0];
        if best_seq.is_empty() || returns[iter_best] > best_return {
            best_return = returns[iter_best];
            best_survival = survivals[iter_best];
            best_seq = sequences[iter_best].clone();
        }

        let mom = f64::from(pcfg.momentum);
        let alpha = 1.0 - mom;
        let inv_elites = 1.0 / num_elites as f64;
        for t in 0..horizon {
            let mut e_mean = vec![0.0f64; dim];
            for &idx in &order[..num_elites] {
                if let Action::Continuous(ref vals) = sequences[idx][t] {
                    for d in 0..dim {
                        e_mean[d] += f64::from(vals[d]) * inv_elites;
                    }
                }
            }
            let mut e_var = vec![0.0f64; dim];
            for &idx in &order[..num_elites] {
                if let Action::Continuous(ref vals) = sequences[idx][t] {
                    for d in 0..dim {
                        let diff = f64::from(vals[d]) - e_mean[d];
                        e_var[d] += diff * diff * inv_elites;
                    }
                }
            }
            for d in 0..dim {
                let updated_mean = mom * f64::from(means[t][d]) + alpha * e_mean[d];
                let updated_std = mom * f64::from(stds[t][d]) + alpha * e_var[d].sqrt();
                means[t][d] = (updated_mean as f32).clamp(low[d], high[d]);
                stds[t][d] = updated_std.clamp(f64::from(pcfg.min_std), f64::from(f32::MAX)) as f32;
            }
        }
    }

    let expected_return = checked_f64_to_f32(best_return, "Cem expected_return")?;
    let survival_prob = checked_f64_to_f32(best_survival.clamp(0.0, 1.0), "Cem survival_prob")?;
    Ok((
        PlanResult {
            best_action: best_seq[0].clone(),
            action_sequence: best_seq,
            expected_return,
            survival_prob,
            branches_evaluated,
            imagined_steps,
        },
        OmniWarmStart::CemContinuous { means },
    ))
}

/// Model Predictive Path Integral (MPPI) with numerically stable `f64` softmax importance weighting
/// and optional TD-MPC2 policy-guided proposals.
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_mppi<M: OmniModel>(
    engine: &mut BatchedOmniRolloutEngine<M>,
    root_state: &BatchedOmniState,
    action_space: &ActionSpace,
    config: &OmniPlannerConfig,
    scorer: &ObjectAwareBranchScorer,
    value_head: Option<&WorldValueHead>,
    actor_critic: Option<&OmniActorCritic>,
    rng: &mut Rng,
    warm_start: Option<&OmniWarmStart>,
) -> Result<(PlanResult, OmniWarmStart)> {
    match action_space {
        ActionSpace::Discrete { names } => plan_mppi_discrete(
            engine,
            root_state,
            action_space,
            names.len(),
            config,
            scorer,
            value_head,
            actor_critic,
            rng,
            warm_start,
        ),
        ActionSpace::Continuous { dim, low, high, .. } => plan_mppi_continuous(
            engine,
            root_state,
            action_space,
            *dim,
            low,
            high,
            config,
            scorer,
            value_head,
            actor_critic,
            rng,
            warm_start,
        ),
    }
}

#[allow(clippy::too_many_arguments)]
fn plan_mppi_discrete<M: OmniModel>(
    engine: &mut BatchedOmniRolloutEngine<M>,
    root_state: &BatchedOmniState,
    action_space: &ActionSpace,
    num_actions: usize,
    config: &OmniPlannerConfig,
    scorer: &ObjectAwareBranchScorer,
    value_head: Option<&WorldValueHead>,
    actor_critic: Option<&OmniActorCritic>,
    rng: &mut Rng,
    warm_start: Option<&OmniWarmStart>,
) -> Result<(PlanResult, OmniWarmStart)> {
    let pcfg = &config.planner;
    let horizon = pcfg.horizon;
    let num_samples = pcfg.num_samples;
    let uniform = 1.0 / num_actions as f32;

    let mut probs: Vec<Vec<f32>> = match warm_start {
        Some(OmniWarmStart::MppiDiscrete { probs: prev })
            if prev.len() == horizon && prev.iter().all(|p| p.len() == num_actions) =>
        {
            const EXPLORE_MIX: f32 = 0.15;
            prev.iter()
                .map(|p| {
                    let mut mixed: Vec<f32> =
                        p.iter().map(|&v| (1.0 - EXPLORE_MIX) * v + EXPLORE_MIX * uniform).collect();
                    normalize_probs(&mut mixed);
                    mixed
                })
                .collect()
        }
        _ => vec![vec![uniform; num_actions]; horizon],
    };

    let root_cache = build_root_policy_cache(engine, root_state, action_space, config, actor_critic)?;

    let mut best_return = f64::NEG_INFINITY;
    let mut best_survival = 1.0f64;
    let mut best_seq: Vec<Action> = Vec::new();
    let mut last_sequences: Vec<Vec<Action>> = Vec::new();
    let mut last_returns: Vec<f64> = Vec::new();
    let mut last_survivals: Vec<f64> = Vec::new();
    let mut imagined_steps = 0usize;
    let mut branches_evaluated = 0usize;

    for iter in 0..pcfg.iterations {
        let n_pol =
            policy_proposal_count(num_samples, config.policy_prior_fraction, iter, actor_critic.is_some());
        let n_exp = num_samples.saturating_sub(n_pol);
        let mut exp_sequences = Vec::with_capacity(n_exp);
        if n_exp > 0 {
            exp_sequences
                .push((0..horizon).map(|t| Action::Discrete(argmax_prob(&probs[t]) as u32)).collect());
            for _ in 1..n_exp {
                exp_sequences.push(
                    probs.iter().map(|p_t| Action::Discrete(sample_categorical(p_t, rng) as u32)).collect(),
                );
            }
        }

        let PolicyRolloutOutput { sequences, returns, survivals, imagined_steps: steps } =
            eval_mixed_candidates(
                engine,
                root_state,
                action_space,
                config,
                scorer,
                value_head,
                actor_critic,
                root_cache.as_ref(),
                n_pol,
                exp_sequences,
                rng,
                iter as u64,
            )?;
        imagined_steps = imagined_steps.saturating_add(steps);
        branches_evaluated = branches_evaluated.saturating_add(sequences.len());

        for (idx, &ret) in returns.iter().enumerate() {
            if best_seq.is_empty() || ret > best_return {
                best_return = ret;
                best_survival = survivals[idx];
                best_seq = sequences[idx].clone();
            }
        }

        let weights = softmax_importance_weights(&returns, pcfg.temperature);
        let keep_floor = if iter + 1 < pcfg.iterations { 0.15 * uniform } else { 0.0 };
        for t in 0..horizon {
            let mut next_p = vec![0.0f64; num_actions];
            for (b, seq) in sequences.iter().enumerate() {
                if let Action::Discrete(a) = seq[t] {
                    next_p[a as usize] += weights[b];
                }
            }
            for a in 0..num_actions {
                probs[t][a] = (next_p[a] as f32).max(keep_floor);
            }
            normalize_probs(&mut probs[t]);
        }

        if iter + 1 == pcfg.iterations {
            last_sequences = sequences;
            last_returns = returns;
            last_survivals = survivals;
        }
    }

    let mode_seq: Vec<Action> =
        (0..horizon).map(|t| Action::Discrete(argmax_prob(&probs[t]) as u32)).collect();
    let (mode_ret, mode_surv) = if let Some(pos) = last_sequences.iter().position(|s| *s == mode_seq) {
        (last_returns[pos], last_survivals[pos])
    } else {
        let verify = evaluate_omni_trajectories(
            engine,
            root_state,
            std::slice::from_ref(&mode_seq),
            config,
            scorer,
            value_head,
            actor_critic,
            pcfg.iterations as u64,
        )?;
        imagined_steps = imagined_steps.saturating_add(verify.imagined_steps);
        branches_evaluated = branches_evaluated.saturating_add(1);
        (verify.returns[0], verify.survivals[0])
    };

    let (action_sequence, final_ret, final_surv) = if mode_ret >= best_return {
        (mode_seq, mode_ret, mode_surv)
    } else {
        (best_seq, best_return, best_survival)
    };

    let expected_return = checked_f64_to_f32(final_ret, "Mppi expected_return")?;
    let survival_prob = checked_f64_to_f32(final_surv.clamp(0.0, 1.0), "Mppi survival_prob")?;
    Ok((
        PlanResult {
            best_action: action_sequence[0].clone(),
            action_sequence,
            expected_return,
            survival_prob,
            branches_evaluated,
            imagined_steps,
        },
        OmniWarmStart::MppiDiscrete { probs },
    ))
}

#[allow(clippy::too_many_arguments)]
fn plan_mppi_continuous<M: OmniModel>(
    engine: &mut BatchedOmniRolloutEngine<M>,
    root_state: &BatchedOmniState,
    action_space: &ActionSpace,
    dim: usize,
    low: &[f32],
    high: &[f32],
    config: &OmniPlannerConfig,
    scorer: &ObjectAwareBranchScorer,
    value_head: Option<&WorldValueHead>,
    actor_critic: Option<&OmniActorCritic>,
    rng: &mut Rng,
    warm_start: Option<&OmniWarmStart>,
) -> Result<(PlanResult, OmniWarmStart)> {
    let pcfg = &config.planner;
    let horizon = pcfg.horizon;
    let num_samples = pcfg.num_samples;

    let mut nominal: Vec<Vec<f32>> = match warm_start {
        Some(OmniWarmStart::MppiContinuous { nominal: prev })
            if prev.len() == horizon && prev.iter().all(|m| m.len() == dim) =>
        {
            prev.iter().map(|m| (0..dim).map(|d| m[d].clamp(low[d], high[d])).collect()).collect()
        }
        _ => (0..horizon).map(|_| (0..dim).map(|d| midpoint_f32(low[d], high[d])).collect()).collect(),
    };

    let root_cache = build_root_policy_cache(engine, root_state, action_space, config, actor_critic)?;

    let mut best_return = f64::NEG_INFINITY;
    let mut best_survival = 1.0f64;
    let mut best_seq: Vec<Action> = Vec::new();
    let mut last_sequences: Vec<Vec<Action>> = Vec::new();
    let mut last_returns: Vec<f64> = Vec::new();
    let mut last_survivals: Vec<f64> = Vec::new();
    let mut imagined_steps = 0usize;
    let mut branches_evaluated = 0usize;

    for iter in 0..pcfg.iterations {
        let sigma = (pcfg.init_std * 0.7_f32.powi(iter as i32)).max(pcfg.min_std);
        let n_pol =
            policy_proposal_count(num_samples, config.policy_prior_fraction, iter, actor_critic.is_some());
        let n_exp = num_samples.saturating_sub(n_pol);
        let mut exp_sequences = Vec::with_capacity(n_exp);
        if n_exp > 0 {
            exp_sequences.push(nominal.iter().map(|m| Action::Continuous(m.clone())).collect());
            for _ in 1..n_exp {
                let mut seq = Vec::with_capacity(horizon);
                for nom_t in &nominal {
                    let mut vals = Vec::with_capacity(dim);
                    for d in 0..dim {
                        let v = f64::from(nom_t[d]) + f64::from(sigma) * f64::from(rng.normal());
                        vals.push((v as f32).clamp(low[d], high[d]));
                    }
                    seq.push(Action::Continuous(vals));
                }
                exp_sequences.push(seq);
            }
        }

        let PolicyRolloutOutput { sequences, returns, survivals, imagined_steps: steps } =
            eval_mixed_candidates(
                engine,
                root_state,
                action_space,
                config,
                scorer,
                value_head,
                actor_critic,
                root_cache.as_ref(),
                n_pol,
                exp_sequences,
                rng,
                iter as u64,
            )?;
        imagined_steps = imagined_steps.saturating_add(steps);
        branches_evaluated = branches_evaluated.saturating_add(sequences.len());

        for (idx, &ret) in returns.iter().enumerate() {
            if best_seq.is_empty() || ret > best_return {
                best_return = ret;
                best_survival = survivals[idx];
                best_seq = sequences[idx].clone();
            }
        }

        let weights = softmax_importance_weights(&returns, pcfg.temperature);
        for t in 0..horizon {
            let mut next_u = vec![0.0f64; dim];
            for (b, seq) in sequences.iter().enumerate() {
                if let Action::Continuous(ref vals) = seq[t] {
                    for d in 0..dim {
                        next_u[d] += weights[b] * f64::from(vals[d]);
                    }
                }
            }
            for d in 0..dim {
                nominal[t][d] = (next_u[d] as f32).clamp(low[d], high[d]);
            }
        }

        if iter + 1 == pcfg.iterations {
            last_sequences = sequences;
            last_returns = returns;
            last_survivals = survivals;
        }
    }

    let synth_seq: Vec<Action> = nominal.iter().map(|m| Action::Continuous(m.clone())).collect();
    let (synth_ret, synth_surv) = if let Some(pos) = last_sequences.iter().position(|s| *s == synth_seq) {
        (last_returns[pos], last_survivals[pos])
    } else {
        let verify = evaluate_omni_trajectories(
            engine,
            root_state,
            std::slice::from_ref(&synth_seq),
            config,
            scorer,
            value_head,
            actor_critic,
            pcfg.iterations as u64,
        )?;
        imagined_steps = imagined_steps.saturating_add(verify.imagined_steps);
        branches_evaluated = branches_evaluated.saturating_add(1);
        (verify.returns[0], verify.survivals[0])
    };

    let (action_sequence, final_ret, final_surv) = if synth_ret >= best_return {
        (synth_seq, synth_ret, synth_surv)
    } else {
        nominal = best_seq
            .iter()
            .map(|a| match a {
                Action::Continuous(v) => v.clone(),
                Action::Discrete(_) => vec![0.0; dim],
            })
            .collect();
        (best_seq, best_return, best_survival)
    };

    let expected_return = checked_f64_to_f32(final_ret, "Mppi expected_return")?;
    let survival_prob = checked_f64_to_f32(final_surv.clamp(0.0, 1.0), "Mppi survival_prob")?;
    Ok((
        PlanResult {
            best_action: action_sequence[0].clone(),
            action_sequence,
            expected_return,
            survival_prob,
            branches_evaluated,
            imagined_steps,
        },
        OmniWarmStart::MppiContinuous { nominal },
    ))
}
