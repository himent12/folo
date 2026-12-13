//! Cross-Entropy Method (CEM) trajectory optimization planner ([`super::PlannerKind::Cem`]) plus
//! shared discrete/continuous distribution warm-start and sampling helpers reused by MPPI.
//!
//! Compiles cleanly to `wasm32-unknown-unknown`.

use folo_core::rng::Rng;
use folo_data::world::{Action, ActionSpace};

use crate::batched_rollout::{BatchedRolloutEngine, BatchedRolloutState};
use crate::error::Result;
use crate::model::WorldModel;

use super::beam::cmp_desc_f64;
use super::scoring::{BranchScorer, checked_f64_to_f32, evaluate_trajectories};
use super::{PlanResult, PlannerConfig, midpoint_f32, sample_categorical};

/// Warm-start distribution state persisted between consecutive CEM or MPPI planning calls.
#[derive(Debug, Clone)]
pub(crate) enum DistWarmStart {
    /// Per-step categorical probabilities `[horizon][num_actions]`.
    Discrete { probs: Vec<Vec<f32>> },
    /// Per-step continuous nominal / mean action vectors `[horizon][dim]`.
    Continuous { means: Vec<Vec<f32>> },
}

impl DistWarmStart {
    /// Shift horizon distribution forward by one macro-step (`step t <- step t+1`) and reset the
    /// newly exposed tail step `H - 1` to the uninformed prior.
    pub(crate) fn shift(&mut self, action_space: &ActionSpace) {
        match (self, action_space) {
            (Self::Discrete { probs }, ActionSpace::Discrete { names }) if !probs.is_empty() => {
                probs.rotate_left(1);
                let uniform = 1.0 / names.len() as f32;
                if let Some(last) = probs.last_mut() {
                    *last = vec![uniform; names.len()];
                }
            }
            (Self::Continuous { means }, ActionSpace::Continuous { dim, low, high, .. })
                if !means.is_empty() =>
            {
                means.rotate_left(1);
                if let Some(last) = means.last_mut() {
                    *last = (0..*dim).map(|d| midpoint_f32(low[d], high[d])).collect();
                }
            }
            _ => {}
        }
    }

    /// Extract the greedy mode / nominal action sequence from the stored distribution.
    pub(crate) fn nominal_sequence(&self) -> Vec<Action> {
        match self {
            Self::Discrete { probs } => {
                probs.iter().map(|p| Action::Discrete(argmax_prob(p) as u32)).collect()
            }
            Self::Continuous { means } => means.iter().map(|m| Action::Continuous(m.clone())).collect(),
        }
    }
}

pub(crate) fn init_discrete_probs(
    horizon: usize,
    num_actions: usize,
    warm_start: Option<&DistWarmStart>,
) -> Vec<Vec<f32>> {
    let uniform = 1.0 / num_actions as f32;
    match warm_start {
        Some(DistWarmStart::Discrete { probs: prev })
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
    }
}

pub(crate) fn init_continuous_means(
    horizon: usize,
    dim: usize,
    low: &[f32],
    high: &[f32],
    warm_start: Option<&DistWarmStart>,
) -> Vec<Vec<f32>> {
    match warm_start {
        Some(DistWarmStart::Continuous { means: prev })
            if prev.len() == horizon && prev.iter().all(|m| m.len() == dim) =>
        {
            prev.iter().map(|m| (0..dim).map(|d| m[d].clamp(low[d], high[d])).collect()).collect()
        }
        _ => (0..horizon).map(|_| (0..dim).map(|d| midpoint_f32(low[d], high[d])).collect()).collect(),
    }
}

pub(crate) fn sample_discrete_sequences(
    probs: &[Vec<f32>],
    num_samples: usize,
    rng: &mut Rng,
) -> Vec<Vec<Action>> {
    let mut sequences = Vec::with_capacity(num_samples);
    // Sample 0 deterministically evaluates the current distribution mode (elitist safeguard).
    sequences.push(probs.iter().map(|p| Action::Discrete(argmax_prob(p) as u32)).collect());
    for _ in 1..num_samples {
        sequences.push(probs.iter().map(|p| Action::Discrete(sample_categorical(p, rng) as u32)).collect());
    }
    sequences
}

pub(crate) fn sample_continuous_sequences(
    means: &[Vec<f32>],
    stds: &[Vec<f32>],
    low: &[f32],
    high: &[f32],
    num_samples: usize,
    rng: &mut Rng,
) -> Vec<Vec<Action>> {
    let dim = low.len();
    let mut sequences = Vec::with_capacity(num_samples);
    // Sample 0 deterministically evaluates the current nominal/mean trajectory.
    sequences.push(means.iter().map(|m| Action::Continuous(m.clone())).collect());
    for _ in 1..num_samples {
        let mut seq = Vec::with_capacity(means.len());
        for (m_t, s_t) in means.iter().zip(stds) {
            let mut vals = Vec::with_capacity(dim);
            for d in 0..dim {
                let v = f64::from(m_t[d]) + f64::from(s_t[d]) * f64::from(rng.normal());
                vals.push((v as f32).clamp(low[d], high[d]));
            }
            seq.push(Action::Continuous(vals));
        }
        sequences.push(seq);
    }
    sequences
}

pub(crate) fn finalize_plan_result(
    action_sequence: Vec<Action>,
    ret: f64,
    surv: f64,
    branches_evaluated: usize,
    imagined_steps: usize,
    label: &str,
) -> Result<PlanResult> {
    let expected_return = checked_f64_to_f32(ret, &format!("{label} expected_return"))?;
    let survival_prob = checked_f64_to_f32(surv.clamp(0.0, 1.0), &format!("{label} survival_prob"))?;
    Ok(PlanResult {
        best_action: action_sequence[0].clone(),
        action_sequence,
        expected_return,
        survival_prob,
        branches_evaluated,
        imagined_steps,
    })
}

/// Shared discrete/continuous optimization distribution state for CEM and MPPI.
pub(crate) enum DistState {
    Discrete { probs: Vec<Vec<f32>>, num_actions: usize, uniform: f32 },
    Continuous { means: Vec<Vec<f32>>, stds: Vec<Vec<f32>>, dim: usize },
}

impl DistState {
    pub(crate) fn new(
        action_space: &ActionSpace,
        horizon: usize,
        init_std: f32,
        warm_start: Option<&DistWarmStart>,
    ) -> Self {
        match action_space {
            ActionSpace::Discrete { names } => Self::Discrete {
                probs: init_discrete_probs(horizon, names.len(), warm_start),
                num_actions: names.len(),
                uniform: 1.0 / names.len() as f32,
            },
            ActionSpace::Continuous { dim, low, high, .. } => Self::Continuous {
                means: init_continuous_means(horizon, *dim, low, high, warm_start),
                stds: vec![vec![init_std; *dim]; horizon],
                dim: *dim,
            },
        }
    }

    pub(crate) fn sample(
        &self,
        action_space: &ActionSpace,
        num_samples: usize,
        sigma_override: Option<f32>,
        rng: &mut Rng,
    ) -> Vec<Vec<Action>> {
        match (self, action_space) {
            (Self::Discrete { probs, .. }, _) => sample_discrete_sequences(probs, num_samples, rng),
            (Self::Continuous { means, stds, dim }, ActionSpace::Continuous { low, high, .. }) => {
                if let Some(sigma) = sigma_override {
                    let s = vec![vec![sigma; *dim]; means.len()];
                    sample_continuous_sequences(means, &s, low, high, num_samples, rng)
                } else {
                    sample_continuous_sequences(means, stds, low, high, num_samples, rng)
                }
            }
            _ => unreachable!(),
        }
    }

    pub(crate) fn nominal_sequence(&self) -> Vec<Action> {
        match self {
            Self::Discrete { probs, .. } => {
                probs.iter().map(|p| Action::Discrete(argmax_prob(p) as u32)).collect()
            }
            Self::Continuous { means, .. } => means.iter().map(|m| Action::Continuous(m.clone())).collect(),
        }
    }

    pub(crate) fn into_warm_start(self) -> DistWarmStart {
        match self {
            Self::Discrete { probs, .. } => DistWarmStart::Discrete { probs },
            Self::Continuous { means, .. } => DistWarmStart::Continuous { means },
        }
    }
}

/// Run Cross-Entropy Method trajectory optimization over `config.iterations` rounds.
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_cem<'a, W: WorldModel>(
    engine: &mut BatchedRolloutEngine<W>,
    root_state: &BatchedRolloutState,
    action_space: &ActionSpace,
    config: &PlannerConfig,
    rng: &mut Rng,
    warm_start: Option<&DistWarmStart>,
    mut scorer: Option<&mut (dyn BranchScorer + 'a)>,
) -> Result<(PlanResult, DistWarmStart)> {
    let horizon = config.horizon;
    let num_samples = config.num_samples;
    let num_elites = config.num_elites;
    let mut state = DistState::new(action_space, horizon, config.init_std, warm_start);

    let mut best_return = f64::NEG_INFINITY;
    let mut best_survival = 1.0f64;
    let mut best_seq: Vec<Action> = Vec::new();
    let mut imagined_steps = 0usize;
    let mut branches_evaluated = 0usize;

    for iter in 0..config.iterations {
        let sequences = state.sample(action_space, num_samples, None, rng);

        let eval = evaluate_trajectories(
            engine,
            root_state,
            &sequences,
            config,
            iter as u64,
            scorer.as_deref_mut(),
        )?;
        imagined_steps = imagined_steps.saturating_add(eval.imagined_steps);
        branches_evaluated = branches_evaluated.saturating_add(num_samples);

        let mut order: Vec<usize> = (0..num_samples).collect();
        order.sort_by(|&a, &b| cmp_desc_f64(eval.returns[a], eval.returns[b]).then_with(|| a.cmp(&b)));

        let iter_best = order[0];
        if best_seq.is_empty() || eval.returns[iter_best] > best_return {
            best_return = eval.returns[iter_best];
            best_survival = eval.survivals[iter_best];
            best_seq = sequences[iter_best].clone();
        }

        match (&mut state, action_space) {
            (DistState::Discrete { probs, num_actions, uniform }, _) => {
                let alpha = 1.0 - config.momentum;
                let inv_elites = 1.0 / num_elites as f32;
                let floor = if iter + 1 < config.iterations { 0.15 * *uniform } else { 1e-4 * *uniform };
                for (t, p_t) in probs.iter_mut().enumerate() {
                    let mut counts = vec![0.0f32; *num_actions];
                    for &idx in &order[..num_elites] {
                        if let Action::Discrete(a) = sequences[idx][t] {
                            counts[a as usize] += inv_elites;
                        }
                    }
                    for a in 0..*num_actions {
                        p_t[a] = (config.momentum * p_t[a] + alpha * counts[a]).max(floor);
                    }
                    normalize_probs(p_t);
                }
            }
            (DistState::Continuous { means, stds, dim }, ActionSpace::Continuous { low, high, .. }) => {
                let mom = f64::from(config.momentum);
                let alpha = 1.0 - mom;
                let inv_elites = 1.0 / num_elites as f64;
                for t in 0..horizon {
                    let mut e_mean = vec![0.0f64; *dim];
                    for &idx in &order[..num_elites] {
                        if let Action::Continuous(ref vals) = sequences[idx][t] {
                            for d in 0..*dim {
                                e_mean[d] += f64::from(vals[d]) * inv_elites;
                            }
                        }
                    }
                    let mut e_var = vec![0.0f64; *dim];
                    for &idx in &order[..num_elites] {
                        if let Action::Continuous(ref vals) = sequences[idx][t] {
                            for d in 0..*dim {
                                let diff = f64::from(vals[d]) - e_mean[d];
                                e_var[d] += diff * diff * inv_elites;
                            }
                        }
                    }
                    for d in 0..*dim {
                        let updated_mean = mom * f64::from(means[t][d]) + alpha * e_mean[d];
                        let updated_std = mom * f64::from(stds[t][d]) + alpha * e_var[d].sqrt();
                        means[t][d] = (updated_mean as f32).clamp(low[d], high[d]);
                        stds[t][d] = updated_std.clamp(f64::from(config.min_std), f64::from(f32::MAX)) as f32;
                    }
                }
            }
            _ => unreachable!(),
        }
    }

    let result = finalize_plan_result(
        best_seq,
        best_return,
        best_survival,
        branches_evaluated,
        imagined_steps,
        "Cem",
    )?;
    Ok((result, state.into_warm_start()))
}

pub(crate) fn argmax_prob(probs: &[f32]) -> usize {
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

pub(crate) fn normalize_probs(probs: &mut [f32]) {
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
