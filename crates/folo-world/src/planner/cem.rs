//! Cross-Entropy Method (CEM) trajectory optimization planner ([`super::PlannerKind::Cem`]) for
//! both discrete (categorical) and continuous (diagonal Gaussian) action spaces with warm-start
//! sequence shifting.
//!
//! Compiles cleanly to `wasm32-unknown-unknown`.

use std::cmp::Ordering;

use folo_core::rng::Rng;
use folo_data::world::{Action, ActionSpace};

use crate::batched_rollout::{BatchedRolloutEngine, BatchedRolloutState};
use crate::error::Result;
use crate::model::WorldModel;

use super::scoring::{BranchScorer, checked_f64_to_f32, evaluate_trajectories};
use super::{PlanResult, PlannerConfig, midpoint_f32, sample_categorical};

/// Warm-start distribution state persisted between consecutive CEM planning calls.
#[derive(Debug, Clone)]
pub(crate) enum CemWarmStart {
    /// Per-step categorical probabilities `[horizon][num_actions]`.
    Discrete { probs: Vec<Vec<f32>> },
    /// Per-step diagonal Gaussian means `[horizon][dim]` (std re-inflates to `init_std` on replan).
    Continuous { means: Vec<Vec<f32>> },
}

impl CemWarmStart {
    /// Shift horizon distribution forward by one macro-step (`step t <- step t+1`) and reset the
    /// newly exposed tail step `H - 1` to the uninformed prior.
    pub(crate) fn shift(&mut self, action_space: &ActionSpace) {
        match (self, action_space) {
            (Self::Discrete { probs }, ActionSpace::Discrete { names }) => {
                if probs.is_empty() {
                    return;
                }
                probs.rotate_left(1);
                let uniform = 1.0 / names.len() as f32;
                if let Some(last) = probs.last_mut() {
                    *last = vec![uniform; names.len()];
                }
            }
            (Self::Continuous { means }, ActionSpace::Continuous { dim, low, high, .. }) => {
                if means.is_empty() {
                    return;
                }
                means.rotate_left(1);
                if let Some(last) = means.last_mut() {
                    *last = (0..*dim).map(|d| midpoint_f32(low[d], high[d])).collect();
                }
            }
            _ => {}
        }
    }

    /// Extract the greedy mode / mean action sequence from the stored distribution.
    pub(crate) fn nominal_sequence(&self) -> Vec<Action> {
        match self {
            Self::Discrete { probs } => {
                probs.iter().map(|p| Action::Discrete(argmax_prob(p) as u32)).collect()
            }
            Self::Continuous { means } => means.iter().map(|m| Action::Continuous(m.clone())).collect(),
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
    warm_start: Option<&CemWarmStart>,
    scorer: Option<&mut (dyn BranchScorer + 'a)>,
) -> Result<(PlanResult, CemWarmStart)> {
    match action_space {
        ActionSpace::Discrete { names } => {
            plan_cem_discrete(engine, root_state, names.len(), config, rng, warm_start, scorer)
        }
        ActionSpace::Continuous { dim, low, high, .. } => {
            plan_cem_continuous(engine, root_state, *dim, low, high, config, rng, warm_start, scorer)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn plan_cem_discrete<'a, W: WorldModel>(
    engine: &mut BatchedRolloutEngine<W>,
    root_state: &BatchedRolloutState,
    num_actions: usize,
    config: &PlannerConfig,
    rng: &mut Rng,
    warm_start: Option<&CemWarmStart>,
    mut scorer: Option<&mut (dyn BranchScorer + 'a)>,
) -> Result<(PlanResult, CemWarmStart)> {
    let horizon = config.horizon;
    let num_samples = config.num_samples;
    let num_elites = config.num_elites;
    let uniform = 1.0 / num_actions as f32;

    // Initialize per-step categorical probabilities (blending warm start with mild uniform exploration).
    let mut probs: Vec<Vec<f32>> = match warm_start {
        Some(CemWarmStart::Discrete { probs: prev })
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

    let mut best_return = f64::NEG_INFINITY;
    let mut best_survival = 1.0f64;
    let mut best_seq: Vec<Action> = Vec::new();
    let mut imagined_steps = 0usize;
    let mut branches_evaluated = 0usize;

    for iter in 0..config.iterations {
        let mut sequences = Vec::with_capacity(num_samples);
        // Sample 0 deterministically evaluates the current distribution mode (elitist safeguard).
        let mode_seq: Vec<Action> =
            (0..horizon).map(|t| Action::Discrete(argmax_prob(&probs[t]) as u32)).collect();
        sequences.push(mode_seq);
        for _ in 1..num_samples {
            let mut seq = Vec::with_capacity(horizon);
            for p_t in &probs {
                seq.push(Action::Discrete(sample_categorical(p_t, rng) as u32));
            }
            sequences.push(seq);
        }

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

        // Momentum-update categorical distribution from top `num_elites` trajectories.
        // Maintain a small Laplace exploration floor during intermediate iterations (analogous to
        // `min_std` in continuous CEM) so deeper horizon steps do not collapse before earlier steps
        // converge.
        let alpha = 1.0 - config.momentum;
        let inv_elites = 1.0 / num_elites as f32;
        let floor = if iter + 1 < config.iterations { 0.15 * uniform } else { 1e-4 * uniform };
        for t in 0..horizon {
            let mut counts = vec![0.0f32; num_actions];
            for &idx in &order[..num_elites] {
                if let Action::Discrete(a) = sequences[idx][t] {
                    counts[a as usize] += inv_elites;
                }
            }
            for a in 0..num_actions {
                probs[t][a] = (config.momentum * probs[t][a] + alpha * counts[a]).max(floor);
            }
            normalize_probs(&mut probs[t]);
        }
    }

    let expected_return = checked_f64_to_f32(best_return, "Cem expected_return")?;
    let survival_prob = checked_f64_to_f32(best_survival.clamp(0.0, 1.0), "Cem survival_prob")?;
    let result = PlanResult {
        best_action: best_seq[0].clone(),
        action_sequence: best_seq,
        expected_return,
        survival_prob,
        branches_evaluated,
        imagined_steps,
    };
    Ok((result, CemWarmStart::Discrete { probs }))
}

#[allow(clippy::too_many_arguments)]
fn plan_cem_continuous<'a, W: WorldModel>(
    engine: &mut BatchedRolloutEngine<W>,
    root_state: &BatchedRolloutState,
    dim: usize,
    low: &[f32],
    high: &[f32],
    config: &PlannerConfig,
    rng: &mut Rng,
    warm_start: Option<&CemWarmStart>,
    mut scorer: Option<&mut (dyn BranchScorer + 'a)>,
) -> Result<(PlanResult, CemWarmStart)> {
    let horizon = config.horizon;
    let num_samples = config.num_samples;
    let num_elites = config.num_elites;

    let mut means: Vec<Vec<f32>> = match warm_start {
        Some(CemWarmStart::Continuous { means: prev })
            if prev.len() == horizon && prev.iter().all(|m| m.len() == dim) =>
        {
            prev.iter().map(|m| (0..dim).map(|d| m[d].clamp(low[d], high[d])).collect()).collect()
        }
        _ => (0..horizon).map(|_| (0..dim).map(|d| midpoint_f32(low[d], high[d])).collect()).collect(),
    };
    let mut stds: Vec<Vec<f32>> = vec![vec![config.init_std; dim]; horizon];

    let mut best_return = f64::NEG_INFINITY;
    let mut best_survival = 1.0f64;
    let mut best_seq: Vec<Action> = Vec::new();
    let mut imagined_steps = 0usize;
    let mut branches_evaluated = 0usize;

    for iter in 0..config.iterations {
        let mut sequences = Vec::with_capacity(num_samples);
        // Sample 0 deterministically evaluates the current mean sequence.
        let mean_seq: Vec<Action> = means.iter().map(|m| Action::Continuous(m.clone())).collect();
        sequences.push(mean_seq);
        for _ in 1..num_samples {
            let mut seq = Vec::with_capacity(horizon);
            for t in 0..horizon {
                let mut vals = Vec::with_capacity(dim);
                for d in 0..dim {
                    let v = f64::from(means[t][d]) + f64::from(stds[t][d]) * f64::from(rng.normal());
                    vals.push((v as f32).clamp(low[d], high[d]));
                }
                seq.push(Action::Continuous(vals));
            }
            sequences.push(seq);
        }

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

        // Refit diagonal Gaussian (mean, std) from top `num_elites` in `f64` with momentum, bounds
        // clamping, and `f32::MAX` cap so extreme bounds never overflow `stds` to `+inf`.
        let mom = f64::from(config.momentum);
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
                stds[t][d] = updated_std.clamp(f64::from(config.min_std), f64::from(f32::MAX)) as f32;
            }
        }
    }

    let expected_return = checked_f64_to_f32(best_return, "Cem expected_return")?;
    let survival_prob = checked_f64_to_f32(best_survival.clamp(0.0, 1.0), "Cem survival_prob")?;
    let result = PlanResult {
        best_action: best_seq[0].clone(),
        action_sequence: best_seq,
        expected_return,
        survival_prob,
        branches_evaluated,
        imagined_steps,
    };
    Ok((result, CemWarmStart::Continuous { means }))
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

#[inline]
fn cmp_desc_f64(a: f64, b: f64) -> Ordering {
    b.partial_cmp(&a).unwrap_or(Ordering::Equal)
}
