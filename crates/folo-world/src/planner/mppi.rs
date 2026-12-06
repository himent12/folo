//! Model Predictive Path Integral (MPPI) planner ([`super::PlannerKind::Mppi`]) with numerically
//! stable softmax importance weighting and warm-start sequence shifting.
//!
//! Compiles cleanly to `wasm32-unknown-unknown`.

use folo_core::rng::Rng;
use folo_data::world::{Action, ActionSpace};

use crate::batched_rollout::{BatchedRolloutEngine, BatchedRolloutState};
use crate::error::Result;
use crate::model::WorldModel;

use super::cem::{argmax_prob, normalize_probs};
use super::scoring::{BranchScorer, evaluate_trajectories};
use super::{PlanResult, PlannerConfig, midpoint_f32, sample_categorical};

/// Warm-start nominal plan persisted between consecutive MPPI planning calls.
#[derive(Debug, Clone)]
pub(crate) enum MppiWarmStart {
    /// Per-step discrete action probabilities `[horizon][num_actions]`.
    Discrete { probs: Vec<Vec<f32>> },
    /// Per-step continuous nominal action vectors `[horizon][dim]`.
    Continuous { nominal: Vec<Vec<f32>> },
}

impl MppiWarmStart {
    /// Shift nominal plan forward by one macro-step (`step t <- step t+1`) and reset step `H - 1`.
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
            (Self::Continuous { nominal }, ActionSpace::Continuous { dim, low, high, .. }) => {
                if nominal.is_empty() {
                    return;
                }
                nominal.rotate_left(1);
                if let Some(last) = nominal.last_mut() {
                    *last = (0..*dim).map(|d| midpoint_f32(low[d], high[d])).collect();
                }
            }
            _ => {}
        }
    }

    /// Extract the current nominal action sequence.
    pub(crate) fn nominal_sequence(&self) -> Vec<Action> {
        match self {
            Self::Discrete { probs } => {
                probs.iter().map(|p| Action::Discrete(argmax_prob(p) as u32)).collect()
            }
            Self::Continuous { nominal } => nominal.iter().map(|m| Action::Continuous(m.clone())).collect(),
        }
    }
}

/// Run MPPI trajectory optimization over `config.iterations` rounds.
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_mppi<'a, W: WorldModel>(
    engine: &mut BatchedRolloutEngine<W>,
    root_state: &BatchedRolloutState,
    action_space: &ActionSpace,
    config: &PlannerConfig,
    rng: &mut Rng,
    warm_start: Option<&MppiWarmStart>,
    scorer: Option<&mut (dyn BranchScorer + 'a)>,
) -> Result<(PlanResult, MppiWarmStart)> {
    match action_space {
        ActionSpace::Discrete { names } => {
            plan_mppi_discrete(engine, root_state, names.len(), config, rng, warm_start, scorer)
        }
        ActionSpace::Continuous { dim, low, high, .. } => {
            plan_mppi_continuous(engine, root_state, *dim, low, high, config, rng, warm_start, scorer)
        }
    }
}

/// Compute numerically stable softmax importance weights `softmax((return_b - max_return) / temp)`
/// in `f64`, guaranteeing `sum(weights) == 1.0` with zero overflow or division by zero.
pub(crate) fn softmax_importance_weights(returns: &[f32], temperature: f32) -> Vec<f64> {
    if returns.is_empty() {
        return Vec::new();
    }
    let max_r = returns.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let temp = f64::from(temperature);
    let mut weights = Vec::with_capacity(returns.len());
    let mut sum = 0.0f64;
    for &r in returns {
        let exponent = (f64::from(r) - f64::from(max_r)) / temp;
        let w = exponent.exp();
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

#[allow(clippy::too_many_arguments)]
fn plan_mppi_discrete<'a, W: WorldModel>(
    engine: &mut BatchedRolloutEngine<W>,
    root_state: &BatchedRolloutState,
    num_actions: usize,
    config: &PlannerConfig,
    rng: &mut Rng,
    warm_start: Option<&MppiWarmStart>,
    mut scorer: Option<&mut (dyn BranchScorer + 'a)>,
) -> Result<(PlanResult, MppiWarmStart)> {
    let horizon = config.horizon;
    let num_samples = config.num_samples;
    let uniform = 1.0 / num_actions as f32;

    let mut probs: Vec<Vec<f32>> = match warm_start {
        Some(MppiWarmStart::Discrete { probs: prev })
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

    let mut weighted_return = 0.0f32;
    let mut weighted_survival = 1.0f32;
    let mut imagined_steps = 0usize;
    let mut branches_evaluated = 0usize;

    for iter in 0..config.iterations {
        let mut sequences = Vec::with_capacity(num_samples);
        // Sample 0 evaluates the current nominal mode deterministically.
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

        let weights = softmax_importance_weights(&eval.returns, config.temperature);
        let exp_r: f64 = weights.iter().zip(&eval.returns).map(|(&w, &r)| w * f64::from(r)).sum();
        let exp_s: f64 = weights.iter().zip(&eval.survivals).map(|(&w, &s)| w * f64::from(s)).sum();
        weighted_return = exp_r as f32;
        weighted_survival = (exp_s as f32).clamp(0.0, 1.0);

        // Update per-step discrete probabilities via importance-weighted action frequencies,
        // keeping a small exploration floor on intermediate iterations to avoid premature collapse.
        let keep_floor =
            if iter + 1 < config.iterations { (0.15 / num_actions as f32).min(0.25 * uniform) } else { 0.0 };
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
    }

    let action_sequence: Vec<Action> =
        (0..horizon).map(|t| Action::Discrete(argmax_prob(&probs[t]) as u32)).collect();
    let result = PlanResult {
        best_action: action_sequence[0].clone(),
        action_sequence,
        expected_return: weighted_return,
        survival_prob: weighted_survival,
        branches_evaluated,
        imagined_steps,
    };
    Ok((result, MppiWarmStart::Discrete { probs }))
}

#[allow(clippy::too_many_arguments)]
fn plan_mppi_continuous<'a, W: WorldModel>(
    engine: &mut BatchedRolloutEngine<W>,
    root_state: &BatchedRolloutState,
    dim: usize,
    low: &[f32],
    high: &[f32],
    config: &PlannerConfig,
    rng: &mut Rng,
    warm_start: Option<&MppiWarmStart>,
    mut scorer: Option<&mut (dyn BranchScorer + 'a)>,
) -> Result<(PlanResult, MppiWarmStart)> {
    let horizon = config.horizon;
    let num_samples = config.num_samples;

    let mut nominal: Vec<Vec<f32>> = match warm_start {
        Some(MppiWarmStart::Continuous { nominal: prev })
            if prev.len() == horizon && prev.iter().all(|m| m.len() == dim) =>
        {
            prev.iter().map(|m| (0..dim).map(|d| m[d].clamp(low[d], high[d])).collect()).collect()
        }
        _ => (0..horizon).map(|_| (0..dim).map(|d| midpoint_f32(low[d], high[d])).collect()).collect(),
    };

    let mut weighted_return = 0.0f32;
    let mut weighted_survival = 1.0f32;
    let mut imagined_steps = 0usize;
    let mut branches_evaluated = 0usize;

    for iter in 0..config.iterations {
        // Classic 1-iteration MPPI uses exact `init_std`; multi-iteration MPPI gently anneals toward `min_std`.
        let sigma = (config.init_std * 0.7_f32.powi(iter as i32)).max(config.min_std);
        let mut sequences = Vec::with_capacity(num_samples);
        // Sample 0 evaluates the current nominal trajectory cleanly.
        let nom_seq: Vec<Action> = nominal.iter().map(|m| Action::Continuous(m.clone())).collect();
        sequences.push(nom_seq);
        for _ in 1..num_samples {
            let mut seq = Vec::with_capacity(horizon);
            for nom_t in &nominal {
                let mut vals = Vec::with_capacity(dim);
                for d in 0..dim {
                    let v = nom_t[d] + sigma * rng.normal();
                    vals.push(v.clamp(low[d], high[d]));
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

        let weights = softmax_importance_weights(&eval.returns, config.temperature);
        let exp_r: f64 = weights.iter().zip(&eval.returns).map(|(&w, &r)| w * f64::from(r)).sum();
        let exp_s: f64 = weights.iter().zip(&eval.survivals).map(|(&w, &s)| w * f64::from(s)).sum();
        weighted_return = exp_r as f32;
        weighted_survival = (exp_s as f32).clamp(0.0, 1.0);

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
    }

    let action_sequence: Vec<Action> = nominal.iter().map(|m| Action::Continuous(m.clone())).collect();
    let result = PlanResult {
        best_action: action_sequence[0].clone(),
        action_sequence,
        expected_return: weighted_return,
        survival_prob: weighted_survival,
        branches_evaluated,
        imagined_steps,
    };
    Ok((result, MppiWarmStart::Continuous { nominal }))
}
