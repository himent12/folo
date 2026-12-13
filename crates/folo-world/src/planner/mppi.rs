//! Model Predictive Path Integral (MPPI) planner ([`super::PlannerKind::Mppi`]) with numerically
//! stable `f64` softmax importance weighting, exact verified final-trajectory scoring, and
//! warm-start sequence shifting.
//!
//! Compiles cleanly to `wasm32-unknown-unknown`.

use folo_core::rng::Rng;
use folo_data::world::{Action, ActionSpace};

use crate::batched_rollout::{BatchedRolloutEngine, BatchedRolloutState};
use crate::error::Result;
use crate::model::WorldModel;

use super::cem::{
    DistWarmStart, argmax_prob, finalize_plan_result, init_continuous_means, init_discrete_probs,
    normalize_probs, sample_continuous_sequences, sample_discrete_sequences,
};
use super::scoring::{BranchScorer, evaluate_trajectories};
use super::{PlanResult, PlannerConfig};

/// Compute numerically stable softmax importance weights `softmax((return_b - max_return) / temp)`
/// in `f64`, guaranteeing `sum(weights) == 1.0` with zero overflow or division by zero.
pub(crate) fn softmax_importance_weights(returns: &[f64], temperature: f32) -> Vec<f64> {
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
        weights.fill(1.0 / returns.len() as f64);
    }
    weights
}

/// Run MPPI trajectory optimization over `config.iterations` rounds.
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_mppi<'a, W: WorldModel>(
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

    enum State {
        Discrete { probs: Vec<Vec<f32>>, num_actions: usize, uniform: f32 },
        Continuous { nominal: Vec<Vec<f32>>, dim: usize },
    }
    let mut state = match action_space {
        ActionSpace::Discrete { names } => State::Discrete {
            probs: init_discrete_probs(horizon, names.len(), warm_start),
            num_actions: names.len(),
            uniform: 1.0 / names.len() as f32,
        },
        ActionSpace::Continuous { dim, low, high, .. } => State::Continuous {
            nominal: init_continuous_means(horizon, *dim, low, high, warm_start),
            dim: *dim,
        },
    };

    let mut best_return = f64::NEG_INFINITY;
    let mut best_survival = 1.0f64;
    let mut best_seq: Vec<Action> = Vec::new();
    let mut last_sequences: Vec<Vec<Action>> = Vec::new();
    let mut last_returns: Vec<f64> = Vec::new();
    let mut last_survivals: Vec<f64> = Vec::new();
    let mut imagined_steps = 0usize;
    let mut branches_evaluated = 0usize;

    for iter in 0..config.iterations {
        let sequences = match (&state, action_space) {
            (State::Discrete { probs, .. }, _) => sample_discrete_sequences(probs, num_samples, rng),
            (State::Continuous { nominal, dim }, ActionSpace::Continuous { low, high, .. }) => {
                let sigma = (config.init_std * 0.7_f32.powi(iter as i32)).max(config.min_std);
                let stds = vec![vec![sigma; *dim]; horizon];
                sample_continuous_sequences(nominal, &stds, low, high, num_samples, rng)
            }
            _ => unreachable!(),
        };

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

        for (idx, &ret) in eval.returns.iter().enumerate() {
            if best_seq.is_empty() || ret > best_return {
                best_return = ret;
                best_survival = eval.survivals[idx];
                best_seq = sequences[idx].clone();
            }
        }

        let weights = softmax_importance_weights(&eval.returns, config.temperature);

        match (&mut state, action_space) {
            (State::Discrete { probs, num_actions, uniform }, _) => {
                let keep_floor = if iter + 1 < config.iterations { 0.15 * *uniform } else { 0.0 };
                for (t, p_t) in probs.iter_mut().enumerate() {
                    let mut next_p = vec![0.0f64; *num_actions];
                    for (b, seq) in sequences.iter().enumerate() {
                        if let Action::Discrete(a) = seq[t] {
                            next_p[a as usize] += weights[b];
                        }
                    }
                    for a in 0..*num_actions {
                        p_t[a] = (next_p[a] as f32).max(keep_floor);
                    }
                    normalize_probs(p_t);
                }
            }
            (State::Continuous { nominal, dim }, ActionSpace::Continuous { low, high, .. }) => {
                for (t, nom_t) in nominal.iter_mut().enumerate() {
                    let mut next_u = vec![0.0f64; *dim];
                    for (b, seq) in sequences.iter().enumerate() {
                        if let Action::Continuous(ref vals) = seq[t] {
                            for d in 0..*dim {
                                next_u[d] += weights[b] * f64::from(vals[d]);
                            }
                        }
                    }
                    for d in 0..*dim {
                        nom_t[d] = (next_u[d] as f32).clamp(low[d], high[d]);
                    }
                }
            }
            _ => unreachable!(),
        }

        if iter + 1 == config.iterations {
            last_sequences = sequences;
            last_returns = eval.returns;
            last_survivals = eval.survivals;
        }
    }

    // Verify the synthesized nominal/mode sequence so `expected_return` and `survival_prob` always
    // correspond to the exact returned `action_sequence` and multimodal averaging cannot silently
    // pick a hazardous valley.
    let synth_seq: Vec<Action> = match &state {
        State::Discrete { probs, .. } => {
            probs.iter().map(|p| Action::Discrete(argmax_prob(p) as u32)).collect()
        }
        State::Continuous { nominal, .. } => nominal.iter().map(|m| Action::Continuous(m.clone())).collect(),
    };
    let (synth_ret, synth_surv) = if let Some(pos) = last_sequences.iter().position(|s| *s == synth_seq) {
        (last_returns[pos], last_survivals[pos])
    } else {
        let verify = evaluate_trajectories(
            engine,
            root_state,
            std::slice::from_ref(&synth_seq),
            config,
            config.iterations as u64,
            scorer,
        )?;
        imagined_steps = imagined_steps.saturating_add(verify.imagined_steps);
        branches_evaluated = branches_evaluated.saturating_add(1);
        (verify.returns[0], verify.survivals[0])
    };

    let (action_sequence, final_ret, final_surv) = if synth_ret >= best_return {
        (synth_seq, synth_ret, synth_surv)
    } else {
        if let State::Continuous { nominal, dim } = &mut state {
            *nominal = best_seq
                .iter()
                .map(|a| match a {
                    Action::Continuous(v) => v.clone(),
                    Action::Discrete(_) => vec![0.0; *dim],
                })
                .collect();
        }
        (best_seq, best_return, best_survival)
    };

    let result = finalize_plan_result(
        action_sequence,
        final_ret,
        final_surv,
        branches_evaluated,
        imagined_steps,
        "Mppi",
    )?;
    let ws = match state {
        State::Discrete { probs, .. } => DistWarmStart::Discrete { probs },
        State::Continuous { nominal, .. } => DistWarmStart::Continuous { means: nominal },
    };
    Ok((result, ws))
}
