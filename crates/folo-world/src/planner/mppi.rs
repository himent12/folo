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

use super::cem::{DistRunOutput, DistState, DistWarmStart, finalize_plan_result, run_dist_iterations};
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
    let mut sum = 0.0;
    for &ret in returns {
        let w = ((ret - max_r) / temp).exp();
        weights.push(w);
        sum += w;
    }
    if sum > 0.0 && sum.is_finite() {
        weights.iter_mut().for_each(|w| *w /= sum);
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
    let DistRunOutput { mut state, mut best, last_sequences, last_returns, last_survivals } =
        run_dist_iterations(
            engine,
            root_state,
            action_space,
            config,
            rng,
            warm_start,
            &mut scorer,
            |iter, returns, state, sequences| {
                let weights = softmax_importance_weights(returns, config.temperature);
                let floor = if iter + 1 < config.iterations { 0.15 } else { 0.0 };
                state.update_weighted(
                    action_space,
                    sequences,
                    weights.iter().copied().enumerate(),
                    floor,
                    None,
                );
                // Retain the first sequence on ties, as in the original strict-greater scan.
                (1..returns.len()).fold(0, |best, i| if returns[i] > returns[best] { i } else { best })
            },
            true,
        )?;

    // Verify the synthesized nominal/mode sequence so `expected_return` and `survival_prob` always
    // correspond to the exact returned `action_sequence` and multimodal averaging cannot silently
    // pick a hazardous valley.
    let synth_seq = state.nominal_sequence();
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
        best.imagined_steps = best.imagined_steps.saturating_add(verify.imagined_steps);
        best.branches_evaluated = best.branches_evaluated.saturating_add(1);
        (verify.returns[0], verify.survivals[0])
    };

    let (action_sequence, final_ret, final_surv) = if synth_ret >= best.ret {
        (synth_seq, synth_ret, synth_surv)
    } else {
        if let DistState::Continuous { means: nominal, dim, .. } = &mut state {
            *nominal = best
                .seq
                .iter()
                .map(|a| match a {
                    Action::Continuous(v) => v.clone(),
                    Action::Discrete(_) => vec![0.0; *dim],
                })
                .collect();
        }
        (best.seq, best.ret, best.surv)
    };

    let result = finalize_plan_result(
        action_sequence,
        final_ret,
        final_surv,
        best.branches_evaluated,
        best.imagined_steps,
        "Mppi",
    )?;
    Ok((result, state.into_warm_start()))
}
