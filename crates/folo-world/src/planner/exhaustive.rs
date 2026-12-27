//! Exact exhaustive tree search planner ([`super::PlannerKind::Exhaustive`]) over discrete action
//! spaces when `A^H <= max_branches`.
//!
//! Compiles cleanly to `wasm32-unknown-unknown`.

use folo_data::world::{Action, ActionSpace};

use crate::batched_rollout::{BatchedRolloutEngine, BatchedRolloutState};
use crate::error::{Result, WorldError};
use crate::model::WorldModel;

use super::cem::finalize_plan_result;
use super::scoring::{BranchScorer, evaluate_trajectories};
use super::{PlanResult, PlannerConfig, checked_pow_usize};

/// Evaluate all `A^H` discrete action sequences in parallel GPU batches and return the exact
/// highest-return trajectory (full `f64` ranking with deterministic lexicographic tie-breaking).
pub(crate) fn plan_exhaustive<'a, W: WorldModel>(
    engine: &mut BatchedRolloutEngine<W>,
    root_state: &BatchedRolloutState,
    action_space: &ActionSpace,
    config: &PlannerConfig,
    scorer: Option<&mut (dyn BranchScorer + 'a)>,
) -> Result<PlanResult> {
    let ActionSpace::Discrete { names } = action_space else {
        return Err(WorldError::Invalid(
            "Exhaustive planner requires ActionSpace::Discrete; use BeamSearch, Cem, or Mppi for continuous action spaces".into(),
        ));
    };
    let sequences = exhaustive_sequences(names.len(), config.horizon, config.max_branches)
        .map_err(WorldError::Invalid)?;
    let eval = evaluate_trajectories(engine, root_state, &sequences, config, 0, scorer)?;
    let best_idx = best_branch(&eval.returns);
    finalize_plan_result(
        sequences[best_idx].clone(),
        eval.returns[best_idx],
        eval.survivals[best_idx],
        sequences.len(),
        eval.imagined_steps,
        "Exhaustive",
    )
}

/// Enumerate all discrete trajectories in lexicographic order, after checking the search budget.
pub fn exhaustive_sequences(
    num_actions: usize,
    horizon: usize,
    max_branches: usize,
) -> std::result::Result<Vec<Vec<Action>>, String> {
    let total_branches = checked_pow_usize(num_actions, horizon)
        .ok_or_else(|| format!("Exhaustive planner: {num_actions}^{horizon} overflows usize"))?;
    if total_branches > max_branches {
        return Err(format!(
            "Exhaustive planner: {num_actions}^{horizon} = {total_branches} exceeds max_branches ({max_branches})"
        ));
    }
    // Enumerate all A^H sequences in deterministic lexicographic order.
    let mut sequences = Vec::with_capacity(total_branches);
    for idx in 0..total_branches {
        let mut seq = vec![Action::Discrete(0); horizon];
        let mut rem = idx;
        for step in (0..horizon).rev() {
            seq[step] = Action::Discrete((rem % num_actions) as u32);
            rem /= num_actions;
        }
        sequences.push(seq);
    }
    Ok(sequences)
}

/// Index of the first maximum in a nonempty batch of trajectory returns.
pub fn best_branch(returns: &[f64]) -> usize {
    (1..returns.len()).fold(0, |best, i| if returns[i] > returns[best] { i } else { best })
}
