//! Exact exhaustive tree search planner ([`super::PlannerKind::Exhaustive`]) over discrete action
//! spaces when `A^H <= max_branches`.
//!
//! Compiles cleanly to `wasm32-unknown-unknown`.

use folo_data::world::{Action, ActionSpace};

use crate::batched_rollout::{BatchedRolloutEngine, BatchedRolloutState};
use crate::error::{Result, WorldError};
use crate::model::WorldModel;

use super::scoring::{BranchScorer, checked_f64_to_f32, evaluate_trajectories};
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
    let num_actions = names.len();
    let horizon = config.horizon;
    let total_branches = checked_pow_usize(num_actions, horizon).ok_or_else(|| {
        WorldError::Invalid(format!("Exhaustive planner: {num_actions}^{horizon} overflows usize"))
    })?;
    if total_branches > config.max_branches {
        return Err(WorldError::Invalid(format!(
            "Exhaustive planner: {num_actions}^{horizon} = {total_branches} exceeds max_branches ({})",
            config.max_branches
        )));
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

    let eval = evaluate_trajectories(engine, root_state, &sequences, config, 0, scorer)?;
    let mut best_idx = 0usize;
    let mut best_return = eval.returns[0];
    for (idx, &ret) in eval.returns.iter().enumerate().skip(1) {
        if ret > best_return {
            best_return = ret;
            best_idx = idx;
        }
    }

    let expected_return = checked_f64_to_f32(best_return, "Exhaustive expected_return")?;
    let survival_prob =
        checked_f64_to_f32(eval.survivals[best_idx].clamp(0.0, 1.0), "Exhaustive survival_prob")?;
    let best_seq = sequences[best_idx].clone();
    let best_action = best_seq[0].clone();
    Ok(PlanResult {
        best_action,
        action_sequence: best_seq,
        expected_return,
        survival_prob,
        branches_evaluated: total_branches,
        imagined_steps: eval.imagined_steps,
    })
}
