//! Exact exhaustive tree search planner ([`super::PlannerKind::Exhaustive`]) over discrete action
//! spaces when `A^H <= max_branches`.
//!
//! Compiles cleanly to `wasm32-unknown-unknown`.

use std::ops::Range;

use folo_data::world::{Action, ActionSpace};

use crate::batched_rollout::{BatchedNoiseMode, BatchedRolloutEngine, BatchedRolloutState};
use crate::error::{Result, WorldError};
use crate::model::WorldModel;

use super::cem::finalize_plan_result;
use super::lanes::{can_pack, pack_lanes, unpack_lanes};
use super::scoring::{
    BatchEvalOutput, BranchScorer, RolloutScores, TrajectoryAccumulator, evaluate_trajectories,
    pad_actions_to_batch,
};
use super::{PlanResult, PlannerConfig, checked_pow_usize, snapshot_state};

/// Evaluate all `A^H` discrete action sequences in parallel GPU batches and return the exact
/// highest-return trajectory (full `f64` ranking with deterministic lexicographic tie-breaking).
///
/// Under shared noise a state depends only on the actions that led to it, so sequences with a common prefix
/// imagine that prefix once. If one batch holds every sequence, [`evaluate_trajectories`] shares them for models
/// that accept any batch size, and rolls them out in full for others, as with independent noise and custom
/// scorers. All report the same `imagined_steps`.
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
    let share = config.horizon > 1
        && engine.noise_mode() == BatchedNoiseMode::Shared
        && sequences.len() > engine.batch_size();
    let eval = if share && scorer.is_none() {
        engine.restore_state(root_state.clone())?;
        let out = BatchEvalOutput {
            returns: Vec::with_capacity(sequences.len()),
            survivals: Vec::with_capacity(sequences.len()),
            imagined_steps: sequences
                .len()
                .saturating_mul(config.horizon)
                .saturating_mul(config.action_repeat),
        };
        let pack = can_pack(engine, false);
        let mut tree = PrefixTree { engine, num_actions: names.len(), config, pack, used: 0, out };
        tree.expand(0, vec![0.0], vec![1.0])?;
        unpack_lanes(tree.engine, (0..tree.used).collect())?;
        tree.out
    } else {
        evaluate_trajectories(engine, root_state, &sequences, config, 0, scorer)?
    };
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

crate::pub_structs! {
    /// Depth-first search over action prefixes, visiting leaves in lexicographic order.
    struct PrefixTree<'a, W: WorldModel> {
        engine: &'a mut BatchedRolloutEngine<W>, num_actions: usize, config: &'a PlannerConfig,
        pack: bool => "Whether a step may leave out spare lanes.", used: usize => "Children in the last step.", out: BatchEvalOutput,
    }
}

impl<W: WorldModel> PrefixTree<'_, W> {
    /// Finish every sequence that starts with one of the `returns.len()` prefixes of length `depth`. Their
    /// states occupy the leading engine lanes.
    fn expand(&mut self, mut depth: usize, mut returns: Vec<f64>, mut survivals: Vec<f64>) -> Result<()> {
        let batch = self.engine.batch_size();
        while depth < self.config.horizon {
            let children = returns.len() * self.num_actions;
            if children > batch {
                let parents = snapshot_state(self.engine)?;
                for start in (0..children).step_by(batch) {
                    self.engine.restore_lanes(parents.clone())?;
                    let range = start..(start + batch).min(children);
                    let (r, s) = self.step(depth, range, &returns, &survivals)?;
                    self.expand(depth + 1, r, s)?;
                }
                return Ok(());
            }
            (returns, survivals) = self.step(depth, 0..children, &returns, &survivals)?;
            depth += 1;
        }
        self.out.returns.extend(returns);
        self.out.survivals.extend(survivals);
        Ok(())
    }

    /// Imagine the given children. Child `c` continues prefix `c / num_actions` with action `c % num_actions`.
    fn step(
        &mut self,
        depth: usize,
        children: Range<usize>,
        returns: &[f64],
        survivals: &[f64],
    ) -> Result<(Vec<f64>, Vec<f64>)> {
        let config = self.config;
        let batch = if self.pack { children.len() } else { self.engine.batch_size() };
        let (parents, mut actions) = child_lanes(children.clone(), self.num_actions, batch);
        self.used = children.len();
        // All lanes start from the same root.
        if self.pack {
            let lanes = if depth > 0 { parents.clone() } else { (0..self.used).collect() };
            pack_lanes(self.engine, lanes)?;
            pad_actions_to_batch(&mut actions, self.engine.state().batch_size);
        } else if depth > 0 {
            self.engine.select_branches(&parents)?;
        }
        let parents = &parents[..self.used];
        let lanes: Vec<usize> = (0..self.used).collect();
        let acc = TrajectoryAccumulator::from_initial(
            parents.iter().map(|&p| returns[p]).collect(),
            parents.iter().map(|&p| survivals[p]).collect(),
            config.discount,
            config.terminal_penalty,
            config.survival_weighting,
        )?;
        let mut scores = RolloutScores::new(self.engine, acc, None);
        scores.rollout_repeat_steps(self.engine, &actions, &lanes, depth, config.action_repeat, &mut 0)?;
        scores.finish()
    }
}

crate::short_fns!(#[doc(hidden)] pub fn child_lanes(children: Range<usize>, num_actions: usize, batch: usize) -> (Vec<usize>, Vec<Action>) => { let first = children.start; children .chain(std::iter::repeat(first)) .take(batch) .map(|c| (c / num_actions, Action::Discrete((c % num_actions) as u32))) .unzip() } => "Parent lane and action of each engine lane for a range of children. Spare lanes repeat the first child.";);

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

crate::short_fns!(pub fn best_branch(returns: &[f64]) -> usize => (1..returns.len()).fold(0, |best, i| if returns[i] > returns[best] { i } else { best }) => "Index of the first maximum in a nonempty batch of trajectory returns.";);
