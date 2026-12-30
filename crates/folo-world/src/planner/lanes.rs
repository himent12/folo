//! Runs each search step in as few engine lanes as it has distinct states.
//!
//! Under shared noise a state depends only on the actions that led to it. Trajectories that agree so far can
//! share a lane, and lanes that no trajectory uses need not run. Each prediction stays the same up to
//! the rounding of a GPU kernel at another batch size.

use std::collections::HashMap;
use std::collections::hash_map::Entry;

use folo_data::world::Action;

use crate::batched_rollout::{BatchedNoiseMode, BatchedRolloutEngine};
use crate::error::Result;
use crate::model::WorldModel;

/// Whether a search may step fewer lanes than the engine's batch size. Custom scorers see whole batches, and
/// independent noise gives every lane its own state.
pub(super) fn can_pack<W: WorldModel>(engine: &BatchedRolloutEngine<W>, has_scorer: bool) -> bool {
    !has_scorer && engine.noise_mode() == BatchedNoiseMode::Shared && engine.model().supports_variable_batch()
}

/// Lanes to run for `used` states. A GPU records a plan per width and keeps its buffers, so use few widths there.
/// Together these plans take less than three times the memory of the full batch's plan.
pub(super) fn lane_width(used: usize, batch: usize, gpu: bool) -> usize {
    if gpu { used.next_power_of_two().min(batch) } else { used }
}

fn in_order(lanes: &[usize]) -> bool {
    lanes.iter().enumerate().all(|(i, &lane)| i == lane)
}

/// Move the states in lanes `parents` to the first lanes and repeat the first one up to the width to run.
pub(super) fn pack_lanes<W: WorldModel>(
    engine: &mut BatchedRolloutEngine<W>,
    mut parents: Vec<usize>,
) -> Result<()> {
    let gpu = engine.state().context.device().is_gpu();
    let width = lane_width(parents.len(), engine.batch_size(), gpu);
    if width == engine.state().batch_size && in_order(&parents) {
        return Ok(());
    }
    parents.resize(width, parents[0]);
    engine.gather_lanes(&parents)
}

/// Give trajectories that agree up to and including step `h` one lane, and move the engine's states there.
///
/// `lanes[i]` holds the lane of `chunk[i]` before and after the step. `actions` receives one action per lane.
pub(super) fn pack_step<W: WorldModel>(
    engine: &mut BatchedRolloutEngine<W>,
    chunk: &[Vec<Action>],
    h: usize,
    lanes: &mut [usize],
    actions: &mut Vec<Action>,
) -> Result<()> {
    let mut children = HashMap::with_capacity(chunk.len());
    let mut parents = Vec::with_capacity(chunk.len());
    for (lane, seq) in lanes.iter_mut().zip(chunk) {
        let next = parents.len();
        // All lanes start from the same root, so the first step can take any of them.
        let (prefix, parent) = if h == 0 { (0, next) } else { (*lane, *lane) };
        if let Action::Discrete(a) = seq[h] {
            match children.entry((prefix, a)) {
                Entry::Occupied(child) => {
                    *lane = *child.get();
                    continue;
                }
                Entry::Vacant(child) => child.insert(next),
            };
        }
        parents.push(parent);
        actions.push(seq[h].clone());
        *lane = next;
    }
    pack_lanes(engine, parents)
}

/// Return to the full width with trajectory `i` in lane `i` and the first one in all spare lanes.
pub(super) fn unpack_lanes<W: WorldModel>(
    engine: &mut BatchedRolloutEngine<W>,
    mut lanes: Vec<usize>,
) -> Result<()> {
    let batch = engine.batch_size();
    if engine.state().batch_size == batch && in_order(&lanes) {
        return Ok(());
    }
    lanes.resize(batch, lanes[0]);
    engine.gather_lanes(&lanes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_widths_hold_every_state_in_few_plans() {
        for batch in 1..=100 {
            let mut widths: Vec<_> = (1..=batch).map(|used| lane_width(used, batch, true)).collect();
            for (used, &width) in (1..).zip(&widths) {
                assert_eq!(lane_width(used, batch, false), used);
                assert!((used..=batch).contains(&width) && width < 2 * used, "{used} of {batch}: {width}");
            }
            widths.dedup();
            assert!(widths.iter().sum::<usize>() < 3 * batch, "{batch}: {widths:?}");
        }
    }
}
