//! Batched Beam Search planner ([`super::PlannerKind::BeamSearch`]) with zero-decode on-device
//! pruning via [`BatchedRolloutEngine::select_branches`].
//!
//! Compiles cleanly to `wasm32-unknown-unknown`.

use std::cmp::Ordering;

use folo_core::rng::Rng;
use folo_data::mix_seed;
use folo_data::world::{Action, ActionSpace};

use crate::batched_rollout::{BatchedNoiseMode, BatchedRolloutEngine, BatchedRolloutState};
use crate::error::Result;
use crate::model::WorldModel;
use crate::rollout::RolloutState;

use super::scoring::{BranchScorer, TrajectoryAccumulator, checked_f64_to_f32};
use super::{PlanResult, PlannerConfig, midpoint_action, midpoint_f32, sample_continuous_perturbation};

/// Persisted warm-start nominal action sequence for continuous beam search.
#[derive(Debug, Clone)]
pub(crate) struct BeamWarmStart {
    pub nominal: Vec<Action>,
}

impl BeamWarmStart {
    pub(crate) fn shift(&mut self, action_space: &ActionSpace) {
        if self.nominal.is_empty() {
            return;
        }
        self.nominal.rotate_left(1);
        if let Some(last) = self.nominal.last_mut() {
            *last = midpoint_action(action_space);
        }
    }
}

#[derive(Clone)]
struct FastBeam {
    slot: usize,
    actions: Vec<Action>,
    ret: f64,
    surv: f64,
}

#[derive(Clone)]
struct ChunkedBeam {
    state: RolloutState,
    actions: Vec<Action>,
    ret: f64,
    surv: f64,
}

/// Number of child actions expanded per surviving beam at each horizon step.
pub(crate) fn branch_factor(action_space: &ActionSpace, config: &PlannerConfig) -> usize {
    match action_space {
        ActionSpace::Discrete { names } => names.len(),
        ActionSpace::Continuous { .. } => config.continuous_branch_factor,
    }
}

/// Run batched Beam Search over `config.horizon` macro-steps.
///
/// When `engine.batch_size() >= beam_width * branch_factor`, keeps all surviving beam states
/// permanently on device and prunes in place with [`BatchedRolloutEngine::select_branches`].
/// Otherwise falls back to a chunked device-state path producing the exact same search semantics.
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_beam<'a, W: WorldModel>(
    engine: &mut BatchedRolloutEngine<W>,
    root_state: &BatchedRolloutState,
    action_space: &ActionSpace,
    config: &PlannerConfig,
    rng: &mut Rng,
    warm_start: Option<&BeamWarmStart>,
    scorer: Option<&mut (dyn BranchScorer + 'a)>,
) -> Result<(PlanResult, BeamWarmStart)> {
    let k = branch_factor(action_space, config);
    let max_expanded = config.beam_width.saturating_mul(k);
    if engine.batch_size() >= max_expanded {
        plan_beam_in_place(engine, root_state, action_space, config, k, rng, warm_start, scorer)
    } else {
        plan_beam_chunked(engine, root_state, action_space, config, k, rng, warm_start, scorer)
    }
}

/// Zero-extract on-device Beam Search using [`BatchedRolloutEngine::select_branches`] at every step.
#[allow(clippy::too_many_arguments)]
fn plan_beam_in_place<'a, W: WorldModel>(
    engine: &mut BatchedRolloutEngine<W>,
    root_state: &BatchedRolloutState,
    action_space: &ActionSpace,
    config: &PlannerConfig,
    k: usize,
    rng: &mut Rng,
    warm_start: Option<&BeamWarmStart>,
    mut scorer: Option<&mut (dyn BranchScorer + 'a)>,
) -> Result<(PlanResult, BeamWarmStart)> {
    let batch_size = engine.batch_size();
    let horizon = config.horizon;
    let repeat = config.action_repeat;
    engine.restore_state(root_state.clone())?;

    let mut beams = vec![FastBeam { slot: 0, actions: Vec::with_capacity(horizon), ret: 0.0, surv: 1.0 }];
    let mut branches_evaluated = 0usize;
    let mut imagined_steps = 0usize;
    let mut gather_indices = Vec::with_capacity(batch_size);
    let mut step_actions = Vec::with_capacity(batch_size);

    for h in 0..horizon {
        let num_parents = beams.len();
        let num_candidates = num_parents * k;
        branches_evaluated = branches_evaluated.saturating_add(num_candidates);

        // On step 0, all B slots already hold identical copies of `root_state`, so skip gathering.
        if h > 0 {
            gather_indices.clear();
            for beam in &beams {
                for _ in 0..k {
                    gather_indices.push(beam.slot);
                }
            }
            let pad_slot = beams[0].slot;
            while gather_indices.len() < batch_size {
                gather_indices.push(pad_slot);
            }
            engine.select_branches(&gather_indices)?;
        }

        let mut cand_returns = Vec::with_capacity(num_candidates);
        let mut cand_survivals = Vec::with_capacity(num_candidates);
        let mut cand_actions: Vec<Action> = Vec::with_capacity(num_candidates);
        step_actions.clear();

        for (p_idx, beam) in beams.iter().enumerate() {
            let parent_last = beam.actions.last();
            let nominal_hint = if p_idx == 0 { warm_start.and_then(|ws| ws.nominal.get(h)) } else { None };
            let children = expand_actions(action_space, k, config.init_std, nominal_hint, parent_last, rng);
            for act in children {
                cand_returns.push(beam.ret);
                cand_survivals.push(beam.surv);
                cand_actions.push(act.clone());
                step_actions.push(act);
            }
        }
        let pad_action = step_actions[0].clone();
        while step_actions.len() < batch_size {
            step_actions.push(pad_action.clone());
        }

        let mut acc = TrajectoryAccumulator::from_initial(
            cand_returns,
            cand_survivals,
            config.discount,
            config.terminal_penalty,
            config.survival_weighting,
        )?;
        for r in 0..repeat {
            let rollout_step = h * repeat + r;
            let step = engine.step_batch_latents(&step_actions)?;
            imagined_steps = imagined_steps.saturating_add(num_candidates);
            acc.accumulate_step_with_context(
                &step,
                Some(&engine.state().context),
                num_candidates,
                h,
                r,
                rollout_step,
                &step_actions,
                scorer.as_deref_mut(),
            )?;
        }

        let rets = acc.returns_f64();
        let survs = acc.survivals_f64();
        let mut order: Vec<usize> = (0..num_candidates).collect();
        order.sort_by(|&a, &b| cmp_desc_f64(rets[a], rets[b]).then_with(|| a.cmp(&b)));

        let keep = num_candidates.min(config.beam_width);
        let mut next_beams = Vec::with_capacity(keep);
        for &cand_idx in &order[..keep] {
            let parent_idx = cand_idx / k;
            let mut seq = beams[parent_idx].actions.clone();
            seq.push(cand_actions[cand_idx].clone());
            next_beams.push(FastBeam {
                slot: cand_idx,
                actions: seq,
                ret: rets[cand_idx],
                surv: survs[cand_idx],
            });
        }
        beams = next_beams;
    }

    let best = &beams[0];
    finalize_beam_result(&best.actions, best.ret, best.surv, branches_evaluated, imagined_steps)
}

/// Chunked Beam Search fallback when `engine.batch_size() < beam_width * branch_factor`.
#[allow(clippy::too_many_arguments)]
fn plan_beam_chunked<'a, W: WorldModel>(
    engine: &mut BatchedRolloutEngine<W>,
    root_state: &BatchedRolloutState,
    action_space: &ActionSpace,
    config: &PlannerConfig,
    k: usize,
    rng: &mut Rng,
    warm_start: Option<&BeamWarmStart>,
    mut scorer: Option<&mut (dyn BranchScorer + 'a)>,
) -> Result<(PlanResult, BeamWarmStart)> {
    let batch_size = engine.batch_size();
    let horizon = config.horizon;
    let repeat = config.action_repeat;
    let initial_single = root_state.branch_state(0)?;

    let mut beams = vec![ChunkedBeam {
        state: initial_single,
        actions: Vec::with_capacity(horizon),
        ret: 0.0,
        surv: 1.0,
    }];
    let mut branches_evaluated = 0usize;
    let mut imagined_steps = 0usize;
    let mut step_actions = Vec::with_capacity(batch_size);

    for h in 0..horizon {
        // Maintain only the top `beam_width` surviving children online as chunks finish so peak
        // device-state memory stays O(beam_width) instead of O(beam_width * k), preserving exact
        // candidate-order tie-breaking.
        let mut top_beams: Vec<(usize, ChunkedBeam)> = Vec::with_capacity(config.beam_width + 1);
        let mut cand_order_idx = 0usize;
        let need_child_states = h + 1 < horizon;

        for (p_idx, beam) in beams.iter().enumerate() {
            let parent_last = beam.actions.last();
            let nominal_hint = if p_idx == 0 { warm_start.and_then(|ws| ws.nominal.get(h)) } else { None };
            let children = expand_actions(action_space, k, config.init_std, nominal_hint, parent_last, rng);
            branches_evaluated = branches_evaluated.saturating_add(children.len());

            for (chunk_idx, act_chunk) in children.chunks(batch_size).enumerate() {
                let chunk_len = act_chunk.len();
                let mut parent_state = beam.state.clone();
                if matches!(engine.noise_mode(), BatchedNoiseMode::Independent)
                    && (p_idx > 0 || chunk_idx > 0)
                {
                    parent_state.seed =
                        mix_seed(&[beam.state.seed, h as u64, p_idx as u64, chunk_idx as u64, 0x4245_414D]);
                }
                engine.reset_from_rollout_state(&parent_state)?;

                step_actions.clear();
                step_actions.extend(act_chunk.iter().cloned());
                let pad_action = step_actions[0].clone();
                while step_actions.len() < batch_size {
                    step_actions.push(pad_action.clone());
                }

                let mut acc = TrajectoryAccumulator::from_initial(
                    vec![beam.ret; chunk_len],
                    vec![beam.surv; chunk_len],
                    config.discount,
                    config.terminal_penalty,
                    config.survival_weighting,
                )?;
                for r in 0..repeat {
                    let rollout_step = h * repeat + r;
                    let step = engine.step_batch_latents(&step_actions)?;
                    imagined_steps = imagined_steps.saturating_add(chunk_len);
                    acc.accumulate_step_with_context(
                        &step,
                        Some(&engine.state().context),
                        chunk_len,
                        h,
                        r,
                        rollout_step,
                        &step_actions,
                        scorer.as_deref_mut(),
                    )?;
                }

                let rets = acc.returns_f64();
                let survs = acc.survivals_f64();
                for slot in 0..chunk_len {
                    let order_idx = cand_order_idx;
                    cand_order_idx += 1;
                    let ret = rets[slot];
                    let enters = top_beams.len() < config.beam_width
                        || top_beams.last().is_some_and(|(w_idx, w_beam)| {
                            cmp_desc_f64(ret, w_beam.ret).then_with(|| order_idx.cmp(w_idx)) == Ordering::Less
                        });
                    if enters {
                        let state = if need_child_states {
                            engine.state().branch_state(slot)?
                        } else {
                            beam.state.clone()
                        };
                        let mut seq = beam.actions.clone();
                        seq.push(act_chunk[slot].clone());
                        let cand = ChunkedBeam { state, actions: seq, ret, surv: survs[slot] };
                        let pos = top_beams
                            .iter()
                            .position(|(b_idx, b_beam)| {
                                cmp_desc_f64(ret, b_beam.ret).then_with(|| order_idx.cmp(b_idx))
                                    == Ordering::Less
                            })
                            .unwrap_or(top_beams.len());
                        top_beams.insert(pos, (order_idx, cand));
                        if top_beams.len() > config.beam_width {
                            top_beams.pop();
                        }
                    }
                }
            }
        }

        beams = top_beams.into_iter().map(|(_, b)| b).collect();
    }

    let best = &beams[0];
    finalize_beam_result(&best.actions, best.ret, best.surv, branches_evaluated, imagined_steps)
}

fn finalize_beam_result(
    actions: &[Action],
    ret: f64,
    surv: f64,
    branches_evaluated: usize,
    imagined_steps: usize,
) -> Result<(PlanResult, BeamWarmStart)> {
    let expected_return = checked_f64_to_f32(ret, "BeamSearch expected_return")?;
    let survival_prob = checked_f64_to_f32(surv.clamp(0.0, 1.0), "BeamSearch survival_prob")?;
    let best_seq = actions.to_vec();
    let result = PlanResult {
        best_action: best_seq[0].clone(),
        action_sequence: best_seq.clone(),
        expected_return,
        survival_prob,
        branches_evaluated,
        imagined_steps,
    };
    Ok((result, BeamWarmStart { nominal: best_seq }))
}

fn expand_actions(
    action_space: &ActionSpace,
    k: usize,
    init_std: f32,
    nominal_hint: Option<&Action>,
    parent_last: Option<&Action>,
    rng: &mut Rng,
) -> Vec<Action> {
    match action_space {
        ActionSpace::Discrete { names } => (0..names.len()).map(|a| Action::Discrete(a as u32)).collect(),
        ActionSpace::Continuous { dim, low, high, .. } => {
            let midpoint: Vec<f32> = (0..*dim).map(|d| midpoint_f32(low[d], high[d])).collect();
            let center: Vec<f32> = match nominal_hint.or(parent_last) {
                Some(Action::Continuous(vals)) if vals.len() == *dim => {
                    vals.iter().enumerate().map(|(d, &v)| v.clamp(low[d], high[d])).collect()
                }
                _ => midpoint.clone(),
            };
            let mut out = Vec::with_capacity(k);
            out.push(Action::Continuous(center.clone()));
            for idx in 1..k {
                // Without a warm-start hint, split exploration between local perturbations around
                // the parent's previous action (smooth control) and global perturbations around
                // the action-space midpoint (rapid reversals).
                let anchor = if nominal_hint.is_none() && parent_last.is_some() && idx % 2 == 0 {
                    &midpoint
                } else {
                    &center
                };
                out.push(sample_continuous_perturbation(anchor, init_std, low, high, rng));
            }
            out
        }
    }
}

#[inline]
pub(crate) fn cmp_desc_f64(a: f64, b: f64) -> Ordering {
    b.partial_cmp(&a).unwrap_or(Ordering::Equal)
}
