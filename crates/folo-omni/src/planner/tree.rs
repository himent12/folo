//! Tree-search MPC strategies (`Exhaustive` and `BeamSearch` with on-device `select_branches`)
//! over [`BatchedOmniRolloutEngine`].

use std::cmp::Ordering;

use folo_core::rng::Rng;
use folo_data::mix_seed;
use folo_data::world::{Action, ActionSpace};
use folo_world::{BatchedNoiseMode, PlanResult, PlannerConfig, WorldValueHead};

use crate::engine::{BatchedOmniRolloutEngine, BatchedOmniState, OmniModel, OmniRolloutState};
use crate::error::{OmniError, Result};

use super::OmniPlannerConfig;
use super::objectives::ObjectAwareBranchScorer;
use super::sampling::{OmniWarmStart, cmp_desc_f64, midpoint_f32};
use super::scoring::{OmniTrajectoryAccumulator, checked_f64_to_f32, evaluate_omni_trajectories};

pub(crate) fn checked_pow_usize(base: usize, exp: usize) -> Option<usize> {
    let mut acc = 1usize;
    for _ in 0..exp {
        acc = acc.checked_mul(base)?;
    }
    Some(acc)
}

pub(crate) fn branch_factor(action_space: &ActionSpace, config: &PlannerConfig) -> usize {
    match action_space {
        ActionSpace::Discrete { names } => names.len(),
        ActionSpace::Continuous { .. } => config.continuous_branch_factor,
    }
}

fn sample_continuous_perturbation(
    center: &[f32],
    std: f32,
    low: &[f32],
    high: &[f32],
    rng: &mut Rng,
) -> Action {
    let vals = (0..center.len())
        .map(|d| {
            let v = f64::from(center[d]) + f64::from(std) * f64::from(rng.normal());
            (v as f32).clamp(low[d], high[d])
        })
        .collect();
    Action::Continuous(vals)
}

/// Exact exhaustive discrete tree search over all `A^H` action sequences.
pub(crate) fn plan_exhaustive<M: OmniModel>(
    engine: &mut BatchedOmniRolloutEngine<M>,
    root_state: &BatchedOmniState,
    action_space: &ActionSpace,
    config: &OmniPlannerConfig,
    scorer: &ObjectAwareBranchScorer,
    value_head: Option<&WorldValueHead>,
) -> Result<PlanResult> {
    let ActionSpace::Discrete { names } = action_space else {
        return Err(OmniError::Invalid("Exhaustive planner requires ActionSpace::Discrete".into()));
    };
    let num_actions = names.len();
    let horizon = config.planner.horizon;
    let total_branches = checked_pow_usize(num_actions, horizon).ok_or_else(|| {
        OmniError::Invalid(format!("Exhaustive planner: {num_actions}^{horizon} overflows usize"))
    })?;
    if total_branches > config.planner.max_branches {
        return Err(OmniError::Invalid(format!(
            "Exhaustive planner: {num_actions}^{horizon} = {total_branches} exceeds max_branches ({})",
            config.planner.max_branches
        )));
    }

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

    let eval = evaluate_omni_trajectories(engine, root_state, &sequences, config, scorer, value_head, 0)?;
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
    Ok(PlanResult {
        best_action: best_seq[0].clone(),
        action_sequence: best_seq,
        expected_return,
        survival_prob,
        branches_evaluated: total_branches,
        imagined_steps: eval.imagined_steps,
    })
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
    state: OmniRolloutState,
    actions: Vec<Action>,
    ret: f64,
    surv: f64,
}

/// Batched Beam Search using on-device [`BatchedOmniRolloutEngine::select_branches`] pruning
/// whenever `engine.batch_size() >= beam_width * branch_factor`, with chunked fallback otherwise.
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_beam<M: OmniModel>(
    engine: &mut BatchedOmniRolloutEngine<M>,
    root_state: &BatchedOmniState,
    action_space: &ActionSpace,
    config: &OmniPlannerConfig,
    scorer: &ObjectAwareBranchScorer,
    value_head: Option<&WorldValueHead>,
    rng: &mut Rng,
    warm_start: Option<&[Action]>,
) -> Result<(PlanResult, OmniWarmStart)> {
    let k = branch_factor(action_space, &config.planner);
    if engine.batch_size() >= config.planner.beam_width.saturating_mul(k) {
        plan_beam_in_place(engine, root_state, action_space, config, scorer, value_head, k, rng, warm_start)
    } else {
        plan_beam_chunked(engine, root_state, action_space, config, scorer, value_head, k, rng, warm_start)
    }
}

#[allow(clippy::too_many_arguments)]
fn plan_beam_in_place<M: OmniModel>(
    engine: &mut BatchedOmniRolloutEngine<M>,
    root_state: &BatchedOmniState,
    action_space: &ActionSpace,
    config: &OmniPlannerConfig,
    scorer: &ObjectAwareBranchScorer,
    value_head: Option<&WorldValueHead>,
    k: usize,
    rng: &mut Rng,
    warm_start: Option<&[Action]>,
) -> Result<(PlanResult, OmniWarmStart)> {
    let batch_size = engine.batch_size();
    let horizon = config.planner.horizon;
    let repeat = config.planner.action_repeat;
    let emit_future = scorer.needs_detections();
    let sample_cfg = *engine.sample_config();
    engine.restore_state(root_state)?;

    let mut beams = vec![FastBeam { slot: 0, actions: Vec::with_capacity(horizon), ret: 0.0, surv: 1.0 }];
    let mut branches_evaluated = 0usize;
    let mut imagined_steps = 0usize;
    let mut gather_indices = Vec::with_capacity(batch_size);
    let mut step_actions = Vec::with_capacity(batch_size);

    for h in 0..horizon {
        let num_candidates = beams.len() * k;
        branches_evaluated = branches_evaluated.saturating_add(num_candidates);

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
            let nominal_hint = if p_idx == 0 { warm_start.and_then(|ws| ws.get(h)) } else { None };
            let children = expand_actions(
                action_space,
                k,
                config.planner.init_std,
                nominal_hint,
                beam.actions.last(),
                rng,
            );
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

        let mut acc = OmniTrajectoryAccumulator::from_initial(cand_returns, cand_survivals, config)?;
        for r in 0..repeat {
            let rollout_step = h * repeat + r;
            let step = engine.step_batch_latents_with_options(&step_actions, &sample_cfg, emit_future)?;
            imagined_steps = imagined_steps.saturating_add(num_candidates);
            acc.accumulate_step(engine, &step, num_candidates, rollout_step, scorer, config, value_head)?;
        }

        let rets = acc.returns_f64();
        let survs = acc.survivals_f64();
        let mut order: Vec<usize> = (0..num_candidates).collect();
        order.sort_by(|&a, &b| cmp_desc_f64(rets[a], rets[b]).then_with(|| a.cmp(&b)));

        let keep = num_candidates.min(config.planner.beam_width);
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
    finalize_beam(&best.actions, best.ret, best.surv, branches_evaluated, imagined_steps)
}

#[allow(clippy::too_many_arguments)]
fn plan_beam_chunked<M: OmniModel>(
    engine: &mut BatchedOmniRolloutEngine<M>,
    root_state: &BatchedOmniState,
    action_space: &ActionSpace,
    config: &OmniPlannerConfig,
    scorer: &ObjectAwareBranchScorer,
    value_head: Option<&WorldValueHead>,
    k: usize,
    rng: &mut Rng,
    warm_start: Option<&[Action]>,
) -> Result<(PlanResult, OmniWarmStart)> {
    let batch_size = engine.batch_size();
    let horizon = config.planner.horizon;
    let repeat = config.planner.action_repeat;
    let emit_future = scorer.needs_detections();
    let sample_cfg = *engine.sample_config();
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
        let mut top_beams: Vec<(usize, ChunkedBeam)> = Vec::with_capacity(config.planner.beam_width + 1);
        let mut cand_order_idx = 0usize;
        let need_child_states = h + 1 < horizon;

        for (p_idx, beam) in beams.iter().enumerate() {
            let nominal_hint = if p_idx == 0 { warm_start.and_then(|ws| ws.get(h)) } else { None };
            let children = expand_actions(
                action_space,
                k,
                config.planner.init_std,
                nominal_hint,
                beam.actions.last(),
                rng,
            );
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

                let mut acc = OmniTrajectoryAccumulator::from_initial(
                    vec![beam.ret; chunk_len],
                    vec![beam.surv; chunk_len],
                    config,
                )?;
                for r in 0..repeat {
                    let rollout_step = h * repeat + r;
                    let step =
                        engine.step_batch_latents_with_options(&step_actions, &sample_cfg, emit_future)?;
                    imagined_steps = imagined_steps.saturating_add(chunk_len);
                    acc.accumulate_step(engine, &step, chunk_len, rollout_step, scorer, config, value_head)?;
                }

                let rets = acc.returns_f64();
                let survs = acc.survivals_f64();
                for slot in 0..chunk_len {
                    let order_idx = cand_order_idx;
                    cand_order_idx += 1;
                    let ret = rets[slot];
                    let enters = top_beams.len() < config.planner.beam_width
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
                        if top_beams.len() > config.planner.beam_width {
                            top_beams.pop();
                        }
                    }
                }
            }
        }
        beams = top_beams.into_iter().map(|(_, b)| b).collect();
    }

    let best = &beams[0];
    finalize_beam(&best.actions, best.ret, best.surv, branches_evaluated, imagined_steps)
}

fn finalize_beam(
    actions: &[Action],
    ret: f64,
    surv: f64,
    branches_evaluated: usize,
    imagined_steps: usize,
) -> Result<(PlanResult, OmniWarmStart)> {
    let expected_return = checked_f64_to_f32(ret, "BeamSearch expected_return")?;
    let survival_prob = checked_f64_to_f32(surv.clamp(0.0, 1.0), "BeamSearch survival_prob")?;
    let best_seq = actions.to_vec();
    let res = PlanResult {
        best_action: best_seq[0].clone(),
        action_sequence: best_seq.clone(),
        expected_return,
        survival_prob,
        branches_evaluated,
        imagined_steps,
    };
    Ok((res, OmniWarmStart::Beam { nominal: best_seq }))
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
