//! Batched Beam Search planner ([`super::PlannerKind::BeamSearch`]) with zero-decode on-device
//! pruning via [`BatchedRolloutEngine::select_branches`].
//!
//! Compiles cleanly to `wasm32-unknown-unknown`.

use std::cmp::Ordering;

use folo_core::rng::Rng;
use folo_data::mix_seed;
use folo_data::world::{Action, ActionSpace};

use crate::batched_rollout::helpers::own_memory;
use crate::batched_rollout::{BatchedNoiseMode, BatchedRolloutEngine, BatchedRolloutState};
use crate::error::Result;
use crate::model::WorldModel;
use crate::rollout::RolloutState;

use super::cem::finalize_plan_result;
use super::lanes::{can_pack, pack_lanes, unpack_lanes};
use super::scoring::{BranchScorer, RolloutScores, TrajectoryAccumulator, pad_actions_to_batch};
use super::{PlanResult, PlannerConfig, midpoint_action, midpoint_f32};

crate::pub_structs! {
    /// Persisted warm-start nominal action sequence for continuous beam search.
    #[doc(hidden)] #[derive(Debug, Clone)]
    pub struct BeamWarmStart { pub nominal: Vec<Action> => "Planned nominal action sequence shifted across receding-horizon steps.", }
}

impl BeamWarmStart {
    crate::short_fns!(pub fn shift(&mut self, action_space: &ActionSpace) => { if self.nominal.is_empty() { return; } self.nominal.rotate_left(1); if let Some(last) = self.nominal.last_mut() { *last = midpoint_action(action_space); } } => "Shift the nominal sequence left by one step and fill the tail with the midpoint action.";);
}

crate::pub_structs! {
    /// Active beam entry parameterised by per-mode state (`usize` slot in-place, `RolloutState` chunked).
    #[doc(hidden)] #[derive(Clone)]
    pub struct Beam<S> {
        pub extra: S => "Per-mode beam payload (slot index for in-place search, or saved rollout state when chunked).",
        pub actions: Vec<Action> => "Action sequence taken along this beam so far.",
        pub ret: f64 => "Cumulative discounted return of this beam.",
        pub surv: f64 => "Cumulative survival probability `prod_t (1 - done_prob_t)` along this beam.",
    }
}

crate::short_fns!(pub fn branch_factor(action_space: &ActionSpace, config: &PlannerConfig) -> usize => { match action_space { ActionSpace::Discrete { names } => names.len(), ActionSpace::Continuous { .. } => config.continuous_branch_factor, } } => "Number of child actions expanded per surviving beam at each horizon step.";);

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
    let ws = warm_start.map(|w| w.nominal.as_slice());
    if engine.batch_size() >= max_expanded {
        plan_beam_in_place(engine, root_state, action_space, config, k, rng, ws, scorer)
    } else {
        plan_beam_chunked(engine, root_state, action_space, config, k, rng, ws, scorer)
    }
}

#[allow(clippy::too_many_arguments)]
fn score_beam_batch<'a, W: WorldModel>(
    engine: &mut BatchedRolloutEngine<W>,
    init_returns: Vec<f64>,
    init_survivals: Vec<f64>,
    step_actions: &mut Vec<Action>,
    h: usize,
    config: &PlannerConfig,
    scorer: &mut Option<&mut (dyn BranchScorer + 'a)>,
    imagined_steps: &mut usize,
) -> Result<(Vec<f64>, Vec<f64>)> {
    pad_actions_to_batch(step_actions, engine.state().batch_size);
    let lanes: Vec<usize> = (0..init_returns.len()).collect();
    let acc = TrajectoryAccumulator::from_initial(
        init_returns,
        init_survivals,
        config.discount,
        config.terminal_penalty,
        config.survival_weighting,
    )?;
    let mut scores = RolloutScores::new(engine, acc, scorer.as_deref_mut());
    scores.rollout_repeat_steps(engine, step_actions, &lanes, h, config.action_repeat, imagined_steps)?;
    scores.finish()
}

/// Expand child actions for parent beam `p_idx` at horizon step `h`.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn expand_for_beam(
    p_idx: usize,
    actions: &[Action],
    h: usize,
    action_space: &ActionSpace,
    k: usize,
    init_std: f32,
    warm_start: Option<&[Action]>,
    rng: &mut Rng,
) -> Vec<Action> {
    let nominal_hint = (p_idx == 0).then(|| warm_start.and_then(|ws| ws.get(h))).flatten();
    expand_beam_actions(action_space, k, nominal_hint, actions.last(), rng, |center, noise| {
        center + init_std * noise
    })
}

crate::short_fns! {
    #[inline] fn cmp_candidate(ret_a: f64, idx_a: usize, ret_b: f64, idx_b: usize) -> Ordering => cmp_desc_f64(ret_a, ret_b).then_with(|| idx_a.cmp(&idx_b));
    #[doc(hidden)] pub fn sorted_indices_desc(returns: &[f64]) -> Vec<usize> => { let mut order: Vec<usize> = (0..returns.len()).collect(); order.sort_by(|&a, &b| cmp_candidate(returns[a], a, returns[b], b)); order } => "Return indices `0..returns.len()` sorted by descending return with ascending-index tie-breaking.";
}

/// Build gather indices (for `h > 0`) and expanded candidate buffers for one in-place beam step.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn prepare_in_place_step(
    beams: &[Beam<usize>],
    h: usize,
    batch_size: usize,
    action_space: &ActionSpace,
    k: usize,
    init_std: f32,
    warm_start: Option<&[Action]>,
    rng: &mut Rng,
    gather_indices: &mut Vec<usize>,
    step_actions: &mut Vec<Action>,
) -> (Vec<f64>, Vec<f64>, Vec<Action>) {
    if h > 0 {
        gather_indices.clear();
        for beam in beams {
            gather_indices.extend(std::iter::repeat_n(beam.extra, k));
        }
        gather_indices.resize(batch_size, beams[0].extra);
    }
    let num_candidates = beams.len() * k;
    let mut cand_returns = Vec::with_capacity(num_candidates);
    let mut cand_survivals = Vec::with_capacity(num_candidates);
    let mut cand_actions = Vec::with_capacity(num_candidates);
    step_actions.clear();
    for (p_idx, beam) in beams.iter().enumerate() {
        for act in expand_for_beam(p_idx, &beam.actions, h, action_space, k, init_std, warm_start, rng) {
            cand_returns.push(beam.ret);
            cand_survivals.push(beam.surv);
            cand_actions.push(act.clone());
            step_actions.push(act);
        }
    }
    (cand_returns, cand_survivals, cand_actions)
}

/// Prune evaluated in-place candidates down to the top `beam_width` beams.
#[doc(hidden)]
pub fn prune_in_place_beams(
    beams: &[Beam<usize>],
    cand_actions: &[Action],
    rets: &[f64],
    survs: &[f64],
    k: usize,
    beam_width: usize,
) -> Vec<Beam<usize>> {
    let order = sorted_indices_desc(rets);
    order[..rets.len().min(beam_width)]
        .iter()
        .map(|&cand_idx| {
            let mut seq = beams[cand_idx / k].actions.clone();
            seq.push(cand_actions[cand_idx].clone());
            Beam { extra: cand_idx, actions: seq, ret: rets[cand_idx], surv: survs[cand_idx] }
        })
        .collect()
}

/// Maintain the online top-`beam_width` chunked beams, calling `make_state` only when the candidate enters.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn insert_chunked_beam<S, E>(
    top_beams: &mut Vec<(usize, Beam<S>)>,
    beam_width: usize,
    order_idx: usize,
    ret: f64,
    surv: f64,
    parent_actions: &[Action],
    act: &Action,
    make_state: impl FnOnce() -> std::result::Result<S, E>,
) -> std::result::Result<(), E> {
    let better = |(b_idx, b_beam): &(usize, Beam<S>)| {
        cmp_candidate(ret, order_idx, b_beam.ret, *b_idx) == Ordering::Less
    };
    if top_beams.len() < beam_width || top_beams.last().is_some_and(better) {
        let extra = make_state()?;
        let mut seq = parent_actions.to_vec();
        seq.push(act.clone());
        let pos = top_beams.iter().position(better).unwrap_or(top_beams.len());
        top_beams.insert(pos, (order_idx, Beam { extra, actions: seq, ret, surv }));
        if top_beams.len() > beam_width {
            top_beams.pop();
        }
    }
    Ok(())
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
    warm_start: Option<&[Action]>,
    mut scorer: Option<&mut (dyn BranchScorer + 'a)>,
) -> Result<(PlanResult, BeamWarmStart)> {
    let (batch_size, horizon) = (engine.batch_size(), config.horizon);
    engine.restore_state(root_state.clone())?;
    let mut beams = vec![Beam { extra: 0usize, actions: Vec::with_capacity(horizon), ret: 0.0, surv: 1.0 }];
    let (mut branches_evaluated, mut imagined_steps) = (0usize, 0usize);
    let (mut gather_indices, mut step_actions) =
        (Vec::with_capacity(batch_size), Vec::with_capacity(batch_size));
    let pack = can_pack(engine, scorer.is_some());
    let mut num_candidates = 0;

    for h in 0..horizon {
        num_candidates = beams.len() * k;
        branches_evaluated = branches_evaluated.saturating_add(num_candidates);
        let (cand_returns, cand_survivals, cand_actions) = prepare_in_place_step(
            &beams,
            h,
            if pack { num_candidates } else { batch_size },
            action_space,
            k,
            config.init_std,
            warm_start,
            rng,
            &mut gather_indices,
            &mut step_actions,
        );
        if pack {
            // The first expansion can take any of the equal root lanes.
            let parents = if h > 0 { gather_indices.clone() } else { (0..num_candidates).collect() };
            pack_lanes(engine, parents)?;
        } else if h > 0 {
            engine.select_branches(&gather_indices)?;
        }
        let (rets, survs) = score_beam_batch(
            engine,
            cand_returns,
            cand_survivals,
            &mut step_actions,
            h,
            config,
            &mut scorer,
            &mut imagined_steps,
        )?;
        beams = prune_in_place_beams(&beams, &cand_actions, &rets, &survs, k, config.beam_width);
    }
    unpack_lanes(engine, (0..num_candidates).collect())?;
    finalize_beam_result(&beams[0].actions, beams[0].ret, beams[0].surv, branches_evaluated, imagined_steps)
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
    warm_start: Option<&[Action]>,
    mut scorer: Option<&mut (dyn BranchScorer + 'a)>,
) -> Result<(PlanResult, BeamWarmStart)> {
    let (batch_size, horizon) = (engine.batch_size(), config.horizon);
    let mut beams = vec![Beam::<RolloutState> {
        extra: root_state.branch_state(0)?,
        actions: Vec::with_capacity(horizon),
        ret: 0.0,
        surv: 1.0,
    }];
    let (mut branches_evaluated, mut imagined_steps) = (0usize, 0usize);
    let mut step_actions = Vec::with_capacity(batch_size);
    let pack = can_pack(engine, scorer.is_some());
    let mut used = 0;

    for h in 0..horizon {
        let mut top_beams: Vec<(usize, Beam<RolloutState>)> = Vec::with_capacity(config.beam_width + 1);
        let mut cand_order_idx = 0usize;
        let need_child_states = h + 1 < horizon;

        for (p_idx, beam) in beams.iter().enumerate() {
            let children =
                expand_for_beam(p_idx, &beam.actions, h, action_space, k, config.init_std, warm_start, rng);
            branches_evaluated = branches_evaluated.saturating_add(children.len());

            for (chunk_idx, act_chunk) in children.chunks(batch_size).enumerate() {
                let chunk_len = act_chunk.len();
                let mut parent_state = beam.extra.clone();
                if matches!(engine.noise_mode(), BatchedNoiseMode::Independent)
                    && (p_idx > 0 || chunk_idx > 0)
                {
                    parent_state.seed =
                        mix_seed(&[beam.extra.seed, h as u64, p_idx as u64, chunk_idx as u64, 0x4245_414D]);
                }
                engine.reset_from_rollout_state(&parent_state)?;
                used = chunk_len;
                if pack {
                    pack_lanes(engine, (0..used).collect())?;
                }

                step_actions.clear();
                step_actions.extend(act_chunk.iter().cloned());
                let (rets, survs) = score_beam_batch(
                    engine,
                    vec![beam.ret; chunk_len],
                    vec![beam.surv; chunk_len],
                    &mut step_actions,
                    h,
                    config,
                    &mut scorer,
                    &mut imagined_steps,
                )?;
                for (slot, act) in act_chunk.iter().enumerate() {
                    let order_idx = cand_order_idx;
                    cand_order_idx += 1;
                    insert_chunked_beam(
                        &mut top_beams,
                        config.beam_width,
                        order_idx,
                        rets[slot],
                        survs[slot],
                        &beam.actions,
                        act,
                        || -> Result<RolloutState> {
                            if need_child_states {
                                let mut child = engine.state().branch_state(slot)?;
                                // All lanes can view one buffer, so even a single lane may need a copy.
                                own_memory(&mut child.memory)?;
                                Ok(child)
                            } else {
                                Ok(beam.extra.clone())
                            }
                        },
                    )?;
                }
            }
        }
        beams = top_beams.into_iter().map(|(_, b)| b).collect();
    }
    unpack_lanes(engine, (0..used).collect())?;

    let best = &beams[0];
    finalize_beam_result(&best.actions, best.ret, best.surv, branches_evaluated, imagined_steps)
}

crate::short_fns!(fn finalize_beam_result( actions: &[Action], ret: f64, surv: f64, branches_evaluated: usize, imagined_steps: usize, ) -> Result<(PlanResult, BeamWarmStart)> => { let best_seq = actions.to_vec(); let result = finalize_plan_result(best_seq.clone(), ret, surv, branches_evaluated, imagined_steps, "BeamSearch")?; Ok((result, BeamWarmStart { nominal: best_seq })) };);

/// Expand a validated beam parent in deterministic order. The caller supplies the
/// perturbation so World keeps its f32 arithmetic and Omni uses f64 intermediates.
pub fn expand_beam_actions(
    action_space: &ActionSpace,
    k: usize,
    nominal_hint: Option<&Action>,
    parent_last: Option<&Action>,
    rng: &mut Rng,
    perturb: impl Fn(f32, f32) -> f32,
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
                let values =
                    (0..*dim).map(|d| perturb(anchor[d], rng.normal()).clamp(low[d], high[d])).collect();
                out.push(Action::Continuous(values));
            }
            out
        }
    }
}

crate::short_fns!(#[inline] pub(crate) fn cmp_desc_f64(a: f64, b: f64) -> Ordering => b.partial_cmp(&a).unwrap_or(Ordering::Equal););
