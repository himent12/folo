//! Tree-search MPC strategies (`Exhaustive` and policy-guided `BeamSearch` with on-device
//! `select_branches`) over [`BatchedOmniRolloutEngine`].

use std::cmp::Ordering;

use folo_core::rng::Rng;
use folo_core::{Device, no_grad, with_autocast};
use folo_data::mix_seed;
use folo_data::world::{Action, ActionSpace};
use folo_world::{BatchedNoiseMode, PlanResult, PlannerConfig, SampleConfig, WorldValueHead};

use crate::engine::{BatchedOmniRolloutEngine, BatchedOmniState, OmniModel, OmniRolloutState};
use crate::error::{OmniError, Result};
use crate::rl::{OmniActorCritic, OmniPolicyDist};

use super::OmniPlannerConfig;
use super::mixed::{extract_batched_slots_rl_features, extract_states_rl_features};
use super::objectives::ObjectAwareBranchScorer;
use super::sampling::{OmniWarmStart, cmp_desc_f64, midpoint_f32};
use super::scoring::{
    OmniTrajectoryAccumulator, checked_f64_to_f32, evaluate_omni_trajectories, should_emit_future,
};

pub(crate) fn checked_pow_usize(base: usize, exp: usize) -> Option<usize> {
    (0..exp).try_fold(1usize, |acc, _| acc.checked_mul(base))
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
    Action::Continuous(
        (0..center.len())
            .map(|d| {
                ((f64::from(center[d]) + f64::from(std) * f64::from(rng.normal())) as f32)
                    .clamp(low[d], high[d])
            })
            .collect(),
    )
}

/// Exact exhaustive discrete tree search over all `A^H` action sequences.
pub(crate) fn plan_exhaustive<M: OmniModel>(
    engine: &mut BatchedOmniRolloutEngine<M>,
    root_state: &BatchedOmniState,
    action_space: &ActionSpace,
    config: &OmniPlannerConfig,
    scorer: &ObjectAwareBranchScorer,
    value_head: Option<&WorldValueHead>,
    actor_critic: Option<&OmniActorCritic>,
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

    let sequences: Vec<Vec<Action>> = (0..total_branches)
        .map(|mut rem| {
            let mut seq = vec![Action::Discrete(0); horizon];
            for step in (0..horizon).rev() {
                seq[step] = Action::Discrete((rem % num_actions) as u32);
                rem /= num_actions;
            }
            seq
        })
        .collect();

    let eval = evaluate_omni_trajectories(
        engine,
        root_state,
        &sequences,
        config,
        scorer,
        value_head,
        actor_critic,
        0,
    )?;
    let mut best_idx = 0usize;
    for (idx, &ret) in eval.returns.iter().enumerate().skip(1) {
        if ret > eval.returns[best_idx] {
            best_idx = idx;
        }
    }
    let best_seq = sequences[best_idx].clone();
    Ok(PlanResult {
        best_action: best_seq[0].clone(),
        action_sequence: best_seq,
        expected_return: checked_f64_to_f32(eval.returns[best_idx], "Exhaustive expected_return")?,
        survival_prob: checked_f64_to_f32(
            eval.survivals[best_idx].clamp(0.0, 1.0),
            "Exhaustive survival_prob",
        )?,
        branches_evaluated: total_branches,
        imagined_steps: eval.imagined_steps,
    })
}

struct BeamSetup {
    batch_size: usize,
    horizon: usize,
    repeat: usize,
    sample_cfg: SampleConfig,
    prior_weight: f64,
    discount: f64,
    need_policy_hints: bool,
    need_policy_prior: bool,
    emit_future: bool,
}

impl BeamSetup {
    fn new<M: OmniModel>(
        engine: &BatchedOmniRolloutEngine<M>,
        action_space: &ActionSpace,
        config: &OmniPlannerConfig,
        scorer: &ObjectAwareBranchScorer,
        value_head: Option<&WorldValueHead>,
        actor_critic: Option<&OmniActorCritic>,
    ) -> Self {
        let horizon = config.planner.horizon;
        let prior_weight = f64::from(config.policy_prior_weight);
        let need_policy_hints =
            actor_critic.is_some() && matches!(action_space, ActionSpace::Continuous { .. });
        let need_policy_prior = actor_critic.is_some() && prior_weight > 0.0;
        let emit_future = should_emit_future(
            engine,
            config,
            scorer,
            value_head,
            actor_critic,
            horizon > 1 && (need_policy_hints || need_policy_prior),
        );
        Self {
            batch_size: engine.batch_size(),
            horizon,
            repeat: config.planner.action_repeat,
            sample_cfg: *engine.sample_config(),
            prior_weight,
            discount: f64::from(config.planner.discount),
            need_policy_hints,
            need_policy_prior,
            emit_future,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn rollout_beam_repeat<M: OmniModel>(
    engine: &mut BatchedOmniRolloutEngine<M>,
    step_actions: &mut Vec<Action>,
    active_lanes: usize,
    h: usize,
    setup: &BeamSetup,
    init_returns: Vec<f64>,
    init_survivals: Vec<f64>,
    scorer: &ObjectAwareBranchScorer,
    config: &OmniPlannerConfig,
    value_head: Option<&WorldValueHead>,
    actor_critic: Option<&OmniActorCritic>,
    imagined_steps: &mut usize,
) -> Result<OmniTrajectoryAccumulator> {
    let pad_action = step_actions[0].clone();
    while step_actions.len() < setup.batch_size {
        step_actions.push(pad_action.clone());
    }
    let mut acc = OmniTrajectoryAccumulator::from_initial(init_returns, init_survivals, config)?;
    for r in 0..setup.repeat {
        let step =
            engine.step_batch_latents_with_options(step_actions, &setup.sample_cfg, setup.emit_future)?;
        *imagined_steps = imagined_steps.saturating_add(active_lanes);
        acc.accumulate_step(
            engine,
            &step,
            active_lanes,
            h * setup.repeat + r,
            scorer,
            config,
            value_head,
            actor_critic,
        )?;
    }
    Ok(acc)
}

fn greedy_policy_hints(
    need_policy_hints: bool,
    dist: Option<&OmniPolicyDist>,
    action_space: &ActionSpace,
) -> Result<Option<Vec<Action>>> {
    if need_policy_hints && let Some(d) = dist {
        let _ng = no_grad();
        Ok(Some(d.greedy_actions(action_space)?))
    } else {
        Ok(None)
    }
}

#[derive(Clone)]
struct FastBeam {
    slot: usize,
    actions: Vec<Action>,
    ret: f64,
    prior_score: f64,
    surv: f64,
}

#[derive(Clone)]
struct ChunkedBeam {
    state: OmniRolloutState,
    actions: Vec<Action>,
    ret: f64,
    prior_score: f64,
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
    actor_critic: Option<&OmniActorCritic>,
    rng: &mut Rng,
    warm_start: Option<&[Action]>,
) -> Result<(PlanResult, OmniWarmStart)> {
    let k = branch_factor(action_space, &config.planner);
    let setup = BeamSetup::new(engine, action_space, config, scorer, value_head, actor_critic);
    if setup.batch_size >= config.planner.beam_width.saturating_mul(k) {
        plan_beam_in_place(
            engine,
            root_state,
            action_space,
            config,
            scorer,
            value_head,
            actor_critic,
            k,
            &setup,
            rng,
            warm_start,
        )
    } else {
        plan_beam_chunked(
            engine,
            root_state,
            action_space,
            config,
            scorer,
            value_head,
            actor_critic,
            k,
            &setup,
            rng,
            warm_start,
        )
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
    actor_critic: Option<&OmniActorCritic>,
    k: usize,
    setup: &BeamSetup,
    rng: &mut Rng,
    warm_start: Option<&[Action]>,
) -> Result<(PlanResult, OmniWarmStart)> {
    engine.restore_state(root_state)?;
    let mut beams = vec![FastBeam {
        slot: 0,
        actions: Vec::with_capacity(setup.horizon),
        ret: 0.0,
        prior_score: 0.0,
        surv: 1.0,
    }];
    let (mut branches_evaluated, mut imagined_steps) = (0usize, 0usize);
    let mut gather_indices = Vec::with_capacity(setup.batch_size);
    let mut step_actions = Vec::with_capacity(setup.batch_size);

    for h in 0..setup.horizon {
        let num_candidates = beams.len() * k;
        branches_evaluated = branches_evaluated.saturating_add(num_candidates);

        let parent_dist = if let Some(ac) = actor_critic
            && (setup.need_policy_hints || setup.need_policy_prior)
        {
            let _ng = no_grad();
            let parent_slots: Vec<usize> = beams.iter().map(|b| b.slot).collect();
            Some(with_autocast(false, || {
                let feats = extract_batched_slots_rl_features(
                    engine.omni_model(),
                    engine.state(),
                    &parent_slots,
                    config.fast_future_rl_features && h > 0,
                    ac.config().feature_mode,
                )?;
                ac.forward_actor(feats.as_tensor())
            })?)
        } else {
            None
        };
        let policy_hints = greedy_policy_hints(setup.need_policy_hints, parent_dist.as_ref(), action_space)?;

        if h > 0 {
            gather_indices.clear();
            for beam in &beams {
                gather_indices.extend(std::iter::repeat_n(beam.slot, k));
            }
            gather_indices.resize(setup.batch_size, beams[0].slot);
            engine.select_branches(&gather_indices)?;
        }

        let mut cand_returns = Vec::with_capacity(num_candidates);
        let mut cand_priors = Vec::with_capacity(num_candidates);
        let mut cand_survivals = Vec::with_capacity(num_candidates);
        let mut cand_actions = Vec::with_capacity(num_candidates);
        step_actions.clear();

        for (p_idx, beam) in beams.iter().enumerate() {
            let nominal_hint = (p_idx == 0).then(|| warm_start.and_then(|ws| ws.get(h))).flatten();
            let policy_hint = policy_hints.as_ref().map(|v| &v[p_idx]);
            for act in expand_actions(
                action_space,
                k,
                config.planner.init_std,
                nominal_hint.or(policy_hint),
                beam.actions.last(),
                rng,
            ) {
                cand_returns.push(beam.ret);
                cand_priors.push(beam.prior_score);
                cand_survivals.push(beam.surv);
                cand_actions.push(act.clone());
                step_actions.push(act);
            }
        }

        if setup.need_policy_prior
            && let Some(ref dist) = parent_dist
        {
            let gamma_h = setup.discount.powf((h * setup.repeat) as f64);
            for (slot, lp) in
                evaluate_parent_child_log_probs(dist, k, &cand_actions, action_space)?.into_iter().enumerate()
            {
                let surv_w = if config.planner.survival_weighting { cand_survivals[slot] } else { 1.0 };
                cand_priors[slot] += gamma_h * surv_w * setup.prior_weight * lp;
            }
        }

        let acc = rollout_beam_repeat(
            engine,
            &mut step_actions,
            num_candidates,
            h,
            setup,
            cand_returns,
            cand_survivals,
            scorer,
            config,
            value_head,
            actor_critic,
            &mut imagined_steps,
        )?;
        let (rets, survs) = (acc.returns_f64(), acc.survivals_f64());
        let mut order: Vec<usize> = (0..num_candidates).collect();
        order.sort_by(|&a, &b| {
            cmp_desc_f64(rets[a] + cand_priors[a], rets[b] + cand_priors[b]).then_with(|| a.cmp(&b))
        });

        let keep = num_candidates.min(config.planner.beam_width);
        beams = order[..keep]
            .iter()
            .map(|&cand_idx| {
                let mut seq = beams[cand_idx / k].actions.clone();
                seq.push(cand_actions[cand_idx].clone());
                FastBeam {
                    slot: cand_idx,
                    actions: seq,
                    ret: rets[cand_idx],
                    prior_score: cand_priors[cand_idx],
                    surv: survs[cand_idx],
                }
            })
            .collect();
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
    actor_critic: Option<&OmniActorCritic>,
    k: usize,
    setup: &BeamSetup,
    rng: &mut Rng,
    warm_start: Option<&[Action]>,
) -> Result<(PlanResult, OmniWarmStart)> {
    let mut beams = vec![ChunkedBeam {
        state: root_state.branch_state(0)?,
        actions: Vec::with_capacity(setup.horizon),
        ret: 0.0,
        prior_score: 0.0,
        surv: 1.0,
    }];
    let (mut branches_evaluated, mut imagined_steps) = (0usize, 0usize);
    let mut step_actions = Vec::with_capacity(setup.batch_size);

    for h in 0..setup.horizon {
        let mut top_beams: Vec<(usize, ChunkedBeam)> = Vec::with_capacity(config.planner.beam_width + 1);
        let mut cand_order_idx = 0usize;
        let need_child_states = h + 1 < setup.horizon;
        let gamma_h = setup.discount.powf((h * setup.repeat) as f64);

        let mut all_children: Vec<Vec<Action>> = Vec::with_capacity(beams.len());
        let mut all_log_ps: Option<Vec<f64>> =
            setup.need_policy_prior.then(|| Vec::with_capacity(beams.len() * k));

        for (p_chunk_idx, beam_chunk) in beams.chunks(setup.batch_size).enumerate() {
            let p_base = p_chunk_idx * setup.batch_size;
            let chunk_dist = if let Some(ac) = actor_critic
                && (setup.need_policy_hints || setup.need_policy_prior)
            {
                let _ng = no_grad();
                let parent_states: Vec<&OmniRolloutState> = beam_chunk.iter().map(|b| &b.state).collect();
                Some(with_autocast(false, || {
                    let feats = extract_states_rl_features(
                        engine.omni_model(),
                        &parent_states,
                        config.fast_future_rl_features && h > 0,
                        ac.config().feature_mode,
                    )?;
                    ac.forward_actor(feats.as_tensor())
                })?)
            } else {
                None
            };
            let policy_hints =
                greedy_policy_hints(setup.need_policy_hints, chunk_dist.as_ref(), action_space)?;

            let mut chunk_flat_children =
                if setup.need_policy_prior { Vec::with_capacity(beam_chunk.len() * k) } else { Vec::new() };
            for (local_i, beam) in beam_chunk.iter().enumerate() {
                let nominal_hint =
                    (p_base + local_i == 0).then(|| warm_start.and_then(|ws| ws.get(h))).flatten();
                let policy_hint = policy_hints.as_ref().map(|v| &v[local_i]);
                let children = expand_actions(
                    action_space,
                    k,
                    config.planner.init_std,
                    nominal_hint.or(policy_hint),
                    beam.actions.last(),
                    rng,
                );
                branches_evaluated = branches_evaluated.saturating_add(children.len());
                if setup.need_policy_prior {
                    chunk_flat_children.extend(children.iter().cloned());
                }
                all_children.push(children);
            }
            if let (Some(out_lps), Some(dist)) = (all_log_ps.as_mut(), chunk_dist.as_ref()) {
                out_lps.extend(evaluate_parent_child_log_probs(dist, k, &chunk_flat_children, action_space)?);
            }
        }

        for (p_idx, (beam, children)) in beams.iter().zip(all_children.iter()).enumerate() {
            let surv_w = if config.planner.survival_weighting { beam.surv } else { 1.0 };
            for (chunk_idx, act_chunk) in children.chunks(setup.batch_size).enumerate() {
                let chunk_len = act_chunk.len();
                let chunk_base = chunk_idx * setup.batch_size;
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
                let acc = rollout_beam_repeat(
                    engine,
                    &mut step_actions,
                    chunk_len,
                    h,
                    setup,
                    vec![beam.ret; chunk_len],
                    vec![beam.surv; chunk_len],
                    scorer,
                    config,
                    value_head,
                    actor_critic,
                    &mut imagined_steps,
                )?;
                let (rets, survs) = (acc.returns_f64(), acc.survivals_f64());
                for slot in 0..chunk_len {
                    let order_idx = cand_order_idx;
                    cand_order_idx += 1;
                    let ret = rets[slot];
                    let prior_score = beam.prior_score
                        + all_log_ps.as_ref().map_or(0.0, |v| {
                            gamma_h * surv_w * setup.prior_weight * v[p_idx * k + chunk_base + slot]
                        });
                    let rank_score = ret + prior_score;
                    let better_than = |(o_idx, o_beam): &(usize, ChunkedBeam)| {
                        cmp_desc_f64(rank_score, o_beam.ret + o_beam.prior_score)
                            .then_with(|| order_idx.cmp(o_idx))
                            == Ordering::Less
                    };
                    if top_beams.len() < config.planner.beam_width
                        || top_beams.last().is_some_and(better_than)
                    {
                        let state = if need_child_states {
                            engine.state().branch_state(slot)?
                        } else {
                            beam.state.clone()
                        };
                        let mut seq = beam.actions.clone();
                        seq.push(act_chunk[slot].clone());
                        let cand = ChunkedBeam { state, actions: seq, ret, prior_score, surv: survs[slot] };
                        let pos = top_beams.iter().position(better_than).unwrap_or(top_beams.len());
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

fn evaluate_parent_child_log_probs(
    parent_dist: &OmniPolicyDist,
    k: usize,
    actions: &[Action],
    action_space: &ActionSpace,
) -> Result<Vec<f64>> {
    let _ng = no_grad();
    let lp = parent_dist.repeat_interleave(k)?.log_prob_actions(actions, action_space)?;
    let lp_cpu = if lp.device().is_cpu() { lp } else { lp.to_device(Device::Cpu)? };
    Ok(lp_cpu.to_vec::<f32>()?.into_iter().map(f64::from).collect())
}

fn finalize_beam(
    actions: &[Action],
    ret: f64,
    surv: f64,
    branches_evaluated: usize,
    imagined_steps: usize,
) -> Result<(PlanResult, OmniWarmStart)> {
    let best_seq = actions.to_vec();
    let res = PlanResult {
        best_action: best_seq[0].clone(),
        action_sequence: best_seq.clone(),
        expected_return: checked_f64_to_f32(ret, "BeamSearch expected_return")?,
        survival_prob: checked_f64_to_f32(surv.clamp(0.0, 1.0), "BeamSearch survival_prob")?,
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
