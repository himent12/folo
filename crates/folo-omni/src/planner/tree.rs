//! Tree-search MPC strategies (`Exhaustive` and policy-guided `BeamSearch` with on-device
//! `select_branches`) over [`BatchedOmniRolloutEngine`].

use std::cmp::Ordering;

use folo_core::rng::Rng;
use folo_core::{Device, no_grad, with_autocast};
use folo_data::mix_seed;
use folo_data::world::{Action, ActionSpace};
use folo_world::{BatchedNoiseMode, PlannerConfig, SampleConfig, WorldValueHead};

use crate::engine::{BatchedOmniRolloutEngine, BatchedOmniState, OmniModel, OmniRolloutState};
use crate::error::{OmniError, Result, ensure_omni};
use crate::rl::{OmniActorCritic, OmniPolicyDist};

use super::mixed::{extract_batched_slots_rl_features, extract_states_rl_features};
use super::objectives::ObjectAwareBranchScorer;
use super::sampling::{OmniWarmStart, cmp_desc_f64, finalize_plan_report, midpoint_vec};
use super::scoring::{
    BatchEvalOutput, OmniTrajectoryAccumulator, aggregate_replica_outputs, evaluate_omni_trajectories,
    evaluate_omni_trajectories_single_replica, replica_seed, should_emit_future,
};
use super::{OmniPlanReport, OmniPlannerConfig};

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
) -> Result<OmniPlanReport> {
    let ActionSpace::Discrete { names } = action_space else {
        return Err(OmniError::Invalid("Exhaustive planner requires ActionSpace::Discrete".into()));
    };
    let (num_actions, horizon) = (names.len(), config.planner.horizon);
    let total_branches = checked_pow_usize(num_actions, horizon).ok_or_else(|| {
        OmniError::Invalid(format!("Exhaustive planner: {num_actions}^{horizon} overflows usize"))
    })?;
    ensure_omni!(
        total_branches <= config.planner.max_branches,
        "Exhaustive planner: {num_actions}^{horizon} = {total_branches} exceeds max_branches ({})",
        config.planner.max_branches
    );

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
    finalize_plan_report(
        "Exhaustive",
        sequences[best_idx].clone(),
        eval.returns[best_idx],
        eval.survivals[best_idx],
        eval.critic_stds.as_ref().map(|v| v[best_idx]),
        eval.flow_return_stds.as_ref().map(|v| v[best_idx]),
        total_branches,
        eval.imagined_steps,
        config,
    )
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

struct BeamCtx<'a, M: OmniModel> {
    engine: &'a mut BatchedOmniRolloutEngine<M>,
    root_state: &'a BatchedOmniState,
    action_space: &'a ActionSpace,
    config: &'a OmniPlannerConfig,
    scorer: &'a ObjectAwareBranchScorer,
    value_head: Option<&'a WorldValueHead>,
    actor_critic: Option<&'a OmniActorCritic>,
    k: usize,
    setup: BeamSetup,
    rng: &'a mut Rng,
    warm_start: Option<&'a [Action]>,
}

impl<M: OmniModel> BeamCtx<'_, M> {
    fn rollout_repeat(
        &mut self,
        step_actions: &mut Vec<Action>,
        active_lanes: usize,
        h: usize,
        init_returns: Vec<f64>,
        init_survivals: Vec<f64>,
        imagined_steps: &mut usize,
    ) -> Result<OmniTrajectoryAccumulator> {
        let pad_action = step_actions[0].clone();
        while step_actions.len() < self.setup.batch_size {
            step_actions.push(pad_action.clone());
        }
        let mut acc = OmniTrajectoryAccumulator::from_initial(init_returns, init_survivals, self.config)?;
        for r in 0..self.setup.repeat {
            let step = self.engine.step_batch_latents_with_options(
                step_actions,
                &self.setup.sample_cfg,
                self.setup.emit_future,
            )?;
            *imagined_steps = imagined_steps.saturating_add(active_lanes);
            acc.accumulate_step(
                self.engine,
                &step,
                active_lanes,
                h * self.setup.repeat + r,
                self.scorer,
                self.config,
                self.value_head,
                self.actor_critic,
            )?;
        }
        Ok(acc)
    }

    fn eval_actor_dist(
        &self,
        make_feats: impl FnOnce(
            &crate::model::FoloOmniModel,
            &BatchedOmniState,
            crate::rl::OmniRlFeatureMode,
        ) -> Result<crate::rl::OmniRlFeatures>,
    ) -> Result<(Option<OmniPolicyDist>, Option<Vec<Action>>)> {
        let dist = if let Some(ac) = self.actor_critic
            && (self.setup.need_policy_hints || self.setup.need_policy_prior)
        {
            let _ng = no_grad();
            Some(with_autocast(false, || {
                let feats =
                    make_feats(self.engine.omni_model(), self.engine.state(), ac.config().feature_mode)?;
                ac.forward_actor(feats.as_tensor())
            })?)
        } else {
            None
        };
        let hints = if self.setup.need_policy_hints
            && let Some(d) = dist.as_ref()
        {
            let _ng = no_grad();
            Some(d.greedy_actions(self.action_space)?)
        } else {
            None
        };
        Ok((dist, hints))
    }

    fn plan_in_place(&mut self) -> Result<(OmniPlanReport, OmniWarmStart)> {
        self.engine.restore_state(self.root_state)?;
        let mut beams = vec![FastBeam {
            slot: 0,
            actions: Vec::with_capacity(self.setup.horizon),
            ret: 0.0,
            prior_score: 0.0,
            surv: 1.0,
            critic_std: None,
        }];
        let (mut branches_evaluated, mut imagined_steps) = (0usize, 0usize);
        let mut gather_indices = Vec::with_capacity(self.setup.batch_size);
        let mut step_actions = Vec::with_capacity(self.setup.batch_size);

        for h in 0..self.setup.horizon {
            let num_candidates = beams.len() * self.k;
            branches_evaluated = branches_evaluated.saturating_add(num_candidates);

            let use_fast = self.config.fast_future_rl_features && h > 0;
            let (parent_dist, policy_hints) = self.eval_actor_dist(|m, st, mode| {
                let parent_slots: Vec<usize> = beams.iter().map(|b| b.slot).collect();
                extract_batched_slots_rl_features(m, st, &parent_slots, use_fast, mode)
            })?;

            if h > 0 {
                gather_indices.clear();
                for beam in &beams {
                    gather_indices.extend(std::iter::repeat_n(beam.slot, self.k));
                }
                gather_indices.resize(self.setup.batch_size, beams[0].slot);
                self.engine.select_branches(&gather_indices)?;
            }

            let mut cand_returns = Vec::with_capacity(num_candidates);
            let mut cand_priors = Vec::with_capacity(num_candidates);
            let mut cand_survivals = Vec::with_capacity(num_candidates);
            let mut cand_actions = Vec::with_capacity(num_candidates);
            step_actions.clear();

            for (p_idx, beam) in beams.iter().enumerate() {
                let nominal_hint = (p_idx == 0).then(|| self.warm_start.and_then(|ws| ws.get(h))).flatten();
                let policy_hint = policy_hints.as_ref().map(|v| &v[p_idx]);
                for act in expand_actions(
                    self.action_space,
                    self.k,
                    self.config.planner.init_std,
                    nominal_hint.or(policy_hint),
                    beam.actions.last(),
                    self.rng,
                ) {
                    cand_returns.push(beam.ret);
                    cand_priors.push(beam.prior_score);
                    cand_survivals.push(beam.surv);
                    cand_actions.push(act.clone());
                    step_actions.push(act);
                }
            }

            if self.setup.need_policy_prior
                && let Some(ref dist) = parent_dist
            {
                let gamma_h = self.setup.discount.powf((h * self.setup.repeat) as f64);
                for (slot, lp) in
                    evaluate_parent_child_log_probs(dist, self.k, &cand_actions, self.action_space)?
                        .into_iter()
                        .enumerate()
                {
                    let surv_w =
                        if self.config.planner.survival_weighting { cand_survivals[slot] } else { 1.0 };
                    cand_priors[slot] += gamma_h * surv_w * self.setup.prior_weight * lp;
                }
            }

            let acc = self.rollout_repeat(
                &mut step_actions,
                num_candidates,
                h,
                cand_returns,
                cand_survivals,
                &mut imagined_steps,
            )?;
            let (rets, survs, cstds) = (acc.returns_f64(), acc.survivals_f64(), acc.critic_stds_f64());
            let mut order: Vec<usize> = (0..num_candidates).collect();
            order.sort_by(|&a, &b| {
                cmp_desc_f64(rets[a] + cand_priors[a], rets[b] + cand_priors[b]).then_with(|| a.cmp(&b))
            });

            let keep = num_candidates.min(self.config.planner.beam_width);
            beams = order[..keep]
                .iter()
                .map(|&cand_idx| {
                    let mut seq = beams[cand_idx / self.k].actions.clone();
                    seq.push(cand_actions[cand_idx].clone());
                    FastBeam {
                        slot: cand_idx,
                        actions: seq,
                        ret: rets[cand_idx],
                        prior_score: cand_priors[cand_idx],
                        surv: survs[cand_idx],
                        critic_std: cstds.map(|v| v[cand_idx]),
                    }
                })
                .collect();
        }

        let summary: Vec<BeamCandidate> = beams
            .into_iter()
            .map(|b| BeamCandidate {
                actions: b.actions,
                ret: b.ret,
                prior_score: b.prior_score,
                surv: b.surv,
                critic_std: b.critic_std,
            })
            .collect();
        self.finalize_beams(summary, branches_evaluated, imagined_steps)
    }

    fn plan_chunked(&mut self) -> Result<(OmniPlanReport, OmniWarmStart)> {
        let mut beams = vec![ChunkedBeam {
            state: self.root_state.branch_state(0)?,
            actions: Vec::with_capacity(self.setup.horizon),
            ret: 0.0,
            prior_score: 0.0,
            surv: 1.0,
            critic_std: None,
        }];
        let (mut branches_evaluated, mut imagined_steps) = (0usize, 0usize);
        let mut step_actions = Vec::with_capacity(self.setup.batch_size);

        for h in 0..self.setup.horizon {
            let mut top_beams: Vec<(usize, ChunkedBeam)> =
                Vec::with_capacity(self.config.planner.beam_width + 1);
            let mut cand_order_idx = 0usize;
            let need_child_states = h + 1 < self.setup.horizon;
            let gamma_h = self.setup.discount.powf((h * self.setup.repeat) as f64);

            let mut all_children: Vec<Vec<Action>> = Vec::with_capacity(beams.len());
            let mut all_log_ps: Option<Vec<f64>> =
                self.setup.need_policy_prior.then(|| Vec::with_capacity(beams.len() * self.k));

            for (p_chunk_idx, beam_chunk) in beams.chunks(self.setup.batch_size).enumerate() {
                let p_base = p_chunk_idx * self.setup.batch_size;
                let use_fast = self.config.fast_future_rl_features && h > 0;
                let (chunk_dist, policy_hints) = self.eval_actor_dist(|m, _, mode| {
                    let parent_states: Vec<&OmniRolloutState> = beam_chunk.iter().map(|b| &b.state).collect();
                    extract_states_rl_features(m, &parent_states, use_fast, mode)
                })?;

                let mut chunk_flat_children = if self.setup.need_policy_prior {
                    Vec::with_capacity(beam_chunk.len() * self.k)
                } else {
                    Vec::new()
                };
                for (local_i, beam) in beam_chunk.iter().enumerate() {
                    let nominal_hint =
                        (p_base + local_i == 0).then(|| self.warm_start.and_then(|ws| ws.get(h))).flatten();
                    let policy_hint = policy_hints.as_ref().map(|v| &v[local_i]);
                    let children = expand_actions(
                        self.action_space,
                        self.k,
                        self.config.planner.init_std,
                        nominal_hint.or(policy_hint),
                        beam.actions.last(),
                        self.rng,
                    );
                    branches_evaluated = branches_evaluated.saturating_add(children.len());
                    if self.setup.need_policy_prior {
                        chunk_flat_children.extend(children.iter().cloned());
                    }
                    all_children.push(children);
                }
                if let (Some(out_lps), Some(dist)) = (all_log_ps.as_mut(), chunk_dist.as_ref()) {
                    out_lps.extend(evaluate_parent_child_log_probs(
                        dist,
                        self.k,
                        &chunk_flat_children,
                        self.action_space,
                    )?);
                }
            }

            for (p_idx, (beam, children)) in beams.iter().zip(all_children.iter()).enumerate() {
                let surv_w = if self.config.planner.survival_weighting { beam.surv } else { 1.0 };
                for (chunk_idx, act_chunk) in children.chunks(self.setup.batch_size).enumerate() {
                    let chunk_len = act_chunk.len();
                    let chunk_base = chunk_idx * self.setup.batch_size;
                    let mut parent_state = beam.state.clone();
                    if matches!(self.engine.noise_mode(), BatchedNoiseMode::Independent)
                        && (p_idx > 0 || chunk_idx > 0)
                    {
                        parent_state.seed = mix_seed(&[
                            beam.state.seed,
                            h as u64,
                            p_idx as u64,
                            chunk_idx as u64,
                            0x4245_414D,
                        ]);
                    }
                    self.engine.reset_from_rollout_state(&parent_state)?;

                    step_actions.clear();
                    step_actions.extend(act_chunk.iter().cloned());
                    let acc = self.rollout_repeat(
                        &mut step_actions,
                        chunk_len,
                        h,
                        vec![beam.ret; chunk_len],
                        vec![beam.surv; chunk_len],
                        &mut imagined_steps,
                    )?;
                    let (rets, survs, cstds) =
                        (acc.returns_f64(), acc.survivals_f64(), acc.critic_stds_f64());
                    for slot in 0..chunk_len {
                        let order_idx = cand_order_idx;
                        cand_order_idx += 1;
                        let ret = rets[slot];
                        let prior_score = beam.prior_score
                            + all_log_ps.as_ref().map_or(0.0, |v| {
                                gamma_h
                                    * surv_w
                                    * self.setup.prior_weight
                                    * v[p_idx * self.k + chunk_base + slot]
                            });
                        let rank_score = ret + prior_score;
                        let better_than = |(o_idx, o_beam): &(usize, ChunkedBeam)| {
                            cmp_desc_f64(rank_score, o_beam.ret + o_beam.prior_score)
                                .then_with(|| order_idx.cmp(o_idx))
                                == Ordering::Less
                        };
                        if top_beams.len() < self.config.planner.beam_width
                            || top_beams.last().is_some_and(better_than)
                        {
                            let state = if need_child_states {
                                self.engine.state().branch_state(slot)?
                            } else {
                                beam.state.clone()
                            };
                            let mut seq = beam.actions.clone();
                            seq.push(act_chunk[slot].clone());
                            let cand = ChunkedBeam {
                                state,
                                actions: seq,
                                ret,
                                prior_score,
                                surv: survs[slot],
                                critic_std: cstds.map(|v| v[slot]),
                            };
                            let pos = top_beams.iter().position(better_than).unwrap_or(top_beams.len());
                            top_beams.insert(pos, (order_idx, cand));
                            if top_beams.len() > self.config.planner.beam_width {
                                top_beams.pop();
                            }
                        }
                    }
                }
            }
            beams = top_beams.into_iter().map(|(_, b)| b).collect();
        }

        let summary: Vec<BeamCandidate> = beams
            .into_iter()
            .map(|b| BeamCandidate {
                actions: b.actions,
                ret: b.ret,
                prior_score: b.prior_score,
                surv: b.surv,
                critic_std: b.critic_std,
            })
            .collect();
        self.finalize_beams(summary, branches_evaluated, imagined_steps)
    }

    fn finalize_beams(
        &mut self,
        beams: Vec<BeamCandidate>,
        branches_evaluated: usize,
        mut imagined_steps: usize,
    ) -> Result<(OmniPlanReport, OmniWarmStart)> {
        let replicas = self.config.uncertainty_replicas.max(1);
        if replicas <= 1 {
            let best = &beams[0];
            let res = finalize_plan_report(
                "BeamSearch",
                best.actions.clone(),
                best.ret,
                best.surv,
                best.critic_std,
                None,
                branches_evaluated,
                imagined_steps,
                self.config,
            )?;
            return Ok((res, OmniWarmStart::Beam { nominal: best.actions.clone() }));
        }
        let sequences: Vec<Vec<Action>> = beams.iter().map(|b| b.actions.clone()).collect();
        let has_critic = beams.iter().all(|b| b.critic_std.is_some());
        let mut outputs = Vec::with_capacity(replicas);
        outputs.push(BatchEvalOutput {
            returns: beams.iter().map(|b| b.ret).collect(),
            survivals: beams.iter().map(|b| b.surv).collect(),
            critic_stds: has_critic.then(|| beams.iter().map(|b| b.critic_std.expect("checked")).collect()),
            flow_return_stds: None,
            imagined_steps: 0,
        });
        for rep in 1..replicas {
            let mut rep_root = self.root_state.clone();
            rep_root.seed = replica_seed(self.root_state.seed, 0, rep);
            outputs.push(evaluate_omni_trajectories_single_replica(
                self.engine,
                &rep_root,
                &sequences,
                self.config,
                self.scorer,
                self.value_head,
                self.actor_critic,
                0,
            )?);
        }
        let agg = aggregate_replica_outputs(&outputs, self.config.flow_uncertainty_beta);
        imagined_steps = imagined_steps.saturating_add(agg.imagined_steps);
        let mut best_idx = 0usize;
        let mut best_rank = agg.returns[0] + beams[0].prior_score;
        for (i, beam) in beams.iter().enumerate().skip(1) {
            let rank = agg.returns[i] + beam.prior_score;
            if rank > best_rank {
                best_rank = rank;
                best_idx = i;
            }
        }
        let best_seq = sequences[best_idx].clone();
        let res = finalize_plan_report(
            "BeamSearch",
            best_seq.clone(),
            agg.returns[best_idx],
            agg.survivals[best_idx],
            agg.critic_stds.as_ref().map(|v| v[best_idx]),
            agg.flow_return_stds.as_ref().map(|v| v[best_idx]),
            branches_evaluated,
            imagined_steps,
            self.config,
        )?;
        Ok((res, OmniWarmStart::Beam { nominal: best_seq }))
    }
}

struct BeamCandidate {
    actions: Vec<Action>,
    ret: f64,
    prior_score: f64,
    surv: f64,
    critic_std: Option<f64>,
}

#[derive(Clone)]
struct FastBeam {
    slot: usize,
    actions: Vec<Action>,
    ret: f64,
    prior_score: f64,
    surv: f64,
    critic_std: Option<f64>,
}

#[derive(Clone)]
struct ChunkedBeam {
    state: OmniRolloutState,
    actions: Vec<Action>,
    ret: f64,
    prior_score: f64,
    surv: f64,
    critic_std: Option<f64>,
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
) -> Result<(OmniPlanReport, OmniWarmStart)> {
    let k = branch_factor(action_space, &config.planner);
    let setup = BeamSetup::new(engine, action_space, config, scorer, value_head, actor_critic);
    let in_place = setup.batch_size >= config.planner.beam_width.saturating_mul(k);
    let mut ctx = BeamCtx {
        engine,
        root_state,
        action_space,
        config,
        scorer,
        value_head,
        actor_critic,
        k,
        setup,
        rng,
        warm_start,
    };
    if in_place { ctx.plan_in_place() } else { ctx.plan_chunked() }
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
            let midpoint = midpoint_vec(*dim, low, high);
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
