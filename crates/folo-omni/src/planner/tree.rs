//! Tree-search MPC strategies (`Exhaustive` and policy-guided `BeamSearch` with on-device
//! `select_branches`) over [`BatchedOmniRolloutEngine`].

use std::cmp::Ordering;

use folo_core::rng::Rng;
use folo_core::{no_grad, with_autocast};
use folo_data::mix_seed;
use folo_data::world::{Action, ActionSpace};
use folo_world::{BatchedNoiseMode, PlannerConfig, SampleConfig};

use crate::engine::{BatchedOmniState, OmniModel, OmniRolloutState};
use crate::error::{OmniError, Result, ensure_omni};
use crate::rl::OmniPolicyDist;

use super::mixed::{extract_batched_slots_rl_features, extract_states_rl_features};
use super::sampling::{OmniWarmStart, cmp_desc_f64, finalize_plan_report, midpoint_vec};
use super::scoring::{
    BatchEvalOutput, OmniTrajectoryAccumulator, aggregate_replica_outputs, evaluate_omni_trajectories,
    evaluate_omni_trajectories_single_replica, replica_seed, should_emit_future,
};
use super::{OmniPlanReport, PlanCtx};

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
pub(super) fn plan_exhaustive<M: OmniModel>(ctx: &mut PlanCtx<'_, M>) -> Result<OmniPlanReport> {
    let ActionSpace::Discrete { names } = ctx.action_space else {
        return Err(OmniError::Invalid("Exhaustive planner requires ActionSpace::Discrete".into()));
    };
    let (num_actions, horizon) = (names.len(), ctx.config.planner.horizon);
    let total_branches = checked_pow_usize(num_actions, horizon).ok_or_else(|| {
        OmniError::Invalid(format!("Exhaustive planner: {num_actions}^{horizon} overflows usize"))
    })?;
    ensure_omni!(
        total_branches <= ctx.config.planner.max_branches,
        "Exhaustive planner: {num_actions}^{horizon} = {total_branches} exceeds max_branches ({})",
        ctx.config.planner.max_branches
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

    let eval = evaluate_omni_trajectories(ctx, &sequences, 0)?;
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
        ctx.config,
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
    fn new<M: OmniModel>(ctx: &PlanCtx<'_, M>) -> Self {
        let horizon = ctx.config.planner.horizon;
        let prior_weight = f64::from(ctx.config.policy_prior_weight);
        let need_policy_hints =
            ctx.actor_critic.is_some() && matches!(ctx.action_space, ActionSpace::Continuous { .. });
        let need_policy_prior = ctx.actor_critic.is_some() && prior_weight > 0.0;
        let emit_future = should_emit_future(
            ctx.engine,
            ctx.config,
            ctx.scorer,
            ctx.value_head,
            ctx.actor_critic,
            horizon > 1 && (need_policy_hints || need_policy_prior),
        );
        Self {
            batch_size: ctx.engine.batch_size(),
            horizon,
            repeat: ctx.config.planner.action_repeat,
            sample_cfg: *ctx.engine.sample_config(),
            prior_weight,
            discount: f64::from(ctx.config.planner.discount),
            need_policy_hints,
            need_policy_prior,
            emit_future,
        }
    }
}

struct BeamCtx<'a, 'b, M: OmniModel> {
    plan: &'a mut PlanCtx<'b, M>,
    k: usize,
    setup: BeamSetup,
    rng: &'a mut Rng,
    warm_start: Option<&'a [Action]>,
}

impl<M: OmniModel> BeamCtx<'_, '_, M> {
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
        step_actions.resize(self.setup.batch_size, pad_action);
        let mut acc =
            OmniTrajectoryAccumulator::from_initial(init_returns, init_survivals, self.plan.config)?;
        for r in 0..self.setup.repeat {
            let step = self.plan.engine.step_batch_latents_with_options(
                step_actions,
                &self.setup.sample_cfg,
                self.setup.emit_future,
            )?;
            *imagined_steps = imagined_steps.saturating_add(active_lanes);
            acc.accumulate_step(
                self.plan.engine,
                &step,
                active_lanes,
                h * self.setup.repeat + r,
                self.plan.scorer,
                self.plan.config,
                self.plan.value_head,
                self.plan.actor_critic,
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
        let dist = if let Some(ac) = self.plan.actor_critic
            && (self.setup.need_policy_hints || self.setup.need_policy_prior)
        {
            let _ng = no_grad();
            Some(with_autocast(false, || {
                let feats = make_feats(
                    self.plan.engine.omni_model(),
                    self.plan.engine.state(),
                    ac.config().feature_mode,
                )?;
                ac.forward_actor(feats.as_tensor())
            })?)
        } else {
            None
        };
        let hints = if self.setup.need_policy_hints
            && let Some(d) = dist.as_ref()
        {
            let _ng = no_grad();
            Some(d.greedy_actions(self.plan.action_space)?)
        } else {
            None
        };
        Ok((dist, hints))
    }

    fn eval_extra_replicas(
        &mut self,
        cand_seqs: &[Vec<Action>],
        rep0: BatchEvalOutput,
        imagined_steps: &mut usize,
    ) -> Result<BatchEvalOutput> {
        let replicas = self.plan.config.uncertainty_replicas.max(1);
        let mut outputs = Vec::with_capacity(replicas);
        outputs.push(rep0);
        let root_state = self.plan.root_state;
        for rep in 1..replicas {
            let mut rep_root = root_state.clone();
            rep_root.seed = replica_seed(root_state.seed, rep);
            outputs.push(evaluate_omni_trajectories_single_replica(self.plan, &rep_root, cand_seqs, 0)?);
        }
        let agg = aggregate_replica_outputs(&outputs, self.plan.config.flow_uncertainty_beta);
        *imagined_steps = imagined_steps.saturating_add(agg.imagined_steps);
        Ok(agg)
    }

    fn finish_beam<T>(
        &self,
        best: &BeamEntry<T>,
        branches_evaluated: usize,
        imagined_steps: usize,
    ) -> Result<(OmniPlanReport, OmniWarmStart)> {
        let res = finalize_plan_report(
            "BeamSearch",
            best.actions.clone(),
            best.ret,
            best.surv,
            best.critic_std,
            best.flow_std,
            branches_evaluated,
            imagined_steps,
            self.plan.config,
        )?;
        Ok((res, OmniWarmStart::Beam { nominal: best.actions.clone() }))
    }

    fn expand_beam_actions<T>(
        &mut self,
        is_first_parent: bool,
        beam: &BeamEntry<T>,
        h: usize,
        policy_hint: Option<&Action>,
    ) -> Vec<Action> {
        let nominal_hint = is_first_parent.then(|| self.warm_start.and_then(|ws| ws.get(h))).flatten();
        expand_actions(
            self.plan.action_space,
            self.k,
            self.plan.config.planner.init_std,
            nominal_hint.or(policy_hint),
            beam.actions.last(),
            self.rng,
        )
    }

    fn prior_bonus(&self, gamma_h: f64, surv: f64, lp: f64) -> f64 {
        let surv_w = if self.plan.config.planner.survival_weighting { surv } else { 1.0 };
        gamma_h * surv_w * self.setup.prior_weight * lp
    }

    fn rank_top_indices(&self, count: usize, score: impl Fn(usize) -> f64) -> Vec<usize> {
        let mut order: Vec<usize> = (0..count).collect();
        order.sort_by(|&a, &b| cmp_desc_f64(score(a), score(b)).then_with(|| a.cmp(&b)));
        order.truncate(self.plan.config.planner.beam_width);
        order
    }

    fn plan_in_place(&mut self) -> Result<(OmniPlanReport, OmniWarmStart)> {
        self.plan.engine.restore_state(self.plan.root_state)?;
        let replicas = self.plan.config.uncertainty_replicas.max(1);
        let mut beams = vec![BeamEntry::root(0usize, self.setup.horizon)];
        let (mut branches_evaluated, mut imagined_steps) = (0usize, 0usize);
        let mut gather_indices = Vec::with_capacity(self.setup.batch_size);
        let mut step_actions = Vec::with_capacity(self.setup.batch_size);

        for h in 0..self.setup.horizon {
            let num_candidates = beams.len() * self.k;
            branches_evaluated = branches_evaluated.saturating_add(num_candidates);

            let use_fast = self.plan.config.fast_future_rl_features && h > 0;
            let (parent_dist, policy_hints) = self.eval_actor_dist(|m, st, mode| {
                let parent_slots: Vec<usize> = beams.iter().map(|b| b.handle).collect();
                extract_batched_slots_rl_features(m, st, &parent_slots, use_fast, mode)
            })?;

            if h > 0 {
                gather_indices.clear();
                for beam in &beams {
                    gather_indices.extend(std::iter::repeat_n(beam.handle, self.k));
                }
                gather_indices.resize(self.setup.batch_size, beams[0].handle);
                self.plan.engine.select_branches(&gather_indices)?;
            }

            let mut cand_returns = Vec::with_capacity(num_candidates);
            let mut cand_priors = Vec::with_capacity(num_candidates);
            let mut cand_survivals = Vec::with_capacity(num_candidates);
            let mut cand_actions = Vec::with_capacity(num_candidates);
            step_actions.clear();

            for (p_idx, beam) in beams.iter().enumerate() {
                for act in
                    self.expand_beam_actions(p_idx == 0, beam, h, policy_hints.as_ref().map(|v| &v[p_idx]))
                {
                    cand_returns.push(beam.rep0_ret);
                    cand_priors.push(beam.prior_score);
                    cand_survivals.push(beam.rep0_surv);
                    cand_actions.push(act.clone());
                    step_actions.push(act);
                }
            }

            if self.setup.need_policy_prior
                && let Some(ref dist) = parent_dist
            {
                let gamma_h = self.setup.discount.powf((h * self.setup.repeat) as f64);
                for (slot, lp) in
                    evaluate_parent_child_log_probs(dist, self.k, &cand_actions, self.plan.action_space)?
                        .into_iter()
                        .enumerate()
                {
                    cand_priors[slot] += self.prior_bonus(gamma_h, cand_survivals[slot], lp);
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
            let rep0_rets = acc.returns_f64().to_vec();
            let rep0_survs = acc.survivals_f64().to_vec();
            let rep0_cstds = acc.critic_stds_f64().map(|v| v.to_vec());

            let (rank_rets, rank_survs, rank_cstds, rank_fstds) = if replicas > 1 {
                let saved_rep0 = (h + 1 < self.setup.horizon).then(|| self.plan.engine.fork_state());
                let cand_seqs: Vec<Vec<Action>> = (0..num_candidates)
                    .map(|i| push_action(&beams[i / self.k].actions, &cand_actions[i]))
                    .collect();
                let agg = self.eval_extra_replicas(
                    &cand_seqs,
                    BatchEvalOutput {
                        returns: rep0_rets.clone(),
                        survivals: rep0_survs.clone(),
                        critic_stds: rep0_cstds.clone(),
                        flow_return_stds: None,
                        imagined_steps: 0,
                    },
                    &mut imagined_steps,
                )?;
                if let Some(ref st) = saved_rep0 {
                    self.plan.engine.restore_state(st)?;
                }
                (agg.returns, agg.survivals, agg.critic_stds, agg.flow_return_stds)
            } else {
                (rep0_rets.clone(), rep0_survs.clone(), rep0_cstds.clone(), None)
            };

            let top = self.rank_top_indices(num_candidates, |i| rank_rets[i] + cand_priors[i]);
            beams = top
                .into_iter()
                .map(|cand_idx| BeamEntry {
                    handle: cand_idx,
                    actions: push_action(&beams[cand_idx / self.k].actions, &cand_actions[cand_idx]),
                    rep0_ret: rep0_rets[cand_idx],
                    rep0_surv: rep0_survs[cand_idx],
                    ret: rank_rets[cand_idx],
                    prior_score: cand_priors[cand_idx],
                    surv: rank_survs[cand_idx],
                    critic_std: rank_cstds.as_ref().map(|v| v[cand_idx]),
                    flow_std: rank_fstds.as_ref().map(|v| v[cand_idx]),
                })
                .collect();
        }

        self.finish_beam(&beams[0], branches_evaluated, imagined_steps)
    }

    fn plan_chunked(&mut self) -> Result<(OmniPlanReport, OmniWarmStart)> {
        let replicas = self.plan.config.uncertainty_replicas.max(1);
        let mut beams = vec![BeamEntry::root(self.plan.root_state.branch_state(0)?, self.setup.horizon)];
        let (mut branches_evaluated, mut imagined_steps) = (0usize, 0usize);
        let mut step_actions = Vec::with_capacity(self.setup.batch_size);

        for h in 0..self.setup.horizon {
            let mut top_beams: Vec<(usize, BeamEntry<OmniRolloutState>)> =
                Vec::with_capacity(self.plan.config.planner.beam_width + 1);
            let mut multi_rep_cands: Vec<BeamEntry<OmniRolloutState>> =
                if replicas > 1 { Vec::with_capacity(beams.len() * self.k) } else { Vec::new() };
            let mut cand_order_idx = 0usize;
            let need_child_states = h + 1 < self.setup.horizon;
            let gamma_h = self.setup.discount.powf((h * self.setup.repeat) as f64);

            let mut all_children: Vec<Vec<Action>> = Vec::with_capacity(beams.len());
            let mut all_log_ps: Option<Vec<f64>> =
                self.setup.need_policy_prior.then(|| Vec::with_capacity(beams.len() * self.k));

            for (p_chunk_idx, beam_chunk) in beams.chunks(self.setup.batch_size).enumerate() {
                let p_base = p_chunk_idx * self.setup.batch_size;
                let use_fast = self.plan.config.fast_future_rl_features && h > 0;
                let (chunk_dist, policy_hints) = self.eval_actor_dist(|m, _, mode| {
                    let parent_states: Vec<&OmniRolloutState> =
                        beam_chunk.iter().map(|b| &b.handle).collect();
                    extract_states_rl_features(m, &parent_states, use_fast, mode)
                })?;

                let mut chunk_flat_children = if self.setup.need_policy_prior {
                    Vec::with_capacity(beam_chunk.len() * self.k)
                } else {
                    Vec::new()
                };
                for (local_i, beam) in beam_chunk.iter().enumerate() {
                    let children = self.expand_beam_actions(
                        p_base + local_i == 0,
                        beam,
                        h,
                        policy_hints.as_ref().map(|v| &v[local_i]),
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
                        self.plan.action_space,
                    )?);
                }
            }

            for (p_idx, (beam, children)) in beams.iter().zip(all_children.iter()).enumerate() {
                for (chunk_idx, act_chunk) in children.chunks(self.setup.batch_size).enumerate() {
                    let chunk_len = act_chunk.len();
                    let chunk_base = chunk_idx * self.setup.batch_size;
                    let mut parent_state = beam.handle.clone();
                    if matches!(self.plan.engine.noise_mode(), BatchedNoiseMode::Independent)
                        && (p_idx > 0 || chunk_idx > 0)
                    {
                        parent_state.seed = mix_seed(&[
                            beam.handle.seed,
                            h as u64,
                            p_idx as u64,
                            chunk_idx as u64,
                            0x4245_414D,
                        ]);
                    }
                    self.plan.engine.reset_from_rollout_state(&parent_state)?;

                    step_actions.clear();
                    step_actions.extend(act_chunk.iter().cloned());
                    let acc = self.rollout_repeat(
                        &mut step_actions,
                        chunk_len,
                        h,
                        vec![beam.rep0_ret; chunk_len],
                        vec![beam.rep0_surv; chunk_len],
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
                                self.prior_bonus(
                                    gamma_h,
                                    beam.rep0_surv,
                                    v[p_idx * self.k + chunk_base + slot],
                                )
                            });
                        let rank_score = ret + prior_score;
                        let better_than = |(o_idx, o_beam): &(usize, BeamEntry<OmniRolloutState>)| {
                            cmp_desc_f64(rank_score, o_beam.ret + o_beam.prior_score)
                                .then_with(|| order_idx.cmp(o_idx))
                                == Ordering::Less
                        };
                        if replicas == 1
                            && top_beams.len() >= self.plan.config.planner.beam_width
                            && !top_beams.last().is_some_and(better_than)
                        {
                            continue;
                        }
                        let handle = if need_child_states {
                            self.plan.engine.state().branch_state(slot)?
                        } else {
                            beam.handle.clone()
                        };
                        let cand = BeamEntry {
                            handle,
                            actions: push_action(&beam.actions, &act_chunk[slot]),
                            rep0_ret: ret,
                            rep0_surv: survs[slot],
                            ret,
                            prior_score,
                            surv: survs[slot],
                            critic_std: cstds.map(|v| v[slot]),
                            flow_std: None,
                        };
                        if replicas > 1 {
                            multi_rep_cands.push(cand);
                        } else {
                            let pos = top_beams.iter().position(better_than).unwrap_or(top_beams.len());
                            top_beams.insert(pos, (order_idx, cand));
                            if top_beams.len() > self.plan.config.planner.beam_width {
                                top_beams.pop();
                            }
                        }
                    }
                }
            }
            if replicas > 1 {
                let cand_seqs: Vec<Vec<Action>> = multi_rep_cands.iter().map(|c| c.actions.clone()).collect();
                let has_critic = multi_rep_cands.iter().all(|c| c.critic_std.is_some());
                let agg = self.eval_extra_replicas(
                    &cand_seqs,
                    BatchEvalOutput {
                        returns: multi_rep_cands.iter().map(|c| c.rep0_ret).collect(),
                        survivals: multi_rep_cands.iter().map(|c| c.rep0_surv).collect(),
                        critic_stds: has_critic.then(|| {
                            multi_rep_cands.iter().map(|c| c.critic_std.expect("checked")).collect()
                        }),
                        flow_return_stds: None,
                        imagined_steps: 0,
                    },
                    &mut imagined_steps,
                )?;
                for (i, c) in multi_rep_cands.iter_mut().enumerate() {
                    c.ret = agg.returns[i];
                    c.surv = agg.survivals[i];
                    c.critic_std = agg.critic_stds.as_ref().map(|v| v[i]);
                    c.flow_std = agg.flow_return_stds.as_ref().map(|v| v[i]);
                }
                let top = self.rank_top_indices(multi_rep_cands.len(), |i| {
                    multi_rep_cands[i].ret + multi_rep_cands[i].prior_score
                });
                let mut slots: Vec<Option<BeamEntry<OmniRolloutState>>> =
                    multi_rep_cands.into_iter().map(Some).collect();
                beams = top.into_iter().map(|idx| slots[idx].take().expect("unique")).collect();
            } else {
                beams = top_beams.into_iter().map(|(_, b)| b).collect();
            }
        }

        self.finish_beam(&beams[0], branches_evaluated, imagined_steps)
    }
}

#[derive(Clone)]
struct BeamEntry<T> {
    handle: T,
    actions: Vec<Action>,
    rep0_ret: f64,
    rep0_surv: f64,
    ret: f64,
    prior_score: f64,
    surv: f64,
    critic_std: Option<f64>,
    flow_std: Option<f64>,
}

impl<T> BeamEntry<T> {
    fn root(handle: T, horizon: usize) -> Self {
        Self {
            handle,
            actions: Vec::with_capacity(horizon),
            rep0_ret: 0.0,
            rep0_surv: 1.0,
            ret: 0.0,
            prior_score: 0.0,
            surv: 1.0,
            critic_std: None,
            flow_std: None,
        }
    }
}

/// Batched Beam Search using on-device [`BatchedOmniRolloutEngine::select_branches`] pruning
/// whenever `engine.batch_size() >= beam_width * branch_factor`, with chunked fallback otherwise.
pub(super) fn plan_beam<M: OmniModel>(
    plan: &mut PlanCtx<'_, M>,
    rng: &mut Rng,
    warm_start: Option<&[Action]>,
) -> Result<(OmniPlanReport, OmniWarmStart)> {
    let k = branch_factor(plan.action_space, &plan.config.planner);
    let setup = BeamSetup::new(plan);
    let in_place = setup.batch_size >= plan.config.planner.beam_width.saturating_mul(k);
    let mut ctx = BeamCtx { plan, k, setup, rng, warm_start };
    if in_place { ctx.plan_in_place() } else { ctx.plan_chunked() }
}

fn push_action(prefix: &[Action], act: &Action) -> Vec<Action> {
    let mut seq = Vec::with_capacity(prefix.len() + 1);
    seq.extend_from_slice(prefix);
    seq.push(act.clone());
    seq
}

fn evaluate_parent_child_log_probs(
    parent_dist: &OmniPolicyDist,
    k: usize,
    actions: &[Action],
    action_space: &ActionSpace,
) -> Result<Vec<f64>> {
    let _ng = no_grad();
    let lp = parent_dist.repeat_interleave(k)?.log_prob_actions(actions, action_space)?;
    Ok(crate::engine::to_cpu_f32_vec(&lp)?.into_iter().map(f64::from).collect())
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
