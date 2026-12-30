//! Unified single-batch mixed Policy + Exploratory rollout evaluation
//! ([`evaluate_mixed_omni_trajectories`]), root-state `B = 1` [`RootPolicyCache`], and fast
//! [`FuturePyramid`] RL feature extraction helpers for [`super::OmniPlanner`].

use folo_core::rng::Rng;
use folo_core::{Tensor, no_grad, with_autocast};
use folo_data::mix_seed;
use folo_data::world::{Action, ActionSpace};
use folo_world::BatchedNoiseMode;

use crate::engine::helpers::perception_weights_sig;
use crate::engine::{
    BatchedOmniRolloutEngine, BatchedOmniState, ImaginationPrior, OmniModel, OmniRolloutState,
    map_future_pyramid,
};
use crate::error::{OmniError, Result, ensure_omni};
use crate::model::{FoloOmniModel, FuturePyramid};
use crate::rl::features::{extract_rl_features_for_batched_slots, extract_rl_features_from_states};
use crate::rl::{
    OmniActorCritic, OmniPolicyDist, OmniRlFeatureMode, OmniRlFeatures,
    extract_rl_features_from_batched_state_mode, extract_rl_features_from_future_mode,
};

use super::deferred::download_many_to_host;
use super::scoring::{
    BatchEvalOutput, OmniTrajectoryAccumulator, PolicyRolloutOutput, RolloutScores,
    evaluate_omni_trajectories, should_emit_future,
};
use super::{OmniPlannerConfig, PlanCtx};

/// Move a small [`OmniPolicyDist`] to CPU in at most ONE `folo_gpu::download_many` submission so
/// greedy + stochastic action sampling runs on host with zero extra GPU syncs.
fn policy_dist_to_cpu(dist: &OmniPolicyDist) -> Result<OmniPolicyDist> {
    match dist {
        OmniPolicyDist::Discrete { logits, unimix } => {
            let logits = download_many_to_host(&[logits])?.pop().expect("logits");
            Ok(OmniPolicyDist::Discrete { logits, unimix: *unimix })
        }
        OmniPolicyDist::Continuous { mean, log_std, log_std_min, log_std_max } => {
            let mut host = download_many_to_host(&[mean, log_std])?;
            let log_std = host.pop().expect("log_std");
            let mean = host.pop().expect("mean");
            Ok(OmniPolicyDist::Continuous {
                mean,
                log_std,
                log_std_min: *log_std_min,
                log_std_max: *log_std_max,
            })
        }
    }
}

/// Root-state (`h = 0`, `B = 1`) Actor policy distribution cached on CPU once per `plan_cem` /
/// `plan_mppi` call so all chunks and all CEM/MPPI iterations reuse the exact same root features
/// and Actor forward pass with zero redundant perception or GPU syncs.
pub(crate) struct RootPolicyCache {
    dist_cpu: OmniPolicyDist,
    greedy_action: Action,
}

impl RootPolicyCache {
    pub(crate) fn build<M: OmniModel>(
        engine: &BatchedOmniRolloutEngine<M>,
        root_state: &BatchedOmniState,
        action_space: &ActionSpace,
        actor_critic: &OmniActorCritic,
    ) -> Result<Self> {
        let _ng = no_grad();
        let dist_dev = with_autocast(false, || {
            let feats = extract_rl_features_from_batched_state_mode(
                engine.omni_model(),
                root_state,
                Some(1),
                actor_critic.config().feature_mode,
            )?;
            actor_critic.forward_actor(feats.as_tensor())
        })?;
        let dist_cpu = policy_dist_to_cpu(&dist_dev)?;
        let greedy_action = dist_cpu.greedy_actions(action_space)?.pop().ok_or_else(|| {
            OmniError::Invalid("RootPolicyCache::build: greedy_actions returned empty".into())
        })?;
        Ok(Self { dist_cpu, greedy_action })
    }

    pub(crate) fn choose_actions(
        &self,
        count: usize,
        include_greedy: bool,
        action_space: &ActionSpace,
        rng: &mut Rng,
    ) -> Result<Vec<Action>> {
        if count == 0 {
            return Ok(Vec::new());
        }
        if include_greedy && count == 1 {
            return Ok(vec![self.greedy_action.clone()]);
        }
        let sample_n = if include_greedy { count - 1 } else { count };
        let sampled = self.dist_cpu.repeat_interleave(sample_n)?.sample_actions(action_space, rng)?;
        if include_greedy {
            let mut out = Vec::with_capacity(count);
            out.push(self.greedy_action.clone());
            out.extend(sampled);
            Ok(out)
        } else {
            Ok(sampled)
        }
    }
}

fn sample_policy_chunk(
    dist: &OmniPolicyDist,
    include_greedy: bool,
    action_space: &ActionSpace,
    rng: &mut Rng,
) -> Result<Vec<Action>> {
    let dist_cpu = policy_dist_to_cpu(dist)?;
    let n = dist_cpu.batch_size();
    if include_greedy && n == 1 {
        dist_cpu.greedy_actions(action_space)
    } else if include_greedy {
        let mut sampled = dist_cpu.sample_actions(action_space, rng)?;
        let greedy = dist_cpu.greedy_actions(action_space)?;
        sampled[0] = greedy[0].clone();
        Ok(sampled)
    } else {
        dist_cpu.sample_actions(action_space, rng)
    }
}

fn validated_batched_future<'a>(
    omni: &FoloOmniModel,
    state: &'a BatchedOmniState,
    step_future: Option<&'a FuturePyramid>,
) -> Option<&'a FuturePyramid> {
    let fp = step_future.or(state.last_future.as_ref())?;
    let tag = state.last_future_tag?;
    if !tag.matches_tensors_and_weights(&state.context, fp, omni) {
        return None;
    }
    Some(fp)
}

fn validated_batched_prev_n3<'a>(
    omni: &FoloOmniModel,
    state: &'a BatchedOmniState,
    fp: &FuturePyramid,
) -> Option<&'a Tensor> {
    if omni.config().context_len < 2 {
        return None;
    }
    if let (Some(p), Some(tag)) = (&state.prev_n3, state.prev_n3_tag)
        && tag.context_id == state.context.id()
        && tag.context_version == state.context.storage_version()
        && tag.weights_sig == perception_weights_sig(omni)
        && p.device() == fp.f3.device()
        && p.dims() == fp.f3.dims()
    {
        return Some(p);
    }
    if let (Some(pf3), Some(tag)) = (&state.prev_future_f3, state.prev_future_f3_tag)
        && tag.matches_tensors_and_weights(&state.context, pf3, omni)
        && pf3.device() == fp.f3.device()
        && pf3.dims() == fp.f3.dims()
    {
        return Some(pf3);
    }
    None
}

fn validated_batched_future_and_prev<'a>(
    omni: &FoloOmniModel,
    state: &'a BatchedOmniState,
    step_future: Option<&'a FuturePyramid>,
) -> Option<(&'a FuturePyramid, Option<&'a Tensor>, usize)> {
    let fp = validated_batched_future(omni, state, step_future)?;
    let b = fp.f3.dims().first().copied().unwrap_or(0);
    if fp.f4.dims().first().copied() != Some(b) || fp.f5.dims().first().copied() != Some(b) {
        return None;
    }
    let valid_prev = validated_batched_prev_n3(omni, state, fp);
    if omni.config().context_len >= 2 && valid_prev.is_none() {
        return None;
    }
    Some((fp, valid_prev, b))
}

/// Extract `[active, feature_dim]` RL features for the leading `active` slots of `state`,
/// using [`extract_rl_features_from_future_mode`] directly from authenticated `step_future` /
/// `state.last_future` when `fast_future` is enabled (skipping `OmniPerceptionEncoder + OmniNeck`),
/// and falling back cleanly to [`extract_rl_features_from_batched_state_mode`] otherwise.
pub(crate) fn extract_batched_rl_features(
    omni: &FoloOmniModel,
    state: &BatchedOmniState,
    step_future: Option<&FuturePyramid>,
    active: usize,
    fast_future: bool,
    mode: OmniRlFeatureMode,
) -> Result<OmniRlFeatures> {
    if fast_future
        && let Some((fp, valid_prev, b)) = validated_batched_future_and_prev(omni, state, step_future)
        && active > 0
        && active <= b
    {
        let slice = |t: &Tensor| if active == b { Ok(t.clone()) } else { Ok(t.narrow(0, 0, active)?) };
        let fp_in = if active == b { fp.clone() } else { map_future_pyramid(fp, slice)? };
        let mem_in = state.memory.as_ref().map(slice).transpose()?;
        let prev_in = valid_prev.map(slice).transpose()?;
        return extract_rl_features_from_future_mode(omni, &fp_in, prev_in.as_ref(), mem_in.as_ref(), mode);
    }
    extract_rl_features_from_batched_state_mode(omni, state, Some(active), mode)
}

/// Extract `[slots.len(), feature_dim]` RL features for arbitrary parent `slots` in `state`
/// (used by in-place `BeamSearch`), reusing authenticated `state.last_future` directly when
/// `fast_future` is enabled and available.
pub(crate) fn extract_batched_slots_rl_features(
    omni: &FoloOmniModel,
    state: &BatchedOmniState,
    slots: &[usize],
    fast_future: bool,
    mode: OmniRlFeatureMode,
) -> Result<OmniRlFeatures> {
    ensure_omni!(!slots.is_empty(), "extract_batched_slots_rl_features: slots cannot be empty");
    if slots.iter().enumerate().all(|(i, &s)| s == i) {
        return extract_batched_rl_features(omni, state, None, slots.len(), fast_future, mode);
    }
    if fast_future
        && let Some((fp, valid_prev, b)) = validated_batched_future_and_prev(omni, state, None)
        && slots.iter().all(|&s| s < b)
    {
        let ids: Vec<u32> = slots.iter().map(|&s| s as u32).collect();
        let dev = fp.f3.device();
        let mut idx = Tensor::from_vec(ids, [slots.len()])?;
        if !dev.is_cpu() {
            idx = idx.to_device(dev)?;
        }
        let fp_sel = map_future_pyramid(fp, |t| Ok(t.index_select(0, &idx)?))?;
        let mem_sel = state.memory.as_ref().map(|m| m.index_select(0, &idx)).transpose()?;
        let prev_sel = valid_prev.map(|p| p.index_select(0, &idx)).transpose()?;
        return extract_rl_features_from_future_mode(
            omni,
            &fp_sel,
            prev_sel.as_ref(),
            mem_sel.as_ref(),
            mode,
        );
    }
    extract_rl_features_for_batched_slots(omni, state, slots, mode)
}

/// Extract `[states.len(), feature_dim]` RL features across a slice of single-stream
/// [`OmniRolloutState`]s (used by chunked `BeamSearch`), reusing `state.last_future` directly when
/// `fast_future` is enabled and present on every state.
pub(crate) fn extract_states_rl_features(
    omni: &FoloOmniModel,
    states: &[&OmniRolloutState],
    fast_future: bool,
    mode: OmniRlFeatureMode,
) -> Result<OmniRlFeatures> {
    if fast_future && !states.is_empty() && states.iter().all(|s| s.last_future.is_some()) {
        let need_prev = omni.config().context_len >= 2;
        let all_prev_ok = !need_prev
            || states.iter().all(|s| {
                let fp = s.last_future.as_ref().expect("checked");
                s.prev_n3.as_ref().is_some_and(|p| p.dims() == fp.f3.dims() && p.device() == fp.f3.device())
            });
        if all_prev_ok {
            if states.len() == 1 {
                let st = states[0];
                let fp = st.last_future.as_ref().expect("checked");
                let prev = need_prev.then_some(st.prev_n3.as_ref()).flatten();
                return extract_rl_features_from_future_mode(omni, fp, prev, st.memory.as_ref(), mode);
            }
            let cat_opt = |ts: Vec<Tensor>| (!ts.is_empty()).then(|| Tensor::cat(&ts, 0)).transpose();
            let fps: Vec<&FuturePyramid> =
                states.iter().map(|s| s.last_future.as_ref().expect("checked")).collect();
            let fp_batch = FuturePyramid {
                f3: Tensor::cat(&fps.iter().map(|fp| fp.f3.clone()).collect::<Vec<_>>(), 0)?,
                f4: Tensor::cat(&fps.iter().map(|fp| fp.f4.clone()).collect::<Vec<_>>(), 0)?,
                f5: Tensor::cat(&fps.iter().map(|fp| fp.f5.clone()).collect::<Vec<_>>(), 0)?,
            };
            let mem_batch = cat_opt(states.iter().filter_map(|s| s.memory.clone()).collect())?;
            let prev_batch = if need_prev {
                cat_opt(states.iter().filter_map(|s| s.prev_n3.clone()).collect())?
            } else {
                None
            };
            return extract_rl_features_from_future_mode(
                omni,
                &fp_batch,
                prev_batch.as_ref(),
                mem_batch.as_ref(),
                mode,
            );
        }
    }
    extract_rl_features_from_states(omni, states, mode)
}

/// Actions of the leading `chunk_n_pol` policy branches at step `h`. With `share`, also return the encoding
/// they came from if the dynamics step that follows can use it.
#[allow(clippy::too_many_arguments)]
fn choose_policy_step_actions<M: OmniModel>(
    engine: &BatchedOmniRolloutEngine<M>,
    ac: &OmniActorCritic,
    root_cache: Option<&RootPolicyCache>,
    action_space: &ActionSpace,
    config: &OmniPlannerConfig,
    h: usize,
    chunk_n_pol: usize,
    include_greedy: bool,
    share: bool,
    rng: &mut Rng,
) -> Result<(Vec<Action>, Option<ImaginationPrior>)> {
    if h == 0
        && let Some(rc) = root_cache
    {
        return Ok((rc.choose_actions(chunk_n_pol, include_greedy, action_space, rng)?, None));
    }
    let fast_future = config.fast_future_rl_features && h > 0;
    let _ng = no_grad();
    let (dist, prior) = with_autocast(false, || -> Result<_> {
        if share
            && !fast_future
            && let Some((feats, prior)) = engine.prepare_imagination(ac.config().feature_mode)?
        {
            let feats = feats.tensor.narrow(0, 0, chunk_n_pol)?.contiguous()?;
            return Ok((ac.forward_actor(&feats)?, Some(prior)));
        }
        let feats = extract_batched_rl_features(
            engine.omni_model(),
            engine.state(),
            None,
            chunk_n_pol,
            fast_future,
            ac.config().feature_mode,
        )?;
        Ok((ac.forward_actor(feats.as_tensor())?, None))
    })?;
    Ok((sample_policy_chunk(&dist, include_greedy, action_space, rng)?, prior))
}

fn policy_rollout_from_eval(
    sequences: Vec<Vec<Action>>,
    eval: BatchEvalOutput,
    extra_imagined: usize,
) -> PolicyRolloutOutput {
    PolicyRolloutOutput {
        sequences,
        returns: eval.returns,
        survivals: eval.survivals,
        critic_stds: eval.critic_stds,
        flow_return_stds: eval.flow_return_stds,
        imagined_steps: eval.imagined_steps.saturating_add(extra_imagined),
    }
}

/// Unified single-batch mixed rollout evaluator packing `n_policy` closed-loop Actor policy
/// branches AND `exp_sequences` exploratory action sequences into the SAME `engine.batch_size()`
/// GPU rollout chunk(s).
///
/// - When `n_policy + exp_sequences.len() <= engine.batch_size()` (the common `CEM`/`MPPI` case), policy
///   and exploration branches share one dynamics rollout.
/// - Root RL features are evaluated once at `B = 1` via `root_cache`. Later policy features come from
///   `state.last_future` with `config.fast_future_rl_features`. Otherwise the whole batch is encoded once
///   for both the policy and the next dynamics step if [`BatchedOmniRolloutEngine::prepare_imagination`]
///   allows it, and only the `chunk_n_pol` policy slots are encoded again if not.
/// - Each policy step waits for its sampled actions. Scores of all chunks wait in [`RolloutScores`].
/// - Output ordering preserves `[policy_0 (greedy), policy_1..n_policy, exp_0..n_exp]`.
pub(super) fn evaluate_mixed_omni_trajectories<M: OmniModel>(
    ctx: &mut PlanCtx<'_, M>,
    root_cache: Option<&RootPolicyCache>,
    n_policy: usize,
    exp_sequences: Vec<Vec<Action>>,
    rng: &mut Rng,
    iter_tag: u64,
) -> Result<PolicyRolloutOutput> {
    let effective_n_pol = if ctx.actor_critic.is_some() { n_policy } else { 0 };
    let n_exp = exp_sequences.len();
    let total = effective_n_pol + n_exp;
    if total == 0 {
        return Ok(PolicyRolloutOutput {
            sequences: Vec::new(),
            returns: Vec::new(),
            survivals: Vec::new(),
            critic_stds: None,
            flow_return_stds: None,
            imagined_steps: 0,
        });
    }
    let Some(ac) = ctx.actor_critic.filter(|_| effective_n_pol > 0) else {
        let eval = evaluate_omni_trajectories(ctx, &exp_sequences, iter_tag)?;
        return Ok(policy_rollout_from_eval(exp_sequences, eval, 0));
    };

    let (root_state, action_space, config, scorer, value_head) =
        (ctx.root_state, ctx.action_space, ctx.config, ctx.scorer, ctx.value_head);
    let batch_size = ctx.engine.batch_size();
    let horizon = config.planner.horizon;
    let repeat = config.planner.action_repeat;
    let sample_cfg = *ctx.engine.sample_config();
    let emit_future = should_emit_future(ctx.engine, config, scorer, value_head, Some(ac), horizon > 1);

    let mut sequences = Vec::with_capacity(total);
    let mut imagined_steps = 0usize;
    let mut step_actions: Vec<Action> = Vec::with_capacity(batch_size);

    let replicas = config.uncertainty_replicas.max(1);
    if replicas > 1 {
        ensure_omni!(
            matches!(ctx.engine.noise_mode(), BatchedNoiseMode::Shared),
            "OmniPlanner: uncertainty_replicas ({replicas}) > 1 requires BatchedNoiseMode::Shared for Common Random Numbers within each replica"
        );
        // Generate policy-proposed sequences on a dedicated proposal noise seed first, then score
        // ALL fixed sequences (policy-proposed and exploration) on `replicas` independent shared
        // scoring replicas so adaptive policy proposals never inflate replica-0 returns.
        let mut pol_sequences: Vec<Vec<Action>> = Vec::with_capacity(effective_n_pol);
        let mut proposal_imagined = 0usize;
        let mut pol_offset = 0usize;
        while pol_offset < effective_n_pol {
            let chunk_n_pol = (effective_n_pol - pol_offset).min(batch_size);
            let include_greedy = pol_offset == 0;
            let mut prop_root = root_state.clone();
            prop_root.seed = mix_seed(&[root_state.seed, iter_tag, pol_offset as u64, 0x504F_4C50]);
            ctx.engine.restore_state(&prop_root)?;

            let mut pol_seqs: Vec<Vec<Action>> =
                (0..chunk_n_pol).map(|_| Vec::with_capacity(horizon)).collect();
            for h in 0..horizon {
                step_actions.clear();
                let (actions, mut prior) = choose_policy_step_actions(
                    ctx.engine,
                    ac,
                    root_cache,
                    action_space,
                    config,
                    h,
                    chunk_n_pol,
                    include_greedy,
                    h + 1 < horizon,
                    rng,
                )?;
                for (slot, act) in actions.into_iter().enumerate() {
                    pol_seqs[slot].push(act.clone());
                    step_actions.push(act);
                }
                if h + 1 < horizon {
                    let pad_action = step_actions[0].clone();
                    step_actions.resize(batch_size, pad_action);
                    for _ in 0..repeat {
                        ctx.engine.step_imagination(&step_actions, &sample_cfg, emit_future, prior.take())?;
                        proposal_imagined = proposal_imagined.saturating_add(chunk_n_pol);
                    }
                }
            }
            pol_sequences.extend(pol_seqs);
            pol_offset += chunk_n_pol;
        }
        sequences.extend(pol_sequences);
        sequences.extend(exp_sequences.iter().cloned());

        let agg = evaluate_omni_trajectories(ctx, &sequences, iter_tag)?;
        return Ok(policy_rollout_from_eval(sequences, agg, proposal_imagined));
    }

    // Only the policy's own actions are needed before the horizon ends. Every score waits for one download.
    let mut scores = RolloutScores::new(ctx);
    let engine = &mut *ctx.engine;

    let mut offset = 0usize;
    let mut chunk_idx = 0usize;
    while offset < total {
        let chunk_len = (total - offset).min(batch_size);
        let pol_start = offset.min(effective_n_pol);
        let pol_end = (offset + chunk_len).min(effective_n_pol);
        let chunk_n_pol = pol_end - pol_start;
        let exp_start = offset.saturating_sub(effective_n_pol);
        let chunk_n_exp = chunk_len - chunk_n_pol;
        let exp_slice = &exp_sequences[exp_start..exp_start + chunk_n_exp];
        let include_greedy = pol_start == 0;

        let mut chunk_root = root_state.clone();
        if matches!(engine.noise_mode(), BatchedNoiseMode::Independent) && (chunk_idx > 0 || iter_tag > 0) {
            chunk_root.seed = mix_seed(&[root_state.seed, iter_tag, chunk_idx as u64, 0x4D50_4349]);
        }
        engine.restore_state(&chunk_root)?;

        let mut pol_seqs: Vec<Vec<Action>> = (0..chunk_n_pol).map(|_| Vec::with_capacity(horizon)).collect();
        scores.begin_chunk(OmniTrajectoryAccumulator::new(chunk_len, config)?);

        for h in 0..horizon {
            step_actions.clear();
            let mut prior = None;
            if chunk_n_pol > 0 {
                let choice = choose_policy_step_actions(
                    engine,
                    ac,
                    root_cache,
                    action_space,
                    config,
                    h,
                    chunk_n_pol,
                    include_greedy,
                    true,
                    rng,
                );
                let actions;
                (actions, prior) = scores.settle(choice)?;
                for (slot, act) in actions.into_iter().enumerate() {
                    pol_seqs[slot].push(act.clone());
                    step_actions.push(act);
                }
            }
            for seq in exp_slice {
                step_actions.push(seq[h].clone());
            }
            let pad_action = step_actions[0].clone();
            step_actions.resize(batch_size, pad_action);

            for r in 0..repeat {
                scores.step(engine, &step_actions, emit_future, prior.take(), h * repeat + r)?;
                imagined_steps = imagined_steps.saturating_add(chunk_len);
            }
        }

        sequences.extend(pol_seqs);
        sequences.extend(exp_slice.iter().cloned());
        offset += chunk_len;
        chunk_idx += 1;
    }

    let eval = OmniTrajectoryAccumulator::finish_all(scores.finish()?, imagined_steps)?;
    Ok(policy_rollout_from_eval(sequences, eval, 0))
}

#[cfg(test)]
mod tests {
    use folo_api::OmniPlanObjective;
    use folo_core::rng::Rng;
    use folo_core::{Tensor, no_grad};
    use folo_data::world::{Action, ActionSpace};
    use folo_nn::Module;
    use folo_world::{OdeSolver, PlannerConfig, SampleConfig};

    use super::{extract_batched_rl_features, extract_batched_slots_rl_features, extract_states_rl_features};
    use crate::engine::{BatchedOmniRolloutEngine, BatchedPriorMode, map_future_pyramid};
    use crate::model::FoloOmniModel;
    use crate::planner::{OmniPlannerConfig, plan_with_borrowed_engine};
    use crate::rl::features::{extract_rl_features_for_batched_slots, extract_rl_features_from_states};
    use crate::rl::{
        OmniActorCritic, OmniActorCriticConfig, OmniRlFeatureMode,
        extract_rl_features_from_batched_state_mode, extract_rl_features_from_future_mode,
    };
    use crate::test_util::{make_img, max_diff, perturb_zero_inits, tiny_disc_cfg};

    fn make_model(object_prior: bool, seed: u64) -> FoloOmniModel {
        let mut rng = Rng::seed(seed);
        let cfg =
            tiny_disc_cfg(3).with_memory_channels(8).with_reward_done(true).with_object_prior(object_prior);
        let m = FoloOmniModel::new(cfg, &mut rng).unwrap();
        perturb_zero_inits(&m, 0.15, false, &mut rng);
        m.eval();
        m
    }

    #[test]
    fn policy_guided_search_shares_perception_with_the_dynamics() {
        let hits = |object_prior: bool, fast: bool, replicas: usize| {
            let model = make_model(object_prior, 9040);
            let ac = OmniActorCriticConfig::for_model(model.config()).with_hidden_dim(16).with_num_layers(1);
            let ac = OmniActorCritic::new(ac, &mut Rng::seed(3)).unwrap();
            let sample = SampleConfig::new(OdeSolver::Euler, 1);
            let mut eng = BatchedOmniRolloutEngine::new(model, sample, 4, 5).unwrap();
            let space = ActionSpace::Discrete { names: ["a", "b", "c", "d"].map(String::from).to_vec() };
            let objectives = vec![OmniPlanObjective::NeuralReward { weight: 1.0 }];
            // Two chunks of three steps. Only the first has policy branches.
            let cfg = OmniPlannerConfig::new(PlannerConfig::cem(3, 8, 2, 1), objectives)
                .with_policy_prior_fraction(0.25)
                .with_fast_future_rl_features(fast)
                .with_uncertainty_replicas(replicas);
            plan_with_borrowed_engine(&mut eng, &[make_img(1), make_img(2)], &[], &space, &cfg, Some(&ac), 0)
                .unwrap();
            eng.shared_perception_hits
        };
        // The root's features are cached, so steps two and three share. Replicas propose actions on one
        // extra rollout, whose last action needs no step.
        assert_eq!(hits(true, false, 1), 2);
        assert_eq!(hits(true, false, 2), 1);
        assert_eq!(hits(true, true, 1), 0);
        assert_eq!(hits(false, false, 1), 0);
    }

    #[test]
    fn fast_future_rl_features_fallback_prev_future_f3_and_tag_auth() {
        let scfg = SampleConfig::new(OdeSolver::Euler, 1).with_deterministic_init(true);
        let frames = [make_img(4), make_img(17)];
        let acts = [0, 1, 2, 3].map(Action::Discrete);
        let close = |a: &Tensor, b: &Tensor| assert!(max_diff(a, b) < 1e-6);
        for mode in [OmniRlFeatureMode::LegacyPool, OmniRlFeatureMode::GeoSpatial] {
            let mut e_np = BatchedOmniRolloutEngine::new(make_model(false, 9031), scfg, 4, 5).unwrap();
            e_np.reset_broadcast(&frames, &[], Some(5)).unwrap();
            let s0 = e_np.step_batch_latents(&acts).unwrap();
            let _ng = no_grad();
            let (m, st) = (e_np.omni_model(), e_np.state());
            close(
                extract_batched_rl_features(m, st, s0.future_pyramid.as_ref(), 3, true, mode)
                    .unwrap()
                    .as_tensor(),
                extract_rl_features_from_batched_state_mode(m, st, Some(3), mode).unwrap().as_tensor(),
            );
            close(
                extract_batched_slots_rl_features(m, st, &[3, 1], true, mode).unwrap().as_tensor(),
                extract_rl_features_for_batched_slots(m, st, &[3, 1], mode).unwrap().as_tensor(),
            );
            let bs = [0, 2, 3].map(|i| st.branch_state(i).unwrap());
            let refs: Vec<_> = bs.iter().collect();
            close(
                extract_states_rl_features(m, &refs, true, mode).unwrap().as_tensor(),
                extract_rl_features_from_states(m, &refs, mode).unwrap().as_tensor(),
            );

            let mut e_fp = BatchedOmniRolloutEngine::new(make_model(true, 9032), scfg, 4, 7)
                .unwrap()
                .with_prior_mode(BatchedPriorMode::FuturePyramidReuse);
            e_fp.reset_broadcast(&frames, &[], Some(7)).unwrap();
            let _ = e_fp.step_batch_latents(&acts).unwrap();
            let bs2 = [0, 1, 3].map(|i| e_fp.state().branch_state(i).unwrap());
            let refs2: Vec<_> = bs2.iter().collect();
            assert_eq!(
                extract_states_rl_features(e_fp.omni_model(), &refs2, true, mode).unwrap().batch_size(),
                3
            );
            let st1 = e_fp.step_batch_latents(&acts).unwrap();
            let (m, st) = (e_fp.omni_model(), e_fp.state());
            let (fp, pf3, mem) = (
                st1.future_pyramid.as_ref().unwrap(),
                st.prev_future_f3.as_ref().unwrap(),
                st.memory.as_ref().unwrap(),
            );
            let ref_from_future = |sel: &dyn Fn(&Tensor) -> Tensor| {
                let fp_sel = map_future_pyramid(fp, |t| Ok(sel(t))).unwrap();
                extract_rl_features_from_future_mode(m, &fp_sel, Some(&sel(pf3)), Some(&sel(mem)), mode)
                    .unwrap()
            };
            let act_fast = extract_batched_rl_features(m, st, Some(fp), 2, true, mode).unwrap();
            close(act_fast.as_tensor(), ref_from_future(&|t| t.narrow(0, 0, 2).unwrap()).as_tensor());
            let idx = Tensor::from_slice(&[3u32, 1], [2]).unwrap();
            close(
                extract_batched_slots_rl_features(m, st, &[3, 1], true, mode).unwrap().as_tensor(),
                ref_from_future(&|t| t.index_select(0, &idx).unwrap()).as_tensor(),
            );

            let ex2 = extract_rl_features_from_batched_state_mode(m, st, Some(2), mode).unwrap();
            assert!(max_diff(act_fast.as_tensor(), ex2.as_tensor()) > 1e-5);
            fp.f4.copy_from(&Tensor::zeros_like(&fp.f4).unwrap()).unwrap();
            close(
                extract_batched_rl_features(m, st, None, 2, true, mode).unwrap().as_tensor(),
                ex2.as_tensor(),
            );
        }
    }
}
