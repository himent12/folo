//! Unified single-batch mixed Policy + Exploratory rollout evaluation
//! ([`evaluate_mixed_omni_trajectories`]), root-state `B = 1` [`RootPolicyCache`], and fast
//! [`FuturePyramid`] RL feature extraction helpers for [`super::OmniPlanner`].

use folo_core::rng::Rng;
use folo_core::{Device, Tensor, no_grad, with_autocast};
use folo_data::mix_seed;
use folo_data::world::{Action, ActionSpace};
use folo_world::{BatchedNoiseMode, WorldValueHead};

use crate::engine::helpers::perception_weights_sig;
use crate::engine::{BatchedOmniRolloutEngine, BatchedOmniState, OmniModel, OmniRolloutState};
use crate::error::{OmniError, Result};
use crate::model::{FoloOmniModel, FuturePyramid};
use crate::rl::features::{extract_rl_features_for_batched_slots, extract_rl_features_from_states};
use crate::rl::{
    OmniActorCritic, OmniPolicyDist, OmniRlFeatureMode, OmniRlFeatures,
    extract_rl_features_from_batched_state_mode, extract_rl_features_from_future_mode,
};

use super::OmniPlannerConfig;
use super::objectives::ObjectAwareBranchScorer;
use super::scoring::{
    OmniTrajectoryAccumulator, PolicyRolloutOutput, evaluate_omni_trajectories, should_emit_future,
};

/// Move a small [`OmniPolicyDist`] to CPU in at most ONE `folo_gpu::download_many` submission so
/// greedy + stochastic action sampling runs on host with zero extra GPU syncs.
fn policy_dist_to_cpu(dist: &OmniPolicyDist) -> Result<OmniPolicyDist> {
    match dist {
        OmniPolicyDist::Discrete { logits, unimix } => Ok(OmniPolicyDist::Discrete {
            logits: if logits.device().is_cpu() { logits.clone() } else { logits.to_device(Device::Cpu)? },
            unimix: *unimix,
        }),
        OmniPolicyDist::Continuous { mean, log_std, log_std_min, log_std_max } => {
            let dev = mean.device();
            if dev.is_cpu() {
                return Ok(dist.clone());
            }
            let (mean_cpu, log_std_cpu) = if let Some(ctx) = folo_gpu::context_for(dev) {
                let mut host = folo_gpu::download_many(&ctx, &[mean, log_std])?;
                let ls = host.pop().expect("log_std");
                let mn = host.pop().expect("mean");
                (mn, ls)
            } else {
                (mean.to_device(Device::Cpu)?, log_std.to_device(Device::Cpu)?)
            };
            Ok(OmniPolicyDist::Continuous {
                mean: mean_cpu,
                log_std: log_std_cpu,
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
    if fast_future && let Some(fp) = validated_batched_future(omni, state, step_future) {
        let b = fp.f3.dims().first().copied().unwrap_or(0);
        if active > 0
            && active <= b
            && fp.f4.dims().first().copied() == Some(b)
            && fp.f5.dims().first().copied() == Some(b)
        {
            let valid_prev = validated_batched_prev_n3(omni, state, fp);
            let prev_ok = omni.config().context_len < 2 || valid_prev.is_some();
            if prev_ok {
                let fp_in = if active == b {
                    fp.clone()
                } else {
                    FuturePyramid {
                        f3: fp.f3.narrow(0, 0, active)?,
                        f4: fp.f4.narrow(0, 0, active)?,
                        f5: fp.f5.narrow(0, 0, active)?,
                    }
                };
                let mem_in = match &state.memory {
                    Some(m) if active == b => Some(m.clone()),
                    Some(m) => Some(m.narrow(0, 0, active)?),
                    None => None,
                };
                let prev_in = valid_prev
                    .map(|p| if active == b { Ok(p.clone()) } else { p.narrow(0, 0, active) })
                    .transpose()?;
                return extract_rl_features_from_future_mode(
                    omni,
                    &fp_in,
                    prev_in.as_ref(),
                    mem_in.as_ref(),
                    mode,
                );
            }
        }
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
    if slots.is_empty() {
        return Err(OmniError::Invalid("extract_batched_slots_rl_features: slots cannot be empty".into()));
    }
    if slots.iter().enumerate().all(|(i, &s)| s == i) {
        return extract_batched_rl_features(omni, state, None, slots.len(), fast_future, mode);
    }
    if fast_future && let Some(fp) = validated_batched_future(omni, state, None) {
        let b = fp.f3.dims().first().copied().unwrap_or(0);
        let valid_prev = validated_batched_prev_n3(omni, state, fp);
        let prev_ok = omni.config().context_len < 2 || valid_prev.is_some();
        if prev_ok
            && fp.f4.dims().first().copied() == Some(b)
            && fp.f5.dims().first().copied() == Some(b)
            && slots.iter().all(|&s| s < b)
        {
            let ids: Vec<u32> = slots.iter().map(|&s| s as u32).collect();
            let dev = fp.f3.device();
            let mut idx = Tensor::from_vec(ids, [slots.len()])?;
            if !dev.is_cpu() {
                idx = idx.to_device(dev)?;
            }
            let fp_sel = FuturePyramid {
                f3: fp.f3.index_select(0, &idx)?,
                f4: fp.f4.index_select(0, &idx)?,
                f5: fp.f5.index_select(0, &idx)?,
            };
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
            let mut f3s = Vec::with_capacity(states.len());
            let mut f4s = Vec::with_capacity(states.len());
            let mut f5s = Vec::with_capacity(states.len());
            let mut mems = Vec::with_capacity(states.len());
            let mut prevs = Vec::with_capacity(states.len());
            for st in states {
                let fp = st.last_future.as_ref().expect("checked");
                f3s.push(fp.f3.clone());
                f4s.push(fp.f4.clone());
                f5s.push(fp.f5.clone());
                if let Some(ref m) = st.memory {
                    mems.push(m.clone());
                }
                if need_prev && let Some(ref p) = st.prev_n3 {
                    prevs.push(p.clone());
                }
            }
            let fp_batch = FuturePyramid {
                f3: Tensor::cat(&f3s, 0)?,
                f4: Tensor::cat(&f4s, 0)?,
                f5: Tensor::cat(&f5s, 0)?,
            };
            let mem_batch = if mems.is_empty() { None } else { Some(Tensor::cat(&mems, 0)?) };
            let prev_batch = if prevs.is_empty() { None } else { Some(Tensor::cat(&prevs, 0)?) };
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

/// Unified single-batch mixed rollout evaluator packing `n_policy` closed-loop Actor policy
/// branches AND `exp_sequences` exploratory action sequences into the SAME `engine.batch_size()`
/// GPU rollout chunk(s).
///
/// - When `n_policy + exp_sequences.len() <= engine.batch_size()` (the common `CEM`/`MPPI` case),
///   eliminates the entire second `B`-batch GPU dynamics rollout, halves `decode_future_head` and
///   reward/done syncs, evaluates `h = 0` root RL features ONCE at `B = 1` via `root_cache`, and
///   extracts `h >= 1` policy RL features ONLY for the `chunk_n_pol` policy slots (or directly
///   from `state.last_future` when `config.fast_future_rl_features` is enabled).
/// - Output ordering preserves `[policy_0 (greedy), policy_1..n_policy, exp_0..n_exp]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn evaluate_mixed_omni_trajectories<M: OmniModel>(
    engine: &mut BatchedOmniRolloutEngine<M>,
    root_state: &BatchedOmniState,
    action_space: &ActionSpace,
    config: &OmniPlannerConfig,
    scorer: &ObjectAwareBranchScorer,
    value_head: Option<&WorldValueHead>,
    actor_critic: Option<&OmniActorCritic>,
    root_cache: Option<&RootPolicyCache>,
    n_policy: usize,
    exp_sequences: Vec<Vec<Action>>,
    rng: &mut Rng,
    iter_tag: u64,
) -> Result<PolicyRolloutOutput> {
    let effective_n_pol = if actor_critic.is_some() { n_policy } else { 0 };
    let n_exp = exp_sequences.len();
    let total = effective_n_pol + n_exp;
    if total == 0 {
        return Ok(PolicyRolloutOutput {
            sequences: Vec::new(),
            returns: Vec::new(),
            survivals: Vec::new(),
            imagined_steps: 0,
        });
    }
    let Some(ac) = actor_critic.filter(|_| effective_n_pol > 0) else {
        let eval = evaluate_omni_trajectories(
            engine,
            root_state,
            &exp_sequences,
            config,
            scorer,
            value_head,
            actor_critic,
            iter_tag,
        )?;
        return Ok(PolicyRolloutOutput {
            sequences: exp_sequences,
            returns: eval.returns,
            survivals: eval.survivals,
            imagined_steps: eval.imagined_steps,
        });
    };

    let batch_size = engine.batch_size();
    let horizon = config.planner.horizon;
    let repeat = config.planner.action_repeat;
    let sample_cfg = *engine.sample_config();
    let emit_future = should_emit_future(engine, config, scorer, value_head, actor_critic, horizon > 1);

    let mut sequences = Vec::with_capacity(total);
    let mut returns = Vec::with_capacity(total);
    let mut survivals = Vec::with_capacity(total);
    let mut imagined_steps = 0usize;
    let mut step_actions: Vec<Action> = Vec::with_capacity(batch_size);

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
        let mut acc = OmniTrajectoryAccumulator::new(chunk_len, config)?;

        for h in 0..horizon {
            step_actions.clear();
            if chunk_n_pol > 0 {
                let chosen = if h == 0
                    && let Some(rc) = root_cache
                {
                    rc.choose_actions(chunk_n_pol, include_greedy, action_space, rng)?
                } else {
                    let _ng = no_grad();
                    let dist = with_autocast(false, || {
                        let feats = extract_batched_rl_features(
                            engine.omni_model(),
                            engine.state(),
                            None,
                            chunk_n_pol,
                            config.fast_future_rl_features && h > 0,
                            ac.config().feature_mode,
                        )?;
                        ac.forward_actor(feats.as_tensor())
                    })?;
                    sample_policy_chunk(&dist, include_greedy, action_space, rng)?
                };
                for (slot, act) in chosen.into_iter().enumerate() {
                    pol_seqs[slot].push(act.clone());
                    step_actions.push(act);
                }
            }
            for seq in exp_slice {
                step_actions.push(seq[h].clone());
            }
            let pad_action = step_actions[0].clone();
            while step_actions.len() < batch_size {
                step_actions.push(pad_action.clone());
            }

            for r in 0..repeat {
                let rollout_step = h * repeat + r;
                let step = engine.step_batch_latents_with_options(&step_actions, &sample_cfg, emit_future)?;
                imagined_steps = imagined_steps.saturating_add(chunk_len);
                acc.accumulate_step(
                    engine,
                    &step,
                    chunk_len,
                    rollout_step,
                    scorer,
                    config,
                    value_head,
                    Some(ac),
                )?;
            }
        }

        let (chunk_r, chunk_s) = acc.finish_f64()?;
        sequences.extend(pol_seqs);
        sequences.extend(exp_slice.iter().cloned());
        returns.extend(chunk_r);
        survivals.extend(chunk_s);
        offset += chunk_len;
        chunk_idx += 1;
    }

    Ok(PolicyRolloutOutput { sequences, returns, survivals, imagined_steps })
}

#[cfg(test)]
mod tests {
    use folo_core::rng::Rng;
    use folo_core::{Tensor, no_grad};
    use folo_data::Image;
    use folo_data::world::Action;
    use folo_nn::Module;
    use folo_world::{OdeSolver, SampleConfig, WorldActionConfig};

    use super::{extract_batched_rl_features, extract_batched_slots_rl_features, extract_states_rl_features};
    use crate::config::{OmniModelConfig, OmniScale};
    use crate::engine::{BatchedOmniRolloutEngine, BatchedPriorMode};
    use crate::model::{FoloOmniModel, FuturePyramid};
    use crate::rl::features::{extract_rl_features_for_batched_slots, extract_rl_features_from_states};
    use crate::rl::{
        OmniRlFeatureMode, extract_rl_features_from_batched_state_mode, extract_rl_features_from_future_mode,
    };

    fn make_img(phase: u8) -> Image {
        let mut data = Vec::with_capacity(32 * 32 * 3);
        for y in 0..32u32 {
            for x in 0..32u32 {
                data.push(((x * 7 + phase as u32 * 19) & 0xFF) as u8);
                data.push(((y * 11 + phase as u32 * 31) & 0xFF) as u8);
                data.push((((x + y) * 5 + phase as u32 * 13) & 0xFF) as u8);
            }
        }
        Image { width: 32, height: 32, data }
    }

    fn make_model(object_prior: bool, seed: u64) -> FoloOmniModel {
        let mut rng = Rng::seed(seed);
        let cfg = OmniModelConfig::new(
            OmniScale::TinyTest,
            [32, 32],
            3,
            2,
            WorldActionConfig::Discrete { num_actions: 4 },
        )
        .with_memory_channels(8)
        .with_reward_done(true)
        .with_object_prior(object_prior);
        let model = FoloOmniModel::new(cfg, &mut rng).unwrap();
        {
            let _ng = no_grad();
            for (name, p) in model.named_parameters() {
                if name.contains("spatial_proj.")
                    || name.contains("cond_fc2.")
                    || name.contains("out_conv.")
                    || name.contains("film.proj.")
                    || name.contains("fuse_out.")
                    || name.ends_with(".gamma")
                {
                    p.copy_from(&Tensor::randn(p.dims(), 0.0, 0.15, &mut rng)).unwrap();
                }
            }
        }
        model.eval();
        model
    }

    fn max_abs_diff(a: &Tensor, b: &Tensor) -> f32 {
        assert_eq!(a.dims(), b.dims());
        let va = a.to_vec::<f32>().unwrap();
        let vb = b.to_vec::<f32>().unwrap();
        va.iter().zip(&vb).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
    }

    #[test]
    fn fast_future_rl_features_requires_prev_when_object_prior_disabled_and_authenticates_tags() {
        let sample_cfg = SampleConfig::new(OdeSolver::Euler, 1).with_deterministic_init(true);
        let frames = [make_img(4), make_img(17)];
        let acts = [Action::Discrete(0), Action::Discrete(1), Action::Discrete(2), Action::Discrete(3)];

        for mode in [OmniRlFeatureMode::LegacyPool, OmniRlFeatureMode::GeoSpatial] {
            // Part A (Should-Fix 3): `context_len == 2, object_prior == false` MUST NOT zero `delta_n3`;
            // all three fast-future extractors must fall back cleanly to exact encoder+neck extraction.
            let m_no_prior = make_model(false, 9031);
            let mut eng_no_prior = BatchedOmniRolloutEngine::new(m_no_prior, sample_cfg, 4, 5).unwrap();
            eng_no_prior.reset_broadcast(&frames, &[], Some(5)).unwrap();
            let step0 = eng_no_prior.step_batch_latents(&acts).unwrap();
            let _ng = no_grad();

            let f_fast = extract_batched_rl_features(
                eng_no_prior.omni_model(),
                eng_no_prior.state(),
                step0.future_pyramid.as_ref(),
                3,
                true,
                mode,
            )
            .unwrap();
            let f_exact = extract_rl_features_from_batched_state_mode(
                eng_no_prior.omni_model(),
                eng_no_prior.state(),
                Some(3),
                mode,
            )
            .unwrap();
            assert!(
                max_abs_diff(f_fast.as_tensor(), f_exact.as_tensor()) < 1e-6,
                "context_len=2, object_prior=false fast_future ({mode:?}) must fall back to exact features"
            );
            // Non-vacuity: verify the `delta_n3` block (`gap_dn3`) in exact features is strictly non-zero.
            let spec = eng_no_prior.omni_model().config().scale.spec();
            let n3_c = spec.neck[0];
            let s3_c = eng_no_prior.omni_model().config().num_classes;
            let dn3_offset = 2 * n3_c + 2 * s3_c;
            let dn3_slice = f_exact.as_tensor().narrow(1, dn3_offset, n3_c).unwrap().to_vec::<f32>().unwrap();
            assert!(
                dn3_slice.iter().any(|&v| v.abs() > 1e-4),
                "expected non-zero delta_n3 features for distinct context frames"
            );

            let slots_fast = extract_batched_slots_rl_features(
                eng_no_prior.omni_model(),
                eng_no_prior.state(),
                &[3, 1],
                true,
                mode,
            )
            .unwrap();
            let slots_exact = extract_rl_features_for_batched_slots(
                eng_no_prior.omni_model(),
                eng_no_prior.state(),
                &[3, 1],
                mode,
            )
            .unwrap();
            assert!(max_abs_diff(slots_fast.as_tensor(), slots_exact.as_tensor()) < 1e-6);

            let b0 = eng_no_prior.state().branch_state(0).unwrap();
            let b2 = eng_no_prior.state().branch_state(2).unwrap();
            let b3 = eng_no_prior.state().branch_state(3).unwrap();
            let states_fast =
                extract_states_rl_features(eng_no_prior.omni_model(), &[&b0, &b2, &b3], true, mode).unwrap();
            let states_exact =
                extract_rl_features_from_states(eng_no_prior.omni_model(), &[&b0, &b2, &b3], mode).unwrap();
            assert!(max_abs_diff(states_fast.as_tensor(), states_exact.as_tensor()) < 1e-6);

            // Part B (Blocking 1 & 2 + Nit 6): after `FuturePyramidReuse`, `prev_future_f3` feeds
            // `fast_future_rl_features` cleanly (with narrowed/gathered/catted `f4`), and in-place
            // tampering on `last_future.f4` or `future_adapter` weights invalidates `FuturePyramidTag`.
            let m_prior = make_model(true, 9032);
            let mut eng_fp = BatchedOmniRolloutEngine::new(m_prior, sample_cfg, 4, 7)
                .unwrap()
                .with_prior_mode(BatchedPriorMode::FuturePyramidReuse);
            eng_fp.reset_broadcast(&frames, &[], Some(7)).unwrap();
            let _ = eng_fp.step_batch_latents(&acts).unwrap();
            // Verify multi-state `extract_states_rl_features` concatenates `f4` with batch == 3.
            let s0 = eng_fp.state().branch_state(0).unwrap();
            let s1 = eng_fp.state().branch_state(1).unwrap();
            let s3 = eng_fp.state().branch_state(3).unwrap();
            let multi_fast =
                extract_states_rl_features(eng_fp.omni_model(), &[&s0, &s1, &s3], true, mode).unwrap();
            assert_eq!(multi_fast.batch_size(), 3);

            // Step 1 runs `FuturePyramidReuse`: exact `prev_n3` is None, `prev_future_f3` is Some.
            let step1 = eng_fp.step_batch_latents(&acts).unwrap();
            assert!(eng_fp.state().prev_n3.is_none());
            assert!(eng_fp.state().prev_future_f3.is_some());

            let fp = step1.future_pyramid.as_ref().unwrap();
            let pf3 = eng_fp.state().prev_future_f3.as_ref().unwrap();
            let mem = eng_fp.state().memory.as_ref().unwrap();

            // Active slice (`active = 2 < 4`) uses `prev_future_f3` and matches direct future features.
            let active_fast =
                extract_batched_rl_features(eng_fp.omni_model(), eng_fp.state(), Some(fp), 2, true, mode)
                    .unwrap();
            let fp_2 = FuturePyramid {
                f3: fp.f3.narrow(0, 0, 2).unwrap(),
                f4: fp.f4.narrow(0, 0, 2).unwrap(),
                f5: fp.f5.narrow(0, 0, 2).unwrap(),
            };
            let active_ref = extract_rl_features_from_future_mode(
                eng_fp.omni_model(),
                &fp_2,
                Some(&pf3.narrow(0, 0, 2).unwrap()),
                Some(&mem.narrow(0, 0, 2).unwrap()),
                mode,
            )
            .unwrap();
            assert!(max_abs_diff(active_fast.as_tensor(), active_ref.as_tensor()) < 1e-6);

            // Arbitrary slot gather (`&[3, 1]`) uses `prev_future_f3` and matches direct future features.
            let slot_fast =
                extract_batched_slots_rl_features(eng_fp.omni_model(), eng_fp.state(), &[3, 1], true, mode)
                    .unwrap();
            let idx = Tensor::from_slice(&[3u32, 1u32], [2]).unwrap();
            let fp_sel = FuturePyramid {
                f3: fp.f3.index_select(0, &idx).unwrap(),
                f4: fp.f4.index_select(0, &idx).unwrap(),
                f5: fp.f5.index_select(0, &idx).unwrap(),
            };
            let slot_ref = extract_rl_features_from_future_mode(
                eng_fp.omni_model(),
                &fp_sel,
                Some(&pf3.index_select(0, &idx).unwrap()),
                Some(&mem.index_select(0, &idx).unwrap()),
                mode,
            )
            .unwrap();
            assert!(max_abs_diff(slot_fast.as_tensor(), slot_ref.as_tensor()) < 1e-6);

            // In-place tamper of `last_future.f4` must invalidate `FuturePyramidTag` and fall back to exact!
            let exact_2 = extract_rl_features_from_batched_state_mode(
                eng_fp.omni_model(),
                eng_fp.state(),
                Some(2),
                mode,
            )
            .unwrap();
            assert!(
                max_abs_diff(active_fast.as_tensor(), exact_2.as_tensor()) > 1e-5,
                "non-vacuity: fast_future and exact encoder features should differ on perturbed weights ({mode:?})"
            );
            let bad_f4 = Tensor::zeros_like(&fp.f4).unwrap();
            fp.f4.copy_from(&bad_f4).unwrap();
            let after_f4_tamper =
                extract_batched_rl_features(eng_fp.omni_model(), eng_fp.state(), None, 2, true, mode)
                    .unwrap();
            assert!(
                max_abs_diff(after_f4_tamper.as_tensor(), exact_2.as_tensor()) < 1e-6,
                "mutating last_future.f4 in place must invalidate FuturePyramidTag in planner/mixed.rs ({mode:?})"
            );
        }
    }
}
