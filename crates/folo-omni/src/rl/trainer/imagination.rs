//! Per-iteration imagination rollout orchestration, zero-duplicate-perception `FuturePyramid`
//! feature extraction, epistemic curiosity bonus, TD-error prioritized replay updates, and
//! periodic MPC-to-policy expert distillation for [`super::OmniRlTrainer`].

use folo_core::{DType, Tensor, no_grad, with_autocast};
use folo_data::mix_seed;
use folo_data::world::Action;
use folo_nn::Module;
use folo_world::BatchedNoiseMode;

use crate::engine::{BatchedOmniRolloutEngine, BatchedOmniState, OmniModel};
use crate::error::{OmniError, Result};
use crate::model::fast_infer::host_tensor_to_f32_vec;
use crate::model::ops::match_dtype;
use crate::planner::deferred::{ScoreQueue, ScoreSpec, StepScores};
use crate::planner::{ObjectAwareBranchScorer, OmniPlanner};

use super::super::dist::move_to;
use super::super::episodes::{
    OfflineCriticDraw, OmniRlEpisode, pack_action_history_tensors, pack_cached_features_tensor,
    pack_context_tensors, sample_offline_bc_batch, sample_prioritized_transition_coords,
};
use super::super::features::extract_rl_features_from_batched_state_mode;
use super::super::model::validate_action_space_compat;
use super::super::returns::{compute_imagination_lambda_returns, compute_survival_weights};
use super::updates::ActorSignal;
use super::{IterMetrics, OmniRlTrainer, build_rollout_state, ranking, to_dev_1d};

/// Append the objective scores and survival probabilities of consecutive imagined steps.
fn record_scores(
    scorer: &ObjectAwareBranchScorer,
    steps: impl Iterator<Item = Result<StepScores>>,
    rewards: &mut Vec<Vec<f32>>,
    alives: &mut Vec<Vec<f32>>,
) -> Result<()> {
    for step in steps {
        let step = step?;
        let (dets, image_hw) = step.detections.unzip();
        let scored = scorer.score_batch(dets.as_deref(), image_hw.unwrap_or_default(), &step.rewards)?;
        rewards.push(scored.into_iter().map(|v| v as f32).collect());
        alives.push(step.alive_probs.into_iter().map(|v| (v as f32).clamp(0.0, 1.0)).collect());
    }
    Ok(())
}

/// RAII guard restoring [`OmniRlTrainer::rollout_engine`] (noise mode + state) on every exit path,
/// including errors or panics while lending the engine to [`OmniPlanner`].
struct PlannerEngineGuard<'a, M: OmniModel> {
    slot: &'a mut Option<BatchedOmniRolloutEngine<M>>,
    planner: Option<OmniPlanner<M>>,
    prev_noise: BatchedNoiseMode,
    prev_state: BatchedOmniState,
}

impl<M: OmniModel> Drop for PlannerEngineGuard<'_, M> {
    fn drop(&mut self) {
        if let Some(planner) = self.planner.take() {
            let mut engine = planner.into_engine();
            engine.set_noise_mode(self.prev_noise);
            let _ = engine.restore_state(&self.prev_state);
            *self.slot = Some(engine);
        }
    }
}

impl<M: OmniModel> OmniRlTrainer<M> {
    pub(super) fn train_one_iteration(&mut self) -> Result<IterMetrics> {
        let iter_idx = self.iter_count;
        self.iter_count = self.iter_count.saturating_add(1);
        let b = self.cfg.batch_size;
        let h = self.cfg.imagination_horizon;
        let dev = self.cfg.device;
        let feature_mode = self.actor_critic.config().feature_mode;
        let feature_dim = self.actor_critic.config().feature_dim;
        let use_q_critic = self.actor_critic.config().use_q_critic;

        // Draw one independent real context per comparison. Keep the distinct
        // rows for MPC teachers, expanding them only for the rollout engine.
        let group = self.cfg.action_group_size(&self.action_space);
        let roots = sample_prioritized_transition_coords(
            &self.episodes,
            b / group,
            self.cfg.prioritized_replay_alpha,
            &mut self.rng,
        );
        let root_feats = pack_cached_features_tensor(&self.episodes, &roots, feature_dim, feature_mode, dev)?;
        let raw_eps: Vec<&OmniRlEpisode> = self.episodes.iter().map(|c| &c.episode).collect();
        let expanded;
        let starts = if group > 1 {
            expanded = roots.iter().flat_map(|&p| std::iter::repeat_n(p, group)).collect::<Vec<_>>();
            &expanded
        } else {
            &roots
        };
        let (init_ctx, init_ah) = self.pack_starting_batch(&raw_eps, starts)?;
        let rollout_seed = mix_seed(&[self.cfg.seed, iter_idx as u64, 0x494D_4147]);
        self.engine_mut().reset_tensor_with_history(init_ctx, init_ah, Some(rollout_seed))?;

        // 2. Roll out B parallel trajectories of horizon H inside imagination under `no_grad`.
        //    - Step h == 0 reuses pre-cached episode features (zero perception passes).
        //    - Steps h >= 1 use `FuturePyramid` directly when `use_future_pyramid_features == true`
        //      (zero duplicate encoder + neck passes).
        //    - When `use_future_pyramid_features == false`, `FullEncode` rollouts of a pixel-space
        //      `FoloOmniModel` with an object prior (CPU F32 and GPU) share one perception pass of each
        //      intermediate state `1..H` between policy features and the following dynamics step via
        //      `prepare_imagination`/`step_imagination`.
        //    - Rewards, done logits and candidate boxes stay on the device and share one download with
        //      curiosity, target critic and logged bootstrap values, or one per full `ScoreQueue` on
        //      longer horizons.
        let sample_cfg = self.cfg.sample;
        let needs_dets = self.scorer.needs_detections();
        let emit_future = needs_dets || self.cfg.use_future_pyramid_features;
        let mut step_feats: Vec<Tensor> = Vec::with_capacity(h + 1);
        let mut step_actions_disc: Vec<Vec<u32>> = Vec::with_capacity(h);
        let mut step_raw_u: Vec<Tensor> = Vec::with_capacity(h);
        let mut step_rewards: Vec<Vec<f32>> = Vec::with_capacity(h);
        let mut step_alives: Vec<Vec<f32>> = Vec::with_capacity(h);
        let nms = self.cfg.nms.clone();
        let mut scores = ScoreQueue::new(ScoreSpec::new(&self.scorer, &nms, self.cfg.iou_alpha));

        {
            let _ng = no_grad();
            self.actor_critic.actor.eval();
            let mut cur_feats = if group > 1 {
                root_feats.unsqueeze(1)?.expand([b / group, group, feature_dim])?.reshape([b, feature_dim])?
            } else {
                root_feats.detach()
            };
            // Seed `prev_future_f3 = n3(s_0)` before step 0 when `object_prior` is absent so
            // `use_future_pyramid_features` computes true `delta_n3 = fp.f3(s_1) - n3(s_0)` at h = 1.
            let mut prev_future_f3: Option<Tensor> = if self.cfg.use_future_pyramid_features {
                let eng = self.engine();
                let omni = eng.omni_model();
                let mcfg = omni.config();
                if mcfg.context_len >= 2 && omni.object_prior.is_none() {
                    with_autocast(false, || -> Result<Option<Tensor>> {
                        let c_z = mcfg.latent_channels;
                        let l = mcfg.context_len;
                        let ctx_cast = match_dtype(&eng.state().context, omni.weight_dtype())?;
                        let c_last = ctx_cast.narrow(1, c_z * (l - 1), c_z)?;
                        let pyr = omni.encoder.forward_neck_inputs_opt(&c_last, false)?;
                        let n3 = omni.neck.forward_n3_only(&pyr)?;
                        drop(pyr);
                        Ok(Some(n3.detach()))
                    })?
                } else {
                    None
                }
            } else {
                None
            };

            let mut next_prior = None;
            for step_h in 0..h {
                step_feats.push(cur_feats.clone());
                let (actions, raw_u) = if use_q_critic && group > 1 && step_h == 0 {
                    (ranking::proposals(b, self.action_space.size(), group, &mut self.rng), None)
                } else {
                    let dist = with_autocast(false, || self.actor_critic.forward_actor(&cur_feats))?;
                    dist.sample_grouped(&self.action_space, &mut self.rng, group, step_h == 0)?
                };
                if let Some(u) = raw_u {
                    step_raw_u.push(u.detach());
                } else {
                    let disc: Vec<u32> = actions
                        .iter()
                        .map(|a| match *a {
                            Action::Discrete(idx) => idx,
                            Action::Continuous(_) => 0,
                        })
                        .collect();
                    step_actions_disc.push(disc);
                }

                if scores.is_full() {
                    record_scores(&self.scorer, scores.drain(&[])?.0, &mut step_rewards, &mut step_alives)?;
                }
                let step_out = self.engine_mut().step_imagination(
                    &actions,
                    &sample_cfg,
                    emit_future,
                    next_prior.take(),
                )?;
                scores.push(self.engine(), &step_out, b)?;

                cur_feats = if self.cfg.use_future_pyramid_features {
                    let fp = step_out.future_pyramid.as_ref().ok_or_else(|| {
                        OmniError::Invalid(
                            "OmniRlTrainer: use_future_pyramid_features requires FuturePyramid".into(),
                        )
                    })?;
                    let eng = self.engine();
                    let prev_n3_ref = eng.state().prev_n3.as_ref().or(prev_future_f3.as_ref());
                    let next_f = eng.future_policy_features(fp, prev_n3_ref, feature_mode)?;
                    prev_future_f3 = Some(fp.f3.detach());
                    match_dtype(next_f.as_tensor(), DType::F32)?.detach()
                } else if step_h + 1 < h
                    && let Some((features, prior)) = self.engine().prepare_imagination(feature_mode)?
                {
                    // The terminal state needs only bootstrap features.
                    next_prior = Some(prior);
                    match_dtype(features.as_tensor(), DType::F32)?.detach()
                } else {
                    let eng = self.engine();
                    let next_f = extract_rl_features_from_batched_state_mode(
                        eng.omni_model(),
                        eng.state(),
                        Some(b),
                        feature_mode,
                    )?;
                    match_dtype(next_f.as_tensor(), DType::F32)?.detach()
                };
            }
            step_feats.push(cur_feats);
        }

        // Concatenate all `H + 1` steps once and slice views for `0..H` (`imag_feats`) and `1..=H` (`next_feats`).
        let hb = h * b;
        let all_feats = Tensor::cat(&step_feats, 0)?.detach();
        let imag_feats = all_feats.narrow(0, 0, hb)?;
        let next_feats = all_feats.narrow(0, b, hb)?;

        // 2b + 3. Optional epistemic curiosity ensemble values and slow-EMA target critic values
        //         V_target(s_0..=s_H) join the queued scores in one download.
        let want_per = self.cfg.prioritized_replay_alpha > 0.0;
        let want_curiosity = self.cfg.curiosity_beta > 0.0 && self.actor_critic.config().num_critics >= 2;
        let (curiosity_dev_opt, v_packed_dev, target_q_all_flat, q_num_actions_opt) = {
            let _ng = no_grad();
            let curiosity_dev = if want_curiosity {
                let members = self.actor_critic.predict_critic_values_per_member(&next_feats)?;
                if members.len() >= 2 { Some((members.len(), Tensor::stack(&members, 0)?)) } else { None }
            } else {
                None
            };
            let (v_packed, q_flat, q_na) = if use_q_critic {
                let target_q_all = self.actor_critic.predict_target_q_values(&all_feats)?;
                let (_, num_actions) = target_q_all.dims2()?;
                let probs_all =
                    with_autocast(false, || self.actor_critic.forward_actor(&all_feats)?.discrete_probs())?;
                let v_all = with_autocast(false, || -> Result<Tensor> {
                    Ok(probs_all.mul(&target_q_all)?.sum(1, false)?)
                })?;
                let q_flat = if self.cfg.critic_slow_reg > 0.0 {
                    Some(target_q_all.narrow(0, 0, hb)?.reshape([hb * num_actions])?.detach())
                } else {
                    None
                };
                if want_per {
                    let root_q_flat = target_q_all.narrow(0, 0, b)?.reshape([b * num_actions])?;
                    (Tensor::cat(&[v_all, root_q_flat], 0)?, q_flat, Some(num_actions))
                } else {
                    (v_all, q_flat, None)
                }
            } else {
                let v = self.actor_critic.predict_target_value(&all_feats)?;
                (v, None, None)
            };
            (curiosity_dev, v_packed, q_flat, q_na)
        };

        // Draw the logged critic batch now so its bootstrap values join the download. Nothing before the
        // critic update draws from `self.rng` or changes the target critics. The draw uses a copy of the
        // generator, so a rollout whose scores turn out invalid leaves `self.rng` where it was.
        let mut draw_rng = self.rng.clone();
        let offline = (self.cfg.offline_critic_weight > 0.0)
            .then(|| {
                let (ac, lambda) = (&self.actor_critic, self.cfg.lambda);
                OfflineCriticDraw::sample(&self.episodes, ac, b, lambda, dev, &mut draw_rng)
            })
            .transpose()?
            .flatten();

        let extra: Vec<&Tensor> = [&v_packed_dev]
            .into_iter()
            .chain(curiosity_dev_opt.as_ref().map(|(_, t)| t))
            .chain(offline.iter().flat_map(OfflineCriticDraw::bootstrap))
            .collect();
        let (scores, mut extra) = scores.drain(&extra)?;
        let offline_values = extra.split_off(1 + usize::from(curiosity_dev_opt.is_some()));
        record_scores(&self.scorer, scores, &mut step_rewards, &mut step_alives)?;

        let surv_weights = compute_survival_weights(&step_alives, self.cfg.gamma)?;
        // Rank the configured objectives before adding any critic disagreement.
        // Otherwise a tiny exploration bonus could turn a tie into a strong label.
        let ranked_targets = (group > 1).then(|| ranking::targets(&step_rewards, &surv_weights, group));

        if let (Some((k, _)), Some(ct)) = (&curiosity_dev_opt, extra.get(1)) {
            let flat_vals = host_tensor_to_f32_vec(ct)?;
            self.apply_epistemic_curiosity_bonus(*k, &flat_vals, &step_alives, &mut step_rewards, h, b);
        }

        let v_packed_vec = host_tensor_to_f32_vec(&extra[0])?;
        let (target_v_all, root_q_target) = if let Some(num_actions) = q_num_actions_opt {
            let (v_slice, rq_slice) = v_packed_vec.split_at((h + 1) * b);
            (v_slice.to_vec(), Some((rq_slice.to_vec(), num_actions)))
        } else {
            (v_packed_vec, None)
        };
        let bootstrap_values: Vec<Vec<f32>> = target_v_all.chunks_exact(b).map(|row| row.to_vec()).collect();
        let lambda_returns = compute_imagination_lambda_returns(
            &step_rewards,
            &step_alives,
            &bootstrap_values,
            self.cfg.gamma,
            self.cfg.lambda,
        )?;

        // 3b. Update per-episode & per-transition prioritized replay weights from root TD errors
        //     (`|G_0 - Q_target(s_0, a_0)|` for Q-critics, `|G_0 - V_target(s_0)|` for V-critics).
        if want_per {
            for (root, &(ep_idx, t)) in roots.iter().enumerate() {
                // A replay transition has one priority regardless of branch order.
                let mut error = 0.0;
                for bi in root * group..(root + 1) * group {
                    let pred = if let Some((ref rq, num_actions)) = root_q_target {
                        let a0 = step_actions_disc[0][bi] as usize;
                        rq[bi * num_actions + a0]
                    } else {
                        bootstrap_values[0][bi]
                    };
                    error += (f64::from(lambda_returns[0][bi]) - f64::from(pred)).abs();
                }
                self.episodes[ep_idx].update_priority(t, (error / group as f64) as f32);
            }
        }

        let mut flat_returns = Vec::with_capacity(hb);
        let mut flat_v_target = Vec::with_capacity(hb);
        let mut flat_weights = Vec::with_capacity(hb);
        for step_h in 0..h {
            flat_returns.extend_from_slice(&lambda_returns[step_h]);
            flat_v_target.extend_from_slice(&bootstrap_values[step_h]);
            flat_weights.extend_from_slice(&surv_weights[step_h]);
        }
        let mean_root_return =
            lambda_returns[0].iter().map(|&v| f64::from(v)).sum::<f64>() as f32 / (b as f32);

        // Normalize survival weights to unit mean so gradient scale stays well-conditioned.
        let w_mean = (flat_weights.iter().map(|&w| f64::from(w)).sum::<f64>() / (hb as f64)).max(1e-8);
        for w in &mut flat_weights {
            *w = (f64::from(*w) / w_mean) as f32;
        }

        self.actor_critic.return_normalizer.update(&flat_returns)?;
        let ranking = ranked_targets.map(|t| Ok::<_, OmniError>((to_dev_1d(t, dev)?, group))).transpose()?;
        let advantages = (!use_q_critic)
            .then(|| -> Result<Tensor> {
                let mut adv = self
                    .actor_critic
                    .return_normalizer
                    .normalize_advantages(&flat_returns, &flat_v_target)?;
                if self.cfg.normalize_advantage_std {
                    whiten_in_place(&mut adv);
                }
                to_dev_1d(adv, dev)
            })
            .transpose()?;
        let signal = ActorSignal { advantages, ranking };

        let (returns_t, v_target_t, weights_t) =
            (to_dev_1d(flat_returns, dev)?, to_dev_1d(flat_v_target, dev)?, to_dev_1d(flat_weights, dev)?);
        let flat_disc_idx = (!step_actions_disc.is_empty())
            .then(|| {
                let flat: Vec<u32> = step_actions_disc.iter().flat_map(|v| v.iter().copied()).collect();
                let n = flat.len();
                move_to(Tensor::from_vec(flat, [n, 1])?, dev)
            })
            .transpose()?;
        let flat_raw_u = (!step_raw_u.is_empty()).then(|| Tensor::cat(&step_raw_u, 0)).transpose()?;

        // 3c. Optional periodic MPC expert distillation on sampled root states.
        let mpc_distill_batch = (self.cfg.mpc_distill_weight > 0.0
            && self.cfg.mpc_distill_planner.is_some()
            && iter_idx.is_multiple_of(self.cfg.mpc_distill_every))
        .then(|| self.sample_mpc_distill_batch(&roots, &root_feats, iter_idx))
        .transpose()?;

        // 4. Critic Update (V-critic or Q-critic, multi-epoch reuse, slow-EMA reg, offline TD(λ)).
        self.actor_critic.critics.train();
        if let Some(ref qc) = self.actor_critic.q_critics {
            qc.train();
        }
        self.rng = draw_rng;
        let offline_batch = offline
            .map(|draw| draw.finish(&self.episodes, &offline_values, self.cfg.gamma, self.cfg.lambda))
            .transpose()?;
        // The critic update leaves the actor alone, so both updates share the rollout policy.
        let policy_probs = use_q_critic
            .then(|| {
                let _ng = no_grad();
                with_autocast(false, || self.actor_critic.forward_actor(&imag_feats)?.discrete_probs())
            })
            .transpose()?;
        let (critic_loss_val, mean_critic_val, critic_ok) = self.step_critic(
            &imag_feats,
            flat_disc_idx.as_ref(),
            &returns_t,
            &v_target_t,
            target_q_all_flat.as_ref(),
            &weights_t,
            policy_probs.as_ref(),
            offline_batch.as_ref(),
        )?;

        // 5. Actor Update (Exact Discrete Expected-Q or PPO/REINFORCE + entropy + BC + MPC distill).
        self.actor_critic.actor.train();
        let bc_batch = (self.cfg.bc_weight > 0.0)
            .then(|| sample_offline_bc_batch(&self.episodes, &self.actor_critic, b, dev, &mut self.rng))
            .transpose()?;
        let (actor_loss_val, entropy_val) = self.step_actor(
            &imag_feats,
            flat_disc_idx.as_ref(),
            flat_raw_u.as_ref(),
            &weights_t,
            policy_probs.as_ref(),
            &signal,
            bc_batch.as_ref(),
            mpc_distill_batch.as_ref(),
        )?;

        // 6. Slow EMA target critic update.
        if critic_ok {
            self.actor_critic.ema_update_targets(self.cfg.critic_ema_tau)?;
        }

        Ok(IterMetrics {
            critic_loss: critic_loss_val,
            actor_loss: actor_loss_val,
            entropy: entropy_val,
            mean_root_return,
            mean_critic_value: mean_critic_val,
        })
    }

    /// Apply survival-gated, clamped critic-ensemble epistemic disagreement
    /// `alive_h * clamp(beta * std_k(V_k(s_{h+1})), 0, scale)` from pre-downloaded `[K, H * B]`
    /// ensemble values to each imagined transition reward.
    fn apply_epistemic_curiosity_bonus(
        &self,
        k: usize,
        flat_vals: &[f32],
        step_alives: &[Vec<f32>],
        step_rewards: &mut [Vec<f32>],
        h: usize,
        b: usize,
    ) {
        let hb = h * b;
        let inv_k = 1.0 / (k as f64);
        let beta = f64::from(self.cfg.curiosity_beta);
        let cap = f64::from(self.actor_critic.return_normalizer.scale()).max(1.0);
        for (step_h, reward_row) in step_rewards.iter_mut().enumerate().take(h) {
            let row_off = step_h * b;
            let alive_row = &step_alives[step_h];
            for (bi, reward_slot) in reward_row.iter_mut().enumerate().take(b) {
                let alive = f64::from(alive_row[bi]);
                if alive <= 0.0 {
                    continue;
                }
                let idx = row_off + bi;
                let mean = (0..k).map(|m| f64::from(flat_vals[m * hb + idx])).sum::<f64>() * inv_k;
                let var: f64 = (0..k).map(|m| (f64::from(flat_vals[m * hb + idx]) - mean).powi(2)).sum();
                let std = (var * inv_k).max(0.0).sqrt();
                let bonus = (alive * (beta * std).clamp(0.0, cap)) as f32;
                if bonus.is_finite() {
                    *reward_slot += bonus;
                }
            }
        }
    }

    /// Run `OmniPlanner` on the first `min(mpc_distill_batch_size, B)` sampled root states without
    /// cloning the world model, returning `(root_feats_subset, expert_actions)` for policy distillation.
    fn sample_mpc_distill_batch(
        &mut self,
        start_coords: &[(usize, usize)],
        root_feats: &Tensor,
        iter_idx: usize,
    ) -> Result<(Tensor, Vec<Action>)> {
        let mut pcfg = self.cfg.mpc_distill_planner.clone().expect("mpc_distill_planner verified present");
        pcfg.planner.seed = mix_seed(&[pcfg.planner.seed, iter_idx as u64, 0x4449_5354]);
        let count = self.cfg.mpc_distill_batch_size.min(start_coords.len()).max(1);
        let dev = self.cfg.device;
        let distill_feats = root_feats.narrow(0, 0, count)?.detach();

        // Build compact 1-stream latent/operating-space OmniRolloutStates before temporarily
        // lending the engine to OmniPlanner::from_engine.
        let mut root_states = Vec::with_capacity(count);
        {
            let engine = self.engine();
            let mcfg = engine.omni_model().config();
            let dt = engine.dtype();
            let _ng = no_grad();
            for (i, &(ep_idx, t)) in start_coords[..count].iter().enumerate() {
                let ep = &self.episodes[ep_idx].episode;
                let ctx = pack_context_tensors(&[ep], &[(0, t)], mcfg.context_len, dev, dt)?;
                let ah =
                    pack_action_history_tensors(&[ep], &[(0, t)], &mcfg.action, mcfg.context_len, dev, dt)?;
                root_states.push(build_rollout_state(
                    engine.model(),
                    ctx,
                    ah,
                    dt,
                    dev,
                    t as u64,
                    mix_seed(&[self.cfg.seed, iter_idx as u64, i as u64, 0x4D50_4344]),
                    "OmniRlTrainer::sample_mpc_distill_batch",
                )?);
            }
        }

        // Pre-validate planner config & action compatibility BEFORE taking `rollout_engine` so
        // `OmniPlanner::from_engine` cannot fail after ownership transfer, and guard restoration on Drop.
        {
            let engine = self.engine();
            let mcfg = engine.omni_model().config();
            validate_action_space_compat(
                &engine.model().config().action,
                &self.action_space,
                "OmniRlTrainer::sample_mpc_distill_batch",
            )?;
            let _ = pcfg.validate(&self.action_space, &mcfg.class_names, mcfg.num_classes)?;
        }

        let engine = self.rollout_engine.take().expect("rollout_engine always present");
        let prev_noise = engine.noise_mode();
        let prev_state = engine.fork_state();
        let planner = OmniPlanner::from_engine(engine, self.action_space.clone(), pcfg)?;
        let mut guard = PlannerEngineGuard {
            slot: &mut self.rollout_engine,
            planner: Some(planner),
            prev_noise,
            prev_state,
        };
        let mut expert_actions = Vec::with_capacity(count);
        for rs in &root_states {
            let p = guard.planner.as_mut().expect("planner active inside guard");
            p.reset_warm_start();
            let plan = p.plan_from_state(rs)?;
            expert_actions.push(plan.best_action);
        }
        drop(guard);

        Ok((distill_feats, expert_actions))
    }
}

/// Zero-mean, unit-std advantage whitening in `f64` (preserving exact zero when variance is tiny).
fn whiten_in_place(vals: &mut [f32]) {
    if vals.len() < 2 {
        return;
    }
    let n = vals.len() as f64;
    let mean = vals.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
    let var = vals.iter().map(|&v| (f64::from(v) - mean).powi(2)).sum::<f64>() / n;
    let std = var.sqrt();
    if std > 1e-6 && std.is_finite() {
        for v in vals.iter_mut() {
            *v = ((f64::from(*v) - mean) / std) as f32;
        }
    } else if mean.is_finite() {
        for v in vals.iter_mut() {
            *v = (f64::from(*v) - mean) as f32;
        }
    }
}

#[cfg(test)]
mod tests {
    use folo_core::rng::Rng;
    use folo_data::world::{ActionSpace, DoneFlag};
    use folo_nn::Module;
    use folo_world::{OdeSolver, SampleConfig};

    use crate::model::FoloOmniModel;
    use crate::rl::{OmniActorCritic, OmniActorCriticConfig, OmniRlEpisode, OmniRlTrainConfig};
    use crate::test_util::{perturb_zero_inits, tiny_disc_cfg};

    use super::OmniRlTrainer;

    fn trainer(object_prior: bool, tcfg: OmniRlTrainConfig) -> OmniRlTrainer<FoloOmniModel> {
        let mut rng = Rng::seed(1409);
        let mcfg = tiny_disc_cfg(2).with_reward_done(true).with_object_prior(object_prior);
        let model = FoloOmniModel::new(mcfg.clone(), &mut rng).unwrap();
        perturb_zero_inits(&model, 0.1, false, &mut rng);
        let ac_cfg = OmniActorCriticConfig::for_model(&mcfg)
            .with_hidden_dim(16)
            .with_num_layers(1)
            .with_num_critics(2);
        let ac = OmniActorCritic::new(ac_cfg, &mut rng).unwrap();
        let space = ActionSpace::Discrete { names: (0..4).map(|i| format!("a{i}")).collect() };
        let ep = OmniRlEpisode {
            num_frames: 4,
            frame_shape: [3, 32, 32],
            frames: vec![0.25; 4 * 3 * 32 * 32],
            actions_discrete: vec![0, 1, 2],
            actions_continuous: Vec::new(),
            rewards: Some(vec![0.1, 0.2, 0.3]),
            dones: vec![DoneFlag::Running; 3],
        };
        let tcfg = tcfg.with_batch_size(2).with_sample(SampleConfig::new(OdeSolver::Euler, 1)).with_seed(99);
        OmniRlTrainer::from_episodes(model, ac, space, tcfg, vec![ep]).unwrap()
    }

    fn run_hits(object_prior: bool, use_future_feats: bool, horizon: usize, iters: usize) -> u64 {
        let tcfg = OmniRlTrainConfig::default()
            .with_iterations(iters)
            .with_imagination_horizon(horizon)
            .with_use_future_pyramid_features(use_future_feats);
        let mut trainer = trainer(object_prior, tcfg);
        trainer.train().unwrap();
        trainer.engine().shared_perception_hits
    }

    #[test]
    fn trainer_consumes_shared_perception_exact_intermediate_step_count() {
        // Eligible CPU F32 FullEncode runs consume H - 1 shared priors per iteration.
        assert_eq!(run_hits(true, false, 3, 2), 4);
        // Horizon 1, FuturePyramid features, and no-prior models must take 0 shared hits.
        assert_eq!(run_hits(true, false, 1, 2), 0);
        assert_eq!(run_hits(true, true, 3, 2), 0);
        assert_eq!(run_hits(false, false, 3, 2), 0);
    }

    #[test]
    fn failed_rollout_keeps_the_generator_before_the_offline_draw() {
        let run = |offline_weight: f32, fail: bool| {
            let tcfg = OmniRlTrainConfig::default()
                .with_imagination_horizon(2)
                .with_offline_critic_weight(offline_weight);
            let mut trainer = trainer(false, tcfg);
            if fail {
                let tensors = trainer.engine().omni_model().named_tensors();
                let bias = tensors.iter().find(|t| t.name.ends_with("done_out.bias")).unwrap();
                bias.tensor.copy_from(&bias.tensor.full_like(f64::NAN).unwrap()).unwrap();
            }
            match trainer.train_one_iteration() {
                Ok(_) => assert!(!fail),
                Err(e) => assert!(fail && e.to_string().contains("non-finite done_logits"), "{e}"),
            }
            trainer.rng
        };
        // Without the offline critic nothing is drawn after the rollout.
        assert_eq!(run(1.0, true), run(0.0, true));
        assert_ne!(run(1.0, false), run(0.0, false));
    }
}
