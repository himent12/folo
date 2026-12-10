//! Per-iteration imagination rollout orchestration, zero-duplicate-perception `FuturePyramid`
//! feature extraction, epistemic curiosity bonus, TD-error prioritized replay updates, and
//! periodic MPC-to-policy expert distillation for [`super::OmniRlTrainer`].

use folo_core::{DType, Device, Tensor, no_grad, with_autocast};
use folo_data::mix_seed;
use folo_data::world::Action;
use folo_nn::Module;
use folo_world::{BatchedNoiseMode, symexp_f32};

use crate::engine::helpers::{
    check_wasm_gpu_readback, done_and_alive_probs_f64, future_pyramid_pixel_hw, init_memory,
};
use crate::engine::{BatchedOmniRolloutEngine, BatchedOmniState, OmniModel, OmniRolloutState};
use crate::error::{OmniError, Result};
use crate::model::fast_infer::host_tensor_to_f32_vec;
use crate::model::ops::match_dtype;
use crate::planner::OmniPlanner;

use super::super::episodes::{
    OmniRlEpisode, pack_action_history_tensors, pack_cached_features_tensor, pack_context_tensors,
    sample_offline_bc_batch, sample_offline_critic_batch, sample_prioritized_transition_coords,
};
use super::super::features::{
    extract_rl_features_from_batched_state_mode, extract_rl_features_from_future_mode,
};
use super::super::model::validate_action_space_compat;
use super::super::returns::{compute_imagination_lambda_returns, compute_survival_weights};
use super::{IterMetrics, OmniRlTrainer, to_dev_1d};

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

        // 1. Sample B real starting context windows (prioritized or uniform) and reset imagination.
        let start_coords = sample_prioritized_transition_coords(
            &self.episodes,
            b,
            self.cfg.prioritized_replay_alpha,
            &mut self.rng,
        );
        let root_feats =
            pack_cached_features_tensor(&self.episodes, &start_coords, feature_dim, feature_mode, dev)?;
        let raw_eps: Vec<&OmniRlEpisode> = self.episodes.iter().map(|c| &c.episode).collect();
        let (init_ctx, init_ah) = self.pack_starting_batch(&raw_eps, &start_coords)?;
        let rollout_seed = mix_seed(&[self.cfg.seed, iter_idx as u64, 0x494D_4147]);
        self.engine_mut().reset_tensor_with_history(init_ctx, init_ah, Some(rollout_seed))?;

        // 2. Roll out B parallel trajectories of horizon H inside imagination under `no_grad`.
        //    - Step h == 0 reuses pre-cached episode features (zero perception passes).
        //    - Steps h >= 1 use `FuturePyramid` directly when `use_future_pyramid_features == true`
        //      (zero duplicate encoder + neck passes).
        //    - When `!self.scorer.needs_detections()` (pure neural reward), reward & done tensors
        //      stay device-resident across all H steps and download in ONE batched transfer alongside
        //      curiosity and target critic values after the horizon loop (eliminating H+ syncs).
        let sample_cfg = self.cfg.sample;
        let needs_dets = self.scorer.needs_detections();
        let uses_neural_rew = self.scorer.uses_neural_reward();
        let emit_future = needs_dets || self.cfg.use_future_pyramid_features;
        let mut step_feats: Vec<Tensor> = Vec::with_capacity(h + 1);
        let mut step_actions_disc: Vec<Vec<u32>> = Vec::with_capacity(h);
        let mut step_raw_u: Vec<Tensor> = Vec::with_capacity(h);
        let mut step_rewards: Vec<Vec<f32>> = Vec::with_capacity(h);
        let mut step_alives: Vec<Vec<f32>> = Vec::with_capacity(h);
        let mut deferred_rew_steps: Vec<Option<Tensor>> =
            if needs_dets { Vec::new() } else { Vec::with_capacity(h) };
        let mut deferred_done_steps: Vec<Option<Tensor>> =
            if needs_dets { Vec::new() } else { Vec::with_capacity(h) };

        {
            let _ng = no_grad();
            self.actor_critic.actor.eval();
            let mut cur_feats = root_feats.detach();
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
                        let pyr = omni.encoder.forward_neck_inputs(&c_last)?;
                        let neck = omni.neck.forward_from_inputs(&pyr)?;
                        drop(pyr);
                        Ok(Some(neck.n3.detach()))
                    })?
                } else {
                    None
                }
            } else {
                None
            };

            for _step_h in 0..h {
                step_feats.push(cur_feats.clone());
                let dist = with_autocast(false, || self.actor_critic.forward_actor(&cur_feats))?;
                let (actions, raw_u) = dist.sample_actions_with_raw(&self.action_space, &mut self.rng)?;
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

                let step_out =
                    self.engine_mut().step_batch_latents_with_options(&actions, &sample_cfg, emit_future)?;
                if needs_dets {
                    let active_scores = step_out.extract_active_scores(b, uses_neural_rew)?;
                    let fp = step_out.future_pyramid.as_ref().ok_or_else(|| {
                        OmniError::Invalid(
                            "OmniRlTrainer: object-centric objectives require FuturePyramid".into(),
                        )
                    })?;
                    let img_hw = future_pyramid_pixel_hw(fp, self.engine().omni_model())?;
                    let dets =
                        self.engine().decode_branch_detections(fp, &self.cfg.nms, self.cfg.iou_alpha)?;
                    let scored = self.scorer.score_batch(Some(&dets), img_hw, &active_scores.rewards)?;
                    step_rewards.push(scored.into_iter().map(|v| v as f32).collect());
                    step_alives.push(
                        active_scores
                            .alive_probs_f64
                            .into_iter()
                            .map(|v| (v as f32).clamp(0.0, 1.0))
                            .collect(),
                    );
                } else {
                    let step_b = step_out.batch_size();
                    if b > step_b {
                        return Err(OmniError::Invalid(format!(
                            "OmniRlTrainer: batch_size ({b}) > rollout batch_size ({step_b})"
                        )));
                    }
                    let rew_t = if uses_neural_rew {
                        match &step_out.reward_tensor {
                            Some(t) => {
                                check_wasm_gpu_readback(t.device(), "OmniRlTrainer::train_one_iteration")?;
                                if t.dims() != [step_b, 1] && t.dims() != [step_b] {
                                    return Err(OmniError::Invalid(format!(
                                        "BatchedOmniStep: reward_tensor shape {:?} != [{step_b}, 1] or [{step_b}]",
                                        t.dims()
                                    )));
                                }
                                let sub =
                                    if b == step_b { t.detach() } else { t.detach().narrow(0, 0, b)? };
                                Some(sub.contiguous()?.reshape([1, b])?)
                            }
                            None => None,
                        }
                    } else {
                        None
                    };
                    let done_t = match &step_out.done_logits {
                        Some(t) => {
                            check_wasm_gpu_readback(t.device(), "OmniRlTrainer::train_one_iteration")?;
                            if t.dims() != [step_b, 2] {
                                return Err(OmniError::Invalid(format!(
                                    "BatchedOmniStep: done_logits shape {:?} != [{step_b}, 2]",
                                    t.dims()
                                )));
                            }
                            let sub = if b == step_b { t.detach() } else { t.detach().narrow(0, 0, b)? };
                            Some(sub.contiguous()?.reshape([1, b, 2])?)
                        }
                        None => None,
                    };
                    deferred_rew_steps.push(rew_t);
                    deferred_done_steps.push(done_t);
                }

                cur_feats = if self.cfg.use_future_pyramid_features {
                    let fp = step_out.future_pyramid.as_ref().ok_or_else(|| {
                        OmniError::Invalid(
                            "OmniRlTrainer: use_future_pyramid_features requires FuturePyramid".into(),
                        )
                    })?;
                    let eng = self.engine();
                    let prev_n3_ref = eng.state().prev_n3.as_ref().or(prev_future_f3.as_ref());
                    let next_f = extract_rl_features_from_future_mode(
                        eng.omni_model(),
                        fp,
                        prev_n3_ref,
                        eng.state().memory.as_ref(),
                        feature_mode,
                    )?;
                    prev_future_f3 = Some(fp.f3.detach());
                    match_dtype(next_f.as_tensor(), DType::F32)?.detach()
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

        // 2b + 3. Queue deferred reward/done tensors, optional epistemic curiosity ensemble values,
        //         and slow-EMA target critic values V_target(s_0..=s_H) on device, then download ALL
        //         of them in ONE single `folo_gpu::download_many` submission!
        let want_per = self.cfg.prioritized_replay_alpha > 0.0;
        let want_curiosity = self.cfg.curiosity_beta > 0.0 && self.actor_critic.config().num_critics >= 2;
        let (
            rew_cat_opt,
            done_cat_opt,
            curiosity_dev_opt,
            v_packed_dev,
            target_q_all_flat,
            q_num_actions_opt,
        ) = {
            let _ng = no_grad();
            let rew_cat = cat_optional_steps(&deferred_rew_steps)?;
            let done_cat = cat_optional_steps(&deferred_done_steps)?;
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
            (rew_cat, done_cat, curiosity_dev, v_packed, q_flat, q_na)
        };

        let mut to_download: Vec<&Tensor> = Vec::with_capacity(4);
        let rew_dl_idx = rew_cat_opt.as_ref().map(|t| {
            let idx = to_download.len();
            to_download.push(t);
            idx
        });
        let done_dl_idx = done_cat_opt.as_ref().map(|t| {
            let idx = to_download.len();
            to_download.push(t);
            idx
        });
        let cur_dl_idx = curiosity_dev_opt.as_ref().map(|(_, t)| {
            let idx = to_download.len();
            to_download.push(t);
            idx
        });
        let v_dl_idx = to_download.len();
        to_download.push(&v_packed_dev);

        let downloaded = download_tensors_batched(dev, &to_download)?;

        if !needs_dets {
            let rew_vals = match rew_dl_idx {
                Some(idx) => Some(host_tensor_to_f32_vec(&downloaded[idx])?),
                None => None,
            };
            let done_vals = match done_dl_idx {
                Some(idx) => Some(host_tensor_to_f32_vec(&downloaded[idx])?),
                None => None,
            };
            let mut rew_row_cursor = 0usize;
            let mut done_row_cursor = 0usize;
            let zero_rewards = vec![0.0f32; b];
            for step_h in 0..h {
                let decoded_rewards: Vec<f32> = if deferred_rew_steps[step_h].is_some() {
                    let slice = &rew_vals.as_ref().expect("rew downloaded")
                        [rew_row_cursor * b..(rew_row_cursor + 1) * b];
                    rew_row_cursor += 1;
                    let mut out = Vec::with_capacity(b);
                    for (branch, &raw) in slice.iter().enumerate() {
                        if !raw.is_finite() {
                            return Err(OmniError::Invalid(format!(
                                "BatchedOmniStep: branch {branch} non-finite symlog reward ({raw})"
                            )));
                        }
                        let decoded = symexp_f32(raw);
                        if !decoded.is_finite() {
                            return Err(OmniError::Invalid(format!(
                                "BatchedOmniStep: branch {branch} symexp({raw}) overflowed"
                            )));
                        }
                        out.push(decoded);
                    }
                    out
                } else {
                    zero_rewards.clone()
                };
                let scored = self.scorer.score_batch(None, [0, 0], &decoded_rewards)?;
                step_rewards.push(scored.into_iter().map(|v| v as f32).collect());

                let alives: Vec<f32> = if deferred_done_steps[step_h].is_some() {
                    let slice = &done_vals.as_ref().expect("done downloaded")
                        [done_row_cursor * 2 * b..(done_row_cursor + 1) * 2 * b];
                    done_row_cursor += 1;
                    let mut out = Vec::with_capacity(b);
                    for &[l0, l1] in slice.as_chunks::<2>().0 {
                        let (_, pa) =
                            done_and_alive_probs_f64(l0, l1, "BatchedOmniStep::extract_active_scores")?;
                        out.push((pa as f32).clamp(0.0, 1.0));
                    }
                    out
                } else {
                    vec![1.0f32; b]
                };
                step_alives.push(alives);
            }
        }

        if let (Some((k, _)), Some(idx)) = (&curiosity_dev_opt, cur_dl_idx) {
            let flat_vals = downloaded[idx].to_vec::<f32>()?;
            self.apply_epistemic_curiosity_bonus(*k, &flat_vals, &step_alives, &mut step_rewards, h, b);
        }

        let v_packed_vec = downloaded[v_dl_idx].to_vec::<f32>()?;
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
        let surv_weights = compute_survival_weights(&step_alives, self.cfg.gamma)?;

        // 3b. Update per-episode & per-transition prioritized replay weights from root TD errors
        //     (`|G_0 - Q_target(s_0, a_0)|` for Q-critics, `|G_0 - V_target(s_0)|` for V-critics).
        if want_per {
            for (bi, &(ep_idx, t)) in start_coords.iter().enumerate() {
                let pred = if let Some((ref rq, num_actions)) = root_q_target {
                    let a0 = step_actions_disc[0][bi] as usize;
                    rq[bi * num_actions + a0]
                } else {
                    bootstrap_values[0][bi]
                };
                let td_err = (f64::from(lambda_returns[0][bi]) - f64::from(pred)).abs() as f32;
                self.episodes[ep_idx].update_priority(t, td_err);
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
        let mut flat_adv =
            self.actor_critic.return_normalizer.normalize_advantages(&flat_returns, &flat_v_target)?;
        if self.cfg.normalize_advantage_std {
            whiten_in_place(&mut flat_adv);
        }

        let returns_t = to_dev_1d(flat_returns, dev)?;
        let v_target_t = to_dev_1d(flat_v_target, dev)?;
        let weights_t = to_dev_1d(flat_weights, dev)?;
        let adv_t = to_dev_1d(flat_adv, dev)?;

        let flat_disc_idx = if !step_actions_disc.is_empty() {
            let flat: Vec<u32> = step_actions_disc.iter().flat_map(|v| v.iter().copied()).collect();
            let n = flat.len();
            let mut t = Tensor::from_vec(flat, [n, 1])?;
            if !dev.is_cpu() {
                t = t.to_device(dev)?;
            }
            Some(t)
        } else {
            None
        };
        let flat_raw_u = if !step_raw_u.is_empty() { Some(Tensor::cat(&step_raw_u, 0)?) } else { None };

        // 3c. Optional periodic MPC expert distillation on sampled root states.
        let mpc_distill_batch = if self.cfg.mpc_distill_weight > 0.0
            && self.cfg.mpc_distill_planner.is_some()
            && iter_idx.is_multiple_of(self.cfg.mpc_distill_every)
        {
            Some(self.sample_mpc_distill_batch(&start_coords, &step_feats[0], iter_idx)?)
        } else {
            None
        };

        // 4. Critic Update (V-critic or Q-critic, multi-epoch reuse, slow-EMA reg, offline TD(λ)).
        self.actor_critic.critics.train();
        if let Some(ref qc) = self.actor_critic.q_critics {
            qc.train();
        }
        let offline_batch = if self.cfg.offline_critic_weight > 0.0 {
            sample_offline_critic_batch(
                &self.episodes,
                &self.actor_critic,
                b,
                self.cfg.gamma,
                self.cfg.lambda,
                dev,
                &mut self.rng,
            )?
        } else {
            None
        };
        let (critic_loss_val, mean_critic_val, critic_ok) = self.step_critic(
            &imag_feats,
            flat_disc_idx.as_ref(),
            &returns_t,
            &v_target_t,
            target_q_all_flat.as_ref(),
            &weights_t,
            offline_batch.as_ref(),
        )?;

        // 5. Actor Update (Exact Discrete Expected-Q or PPO/REINFORCE + entropy + BC + MPC distill).
        self.actor_critic.actor.train();
        let bc_batch = if self.cfg.bc_weight > 0.0 {
            Some(sample_offline_bc_batch(&self.episodes, &self.actor_critic, b, dev, &mut self.rng)?)
        } else {
            None
        };
        let (actor_loss_val, entropy_val) = self.step_actor(
            &imag_feats,
            flat_disc_idx.as_ref(),
            flat_raw_u.as_ref(),
            &weights_t,
            &adv_t,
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
                let mut mean = 0.0f64;
                for m in 0..k {
                    mean += f64::from(flat_vals[m * hb + idx]);
                }
                mean *= inv_k;
                let mut var = 0.0f64;
                for m in 0..k {
                    let d = f64::from(flat_vals[m * hb + idx]) - mean;
                    var += d * d;
                }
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
                let (_, _, rh, rw) = ctx.dims4()?;
                let mem = init_memory(
                    engine.model(),
                    1,
                    [rh, rw],
                    dt,
                    dev,
                    "OmniRlTrainer::sample_mpc_distill_batch",
                )?;
                root_states.push(OmniRolloutState {
                    context: ctx,
                    action_history: ah,
                    memory: mem,
                    last_future: None,
                    prev_n3: None,
                    prev_n3_tag: None,
                    step: t as u64,
                    seed: mix_seed(&[self.cfg.seed, iter_idx as u64, i as u64, 0x4D50_4344]),
                    philox_counter: 0,
                });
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

/// Concatenate every present step tensor along dim 0 (promoting mismatched dtypes only if needed).
fn cat_optional_steps(steps: &[Option<Tensor>]) -> Result<Option<Tensor>> {
    let mut present: Vec<Tensor> = Vec::with_capacity(steps.len());
    for t in steps.iter().flatten() {
        if let Some(first) = present.first()
            && t.dtype() != first.dtype()
        {
            present.push(match_dtype(t, first.dtype())?);
        } else {
            present.push(t.clone());
        }
    }
    if present.is_empty() {
        Ok(None)
    } else if present.len() == 1 {
        Ok(present.pop())
    } else {
        Ok(Some(Tensor::cat(&present, 0)?))
    }
}

/// Download a heterogeneous list of small device tensors in ONE GPU→CPU submission when all live
/// on the same registered GPU context, falling back to per-tensor CPU copies otherwise.
fn download_tensors_batched(dev: Device, tensors: &[&Tensor]) -> Result<Vec<Tensor>> {
    if tensors.is_empty() {
        return Ok(Vec::new());
    }
    if !dev.is_cpu()
        && tensors.iter().all(|t| t.device() == dev)
        && let Some(ctx) = folo_gpu::context_for(dev)
    {
        return Ok(folo_gpu::download_many(&ctx, tensors)?);
    }
    let mut out = Vec::with_capacity(tensors.len());
    for t in tensors {
        out.push(if t.device().is_cpu() { (*t).clone() } else { t.to_device(Device::Cpu)? });
    }
    Ok(out)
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
