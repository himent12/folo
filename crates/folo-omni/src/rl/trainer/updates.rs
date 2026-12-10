//! Critic (`V(s)` and discrete `Q(s, a)`) and Actor (Exact Discrete Expected-Q Soft PG,
//! PPO-clipped trust region, vanilla PG, BC anchor, and MPC distillation) gradient steps for
//! [`super::OmniRlTrainer`].

use folo_core::{Device, Tensor, no_grad, with_autocast};
use folo_data::world::Action;
use folo_nn::optim::Optimizer;

use crate::engine::OmniModel;
use crate::error::{OmniError, Result};

use super::super::episodes::OfflineCriticBatch;
use super::super::model::expected_q_actor_loss;
use super::OmniRlTrainer;

impl<M: OmniModel> OmniRlTrainer<M> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn step_critic(
        &mut self,
        imag_feats: &Tensor,
        flat_disc_idx: Option<&Tensor>,
        returns_t: &Tensor,
        v_target_t: &Tensor,
        q_target_all_flat: Option<&Tensor>,
        weights_t: &Tensor,
        offline_batch: Option<&OfflineCriticBatch>,
    ) -> Result<(f32, f32, bool)> {
        let use_q = self.actor_critic.config().use_q_critic;
        let epochs = self.cfg.ppo_epochs;
        let mut last_loss_val = 0.0f32;
        let mut last_mean_val = 0.0f32;
        let mut any_ok = false;

        // Cache detached policy probabilities and broadcast slow-reg weights once outside the epoch loop.
        let policy_probs_det = if use_q {
            let _ng = no_grad();
            Some(with_autocast(false, || self.actor_critic.forward_actor(imag_feats)?.discrete_probs())?)
        } else {
            None
        };
        let w_all = if use_q && self.cfg.critic_slow_reg > 0.0 && q_target_all_flat.is_some() {
            let hb = imag_feats.dims()[0];
            let num_actions = self.actor_critic.q_critics.as_ref().expect("q_critics active").num_actions();
            Some(
                weights_t
                    .reshape([hb, 1])?
                    .broadcast_to([hb, num_actions])?
                    .contiguous()?
                    .reshape([hb * num_actions])?,
            )
        } else {
            None
        };

        for epoch in 0..epochs {
            let is_last_epoch = epoch + 1 == epochs;
            let mut mean_val_out = 0.0f32;
            let loss_tensor = with_autocast(self.cfg.amp, || -> Result<Tensor> {
                if use_q {
                    let act_idx = flat_disc_idx.ok_or_else(|| {
                        OmniError::Invalid(
                            "OmniRlTrainer::step_critic: missing discrete action indices for Q-critic".into(),
                        )
                    })?;
                    let q_logits_list = self.actor_critic.forward_q_critic_logits(imag_feats)?;
                    let (hb, num_actions, num_bins) = q_logits_list[0].dims3()?;

                    let mut sum_loss: Option<Tensor> = None;
                    let mut decoded_vs =
                        if is_last_epoch { Vec::with_capacity(q_logits_list.len()) } else { Vec::new() };
                    let probs = policy_probs_det.as_ref().expect("policy probs cached for Q-critic");

                    for q_logits in &q_logits_list {
                        let taken_logits = self.actor_critic.gather_action_q_logits(q_logits, act_idx)?;
                        let td_loss = self.actor_critic.twohot_loss_from_logits(
                            &taken_logits,
                            returns_t,
                            Some(weights_t),
                        )?;
                        let k_loss = if self.cfg.critic_slow_reg > 0.0
                            && let (Some(qt_flat), Some(w_flat)) = (q_target_all_flat, w_all.as_ref())
                        {
                            let q_flat = q_logits.reshape([hb * num_actions, num_bins])?;
                            let reg =
                                self.actor_critic.twohot_loss_from_logits(&q_flat, qt_flat, Some(w_flat))?;
                            td_loss.add(&reg.mul_scalar(self.cfg.critic_slow_reg)?)?
                        } else {
                            td_loss
                        };
                        sum_loss = Some(match sum_loss {
                            Some(acc) => acc.add(&k_loss)?,
                            None => k_loss,
                        });

                        if is_last_epoch {
                            let _ng = no_grad();
                            let q_dec = self.actor_critic.decode_q_critic_logits(&q_logits.detach())?;
                            let v = with_autocast(false, || -> Result<Tensor> {
                                Ok(probs.mul(&q_dec)?.sum(1, false)?)
                            })?;
                            decoded_vs.push(v);
                        }
                    }

                    if is_last_epoch {
                        let _ng = no_grad();
                        let agg = self.actor_critic.aggregate_values(&decoded_vs)?;
                        let m = agg.mean_all()?;
                        let m_cpu = if m.device().is_cpu() { m } else { m.to_device(Device::Cpu)? };
                        mean_val_out = m_cpu.item::<f32>()?;
                    }

                    let mut total =
                        sum_loss.expect("num_critics >= 1").div_scalar(q_logits_list.len() as f32)?;

                    if let Some(off) = offline_batch {
                        let off_acts = off.discrete_actions.as_ref().ok_or_else(|| {
                            OmniError::Invalid(
                                "OmniRlTrainer::step_critic: missing offline discrete actions for Q-critic"
                                    .into(),
                            )
                        })?;
                        let off_q_logits = self.actor_critic.forward_q_critic_logits(&off.feats)?;
                        let mut off_sum: Option<Tensor> = None;
                        for q_logits in &off_q_logits {
                            let taken = self.actor_critic.gather_action_q_logits(q_logits, off_acts)?;
                            let l = self.actor_critic.twohot_loss_from_logits(&taken, &off.targets, None)?;
                            off_sum = Some(match off_sum {
                                Some(acc) => acc.add(&l)?,
                                None => l,
                            });
                        }
                        let off_mean =
                            off_sum.expect("num_critics >= 1").div_scalar(off_q_logits.len() as f32)?;
                        total = total.add(&off_mean.mul_scalar(self.cfg.offline_critic_weight)?)?;
                    }
                    Ok(total)
                } else {
                    let logits_list = self.actor_critic.forward_critic_logits(imag_feats)?;
                    let mut sum_loss: Option<Tensor> = None;
                    let mut decoded_vals =
                        if is_last_epoch { Vec::with_capacity(logits_list.len()) } else { Vec::new() };

                    for logits in &logits_list {
                        let td_loss =
                            self.actor_critic.twohot_loss_from_logits(logits, returns_t, Some(weights_t))?;
                        let k_loss = if self.cfg.critic_slow_reg > 0.0 {
                            let reg = self.actor_critic.twohot_loss_from_logits(
                                logits,
                                v_target_t,
                                Some(weights_t),
                            )?;
                            td_loss.add(&reg.mul_scalar(self.cfg.critic_slow_reg)?)?
                        } else {
                            td_loss
                        };
                        sum_loss = Some(match sum_loss {
                            Some(acc) => acc.add(&k_loss)?,
                            None => k_loss,
                        });
                        if is_last_epoch {
                            let _ng = no_grad();
                            decoded_vals.push(self.actor_critic.decode_critic_logits(&logits.detach())?);
                        }
                    }

                    if is_last_epoch {
                        let _ng = no_grad();
                        let agg = self.actor_critic.aggregate_values(&decoded_vals)?;
                        let m = agg.mean_all()?;
                        let m_cpu = if m.device().is_cpu() { m } else { m.to_device(Device::Cpu)? };
                        mean_val_out = m_cpu.item::<f32>()?;
                    }

                    let mut total =
                        sum_loss.expect("num_critics >= 1").div_scalar(logits_list.len() as f32)?;

                    if let Some(off) = offline_batch {
                        let off_logits = self.actor_critic.forward_critic_logits(&off.feats)?;
                        let mut off_sum: Option<Tensor> = None;
                        for logits in &off_logits {
                            let l = self.actor_critic.twohot_loss_from_logits(logits, &off.targets, None)?;
                            off_sum = Some(match off_sum {
                                Some(acc) => acc.add(&l)?,
                                None => l,
                            });
                        }
                        let off_mean =
                            off_sum.expect("num_critics >= 1").div_scalar(off_logits.len() as f32)?;
                        total = total.add(&off_mean.mul_scalar(self.cfg.offline_critic_weight)?)?;
                    }
                    Ok(total)
                }
            })?;

            let loss_cpu = if loss_tensor.device().is_cpu() {
                loss_tensor.clone()
            } else {
                loss_tensor.to_device(Device::Cpu)?
            };
            let loss_val = loss_cpu.item::<f32>()?;
            let finite_loss = loss_val.is_finite();

            let step_res = (|| -> Result<bool> {
                if finite_loss {
                    let scaled = match self.critic_scaler.as_ref() {
                        Some(sc) => loss_tensor.mul_scalar(sc.scale() as f32)?,
                        None => loss_tensor.clone(),
                    };
                    let grads = scaled.backward()?;
                    self.critic_acc.add(&grads)?;
                }
                let clip = f64::from(self.cfg.grad_clip);
                let finite = if let Some(ref mut sc) = self.critic_scaler {
                    let ok = finite_loss && self.critic_acc.unscale_clip(sc.inv_scale(), clip)?;
                    sc.update(!ok);
                    ok
                } else {
                    finite_loss && self.critic_acc.unscale_clip(1.0, clip)?
                };
                if finite {
                    self.critic_opt.step(&self.critic_acc)?;
                }
                Ok(finite)
            })();
            self.critic_acc.zero();
            let ok = step_res?;
            last_loss_val = loss_val;
            last_mean_val = mean_val_out;
            any_ok |= ok;
        }

        Ok((last_loss_val, last_mean_val, any_ok))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn step_actor(
        &mut self,
        imag_feats: &Tensor,
        flat_disc_idx: Option<&Tensor>,
        flat_raw_u: Option<&Tensor>,
        weights_t: &Tensor,
        adv_t: &Tensor,
        bc_batch: Option<&(Tensor, Vec<Action>)>,
        mpc_distill_batch: Option<&(Tensor, Vec<Action>)>,
    ) -> Result<(f32, f32)> {
        let use_q = self.actor_critic.config().use_q_critic;
        let ppo_epochs = self.cfg.ppo_epochs;
        let ppo_clip = self.cfg.ppo_clip_eps;
        let return_scale = self.actor_critic.return_normalizer.scale();

        // Snapshot behavior-policy quantities once before multi-epoch PPO / Expected-Q reuse.
        let (q_values_det, pi_old_det, old_log_probs_det) = {
            let _ng = no_grad();
            with_autocast(false, || -> Result<(Option<Tensor>, Option<Tensor>, Option<Tensor>)> {
                if use_q {
                    let q = self.actor_critic.predict_q_values(imag_feats)?.detach();
                    let pi_old = self.actor_critic.forward_actor(imag_feats)?.discrete_probs()?.detach();
                    Ok((Some(q), Some(pi_old), None))
                } else if ppo_clip > 0.0 {
                    let dist0 = self.actor_critic.forward_actor(imag_feats)?;
                    let lp0 = match (flat_disc_idx, flat_raw_u) {
                        (Some(idx), None) => dist0.log_prob_discrete(idx)?,
                        (None, Some(raw_u)) => dist0.log_prob_continuous_raw(raw_u, &self.action_space)?,
                        _ => {
                            return Err(OmniError::Invalid(
                                "OmniRlTrainer::step_actor: inconsistent sampled action representation"
                                    .into(),
                            ));
                        }
                    };
                    Ok((None, None, Some(lp0.detach())))
                } else {
                    Ok((None, None, None))
                }
            })?
        };

        let mut last_loss_val = 0.0f32;
        let mut last_ent_val = 0.0f32;

        for epoch in 0..ppo_epochs {
            let is_last_epoch = epoch + 1 == ppo_epochs;
            // Keep the compact Actor MLP in strict `F32` to match imagination action sampling
            // bit-for-bit and prevent F16 rounding drift on narrow continuous policy stds.
            let mut mean_ent_out = 0.0f32;
            let loss_tensor = with_autocast(false, || -> Result<Tensor> {
                let dist = self.actor_critic.forward_actor(imag_feats)?;
                let mut total = if use_q {
                    let q_vals = q_values_det.as_ref().expect("q_values cached");
                    let (q_loss, ent_mean) = expected_q_actor_loss(
                        &dist,
                        q_vals,
                        pi_old_det.as_ref(),
                        return_scale,
                        self.cfg.entropy_coef,
                        ppo_clip,
                        self.cfg.normalize_advantage_std,
                        Some(weights_t),
                    )?;
                    if is_last_epoch {
                        let _ng = no_grad();
                        let ent_cpu = if ent_mean.device().is_cpu() {
                            ent_mean
                        } else {
                            ent_mean.to_device(Device::Cpu)?
                        };
                        mean_ent_out = ent_cpu.item::<f32>()?;
                    }
                    q_loss
                } else {
                    let log_probs = match (flat_disc_idx, flat_raw_u) {
                        (Some(idx), None) => dist.log_prob_discrete(idx)?,
                        (None, Some(raw_u)) => dist.log_prob_continuous_raw(raw_u, &self.action_space)?,
                        _ => {
                            return Err(OmniError::Invalid(
                                "OmniRlTrainer::step_actor: inconsistent sampled action representation"
                                    .into(),
                            ));
                        }
                    };
                    let need_entropy = self.cfg.entropy_coef > 0.0 || is_last_epoch;
                    let entropy = if need_entropy { Some(dist.entropy()?) } else { None };
                    if is_last_epoch && let Some(ref ent) = entropy {
                        let _ng = no_grad();
                        let ent_mean = ent.detach().mean_all()?;
                        let ent_cpu = if ent_mean.device().is_cpu() {
                            ent_mean
                        } else {
                            ent_mean.to_device(Device::Cpu)?
                        };
                        mean_ent_out = ent_cpu.item::<f32>()?;
                    }

                    let pg_loss = if let Some(ref old_lp) = old_log_probs_det {
                        let ratio = log_probs.sub(old_lp)?.clamp(-20.0, 20.0)?.exp()?;
                        let surr1 = ratio.mul(adv_t)?;
                        let surr2 = ratio.clamp(1.0 - ppo_clip, 1.0 + ppo_clip)?.mul(adv_t)?;
                        weights_t.mul(&surr1.minimum(&surr2)?)?.mean_all()?.neg()?
                    } else {
                        weights_t.mul(adv_t)?.mul(&log_probs)?.mean_all()?.neg()?
                    };

                    if self.cfg.entropy_coef > 0.0 {
                        let weighted_ent =
                            weights_t.mul(entropy.as_ref().expect("entropy computed"))?.mean_all()?;
                        pg_loss.sub(&weighted_ent.mul_scalar(self.cfg.entropy_coef)?)?
                    } else {
                        pg_loss
                    }
                };

                if let Some((bc_feats, bc_actions)) = bc_batch {
                    let bc_dist = self.actor_critic.forward_actor(bc_feats)?;
                    let bc_nll =
                        bc_dist.log_prob_actions(bc_actions, &self.action_space)?.mean_all()?.neg()?;
                    total = total.add(&bc_nll.mul_scalar(self.cfg.bc_weight)?)?;
                }
                if let Some((distill_feats, distill_actions)) = mpc_distill_batch {
                    let d_dist = self.actor_critic.forward_actor(distill_feats)?;
                    let d_nll =
                        d_dist.log_prob_actions(distill_actions, &self.action_space)?.mean_all()?.neg()?;
                    total = total.add(&d_nll.mul_scalar(self.cfg.mpc_distill_weight)?)?;
                }
                Ok(total)
            })?;

            let loss_cpu = if loss_tensor.device().is_cpu() {
                loss_tensor.clone()
            } else {
                loss_tensor.to_device(Device::Cpu)?
            };
            let loss_val = loss_cpu.item::<f32>()?;
            let finite_loss = loss_val.is_finite();

            let step_res = (|| -> Result<()> {
                if finite_loss {
                    let grads = loss_tensor.backward()?;
                    self.actor_acc.add(&grads)?;
                }
                let clip = f64::from(self.cfg.grad_clip);
                let finite = finite_loss && self.actor_acc.unscale_clip(1.0, clip)?;
                if finite {
                    self.actor_opt.step(&self.actor_acc)?;
                }
                Ok(())
            })();
            self.actor_acc.zero();
            step_res?;
            last_loss_val = loss_val;
            last_ent_val = mean_ent_out;
        }

        Ok((last_loss_val, last_ent_val))
    }
}
