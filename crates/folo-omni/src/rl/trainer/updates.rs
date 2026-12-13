//! Critic (`V(s)` and discrete `Q(s, a)`) and Actor (Exact Discrete Expected-Q Soft PG,
//! PPO-clipped trust region, vanilla PG, BC anchor, and MPC distillation) gradient steps for
//! [`super::OmniRlTrainer`].

use folo_core::{Device, Tensor, no_grad, with_autocast};
use folo_data::world::Action;
use folo_nn::amp::GradScaler;
use folo_nn::optim::{GradAccumulator, Optimizer};

use crate::engine::OmniModel;
use crate::error::{OmniError, Result};

use super::super::episodes::OfflineCriticBatch;
use super::super::model::expected_q_actor_loss;
use super::{OmniRlTrainer, ranking};

pub(super) struct ActorSignal {
    /// Present for V critics. Q critics use the exact policy expectation.
    pub advantages: Option<Tensor>,
    pub ranking: Option<(Tensor, usize)>,
}

impl ActorSignal {
    /// Keep a weak long-horizon objective when comparing the sampled actions.
    fn with_ranking(&self, base: Tensor, scores: impl FnOnce() -> Result<Tensor>) -> Result<Tensor> {
        let Some((targets, group)) = &self.ranking else { return Ok(base) };
        let rank = ranking::loss(&scores()?, targets, *group)?;
        Ok(rank.add(&base.mul_scalar(0.05)?)?)
    }
}

fn scalar_to_f32(t: &Tensor) -> Result<f32> {
    let cpu = if t.device().is_cpu() { t.clone() } else { t.to_device(Device::Cpu)? };
    Ok(cpu.item::<f32>()?)
}

fn step_accum_opt(
    loss: &Tensor,
    finite_loss: bool,
    scaler: Option<&mut GradScaler>,
    acc: &mut GradAccumulator,
    opt: &mut impl Optimizer,
    grad_clip: f32,
) -> Result<bool> {
    let res = (|| -> Result<bool> {
        if finite_loss {
            let scaled = match scaler.as_deref() {
                Some(sc) => loss.mul_scalar(sc.scale() as f32)?,
                None => loss.clone(),
            };
            acc.add(&scaled.backward()?)?;
        }
        let clip = f64::from(grad_clip);
        let finite = if let Some(sc) = scaler {
            let ok = finite_loss && acc.unscale_clip(sc.inv_scale(), clip)?;
            sc.update(!ok);
            ok
        } else {
            finite_loss && acc.unscale_clip(1.0, clip)?
        };
        if finite {
            opt.step(acc)?;
        }
        Ok(finite)
    })();
    acc.zero();
    res
}

fn mean_tensors(list: Vec<Tensor>) -> Result<Tensor> {
    let n = list.len() as f32;
    let mut it = list.into_iter();
    let first = it.next().expect("num_critics >= 1");
    let acc = it.try_fold(first, |a, t| a.add(&t))?;
    Ok(acc.div_scalar(n)?)
}

impl<M: OmniModel> OmniRlTrainer<M> {
    fn sampled_log_probs(
        &self,
        dist: &super::super::model::OmniPolicyDist,
        flat_disc_idx: Option<&Tensor>,
        flat_raw_u: Option<&Tensor>,
    ) -> Result<Tensor> {
        match (flat_disc_idx, flat_raw_u) {
            (Some(idx), None) => dist.log_prob_discrete(idx),
            (None, Some(raw_u)) => dist.log_prob_continuous_raw(raw_u, &self.action_space),
            _ => Err(OmniError::Invalid(
                "OmniRlTrainer::step_actor: inconsistent sampled action representation".into(),
            )),
        }
    }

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

        let policy_probs_det = if use_q {
            let _ng = no_grad();
            Some(with_autocast(false, || self.actor_critic.forward_actor(imag_feats)?.discrete_probs())?)
        } else {
            None
        };
        let w_all = if use_q && self.cfg.critic_slow_reg > 0.0 && q_target_all_flat.is_some() {
            let hb = imag_feats.dims()[0];
            let na = self.actor_critic.q_critics.as_ref().expect("q_critics active").num_actions();
            Some(weights_t.reshape([hb, 1])?.broadcast_to([hb, na])?.contiguous()?.reshape([hb * na])?)
        } else {
            None
        };

        for epoch in 0..epochs {
            let is_last_epoch = epoch + 1 == epochs;
            let mut mean_val_out = 0.0f32;
            let loss_tensor = with_autocast(self.cfg.amp, || -> Result<Tensor> {
                let logits_list = if use_q {
                    self.actor_critic.forward_q_critic_logits(imag_feats)?
                } else {
                    self.actor_critic.forward_critic_logits(imag_feats)?
                };
                let act_idx = if use_q {
                    Some(flat_disc_idx.ok_or_else(|| {
                        OmniError::Invalid(
                            "OmniRlTrainer::step_critic: missing discrete action indices for Q-critic".into(),
                        )
                    })?)
                } else {
                    None
                };

                let mut per_critic = Vec::with_capacity(logits_list.len());
                let mut decoded_vs =
                    if is_last_epoch { Vec::with_capacity(logits_list.len()) } else { Vec::new() };

                for logits in &logits_list {
                    let k_loss = if let Some(a_idx) = act_idx {
                        let (hb, na, nb) = logits.dims3()?;
                        let taken = self.actor_critic.gather_action_q_logits(logits, a_idx)?;
                        let td =
                            self.actor_critic.twohot_loss_from_logits(&taken, returns_t, Some(weights_t))?;
                        if self.cfg.critic_slow_reg > 0.0
                            && let (Some(qt_flat), Some(w_flat)) = (q_target_all_flat, w_all.as_ref())
                        {
                            let reg = self.actor_critic.twohot_loss_from_logits(
                                &logits.reshape([hb * na, nb])?,
                                qt_flat,
                                Some(w_flat),
                            )?;
                            td.add(&reg.mul_scalar(self.cfg.critic_slow_reg)?)?
                        } else {
                            td
                        }
                    } else {
                        let td =
                            self.actor_critic.twohot_loss_from_logits(logits, returns_t, Some(weights_t))?;
                        if self.cfg.critic_slow_reg > 0.0 {
                            let reg = self.actor_critic.twohot_loss_from_logits(
                                logits,
                                v_target_t,
                                Some(weights_t),
                            )?;
                            td.add(&reg.mul_scalar(self.cfg.critic_slow_reg)?)?
                        } else {
                            td
                        }
                    };
                    per_critic.push(k_loss);

                    if is_last_epoch {
                        let _ng = no_grad();
                        if use_q {
                            let probs = policy_probs_det.as_ref().expect("policy probs cached");
                            let q_dec = self.actor_critic.decode_q_critic_logits(&logits.detach())?;
                            decoded_vs.push(with_autocast(false, || -> Result<_> {
                                Ok(probs.mul(&q_dec)?.sum(1, false)?)
                            })?);
                        } else {
                            decoded_vs.push(self.actor_critic.decode_critic_logits(&logits.detach())?);
                        }
                    }
                }

                if is_last_epoch {
                    let _ng = no_grad();
                    mean_val_out =
                        scalar_to_f32(&self.actor_critic.aggregate_values(&decoded_vs)?.mean_all()?)?;
                }

                let mut total = mean_tensors(per_critic)?;
                if let Some(off) = offline_batch {
                    let off_losses = if use_q {
                        let off_acts = off.discrete_actions.as_ref().ok_or_else(|| {
                            OmniError::Invalid(
                                "OmniRlTrainer::step_critic: missing offline discrete actions for Q-critic"
                                    .into(),
                            )
                        })?;
                        self.actor_critic
                            .forward_q_critic_logits(&off.feats)?
                            .iter()
                            .map(|ql| {
                                let taken = self.actor_critic.gather_action_q_logits(ql, off_acts)?;
                                self.actor_critic.twohot_loss_from_logits(&taken, &off.targets, None)
                            })
                            .collect::<Result<Vec<_>>>()?
                    } else {
                        self.actor_critic
                            .forward_critic_logits(&off.feats)?
                            .iter()
                            .map(|l| self.actor_critic.twohot_loss_from_logits(l, &off.targets, None))
                            .collect::<Result<Vec<_>>>()?
                    };
                    total =
                        total.add(&mean_tensors(off_losses)?.mul_scalar(self.cfg.offline_critic_weight)?)?;
                }
                Ok(total)
            })?;

            let loss_val = scalar_to_f32(&loss_tensor)?;
            let ok = step_accum_opt(
                &loss_tensor,
                loss_val.is_finite(),
                self.critic_scaler.as_mut(),
                &mut self.critic_acc,
                &mut self.critic_opt,
                self.cfg.grad_clip,
            )?;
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
        signal: &ActorSignal,
        bc_batch: Option<&(Tensor, Vec<Action>)>,
        mpc_distill_batch: Option<&(Tensor, Vec<Action>)>,
    ) -> Result<(f32, f32)> {
        let use_q = self.actor_critic.config().use_q_critic;
        let ppo_epochs = self.cfg.ppo_epochs;
        let ppo_clip = self.cfg.ppo_clip_eps;
        let return_scale = self.actor_critic.return_normalizer.scale();

        let (q_values_det, pi_old_det, old_log_probs_det) = {
            let _ng = no_grad();
            with_autocast(false, || -> Result<(Option<Tensor>, Option<Tensor>, Option<Tensor>)> {
                if use_q {
                    let q = self.actor_critic.predict_q_values(imag_feats)?.detach();
                    let pi_old = self.actor_critic.forward_actor(imag_feats)?.discrete_probs()?.detach();
                    Ok((Some(q), Some(pi_old), None))
                } else if ppo_clip > 0.0 || signal.ranking.is_some() {
                    let dist0 = self.actor_critic.forward_actor(imag_feats)?;
                    Ok((
                        None,
                        None,
                        Some(self.sampled_log_probs(&dist0, flat_disc_idx, flat_raw_u)?.detach()),
                    ))
                } else {
                    Ok((None, None, None))
                }
            })?
        };

        let guidance = self
            .relation_prior
            .as_ref()
            .map(|prior| prior.targets(imag_feats, self.cfg.batch_size))
            .transpose()?;
        let mut last_loss_val = 0.0f32;
        let mut last_ent_val = 0.0f32;

        for epoch in 0..ppo_epochs {
            let is_last_epoch = epoch + 1 == ppo_epochs;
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
                        mean_ent_out = scalar_to_f32(&ent_mean)?;
                    }
                    signal.with_ranking(q_loss, || {
                        dist.log_prob_discrete(flat_disc_idx.expect("discrete action indices for Q critics"))
                    })?
                } else {
                    let adv_t = signal.advantages.as_ref().expect("advantages for V critics");
                    let log_probs = self.sampled_log_probs(&dist, flat_disc_idx, flat_raw_u)?;
                    let entropy =
                        (self.cfg.entropy_coef > 0.0 || is_last_epoch).then(|| dist.entropy()).transpose()?;
                    if is_last_epoch && let Some(ref ent) = entropy {
                        let _ng = no_grad();
                        mean_ent_out = scalar_to_f32(&ent.detach().mean_all()?)?;
                    }
                    // Subtracting the rollout log density cancels the squash Jacobian
                    // and action bounds even when the mean is far from zero.
                    let relative = old_log_probs_det.as_ref().map(|old| log_probs.sub(old)).transpose()?;
                    let pg_loss = if ppo_clip > 0.0 {
                        let ratio =
                            relative.as_ref().expect("old policy for PPO").clamp(-20.0, 20.0)?.exp()?;
                        let surr1 = ratio.mul(adv_t)?;
                        let surr2 = ratio.clamp(1.0 - ppo_clip, 1.0 + ppo_clip)?.mul(adv_t)?;
                        weights_t.mul(&surr1.minimum(&surr2)?)?.mean_all()?.neg()?
                    } else {
                        weights_t.mul(adv_t)?.mul(&log_probs)?.mean_all()?.neg()?
                    };
                    let base = if self.cfg.entropy_coef > 0.0 {
                        let weighted_ent =
                            weights_t.mul(entropy.as_ref().expect("entropy computed"))?.mean_all()?;
                        pg_loss.sub(&weighted_ent.mul_scalar(self.cfg.entropy_coef)?)?
                    } else {
                        pg_loss
                    };
                    signal
                        .with_ranking(base, || Ok(relative.expect("rollout policy for continuous pairs")))?
                };

                if let Some(targets) = &guidance {
                    let loss = targets.loss(&dist)?;
                    total = total.add(&loss.mul_scalar(self.cfg.relation_weight)?)?;
                }
                for (batch_opt, w) in
                    [(bc_batch, self.cfg.bc_weight), (mpc_distill_batch, self.cfg.mpc_distill_weight)]
                {
                    if let Some((f, acts)) = batch_opt {
                        let nll = self
                            .actor_critic
                            .forward_actor(f)?
                            .log_prob_actions(acts, &self.action_space)?
                            .mean_all()?
                            .neg()?;
                        total = total.add(&nll.mul_scalar(w)?)?;
                    }
                }
                Ok(total)
            })?;

            let loss_val = scalar_to_f32(&loss_tensor)?;
            step_accum_opt(
                &loss_tensor,
                loss_val.is_finite(),
                None,
                &mut self.actor_acc,
                &mut self.actor_opt,
                self.cfg.grad_clip,
            )?;
            last_loss_val = loss_val;
            last_ent_val = mean_ent_out;
        }

        Ok((last_loss_val, last_ent_val))
    }
}
