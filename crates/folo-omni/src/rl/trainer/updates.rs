//! Critic (`V(s)` and discrete `Q(s, a)`) and Actor (Exact Discrete Expected-Q Soft PG,
//! PPO-clipped trust region, vanilla PG, BC anchor, and MPC distillation) gradient steps for
//! [`super::OmniRlTrainer`].

use folo_core::{Tensor, no_grad, with_autocast};
use folo_data::world::Action;
use folo_nn::amp::GradScaler;
use folo_nn::optim::{GradAccumulator, Optimizer};

use crate::engine::OmniModel;
use crate::error::{OmniError, Result};
use crate::model::fast_infer::host_tensor_to_f32_vec;
use crate::planner::deferred::download_many_to_host;
use crate::train::window::unscale_and_read;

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

/// Loss and metric of one optimizer step, and whether the parameters changed.
struct StepOutcome {
    loss: f32,
    /// `0.0` when the step reports no metric.
    metric: f32,
    applied: bool,
}

/// Backpropagate `loss`, freeing its graph, and update the parameters if the loss and every gradient are
/// finite.
///
/// A GPU waits once: `loss` and the detached scalar `metric` are read with the finite flag of the unscaled
/// gradients. The CPU reads the loss first and skips the backward pass of a non-finite one.
fn step_accum_opt(
    mut loss: Tensor,
    metric: Option<Tensor>,
    scaler: Option<&mut GradScaler>,
    acc: &mut GradAccumulator,
    opt: &mut impl Optimizer,
    grad_clip: f32,
) -> Result<StepOutcome> {
    let (device, reported) = (loss.device(), loss.detach());
    let scalars: Vec<&Tensor> = [&reported].into_iter().chain(metric.as_ref()).collect();
    let read = |host: Vec<Tensor>| -> Result<(f32, f32)> {
        let mut values = host.iter().map(|t| -> Result<f32> { Ok(host_tensor_to_f32_vec(t)?[0]) });
        Ok((values.next().expect("loss")?, values.next().transpose()?.unwrap_or(0.0)))
    };
    let result = (|| -> Result<StepOutcome> {
        let early = device.is_cpu().then(|| read(download_many_to_host(&scalars)?)).transpose()?;
        let (scale, inv_scale) =
            scaler.as_deref().map_or((None, 1.0), |sc| (Some(sc.scale() as f32), sc.inv_scale()));
        if early.is_none_or(|(value, _)| value.is_finite()) {
            if let Some(scale) = scale {
                loss = loss.mul_scalar(scale)?;
            }
            acc.add_owned(loss.backward_consuming()?)?;
        }
        let clip = f64::from(grad_clip);
        let ((loss, metric), applied) = match unscale_and_read(acc, device, inv_scale, clip, &scalars)? {
            Some((host, finite)) => {
                let values = read(host)?;
                (values, values.0.is_finite() && finite)
            }
            None => {
                let values = match early {
                    Some(values) => values,
                    None => read(download_many_to_host(&scalars)?)?,
                };
                (values, values.0.is_finite() && acc.unscale_clip(inv_scale, clip)?)
            }
        };
        if let Some(scaler) = scaler {
            scaler.update(!applied);
        }
        if applied {
            opt.step(acc)?;
        }
        Ok(StepOutcome { loss, metric, applied })
    })();
    acc.zero();
    result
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
        policy_probs: Option<&Tensor>,
        offline_batch: Option<&OfflineCriticBatch>,
    ) -> Result<(f32, f32, bool)> {
        let use_q = self.actor_critic.config().use_q_critic;
        let epochs = self.cfg.ppo_epochs;
        let mut last_loss_val = 0.0f32;
        let mut last_mean_val = 0.0f32;
        let mut any_ok = false;

        let w_all = if use_q && self.cfg.critic_slow_reg > 0.0 && q_target_all_flat.is_some() {
            let hb = imag_feats.dims()[0];
            let na = self.actor_critic.q_critics.as_ref().expect("q_critics active").num_actions();
            Some(weights_t.reshape([hb, 1])?.broadcast_to([hb, na])?.contiguous()?.reshape([hb * na])?)
        } else {
            None
        };

        for epoch in 0..epochs {
            let is_last_epoch = epoch + 1 == epochs;
            let mut mean_value = None;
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
                    let (td_logits, reg_spec) = if let Some(a_idx) = act_idx {
                        let (hb, na, nb) = logits.dims3()?;
                        let taken = self.actor_critic.gather_action_q_logits(logits, a_idx)?;
                        let reg = (self.cfg.critic_slow_reg > 0.0)
                            .then(|| q_target_all_flat.zip(w_all.as_ref()))
                            .flatten()
                            .map(|(qt, wf)| Ok::<_, OmniError>((logits.reshape([hb * na, nb])?, qt, wf)))
                            .transpose()?;
                        (taken, reg)
                    } else {
                        let reg = (self.cfg.critic_slow_reg > 0.0).then_some((
                            logits.clone(),
                            v_target_t,
                            weights_t,
                        ));
                        (logits.clone(), reg)
                    };
                    let mut k_loss =
                        self.actor_critic.twohot_loss_from_logits(&td_logits, returns_t, Some(weights_t))?;
                    if let Some((reg_logits, reg_tgt, reg_w)) = reg_spec {
                        let reg =
                            self.actor_critic.twohot_loss_from_logits(&reg_logits, reg_tgt, Some(reg_w))?;
                        k_loss = k_loss.add(&reg.mul_scalar(self.cfg.critic_slow_reg)?)?;
                    }
                    per_critic.push(k_loss);

                    if is_last_epoch {
                        let _ng = no_grad();
                        if use_q {
                            let probs = policy_probs.expect("policy probabilities for Q critics");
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
                    mean_value = Some(self.actor_critic.aggregate_values(&decoded_vs)?.mean_all()?);
                }

                let mut total = mean_tensors(per_critic)?;
                if let Some(off) = offline_batch {
                    let (off_logits, off_acts) = if use_q {
                        let acts = off.discrete_actions.as_ref().ok_or_else(|| {
                            OmniError::Invalid(
                                "OmniRlTrainer::step_critic: missing offline discrete actions for Q-critic"
                                    .into(),
                            )
                        })?;
                        (self.actor_critic.forward_q_critic_logits(&off.feats)?, Some(acts))
                    } else {
                        (self.actor_critic.forward_critic_logits(&off.feats)?, None)
                    };
                    let off_losses = off_logits
                        .iter()
                        .map(|l| {
                            let pred = match off_acts {
                                Some(a) => self.actor_critic.gather_action_q_logits(l, a)?,
                                None => l.clone(),
                            };
                            self.actor_critic.twohot_loss_from_logits(&pred, &off.targets, None)
                        })
                        .collect::<Result<Vec<_>>>()?;
                    total =
                        total.add(&mean_tensors(off_losses)?.mul_scalar(self.cfg.offline_critic_weight)?)?;
                }
                Ok(total)
            })?;

            let step = step_accum_opt(
                loss_tensor,
                mean_value,
                self.critic_scaler.as_mut(),
                &mut self.critic_acc,
                &mut self.critic_opt,
                self.cfg.grad_clip,
            )?;
            (last_loss_val, last_mean_val) = (step.loss, step.metric);
            any_ok |= step.applied;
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
        policy_probs: Option<&Tensor>,
        signal: &ActorSignal,
        bc_batch: Option<&(Tensor, Vec<Action>)>,
        mpc_distill_batch: Option<&(Tensor, Vec<Action>)>,
    ) -> Result<(f32, f32)> {
        let use_q = self.actor_critic.config().use_q_critic;
        let ppo_epochs = self.cfg.ppo_epochs;
        let ppo_clip = self.cfg.ppo_clip_eps;
        let return_scale = self.actor_critic.return_normalizer.scale();

        let q_values_det = use_q
            .then(|| -> Result<Tensor> {
                let _ng = no_grad();
                with_autocast(false, || Ok(self.actor_critic.predict_q_values(imag_feats)?.detach()))
            })
            .transpose()?;
        // The rollout policy is the actor before its first update, which is the policy of the first epoch.
        let want_old_log_probs = !use_q && (ppo_clip > 0.0 || signal.ranking.is_some());
        let mut old_log_probs: Option<Tensor> = None;

        let guidance = self
            .relation_prior
            .as_ref()
            .map(|prior| prior.targets(imag_feats, self.cfg.batch_size))
            .transpose()?;
        let mut last_loss_val = 0.0f32;
        let mut last_ent_val = 0.0f32;

        for epoch in 0..ppo_epochs {
            let is_last_epoch = epoch + 1 == ppo_epochs;
            let mut mean_entropy = None;
            let loss_tensor = with_autocast(false, || -> Result<Tensor> {
                let dist = self.actor_critic.forward_actor(imag_feats)?;
                let mut total = if use_q {
                    let q_vals = q_values_det.as_ref().expect("q_values cached");
                    let (q_loss, ent_mean) = expected_q_actor_loss(
                        &dist,
                        q_vals,
                        policy_probs,
                        return_scale,
                        self.cfg.entropy_coef,
                        ppo_clip,
                        self.cfg.normalize_advantage_std,
                        Some(weights_t),
                    )?;
                    mean_entropy = is_last_epoch.then_some(ent_mean);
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
                        mean_entropy = Some(ent.detach().mean_all()?);
                    }
                    // Subtracting the rollout log density cancels the squash Jacobian
                    // and action bounds even when the mean is far from zero.
                    let relative = want_old_log_probs
                        .then(|| log_probs.sub(old_log_probs.get_or_insert_with(|| log_probs.detach())))
                        .transpose()?;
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

            let step = step_accum_opt(
                loss_tensor,
                mean_entropy,
                None,
                &mut self.actor_acc,
                &mut self.actor_opt,
                self.cfg.grad_clip,
            )?;
            (last_loss_val, last_ent_val) = (step.loss, step.metric);
        }

        Ok((last_loss_val, last_ent_val))
    }
}

#[cfg(test)]
mod tests {
    use folo_core::{Device, Tensor};
    use folo_nn::amp::GradScaler;
    use folo_nn::optim::{AdamW, GradAccumulator, Optimizer, ParamGroup};

    use super::{StepOutcome, step_accum_opt};
    use crate::test_util::{private_gpu_with, tensor_bits};

    fn on(values: &[f32], dev: Device) -> Tensor {
        Tensor::from_slice(values, [values.len()]).unwrap().to_device(dev).unwrap()
    }

    /// Two parameters with the loss `mean((a * x)^2) + sum(sqrt(b))` and the metric `mean(a^2)`.
    struct Problem {
        params: [Tensor; 2],
        acc: GradAccumulator,
        opt: AdamW,
        scaler: Option<GradScaler>,
    }

    impl Problem {
        fn new(dev: Device, b: f32, amp: bool) -> Self {
            let params = [on(&[0.5, -1.25, 2.0], dev), on(&[b, 4.0], dev)].map(Tensor::requires_grad_);
            let named = params.iter().enumerate().map(|(i, p)| (format!("p{i}"), p.clone())).collect();
            let group = ParamGroup::new("all", named);
            Self {
                acc: GradAccumulator::new(&params),
                opt: AdamW::new(vec![group]).unwrap(),
                scaler: amp.then(GradScaler::new),
                params,
            }
        }

        fn loss(&self, x: f32) -> (Tensor, Tensor) {
            let [a, b] = &self.params;
            let square = a.mul_scalar(x).unwrap().square().unwrap().mean_all().unwrap();
            let loss = square.add(&b.sqrt().unwrap().sum_all().unwrap()).unwrap();
            (loss, a.detach().square().unwrap().mean_all().unwrap())
        }

        fn step(&mut self, x: f32, clip: f32) -> StepOutcome {
            let (loss, metric) = self.loss(x);
            let scaler = self.scaler.as_mut();
            step_accum_opt(loss, Some(metric), scaler, &mut self.acc, &mut self.opt, clip).unwrap()
        }

        /// The same step with a kept graph, copied gradients and one readback per value.
        fn reference(&mut self, x: f32, clip: f32) -> StepOutcome {
            let (loss, metric) = self.loss(x);
            let read = |t: &Tensor| t.to_device(Device::Cpu).unwrap().item::<f32>().unwrap();
            let (value, metric) = (read(&loss.detach()), read(&metric));
            let mut applied = value.is_finite();
            if applied {
                let scale = self.scaler.as_ref().map(|s| s.scale() as f32);
                let scaled = scale.map_or(loss.clone(), |s| loss.mul_scalar(s).unwrap());
                self.acc.add(&scaled.backward().unwrap()).unwrap();
                let inv = self.scaler.as_ref().map_or(1.0, GradScaler::inv_scale);
                applied = self.acc.unscale_clip(inv, f64::from(clip)).unwrap();
            }
            if let Some(scaler) = &mut self.scaler {
                scaler.update(!applied);
            }
            if applied {
                self.opt.step(&self.acc).unwrap();
            }
            self.acc.zero();
            StepOutcome { loss: value, metric, applied }
        }

        fn state(&self) -> (Vec<Vec<u32>>, Option<(f64, u64)>) {
            let scaler = self.scaler.as_ref().map(|s| (s.scale(), s.skipped_steps()));
            (self.params.iter().map(tensor_bits).collect(), scaler)
        }
    }

    #[test]
    fn one_wait_step_matches_separate_readbacks_and_rejects_bad_values() {
        let gpu = private_gpu_with(248, None);
        let devices = [Some(Device::Cpu), gpu.as_ref().map(|(dev, _)| *dev)];
        for dev in devices.into_iter().flatten() {
            for (clip, amp) in [(0.0, false), (0.0, true), (0.05, false), (0.05, true), (1e6, true)] {
                // b = 1 steps with a finite loss, a NaN loss and a finite loss again. b = 0 keeps the loss
                // finite, but sqrt at zero makes the gradient of every step infinite.
                for (b, xs) in [(1.0, [0.7, f32::NAN, -1.1]), (0.0, [0.7, 0.2, -1.1])] {
                    let (mut p, mut q) = (Problem::new(dev, b, amp), Problem::new(dev, b, amp));
                    for x in xs {
                        let waits = || {
                            gpu.as_ref().map_or(0, |(_, ctx)| {
                                let w = ctx.work_stats();
                                w.spin_waits + w.blocked_waits
                            })
                        };
                        let before = waits();
                        let got = p.step(x, clip);
                        // A download that has already arrived counts as no wait.
                        assert!(waits() - before <= u64::from(!dev.is_cpu()), "{dev:?}");
                        let want = q.reference(x, clip);
                        let label = format!("{dev:?} clip {clip} amp {amp} b {b} x {x}");
                        assert_eq!(got.applied, want.applied, "{label}");
                        assert_eq!(got.applied, x.is_finite() && b > 0.0, "{label}");
                        assert_eq!(got.loss.to_bits(), want.loss.to_bits(), "{label}");
                        assert_eq!(got.metric.to_bits(), want.metric.to_bits(), "{label}");
                        assert_eq!(p.state(), q.state(), "{label}");
                        assert!(!p.acc.has_grads(), "{label}");
                    }
                }
            }
        }
    }
}
