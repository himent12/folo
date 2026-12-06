//! Epoch training loop, microbatch forward/backward, optimizer step, Self-Forcing curriculum
//! schedule, and in-loop validation for [`WorldTrainer`].

use std::time::Instant;

use folo_api::{WorldEpoch, WorldEvent, WorldLoss, WorldStep};
use folo_data::world::SequenceBatch;
use folo_nn::io::BestState;
use folo_nn::{ModelEma, Module};

use super::{WorldTrainSummary, WorldTrainer};
use crate::codec::SpatialCodec;
use crate::error::{Result, WorldError};
use crate::eval::{WorldEvalConfig, WorldEvaluator};
use crate::flow::apply_context_noise;
use crate::model::LatentFlowWorldModel;
use crate::rollout::RolloutEngine;
use crate::train::batch::{apply_self_forcing, unpack_batch};
use crate::train::memory::{BpttOptions, compute_bptt_microbatch};

/// Compute the effective Self-Forcing probability for the current optimizer `step`.
///
/// - Returns `0.0` while `target_prob <= 0.0` or during linear warmup (`step < warmup_iters`).
/// - Returns `target_prob` immediately after warmup when `ramp_epochs == 0` (preserving bit-exact
///   existing behavior).
/// - When `ramp_epochs > 0`, linearly ramps from `0.0` at `step == warmup_iters` to `target_prob`
///   over `ramp_epochs * steps_per_epoch.max(1)` optimizer steps.
pub(super) fn effective_self_forcing_prob(
    step: u64,
    warmup_iters: u64,
    target_prob: f32,
    ramp_epochs: u32,
    steps_per_epoch: u64,
) -> f32 {
    if target_prob <= 0.0 || step < warmup_iters {
        return 0.0;
    }
    if ramp_epochs == 0 {
        return target_prob;
    }
    let ramp_steps = (ramp_epochs as u64).saturating_mul(steps_per_epoch.max(1));
    let post_warmup = step.saturating_sub(warmup_iters);
    if post_warmup >= ramp_steps {
        return target_prob;
    }
    let frac = (post_warmup as f64) / (ramp_steps as f64);
    ((target_prob as f64) * frac) as f32
}

impl WorldTrainer {
    /// Run one full training micro-batch + optimizer step directly (useful for tests & custom loops).
    ///
    /// For latent-space trainers (`self.vae().is_some()`), `batch.frames` must already be in the
    /// paired [`crate::WorldVae`]'s latent space with spatial dimensions `[H / downsample, W / downsample]`.
    pub fn step_batch(&mut self, batch: &SequenceBatch) -> Result<WorldLoss> {
        if let Some(ref vae) = self.vae {
            let ds = vae.spatial_downsample();
            let [w, h] = self.cfg.model.image_size;
            let (exp_h, exp_w) = ((h as usize) / ds, (w as usize) / ds);
            if batch.shape[2] != self.cfg.model.latent_channels
                || batch.shape[3] != exp_h
                || batch.shape[4] != exp_w
            {
                return Err(WorldError::Invalid(format!(
                    "step_batch: latent trainer expects [B, T, {}, {exp_h}, {exp_w}], got {:?}",
                    self.cfg.model.latent_channels, batch.shape
                )));
            }
        }
        let n = batch.len().max(1);
        let steps_per_epoch = self.source.batches_per_epoch().div_ceil(self.cfg.grad_accum_steps) as u64;
        let (loss, finite) = self.forward_backward_microbatch(batch, n as f32, 0, steps_per_epoch)?;
        self.apply_optimizer_step(n, finite)?;
        Ok(loss)
    }

    /// Run all remaining epochs (`start_epoch..cfg.epochs`).
    pub fn train(&mut self) -> Result<WorldTrainSummary> {
        let total_epochs = self.cfg.epochs;
        let batches_per_epoch = self.source.batches_per_epoch();
        let steps_per_epoch = batches_per_epoch.div_ceil(self.cfg.grad_accum_steps) as u64;
        let total_steps = (total_epochs as u64).saturating_mul(steps_per_epoch);

        let mut final_loss = WorldLoss { flow: 0.0, reward: 0.0, done: 0.0, total: 0.0 };
        let mut epochs_done = self.start_epoch;
        let mut stopped = false;

        if let Some(ref dir) = self.cfg.save_dir {
            std::fs::create_dir_all(dir.join("weights"))?;
        }

        for epoch in self.start_epoch..total_epochs {
            if self.is_stopped() {
                stopped = true;
                break;
            }
            let epoch_start = Instant::now();
            self.model.train();

            let mut sum_flow = 0.0f64;
            let mut sum_rew = 0.0f64;
            let mut sum_done = 0.0f64;
            let mut sum_total = 0.0f64;
            let mut epoch_samples = 0u64;

            let mut accum_in_window = 0usize;
            let mut window_samples = 0usize;
            let mut window_flow = 0.0f64;
            let mut window_rew = 0.0f64;
            let mut window_done = 0.0f64;
            let mut window_total = 0.0f64;
            let mut window_finite = true;
            let mut window_t0 = Instant::now();

            let iter = self.source.epoch(epoch);
            for (batch_idx, batch_res) in iter.enumerate() {
                if self.is_stopped() {
                    stopped = true;
                    break;
                }
                let batch = batch_res?;
                let b_n = batch.len();
                if b_n == 0 {
                    continue;
                }
                if accum_in_window == 0 {
                    window_t0 = Instant::now();
                }
                // Weight each microbatch by its sample count so short tail batches never overweight the window.
                let (bl, mb_finite) = self.forward_backward_microbatch(
                    &batch,
                    b_n as f32,
                    self.loader_prefix_offset,
                    steps_per_epoch,
                )?;
                let w = b_n as f64;
                sum_flow += bl.flow as f64 * w;
                sum_rew += bl.reward as f64 * w;
                sum_done += bl.done as f64 * w;
                sum_total += bl.total as f64 * w;
                epoch_samples += b_n as u64;

                window_flow += bl.flow as f64 * w;
                window_rew += bl.reward as f64 * w;
                window_done += bl.done as f64 * w;
                window_total += bl.total as f64 * w;
                window_samples += b_n;
                window_finite &= mb_finite;
                accum_in_window += 1;

                let is_last_batch = batch_idx + 1 == batches_per_epoch;
                if accum_in_window >= self.cfg.grad_accum_steps || is_last_batch {
                    let stepped = self.apply_optimizer_step(window_samples, window_finite)?;
                    let win_n = window_samples.max(1) as f64;
                    let win_loss = WorldLoss {
                        flow: (window_flow / win_n) as f32,
                        reward: (window_rew / win_n) as f32,
                        done: (window_done / win_n) as f32,
                        total: (window_total / win_n) as f32,
                    };
                    let elapsed_s = window_t0.elapsed().as_secs_f64().max(1e-6);

                    accum_in_window = 0;
                    window_samples = 0;
                    window_flow = 0.0;
                    window_rew = 0.0;
                    window_done = 0.0;
                    window_total = 0.0;
                    window_finite = true;

                    if stepped {
                        let step = self.optimizer.step_count();
                        let samples_per_s = (win_n / elapsed_s) as f32;
                        let rem_steps = total_steps.saturating_sub(step);
                        let eta_s = rem_steps as f64 * elapsed_s;
                        let lr = self.optimizer.groups().first().map_or(self.cfg.lr0, |g| g.lr) as f32;

                        self.emit(WorldEvent::Step(WorldStep {
                            epoch: epoch + 1,
                            step,
                            lr,
                            loss: win_loss,
                            samples_per_s,
                            eta_s,
                            steps_per_epoch,
                            epochs: total_epochs,
                        }));
                    }
                }
            }

            if stopped {
                self.acc.zero();
                break;
            }

            let denom = epoch_samples.max(1) as f64;
            final_loss = WorldLoss {
                flow: (sum_flow / denom) as f32,
                reward: (sum_rew / denom) as f32,
                done: (sum_done / denom) as f32,
                total: (sum_total / denom) as f32,
            };
            epochs_done = epoch + 1;

            // Optional validation pass (always on raw un-augmented RGB `val_ds`).
            let should_eval = self.val_ds.is_some()
                && self.cfg.eval_every > 0
                && (epochs_done.is_multiple_of(self.cfg.eval_every) || epochs_done == total_epochs);

            let (val_psnr, val_ssim, copy_last_delta, acs_acc, acs_div, rollout_metrics) = if should_eval {
                let eval_res = self.run_validation()?;
                let r = eval_res.report;
                (r.psnr_1step, r.ssim_1step, r.copy_last_delta_psnr, r.acs_acc, r.acs_div, r.rollout)
            } else {
                (None, 0.0, None, 0.0, 0.0, Vec::new())
            };

            // Track best epoch (higher finite 1-step PSNR if validation ran, otherwise lower finite train loss).
            // Validation PSNR is capped at `MAX_EVAL_PSNR_DB` (100 dB) so exact matches rank highest.
            let (fitness, from_val) = match val_psnr {
                Some(p) if p.is_finite() => (p as f64, true),
                _ => (-(final_loss.total as f64), false),
            };
            let is_best = fitness.is_finite()
                && if from_val && !self.best_from_val {
                    true
                } else if !from_val && self.best_from_val {
                    false
                } else {
                    self.best.fitness.is_none_or(|prev| !prev.is_finite() || fitness > prev)
                };
            if is_best {
                self.best = BestState { epoch: epochs_done as i64, fitness: Some(fitness) };
                self.best_from_val = from_val;
            }

            if let Some(ref dir) = self.cfg.save_dir {
                let wdir = dir.join("weights");
                self.save_checkpoint(wdir.join("last.folo"), epochs_done as u64)?;
                if is_best {
                    self.save_weights(wdir.join("best.folo"), true)?;
                }
            }

            self.emit(WorldEvent::Epoch(WorldEpoch {
                epoch: epochs_done,
                train_loss: final_loss,
                val_psnr_1step: val_psnr,
                val_ssim_1step: val_ssim,
                copy_last_delta_psnr: copy_last_delta,
                acs_acc,
                acs_div,
                rollout: rollout_metrics,
                duration_s: epoch_start.elapsed().as_secs_f64(),
            }));
        }

        let (best_epoch, best_val_psnr) = if self.best.epoch > 0 {
            let bp = self.best_from_val.then(|| self.best.fitness.map(|v| v as f32)).flatten();
            (Some(self.best.epoch as u32), bp)
        } else {
            (None, None)
        };

        Ok(WorldTrainSummary {
            epochs_completed: epochs_done,
            steps_completed: self.optimizer.step_count(),
            final_train_loss: final_loss,
            best_val_psnr,
            best_epoch,
            stopped,
        })
    }

    fn forward_backward_microbatch(
        &mut self,
        batch: &SequenceBatch,
        loss_scale_factor: f32,
        prefix_offset: usize,
        steps_per_epoch: u64,
    ) -> Result<(WorldLoss, bool)> {
        let step_count = self.optimizer.step_count();
        let eff_sf_prob = effective_self_forcing_prob(
            step_count,
            self.cfg.warmup_iters,
            self.cfg.self_forcing_prob,
            self.cfg.self_forcing_ramp_epochs,
            steps_per_epoch,
        );
        let can_self_force = self.cfg.bptt_steps == 1
            && prefix_offset > 0
            && eff_sf_prob > 0.0
            && batch.shape[1] > prefix_offset + self.cfg.model.context_len;
        let bptt_self_forcing_prob =
            if self.cfg.bptt_steps > 1 && self.bptt_self_forcing { eff_sf_prob } else { 0.0 };
        let flow_rng = self
            .rng
            .streams
            .get_mut("flow")
            .ok_or_else(|| WorldError::Invalid("missing `flow` RNG stream".into()))?;
        let teacher = self.ema.as_ref().map(ModelEma::module);

        let (total_opt, loss, finite) = if self.cfg.bptt_steps > 1 {
            let _amp = self.cfg.amp.then(folo_core::autocast);
            compute_bptt_microbatch(
                &self.objective,
                &self.model,
                teacher,
                batch,
                &self.cfg.model,
                BpttOptions {
                    bptt_steps: self.cfg.bptt_steps,
                    has_rewards: self.train_has_rewards,
                    has_dones: self.train_has_dones,
                    self_forcing_prob: bptt_self_forcing_prob,
                    context_noise_std: self.cfg.context_noise_std,
                    device: self.cfg.device,
                },
                flow_rng,
            )?
        } else {
            let do_self_force = can_self_force && flow_rng.next_f32() < eff_sf_prob;
            let ((x1, mut ctx, act, rew, done), sf_prev) = unpack_batch(
                batch,
                &self.cfg.model,
                prefix_offset,
                self.train_has_rewards,
                self.train_has_dones,
                do_self_force,
                self.cfg.device,
            )?;
            if let Some(ref prev) = sf_prev {
                ctx = apply_self_forcing(&self.model, &ctx, prev, self.cfg.amp, flow_rng)?;
            }
            if self.cfg.context_noise_std > 0.0 {
                ctx = apply_context_noise(
                    &ctx,
                    self.cfg.model.context_len,
                    self.cfg.model.latent_channels,
                    self.cfg.context_noise_std,
                    self.cfg.model.latent_space,
                    flow_rng,
                )?;
            }
            let fl = {
                let _amp = self.cfg.amp.then(folo_core::autocast);
                self.objective.compute_loss_with_teacher(
                    &self.model,
                    teacher,
                    &x1,
                    &ctx,
                    &act,
                    rew.as_ref(),
                    done.as_ref(),
                    flow_rng,
                )?
            };
            let loss =
                WorldLoss { flow: fl.velocity, reward: fl.reward, done: fl.done, total: fl.total_value };
            let ok = fl.total_value.is_finite();
            (ok.then_some(fl.total), loss, ok)
        };

        let Some(total) = total_opt.filter(|_| finite) else {
            return Ok((loss, false));
        };

        let mut scaled =
            if (loss_scale_factor - 1.0).abs() > 1e-7 { total.mul_scalar(loss_scale_factor)? } else { total };
        if let Some(ref sc) = self.scaler {
            scaled = scaled.mul_scalar(sc.scale() as f32)?;
        }
        let grads = scaled.backward()?;
        self.acc.add(&grads)?;

        Ok((loss, true))
    }

    fn apply_optimizer_step(&mut self, window_samples: usize, window_finite: bool) -> Result<bool> {
        let clip = self.cfg.grad_clip as f64;
        let inv_samples = 1.0f32 / (window_samples.max(1) as f32);
        let finite = if let Some(ref mut sc) = self.scaler {
            let ok = window_finite && self.acc.unscale_clip(sc.inv_scale() * inv_samples, clip)?;
            sc.update(!ok);
            ok
        } else {
            // Gate F32 updates on the exact same gradient finiteness check as AMP (with scale = 1.0).
            window_finite && self.acc.unscale_clip(inv_samples, clip)?
        };

        if finite {
            self.schedule.apply(self.optimizer.as_mut());
            self.optimizer.step(&self.acc)?;
            let lf = self.schedule.effective_lf(self.schedule.step());
            if let Some(ref mut ema) = self.ema {
                ema.update_with_lf(&self.model, lf)?;
            }
            self.schedule.advance();
        }
        self.acc.zero();
        Ok(finite)
    }

    fn run_validation(&self) -> Result<crate::eval::WorldEvalResult> {
        let val_ds = self.val_ds.as_ref().expect("checked");
        let eval_model = self.clone_eval_model()?;
        let eval_cfg = WorldEvalConfig {
            sample: self.cfg.sample,
            horizon: self.cfg.eval_horizon,
            max_episodes: self.cfg.eval_episodes,
            counterfactual_pairs: self.cfg.eval_episodes.min(4),
            counterfactual_horizon: self.cfg.eval_horizon.min(4),
            entity_color_tol: 36,
            seed: self.cfg.seed ^ 0xE7A2,
            ..WorldEvalConfig::default()
        };
        if let Some(ref vae) = self.vae {
            let eval_vae = vae.clone_weights()?;
            eval_vae.eval();
            let latent_model = LatentFlowWorldModel::new(eval_model, eval_vae)?;
            let mut engine = RolloutEngine::new(latent_model, self.cfg.sample, self.cfg.seed ^ 0xE7A1)?;
            WorldEvaluator::evaluate_dataset(&mut engine, val_ds.as_ref(), &eval_cfg)
        } else {
            let mut engine = RolloutEngine::new(eval_model, self.cfg.sample, self.cfg.seed ^ 0xE7A1)?;
            WorldEvaluator::evaluate_dataset(&mut engine, val_ds.as_ref(), &eval_cfg)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::effective_self_forcing_prob;

    #[test]
    fn effective_self_forcing_prob_handles_warmup_immediate_and_linear_ramp() {
        // Disabled target -> always 0.0.
        assert_eq!(effective_self_forcing_prob(100, 0, 0.0, 0, 10), 0.0);
        assert_eq!(effective_self_forcing_prob(100, 0, 0.0, 5, 10), 0.0);

        // Warmup gate -> strictly 0.0 before warmup_iters.
        assert_eq!(effective_self_forcing_prob(0, 10, 0.5, 0, 4), 0.0);
        assert_eq!(effective_self_forcing_prob(9, 10, 0.5, 0, 4), 0.0);
        assert_eq!(effective_self_forcing_prob(9, 10, 0.5, 2, 4), 0.0);

        // ramp_epochs == 0 -> immediate exact switch at warmup_iters.
        assert_eq!(effective_self_forcing_prob(10, 10, 0.4, 0, 4).to_bits(), 0.4f32.to_bits());
        assert_eq!(effective_self_forcing_prob(99, 10, 0.4, 0, 4).to_bits(), 0.4f32.to_bits());

        // ramp_epochs == 2, steps_per_epoch == 4 -> 8 ramp steps starting at warmup_iters = 10.
        assert_eq!(effective_self_forcing_prob(10, 10, 0.8, 2, 4), 0.0);
        assert!((effective_self_forcing_prob(12, 10, 0.8, 2, 4) - 0.2).abs() < 1e-6);
        assert!((effective_self_forcing_prob(14, 10, 0.8, 2, 4) - 0.4).abs() < 1e-6);
        assert!((effective_self_forcing_prob(16, 10, 0.8, 2, 4) - 0.6).abs() < 1e-6);
        assert_eq!(effective_self_forcing_prob(18, 10, 0.8, 2, 4).to_bits(), 0.8f32.to_bits());
        assert_eq!(effective_self_forcing_prob(50, 10, 0.8, 2, 4).to_bits(), 0.8f32.to_bits());
    }
}
