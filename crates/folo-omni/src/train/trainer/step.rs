//! Microbatch forward/backward steps, optimizer update, validation, and loss aggregation helpers
//! for [`super::OmniTrainer`].

use folo_api::OmniTrainMode;
use folo_core::{Device, Tensor, no_grad};
use folo_data::Batch;
use folo_data::world::SequenceBatch;
use folo_nn::{ModelEma, Module};
use folo_vision::loss::o2m_weight;
use folo_world::{RolloutEngine, WorldEvalConfig, WorldEvaluator, apply_context_noise};

use super::super::batch::{
    OmniBpttOptions, apply_self_forcing, compute_omni_bptt_microbatch, effective_self_forcing_prob,
    unpack_omni_batch,
};
use super::{OmniTrainer, TrainDataSource};
use crate::config::OmniModelConfig;
use crate::error::{OmniError, Result};
use crate::objective::OmniLossValues;

impl OmniTrainer {
    /// Run one standalone world microbatch + optimizer step directly (useful for tests/custom loops).
    pub fn step_world_batch(&mut self, batch: &SequenceBatch) -> Result<OmniLossValues> {
        let n = batch.len().max(1);
        let steps_per_epoch =
            self.source.batches_per_epoch().div_ceil(self.cfg.grad_accum_steps).max(1) as u64;
        let (has_rewards, has_dones) = match &self.source {
            TrainDataSource::World { has_rewards, has_dones, .. } => (*has_rewards, *has_dones),
            TrainDataSource::Vision { .. } => {
                return Err(OmniError::Invalid("step_world_batch called on a VisionOnly OmniTrainer".into()));
            }
        };
        let o2m_w = o2m_weight(self.start_epoch, self.cfg.epochs);
        let (vals, finite) = self.forward_backward_world_microbatch(
            batch,
            n as f32,
            0,
            steps_per_epoch,
            has_rewards,
            has_dones,
            o2m_w,
        )?;
        self.apply_optimizer_step(n, finite)?;
        Ok(vals)
    }

    /// Run one standalone static-image vision microbatch + optimizer step directly.
    pub fn step_vision_batch(&mut self, batch: &Batch) -> Result<OmniLossValues> {
        let n = batch.len().max(1);
        let o2m_w = o2m_weight(self.start_epoch, self.cfg.epochs);
        let (vals, finite) = self.forward_backward_vision_microbatch(batch, n as f32, o2m_w)?;
        self.apply_optimizer_step(n, finite)?;
        Ok(vals)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_backward_world_microbatch(
        &mut self,
        batch: &SequenceBatch,
        loss_scale_factor: f32,
        prefix_offset: usize,
        steps_per_epoch: u64,
        has_rewards: bool,
        has_dones: bool,
        o2m_w: f32,
    ) -> Result<(OmniLossValues, bool)> {
        let step_count = self.optimizer.step_count();
        let warmup_iters = self.cfg.warmup_iters(steps_per_epoch);
        let eff_sf_prob = effective_self_forcing_prob(
            step_count,
            warmup_iters,
            self.cfg.self_forcing_prob,
            self.cfg.self_forcing_ramp_epochs,
            steps_per_epoch,
        );
        let use_boxes = self.cfg.mode == OmniTrainMode::Joint;
        let can_self_force = self.cfg.bptt_steps == 1
            && prefix_offset > 0
            && eff_sf_prob > 0.0
            && batch.shape[1] > prefix_offset + self.model.config().context_len;
        let bptt_sf_prob = if self.cfg.bptt_steps > 1 { eff_sf_prob } else { 0.0 };

        let rng = self
            .rng
            .streams
            .get_mut("omni")
            .ok_or_else(|| OmniError::Invalid("missing `omni` RNG stream".into()))?;
        let teacher = self.ema.as_ref().map(ModelEma::module);

        let (total_opt, vals, finite) = if self.cfg.bptt_steps > 1 {
            let _amp = self.cfg.amp.then(folo_core::autocast);
            compute_omni_bptt_microbatch(
                &self.objective,
                &self.model,
                teacher,
                batch,
                OmniBpttOptions {
                    bptt_steps: self.cfg.bptt_steps,
                    has_rewards,
                    has_dones,
                    use_boxes,
                    self_forcing_prob: bptt_sf_prob,
                    context_noise_std: self.cfg.context_noise_std,
                    o2m_w,
                    device: self.cfg.device,
                },
                rng,
            )?
        } else {
            let do_sf = can_self_force && rng.next_f32() < eff_sf_prob;
            let (mut unpacked, sf_chain) = unpack_omni_batch(
                batch,
                self.model.config(),
                prefix_offset,
                has_rewards,
                has_dones,
                use_boxes,
                do_sf,
                self.cfg.device,
            )?;
            if let Some(ref chain) = sf_chain {
                unpacked.ctx = apply_self_forcing(&self.model, &unpacked.ctx, chain, self.cfg.amp, rng)?;
            }
            if self.cfg.context_noise_std > 0.0 {
                unpacked.ctx = apply_context_noise(
                    &unpacked.ctx,
                    self.model.config().context_len,
                    self.model.config().latent_channels,
                    self.cfg.context_noise_std,
                    self.model.config().latent_space,
                    rng,
                )?;
            }
            let (tensors, _mem) = {
                let _amp = self.cfg.amp.then(folo_core::autocast);
                self.objective.compute_joint_step_tensors(
                    &self.model,
                    teacher,
                    &unpacked.x1,
                    &unpacked.ctx,
                    &unpacked.act,
                    unpacked.rew.as_ref(),
                    unpacked.done.as_ref(),
                    unpacked.cur_boxes.as_deref(),
                    unpacked.next_boxes.as_deref(),
                    None,
                    o2m_w,
                    rng,
                )?
            };
            let vals = tensors.download_values(self.cfg.device)?;
            let ok = vals.is_finite();
            (ok.then_some(tensors.total), vals, ok)
        };

        let Some(total) = total_opt.filter(|_| finite) else {
            return Ok((vals, false));
        };
        self.backward_and_accumulate(total, loss_scale_factor)?;
        Ok((vals, true))
    }

    pub(super) fn forward_backward_vision_microbatch(
        &mut self,
        batch: &Batch,
        loss_scale_factor: f32,
        o2m_w: f32,
    ) -> Result<(OmniLossValues, bool)> {
        let images = vision_batch_to_neg_one_tensor(batch, self.cfg.device)?;
        let loss = {
            let _amp = self.cfg.amp.then(folo_core::autocast);
            self.objective.compute_vision_only_step_with_o2m(&self.model, &images, &batch.targets, o2m_w)?
        };
        let vals = loss.values();
        let ok = vals.is_finite();
        if !ok {
            return Ok((vals, false));
        }
        self.backward_and_accumulate(loss.total, loss_scale_factor)?;
        Ok((vals, true))
    }

    fn backward_and_accumulate(&mut self, total: Tensor, loss_scale_factor: f32) -> Result<()> {
        let mut scaled =
            if (loss_scale_factor - 1.0).abs() > 1e-7 { total.mul_scalar(loss_scale_factor)? } else { total };
        if let Some(ref sc) = self.scaler {
            scaled = scaled.mul_scalar(sc.scale() as f32)?;
        }
        let grads = scaled.backward()?;
        self.acc.add(&grads)?;
        Ok(())
    }

    pub(super) fn apply_optimizer_step(
        &mut self,
        window_samples: usize,
        window_finite: bool,
    ) -> Result<bool> {
        let clip = self.cfg.grad_clip as f64;
        let inv_samples = 1.0f32 / (window_samples.max(1) as f32);
        let finite = if let Some(ref mut sc) = self.scaler {
            let ok = window_finite && self.acc.unscale_clip(sc.inv_scale() * inv_samples, clip)?;
            sc.update(!ok);
            ok
        } else {
            window_finite && self.acc.unscale_clip(inv_samples, clip)?
        };

        if finite {
            self.schedule.apply(self.optimizer.as_mut());
            self.optimizer.step(&self.acc)?;
            // Keep `PredictiveFusionGate` scales in `[0.0, 1.0]` so fusion is always a convex
            // interpolation `(1 - w) * n + w * f` and never repels the prior during early noisy
            // warmup steps.
            if let Some(ref gate) = self.model.predictive_gate {
                let _ng = no_grad();
                for g in [&gate.p3.gamma, &gate.p4.gamma, &gate.p5.gamma] {
                    let clamped = g.clamp(0.0, 1.0)?;
                    g.copy_from(&clamped)?;
                }
            }
            let lf = self.schedule.effective_lf(self.schedule.step());
            if let Some(ref mut ema) = self.ema {
                ema.update_with_lf(&self.model, lf)?;
            }
            self.schedule.advance();
        }
        self.acc.zero();
        Ok(finite)
    }

    pub(super) fn run_validation(&self) -> Result<(Option<f32>, Option<f32>)> {
        match &self.source {
            TrainDataSource::World { val_ds: Some(vds), .. } => {
                let eval_model = self.ema_model().unwrap_or(&self.model).clone_weights()?;
                eval_model.eval();
                let eval_cfg = WorldEvalConfig {
                    sample: self.cfg.sample,
                    horizon: self.cfg.val_horizon,
                    max_episodes: self.cfg.val_episodes,
                    counterfactual_pairs: self.cfg.val_episodes.min(4),
                    counterfactual_horizon: self.cfg.val_horizon.min(4),
                    entity_color_tol: 36,
                    seed: self.cfg.seed ^ 0xE7A2,
                    ..WorldEvalConfig::default()
                };
                let mut engine = RolloutEngine::new(eval_model, self.cfg.sample, self.cfg.seed ^ 0xE7A1)?;
                let res = WorldEvaluator::evaluate_dataset(&mut engine, vds.as_ref(), &eval_cfg)?;
                Ok((res.report.psnr_1step, None))
            }
            TrainDataSource::Vision { val_loader: Some(vloader), .. } => {
                let eval_model = self.ema_model().unwrap_or(&self.model).clone_weights()?;
                eval_model.eval();
                let _ng = no_grad();
                let mut sum_det = 0.0f64;
                let mut total_n = 0u64;
                for batch_res in vloader.epoch(0) {
                    let batch = batch_res?;
                    let b_n = batch.len();
                    if b_n == 0 {
                        continue;
                    }
                    let imgs = vision_batch_to_neg_one_tensor(&batch, self.cfg.device)?;
                    let loss = self.objective.compute_vision_only_step(&eval_model, &imgs, &batch.targets)?;
                    if loss.det.is_finite() {
                        sum_det += loss.det as f64 * b_n as f64;
                        total_n += b_n as u64;
                    }
                }
                let mean_det = (total_n > 0).then_some((sum_det / total_n as f64) as f32);
                Ok((None, mean_det))
            }
            _ => Ok((None, None)),
        }
    }
}

fn vision_batch_to_neg_one_tensor(batch: &Batch, device: Device) -> Result<Tensor> {
    if batch.images.is_empty() {
        return Err(OmniError::Invalid(
            "OmniTrainer VisionOnly requires float images (`u8_images = false`)".into(),
        ));
    }
    let scaled: Vec<f32> = batch.images.iter().map(|&v| v * 2.0 - 1.0).collect();
    let t = Tensor::from_vec(scaled, batch.shape)?;
    Ok(if device.is_cpu() { t } else { t.to_device(device)? })
}

pub(super) fn validate_dataset_classes(
    label: &str,
    ds_classes: &[String],
    mcfg: &OmniModelConfig,
) -> Result<()> {
    if ds_classes.len() != mcfg.num_classes {
        return Err(OmniError::Invalid(format!(
            "{label} has {} classes ({ds_classes:?}), but model expects num_classes={}",
            ds_classes.len(),
            mcfg.num_classes
        )));
    }
    if !mcfg.class_names.is_empty() && ds_classes != mcfg.class_names.as_slice() {
        return Err(OmniError::Invalid(format!(
            "{label} class order {ds_classes:?} does not match model class_names {:?}",
            mcfg.class_names
        )));
    }
    Ok(())
}

pub(super) fn accumulate_loss_sums(sums: &mut [f64; 10], v: &OmniLossValues, weight: f64) {
    sums[0] += v.total as f64 * weight;
    sums[1] += v.flow as f64 * weight;
    sums[2] += v.perceptual as f64 * weight;
    sums[3] += v.det as f64 * weight;
    sums[4] += v.future_feat as f64 * weight;
    sums[5] += v.future_det as f64 * weight;
    sums[6] += v.temporal_det as f64 * weight;
    sums[7] += v.shortcut as f64 * weight;
    sums[8] += v.reward as f64 * weight;
    sums[9] += v.done as f64 * weight;
}

pub(super) fn average_loss_sums(sums: &[f64; 10], finite_samples: u64, total_samples: u64) -> OmniLossValues {
    if finite_samples > 0 {
        let denom = finite_samples as f64;
        OmniLossValues {
            total: (sums[0] / denom) as f32,
            flow: (sums[1] / denom) as f32,
            perceptual: (sums[2] / denom) as f32,
            det: (sums[3] / denom) as f32,
            future_feat: (sums[4] / denom) as f32,
            future_det: (sums[5] / denom) as f32,
            temporal_det: (sums[6] / denom) as f32,
            shortcut: (sums[7] / denom) as f32,
            reward: (sums[8] / denom) as f32,
            done: (sums[9] / denom) as f32,
        }
    } else if total_samples > 0 {
        OmniLossValues {
            total: f32::NAN,
            flow: f32::NAN,
            perceptual: f32::NAN,
            det: f32::NAN,
            future_feat: f32::NAN,
            future_det: f32::NAN,
            temporal_det: f32::NAN,
            shortcut: f32::NAN,
            reward: f32::NAN,
            done: f32::NAN,
        }
    } else {
        OmniLossValues::default()
    }
}
