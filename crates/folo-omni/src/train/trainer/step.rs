//! Microbatch forward/backward steps, optimizer update, encoder-freeze RAII guard, CPU snapshot
//! helpers, and loss aggregation helpers for [`super::OmniTrainer`].

use folo_api::OmniTrainMode;
use folo_core::{Device, Tensor, no_grad};
use folo_data::Batch;
use folo_data::world::SequenceBatch;
use folo_nn::{ModelEma, Module};
use folo_vision::loss::o2m_weight;
use folo_world::{SpatialCodec, apply_context_noise};

use super::super::batch::{
    OmniBpttOptions, apply_self_forcing, compute_omni_bptt_microbatch, effective_self_forcing_prob,
    unpack_omni_batch,
};
use super::super::latent::auto_latent_encode_batch;
use super::{OmniTrainer, TrainDataSource};
use crate::config::OmniModelConfig;
use crate::error::{OmniError, Result};
use crate::model::FoloOmniModel;
use crate::objective::OmniLossValues;

/// RAII guard restoring `requires_grad` on frozen `encoder.*` and `neck.*` parameters when an
/// epoch completes, stops early, or returns an error.
pub(super) struct RestoreGrad(Vec<(Tensor, bool)>);

impl RestoreGrad {
    /// Freeze every parameter in `model.encoder` and `model.neck` (`set_requires_grad(false)`) so
    /// backward skips computing their gradients and `AdamW` / `MuSgd` leave their weights bitwise
    /// unchanged while preserving exact optimizer parameter group layouts for resume compatibility.
    pub(super) fn freeze_encoder_and_neck(model: &FoloOmniModel) -> Self {
        let mut saved = Vec::new();
        for p in model.encoder.parameters().into_iter().chain(model.neck.parameters()) {
            let prev = p.requires_grad();
            p.set_requires_grad(false);
            saved.push((p, prev));
        }
        Self(saved)
    }
}

impl Drop for RestoreGrad {
    fn drop(&mut self) {
        for (p, prev) in &self.0 {
            p.set_requires_grad(*prev);
        }
    }
}

impl OmniTrainer {
    /// Run one standalone world microbatch + optimizer step directly (useful for tests/custom loops).
    ///
    /// Enforces auxiliary vision reattachment on resumed co-training checkpoints and honors the
    /// configured `aux_vision_every` co-training cadence when an auxiliary vision dataset is attached.
    pub fn step_world_batch(&mut self, batch: &SequenceBatch) -> Result<OmniLossValues> {
        self.ensure_aux_reattached()?;
        let _freeze_guard = (self.start_epoch < self.cfg.freeze_encoder_epochs)
            .then(|| RestoreGrad::freeze_encoder_and_neck(&self.model));
        let n = batch.len().max(1);
        let steps_per_epoch =
            self.source.batches_per_epoch().div_ceil(self.cfg.grad_accum_steps).max(1) as u64;
        let (has_rewards, has_dones) = match &self.source {
            TrainDataSource::World { has_rewards, has_dones, .. }
            | TrainDataSource::LatentWorld { has_rewards, has_dones, .. } => (*has_rewards, *has_dones),
            TrainDataSource::Vision { .. } => {
                return Err(OmniError::Invalid("step_world_batch called on a VisionOnly OmniTrainer".into()));
            }
        };
        let o2m_w = o2m_weight(self.start_epoch, self.cfg.epochs);
        let (mut vals, finite) = self.forward_backward_world_microbatch(
            batch,
            n as f32,
            0,
            steps_per_epoch,
            has_rewards,
            has_dones,
            o2m_w,
        )?;
        let mut sums = [0.0f64; 10];
        let mut win_sums = [0.0f64; 10];
        if finite {
            accumulate_loss_sums(&mut sums, &vals, n as f64);
            accumulate_loss_sums(&mut win_sums, &vals, n as f64);
        }
        let (step_finite, aux_ran) =
            self.maybe_accumulate_aux_vision(n, finite, o2m_w, &mut sums, &mut win_sums)?;
        let applied = self.apply_optimizer_step(n, step_finite)?;
        if applied && let Some(ref mut aux) = self.aux_vision {
            aux.commit_step(self.cfg.aux_vision_every, aux_ran);
        }
        if aux_ran {
            vals = average_loss_sums(&win_sums, if step_finite { n as u64 } else { 0 }, n as u64);
        }
        Ok(vals)
    }

    /// Run one standalone static-image vision microbatch + optimizer step directly.
    ///
    /// Enforces auxiliary vision reattachment on resumed co-training checkpoints.
    pub fn step_vision_batch(&mut self, batch: &Batch) -> Result<OmniLossValues> {
        self.ensure_aux_reattached()?;
        let _freeze_guard = (self.start_epoch < self.cfg.freeze_encoder_epochs)
            .then(|| RestoreGrad::freeze_encoder_and_neck(&self.model));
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
        let model_in = if let Some(ref vae) = self.vae {
            let [_, _, h, w] = batch.shape;
            let max_enc = auto_latent_encode_batch(vae, [w as u32, h as u32]);
            encode_vision_batch_chunked(vae, batch, self.cfg.device, max_enc)?
        } else {
            vision_batch_to_neg_one_tensor(batch, self.cfg.device)?
        };
        let loss = {
            let _amp = self.cfg.amp.then(folo_core::autocast);
            self.objective.compute_vision_only_step_with_o2m(&self.model, &model_in, &batch.targets, o2m_w)?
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
}

/// Snapshot every tensor in `model` into detached, independent CPU-resident tensors (zero GPU VRAM).
pub(crate) fn snapshot_model_cpu(model: &FoloOmniModel) -> Result<Vec<(String, Tensor)>> {
    let _ng = no_grad();
    let named = model.named_tensors();
    let mut out = Vec::with_capacity(named.len());
    for nt in named {
        let t = if nt.tensor.device().is_cpu() {
            let copy = Tensor::zeros_with(nt.tensor.dims(), nt.tensor.dtype(), Device::Cpu)?;
            copy.copy_from(&nt.tensor)?;
            copy
        } else {
            nt.tensor.to_device(Device::Cpu)?
        };
        out.push((nt.name, t));
    }
    Ok(out)
}

/// Restore a CPU snapshot produced by [`snapshot_model_cpu`] into `dst_model` in place, uploading
/// one tensor at a time when `dst_model` resides on GPU.
pub(crate) fn restore_model_from_cpu_snapshot(
    dst_model: &FoloOmniModel,
    snapshot: Vec<(String, Tensor)>,
) -> Result<()> {
    let _ng = no_grad();
    let dst_tensors = dst_model.named_tensors();
    if dst_tensors.len() != snapshot.len() {
        return Err(OmniError::Invalid(format!(
            "into_best_model: CPU snapshot has {} tensors, expected {}",
            snapshot.len(),
            dst_tensors.len()
        )));
    }
    for (dst, (name, src_cpu)) in dst_tensors.iter().zip(snapshot) {
        if dst.name != name {
            return Err(OmniError::Invalid(format!(
                "into_best_model: CPU snapshot tensor `{name}` does not match model tensor `{}`",
                dst.name
            )));
        }
        let mut src = if src_cpu.dtype() == dst.tensor.dtype() {
            src_cpu
        } else {
            src_cpu.to_dtype(dst.tensor.dtype())?
        };
        if src.device() != dst.tensor.device() {
            src = src.to_device(dst.tensor.device())?;
        }
        dst.tensor.copy_from(&src)?;
    }
    Ok(())
}

pub(super) fn vision_batch_to_neg_one_tensor(batch: &Batch, device: Device) -> Result<Tensor> {
    if batch.images.is_empty() {
        return Err(OmniError::Invalid(
            "OmniTrainer VisionOnly requires float images (`u8_images = false`)".into(),
        ));
    }
    let scaled: Vec<f32> = batch.images.iter().map(|&v| v * 2.0 - 1.0).collect();
    let t = Tensor::from_vec(scaled, batch.shape)?;
    Ok(if device.is_cpu() { t } else { t.to_device(device)? })
}

/// Slice a host RGB `[B, C, H, W]` `[0, 1]` float [`Batch`] into chunks of at most `max_enc`
/// images on the host before uploading each chunk to `device` and encoding through frozen `vae`.
///
/// Slicing before upload guarantees that neither the raw RGB upload nor the VAE encoder stem
/// exceeds the GPU per-binding storage buffer budget on large batches/resolutions.
pub(super) fn encode_vision_batch_chunked(
    vae: &folo_world::WorldVae,
    batch: &Batch,
    device: Device,
    max_enc: usize,
) -> Result<Tensor> {
    let _ng = no_grad();
    let max_enc = max_enc.max(1);
    let [b, c, h, w] = batch.shape;
    if b == 0 || batch.images.is_empty() {
        return Err(OmniError::Invalid(
            "OmniTrainer auxiliary vision co-training requires non-empty float images (`u8_images = false`)"
                .into(),
        ));
    }
    let frame_elems = c
        .checked_mul(h)
        .and_then(|v| v.checked_mul(w))
        .ok_or_else(|| OmniError::Invalid("OmniTrainer auxiliary vision batch shape overflow".into()))?;
    let expected = b
        .checked_mul(frame_elems)
        .ok_or_else(|| OmniError::Invalid("OmniTrainer auxiliary vision batch length overflow".into()))?;
    if batch.images.len() != expected {
        return Err(OmniError::Invalid(format!(
            "OmniTrainer auxiliary vision batch has {} floats, expected {expected} for shape {:?}",
            batch.images.len(),
            batch.shape
        )));
    }
    let mut chunks = Vec::with_capacity(b.div_ceil(max_enc));
    let mut start = 0usize;
    while start < b {
        let len = (b - start).min(max_enc);
        let slice = &batch.images[start * frame_elems..(start + len) * frame_elems];
        let mut sub = Tensor::from_slice(slice, [len, c, h, w])?;
        if !device.is_cpu() {
            sub = sub.to_device(device)?;
        }
        chunks.push(vae.encode(&sub)?);
        start += len;
    }
    if chunks.len() == 1 { Ok(chunks.pop().expect("non-empty")) } else { Ok(Tensor::cat(&chunks, 0)?) }
}

pub(crate) fn validate_dataset_classes(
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

#[cfg(test)]
mod tests {
    use folo_core::Device;
    use folo_core::rng::Rng;
    use folo_data::Batch;
    use folo_nn::Module;
    use folo_world::{WorldVae, WorldVaeConfig};

    use super::encode_vision_batch_chunked;

    #[test]
    fn encode_vision_batch_chunked_matches_unsplit_and_validates_lengths() {
        let mut rng = Rng::seed(7301);
        let vae =
            WorldVae::new(WorldVaeConfig::new(4, 4).with_base_channels(8).with_groups(4), &mut rng).unwrap();
        vae.eval();

        let (b, c, h, w) = (3usize, 3usize, 32usize, 32usize);
        let images: Vec<f32> = (0..b * c * h * w).map(|i| ((i * 37) % 251) as f32 / 250.0).collect();
        let batch = Batch {
            images: images.clone(),
            images_u8: Vec::new(),
            shape: [b, c, h, w],
            targets: Vec::new(),
            meta: Vec::new(),
        };

        let full = encode_vision_batch_chunked(&vae, &batch, Device::Cpu, 8).unwrap();
        let chunked = encode_vision_batch_chunked(&vae, &batch, Device::Cpu, 1).unwrap();
        let chunked2 = encode_vision_batch_chunked(&vae, &batch, Device::Cpu, 2).unwrap();
        assert_eq!(full.dims(), chunked.dims());
        assert_eq!(full.dims(), chunked2.dims());
        let fv = full.to_vec::<f32>().unwrap();
        let cv = chunked.to_vec::<f32>().unwrap();
        let c2v = chunked2.to_vec::<f32>().unwrap();
        let max_diff_1 = fv.iter().zip(cv.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let max_diff_2 = fv.iter().zip(c2v.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_diff_1 < 1e-5, "chunked max_enc=1 drifted by {max_diff_1}");
        assert!(max_diff_2 < 1e-5, "chunked max_enc=2 drifted by {max_diff_2}");

        let bad_batch = Batch { images: images[..10].to_vec(), ..batch };
        assert!(encode_vision_batch_chunked(&vae, &bad_batch, Device::Cpu, 2).is_err());
    }
}
