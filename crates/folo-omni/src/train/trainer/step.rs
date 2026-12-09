//! Microbatch forward/backward steps (with deferred GPU scalar readbacks to keep `forward ->
//! backward` and `grad_accum_steps` windows fully pipelined), optimizer updates, encoder-freeze
//! RAII guard, CPU weight snapshots, and loss aggregation helpers for [`super::OmniTrainer`].

use folo_api::OmniTrainMode;
use folo_core::{DType, Device, Tensor, no_grad, with_autocast};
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
use crate::objective::{OmniLossTensors, OmniLossValues};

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

/// Result of one microbatch forward + backward pass:
/// - On CPU, scalar loss values are read immediately (zero sync overhead) and backward is skipped
///   early on non-finite losses.
/// - On GPU, `backward_and_accumulate` executes immediately without a mid-step host sync barrier
///   and the packed `[10]` on-device loss tensor is deferred to the end of the accumulation window
///   for a single batched GPU→CPU readback right before `apply_optimizer_step`.
pub(super) enum PendingMicrobatchLoss {
    Immediate(OmniLossValues, bool),
    Deferred { packed: Tensor, known_finite: bool },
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
        let pending = self.forward_backward_world_microbatch(
            batch,
            n as f32,
            0,
            steps_per_epoch,
            has_rewards,
            has_dones,
            o2m_w,
        )?;
        let (mut vals, finite) = resolve_single_pending(pending)?;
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
        let pending = self.forward_backward_vision_microbatch(batch, n as f32, o2m_w)?;
        let (vals, finite) = resolve_single_pending(pending)?;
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
    ) -> Result<PendingMicrobatchLoss> {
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

        let (total, tensors) = if self.cfg.bptt_steps > 1 {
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
            (tensors.total.clone(), tensors)
        };

        if self.cfg.device.is_cpu() {
            let vals = tensors.download_values(Device::Cpu)?;
            let ok = tensors.known_finite && vals.is_finite() && total.requires_grad();
            if ok {
                self.backward_and_accumulate(total, loss_scale_factor)?;
            }
            Ok(PendingMicrobatchLoss::Immediate(vals, ok))
        } else {
            let packed = tensors.pack_10(self.cfg.device)?;
            let can_backward = tensors.known_finite && total.requires_grad();
            if can_backward {
                self.backward_and_accumulate(total, loss_scale_factor)?;
            }
            Ok(PendingMicrobatchLoss::Deferred { packed, known_finite: can_backward })
        }
    }

    pub(super) fn forward_backward_vision_microbatch(
        &mut self,
        batch: &Batch,
        loss_scale_factor: f32,
        o2m_w: f32,
    ) -> Result<PendingMicrobatchLoss> {
        let model_in = if let Some(ref vae) = self.vae {
            let [_, _, h, w] = batch.shape;
            let max_enc = auto_latent_encode_batch(vae, [w as u32, h as u32]);
            encode_vision_batch_chunked(vae, batch, self.cfg.device, max_enc)?
        } else {
            vision_batch_to_neg_one_tensor(batch, self.cfg.device)?
        };
        let (det_t, det_known_finite) = {
            let _amp = self.cfg.amp.then(folo_core::autocast);
            self.objective.compute_vision_only_step_tensor(&self.model, &model_in, &batch.targets, o2m_w)?
        };
        if self.cfg.device.is_cpu() {
            let det_val = with_autocast(false, || -> Result<f32> {
                Ok(det_t.detach().to_device(Device::Cpu)?.item::<f32>()?)
            })?;
            let vals = OmniLossValues { total: det_val, det: det_val, ..OmniLossValues::default() };
            let ok = det_known_finite && vals.is_finite() && det_t.requires_grad();
            if ok {
                self.backward_and_accumulate(det_t, loss_scale_factor)?;
            }
            Ok(PendingMicrobatchLoss::Immediate(vals, ok))
        } else {
            let packed = with_autocast(false, || -> Result<Tensor> {
                let d1 = det_t.detach().reshape([1])?;
                let z = Tensor::zeros_with([1], DType::F32, self.cfg.device)?;
                Ok(Tensor::cat(
                    &[
                        d1.clone(),
                        z.clone(),
                        z.clone(),
                        d1,
                        z.clone(),
                        z.clone(),
                        z.clone(),
                        z.clone(),
                        z.clone(),
                        z,
                    ],
                    0,
                )?)
            })?;
            let can_backward = det_known_finite && det_t.requires_grad();
            if can_backward {
                self.backward_and_accumulate(det_t, loss_scale_factor)?;
            }
            Ok(PendingMicrobatchLoss::Deferred { packed, known_finite: can_backward })
        }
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

pub(super) fn resolve_single_pending(pending: PendingMicrobatchLoss) -> Result<(OmniLossValues, bool)> {
    match pending {
        PendingMicrobatchLoss::Immediate(vals, finite) => Ok((vals, finite)),
        PendingMicrobatchLoss::Deferred { packed, known_finite } => {
            let vals = OmniLossTensors::download_packed_many(&[packed])?.pop().expect("single packed loss");
            let finite = known_finite && vals.is_finite();
            Ok((vals, finite))
        }
    }
}

/// Resolve all pending microbatch losses in an accumulation window with at most ONE packed
/// GPU→CPU transfer, accumulating finite microbatches into epoch and window sums and returning
/// whether every microbatch in the window was finite.
pub(super) fn flush_pending_window(
    pending: &mut Vec<(PendingMicrobatchLoss, usize)>,
    sums: &mut [f64; 10],
    finite_samples: &mut u64,
    win_sums: &mut [f64; 10],
    win_finite_samples: &mut u64,
) -> Result<bool> {
    let mut deferred_tensors = Vec::new();
    for (item, _) in pending.iter() {
        if let PendingMicrobatchLoss::Deferred { packed, .. } = item {
            deferred_tensors.push(packed.clone());
        }
    }
    let mut deferred_iter = OmniLossTensors::download_packed_many(&deferred_tensors)?.into_iter();
    let mut window_finite = true;
    for (item, b_n) in pending.drain(..) {
        let (bl, mb_finite) = match item {
            PendingMicrobatchLoss::Immediate(v, ok) => (v, ok),
            PendingMicrobatchLoss::Deferred { known_finite, .. } => {
                let v = deferred_iter.next().expect("matched deferred count");
                let ok = known_finite && v.is_finite();
                (v, ok)
            }
        };
        if mb_finite {
            accumulate_loss_sums(sums, &bl, b_n as f64);
            *finite_samples += b_n as u64;
            accumulate_loss_sums(win_sums, &bl, b_n as f64);
            *win_finite_samples += b_n as u64;
        }
        window_finite &= mb_finite;
    }
    Ok(window_finite)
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
    use std::sync::Arc;

    use folo_api::OmniTrainMode;
    use folo_core::Device;
    use folo_core::rng::Rng;
    use folo_data::synthetic::{SyntheticConfig, write_yolo};
    use folo_data::{Batch, ImageFormat, Split, open};
    use folo_nn::Module;
    use folo_test_support::TestDir;
    use folo_world::{WorldActionConfig, WorldVae, WorldVaeConfig};

    use super::{encode_vision_batch_chunked, flush_pending_window, snapshot_model_cpu};
    use crate::config::{OmniModelConfig, OmniScale};
    use crate::model::FoloOmniModel;
    use crate::train::{OmniTrainConfig, OmniTrainer};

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

    fn make_vision_batch(fill: f32) -> Batch {
        Batch {
            images: vec![fill; 3 * 32 * 32],
            images_u8: Vec::new(),
            shape: [1, 3, 32, 32],
            targets: vec![[0.0, 0.0, 0.5, 0.5, 0.25, 0.25]],
            meta: Vec::new(),
        }
    }

    fn verify_non_finite_second_microbatch_in_grad_accum_window(device: Device, amp: bool) {
        let ds_dir = TestDir::new("omni-nan-vision-accum");
        let synth_cfg = SyntheticConfig { images: 2, imgsz: 32, seed: 701, ..Default::default() };
        write_yolo(&synth_cfg, ds_dir.path(), ImageFormat::Png).unwrap();
        let loaded = open(ds_dir.path()).unwrap();
        let train_ds: Arc<dyn folo_data::Dataset> = Arc::new(loaded.split(Split::Train).clone());

        let mcfg = OmniModelConfig::new(
            OmniScale::TinyTest,
            [32, 32],
            loaded.classes.len(),
            2,
            WorldActionConfig::Discrete { num_actions: 4 },
        )
        .with_class_names(loaded.classes.clone());
        let model = FoloOmniModel::new(mcfg, &mut Rng::seed(702)).unwrap();

        let cfg = OmniTrainConfig {
            mode: OmniTrainMode::VisionOnly,
            epochs: 1,
            batch_size: 1,
            grad_accum_steps: 2,
            lr0: 1e-3,
            weight_decay: 0.0,
            warmup_epochs: 0.0,
            use_ema: false,
            amp,
            val_every: 0,
            seed: 703,
            device,
            ..OmniTrainConfig::default()
        };
        let mut trainer = OmniTrainer::new_vision(model, train_ds, None, cfg, None).unwrap();
        if amp {
            // Start at an F16-safe loss scale so clean follow-up windows apply immediately without
            // needing extra initial GradScaler backoff rounds.
            trainer.scaler = Some(folo_nn::amp::GradScaler::with_options(256.0, 2.0, 0.5, 2000).unwrap());
        }
        let init_snap = snapshot_model_cpu(trainer.model()).unwrap();
        let init_scale = trainer.scaler.as_ref().map(|s| s.scale());

        let batch_good = make_vision_batch(0.4);
        let mut batch_nan = make_vision_batch(0.4);
        batch_nan.images[0] = f32::NAN;

        // Window 1: microbatch 1 is finite (accumulates gradients), microbatch 2 is NaN (detached
        // scalar from det_loss). Must skip backward() without autograd error and clear self.acc!
        let mut pending = Vec::with_capacity(2);
        pending.push((trainer.forward_backward_vision_microbatch(&batch_good, 1.0, 0.5).unwrap(), 1));
        pending.push((trainer.forward_backward_vision_microbatch(&batch_nan, 1.0, 0.5).unwrap(), 1));

        let mut sums = [0.0f64; 10];
        let mut finite_samples = 0u64;
        let mut win_sums = [0.0f64; 10];
        let mut win_finite_samples = 0u64;
        let win_finite = flush_pending_window(
            &mut pending,
            &mut sums,
            &mut finite_samples,
            &mut win_sums,
            &mut win_finite_samples,
        )
        .unwrap();
        assert!(!win_finite, "window containing a NaN microbatch must report non-finite");
        assert_eq!(win_finite_samples, 1, "finite microbatch 1 loss should still be recorded");

        let applied = trainer.apply_optimizer_step(2, win_finite).unwrap();
        assert!(!applied, "optimizer step must be skipped on non-finite accumulation window");
        assert_eq!(trainer.step_count(), 0);
        if let Some(prev_scale) = init_scale {
            assert!(
                trainer.scaler.as_ref().unwrap().scale() < prev_scale,
                "GradScaler must back off scale after skipped non-finite window"
            );
        }
        // Weights must remain bit-identical to before window 1 (proving microbatch 1 grads were discarded).
        let after_skip = snapshot_model_cpu(trainer.model()).unwrap();
        for ((na, ta), (nb, tb)) in init_snap.iter().zip(&after_skip) {
            assert_eq!(na, nb);
            let va: Vec<u32> = ta.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect();
            let vb: Vec<u32> = tb.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect();
            assert_eq!(va, vb, "parameter `{na}` mutated on skipped window");
        }

        // Also verify standalone step_vision_batch with NaN skips cleanly without autograd error.
        let nan_vals = trainer.step_vision_batch(&batch_nan).unwrap();
        assert!(!nan_vals.is_finite());
        assert_eq!(trainer.step_count(), 0);

        // Window 2: two clean finite microbatches must succeed and update weights cleanly!
        let mut win_sums2 = [0.0f64; 10];
        let mut win_finite2 = 0u64;
        pending.push((trainer.forward_backward_vision_microbatch(&batch_good, 1.0, 0.5).unwrap(), 1));
        pending.push((trainer.forward_backward_vision_microbatch(&batch_good, 1.0, 0.5).unwrap(), 1));
        let ok2 = flush_pending_window(
            &mut pending,
            &mut sums,
            &mut finite_samples,
            &mut win_sums2,
            &mut win_finite2,
        )
        .unwrap();
        assert!(ok2, "clean follow-up window must be finite");
        assert_eq!(win_finite2, 2);
        let applied2 = trainer.apply_optimizer_step(2, ok2).unwrap();
        assert!(applied2, "clean follow-up window must apply optimizer step");
        assert_eq!(trainer.step_count(), 1);
        for nt in trainer.model().named_tensors() {
            let vals = nt.tensor.to_device(Device::Cpu).unwrap().to_vec::<f32>().unwrap();
            assert!(vals.iter().all(|v| v.is_finite()), "non-finite model tensor `{}`", nt.name);
        }
    }

    #[test]
    fn vision_only_non_finite_second_microbatch_skips_cleanly_cpu_and_gpu() {
        verify_non_finite_second_microbatch_in_grad_accum_window(Device::Cpu, false);

        let Ok(ctx) = folo_gpu::GpuContext::shared() else {
            return;
        };
        if ctx.summary().device_type == "Cpu" {
            return;
        }
        let Ok(gpu_dev) = folo_gpu::init() else {
            return;
        };
        verify_non_finite_second_microbatch_in_grad_accum_window(gpu_dev, false);
        if ctx.caps().shader_f16 {
            verify_non_finite_second_microbatch_in_grad_accum_window(gpu_dev, true);
        }
    }
}
