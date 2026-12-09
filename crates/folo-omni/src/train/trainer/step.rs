//! Microbatch forward/backward steps, optimizer update, validation, and loss aggregation helpers
//! for [`super::OmniTrainer`].

use folo_api::OmniTrainMode;
use folo_core::{Device, Tensor, no_grad};
use folo_data::world::{FrameBox, ResizeMode, SequenceBatch, WorldBoxSidecar, WorldDataset, resize_frame};
use folo_data::{Batch, Image};
use folo_nn::{ModelEma, Module};
use folo_vision::loss::{ImageTargets, o2m_weight};
use folo_world::{RolloutEngine, WorldEvalConfig, WorldEvaluator, apply_context_noise};

use super::super::batch::{
    OmniBpttOptions, apply_self_forcing, compute_omni_bptt_microbatch, effective_self_forcing_prob,
    unpack_omni_batch,
};
use super::{OmniTrainer, TrainDataSource};
use crate::config::OmniModelConfig;
use crate::error::{OmniError, Result};
use crate::model::FoloOmniModel;
use crate::objective::{OmniLossValues, frame_boxes_to_image_targets};

/// Maximum number of deterministically sampled frames evaluated per validation episode when
/// computing `Joint`-mode `val_det_loss` so validation remains fast even on long video episodes.
const VAL_DET_MAX_FRAMES_PER_EPISODE: usize = 8;

/// Exact lookup table mapping `u8` RGB pixels `0..=255` to `[-1.0, 1.0]`.
const U8_TO_NEG_ONE_ONE: [f32; 256] = {
    let mut t = [0.0f32; 256];
    let mut i = 0usize;
    while i < 256 {
        t[i] = i as f32 * (2.0 / 255.0) - 1.0;
        i += 1;
    }
    t[255] = 1.0;
    t
};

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
            TrainDataSource::World { val_ds: Some(vds), val_boxes, .. } => {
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
                let val_det_loss = if self.cfg.mode == OmniTrainMode::Joint
                    && let Some(sidecar) = val_boxes.as_ref()
                {
                    self.eval_world_val_det_loss(engine.model(), vds.as_ref(), sidecar)?
                } else {
                    None
                };
                Ok((res.report.psnr_1step, val_det_loss))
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

    /// Evaluate deterministic validation detection loss on `vds` using `eval_model`'s active
    /// inference detection head (`O2o` with one-to-one assignment when `o2o_head = true` and
    /// `head_mode = HeadMode::O2o`, else `O2m` with one-to-many assignment).
    ///
    /// Samples up to `VAL_DET_MAX_FRAMES_PER_EPISODE` evenly-spaced frames per episode across the
    /// first `cfg.val_episodes` sidecar-matched episodes (guaranteeing a positive frame is included
    /// when an episode only carries sparse annotations, and scanning subsequent episodes if the
    /// initial `val_episodes` are all-background). Returns `Ok(None)` cleanly if no GT boxes exist
    /// or any validation chunk produces a non-finite detection loss.
    fn eval_world_val_det_loss(
        &self,
        eval_model: &FoloOmniModel,
        vds: &dyn WorldDataset,
        sidecar: &WorldBoxSidecar,
    ) -> Result<Option<f32>> {
        if vds.is_empty() || self.cfg.val_episodes == 0 {
            return Ok(None);
        }
        let mcfg = eval_model.config();
        let target_w = mcfg.image_size[0] as u32;
        let target_h = mcfg.image_size[1] as u32;
        let num_classes = mcfg.num_classes;

        let mut selected: Vec<(usize, usize, ImageTargets)> = Vec::new();
        let mut episodes_used = 0usize;
        let mut total_gt_boxes = 0usize;
        let mut next_ep = 0usize;

        for ep in 0..vds.len() {
            if episodes_used >= self.cfg.val_episodes {
                break;
            }
            next_ep = ep + 1;
            let ep_id = vds.episode_id(ep);
            let Some(ep_boxes) = sidecar.episodes.get(ep_id) else {
                continue;
            };
            let ep_len = vds.episode_len(ep);
            if ep_boxes.len() != ep_len {
                return Err(OmniError::Invalid(format!(
                    "validation world box sidecar for episode {ep_id:?} has {} frames, expected {ep_len}",
                    ep_boxes.len()
                )));
            }
            if ep_len == 0 {
                continue;
            }
            let sampled = sample_val_frames_with_boxes(
                ep_boxes,
                VAL_DET_MAX_FRAMES_PER_EPISODE,
                target_h,
                target_w,
                num_classes,
            )?;
            for (fi, tgt) in sampled {
                total_gt_boxes += tgt.boxes.len();
                selected.push((ep, fi, tgt));
            }
            episodes_used += 1;
        }

        // If the initial `val_episodes` were all-background, scan remaining episodes so a boxed
        // validation split still reports `val_det_loss` when later episodes contain GT boxes.
        if total_gt_boxes == 0 && next_ep < vds.len() {
            let mut fallback_selected: Vec<(usize, usize, ImageTargets)> = Vec::new();
            let mut fallback_eps = 0usize;
            for ep in next_ep..vds.len() {
                if fallback_eps >= self.cfg.val_episodes {
                    break;
                }
                let ep_id = vds.episode_id(ep);
                let Some(ep_boxes) = sidecar.episodes.get(ep_id) else {
                    continue;
                };
                let ep_len = vds.episode_len(ep);
                if ep_boxes.len() != ep_len {
                    return Err(OmniError::Invalid(format!(
                        "validation world box sidecar for episode {ep_id:?} has {} frames, expected {ep_len}",
                        ep_boxes.len()
                    )));
                }
                if ep_len == 0 {
                    continue;
                }
                let sampled = sample_val_frames_with_boxes(
                    ep_boxes,
                    VAL_DET_MAX_FRAMES_PER_EPISODE,
                    target_h,
                    target_w,
                    num_classes,
                )?;
                let ep_gt: usize = sampled.iter().map(|(_, t)| t.boxes.len()).sum();
                if ep_gt > 0 {
                    total_gt_boxes += ep_gt;
                    for (fi, tgt) in sampled {
                        fallback_selected.push((ep, fi, tgt));
                    }
                    fallback_eps += 1;
                }
            }
            if total_gt_boxes > 0 {
                selected = fallback_selected;
            }
        }

        if selected.is_empty() || total_gt_boxes == 0 {
            return Ok(None);
        }

        let _ng = no_grad();
        let chunk_size = self.cfg.batch_size.max(1);
        let target_size = [target_w, target_h];
        let mut sum_det = 0.0f64;
        let mut total_n = 0u64;

        for chunk in selected.chunks(chunk_size) {
            let b_n = chunk.len();
            let mut planar = Vec::with_capacity(b_n * 3 * (target_w as usize) * (target_h as usize));
            let mut chunk_targets = Vec::with_capacity(b_n);
            for (ep, fi, tgt) in chunk {
                let raw = vds.get_frame(*ep, *fi)?;
                let img = if [raw.width, raw.height] == target_size {
                    raw
                } else {
                    resize_frame(&raw, target_size, ResizeMode::default())
                };
                append_image_neg_one_planar(&img, &mut planar)?;
                chunk_targets.push(tgt.clone());
            }
            let mut imgs = Tensor::from_vec(planar, [b_n, 3, target_h as usize, target_w as usize])?;
            if !self.cfg.device.is_cpu() {
                imgs = imgs.to_device(self.cfg.device)?;
            }
            let loss = self.objective.compute_vision_only_targets(eval_model, &imgs, &chunk_targets, 0.5)?;
            if !loss.det.is_finite() {
                return Ok(None);
            }
            sum_det += loss.det as f64 * b_n as f64;
            total_n += b_n as u64;
        }

        Ok((total_n > 0).then_some((sum_det / total_n as f64) as f32))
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

/// Deterministic evenly-spaced frame indices covering `[0, ep_len)` (`<= max_frames` frames).
fn sample_val_frame_indices(ep_len: usize, max_frames: usize) -> Vec<usize> {
    if ep_len == 0 || max_frames == 0 {
        return Vec::new();
    }
    if ep_len <= max_frames {
        return (0..ep_len).collect();
    }
    if max_frames == 1 {
        return vec![0];
    }
    let span = (ep_len - 1) as u128;
    let denom = (max_frames - 1) as u128;
    (0..max_frames).map(|i| ((i as u128 * span) / denom) as usize).collect()
}

/// Sample up to `max_frames` frames from `ep_boxes`, preserving evenly-spaced background coverage
/// while guaranteeing that if `ep_boxes` contains any valid GT box on an unsampled frame, the
/// nearest sampled slot is replaced by that positive frame in sorted order.
fn sample_val_frames_with_boxes(
    ep_boxes: &[Vec<FrameBox>],
    max_frames: usize,
    pixel_h: u32,
    pixel_w: u32,
    num_classes: usize,
) -> Result<Vec<(usize, ImageTargets)>> {
    let mut indices = sample_val_frame_indices(ep_boxes.len(), max_frames);
    if indices.is_empty() {
        return Ok(Vec::new());
    }
    let frame_box_slices: Vec<Vec<FrameBox>> = indices.iter().map(|&fi| ep_boxes[fi].clone()).collect();
    let mut targets = frame_boxes_to_image_targets(&frame_box_slices, pixel_h, pixel_w, num_classes)?;

    if targets.iter().all(|t| t.boxes.is_empty()) {
        for (fi, boxes) in ep_boxes.iter().enumerate() {
            if boxes.is_empty() || indices.binary_search(&fi).is_ok() {
                continue;
            }
            let mut single =
                frame_boxes_to_image_targets(std::slice::from_ref(boxes), pixel_h, pixel_w, num_classes)?;
            let tgt = single.pop().expect("single slice");
            if !tgt.boxes.is_empty() {
                let replace_pos = indices
                    .iter()
                    .enumerate()
                    .min_by_key(|&(_, &idx)| idx.abs_diff(fi))
                    .map(|(pos, _)| pos)
                    .expect("non-empty indices");
                indices[replace_pos] = fi;
                targets[replace_pos] = tgt;
                let mut pairs: Vec<(usize, ImageTargets)> = indices.into_iter().zip(targets).collect();
                pairs.sort_by_key(|(idx, _)| *idx);
                return Ok(pairs);
            }
        }
    }

    Ok(indices.into_iter().zip(targets).collect())
}

fn append_image_neg_one_planar(img: &Image, out: &mut Vec<f32>) -> Result<()> {
    let plane = (img.width as usize) * (img.height as usize);
    if img.data.len() != plane * 3 {
        return Err(OmniError::Invalid(format!(
            "validation image buffer length {} does not match {}x{}x3",
            img.data.len(),
            img.width,
            img.height
        )));
    }
    let base = out.len();
    out.resize(base + 3 * plane, 0.0);
    let dst = &mut out[base..];
    let (r, rest) = dst.split_at_mut(plane);
    let (g, b) = rest.split_at_mut(plane);
    for (idx, px) in img.data.as_chunks::<3>().0.iter().enumerate() {
        r[idx] = U8_TO_NEG_ONE_ONE[px[0] as usize];
        g[idx] = U8_TO_NEG_ONE_ONE[px[1] as usize];
        b[idx] = U8_TO_NEG_ONE_ONE[px[2] as usize];
    }
    Ok(())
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

#[cfg(test)]
mod tests {
    use super::sample_val_frame_indices;

    #[test]
    fn sample_val_frame_indices_bounds_and_spacing() {
        assert_eq!(sample_val_frame_indices(0, 8), Vec::<usize>::new());
        assert_eq!(sample_val_frame_indices(5, 0), Vec::<usize>::new());
        assert_eq!(sample_val_frame_indices(5, 1), vec![0]);
        assert_eq!(sample_val_frame_indices(5, 8), vec![0, 1, 2, 3, 4]);
        assert_eq!(sample_val_frame_indices(8, 8), vec![0, 1, 2, 3, 4, 5, 6, 7]);

        let nine = sample_val_frame_indices(9, 8);
        assert_eq!(nine.len(), 8);
        assert_eq!(nine[0], 0);
        assert_eq!(*nine.last().unwrap(), 8);
        assert!(nine.windows(2).all(|w| w[0] < w[1]));

        let hundred = sample_val_frame_indices(100, 8);
        assert_eq!(hundred.len(), 8);
        assert_eq!(hundred[0], 0);
        assert_eq!(*hundred.last().unwrap(), 99);
        assert!(hundred.windows(2).all(|w| w[0] < w[1]));
    }
}
