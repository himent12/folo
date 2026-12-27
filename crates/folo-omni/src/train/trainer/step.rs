//! Microbatch forward/backward steps (with deferred GPU scalar readbacks and single-sync fused
//! loss + `unscale_clip_device_prepare` optimizer updates to keep `forward -> backward -> step`
//! pipelined), encoder-freeze RAII guard, CPU weight snapshots, and loss aggregation helpers for
//! [`super::OmniTrainer`].

use folo_api::OmniTrainMode;
use folo_core::{DType, Device, Tensor, no_grad, with_autocast};
use folo_data::Batch;
use folo_data::world::SequenceBatch;
use folo_nn::{ModelEma, Module};
use folo_vision::loss::o2m_weight;
use folo_world::{SpatialCodec, apply_context_noise};

use super::super::batch::{
    OmniBpttOptions, U8_TO_NEG_ONE_LUT, apply_self_forcing, bptt_frames, compute_omni_bptt_microbatch,
    effective_self_forcing_prob, unpack_omni_batch,
};
use super::super::config::OmniAdaptScope;
use super::super::latent::auto_latent_encode_batch;
use super::{OmniTrainer, TrainDataSource};
use crate::config::OmniModelConfig;
use crate::error::{OmniError, Result, ensure_omni};
use crate::model::FoloOmniModel;
use crate::objective::flow_losses::TeacherPerceptionCacheGuard;
use crate::objective::{JointStepOptions, NUM_LOSS_SLOTS, OmniLossTensors, OmniLossValues};

/// RAII guard restoring `requires_grad` on parameters frozen by [`OmniAdaptScope`] and/or
/// `freeze_encoder_epochs` when a step/epoch completes, stops early, or returns an error.
pub(super) struct RestoreGrad(Vec<(Tensor, bool)>);

impl RestoreGrad {
    /// Freeze every parameter excluded by `scope` and (when `freeze_encoder` is true) every
    /// `encoder.*` and `neck.*` parameter, restoring original `requires_grad` flags on drop.
    pub(super) fn freeze_for_step(
        model: &FoloOmniModel,
        scope: OmniAdaptScope,
        freeze_encoder: bool,
    ) -> Self {
        if scope == OmniAdaptScope::Full && !freeze_encoder {
            return Self(Vec::new());
        }
        let mut saved = Vec::new();
        for (name, p) in model.named_parameters() {
            let outside_scope = !scope.trains_param(&name);
            let enc_frozen = freeze_encoder && (name.starts_with("encoder.") || name.starts_with("neck."));
            if outside_scope || enc_frozen {
                let prev = p.requires_grad();
                p.set_requires_grad(false);
                saved.push((p, prev));
            }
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
///   and the packed `[12]` on-device loss tensor is deferred to the end of the accumulation window
///   for a single batched GPU→CPU readback (fused with `unscale_clip_device_prepare` when no
///   auxiliary vision batch is due).
pub(super) enum PendingMicrobatchLoss {
    Immediate(OmniLossValues, bool),
    Deferred { packed: Tensor, known_finite: bool },
}

/// Finite samples contribute to both the current step and the epoch in arrival order.
#[derive(Default)]
pub(super) struct LossSums {
    sums: [f64; NUM_LOSS_SLOTS],
    pub(super) finite_samples: u64,
}

impl LossSums {
    fn add(&mut self, values: &OmniLossValues, samples: usize) {
        for (sum, value) in self.sums.iter_mut().zip(values.as_array()) {
            *sum += value as f64 * samples as f64;
        }
    }

    pub(super) fn average(&self, samples: u64) -> OmniLossValues {
        if self.finite_samples > 0 {
            let denom = self.finite_samples as f64;
            OmniLossTensors::values_from_array(&self.sums.map(|s| (s / denom) as f32))
        } else if samples > 0 {
            OmniLossTensors::values_from_array(&[f32::NAN; NUM_LOSS_SLOTS])
        } else {
            OmniLossValues::default()
        }
    }
}

#[derive(Default)]
pub(super) struct TrainingLosses {
    pub(super) epoch: LossSums,
    pub(super) window: LossSums,
}

impl TrainingLosses {
    // Auxiliary batches add loss, but do not count the same samples twice.
    pub(super) fn add(&mut self, loss: &OmniLossValues, n: usize) {
        self.epoch.add(loss, n);
        self.window.add(loss, n);
    }

    /// Both readback paths must count every finite microbatch in the original order.
    fn resolve_window(
        &mut self,
        pending: &mut Vec<(PendingMicrobatchLoss, usize)>,
        mut deferred_iter: impl Iterator<Item = OmniLossValues>,
    ) -> bool {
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
                self.record(&bl, b_n);
            }
            window_finite &= mb_finite;
        }
        window_finite
    }

    fn record(&mut self, loss: &OmniLossValues, n: usize) {
        self.add(loss, n);
        self.epoch.finite_samples += n as u64;
        self.window.finite_samples += n as u64;
    }
}

impl OmniTrainer {
    /// Run one standalone world microbatch + optimizer step directly (useful for tests/custom loops).
    ///
    /// Enforces auxiliary vision reattachment on resumed co-training checkpoints and honors the
    /// configured `aux_vision_every` co-training cadence when an auxiliary vision dataset is attached.
    pub fn step_world_batch(&mut self, batch: &SequenceBatch) -> Result<OmniLossValues> {
        self.ensure_aux_reattached()?;
        self.ensure_teacher_attached()?;
        let _freeze_guard = RestoreGrad::freeze_for_step(
            &self.model,
            self.cfg.adapt_scope,
            self.start_epoch < self.cfg.freeze_encoder_epochs,
        );
        let n = batch.len().max(1);
        let steps_per_epoch =
            self.source.batches_per_epoch().div_ceil(self.cfg.grad_accum_steps).max(1) as u64;
        let o2m_w = o2m_weight(self.start_epoch, self.cfg.epochs);
        // A caller-supplied batch starts at frame zero, without the loader's Self-Forcing prefix.
        let pending =
            self.forward_backward_world_microbatch(batch, n as f32, Some(0), steps_per_epoch, o2m_w)?;
        if !self.aux_due() {
            return self.commit_single(pending, n, true);
        }

        // Standalone calls report the original non-finite world loss, or NaNs
        // when only the auxiliary batch failed. Epochs average finite rows.
        let (world, finite) = resolve_single_pending(pending)?;
        let mut losses = TrainingLosses::default();
        if finite {
            losses.record(&world, n);
        }
        let (ok, aux_ran) = self.maybe_accumulate_aux_vision(n, finite, o2m_w, &mut losses)?;
        if self.apply_optimizer_step(n, ok)? {
            self.commit_world_step(&world, aux_ran);
        }
        if !aux_ran {
            return Ok(world);
        }
        if !ok {
            losses.window.finite_samples = 0;
        }
        Ok(losses.window.average(n as u64))
    }

    /// Run one standalone static-image vision microbatch + optimizer step directly.
    ///
    /// Enforces auxiliary vision reattachment on resumed co-training checkpoints.
    pub fn step_vision_batch(&mut self, batch: &Batch) -> Result<OmniLossValues> {
        self.ensure_aux_reattached()?;
        let _freeze_guard = RestoreGrad::freeze_for_step(
            &self.model,
            self.cfg.adapt_scope,
            self.start_epoch < self.cfg.freeze_encoder_epochs,
        );
        let n = batch.len().max(1);
        let o2m_w = o2m_weight(self.start_epoch, self.cfg.epochs);
        let pending = self.forward_backward_vision_microbatch(batch, n as f32, o2m_w)?;
        self.commit_single(pending, n, false)
    }

    fn commit_single(
        &mut self,
        pending: PendingMicrobatchLoss,
        n: usize,
        world: bool,
    ) -> Result<OmniLossValues> {
        let mut losses = TrainingLosses::default();
        let applied = self.flush_and_apply_window_no_aux(&mut vec![(pending, n)], n, &mut losses)?;
        let values = losses.window.average(n as u64);
        if applied && world {
            self.commit_world_step(&values, false);
        }
        Ok(values)
    }

    pub(super) fn aux_due(&self) -> bool {
        self.aux_vision.as_ref().is_some_and(|aux| aux.is_due(self.cfg.aux_vision_every))
    }

    pub(super) fn commit_world_step(&mut self, world_loss: &OmniLossValues, aux_ran: bool) {
        if let Some(aux) = &mut self.aux_vision {
            aux.commit_step(self.cfg.aux_vision_every, aux_ran);
        }
        // Use raw world losses before the auxiliary contribution.
        if self.cfg.adaptive_task_balance && self.cfg.mode == OmniTrainMode::Joint {
            self.task_balance.update(world_loss.flow, world_loss.det);
        }
    }

    pub(super) fn forward_backward_world_microbatch(
        &mut self,
        batch: &SequenceBatch,
        loss_scale_factor: f32,
        prefix_override: Option<usize>,
        steps_per_epoch: u64,
        o2m_w: f32,
    ) -> Result<PendingMicrobatchLoss> {
        let (prefix_offset, has_rewards, has_dones) = match &self.source {
            TrainDataSource::World { loader_prefix_offset, has_rewards, has_dones, .. }
            | TrainDataSource::LatentWorld { loader_prefix_offset, has_rewards, has_dones, .. } => {
                (prefix_override.unwrap_or(*loader_prefix_offset), *has_rewards, *has_dones)
            }
            TrainDataSource::Vision { .. } => {
                return Err(OmniError::Invalid("step_world_batch called on a VisionOnly OmniTrainer".into()));
            }
        };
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
        let det_loss_scale = self.task_balance_det_scale();

        let rng = self
            .rng
            .streams
            .get_mut("omni")
            .ok_or_else(|| OmniError::Invalid("missing `omni` RNG stream".into()))?;
        let teacher = self.ema.as_ref().map(ModelEma::module);

        let use_teacher_cache = self.cfg.objective.shortcut_consistency_weight > 0.0
            && self.cfg.objective.flow_straightness_weight > 0.0;
        let vision_teacher = self.vision_teacher.as_ref().filter(|teacher| teacher.config().enabled);
        let (tensors, step_pseudo_boxes, step_sf_replacements) = if self.cfg.bptt_steps > 1 {
            let frames = bptt_frames(batch, self.model.config())?;
            let _amp = self.cfg.amp.then(folo_core::autocast);
            let _teacher_cache = use_teacher_cache.then(TeacherPerceptionCacheGuard::enter);
            compute_omni_bptt_microbatch(
                &self.objective,
                &self.model,
                teacher,
                vision_teacher,
                batch,
                &frames,
                OmniBpttOptions {
                    cfg: &self.cfg,
                    has_rewards,
                    has_dones,
                    use_boxes,
                    self_forcing_prob: eff_sf_prob,
                    o2m_w,
                    det_loss_scale,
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
            let pseudo_gen = if let Some(vt) = vision_teacher {
                vt.resolve_step_boxes(&mut unpacked, self.model.config(), None)?
            } else {
                0
            };
            let mut sf_replacements = 0u64;
            if let Some(ref chain) = sf_chain {
                sf_replacements =
                    chain.masks.iter().flat_map(|m| m.iter()).filter(|&&v| v > 0.0).count() as u64;
                unpacked.ctx = apply_self_forcing(
                    &self.model,
                    &unpacked.ctx,
                    chain,
                    self.cfg.self_forcing_action_drop_prob,
                    self.cfg.self_forcing_ode_steps,
                    self.cfg.amp,
                    rng,
                )?;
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
            let (tensors, _, _) = {
                let _amp = self.cfg.amp.then(folo_core::autocast);
                let _teacher_cache = use_teacher_cache.then(TeacherPerceptionCacheGuard::enter);
                self.objective.compute_joint_step_tensors(
                    &self.model,
                    teacher,
                    &unpacked.x1,
                    &unpacked.ctx,
                    &unpacked.act,
                    unpacked.rew.as_ref(),
                    unpacked.done.as_ref(),
                    unpacked.current.boxes.as_deref(),
                    unpacked.next.boxes.as_deref(),
                    None,
                    JointStepOptions {
                        o2m_w,
                        det_loss_scale,
                        cur_is_pseudo: unpacked.current.pseudo.as_deref(),
                        next_is_pseudo: unpacked.next.pseudo.as_deref(),
                        pseudo_label_weight: vision_teacher.map_or(1.0, |vt| vt.config().pseudo_label_weight),
                        ..Default::default()
                    },
                    rng,
                )?
            };
            (tensors, pseudo_gen, sf_replacements)
        };
        if step_pseudo_boxes > 0 {
            self.teacher_pseudo_boxes_generated =
                self.teacher_pseudo_boxes_generated.saturating_add(step_pseudo_boxes);
        }
        if step_sf_replacements > 0 {
            self.self_forcing_replacements =
                self.self_forcing_replacements.saturating_add(step_sf_replacements);
        }

        if self.cfg.device.is_cpu() {
            let vals = tensors.download_values(Device::Cpu)?;
            let total = tensors.total.clone();
            let ok = tensors.known_finite && vals.is_finite() && total.requires_grad();
            drop(tensors);
            if ok {
                self.backward_and_accumulate(total, loss_scale_factor)?;
            }
            Ok(PendingMicrobatchLoss::Immediate(vals, ok))
        } else {
            let packed = tensors.pack_12(self.cfg.device)?;
            let total = tensors.total.clone();
            let can_backward = tensors.known_finite && total.requires_grad();
            drop(tensors);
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
        let model_in = if let Some(ref vae) = self.vae
            && !self.model.config().pixel_perception
        {
            let [_, _, h, w] = batch.shape;
            let max_enc = auto_latent_encode_batch(vae, [w as u32, h as u32]);
            encode_vision_batch_chunked(vae, batch, self.cfg.device, max_enc)?
        } else {
            vision_batch_to_neg_one_tensor(batch, self.cfg.device)?
        };
        let (det_t, det_known_finite) = {
            let _amp = self.cfg.amp.then(folo_core::autocast);
            let lcfg = &self.objective.config().loss_cfg;
            let target_weights = (lcfg.pseudo_weight_gamma > 0.0 || lcfg.pseudo_ignore_below > 0.0)
                .then_some(batch.target_weights.as_deref())
                .flatten();
            self.objective.compute_vision_only_step_tensor(
                &self.model,
                &model_in,
                &batch.targets,
                target_weights,
                o2m_w,
                self.rng.streams.get_mut("omni"),
            )?
        };
        drop(model_in);
        if self.cfg.device.is_cpu() {
            let vals = OmniLossValues::vision_only(&det_t)?;
            let ok = det_known_finite && vals.is_finite() && det_t.requires_grad();
            if ok {
                self.backward_and_accumulate(det_t, loss_scale_factor)?;
            }
            Ok(PendingMicrobatchLoss::Immediate(vals, ok))
        } else {
            let packed = with_autocast(false, || -> Result<Tensor> {
                let d1 = det_t.detach().reshape([1])?;
                let z3 = Tensor::zeros_with([3], DType::F32, self.cfg.device)?;
                let z7 = Tensor::zeros_with([7], DType::F32, self.cfg.device)?;
                Ok(Tensor::cat(&[d1.clone(), z3, d1, z7], 0)?)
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
        let grads = scaled.backward_consuming()?;
        self.acc.add_owned(grads)?;
        Ok(())
    }

    fn commit_scaled_optimizer_step(&mut self) -> Result<()> {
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
        Ok(())
    }

    fn inv_scale(&self, window_samples: usize) -> f32 {
        let inv_samples = 1.0f32 / (window_samples.max(1) as f32);
        self.scaler.as_ref().map_or(inv_samples, |sc| sc.inv_scale() * inv_samples)
    }

    /// Resolve `pending` microbatch losses AND run `unscale_clip` + optimizer update in ONE
    /// single GPU→CPU sync (`folo_gpu::download_many_deferred`) whenever running on GPU without
    /// a due auxiliary vision batch, overlapping gradient scaling (`plan.apply()`) with readback.
    pub(super) fn flush_and_apply_window_no_aux(
        &mut self,
        pending: &mut Vec<(PendingMicrobatchLoss, usize)>,
        window_samples: usize,
        losses: &mut TrainingLosses,
    ) -> Result<bool> {
        let all_deferred_known_finite = !pending.is_empty()
            && pending
                .iter()
                .all(|(item, _)| matches!(item, PendingMicrobatchLoss::Deferred { known_finite: true, .. }));
        if all_deferred_known_finite
            && self.acc.has_grads()
            && let Some(ctx) = folo_gpu::context_for(self.cfg.device)
        {
            let (clip, inv_scale) = (self.cfg.grad_clip as f64, self.inv_scale(window_samples));

            let joined;
            fn packed(item: &PendingMicrobatchLoss) -> &Tensor {
                match item {
                    PendingMicrobatchLoss::Deferred { packed, .. } => packed,
                    PendingMicrobatchLoss::Immediate(..) => unreachable!("all losses deferred"),
                }
            }
            let joined_losses = if pending.len() == 1 {
                packed(&pending[0].0)
            } else {
                let tensors: Vec<_> = pending.iter().map(|(item, _)| packed(item)).collect();
                joined = with_autocast(false, || Tensor::cat(&tensors, 0))?;
                &joined
            };
            if let Some((loss_tensor, grads_finite)) =
                self.unscale_on_device(&ctx, inv_scale, clip, Some(joined_losses))?
            {
                let raw_vals = loss_tensor.expect("requested losses").to_vec::<f32>()?;
                let values =
                    raw_vals.as_chunks::<NUM_LOSS_SLOTS>().0.iter().map(OmniLossTensors::values_from_array);
                let window_finite = losses.resolve_window(pending, values);
                return self.finish_optimizer_step(window_finite && grads_finite);
            }
        }

        let wf = flush_pending_window(pending, losses)?;
        self.apply_optimizer_step(window_samples, wf)
    }

    /// Submit the finite flag together with any pending losses. Clipping can
    /// run during readback. A missing device plan leaves CPU fallback to the caller.
    fn unscale_on_device(
        &mut self,
        ctx: &folo_gpu::GpuContext,
        inv_scale: f32,
        clip: f64,
        losses: Option<&Tensor>,
    ) -> Result<Option<(Option<Tensor>, bool)>> {
        let download = |flag: &Tensor| {
            if let Some(loss) = losses {
                folo_gpu::download_many_deferred(ctx, &[loss, flag])
            } else {
                folo_gpu::download_many_deferred(ctx, &[flag])
            }
        };
        let flag;
        let mut downloads = if clip > 0.0 {
            let Some(plan) = self.acc.unscale_clip_device_prepare(inv_scale, clip)? else {
                return Ok(None);
            };
            let dl = download(plan.finite_scalar())?;
            plan.apply()?;
            ctx.flush();
            dl
        } else {
            let Some(status) = self.acc.unscale_prepare_device(inv_scale)? else { return Ok(None) };
            flag = status;
            download(&flag)?
        }
        .into_iter();
        let loss = losses.map(|_| downloads.next().expect("loss").finish()).transpose()?;
        let status = downloads.next().expect("finite flag").finish()?;
        let finite =
            if clip > 0.0 { status.item::<f32>()?.is_finite() } else { status.to_vec::<u32>()?[0] == 0 };
        Ok(Some((loss, finite)))
    }

    fn finish_optimizer_step(&mut self, finite: bool) -> Result<bool> {
        if let Some(ref mut sc) = self.scaler {
            sc.update(!finite);
        }
        if finite {
            self.commit_scaled_optimizer_step()?;
        }
        self.acc.zero();
        Ok(finite)
    }

    pub(super) fn apply_optimizer_step(
        &mut self,
        window_samples: usize,
        window_finite: bool,
    ) -> Result<bool> {
        let (clip, inv_scale) = (self.cfg.grad_clip as f64, self.inv_scale(window_samples));

        let grads_finite = if !window_finite {
            false
        } else if self.acc.has_grads()
            && let Some(ctx) = folo_gpu::context_for(self.cfg.device)
        {
            match self.unscale_on_device(&ctx, inv_scale, clip, None)? {
                Some((_, finite)) => finite,
                None => self.acc.unscale_clip(inv_scale, clip)?,
            }
        } else {
            self.acc.unscale_clip(inv_scale, clip)?
        };

        self.finish_optimizer_step(window_finite && grads_finite)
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
    losses: &mut TrainingLosses,
) -> Result<bool> {
    let mut deferred_tensors = Vec::new();
    for (item, _) in pending.iter() {
        if let PendingMicrobatchLoss::Deferred { packed, .. } = item {
            deferred_tensors.push(packed.clone());
        }
    }
    let deferred_iter = OmniLossTensors::download_packed_many(&deferred_tensors)?.into_iter();
    Ok(losses.resolve_window(pending, deferred_iter))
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
    ensure_omni!(
        dst_tensors.len() == snapshot.len(),
        "into_best_model: CPU snapshot has {} tensors, expected {}",
        snapshot.len(),
        dst_tensors.len()
    );
    for (dst, (name, src_cpu)) in dst_tensors.iter().zip(snapshot) {
        ensure_omni!(
            dst.name == name,
            "into_best_model: CPU snapshot tensor `{name}` does not match model tensor `{}`",
            dst.name
        );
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

pub(crate) fn vision_batch_to_neg_one_tensor(batch: &Batch, device: Device) -> Result<Tensor> {
    let [b, c, h, w] = batch.shape;
    let expected = b
        .checked_mul(c)
        .and_then(|v| v.checked_mul(h))
        .and_then(|v| v.checked_mul(w))
        .ok_or_else(|| OmniError::Invalid("OmniTrainer VisionOnly batch shape overflow".into()))?;
    if !batch.images.is_empty() {
        ensure_omni!(
            batch.images.len() == expected,
            "OmniTrainer VisionOnly batch has {} floats, expected {expected} for shape {:?}",
            batch.images.len(),
            batch.shape
        );
        let scaled: Vec<f32> = batch.images.iter().map(|&v| v * 2.0 - 1.0).collect();
        let t = Tensor::from_vec(scaled, batch.shape)?;
        return Ok(if device.is_cpu() { t } else { t.to_device(device)? });
    }
    if !batch.images_u8.is_empty() {
        ensure_omni!(
            batch.images_u8.len() == expected,
            "OmniTrainer VisionOnly batch has {} u8 pixels, expected {expected} for shape {:?}",
            batch.images_u8.len(),
            batch.shape
        );
        if device.is_cpu() {
            let scaled: Vec<f32> = batch.images_u8.iter().map(|&v| U8_TO_NEG_ONE_LUT[v as usize]).collect();
            return Ok(Tensor::from_vec(scaled, batch.shape)?);
        }
        let _ng = no_grad();
        return with_autocast(false, || -> Result<Tensor> {
            let u8_dev = Tensor::from_slice(&batch.images_u8, batch.shape)?.to_device(device)?;
            Ok(u8_dev.u8_to_float_scale(2.0 / 255.0, DType::F32)?.sub_scalar(1.0)?)
        });
    }
    Err(OmniError::Invalid("OmniTrainer VisionOnly requires non-empty float or u8 images".into()))
}

/// Slice a host RGB `[B, C, H, W]` (`[0, 1]` float or `0..=255` `u8`) [`Batch`] into chunks of at
/// most `max_enc` images on the host before uploading each chunk to `device` and encoding through
/// frozen `vae`.
pub(super) fn encode_vision_batch_chunked(
    vae: &folo_world::WorldVae,
    batch: &Batch,
    device: Device,
    max_enc: usize,
) -> Result<Tensor> {
    let _ng = no_grad();
    let max_enc = max_enc.max(1);
    let [b, c, h, w] = batch.shape;
    let use_u8 = batch.images.is_empty() && !batch.images_u8.is_empty();
    ensure_omni!(
        b > 0 && (!batch.images.is_empty() || !batch.images_u8.is_empty()),
        "OmniTrainer auxiliary vision co-training requires non-empty float or u8 images"
    );
    let frame_elems = c
        .checked_mul(h)
        .and_then(|v| v.checked_mul(w))
        .ok_or_else(|| OmniError::Invalid("OmniTrainer auxiliary vision batch shape overflow".into()))?;
    let expected = b
        .checked_mul(frame_elems)
        .ok_or_else(|| OmniError::Invalid("OmniTrainer auxiliary vision batch length overflow".into()))?;
    let actual = if use_u8 { batch.images_u8.len() } else { batch.images.len() };
    ensure_omni!(
        actual == expected,
        "OmniTrainer auxiliary vision batch has {actual} {}, expected {expected} for shape {:?}",
        if use_u8 { "u8 pixels" } else { "floats" },
        batch.shape
    );
    let mut chunks = Vec::with_capacity(b.div_ceil(max_enc));
    let mut start = 0usize;
    while start < b {
        let len = (b - start).min(max_enc);
        let sub = if use_u8 {
            let slice = &batch.images_u8[start * frame_elems..(start + len) * frame_elems];
            if device.is_cpu() {
                let scaled: Vec<f32> = slice.iter().map(|&v| v as f32 * (1.0 / 255.0)).collect();
                Tensor::from_vec(scaled, [len, c, h, w])?
            } else {
                with_autocast(false, || -> Result<Tensor> {
                    let sub_u8 = Tensor::from_slice(slice, [len, c, h, w])?.to_device(device)?;
                    Ok(sub_u8.u8_to_float_scale(1.0 / 255.0, DType::F32)?)
                })?
            }
        } else {
            let slice = &batch.images[start * frame_elems..(start + len) * frame_elems];
            let mut s = Tensor::from_slice(slice, [len, c, h, w])?;
            if !device.is_cpu() {
                s = s.to_device(device)?;
            }
            s
        };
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
    ensure_omni!(
        ds_classes.len() == mcfg.num_classes,
        "{label} has {} classes ({ds_classes:?}), but model expects num_classes={}",
        ds_classes.len(),
        mcfg.num_classes
    );
    ensure_omni!(
        mcfg.class_names.is_empty() || ds_classes == mcfg.class_names.as_slice(),
        "{label} class order {ds_classes:?} does not match model class_names {:?}",
        mcfg.class_names
    );
    Ok(())
}
