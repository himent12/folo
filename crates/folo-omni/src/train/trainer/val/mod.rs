//! Zero-clone, batched validation (`val_psnr_1step`, `val_det_loss`, zero-extra-forward
//! `val_map50`) and best-checkpoint fitness evaluation (`OmniBestMetric`) for pixel-space,
//! vision-only, and latent-space [`super::OmniTrainer`] runs.

mod psnr_1step;

use folo_api::OmniTrainMode;
use folo_core::{Tensor, no_grad};
use folo_data::world::{FrameBox, ResizeMode, WorldBoxSidecar, WorldDataset, resize_frame};
use folo_data::{Image, ImageMeta};
use folo_nn::Module;
use folo_vision::boxes::Xyxy;
use folo_vision::loss::{ImageTargets, targets_from_normalized};
use folo_vision::metrics::{Evaluator, Truth};
use folo_vision::model::v2::{DEFAULT_IOU_FUSION_ALPHA, HeadOutputV2};
use folo_vision::nms::{Detection, NmsConfig};
use folo_world::{RolloutEngine, SpatialCodec, WorldEvalConfig, WorldEvaluator, WorldVae};

use super::super::latent::auto_latent_encode_batch;
use super::step::vision_batch_to_neg_one_tensor;
use super::{OmniTrainer, TrainDataSource};
use crate::error::{OmniError, Result};
use crate::model::{FoloOmniModel, LatentOmniModel};
use crate::objective::{OmniLossValues, frame_boxes_to_image_targets};
use crate::train::config::OmniBestMetric;

/// Maximum number of deterministically sampled frames evaluated per validation episode when
/// computing `Joint`-mode `val_det_loss` and `val_map50` so validation remains fast even on long
/// video episodes.
const VAL_DET_MAX_FRAMES_PER_EPISODE: usize = 8;

/// Exact lookup table mapping `u8` RGB pixels `0..=255` to `[-1.0, 1.0]`.
pub(super) const U8_TO_NEG_ONE_ONE: [f32; 256] = {
    let mut t = [0.0f32; 256];
    let mut i = 0usize;
    while i < 256 {
        t[i] = i as f32 * (2.0 / 255.0) - 1.0;
        i += 1;
    }
    t[255] = 1.0;
    t
};

/// Exact lookup table mapping `u8` RGB pixels `0..=255` to `[0.0, 1.0]` for [`WorldVae::encode`].
const U8_TO_ZERO_ONE: [f32; 256] = {
    let mut t = [0.0f32; 256];
    let mut i = 0usize;
    while i < 256 {
        t[i] = i as f32 * (1.0 / 255.0);
        i += 1;
    }
    t[255] = 1.0;
    t
};

/// RAII guard temporarily placing a borrowed [`FoloOmniModel`] into `.eval()` mode and restoring
/// `.train()` on drop (including early returns or errors), avoiding full GPU weight cloning on
/// every validation epoch.
pub(super) struct EvalModeGuard<'a> {
    model: &'a FoloOmniModel,
    was_training: bool,
}

impl<'a> EvalModeGuard<'a> {
    pub(super) fn enter(model: &'a FoloOmniModel) -> Self {
        let was_training = model.is_training();
        model.eval();
        Self { model, was_training }
    }
}

impl Drop for EvalModeGuard<'_> {
    fn drop(&mut self) {
        if self.was_training {
            self.model.train();
        }
    }
}

/// Scalar metrics returned by one validation pass, together with applicability flags distinguishing
/// "metric genuinely inapplicable" from "expected metric diverged to non-finite / `None`".
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct ValMetrics {
    pub val_psnr_1step: Option<f32>,
    pub val_det_loss: Option<f32>,
    pub val_map50: Option<f32>,
    /// True when this validation pass attempted world-rollout PSNR evaluation.
    pub expect_psnr: bool,
    /// True when this validation pass attempted boxed detection (`val_det_loss` / `val_map50`)
    /// evaluation (or aborted due to non-finite detection validation loss).
    pub expect_det: bool,
}

/// Compute `(fitness, from_val)` according to `best_metric` and `mode` (higher is better).
///
/// If a weighted validation component was expected/attempted for this pass (`expect_psnr` or
/// `expect_det`) but returned `None`/non-finite (e.g. partial divergence), returns
/// `(f64::NAN, false)` so a partially-diverged checkpoint can never become `is_best` or mix
/// partial and complete scores in the same fitness slot.
pub(super) fn compute_epoch_fitness(
    mode: OmniTrainMode,
    best_metric: OmniBestMetric,
    val: &ValMetrics,
    train_loss: &OmniLossValues,
) -> (f64, bool) {
    let psnr = val.val_psnr_1step.filter(|v| v.is_finite());
    let det_loss = val.val_det_loss.filter(|v| v.is_finite());
    let map50 = val.val_map50.filter(|v| v.is_finite());

    match best_metric {
        OmniBestMetric::ValPsnr => match mode {
            OmniTrainMode::VisionOnly => match det_loss {
                Some(dl) => (-(dl as f64), true),
                None if val.expect_det => (f64::NAN, false),
                None => (-(train_loss.total as f64), false),
            },
            _ => match psnr {
                Some(p) => (p as f64, true),
                None if val.expect_psnr => (f64::NAN, false),
                None => (-(train_loss.total as f64), false),
            },
        },
        OmniBestMetric::ValDetLoss => match det_loss {
            Some(dl) => (-(dl as f64), true),
            None if val.expect_det => (f64::NAN, false),
            None => (-(train_loss.total as f64), false),
        },
        OmniBestMetric::JointComposite { psnr_weight, map50_weight } => {
            let pw = psnr_weight as f64;
            let mw = map50_weight as f64;
            let need_psnr = pw > 0.0 && val.expect_psnr;
            let need_map50 = mw > 0.0 && val.expect_det;
            match (need_psnr, need_map50) {
                (true, true) => match (psnr, map50) {
                    (Some(p), Some(m)) => (pw * (p as f64) + mw * (m as f64), true),
                    _ => (f64::NAN, false),
                },
                (true, false) => match psnr {
                    Some(p) => (pw * (p as f64), true),
                    None => (f64::NAN, false),
                },
                (false, true) => match map50 {
                    Some(m) => (mw * (m as f64), true),
                    None => (f64::NAN, false),
                },
                (false, false) => (-(train_loss.total as f64), false),
            }
        }
    }
}

/// Clip predicted detections to `[x1_min, x2_max] x [y1_min, y2_max]`.
fn clip_detections_to_bounds(
    dets: &[Detection],
    x1_min: f32,
    y1_min: f32,
    x2_max: f32,
    y2_max: f32,
) -> Vec<Detection> {
    dets.iter()
        .map(|d| Detection {
            bbox: Xyxy::new(
                d.bbox.x1.clamp(x1_min, x2_max),
                d.bbox.y1.clamp(y1_min, y2_max),
                d.bbox.x2.clamp(x1_min, x2_max),
                d.bbox.y2.clamp(y1_min, y2_max),
            ),
            ..*d
        })
        .collect()
}

/// Clip predicted detections to the valid letterboxed image content bounds (`ImageMeta`) when
/// available, or `[0, pixel_w] x [0, pixel_h]` for full-frame world images, matching
/// `folo-vision`'s standard validator behavior.
fn clip_detections_to_image(
    dets: &[Detection],
    meta: Option<&ImageMeta>,
    pixel_w: u32,
    pixel_h: u32,
) -> Vec<Detection> {
    if let Some(m) = meta {
        let (fw, fh) = (pixel_w as f32, pixel_h as f32);
        let ([rx, ry], [px, py]) = (m.ratio, m.pad);
        let (x2, y2) = ((px + m.orig_size[0] as f32 * rx).min(fw), (py + m.orig_size[1] as f32 * ry).min(fh));
        clip_detections_to_bounds(dets, px.max(0.0), py.max(0.0), x2, y2)
    } else {
        clip_detections_to_bounds(dets, 0.0, 0.0, pixel_w as f32, pixel_h as f32)
    }
}

/// Compute a safe validation chunk size that respects `WorldVae`'s GPU binding budget when
/// encoding full-resolution RGB frames in latent mode.
fn val_det_chunk_size(batch_size: usize, vae: Option<&WorldVae>, target_size: [u32; 2]) -> usize {
    let base = batch_size.max(1);
    match vae {
        Some(v) => base.min(auto_latent_encode_batch(v, target_size)),
        None => base,
    }
}

#[allow(clippy::too_many_arguments)]
fn add_head_to_evaluator(
    head: &HeadOutputV2,
    targets: &[ImageTargets],
    metas: Option<&[ImageMeta]>,
    pixel_w: u32,
    pixel_h: u32,
    iou_head: bool,
    nms: &NmsConfig,
    evaluator: &mut Evaluator,
) -> Result<()> {
    let iou_alpha = if iou_head { DEFAULT_IOU_FUSION_ALPHA } else { 0.0 };
    let dets_batch = head.detections(nms, iou_alpha)?;
    for (i, (preds, tgt)) in dets_batch.iter().zip(targets.iter()).enumerate() {
        let clipped = clip_detections_to_image(preds, metas.and_then(|ms| ms.get(i)), pixel_w, pixel_h);
        let truths: Vec<Truth> =
            tgt.boxes.iter().zip(tgt.labels.iter()).map(|(&bbox, &class)| Truth { bbox, class }).collect();
        evaluator.add_image(&clipped, &truths);
    }
    Ok(())
}

pub(super) fn fit_frame(img: Image, target_size: [u32; 2]) -> Image {
    if [img.width, img.height] == target_size {
        img
    } else {
        resize_frame(&img, target_size, ResizeMode::default())
    }
}

pub(super) fn append_image_planar_lut(img: &Image, lut: &[f32; 256], out: &mut Vec<f32>) -> Result<()> {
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
        r[idx] = lut[px[0] as usize];
        g[idx] = lut[px[1] as usize];
        b[idx] = lut[px[2] as usize];
    }
    Ok(())
}

impl OmniTrainer {
    pub(super) fn run_validation(&self) -> Result<ValMetrics> {
        match &self.source {
            TrainDataSource::World { val_ds: Some(vds), val_boxes, .. } => {
                let eval_model = self.ema_model().unwrap_or(&self.model);
                let _eval_guard = EvalModeGuard::enter(eval_model);
                let val_psnr_1step = self.eval_world_val_psnr_1step(eval_model, vds.as_ref())?;
                let expect_psnr = !vds.is_empty() && self.cfg.val_episodes > 0;
                let (val_det_loss, val_map50, expect_det) = if self.cfg.mode == OmniTrainMode::Joint
                    && let Some(sidecar) = val_boxes.as_ref()
                {
                    self.eval_world_val_det_and_map50(eval_model, None, vds.as_ref(), sidecar)?
                } else {
                    (None, None, false)
                };
                Ok(ValMetrics { val_psnr_1step, val_det_loss, val_map50, expect_psnr, expect_det })
            }
            TrainDataSource::LatentWorld { val_ds: Some(vds), val_boxes, .. } => {
                let Some(ref vae) = self.vae else {
                    return Err(OmniError::Invalid(
                        "LatentWorld validation requires an owned frozen WorldVae".into(),
                    ));
                };
                let eval_model = self.ema_model().unwrap_or(&self.model).clone_weights()?;
                eval_model.eval();
                let mut eval_vae = vae.clone_weights()?;
                if eval_vae.weight_dtype() != eval_model.weight_dtype() {
                    eval_vae.to_dtype(eval_model.weight_dtype())?;
                }
                if eval_vae.device() != eval_model.device() {
                    eval_vae.to_device(eval_model.device())?;
                }
                eval_vae.eval();
                let latent_model = LatentOmniModel::new(eval_model, eval_vae)?;
                let eval_cfg = self.build_world_eval_cfg();
                let mut engine = RolloutEngine::new(latent_model, self.cfg.sample, self.cfg.seed ^ 0xE7A1)?;
                let res = WorldEvaluator::evaluate_dataset(&mut engine, vds.as_ref(), &eval_cfg)?;
                let expect_psnr = !vds.is_empty() && self.cfg.val_episodes > 0;
                let (val_det_loss, val_map50, expect_det) = if self.cfg.mode == OmniTrainMode::Joint
                    && let Some(sidecar) = val_boxes.as_ref()
                {
                    self.eval_world_val_det_and_map50(
                        engine.model().omni(),
                        Some(engine.model().vae()),
                        vds.as_ref(),
                        sidecar,
                    )?
                } else {
                    (None, None, false)
                };
                Ok(ValMetrics {
                    val_psnr_1step: res.report.psnr_1step,
                    val_det_loss,
                    val_map50,
                    expect_psnr,
                    expect_det,
                })
            }
            TrainDataSource::Vision { val_loader: Some(vloader), .. } => {
                let eval_model = self.ema_model().unwrap_or(&self.model);
                let _eval_guard = EvalModeGuard::enter(eval_model);
                let mcfg = eval_model.config();
                let nms = NmsConfig::val();
                let mut evaluator = Evaluator::new(mcfg.num_classes);
                let _ng = no_grad();
                let mut sum_det = 0.0f64;
                let mut total_n = 0u64;
                let mut total_gt = 0usize;
                let pixel_h = mcfg.image_size[1] as u32;
                let pixel_w = mcfg.image_size[0] as u32;
                for batch_res in vloader.epoch(0) {
                    let batch = batch_res?;
                    let b_n = batch.len();
                    if b_n == 0 {
                        continue;
                    }
                    if batch.shape[2] != pixel_h as usize || batch.shape[3] != pixel_w as usize {
                        return Err(OmniError::Invalid(format!(
                            "vision validation batch spatial shape {:?} does not match model image_size {:?}",
                            &batch.shape[2..],
                            mcfg.image_size
                        )));
                    }
                    let imgs = vision_batch_to_neg_one_tensor(&batch, self.cfg.device)?;
                    let img_targets = targets_from_normalized(&batch.targets, b_n, pixel_h, pixel_w)?;
                    let (loss, head) = self.objective.compute_vision_only_targets_with_head(
                        eval_model,
                        &imgs,
                        &img_targets,
                        0.5,
                    )?;
                    if !loss.det.is_finite() {
                        return Ok(ValMetrics { expect_det: true, ..ValMetrics::default() });
                    }
                    sum_det += loss.det as f64 * b_n as f64;
                    total_n += b_n as u64;
                    total_gt += img_targets.iter().map(|t| t.boxes.len()).sum::<usize>();
                    add_head_to_evaluator(
                        &head,
                        &img_targets,
                        Some(&batch.meta),
                        pixel_w,
                        pixel_h,
                        mcfg.iou_head,
                        &nms,
                        &mut evaluator,
                    )?;
                }
                let mean_det = (total_n > 0).then_some((sum_det / total_n as f64) as f32);
                let map50 = (total_gt > 0).then(|| evaluator.compute().map50).filter(|v| v.is_finite());
                Ok(ValMetrics {
                    val_psnr_1step: None,
                    val_det_loss: mean_det,
                    val_map50: map50,
                    expect_psnr: false,
                    expect_det: total_gt > 0,
                })
            }
            _ => Ok(ValMetrics::default()),
        }
    }

    fn build_world_eval_cfg(&self) -> WorldEvalConfig {
        WorldEvalConfig {
            sample: self.cfg.sample,
            horizon: self.cfg.val_horizon,
            max_episodes: self.cfg.val_episodes,
            counterfactual_pairs: self.cfg.val_episodes.min(4),
            counterfactual_horizon: self.cfg.val_horizon.min(4),
            entity_color_tol: 36,
            seed: self.cfg.seed ^ 0xE7A2,
            ..WorldEvalConfig::default()
        }
    }

    /// Evaluate deterministic validation detection loss AND `mAP@0.50` over the EXACT SAME forward
    /// pass (zero extra forwards) on `vds` using `eval_model`'s active inference detection head
    /// (encoding RGB frames through `vae` first when evaluating a latent-space model).
    ///
    /// Returns `(val_det_loss, val_map50, expect_det)`.
    fn eval_world_val_det_and_map50(
        &self,
        eval_model: &FoloOmniModel,
        vae: Option<&WorldVae>,
        vds: &dyn WorldDataset,
        sidecar: &WorldBoxSidecar,
    ) -> Result<(Option<f32>, Option<f32>, bool)> {
        if vds.is_empty() || self.cfg.val_episodes == 0 {
            return Ok((None, None, false));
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
        // validation split still reports `val_det_loss` & `val_map50` when later episodes have boxes.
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
            return Ok((None, None, false));
        }

        let _ng = no_grad();
        let target_size = [target_w, target_h];
        let chunk_size = val_det_chunk_size(self.cfg.batch_size, vae, target_size);
        let nms = NmsConfig::val();
        let mut evaluator = Evaluator::new(num_classes);
        let mut sum_det = 0.0f64;
        let mut total_n = 0u64;

        for chunk in selected.chunks(chunk_size) {
            let b_n = chunk.len();
            let mut planar = Vec::with_capacity(b_n * 3 * (target_w as usize) * (target_h as usize));
            let mut chunk_targets = Vec::with_capacity(b_n);
            for (ep, fi, tgt) in chunk {
                let img = fit_frame(vds.get_frame(*ep, *fi)?, target_size);
                if vae.is_some() {
                    append_image_planar_lut(&img, &U8_TO_ZERO_ONE, &mut planar)?;
                } else {
                    append_image_planar_lut(&img, &U8_TO_NEG_ONE_ONE, &mut planar)?;
                }
                chunk_targets.push(tgt.clone());
            }
            let mut imgs = Tensor::from_vec(planar, [b_n, 3, target_h as usize, target_w as usize])?;
            if !self.cfg.device.is_cpu() {
                imgs = imgs.to_device(self.cfg.device)?;
            }
            let model_in = if let Some(v) = vae { v.encode(&imgs)? } else { imgs };
            let (loss, head) = self.objective.compute_vision_only_targets_with_head(
                eval_model,
                &model_in,
                &chunk_targets,
                0.5,
            )?;
            if !loss.det.is_finite() {
                return Ok((None, None, true));
            }
            sum_det += loss.det as f64 * b_n as f64;
            total_n += b_n as u64;
            add_head_to_evaluator(
                &head,
                &chunk_targets,
                None,
                target_w,
                target_h,
                mcfg.iou_head,
                &nms,
                &mut evaluator,
            )?;
        }

        let det_loss = (total_n > 0).then_some((sum_det / total_n as f64) as f32);
        let map50 = (total_n > 0).then(|| evaluator.compute().map50).filter(|v| v.is_finite());
        Ok((det_loss, map50, true))
    }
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

#[cfg(test)]
mod tests {
    use folo_api::OmniTrainMode;
    use folo_core::rng::Rng;
    use folo_data::ImageMeta;
    use folo_nn::Module;
    use folo_vision::boxes::Xyxy;
    use folo_vision::nms::Detection;
    use folo_world::{WorldActionConfig, WorldVae, WorldVaeConfig};

    use super::{
        EvalModeGuard, ValMetrics, clip_detections_to_image, compute_epoch_fitness, sample_val_frame_indices,
        val_det_chunk_size,
    };
    use crate::config::{OmniModelConfig, OmniScale};
    use crate::model::FoloOmniModel;
    use crate::objective::OmniLossValues;
    use crate::train::config::OmniBestMetric;

    #[test]
    fn compute_epoch_fitness_honors_all_best_metric_modes_and_rejects_partial_nan() {
        let train = OmniLossValues { total: 0.8, ..OmniLossValues::default() };
        let ep1 = ValMetrics {
            val_psnr_1step: Some(25.0),
            val_det_loss: Some(1.2),
            val_map50: Some(0.20),
            expect_psnr: true,
            expect_det: true,
        };
        let ep2 = ValMetrics {
            val_psnr_1step: Some(24.5),
            val_det_loss: Some(0.6),
            val_map50: Some(0.55),
            expect_psnr: true,
            expect_det: true,
        };

        // ValPsnr favors ep1 (25.0 > 24.5) in Joint mode.
        let (f1, v1) = compute_epoch_fitness(OmniTrainMode::Joint, OmniBestMetric::ValPsnr, &ep1, &train);
        let (f2, v2) = compute_epoch_fitness(OmniTrainMode::Joint, OmniBestMetric::ValPsnr, &ep2, &train);
        assert!(v1 && v2 && f1 > f2);

        // ValDetLoss favors ep2 (-0.6 > -1.2) in Joint mode.
        let (d1, dv1) = compute_epoch_fitness(OmniTrainMode::Joint, OmniBestMetric::ValDetLoss, &ep1, &train);
        let (d2, dv2) = compute_epoch_fitness(OmniTrainMode::Joint, OmniBestMetric::ValDetLoss, &ep2, &train);
        assert!(dv1 && dv2 && d2 > d1);

        // JointComposite(1.0, 20.0) gives ep1 = 29.0 vs ep2 = 35.5 -> favors ep2!
        let jc = OmniBestMetric::joint_balanced();
        let (c1, cv1) = compute_epoch_fitness(OmniTrainMode::Joint, jc, &ep1, &train);
        let (c2, cv2) = compute_epoch_fitness(OmniTrainMode::Joint, jc, &ep2, &train);
        assert!(cv1 && cv2 && (c1 - 29.0).abs() < 1e-6 && (c2 - 35.5).abs() < 1e-6 && c2 > c1);

        // Partial-NaN rejection: detection diverged while PSNR stayed finite (and vice versa) must
        // yield `(NAN, false)` under JointComposite so it can NEVER overwrite `best.folo`!
        let det_nan = ValMetrics {
            val_psnr_1step: Some(40.0),
            val_det_loss: None,
            val_map50: None,
            expect_psnr: true,
            expect_det: true,
        };
        let (fn1, fv1) = compute_epoch_fitness(OmniTrainMode::Joint, jc, &det_nan, &train);
        assert!(fn1.is_nan() && !fv1, "expected (NAN, false) when expected det diverged, got ({fn1}, {fv1})");

        let psnr_nan = ValMetrics {
            val_psnr_1step: None,
            val_det_loss: Some(0.1),
            val_map50: Some(0.95),
            expect_psnr: true,
            expect_det: true,
        };
        let (fn2, fv2) = compute_epoch_fitness(OmniTrainMode::Joint, jc, &psnr_nan, &train);
        assert!(
            fn2.is_nan() && !fv2,
            "expected (NAN, false) when expected psnr diverged, got ({fn2}, {fv2})"
        );

        // Unboxed val_ds (`expect_det = false`) scores cleanly on PSNR alone.
        let unboxed = ValMetrics {
            val_psnr_1step: Some(28.0),
            val_det_loss: None,
            val_map50: None,
            expect_psnr: true,
            expect_det: false,
        };
        let (uc, uv) = compute_epoch_fitness(OmniTrainMode::Joint, jc, &unboxed, &train);
        assert!(uv && (uc - 28.0).abs() < 1e-6);

        // VisionOnly with JointComposite uses map50_weight * val_map50 cleanly.
        let vis_m = ValMetrics {
            val_psnr_1step: None,
            val_det_loss: Some(0.5),
            val_map50: Some(0.75),
            expect_psnr: false,
            expect_det: true,
        };
        let (vc, vv) = compute_epoch_fitness(OmniTrainMode::VisionOnly, jc, &vis_m, &train);
        assert!(vv && (vc - 15.0).abs() < 1e-6);

        // VisionOnly aborted on non-finite batch (`expect_det = true`, `val_det_loss = None`) -> (NAN, false).
        let vis_nan = ValMetrics { expect_det: true, ..ValMetrics::default() };
        let (vn1, vnv1) = compute_epoch_fitness(OmniTrainMode::VisionOnly, jc, &vis_nan, &train);
        let (vn2, vnv2) =
            compute_epoch_fitness(OmniTrainMode::VisionOnly, OmniBestMetric::ValPsnr, &vis_nan, &train);
        assert!(vn1.is_nan() && !vnv1 && vn2.is_nan() && !vnv2);

        // Non-validation epoch (`expect_psnr = false, expect_det = false`) falls back to -train_loss.total.
        let (fb, fv) = compute_epoch_fitness(OmniTrainMode::Joint, jc, &ValMetrics::default(), &train);
        assert!(!fv && (fb - (-0.8)).abs() < 1e-6);
    }

    #[test]
    fn clip_detections_to_image_clamps_world_and_letterboxed_vision_bounds() {
        use folo_vision::metrics::{Evaluator, Truth};

        let raw = vec![Detection { bbox: Xyxy::new(-12.0, -5.0, 140.0, 90.0), score: 0.9, class: 1 }];

        // 1. World frame (no letterbox): clamp to [0, 64] x [0, 48].
        let clipped_world = clip_detections_to_image(&raw, None, 64, 48);
        assert_eq!(clipped_world[0].bbox, Xyxy::new(0.0, 0.0, 64.0, 48.0));
        assert_eq!(clipped_world[0].class, 1);

        // 2. Letterboxed vision frame: orig 64x32 scaled 1.0x into 64x64 with pad [0, 16] -> [0, 64] x [16, 48].
        let meta = ImageMeta { index: 0, orig_size: [64, 32], ratio: [1.0, 1.0], pad: [0.0, 16.0] };
        let clipped_vis = clip_detections_to_image(&raw, Some(&meta), 64, 64);
        assert_eq!(clipped_vis[0].bbox, Xyxy::new(0.0, 16.0, 64.0, 48.0));

        // 3. Evaluator IoU parity: an out-of-bounds prediction that spans outside the image only
        //    matches an edge GT box at IoU >= 0.50 after clipping to valid image bounds.
        let edge_gt = vec![Truth { bbox: Xyxy::new(0.0, 0.0, 20.0, 20.0), class: 0 }];
        let edge_raw = vec![Detection { bbox: Xyxy::new(-60.0, 0.0, 20.0, 20.0), score: 0.9, class: 0 }];
        let mut ev_unclipped = Evaluator::new(1);
        ev_unclipped.add_image(&edge_raw, &edge_gt);
        assert_eq!(ev_unclipped.compute().map50, 0.0, "unclipped box has IoU 0.25 < 0.50");

        let edge_clipped = clip_detections_to_image(&edge_raw, None, 64, 64);
        let mut ev_clipped = Evaluator::new(1);
        ev_clipped.add_image(&edge_clipped, &edge_gt);
        assert!(
            (ev_clipped.compute().map50 - 1.0).abs() < 1e-6,
            "clipped box matches edge GT exactly with mAP@50 = 1.0"
        );
    }

    #[test]
    fn latent_val_chunk_size_respects_vae_gpu_binding_budget() {
        let vae =
            WorldVae::new(WorldVaeConfig::new(4, 4).with_base_channels(32).with_groups(8), &mut Rng::seed(1))
                .unwrap();
        // At 256x256 with base_channels=32, 1 frame stem is 32*256*256*4 = 8 MiB, so 64 MiB cap => 8.
        assert_eq!(val_det_chunk_size(32, Some(&vae), [256, 256]), 8);
        assert_eq!(val_det_chunk_size(4, Some(&vae), [256, 256]), 4);
        assert_eq!(val_det_chunk_size(32, None, [256, 256]), 32);
    }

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

    #[test]
    fn eval_mode_guard_restores_previous_mode_on_drop() {
        let cfg = OmniModelConfig::new(
            OmniScale::TinyTest,
            [32, 32],
            2,
            2,
            WorldActionConfig::Discrete { num_actions: 4 },
        );
        let model = FoloOmniModel::new(cfg, &mut Rng::seed(1)).unwrap();
        model.train();
        assert!(model.is_training());
        {
            let _g = EvalModeGuard::enter(&model);
            assert!(!model.is_training());
        }
        assert!(model.is_training());

        model.eval();
        {
            let _g = EvalModeGuard::enter(&model);
            assert!(!model.is_training());
        }
        assert!(!model.is_training());
    }
}
