//! Single-frame detection (`detect_rgba`), autoregressive world stepping (`step_async`), WebGPU
//! batched readback helpers, and shared detection decoders for [`super::OmniRuntime`].

use folo_api::ScoredBox;
use folo_core::{Tensor, no_grad};
use folo_data::world::Action;
use folo_omni::{FoloOmniModel, FuturePyramid, OmniModelConfig};
use folo_vision::model::v2::{DEFAULT_IOU_FUSION_ALPHA, HeadOutputV2, fuse_cls_iou_scores};
use folo_vision::model::{HeadMode, HeadOutput};
use folo_vision::nms::{Detection, NmsConfig, postprocess};

use super::OmniRuntime;
use super::options::{OmniDetectOutput, OmniStepOptions, OmniStepOutput};
use crate::detector::{DetectOptions, Instant, PlainNms, err, ms, picking};
use crate::runtime::{
    RgbaFrame, TensorDownloadBatch, TxnGuard, decode_done_host, decode_omni_reward_host, ensure_iou_f32,
    frame_tensor_to_rgba, is_finite_scored_box, prepare_step_triplet, validate_step_action,
};
use crate::world::WorldActionValue;

/// Pre-decoded device-resident detection head tensors ready for a single `download_many_async`.
pub(super) struct PreparedHead {
    pub(super) dec: Tensor,
    pub(super) iou: Option<Tensor>,
    mode: HeadMode,
    num_classes: usize,
    num_anchors: usize,
}

impl PreparedHead {
    pub(super) fn from_head_v2(head: HeadOutputV2) -> Result<Self, String> {
        let (mode, num_classes, num_anchors, batch) =
            (head.mode, head.num_classes, head.num_anchors(), head.batch());
        let iou = head.iou_raw.as_ref().map(|iou_t| ensure_iou_f32(iou_t, batch, num_anchors)).transpose()?;
        let dec = {
            let _ng = no_grad();
            head.into_head_output().decoded_on_device().map_err(err)?
        };
        Ok(Self { dec, iou, mode, num_classes, num_anchors })
    }

    pub(super) fn push_to<'a>(&'a self, batch: &mut TensorDownloadBatch<'a>) -> (usize, Option<usize>) {
        (batch.push(&self.dec), batch.push_opt(self.iou.as_ref()))
    }

    pub(super) fn decode_host(
        &self,
        dec_host: &Tensor,
        iou_host: Option<&Tensor>,
        nms: &NmsConfig,
    ) -> Result<Vec<Detection>, String> {
        let all = dec_host.to_vec::<f32>().map_err(err)?;
        let mut decoded = HeadOutput::split_decoded(&all, self.num_anchors, self.num_classes);
        if let Some(iou_t) = iou_host {
            let iou_vals = iou_t.to_vec::<f32>().map_err(err)?;
            if iou_vals.len() != self.num_anchors {
                return Err(format!("iou_raw: expected {} values, got {}", self.num_anchors, iou_vals.len()));
            }
            if let Some((_, scores)) = decoded.first_mut() {
                fuse_cls_iou_scores(scores, &iou_vals, self.num_classes, DEFAULT_IOU_FUSION_ALPHA);
            }
        }
        Ok(decoded
            .into_iter()
            .next()
            .map(|(boxes, scores)| {
                let mut dets =
                    postprocess(&boxes, &scores, self.num_classes, &picking(nms, self.mode), self.mode);
                dets.truncate(nms.max_det);
                dets
            })
            .unwrap_or_default())
    }

    pub(super) fn decode_opt(
        head: Option<&Self>,
        idx: Option<(usize, Option<usize>)>,
        dl: &[Tensor],
        nms: &NmsConfig,
    ) -> Result<Vec<Detection>, String> {
        match (head, idx) {
            (Some(prep), Some((di, ii))) => prep.decode_host(&dl[di], ii.map(|i| &dl[i]), nms),
            _ => Ok(Vec::new()),
        }
    }
}

/// Decode a `HeadOutputV2` synchronously on CPU or prepare it for async WebGPU download.
pub(super) fn split_head_for_backend(
    head: HeadOutputV2,
    is_gpu: bool,
    nms: &NmsConfig,
) -> Result<(Vec<Detection>, Option<PreparedHead>), String> {
    if is_gpu {
        Ok((Vec::new(), Some(PreparedHead::from_head_v2(head)?)))
    } else {
        let picked = head.detections(&picking(nms, head.mode), DEFAULT_IOU_FUSION_ALPHA).map_err(err)?;
        let mut dets = picked.into_iter().next().unwrap_or_default();
        dets.truncate(nms.max_det);
        Ok((dets, None))
    }
}

/// Decode an optional [`FuturePyramid`] on CPU or prepare its [`PreparedHead`] on WebGPU.
pub(super) fn decode_future_for_backend(
    omni: &FoloOmniModel,
    fp: Option<&FuturePyramid>,
    pixel_hw: [usize; 2],
    is_gpu: bool,
    nms: &NmsConfig,
) -> Result<(Vec<Detection>, Option<PreparedHead>), String> {
    let Some(fp) = fp else { return Ok((Vec::new(), None)) };
    let _ng = no_grad();
    let head = omni.decode_future_head_eval(fp, pixel_hw).map_err(err)?;
    split_head_for_backend(head, is_gpu, nms)
}

impl OmniRuntime {
    /// Run single-frame object detection on an RGBA image (`width * height * 4` bytes, alpha ignored).
    pub async fn detect_rgba(
        &self,
        rgba: &[u8],
        width: u32,
        height: u32,
        opts: DetectOptions,
    ) -> Result<OmniDetectOutput, String> {
        let t0 = Instant::now();
        let nms = nms_from_detect_options(&opts, self.inner.borrow().engine.omni_config())?;
        let frame = RgbaFrame::new(rgba, width, height)?;

        let (frame_fit, class_names, device_str, cpu_dets, gpu_head) = {
            let inner = self.inner.borrow();
            let model_size = inner.engine.world_config().image_size;
            let (fitted, frame_fit) = frame.fit(model_size, opts.fit_mode, &mut self.scratch.borrow_mut());
            let class_names = inner.engine.omni_config().class_names.clone();
            let device_str = inner.engine.device().to_string();
            let _ng = no_grad();
            let x = inner.engine.encode_perception_frame(&fitted)?;
            let (head, _, _) = inner.engine.omni_model().forward_vision(&x).map_err(err)?;
            let (cpu_dets, gpu_head) = split_head_for_backend(head, self.meta.gpu.is_some(), &nms)?;
            (frame_fit, class_names, device_str, cpu_dets, gpu_head)
        };

        let dets = if let (Some(prep), Some(ctx)) = (&gpu_head, &self.meta.gpu) {
            let mut batch = TensorDownloadBatch::with_capacity(2);
            let idx = prep.push_to(&mut batch);
            let dl = batch.download(ctx).await?;
            PreparedHead::decode_opt(Some(prep), Some(idx), &dl, &nms)?
        } else {
            cpu_dets
        };

        let mut boxes = detections_to_scored_boxes(&dets, &class_names);
        frame_fit.unmap_boxes(&mut boxes);
        Ok(OmniDetectOutput {
            width,
            height,
            boxes,
            timing_ms: ms(t0),
            backend: self.meta.backend,
            device: device_str,
        })
    }

    /// Advance the autoregressive FOLO-Omni world model by one step with `action`.
    pub async fn step_async(
        &self,
        action: WorldActionValue,
        opts: OmniStepOptions,
    ) -> Result<OmniStepOutput, String> {
        self.step_action_at(action.to_action(), opts, None).await
    }

    pub(crate) async fn step_action_at(
        &self,
        action: Action,
        opts: OmniStepOptions,
        expected_gen: Option<u64>,
    ) -> Result<OmniStepOutput, String> {
        let t0 = Instant::now();
        let nms = opts.resolve_nms()?;
        let decode_anticipated = opts.decode_anticipated();

        let (
            step_gen,
            next_state,
            step_num,
            [width, height],
            class_names,
            (frame_t, reward_t, done_t),
            (cpu_dets, gpu_head),
        ) = {
            let mut inner = self.inner.borrow_mut();
            let step_gen = inner.rt.check_entry(
                expected_gen,
                "step",
                "step: another step or plan is already in flight; await it before calling step() again",
            )?;
            let sample_cfg = opts.resolve_sample_config(inner.engine.sample_config())?;
            validate_step_action(
                &action,
                &inner.engine.world_config().action,
                inner.rt.shadow_env.as_deref(),
            )?;
            let size = inner.engine.world_config().image_size;
            let class_names = inner.engine.omni_config().class_names.clone();
            let prev_state = inner.engine.fork_rollout_state();
            let step_out = inner.engine.step_rollout_with_config(&action, &sample_cfg).map_err(err)?;
            let next_state = inner.engine.fork_rollout_state();
            inner.engine.restore_rollout_state(&prev_state).map_err(err)?;

            let triplet = prepare_step_triplet(
                &step_out.frame,
                step_out.reward_tensor.as_ref(),
                step_out.done_logits.as_ref(),
            )?;
            let dets_pair = if decode_anticipated {
                decode_future_for_backend(
                    inner.engine.omni_model(),
                    step_out.future_pyramid.as_ref(),
                    [size[1] as usize, size[0] as usize],
                    self.meta.gpu.is_some(),
                    &nms,
                )?
            } else {
                (Vec::new(), None)
            };
            inner.rt.in_flight_gen = Some(step_gen);
            (step_gen, next_state, step_out.step, size, class_names, triplet, dets_pair)
        };
        let txn = TxnGuard::new(&self.inner, step_gen);

        let (frame_host, reward_host, done_host, anticipated_dets) = if let Some(ctx) = &self.meta.gpu {
            let mut batch = TensorDownloadBatch::with_capacity(5);
            let fi = batch.push(&frame_t);
            let ri = batch.push_opt(reward_t.as_ref());
            let di = batch.push_opt(done_t.as_ref());
            let hi = gpu_head.as_ref().map(|h| h.push_to(&mut batch));
            let dl = batch.download(ctx).await?;
            let ant = PreparedHead::decode_opt(gpu_head.as_ref(), hi, &dl, &nms)?;
            (dl[fi].clone(), ri.map(|i| dl[i].clone()), di.map(|i| dl[i].clone()), ant)
        } else {
            (frame_t, reward_t, done_t, cpu_dets)
        };

        let rgba = frame_tensor_to_rgba(&frame_host, width, height)?;
        let reward = decode_omni_reward_host(reward_host.as_ref())?;
        let (done_prob, done) = decode_done_host(done_host.as_ref())?;
        let anticipated_detections = detections_to_scored_boxes(&anticipated_dets, &class_names);

        let (shadow_rgba, shadow_reward, shadow_done) = {
            let mut inner = self.inner.borrow_mut();
            inner.rt.check_gen(Some(step_gen), "step")?;
            inner.engine.restore_rollout_state(&next_state).map_err(err)?;
            inner.rt.step_shadow_and_clear(&action, [width, height])
        };
        drop(txn);

        Ok(OmniStepOutput {
            step: step_num,
            width,
            height,
            rgba,
            shadow_rgba,
            shadow_reward,
            shadow_done,
            anticipated_detections,
            reward,
            done_prob,
            done,
            step_ms: ms(t0),
        })
    }
}

fn nms_from_detect_options(opts: &DetectOptions, model: &OmniModelConfig) -> Result<NmsConfig, String> {
    // A model without class names reports each class by its id.
    let ids: Vec<String> = match &opts.classes {
        Some(_) if model.class_names.is_empty() => (0..model.num_classes).map(|c| c.to_string()).collect(),
        _ => Vec::new(),
    };
    let class_names = if ids.is_empty() { &model.class_names } else { &ids };
    let plain = PlainNms {
        conf: opts.conf,
        iou: opts.iou,
        max_det: opts.max_det,
        per_class_conf: opts.per_class_conf.as_ref(),
        conf_inclusive: opts.conf_inclusive,
        classes: opts.classes.as_deref(),
        agnostic: opts.agnostic_nms,
    };
    plain.config(class_names)
}

pub(super) fn detections_to_scored_boxes(dets: &[Detection], class_names: &[String]) -> Vec<ScoredBox> {
    dets.iter()
        .map(|d| ScoredBox {
            class: d.class,
            name: class_names.get(d.class as usize).cloned().unwrap_or_else(|| d.class.to_string()),
            score: d.score,
            x1: d.bbox.x1,
            y1: d.bbox.y1,
            x2: d.bbox.x2,
            y2: d.bbox.y2,
        })
        .filter(is_finite_scored_box)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use folo_vision::boxes::Xyxy;

    #[test]
    fn detections_to_scored_boxes_drops_non_finite_entries() {
        let dets = [
            (1.0, 2.0, 10.0, 20.0, 0.9),
            (f32::NAN, 2.0, 10.0, 20.0, 0.8),
            (1.0, 2.0, f32::INFINITY, 20.0, 0.7),
            (1.0, 2.0, 10.0, 20.0, f32::NEG_INFINITY),
        ]
        .map(|(x1, y1, x2, y2, score)| Detection { bbox: Xyxy { x1, y1, x2, y2 }, score, class: 0 });
        let boxes = detections_to_scored_boxes(&dets, &["player".into()]);
        assert_eq!((boxes.len(), boxes[0].name.as_str(), boxes[0].score), (1, "player", 0.9));
    }
}
