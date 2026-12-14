//! Single-frame detection (`detect_rgba`), autoregressive world stepping (`step_async`), WebGPU
//! batched readback helpers, and shared detection decoders for [`super::OmniRuntime`].

use folo_api::ScoredBox;
use folo_core::{Tensor, no_grad};
use folo_data::world::Action;
use folo_gpu::GpuContext;
use folo_omni::OmniRolloutStep;
use folo_vision::eval::validate_per_class_conf;
use folo_vision::model::v2::{DEFAULT_IOU_FUSION_ALPHA, HeadOutputV2, fuse_cls_iou_scores};
use folo_vision::model::{HeadMode, HeadOutput};
use folo_vision::nms::{Detection, NmsConfig, postprocess};

use super::OmniRuntime;
use super::options::{OmniDetectOutput, OmniStepOptions, OmniStepOutput};
use crate::detector::{DetectOptions, Instant, err, ms, rgba_to_image, validate_detect_params};
use crate::runtime::{
    TensorDownloadBatch, TxnGuard, decode_done_host, decode_omni_reward_host, ensure_f32,
    fit_frame_with_mode, is_finite_scored_box, step_shadow_env, validate_step_action,
};
use crate::world::{WorldActionValue, neg_one_planar_to_rgba};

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
        let iou = match head.iou_raw.clone() {
            Some(iou_t) => {
                if iou_t.dims() != [batch, 1, num_anchors] {
                    return Err(format!(
                        "iou_raw {:?} does not match [{batch}, 1, {num_anchors}]",
                        iou_t.dims()
                    ));
                }
                Some(ensure_f32(&iou_t)?)
            }
            None => None,
        };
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
            .map(|(boxes, scores)| postprocess(&boxes, &scores, self.num_classes, nms, self.mode))
            .unwrap_or_default())
    }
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
        let nms = nms_from_detect_options(&opts)?;
        let rgb = rgba_to_image(rgba, width, height)?;

        let (frame_fit, class_names, device_str, cpu_dets, gpu_head) = {
            let inner = self.inner.borrow();
            let model_size = inner.engine.world_config().image_size;
            let (fitted, frame_fit) = fit_frame_with_mode(rgb, model_size, opts.fit_mode);
            let class_names = inner.engine.omni_config().class_names.clone();
            let device_str = inner.engine.device().to_string();
            let _ng = no_grad();
            let x = inner.engine.encode_perception_frame(&fitted)?;
            let (head, _, _) = inner.engine.omni_model().forward_vision(&x).map_err(err)?;
            if self.gpu.is_some() {
                (frame_fit, class_names, device_str, None, Some(PreparedHead::from_head_v2(head)?))
            } else {
                let dets =
                    head.detections(&nms, DEFAULT_IOU_FUSION_ALPHA).map_err(err)?.pop().unwrap_or_default();
                (frame_fit, class_names, device_str, Some(dets), None)
            }
        };

        let dets = match (cpu_dets, gpu_head, &self.gpu) {
            (Some(d), _, _) => d,
            (None, Some(prep), Some(ctx)) => {
                let mut batch = TensorDownloadBatch::with_capacity(2);
                let (di, ii) = prep.push_to(&mut batch);
                let dl = batch.download(ctx).await?;
                prep.decode_host(&dl[di], ii.map(|i| &dl[i]), &nms)?
            }
            _ => return Err("detect_rgba: internal backend mismatch".into()),
        };

        let mut boxes = detections_to_scored_boxes(&dets, &class_names);
        frame_fit.unmap_boxes(&mut boxes);
        Ok(OmniDetectOutput {
            width,
            height,
            boxes,
            timing_ms: ms(t0),
            backend: self.backend,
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
            width,
            height,
            class_names,
            frame_t,
            reward_t,
            done_t,
            cpu_dets,
            gpu_head,
        ) = {
            let mut inner = self.inner.borrow_mut();
            if let Some(eg) = expected_gen
                && inner.generation != eg
            {
                return Err("step cancelled by concurrent reset or restore".into());
            }
            if inner.in_flight_gen.is_some() {
                return Err(
                    "step: another step or plan is already in flight; await it before calling step() again"
                        .into(),
                );
            }
            let sample_cfg = opts.resolve_sample_config(inner.engine.sample_config())?;
            validate_step_action(&action, &inner.engine.world_config().action, inner.shadow_env.as_deref())?;
            let [w, h] = inner.engine.world_config().image_size;
            let class_names = inner.engine.omni_config().class_names.clone();
            let prev_state = inner.engine.fork_rollout_state();
            let step_out = inner.engine.step_rollout_with_config(&action, &sample_cfg).map_err(err)?;
            let next_state = inner.engine.fork_rollout_state();
            inner.engine.restore_rollout_state(&prev_state).map_err(err)?;

            let frame_t = ensure_f32(&step_out.frame)?;
            let reward_t = step_out.reward_tensor.as_ref().map(ensure_f32).transpose()?;
            let done_t = step_out.done_logits.as_ref().map(ensure_f32).transpose()?;

            let (cpu_dets, gpu_head) = if decode_anticipated && let Some(ref fp) = step_out.future_pyramid {
                let _ng = no_grad();
                let head = inner
                    .engine
                    .omni_model()
                    .decode_future_head_eval(fp, [h as usize, w as usize])
                    .map_err(err)?;
                if self.gpu.is_some() {
                    (None, Some(PreparedHead::from_head_v2(head)?))
                } else {
                    let dets = head
                        .detections(&nms, DEFAULT_IOU_FUSION_ALPHA)
                        .map_err(err)?
                        .pop()
                        .unwrap_or_default();
                    (Some(dets), None)
                }
            } else {
                (Some(Vec::new()), None)
            };

            let step_gen = inner.generation;
            inner.in_flight_gen = Some(step_gen);
            (
                step_gen,
                next_state,
                step_out.step,
                w,
                h,
                class_names,
                frame_t,
                reward_t,
                done_t,
                cpu_dets,
                gpu_head,
            )
        };
        let txn = TxnGuard::new(&self.inner, step_gen);

        let (frame_host, reward_host, done_host, anticipated_dets) = if let Some(ctx) = &self.gpu {
            let mut batch = TensorDownloadBatch::with_capacity(5);
            let fi = batch.push(&frame_t);
            let ri = batch.push_opt(reward_t.as_ref());
            let di = batch.push_opt(done_t.as_ref());
            let hi = gpu_head.as_ref().map(|h| h.push_to(&mut batch));
            let dl = batch.download(ctx).await?;
            let ant = match (&gpu_head, hi) {
                (Some(prep), Some((hdi, hii))) => prep.decode_host(&dl[hdi], hii.map(|i| &dl[i]), &nms)?,
                _ => Vec::new(),
            };
            (dl[fi].clone(), ri.map(|i| dl[i].clone()), di.map(|i| dl[i].clone()), ant)
        } else {
            (frame_t, reward_t, done_t, cpu_dets.unwrap_or_default())
        };

        let rgba = neg_one_planar_to_rgba(&frame_host.to_vec::<f32>().map_err(err)?, width, height)?;
        let reward = decode_omni_reward_host(reward_host.as_ref())?;
        let (done_prob, done) = decode_done_host(done_host.as_ref())?;
        let anticipated_detections = detections_to_scored_boxes(&anticipated_dets, &class_names);

        let shadow = {
            let mut inner = self.inner.borrow_mut();
            if inner.generation != step_gen {
                return Err("step cancelled by concurrent reset or restore".into());
            }
            inner.engine.restore_rollout_state(&next_state).map_err(err)?;
            let sh =
                inner.shadow_env.as_deref_mut().map(|env| step_shadow_env(env, &action, [width, height]));
            inner.in_flight_gen = None;
            sh
        };
        drop(txn);

        let (shadow_rgba, shadow_reward, shadow_done) = match shadow {
            Some((px, r, d)) => (Some(px), Some(r), Some(d)),
            None => (None, None, None),
        };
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

pub(super) async fn probe_rollout_step_gpu(ctx: &GpuContext, step: &OmniRolloutStep) -> Result<(), String> {
    let frame = ensure_f32(&step.frame)?;
    let reward = step.reward_tensor.as_ref().map(ensure_f32).transpose()?;
    let done = step.done_logits.as_ref().map(ensure_f32).transpose()?;
    let mut batch = TensorDownloadBatch::with_capacity(3);
    batch.push(&frame);
    batch.push_opt(reward.as_ref());
    batch.push_opt(done.as_ref());
    batch.download(ctx).await?;
    Ok(())
}

fn nms_from_detect_options(opts: &DetectOptions) -> Result<NmsConfig, String> {
    validate_detect_params(opts.conf, opts.iou, opts.max_det)?;
    let per_class_conf = match opts.per_class_conf.as_ref() {
        Some(map) => {
            validate_per_class_conf(map).map_err(err)?;
            (!map.is_empty()).then(|| map.clone())
        }
        None => None,
    };
    Ok(NmsConfig {
        conf: opts.conf,
        iou: opts.iou,
        max_det: opts.max_det,
        per_class_conf,
        conf_inclusive: opts.conf_inclusive,
        ..NmsConfig::default()
    })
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
        let dets = vec![
            Detection { bbox: Xyxy { x1: 1.0, y1: 2.0, x2: 10.0, y2: 20.0 }, score: 0.9, class: 0 },
            Detection { bbox: Xyxy { x1: f32::NAN, y1: 2.0, x2: 10.0, y2: 20.0 }, score: 0.8, class: 0 },
            Detection { bbox: Xyxy { x1: 1.0, y1: 2.0, x2: f32::INFINITY, y2: 20.0 }, score: 0.7, class: 0 },
            Detection {
                bbox: Xyxy { x1: 1.0, y1: 2.0, x2: 10.0, y2: 20.0 },
                score: f32::NEG_INFINITY,
                class: 0,
            },
        ];
        let boxes = detections_to_scored_boxes(&dets, &["player".into()]);
        assert_eq!(boxes.len(), 1);
        assert_eq!((boxes[0].name.as_str(), boxes[0].score), ("player", 0.9));
    }
}
