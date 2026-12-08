//! Single-frame detection (`detect_rgba`), autoregressive world stepping (`step_async`), WebGPU
//! batched readback helpers, and shared detection/reward/done decoders for [`super::OmniRuntime`].
//!
//! Every WebGPU path batches all device outputs into a single [`folo_gpu::download_many_async`] call
//! and drops all `RefCell` borrows before `.await`ing, so browser WebGPU never blocks or traps.

use std::cell::RefCell;

use folo_api::ScoredBox;
use folo_core::{DType, Tensor, no_grad};
use folo_data::world::{Action, Environment, ResizeMode, resize_frame};
use folo_gpu::GpuContext;
use folo_omni::OmniRolloutStep;
use folo_vision::boxes::Xyxy;
use folo_vision::eval::validate_per_class_conf;
use folo_vision::model::v2::{DEFAULT_IOU_FUSION_ALPHA, HeadOutputV2, fuse_cls_iou_scores};
use folo_vision::model::{HeadMode, HeadOutput};
use folo_vision::nms::{Detection, NmsConfig, postprocess};
use folo_world::{WorldActionConfig, symexp_f32};

use super::options::{OmniDetectOutput, OmniStepOptions, OmniStepOutput};
use super::{OmniInner, OmniRuntime};
use crate::detector::{DetectOptions, Instant, err, ms, rgba_to_image, validate_detect_params};
use crate::world::{WorldActionValue, neg_one_planar_to_rgba, rgb_image_to_rgba};

/// RAII guard clearing `OmniInner::in_flight_gen` if an async step, temporal call, or plan exits
/// early or is cancelled across an `.await`.
pub(super) struct OmniTxnGuard<'a> {
    inner: &'a RefCell<OmniInner>,
    generation: u64,
}

impl<'a> OmniTxnGuard<'a> {
    pub(super) fn new(inner: &'a RefCell<OmniInner>, generation: u64) -> Self {
        Self { inner, generation }
    }
}

impl Drop for OmniTxnGuard<'_> {
    fn drop(&mut self) {
        if let Ok(mut inner) = self.inner.try_borrow_mut()
            && inner.in_flight_gen == Some(self.generation)
        {
            inner.in_flight_gen = None;
        }
    }
}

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
        let mode = head.mode;
        let num_classes = head.num_classes;
        let num_anchors = head.num_anchors();
        let batch = head.batch();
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
    ///
    /// On WebGPU, decodes boxes on device and downloads tensors asynchronously via
    /// [`folo_gpu::download_many_async`] without blocking the browser thread.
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

        let (model_size, class_names, device_str, cpu_dets, gpu_head) = {
            let inner = self.inner.borrow();
            let model_size = inner.engine.world_config().image_size;
            let fitted = if [width, height] == model_size {
                rgb
            } else {
                resize_frame(&rgb, model_size, ResizeMode::Stretch)
            };
            let class_names = inner.engine.omni_config().class_names.clone();
            let device_str = inner.engine.device().to_string();
            let _ng = no_grad();
            let x = inner.engine.encode_single_frame(&fitted)?;
            let (head, _, _) = inner.engine.omni_model().forward_vision(&x).map_err(err)?;
            if self.gpu.is_some() {
                (model_size, class_names, device_str, None, Some(PreparedHead::from_head_v2(head)?))
            } else {
                let dets =
                    head.detections(&nms, DEFAULT_IOU_FUSION_ALPHA).map_err(err)?.pop().unwrap_or_default();
                (model_size, class_names, device_str, Some(dets), None)
            }
        };

        let dets = match (cpu_dets, gpu_head, &self.gpu) {
            (Some(d), _, _) => d,
            (None, Some(prep), Some(ctx)) => {
                let mut refs: Vec<&Tensor> = Vec::with_capacity(2);
                refs.push(&prep.dec);
                if let Some(ref iou) = prep.iou {
                    refs.push(iou);
                }
                let downloaded = folo_gpu::download_many_async(ctx, &refs).await.map_err(err)?;
                let iou_host = prep.iou.as_ref().map(|_| &downloaded[1]);
                prep.decode_host(&downloaded[0], iou_host, &nms)?
            }
            _ => return Err("detect_rgba: internal backend mismatch".into()),
        };

        let mut boxes = detections_to_scored_boxes(&dets, &class_names);
        scale_boxes_if_resized(&mut boxes, model_size, [width, height]);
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
    ///
    /// On WebGPU, downloads the predicted frame, optional reward/done scalars, and optional
    /// `FuturePyramid` detection head together in one [`folo_gpu::download_many_async`] roundtrip.
    pub async fn step_async(
        &self,
        action: WorldActionValue,
        opts: OmniStepOptions,
    ) -> Result<OmniStepOutput, String> {
        self.step_action_at(action.to_action(), opts, None).await
    }

    /// Same as [`Self::step_async`], verifying that the runtime is still at `expected_gen` (captured
    /// synchronously at JS call entry) before and after async GPU readback.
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
                let input_hw = [h as usize, w as usize];
                let head = inner.engine.omni_model().decode_future_head_eval(fp, input_hw).map_err(err)?;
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
        let txn = OmniTxnGuard::new(&self.inner, step_gen);

        let (frame_host, reward_host, done_host, anticipated_dets) = if let Some(ctx) = &self.gpu {
            let mut refs: Vec<&Tensor> = Vec::with_capacity(5);
            refs.push(&frame_t);
            let r_idx = reward_t.as_ref().map(|t| {
                let i = refs.len();
                refs.push(t);
                i
            });
            let d_idx = done_t.as_ref().map(|t| {
                let i = refs.len();
                refs.push(t);
                i
            });
            let h_dec_idx = gpu_head.as_ref().map(|h| {
                let i = refs.len();
                refs.push(&h.dec);
                i
            });
            let h_iou_idx = gpu_head.as_ref().and_then(|h| {
                h.iou.as_ref().map(|t| {
                    let i = refs.len();
                    refs.push(t);
                    i
                })
            });
            let downloaded = folo_gpu::download_many_async(ctx, &refs).await.map_err(err)?;
            let ant = match (&gpu_head, h_dec_idx) {
                (Some(prep), Some(di)) => {
                    let iou_h = h_iou_idx.map(|ii| &downloaded[ii]);
                    prep.decode_host(&downloaded[di], iou_h, &nms)?
                }
                _ => Vec::new(),
            };
            (
                downloaded[0].clone(),
                r_idx.map(|i| downloaded[i].clone()),
                d_idx.map(|i| downloaded[i].clone()),
                ant,
            )
        } else {
            (frame_t, reward_t, done_t, cpu_dets.unwrap_or_default())
        };

        let frame_vals = frame_host.to_vec::<f32>().map_err(err)?;
        let rgba = neg_one_planar_to_rgba(&frame_vals, width, height)?;
        let reward = decode_reward_host(reward_host.as_ref())?;
        let (done_prob, done) = decode_done_host(done_host.as_ref())?;
        let anticipated_detections = detections_to_scored_boxes(&anticipated_dets, &class_names);

        // Atomically commit next rollout state and advance shadow environment once readback succeeds.
        let shadow = {
            let mut inner = self.inner.borrow_mut();
            if inner.generation != step_gen {
                return Err("step cancelled by concurrent reset or restore".into());
            }
            inner.engine.restore_rollout_state(&next_state).map_err(err)?;
            let sh = if let Some(env) = inner.shadow_env.as_mut() {
                let out = env.step(&action);
                let fitted = if [out.frame.width, out.frame.height] == [width, height] {
                    out.frame
                } else {
                    resize_frame(&out.frame, [width, height], ResizeMode::Stretch)
                };
                Some((rgb_image_to_rgba(&fitted), out.reward, out.done.is_done()))
            } else {
                None
            };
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

// ---- GPU probe & shared decoding / validation utilities --------------------------------------------------------

pub(super) async fn probe_rollout_step_gpu(ctx: &GpuContext, step: &OmniRolloutStep) -> Result<(), String> {
    let frame = ensure_f32(&step.frame)?;
    let reward = step.reward_tensor.as_ref().map(ensure_f32).transpose()?;
    let done = step.done_logits.as_ref().map(ensure_f32).transpose()?;
    let mut refs: Vec<&Tensor> = Vec::with_capacity(3);
    refs.push(&frame);
    if let Some(ref r) = reward {
        refs.push(r);
    }
    if let Some(ref d) = done {
        refs.push(d);
    }
    let _ = folo_gpu::download_many_async(ctx, &refs).await.map_err(err)?;
    Ok(())
}

pub(super) fn ensure_f32(t: &Tensor) -> Result<Tensor, String> {
    if t.dtype() == DType::F32 {
        Ok(t.clone())
    } else {
        let _ng = no_grad();
        t.to_dtype(DType::F32).map_err(err)
    }
}

pub(super) fn decode_reward_host(t: Option<&Tensor>) -> Result<Option<f32>, String> {
    let Some(t) = t else { return Ok(None) };
    let v = t.to_vec::<f32>().map_err(err)?;
    let raw = v.first().copied().unwrap_or(0.0);
    Ok(Some(symexp_f32(raw)))
}

pub(super) fn decode_done_host(t: Option<&Tensor>) -> Result<(Option<f32>, Option<bool>), String> {
    let Some(t) = t else { return Ok((None, None)) };
    let v = t.to_vec::<f32>().map_err(err)?;
    if v.len() < 2 {
        return Err(format!("done_logits expected 2 values, got {}", v.len()));
    }
    let (running, done_logit) = (v[0], v[1]);
    if !running.is_finite() || !done_logit.is_finite() {
        return Err(format!("done_logits contains non-finite values ({running}, {done_logit})"));
    }
    let prob = folo_omni::OmniRolloutStep::done_prob_from_logits(running, done_logit).map_err(err)?;
    Ok((Some(prob), Some(done_logit > running)))
}

fn validate_step_action(
    action: &Action,
    model_act: &WorldActionConfig,
    shadow_env: Option<&dyn Environment>,
) -> Result<(), String> {
    match (model_act, action) {
        (WorldActionConfig::Discrete { num_actions }, Action::Discrete(idx)) => {
            if (*idx as usize) >= *num_actions {
                return Err(format!("step: discrete action {idx} is out of range 0..{num_actions}"));
            }
        }
        (WorldActionConfig::Continuous { dim }, Action::Continuous(vals)) => {
            if vals.len() != *dim {
                return Err(format!(
                    "step: continuous action length {} does not match model dim {dim}",
                    vals.len()
                ));
            }
            if vals.iter().any(|x| !x.is_finite()) {
                return Err("step: continuous action contains non-finite value".into());
            }
        }
        _ => {
            return Err(format!("step: action {action:?} does not match model action config {model_act:?}"));
        }
    }
    if let Some(env) = shadow_env {
        let space = env.action_space();
        if !space.contains(action) {
            return Err(format!(
                "step: action {action:?} is outside active shadow environment `{}` action space {space:?}",
                env.name()
            ));
        }
    }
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
        .collect()
}

pub(super) fn scale_boxes_if_resized(boxes: &mut [ScoredBox], from_wh: [u32; 2], to_wh: [u32; 2]) {
    if from_wh == to_wh || from_wh[0] == 0 || from_wh[1] == 0 {
        return;
    }
    let sx = to_wh[0] as f32 / from_wh[0] as f32;
    let sy = to_wh[1] as f32 / from_wh[1] as f32;
    let max_x = to_wh[0] as f32;
    let max_y = to_wh[1] as f32;
    for b in boxes {
        let clamped = Xyxy::new(
            (b.x1 * sx).clamp(0.0, max_x),
            (b.y1 * sy).clamp(0.0, max_y),
            (b.x2 * sx).clamp(0.0, max_x),
            (b.y2 * sy).clamp(0.0, max_y),
        );
        b.x1 = clamped.x1;
        b.y1 = clamped.y1;
        b.x2 = clamped.x2;
        b.y2 = clamped.y2;
    }
}
