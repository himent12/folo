//! Async single-frame detection, autoregressive world stepping, streaming temporal detection, and
//! object-aware MPC planning for [`super::OmniRuntime`].
//!
//! Every WebGPU path batches all device outputs into a single [`folo_gpu::download_many_async`] call
//! and drops all `RefCell` borrows before `.await`ing, so browser WebGPU never blocks or traps.

use std::cell::RefCell;

use folo_api::ScoredBox;
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad, with_autocast};
use folo_data::Image;
use folo_data::world::{Action, Environment, ResizeMode, resize_frame};
use folo_gpu::GpuContext;
use folo_omni::{FoloOmniModel, FuturePyramid, OmniPerceptionContext, OmniPlanner, OmniRolloutStep};
use folo_vision::boxes::Xyxy;
use folo_vision::eval::validate_per_class_conf;
use folo_vision::model::v2::{DEFAULT_IOU_FUSION_ALPHA, HeadOutputV2, fuse_cls_iou_scores};
use folo_vision::model::{HeadMode, HeadOutput};
use folo_vision::nms::{Detection, NmsConfig, postprocess};
use folo_world::{WorldActionConfig, symexp_f32};

use super::engine::{OmniEngine, SharedOmniModel};
use super::options::{
    OmniDetectOutput, OmniPlanAndStepOutput, OmniPlanOptions, OmniStepOptions, OmniStepOutput,
    OmniTemporalOptions, OmniTemporalOutput,
};
use super::{OmniInner, OmniRuntime};
use crate::detector::{DetectOptions, Instant, err, ms, rgba_to_image, validate_detect_params};
use crate::world::{WorldActionValue, WorldPlanResult, neg_one_planar_to_rgba, rgb_image_to_rgba};

struct OmniTxnGuard<'a> {
    inner: &'a RefCell<OmniInner>,
    generation: u64,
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

/// GPU-resident streaming temporal state mirroring [`folo_omni::TemporalDetectEngine`] so WebGPU
/// `detect_next_rgba` runs completely asynchronously with zero blocking GPU→CPU readbacks.
#[derive(Clone)]
pub(super) struct GpuTemporalState {
    context: Tensor,
    action_history: Tensor,
    memory: Option<Tensor>,
    pending_prior: Option<FuturePyramid>,
    pending_null_memory: Option<Tensor>,
    prev_n3: Option<Tensor>,
    prev_perception_ctx: Option<OmniPerceptionContext>,
    seed: u64,
    philox_counter: u64,
    frame_index: u64,
}

/// Pre-decoded device-resident detection head tensors ready for a single `download_many_async`.
struct PreparedHead {
    dec: Tensor,
    iou: Option<Tensor>,
    mode: HeadMode,
    num_classes: usize,
    num_anchors: usize,
}

impl PreparedHead {
    fn from_head_v2(head: HeadOutputV2) -> Result<Self, String> {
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

    fn decode_host(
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
        let txn = OmniTxnGuard { inner: &self.inner, generation: step_gen };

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

    /// Process the next real observed RGBA frame in the streaming temporal detector with optional
    /// `prev_action` and `use_predictive_fusion` toggle.
    ///
    /// Returns current-frame detections (fused with `PredictiveFusionGate` when enabled and a prior is
    /// available) plus anticipated `t + 1` detections, reward, and termination probability.
    pub async fn detect_next_rgba(
        &self,
        rgba: &[u8],
        width: u32,
        height: u32,
        prev_action: Option<WorldActionValue>,
        opts: OmniTemporalOptions,
    ) -> Result<OmniTemporalOutput, String> {
        self.detect_next_at(rgba, width, height, prev_action.map(|a| a.to_action()), opts, None).await
    }

    pub(crate) async fn detect_next_at(
        &self,
        rgba: &[u8],
        width: u32,
        height: u32,
        prev_action: Option<Action>,
        opts: OmniTemporalOptions,
        expected_gen: Option<u64>,
    ) -> Result<OmniTemporalOutput, String> {
        let t0 = Instant::now();
        let nms = opts.resolve_nms()?;
        let use_fusion = opts.use_predictive_fusion();
        let rgb = rgba_to_image(rgba, width, height)?;

        if self.gpu.is_none() {
            let mut inner = self.inner.borrow_mut();
            if let Some(eg) = expected_gen
                && inner.generation != eg
            {
                return Err("detectNext cancelled by concurrent reset or restore".into());
            }
            if inner.in_flight_gen.is_some() {
                return Err("detectNext: another async operation is already in flight".into());
            }
            let model_size = inner.engine.world_config().image_size;
            let fitted = if [width, height] == model_size {
                rgb
            } else {
                resize_frame(&rgb, model_size, ResizeMode::Stretch)
            };
            let base_sc = inner.engine.temporal_sample_config();
            let sc = opts.resolve_sample_config(&base_sc)?;
            let class_names = inner.engine.omni_config().class_names.clone();
            let tout = inner
                .engine
                .detect_next_temporal_cpu(&fitted, prev_action.as_ref(), nms, use_fusion, sc)
                .map_err(err)?;
            let mut detections = detections_to_scored_boxes(&tout.detections, &class_names);
            let mut anticipated_detections =
                detections_to_scored_boxes(&tout.anticipated_detections, &class_names);
            scale_boxes_if_resized(&mut detections, model_size, [width, height]);
            scale_boxes_if_resized(&mut anticipated_detections, model_size, [width, height]);
            return Ok(OmniTemporalOutput {
                frame_index: tout.frame_index,
                width,
                height,
                detections,
                anticipated_detections,
                reward: tout.reward,
                done_prob: tout.done_prob,
                used_prior: tout.used_prior,
                timing_ms: ms(t0),
            });
        }

        // WebGPU non-blocking async temporal path: runs encoder/neck/fusion/prior on GPU, downloads
        // all outputs in ONE `download_many_async` call, and commits state atomically.
        let ctx = self.gpu.as_ref().expect("gpu context present");
        let (step_gen, model_size, class_names, next_state, used_prior, cur_head, fut_head, reward_t, done_t) = {
            let mut inner = self.inner.borrow_mut();
            if let Some(eg) = expected_gen
                && inner.generation != eg
            {
                return Err("detectNext cancelled by concurrent reset or restore".into());
            }
            if inner.in_flight_gen.is_some() {
                return Err("detectNext: another async operation is already in flight".into());
            }
            let prev_state = inner.gpu_temporal.clone().ok_or_else(|| {
                "detect_next_rgba: call reset_env or reset_rgba before calling detect_next_rgba".to_string()
            })?;
            let model_size = inner.engine.world_config().image_size;
            let fitted = if [width, height] == model_size {
                rgb
            } else {
                resize_frame(&rgb, model_size, ResizeMode::Stretch)
            };
            let base_sc = inner.engine.temporal_sample_config();
            let sc = opts.resolve_sample_config(&base_sc)?;
            let class_names = inner.engine.omni_config().class_names.clone();

            let (next_state, used_prior, cur_head, fut_head, reward_t, done_t) = gpu_temporal_step(
                &inner.engine,
                &prev_state,
                &fitted,
                prev_action.as_ref(),
                use_fusion,
                &sc,
            )?;
            let step_gen = inner.generation;
            inner.in_flight_gen = Some(step_gen);
            (step_gen, model_size, class_names, next_state, used_prior, cur_head, fut_head, reward_t, done_t)
        };
        let txn = OmniTxnGuard { inner: &self.inner, generation: step_gen };

        let mut refs: Vec<&Tensor> = Vec::with_capacity(6);
        let cur_dec_idx = 0usize;
        refs.push(&cur_head.dec);
        let cur_iou_idx = cur_head.iou.as_ref().map(|t| {
            let i = refs.len();
            refs.push(t);
            i
        });
        let fut_dec_idx = fut_head.as_ref().map(|h| {
            let i = refs.len();
            refs.push(&h.dec);
            i
        });
        let fut_iou_idx = fut_head.as_ref().and_then(|h| {
            h.iou.as_ref().map(|t| {
                let i = refs.len();
                refs.push(t);
                i
            })
        });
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

        let downloaded = folo_gpu::download_many_async(ctx, &refs).await.map_err(err)?;
        let cur_dets =
            cur_head.decode_host(&downloaded[cur_dec_idx], cur_iou_idx.map(|i| &downloaded[i]), &nms)?;
        let fut_dets = match (&fut_head, fut_dec_idx) {
            (Some(h), Some(di)) => {
                h.decode_host(&downloaded[di], fut_iou_idx.map(|i| &downloaded[i]), &nms)?
            }
            _ => Vec::new(),
        };
        let reward = decode_reward_host(r_idx.map(|i| &downloaded[i]))?;
        let (done_prob, _) = decode_done_host(d_idx.map(|i| &downloaded[i]))?;

        let frame_index = next_state.frame_index;
        {
            let mut inner = self.inner.borrow_mut();
            if inner.generation != step_gen {
                return Err("detectNext cancelled by concurrent reset or restore".into());
            }
            inner.gpu_temporal = Some(next_state);
            inner.in_flight_gen = None;
        }
        drop(txn);

        let mut detections = detections_to_scored_boxes(&cur_dets, &class_names);
        let mut anticipated_detections = detections_to_scored_boxes(&fut_dets, &class_names);
        scale_boxes_if_resized(&mut detections, model_size, [width, height]);
        scale_boxes_if_resized(&mut anticipated_detections, model_size, [width, height]);

        Ok(OmniTemporalOutput {
            frame_index,
            width,
            height,
            detections,
            anticipated_detections,
            reward,
            done_prob,
            used_prior,
            timing_ms: ms(t0),
        })
    }

    /// Run Object-Aware MPC planning from the current rollout state without mutating live rollout or
    /// shadow-environment state.
    pub async fn plan(&self, opts: OmniPlanOptions) -> Result<WorldPlanResult, String> {
        self.plan_at(opts, None).await
    }

    /// Plan from the current rollout state using [`folo_omni::OmniPlanner`] (supporting `NeuralReward`,
    /// `Approach`, `Avoid`, `AlignAxis`, and `KeepVisible`) and immediately execute the recommended action.
    pub async fn plan_and_step(&self, opts: OmniPlanOptions) -> Result<OmniPlanAndStepOutput, String> {
        self.plan_and_step_at(opts, None).await
    }

    pub(crate) async fn plan_at(
        &self,
        opts: OmniPlanOptions,
        expected_gen: Option<u64>,
    ) -> Result<WorldPlanResult, String> {
        let t0 = Instant::now();
        #[cfg(target_arch = "wasm32")]
        if self.gpu.is_some() {
            return Err(
                "plan: Object-Aware MPC planning on wasm32 WebGPU requires async batched head readback; load with { backend: \"cpu\" } to run OmniPlanner in the browser"
                    .into(),
            );
        }

        let (plan_gen, reset_epoch, state, plan_cfg, mut planner) = {
            let mut inner = self.inner.borrow_mut();
            if let Some(eg) = expected_gen
                && inner.generation != eg
            {
                return Err("plan cancelled by concurrent reset or restore".into());
            }
            if inner.in_flight_gen.is_some() {
                return Err(
                    "plan: another step or plan is already in flight; await it before calling plan() again"
                        .into(),
                );
            }
            let omni_cfg = inner.engine.omni_config();
            let (plan_cfg, sample_cfg) = opts.resolve(
                &self.action_space,
                inner.engine.sample_config(),
                self.default_seed,
                &omni_cfg.class_names,
                omni_cfg.num_classes,
            )?;
            let want_batch = OmniPlanner::<SharedOmniModel<FoloOmniModel>>::recommended_batch_size(
                &plan_cfg.planner,
                &self.action_space,
            )
            .map_err(err)?;

            let existing = inner.planner.take();
            let planner = match existing {
                Some(mut p) if p.batch_size() == want_batch => {
                    let seed_changed = p.seed() != plan_cfg.planner.seed;
                    if let Err(e) =
                        p.set_sample_config(sample_cfg).and_then(|()| p.set_config(plan_cfg.clone()))
                    {
                        inner.planner = Some(p);
                        return Err(err(e));
                    }
                    if seed_changed {
                        p.reset_warm_start();
                    }
                    p
                }
                _ => inner
                    .engine
                    .new_planner(sample_cfg, self.action_space.clone(), plan_cfg.clone())
                    .map_err(err)?,
            };

            let state = inner.engine.fork_rollout_state();
            let plan_gen = inner.generation;
            let reset_epoch = inner.planner_reset_epoch;
            inner.in_flight_gen = Some(plan_gen);
            (plan_gen, reset_epoch, state, plan_cfg, planner)
        };
        let txn = OmniTxnGuard { inner: &self.inner, generation: plan_gen };

        let plan_outcome = planner.plan_from_state(&state).map_err(err);

        let result = {
            let mut inner = self.inner.borrow_mut();
            let stale = inner.generation != plan_gen;
            let reset_during = inner.planner_reset_epoch != reset_epoch;
            if stale || reset_during {
                planner.reset_warm_start();
            }
            if !stale {
                inner.planner = Some(planner);
                inner.in_flight_gen = None;
            } else if inner.planner.is_none() && inner.in_flight_gen.is_none() {
                inner.planner = Some(planner);
            }
            if stale {
                return Err("plan cancelled by concurrent reset or restore".into());
            }
            plan_outcome?
        };
        drop(txn);

        Ok(WorldPlanResult::from_plan_result(plan_cfg.planner.kind, result, &self.action_space, ms(t0)))
    }

    pub(crate) async fn plan_and_step_at(
        &self,
        opts: OmniPlanOptions,
        expected_gen: Option<u64>,
    ) -> Result<OmniPlanAndStepOutput, String> {
        let entry_gen = {
            let inner = self.inner.borrow();
            if let Some(eg) = expected_gen
                && inner.generation != eg
            {
                return Err("planAndStep cancelled by concurrent reset or restore".into());
            }
            inner.generation
        };
        let step_opts = opts.to_step_options();
        let plan = self.plan_at(opts, Some(entry_gen)).await?;
        let action = plan.best_action();
        let step = self.step_action_at(action, step_opts, Some(entry_gen)).await?;
        Ok(OmniPlanAndStepOutput { plan, step })
    }
}

// ---- GPU probe & temporal state helpers -------------------------------------------------------------------------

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

/// Initialize GPU-resident streaming temporal state on `reset_env` / `reset_rgba`.
///
/// On `wasm32` WebGPU, avoids synchronous GPU readbacks (returning empty detection lists); on native
/// GPU, decodes initial detections so native tests verify GPU reset parity.
#[allow(clippy::type_complexity)]
pub(super) fn init_gpu_temporal_state(
    engine: &OmniEngine,
    frame: &Image,
    seed: u64,
) -> Result<(GpuTemporalState, Vec<Detection>, Vec<Detection>, Option<f32>, Option<f32>), String> {
    let _ng = no_grad();
    with_autocast(false, || {
        let omni = engine.omni_model();
        let device = engine.device();
        let dtype = engine.dtype();
        let [img_w, img_h] = omni.config().image_size;
        let pixel_hw = [img_h, img_w];

        let frame_latent = engine.encode_single_frame(frame)?;
        let (_, _, h, w) = frame_latent.dims4().map_err(err)?;
        let pyr = omni.encoder.forward(&frame_latent).map_err(err)?;
        let neck_raw = omni.neck.forward(&pyr).map_err(err)?;
        let (cur_head, cls_maps_det) =
            omni.detect_head.forward_with_cls_maps(&neck_raw, pixel_hw).map_err(err)?;

        let context_len = omni.config().context_len;
        let context = if context_len == 1 {
            frame_latent
        } else {
            let parts: Vec<Tensor> = (0..context_len).map(|_| frame_latent.clone()).collect();
            Tensor::cat(&parts, 1).map_err(err)?
        };
        let action_history = empty_action_history(&omni.config().action, context_len, dtype, device)?;
        let memory = match engine.memory_shape(1, [h, w]) {
            Some(shape) => Some(Tensor::zeros_with(shape, dtype, device).map_err(err)?),
            None => None,
        };
        let cached_ctx = build_perception_ctx(omni, &neck_raw, &pyr.scene_vec, cls_maps_det, None, false)?;

        let sample_cfg = engine.temporal_sample_config();
        let sampled = run_prior_sample(
            engine,
            &context,
            &action_history,
            memory.as_ref(),
            cached_ctx.as_ref(),
            seed,
            0,
            &sample_cfg,
        )?;
        let next_null_mem = match (memory.is_some(), sampled.memory) {
            (true, Some(m)) => Some(if m.dtype() == dtype { m } else { m.to_dtype(dtype).map_err(err)? }),
            (true, None) => return Err("reset: stateful model omitted memory_out during prior step".into()),
            (false, _) => None,
        };

        #[cfg(not(target_arch = "wasm32"))]
        let (init_dets, init_ant, reward, done_prob) = {
            let nms = NmsConfig::default();
            let d =
                cur_head.detections(&nms, DEFAULT_IOU_FUSION_ALPHA).map_err(err)?.pop().unwrap_or_default();
            let a = match &sampled.future_pyramid {
                Some(fp) => omni
                    .decode_future_head_eval(fp, pixel_hw)
                    .map_err(err)?
                    .detections(&nms, DEFAULT_IOU_FUSION_ALPHA)
                    .map_err(err)?
                    .pop()
                    .unwrap_or_default(),
                None => Vec::new(),
            };
            let r = match &sampled.reward {
                Some(t) => {
                    let cpu = ensure_f32(t)?.to_device(Device::Cpu).map_err(err)?;
                    decode_reward_host(Some(&cpu))?
                }
                None => None,
            };
            let dp = match &sampled.done_logits {
                Some(t) => {
                    let cpu = ensure_f32(t)?.to_device(Device::Cpu).map_err(err)?;
                    decode_done_host(Some(&cpu))?.0
                }
                None => None,
            };
            (d, a, r, dp)
        };
        #[cfg(target_arch = "wasm32")]
        let (init_dets, init_ant, reward, done_prob) = {
            let _ = cur_head;
            (Vec::new(), Vec::new(), None, None)
        };

        let has_mem = memory.is_some();
        let state = GpuTemporalState {
            context,
            action_history,
            memory,
            pending_prior: sampled.future_pyramid,
            pending_null_memory: next_null_mem,
            prev_n3: Some(neck_raw.n3.detach()),
            prev_perception_ctx: if has_mem { cached_ctx } else { None },
            seed,
            philox_counter: 1,
            frame_index: 0,
        };
        Ok((state, init_dets, init_ant, reward, done_prob))
    })
}

#[allow(clippy::type_complexity)]
fn gpu_temporal_step(
    engine: &OmniEngine,
    prev: &GpuTemporalState,
    frame: &Image,
    prev_action: Option<&Action>,
    use_predictive_fusion: bool,
    sample_cfg: &folo_world::SampleConfig,
) -> Result<
    (GpuTemporalState, bool, PreparedHead, Option<PreparedHead>, Option<Tensor>, Option<Tensor>),
    String,
> {
    let _ng = no_grad();
    with_autocast(false, || {
        let omni = engine.omni_model();
        let device = engine.device();
        let dtype = engine.dtype();
        let [img_w, img_h] = omni.config().image_size;
        let pixel_hw = [img_h, img_w];
        let context_len = omni.config().context_len;
        let use_history = engine.supports_action_history() && context_len > 1;

        let frame_latent = engine.encode_single_frame(frame)?;
        let prev_action_t = match prev_action {
            Some(act) => Some(encode_action_tensor(&omni.config().action, act, use_history, dtype, device)?),
            None => None,
        };

        let pyr = omni.encoder.forward(&frame_latent).map_err(err)?;
        let neck_raw = omni.neck.forward(&pyr).map_err(err)?;
        let (neck_for_det, used_prior) =
            match (use_predictive_fusion, &omni.predictive_gate, &prev.pending_prior) {
                (true, Some(gate), Some(prior)) => (gate.forward(&neck_raw, prior).map_err(err)?, true),
                _ => (neck_raw.clone(), false),
            };
        let (cur_head_v2, cls_maps_det) =
            omni.detect_head.forward_with_cls_maps(&neck_for_det, pixel_hw).map_err(err)?;
        let cur_head = PreparedHead::from_head_v2(cur_head_v2)?;

        let cached_ctx = build_perception_ctx(
            omni,
            &neck_raw,
            &pyr.scene_vec,
            cls_maps_det,
            prev.prev_n3.as_ref(),
            used_prior,
        )?;

        let c_z = engine.codec().latent_channels();
        let next_context = if context_len > 1 {
            let tail = prev.context.narrow(1, c_z, c_z * (context_len - 1)).map_err(err)?;
            Tensor::cat(&[tail, frame_latent], 1).map_err(err)?
        } else {
            frame_latent
        };
        let next_action_history = if use_history {
            let step_tok = match &prev_action_t {
                Some(t) => t.clone(),
                None => null_action_step_tensor(&omni.config().action, true, dtype, device)?,
            };
            let tail = prev.action_history.narrow(1, 1, context_len - 1).map_err(err)?;
            Tensor::cat(&[tail, step_tok], 1).map_err(err)?
        } else {
            prev.action_history.clone()
        };

        let next_live_memory = if let Some(ref prev_mem) = prev.memory {
            if let Some(ref act_t) = prev_action_t {
                let full_prev = if use_history { &next_action_history } else { act_t };
                let (_, _, h, w) = prev.context.dims4().map_err(err)?;
                let z0 = Tensor::zeros_with([1, c_z, h, w], dtype, device).map_err(err)?;
                let t0 = Tensor::zeros_with([1], dtype, device).map_err(err)?;
                let tau_val = sample_cfg.context_noise_level;
                let tau = Tensor::full_with([1], f64::from(tau_val), dtype, device).map_err(err)?;
                let dyn_out = omni
                    .predict_velocity_omni(
                        &z0,
                        &prev.context,
                        &t0,
                        &tau,
                        full_prev,
                        Some(prev_mem),
                        prev.prev_perception_ctx.as_ref(),
                        false,
                    )
                    .map_err(err)?;
                let m = dyn_out
                    .memory_out
                    .ok_or_else(|| "detectNext: stateful model omitted memory_out".to_string())?;
                Some(if m.dtype() == dtype { m } else { m.to_dtype(dtype).map_err(err)? })
            } else {
                Some(
                    prev.pending_null_memory
                        .clone()
                        .ok_or_else(|| "detectNext: missing pending_null_memory".to_string())?,
                )
            }
        } else {
            None
        };

        let sampled = run_prior_sample(
            engine,
            &next_context,
            &next_action_history,
            next_live_memory.as_ref(),
            cached_ctx.as_ref(),
            prev.seed,
            prev.philox_counter,
            sample_cfg,
        )?;
        let next_null_mem = match (next_live_memory.is_some(), sampled.memory) {
            (true, Some(m)) => Some(if m.dtype() == dtype { m } else { m.to_dtype(dtype).map_err(err)? }),
            (true, None) => return Err("detectNext: stateful model omitted memory_out".into()),
            (false, _) => None,
        };
        let fut_head = match &sampled.future_pyramid {
            Some(fp) => {
                let h = omni.decode_future_head_eval(fp, pixel_hw).map_err(err)?;
                Some(PreparedHead::from_head_v2(h)?)
            }
            None => None,
        };
        let reward_t = sampled.reward.as_ref().map(ensure_f32).transpose()?;
        let done_t = sampled.done_logits.as_ref().map(ensure_f32).transpose()?;

        let has_mem = next_live_memory.is_some();
        let next_state = GpuTemporalState {
            context: next_context,
            action_history: next_action_history,
            memory: next_live_memory,
            pending_prior: sampled.future_pyramid,
            pending_null_memory: next_null_mem,
            prev_n3: Some(neck_raw.n3.detach()),
            prev_perception_ctx: if has_mem { cached_ctx } else { None },
            seed: prev.seed,
            philox_counter: prev.philox_counter + 1,
            frame_index: prev.frame_index + 1,
        };
        Ok((next_state, used_prior, cur_head, fut_head, reward_t, done_t))
    })
}

fn build_perception_ctx(
    omni: &FoloOmniModel,
    neck_raw: &folo_omni::OmniNeckFeatures,
    scene_vec: &Tensor,
    cls_maps_det: [Tensor; 3],
    prev_n3: Option<&Tensor>,
    used_prior: bool,
) -> Result<Option<OmniPerceptionContext>, String> {
    if omni.object_prior.is_none() {
        return Ok(None);
    }
    let eval_o2o = omni.detect_head.head_mode() == HeadMode::O2o && omni.detect_head.o2o_cls.is_some();
    let [cls3, cls4, cls5] = if !used_prior && !eval_o2o {
        cls_maps_det
    } else {
        omni.detect_head.forward_cls_maps_only(neck_raw).map_err(err)?
    };
    let delta_n3 = if omni.config().context_len >= 2
        && let Some(prev) = prev_n3
    {
        neck_raw.n3.sub(prev).map_err(err)?
    } else {
        Tensor::zeros_with(neck_raw.n3.dims(), neck_raw.n3.dtype(), neck_raw.n3.device()).map_err(err)?
    };
    Ok(Some(OmniPerceptionContext {
        n3: neck_raw.n3.clone(),
        n4: neck_raw.n4.clone(),
        n5: neck_raw.n5.clone(),
        s3: cls3.sigmoid().map_err(err)?,
        s4: cls4.sigmoid().map_err(err)?,
        s5: cls5.sigmoid().map_err(err)?,
        delta_n3,
        scene_vec: scene_vec.clone(),
    }))
}

#[allow(clippy::too_many_arguments)]
fn run_prior_sample(
    engine: &OmniEngine,
    context: &Tensor,
    action_history: &Tensor,
    memory: Option<&Tensor>,
    cached_ctx: Option<&OmniPerceptionContext>,
    seed: u64,
    philox_counter: u64,
    cfg: &folo_world::SampleConfig,
) -> Result<folo_omni::OmniSampleOutput, String> {
    let device = engine.device();
    let dtype = engine.dtype();
    let c_z = engine.codec().latent_channels();
    let context_len = engine.omni_config().context_len;
    let use_history = engine.supports_action_history() && context_len > 1;
    let (_, _, h, w) = context.dims4().map_err(err)?;

    let z0 = if cfg.deterministic_init {
        Tensor::zeros_with([1, c_z, h, w], dtype, device).map_err(err)?
    } else {
        let mut rng = Rng::seed(folo_data::mix_seed(&[seed, philox_counter, 0x5445_4D50]));
        Tensor::randn_on([1, c_z, h, w], 0.0, 1.0, dtype, device, &mut rng).map_err(err)?
    };
    let null_step = null_action_step_tensor(&engine.omni_config().action, use_history, dtype, device)?;
    let full_action = if use_history {
        let tail = action_history.narrow(1, 1, context_len - 1).map_err(err)?;
        Tensor::cat(&[tail, null_step], 1).map_err(err)?
    } else {
        null_step
    };
    engine.sample_next_frame(context, &full_action, &z0, memory, cached_ctx, cfg, true).map_err(err)
}

fn empty_action_history(
    cfg: &WorldActionConfig,
    context_len: usize,
    dtype: DType,
    device: Device,
) -> Result<Tensor, String> {
    match *cfg {
        WorldActionConfig::Discrete { num_actions } => {
            Tensor::full_with([1, context_len], num_actions as f64, DType::U32, device).map_err(err)
        }
        WorldActionConfig::Continuous { dim } => {
            Tensor::zeros_with([1, context_len, dim + 1], dtype, device).map_err(err)
        }
    }
}

fn null_action_step_tensor(
    cfg: &WorldActionConfig,
    use_history: bool,
    dtype: DType,
    device: Device,
) -> Result<Tensor, String> {
    match *cfg {
        WorldActionConfig::Discrete { num_actions } => {
            if use_history {
                Tensor::full_with([1, 1], num_actions as f64, DType::U32, device).map_err(err)
            } else {
                Tensor::full_with([1], num_actions as f64, DType::U32, device).map_err(err)
            }
        }
        WorldActionConfig::Continuous { dim } => {
            if use_history {
                Tensor::zeros_with([1, 1, dim + 1], dtype, device).map_err(err)
            } else {
                Tensor::zeros_with([1, dim + 1], dtype, device).map_err(err)
            }
        }
    }
}

fn encode_action_tensor(
    cfg: &WorldActionConfig,
    action: &Action,
    use_history: bool,
    dtype: DType,
    device: Device,
) -> Result<Tensor, String> {
    match (cfg, action) {
        (WorldActionConfig::Discrete { num_actions }, Action::Discrete(idx)) => {
            if (*idx as usize) >= *num_actions {
                return Err(format!("discrete action {idx} out of range 0..{num_actions}"));
            }
            if use_history {
                Tensor::full_with([1, 1], f64::from(*idx), DType::U32, device).map_err(err)
            } else {
                Tensor::full_with([1], f64::from(*idx), DType::U32, device).map_err(err)
            }
        }
        (WorldActionConfig::Continuous { dim }, Action::Continuous(vals)) => {
            if vals.len() != *dim {
                return Err(format!("continuous action length {} != expected dim {dim}", vals.len()));
            }
            if vals.iter().any(|v| !v.is_finite()) {
                return Err("continuous action contains non-finite value".into());
            }
            let mut t = if use_history {
                let mut v = Vec::with_capacity(*dim + 1);
                v.extend_from_slice(vals);
                v.push(1.0);
                Tensor::from_vec(v, [1, 1, *dim + 1]).map_err(err)?
            } else {
                Tensor::from_slice(vals, [1, *dim]).map_err(err)?
            };
            if dtype != DType::F32 {
                t = t.to_dtype(dtype).map_err(err)?;
            }
            if !device.is_cpu() {
                t = t.to_device(device).map_err(err)?;
            }
            Ok(t)
        }
        _ => Err(format!("action {action:?} does not match model action config {cfg:?}")),
    }
}

// ---- Shared decoding & validation utilities ---------------------------------------------------------------------

fn ensure_f32(t: &Tensor) -> Result<Tensor, String> {
    if t.dtype() == DType::F32 {
        Ok(t.clone())
    } else {
        let _ng = no_grad();
        t.to_dtype(DType::F32).map_err(err)
    }
}

fn decode_reward_host(t: Option<&Tensor>) -> Result<Option<f32>, String> {
    let Some(t) = t else { return Ok(None) };
    let v = t.to_vec::<f32>().map_err(err)?;
    let raw = v.first().copied().unwrap_or(0.0);
    Ok(Some(symexp_f32(raw)))
}

fn decode_done_host(t: Option<&Tensor>) -> Result<(Option<f32>, Option<bool>), String> {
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
