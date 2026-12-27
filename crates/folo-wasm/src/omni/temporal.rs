//! Streaming temporal object detection (`detect_next_rgba`) and GPU-resident temporal prior state
//! (`GpuTemporalState`) for [`super::OmniRuntime`].

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad, with_autocast};
use folo_data::Image;
use folo_data::world::Action;
use folo_omni::{FoloOmniModel, FuturePyramid, OmniPerceptionContext, OmniSampleOutput};
use folo_vision::model::HeadMode;
#[cfg(not(target_arch = "wasm32"))]
use folo_vision::model::v2::DEFAULT_IOU_FUSION_ALPHA;
use folo_vision::nms::Detection;
#[cfg(not(target_arch = "wasm32"))]
use folo_vision::nms::NmsConfig;
use folo_world::{SampleConfig, WorldActionConfig};

use super::OmniRuntime;
use super::engine::OmniEngine;
use super::options::{OmniTemporalOptions, OmniTemporalOutput};
use super::step::{PreparedHead, detections_to_scored_boxes};
use crate::detector::{Instant, err, ms, rgba_to_image};
use crate::runtime::{
    TensorDownloadBatch, TxnGuard, decode_done_host, decode_omni_reward_host, ensure_f32,
    fit_frame_with_mode, validate_finite_opt_f32, validate_finite_opt_prob,
};
use crate::world::WorldActionValue;

/// GPU-resident streaming temporal state mirroring [`folo_omni::TemporalDetectEngine`].
#[derive(Clone)]
pub(super) struct GpuTemporalState {
    pub(super) context: Tensor,
    pub(super) action_history: Tensor,
    pub(super) memory: Option<Tensor>,
    pending_prior: Option<FuturePyramid>,
    pending_null_memory: Option<Tensor>,
    prev_n3: Option<Tensor>,
    prev_perception_ctx: Option<OmniPerceptionContext>,
    pub(super) seed: u64,
    pub(super) philox_counter: u64,
    frame_index: u64,
}

impl OmniRuntime {
    /// Process the next real observed RGBA frame in the streaming temporal detector.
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

        enum TemporalBranch {
            Gpu {
                step_gen: u64,
                next_state: GpuTemporalState,
                used_prior: bool,
                cur_head: PreparedHead,
                fut_head: Option<PreparedHead>,
                reward_t: Option<Tensor>,
                done_t: Option<Tensor>,
            },
            Cpu(u64, Vec<Detection>, Vec<Detection>, Option<f32>, Option<f32>, bool),
        }

        let (frame_fit, class_names, branch) = {
            let mut inner = self.inner.borrow_mut();
            let step_gen = inner.rt.check_entry(
                expected_gen,
                "detectNext",
                "detectNext: another async operation is already in flight",
            )?;
            let gpu_state = if self.meta.gpu.is_some() {
                Some(inner.gpu_temporal.as_ref().ok_or(
                    "detect_next_rgba: call reset_env or reset_rgba before calling detect_next_rgba",
                )?)
            } else {
                None
            };
            let (fitted, frame_fit) =
                fit_frame_with_mode(rgb, inner.engine.world_config().image_size, opts.fit_mode);
            let sc = opts.resolve_sample_config(&inner.engine.temporal_sample_config())?;
            let class_names = inner.engine.omni_config().class_names.clone();
            let branch = if let Some(prev_state) = gpu_state {
                let (next_state, used_prior, cur_head, fut_head, reward_t, done_t) = gpu_temporal_step(
                    &inner.engine,
                    prev_state,
                    &fitted,
                    prev_action.as_ref(),
                    use_fusion,
                    &sc,
                )?;
                inner.rt.in_flight_gen = Some(step_gen);
                TemporalBranch::Gpu { step_gen, next_state, used_prior, cur_head, fut_head, reward_t, done_t }
            } else {
                let tout = inner
                    .engine
                    .detect_next_temporal_cpu(&fitted, prev_action.as_ref(), nms.clone(), use_fusion, sc)
                    .map_err(err)?;
                let reward = validate_finite_opt_f32(tout.reward, "reward")?;
                let done_prob = validate_finite_opt_prob(tout.done_prob, "done_prob")?;
                inner.last_temporal_fit = Some(frame_fit);
                TemporalBranch::Cpu(
                    tout.frame_index,
                    tout.detections,
                    tout.anticipated_detections,
                    reward,
                    done_prob,
                    tout.used_prior,
                )
            };
            (frame_fit, class_names, branch)
        };

        let (frame_index, cur_dets, fut_dets, reward, done_prob, used_prior) = match branch {
            TemporalBranch::Gpu {
                step_gen,
                next_state,
                used_prior,
                cur_head,
                fut_head,
                reward_t,
                done_t,
            } => {
                let ctx = self.meta.gpu.as_ref().expect("gpu context");
                let txn = TxnGuard::new(&self.inner, step_gen);
                let mut batch = TensorDownloadBatch::with_capacity(6);
                let cur_idx = cur_head.push_to(&mut batch);
                let fut_idx = fut_head.as_ref().map(|h| h.push_to(&mut batch));
                let (ri, di) = (batch.push_opt(reward_t.as_ref()), batch.push_opt(done_t.as_ref()));
                let dl = batch.download(ctx).await?;
                let cur_dets = PreparedHead::decode_opt(Some(&cur_head), Some(cur_idx), &dl, &nms)?;
                let fut_dets = PreparedHead::decode_opt(fut_head.as_ref(), fut_idx, &dl, &nms)?;
                let reward = decode_omni_reward_host(ri.map(|i| &dl[i]))?;
                let (done_prob, _) = decode_done_host(di.map(|i| &dl[i]))?;
                let frame_index = next_state.frame_index;
                {
                    let mut inner = self.inner.borrow_mut();
                    inner.rt.check_gen(Some(step_gen), "detectNext")?;
                    inner.gpu_temporal = Some(next_state);
                    inner.last_temporal_fit = Some(frame_fit);
                    inner.rt.in_flight_gen = None;
                }
                drop(txn);
                (frame_index, cur_dets, fut_dets, reward, done_prob, used_prior)
            }
            TemporalBranch::Cpu(fi, cd, fd, r, dp, up) => (fi, cd, fd, r, dp, up),
        };

        let mut detections = detections_to_scored_boxes(&cur_dets, &class_names);
        let mut anticipated_detections = detections_to_scored_boxes(&fut_dets, &class_names);
        frame_fit.unmap_boxes(&mut detections);
        frame_fit.unmap_boxes(&mut anticipated_detections);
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
}

pub(super) fn cast_memory(
    mem: Option<Tensor>,
    expected: bool,
    dtype: DType,
    ctx_msg: &str,
) -> Result<Option<Tensor>, String> {
    match (expected, mem) {
        (true, Some(m)) => Ok(Some(if m.dtype() == dtype { m } else { m.to_dtype(dtype).map_err(err)? })),
        (true, None) => Err(format!("{ctx_msg}: stateful model omitted memory_out")),
        (false, _) => Ok(None),
    }
}

/// Shift a `[1, C_z * L, H, W]` context window by appending `frame`.
pub(super) fn slide_context(
    prev: &Tensor,
    frame: Tensor,
    c_z: usize,
    context_len: usize,
) -> Result<Tensor, String> {
    if context_len > 1 {
        let tail = prev.narrow(1, c_z, c_z * (context_len - 1)).map_err(err)?;
        Tensor::cat(&[tail, frame], 1).map_err(err)
    } else {
        Ok(frame)
    }
}

/// Shift a `[1, L, ...]` action history by appending `step_tok`.
pub(super) fn slide_action_history(
    prev: &Tensor,
    step_tok: Tensor,
    context_len: usize,
) -> Result<Tensor, String> {
    let tail = prev.narrow(1, 1, context_len - 1).map_err(err)?;
    Tensor::cat(&[tail, step_tok], 1).map_err(err)
}

/// Sample one null-action temporal prior step, returning `(sample_output, full_action_tensor)`.
#[allow(clippy::too_many_arguments)]
pub(super) fn sample_null_prior(
    engine: &OmniEngine,
    prepared_step: Option<&Tensor>,
    context: &Tensor,
    action_history: &Tensor,
    memory: Option<&Tensor>,
    cached_ctx: Option<&OmniPerceptionContext>,
    seed: u64,
    philox_counter: u64,
    cfg: &SampleConfig,
) -> Result<(OmniSampleOutput, Tensor), String> {
    let (device, dtype) = (engine.device(), engine.dtype());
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
    let null_step = match prepared_step {
        Some(step) => step.clone(),
        None => null_action_step_tensor(&engine.omni_config().action, use_history, dtype, device)?,
    };
    let full_action =
        if use_history { slide_action_history(action_history, null_step, context_len)? } else { null_step };
    let sampled =
        engine.sample_next_frame(context, &full_action, &z0, memory, cached_ctx, cfg, true).map_err(err)?;
    Ok((sampled, full_action))
}

fn temporal_mem_dtype(omni: &FoloOmniModel, dtype: DType) -> DType {
    if omni.config().memory_horizon_steps > 0 { DType::F32 } else { dtype }
}

#[allow(clippy::too_many_arguments)]
fn finish_temporal_state(
    engine: &OmniEngine,
    context: Tensor,
    action_history: Tensor,
    memory: Option<Tensor>,
    cached_ctx: Option<OmniPerceptionContext>,
    prev_n3: Tensor,
    seed: u64,
    philox_counter: u64,
    frame_index: u64,
    sample_cfg: &SampleConfig,
    ctx_msg: &str,
) -> Result<(GpuTemporalState, OmniSampleOutput), String> {
    let mem_dtype = temporal_mem_dtype(engine.omni_model(), engine.dtype());
    let (mut sampled, _) = sample_null_prior(
        engine,
        None,
        &context,
        &action_history,
        memory.as_ref(),
        cached_ctx.as_ref(),
        seed,
        philox_counter,
        sample_cfg,
    )?;
    let next_null_mem = cast_memory(sampled.memory.take(), memory.is_some(), mem_dtype, ctx_msg)?;
    let has_mem = memory.is_some();
    let state = GpuTemporalState {
        context,
        action_history,
        memory,
        pending_prior: sampled.future_pyramid.clone(),
        pending_null_memory: next_null_mem,
        prev_n3: Some(prev_n3),
        prev_perception_ctx: if has_mem { cached_ctx } else { None },
        seed,
        philox_counter: philox_counter + 1,
        frame_index,
    };
    Ok((state, sampled))
}

#[allow(clippy::type_complexity)]
pub(super) fn init_gpu_temporal_state(
    engine: &OmniEngine,
    frame: &Image,
    seed: u64,
) -> Result<(GpuTemporalState, Vec<Detection>, Vec<Detection>, Option<f32>, Option<f32>), String> {
    let _ng = no_grad();
    with_autocast(false, || {
        let (omni, device, dtype) = (engine.omni_model(), engine.device(), engine.dtype());
        #[cfg(not(target_arch = "wasm32"))]
        let pixel_hw = [omni.config().image_size[1], omni.config().image_size[0]];

        let (frame_latent, perception_in) = engine.encode_frame_pair(frame)?;
        let (_, _, h, w) = frame_latent.dims4().map_err(err)?;
        let pyr = omni.encoder.forward(&perception_in).map_err(err)?;
        let neck_raw = omni.neck.forward(&pyr).map_err(err)?;
        #[cfg(not(target_arch = "wasm32"))]
        let (cur_head, cls_maps_det) = {
            let (head, maps) = omni.detect_head.forward_with_cls_maps(&neck_raw, pixel_hw).map_err(err)?;
            (head, Some(maps))
        };
        #[cfg(target_arch = "wasm32")]
        let cls_maps_det: Option<[Tensor; 3]> = None;

        let context_len = omni.config().context_len;
        let context = if context_len == 1 {
            frame_latent
        } else {
            Tensor::cat(&vec![frame_latent; context_len], 1).map_err(err)?
        };
        let action_history = empty_action_history(&omni.config().action, context_len, dtype, device)?;
        let mem_dtype = temporal_mem_dtype(omni, dtype);
        let memory = engine
            .memory_shape(1, [h, w])
            .map(|shape| Tensor::zeros_with(shape, mem_dtype, device).map_err(err))
            .transpose()?;
        let cached_ctx = build_perception_ctx(omni, &neck_raw, &pyr.scene_vec, cls_maps_det, None, false)?;
        let (state, sampled) = finish_temporal_state(
            engine,
            context,
            action_history,
            memory,
            cached_ctx,
            neck_raw.n3.detach(),
            seed,
            0,
            0,
            &engine.temporal_sample_config(),
            "reset",
        )?;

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
            let to_cpu = |t: Option<&Tensor>| -> Result<Option<Tensor>, String> {
                t.map(|t| ensure_f32(t)?.to_device(Device::Cpu).map_err(err)).transpose()
            };
            let (r, dp) = (to_cpu(sampled.reward.as_ref())?, to_cpu(sampled.done_logits.as_ref())?);
            (d, a, decode_omni_reward_host(r.as_ref())?, decode_done_host(dp.as_ref())?.0)
        };
        #[cfg(target_arch = "wasm32")]
        let (init_dets, init_ant, reward, done_prob) = {
            let _ = sampled;
            (Vec::new(), Vec::new(), None, None)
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
    sample_cfg: &SampleConfig,
) -> Result<
    (GpuTemporalState, bool, PreparedHead, Option<PreparedHead>, Option<Tensor>, Option<Tensor>),
    String,
> {
    let _ng = no_grad();
    with_autocast(false, || {
        let (omni, device, dtype) = (engine.omni_model(), engine.device(), engine.dtype());
        let pixel_hw = [omni.config().image_size[1], omni.config().image_size[0]];
        let context_len = omni.config().context_len;
        let use_history = engine.supports_action_history() && context_len > 1;

        let (frame_latent, perception_in) = engine.encode_frame_pair(frame)?;
        let prev_action_t = prev_action
            .map(|act| encode_action_tensor(&omni.config().action, act, use_history, dtype, device))
            .transpose()?;

        let pyr = omni.encoder.forward(&perception_in).map_err(err)?;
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
            Some(cls_maps_det),
            prev.prev_n3.as_ref(),
            used_prior,
        )?;

        let c_z = engine.codec().latent_channels();
        let next_context = slide_context(&prev.context, frame_latent, c_z, context_len)?;
        let next_action_history = if use_history {
            let step_tok = match &prev_action_t {
                Some(t) => t.clone(),
                None => null_action_step_tensor(&omni.config().action, true, dtype, device)?,
            };
            slide_action_history(&prev.action_history, step_tok, context_len)?
        } else {
            prev.action_history.clone()
        };

        let mem_dtype = temporal_mem_dtype(omni, dtype);
        let next_live_memory = if let Some(ref prev_mem) = prev.memory {
            if let Some(ref act_t) = prev_action_t {
                let full_prev = if use_history { &next_action_history } else { act_t };
                let (_, _, h, w) = prev.context.dims4().map_err(err)?;
                let z0 = Tensor::zeros_with([1, c_z, h, w], dtype, device).map_err(err)?;
                let t0 = Tensor::zeros_with([1], dtype, device).map_err(err)?;
                let tau = Tensor::full_with([1], f64::from(sample_cfg.context_noise_level), dtype, device)
                    .map_err(err)?;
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
                cast_memory(dyn_out.memory_out, true, mem_dtype, "detectNext")?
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

        let (state, sampled) = finish_temporal_state(
            engine,
            next_context,
            next_action_history,
            next_live_memory,
            cached_ctx,
            neck_raw.n3.detach(),
            prev.seed,
            prev.philox_counter,
            prev.frame_index + 1,
            sample_cfg,
            "detectNext",
        )?;
        let fut_head = sampled
            .future_pyramid
            .as_ref()
            .map(|fp| PreparedHead::from_head_v2(omni.decode_future_head_eval(fp, pixel_hw).map_err(err)?))
            .transpose()?;
        let reward_t = sampled.reward.as_ref().map(ensure_f32).transpose()?;
        let done_t = sampled.done_logits.as_ref().map(ensure_f32).transpose()?;
        Ok((state, used_prior, cur_head, fut_head, reward_t, done_t))
    })
}

fn build_perception_ctx(
    omni: &FoloOmniModel,
    neck_raw: &folo_omni::OmniNeckFeatures,
    scene_vec: &Tensor,
    cls_maps_det: Option<[Tensor; 3]>,
    prev_n3: Option<&Tensor>,
    used_prior: bool,
) -> Result<Option<OmniPerceptionContext>, String> {
    if omni.object_prior.is_none() {
        return Ok(None);
    }
    let eval_o2o = omni.detect_head.head_mode() == HeadMode::O2o && omni.detect_head.o2o_cls.is_some();
    let [cls3, cls4, cls5] = match cls_maps_det {
        Some(maps) if !used_prior && !eval_o2o => maps,
        _ => omni.detect_head.forward_cls_maps_only(neck_raw).map_err(err)?,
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

fn discrete_tok(val: f64, use_history: bool, device: Device) -> Result<Tensor, String> {
    if use_history {
        Tensor::full_with([1, 1], val, DType::U32, device)
    } else {
        Tensor::full_with([1], val, DType::U32, device)
    }
    .map_err(err)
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

pub(super) fn null_action_step_tensor(
    cfg: &WorldActionConfig,
    use_history: bool,
    dtype: DType,
    device: Device,
) -> Result<Tensor, String> {
    match *cfg {
        WorldActionConfig::Discrete { num_actions } => discrete_tok(num_actions as f64, use_history, device),
        WorldActionConfig::Continuous { dim } => if use_history {
            Tensor::zeros_with([1, 1, dim + 1], dtype, device)
        } else {
            Tensor::zeros_with([1, dim + 1], dtype, device)
        }
        .map_err(err),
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
            discrete_tok(f64::from(*idx), use_history, device)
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

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use folo_core::DType;
    use folo_core::rng::Rng;
    use folo_data::Image;
    use folo_data::world::Action;
    use folo_nn::Module;
    use folo_omni::{FoloOmniModel, LatentOmniModel, OmniModelConfig, OmniScale};
    use folo_world::{OdeSolver, SampleConfig, WorldActionConfig, WorldVae, WorldVaeConfig};

    use super::{OmniEngine, gpu_temporal_step, init_gpu_temporal_state};
    use crate::runtime::SharedModel;

    fn test_rgb(w: u32, h: u32, phase: u32) -> Image {
        let mut data = Vec::with_capacity((w as usize) * (h as usize) * 3);
        for y in 0..h {
            for x in 0..w {
                data.push(((x * 5 + phase * 17) & 0xFF) as u8);
                data.push(((y * 7 + phase * 23) & 0xFF) as u8);
                data.push((((x + y) * 3 + phase * 11) & 0xFF) as u8);
            }
        }
        Image { width: w, height: h, data }
    }

    fn tiny_temporal_cfg(size: [usize; 2]) -> OmniModelConfig {
        OmniModelConfig::new(OmniScale::TinyTest, size, 3, 2, WorldActionConfig::Discrete { num_actions: 4 })
            .with_class_names(vec!["a".into(), "b".into(), "c".into()])
            .with_object_prior(true)
            .with_predictive_fusion(true)
    }

    #[test]
    fn pixel_perception_latent_model_runs_perception_and_temporal_steps_in_wasm_engine() {
        let cfg = tiny_temporal_cfg([128, 96])
            .with_latent(4, 4)
            .with_pixel_perception(true)
            .with_spd_stem(true)
            .with_attn_window(4)
            .with_max_grid_hw(4);
        let omni = FoloOmniModel::new(cfg, &mut Rng::seed(951)).unwrap();
        let vae = WorldVae::new(
            WorldVaeConfig::new(4, 4).with_base_channels(16).with_groups(8),
            &mut Rng::seed(952),
        )
        .unwrap();
        let scfg = SampleConfig::new(OdeSolver::Euler, 1).with_deterministic_init(true);
        let engine =
            OmniEngine::latent(SharedModel::new(LatentOmniModel::new(omni, vae).unwrap()), scfg, 19).unwrap();

        let (f0, f1) = (test_rgb(128, 96, 1), test_rgb(128, 96, 2));
        let px = engine.encode_perception_frame(&f0).unwrap();
        assert_eq!(
            (px.dims(), engine.omni_model().forward_vision(&px).unwrap().0.box_raw.dims()[2]),
            (&[1, 3, 96, 128][..], 12 * 16 + 6 * 8 + 3 * 4)
        );
        let st0 = init_gpu_temporal_state(&engine, &f0, 19).unwrap().0;
        let (st1, used_prior, ..) =
            gpu_temporal_step(&engine, &st0, &f1, Some(&Action::Discrete(1)), true, &scfg).unwrap();
        assert!(used_prior && st0.context.dims() == [1, 8, 24, 32] && st1.context.dims() == [1, 8, 24, 32]);
    }

    #[test]
    fn gpu_temporal_preserves_f32_chrono_memory_across_reset_action_and_null_steps() {
        let cfg = tiny_temporal_cfg([32, 32])
            .with_memory_channels(8)
            .with_memory_horizon_steps(900)
            .with_memory_object_gating(true);
        let mut model = FoloOmniModel::new(cfg, &mut Rng::seed(71)).unwrap();
        if let Some(dev) = folo_gpu::GpuContext::shared()
            .ok()
            .filter(|ctx| {
                ctx.summary().device_type != "Cpu" || std::env::var("FOLO_GPU_TEST_SOFTWARE").is_ok()
            })
            .and_then(|_| folo_gpu::init().ok())
            .filter(|&d| folo_core::backend::computes_f16(d))
        {
            model.to_dtype(DType::F16).unwrap();
            model.to_device(dev).unwrap();
        }
        model.eval();

        let scfg = SampleConfig::new(OdeSolver::Euler, 1).with_deterministic_init(true);
        let engine = OmniEngine::pixel(SharedModel::new(model), scfg, 17).unwrap();
        let (f0, f1, f2) = (test_rgb(32, 32, 1), test_rgb(32, 32, 2), test_rgb(32, 32, 3));
        let st0 = init_gpu_temporal_state(&engine, &f0, 17).unwrap().0;
        let st1 = gpu_temporal_step(&engine, &st0, &f1, Some(&Action::Discrete(1)), true, &scfg).unwrap().0;
        let st2 = gpu_temporal_step(&engine, &st1, &f2, None, true, &scfg).unwrap().0;
        for st in [&st0, &st1, &st2] {
            assert_eq!(
                (st.memory.as_ref().unwrap().dtype(), st.pending_null_memory.as_ref().unwrap().dtype()),
                (DType::F32, DType::F32)
            );
        }
    }
}
