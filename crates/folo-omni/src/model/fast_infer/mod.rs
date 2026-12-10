//! Fast GPU inference utilities for `FoloOmniModel`:
//! - Direct packed `u8` RGB upload + GPU `[-1, 1]` conversion (avoiding CPU planar loops & F16 casts).
//! - Cached `[3, A]` device anchor tables reclaimed by `GpuContext::release_memory()`, with upfront
//!   stride validation.
//! - In-plan GPU candidate-first decoding (`Tensor::detect_candidates`) with exact first-class IoU
//!   score fusion tie-breaking and single-submission `folo_gpu::download_many` readback.

mod candidates;

use folo_core::{DType, Device, Tensor, no_grad};
use folo_data::Image;
use folo_gpu::ForwardPlans;
use folo_vision::decode::make_anchors;
use folo_vision::model::HeadMode;
use folo_vision::model::v2::HeadOutputV2;
use folo_vision::nms::{Detection, NmsConfig};

use crate::error::{OmniError, Result};
use crate::model::dynamics::ObjGrounding;
use crate::model::ops::{match_dtype, spatial_max_safe};
use crate::model::{
    FoloOmniModel, FuturePyramid, OmniNeckFeatures, OmniPerceptionContext, OmniVelocityOutput,
    PreparedObjectPrior, each_module_tensor,
};

pub(crate) use candidates::{
    OMNI_CANDIDATE_READBACK, can_use_gpu_candidate_decode, decode_one_image_records,
    finish_gpu_candidate_tensors, gpu_detect_candidates_in_plan, host_tensor_to_f32_vec, iou_pre_conf,
    split_packed_iou_host,
};

/// Static cache namespace inside `folo_gpu::GpuContext` for `folo-omni` `[3, A]` anchor tensors
/// (distinct from `folo-vision` namespaces `1, 2, 3`).
const OMNI_ANCHORS_NS: u8 = 11;
const OMNI_ANCHORS_CACHE_CAP: usize = 16;

#[inline]
fn device_cache_key(dev: Device) -> u64 {
    match dev {
        Device::Cpu => 0,
        Device::Gpu(id) => (id as u64) + 1,
    }
}

#[inline]
fn pack_strides_key(strides: [u32; 3]) -> (u64, u64) {
    ((strides[0] as u64) | ((strides[1] as u64) << 32), strides[2] as u64)
}

/// Validate `pixel_hw` and `strides` (`> 0`, divides `H` & `W`, checked anchor count arithmetic)
/// before building or caching anchor tables, returning total anchor count `A`.
pub(crate) fn validated_total_anchors_for_hw(pixel_hw: [usize; 2], strides: [u32; 3]) -> Result<usize> {
    let [px_h, px_w] = pixel_hw;
    if px_h == 0 || px_w == 0 {
        return Err(OmniError::Invalid(format!(
            "OmniDetectHead: pixel_hw must be positive in both dimensions, got {pixel_hw:?}"
        )));
    }
    let ih_u32 = u32::try_from(px_h)
        .map_err(|_| OmniError::Invalid(format!("OmniDetectHead: height {px_h} exceeds u32::MAX")))?;
    let iw_u32 = u32::try_from(px_w)
        .map_err(|_| OmniError::Invalid(format!("OmniDetectHead: width {px_w} exceeds u32::MAX")))?;
    let mut total: usize = 0;
    for (i, &s) in strides.iter().enumerate() {
        if s == 0 {
            return Err(OmniError::Invalid(format!("OmniDetectHead: level {i} has zero stride")));
        }
        if !ih_u32.is_multiple_of(s) || !iw_u32.is_multiple_of(s) {
            return Err(OmniError::Invalid(format!(
                "OmniDetectHead: pixel_hw {pixel_hw:?} is not divisible by level {i} stride {s}"
            )));
        }
        let h = (ih_u32 / s) as usize;
        let w = (iw_u32 / s) as usize;
        let hw = h.checked_mul(w).ok_or_else(|| {
            OmniError::Invalid(format!("OmniDetectHead: level {i} anchor count {h} * {w} overflows usize"))
        })?;
        total = total
            .checked_add(hw)
            .ok_or_else(|| OmniError::Invalid("OmniDetectHead: total anchor count overflows usize".into()))?;
    }
    let _ = 3usize
        .checked_mul(total)
        .ok_or_else(|| OmniError::Invalid("OmniDetectHead: anchor table size overflows usize".into()))?;
    Ok(total)
}

/// Upload an interleaved RGB `u8` [`Image`] directly to `device` as a dense `[H, W, 3]` `U8` tensor
/// (4× fewer PCIe bytes than `F32`, zero CPU planar loop or F16 cast). Returns `Ok(None)` on CPU or
/// when `folo_gpu::context_for(device)` is unavailable.
pub(crate) fn upload_rgb8_image_gpu(img: &Image, device: Device) -> Result<Option<Tensor>> {
    if device.is_cpu() {
        return Ok(None);
    }
    let Some(ctx) = folo_gpu::context_for(device) else {
        return Ok(None);
    };
    let (w, h) = (img.width as usize, img.height as usize);
    let expected = w
        .checked_mul(h)
        .and_then(|p| p.checked_mul(3))
        .ok_or_else(|| OmniError::Invalid(format!("image dimensions {w}x{h} overflow")))?;
    if img.data.len() != expected {
        return Err(OmniError::Invalid(format!(
            "image buffer length {} does not match {}x{}x3",
            img.data.len(),
            w,
            h
        )));
    }
    if expected == 0 {
        return Ok(None);
    }
    let padded = expected.next_multiple_of(4);
    let (buf, ()) = ctx
        .upload_with(padded as u64, |mut dst| {
            dst.slice(0..expected).copy_from_slice(&img.data);
            if padded > expected {
                let zeros = [0u8; 4];
                dst.slice(expected..padded).copy_from_slice(&zeros[..padded - expected]);
            }
        })
        .map_err(folo_core::Error::from)?;
    let raw = folo_gpu::tensor_from_buffer(device, DType::U8, [padded], buf)?;
    let trimmed = if padded == expected { raw } else { raw.narrow(0, 0, expected)? };
    Ok(Some(trimmed.reshape([h, w, 3])?))
}

/// Convert a device-resident `[H, W, 3]` `U8` RGB tensor into `[1, 3, H, W]` `[-1.0, 1.0]` of
/// `dtype` using `folo_gpu`'s packed-u32 `rgb8_hwc_to_chw_norm_batch` kernel.
///
/// Always scales into `F32` before subtracting `1.0` and casting to `dtype` so mid-gray pixels
/// (`u8 ≈ 127`, where `u8 * 2/255 ≈ 1.0`) avoid F16 catastrophic cancellation before the `- 1.0`
/// shift, matching `image_to_neg_one_tensor` bit-accurately. Safe to call inside a
/// `ForwardPlans::run_many` recording closure.
pub(crate) fn rgb8_u8_to_neg_one_gpu(u8_img: &Tensor, device: Device, dtype: DType) -> Result<Tensor> {
    let (h, w, c) = u8_img.dims3().map_err(|_| {
        OmniError::Invalid(format!("rgb8_u8_to_neg_one_gpu: expected [H, W, 3], got {:?}", u8_img.dims()))
    })?;
    if c != 3 {
        return Err(OmniError::Invalid(format!("rgb8_u8_to_neg_one_gpu: expected 3 channels, got {c}")));
    }
    let ctx = folo_gpu::context_for(device).ok_or_else(|| {
        OmniError::Invalid(format!("rgb8_u8_to_neg_one_gpu: missing GpuContext for {device:?}"))
    })?;
    let x_02 = folo_gpu::rgb8_hwc_to_chw_norm_batch(&ctx, device, &[u8_img], h, w, 2.0 / 255.0, DType::F32)?
        .ok_or_else(|| {
            OmniError::Invalid("rgb8_u8_to_neg_one_gpu: rgb8_hwc_to_chw_norm_batch rejected layout".into())
        })?;
    let neg1 = x_02.sub_scalar(1.0)?;
    if dtype == DType::F32 { Ok(neg1) } else { Ok(neg1.to_dtype(dtype)?) }
}

/// Return a cached `[3, A]` (`anchor_x, anchor_y, stride`) `F32` tensor on `dev`, stored in
/// `GpuContext`'s `release_memory()`-reclaimed static cache so repeated inference calls avoid
/// rebuilding and re-uploading anchor tables.
pub(crate) fn cached_omni_anchors_tensor(
    dev: Device,
    pixel_hw: [usize; 2],
    strides: [u32; 3],
) -> Result<Tensor> {
    let _ = validated_total_anchors_for_hw(pixel_hw, strides)?;
    let [px_h, px_w] = pixel_hw;
    let build = || -> Result<Tensor> {
        let _g = no_grad();
        let anchors = make_anchors(px_h as u32, px_w as u32, &strides, 0.5);
        let a = anchors.len();
        let mut buf = Vec::with_capacity(3 * a);
        buf.extend(anchors.points.iter().map(|p| p[0]));
        buf.extend(anchors.points.iter().map(|p| p[1]));
        buf.extend_from_slice(&anchors.strides);
        let t = Tensor::from_vec(buf, [3, a])?;
        Ok(if dev.is_cpu() { t } else { t.to_device(dev)? })
    };
    let Some(ctx) = folo_gpu::context_for(dev) else {
        return build();
    };
    let key = [
        device_cache_key(dev),
        px_h as u64,
        px_w as u64,
        strides[0] as u64,
        strides[1] as u64,
        strides[2] as u64,
    ];
    let cached = ctx.cached_static_value(OMNI_ANCHORS_NS, &key, OMNI_ANCHORS_CACHE_CAP, build)?;
    Ok((*cached).clone())
}

const VISION_PLAN_HEAD_TAG: u64 = 0;
const VISION_PLAN_DETECT_CANDS_TAG: u64 = 1;
const FUTURE_PLAN_HEAD_TAG: u64 = 0;
const FUTURE_PLAN_CANDS_TAG: u64 = 1;

/// Velocity-skipping prior + optional memory/reward/done output returned by
/// [`FoloOmniModel::predict_prior_and_reward_only`].
pub(crate) struct PredictedPriorOutput {
    pub future_pyramid: FuturePyramid,
    pub memory_out: Option<Tensor>,
    pub reward: Option<Tensor>,
    pub done_logits: Option<Tensor>,
}

impl FoloOmniModel {
    /// Reason the last `vision_plans` GPU recording was declined, if any.
    pub fn vision_plan_refusal(&self) -> Option<String> {
        self.vision_plans.refusal()
    }

    /// Reason the last `future_head_plans` GPU recording was declined, if any.
    pub fn future_head_plan_refusal(&self) -> Option<String> {
        self.future_head_plans.refusal()
    }

    /// Whether this model's scale satisfies `neck_c5 == enc_c5` so a V-JEPA-aligned
    /// [`FuturePyramid`] can directly populate [`OmniPerceptionContext::scene_vec`] without
    /// re-running `OmniPerceptionEncoder + OmniNeck`.
    #[inline]
    pub(crate) fn can_reuse_future_pyramid_as_prior(&self) -> bool {
        let spec = self.config.scale.spec();
        spec.neck[2] == spec.encoder[5]
    }

    /// Build [`OmniPerceptionContext`] directly from a V-JEPA-aligned [`FuturePyramid`]
    /// (`{ f3, f4, f5 }`) and optional `prev_n3` (`[B, neck_c3, H/8, W/8]`), skipping
    /// `OmniPerceptionEncoder` and `OmniNeck` completely.
    pub(crate) fn extract_perception_context_from_future(
        &self,
        future: &FuturePyramid,
        prev_n3: Option<&Tensor>,
    ) -> Result<OmniPerceptionContext> {
        let spec = self.config.scale.spec();
        if spec.neck[2] != spec.encoder[5] {
            return Err(OmniError::Invalid(format!(
                "extract_perception_context_from_future: neck_c5 ({}) != enc_c5 ({})",
                spec.neck[2], spec.encoder[5]
            )));
        }
        let wdt = self.weight_dtype();
        let f3 = match_dtype(&future.f3, wdt)?;
        let f4 = match_dtype(&future.f4, wdt)?;
        let f5 = match_dtype(&future.f5, wdt)?;
        let (b, c3, h3, w3) = f3.dims4()?;
        let (b4, c4, _, _) = f4.dims4()?;
        let (b5, c5, _, _) = f5.dims4()?;
        if c3 != spec.neck[0] || b4 != b || c4 != spec.neck[1] || b5 != b || c5 != spec.neck[2] {
            return Err(OmniError::Invalid(format!(
                "extract_perception_context_from_future: mismatched FuturePyramid shapes (f3={:?}, f4={:?}, f5={:?}; expected neck={:?})",
                f3.dims(),
                f4.dims(),
                f5.dims(),
                spec.neck
            )));
        }
        let neck_view = OmniNeckFeatures { n3: f3.clone(), n4: f4.clone(), n5: f5.clone() };
        let [cls3, cls4, cls5] = self.detect_head.forward_cls_maps_only(&neck_view)?;
        let s3 = cls3.sigmoid()?;
        let s4 = cls4.sigmoid()?;
        let s5 = cls5.sigmoid()?;
        let delta_n3 = if self.config.context_len >= 2
            && let Some(p) = prev_n3
        {
            let p_cast = match_dtype(p, f3.dtype())?;
            if p_cast.dims() != [b, c3, h3, w3] {
                return Err(OmniError::Invalid(format!(
                    "extract_perception_context_from_future: prev_n3 shape {:?} != f3 shape [{b}, {c3}, {h3}, {w3}]",
                    p_cast.dims()
                )));
            }
            f3.sub(&p_cast)?
        } else {
            Tensor::zeros_with([b, c3, h3, w3], f3.dtype(), f3.device())?
        };
        let f5_mean = f5.mean([2, 3], false)?;
        let f5_max = spatial_max_safe(&f5, f5_mean.dtype())?;
        let scene_vec = Tensor::cat(&[f5_mean, f5_max], 1)?;
        Ok(OmniPerceptionContext { n3: f3, n4: f4, n5: f5, s3, s4, s5, delta_n3, scene_vec })
    }

    /// Precompute Vision → World [`PreparedObjectPrior`] (`spatial`, `cond`, and optional pooled
    /// object grounding) ONCE per step outside multi-step ODE / CFG loops.
    pub(crate) fn prepare_object_prior(
        &self,
        ctx: &OmniPerceptionContext,
        include_grounding: bool,
    ) -> Result<Option<PreparedObjectPrior>> {
        self.object_prior.as_ref().map(|inj| inj.prepare(ctx, include_grounding)).transpose()
    }

    /// 2×-batched CFG dynamics evaluation (`[cond; uncond]`), running `future_adapter` and
    /// [`crate::OmniRewardDoneHead`] ONLY on the leading `cond_batch` conditioned slice while
    /// sharing every UNet conv & attention GEMM across `[cond; uncond]`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn predict_velocity_omni_cfg_batched(
        &self,
        x_2b: &Tensor,
        context_2b: &Tensor,
        t_2b: &Tensor,
        tau_2b: &Tensor,
        action_2b: &Tensor,
        memory_2b: Option<&Tensor>,
        prior_spatial_2b: Option<&Tensor>,
        prior_cond_2b: Option<&Tensor>,
        grounding_cond: Option<&Tensor>,
        cond_batch: usize,
        emit_future: bool,
        compute_reward_done: bool,
        return_memory: bool,
    ) -> Result<OmniVelocityOutput> {
        let dyn_out = self.dynamics.forward_cfg_batched(
            x_2b,
            context_2b,
            t_2b,
            tau_2b,
            action_2b,
            memory_2b,
            prior_spatial_2b,
            prior_cond_2b,
            grounding_cond.map(ObjGrounding::Pooled),
            cond_batch,
            compute_reward_done,
            return_memory,
            emit_future,
        )?;
        let future_pyramid = if emit_future {
            let d3 = dyn_out.d3_cond.as_ref().expect("d3_cond when emit_future");
            let cond = dyn_out.cond_eff_cond.as_ref().expect("cond_eff_cond when emit_future");
            Some(self.future_adapter.forward(d3, cond)?)
        } else {
            None
        };
        Ok(OmniVelocityOutput {
            velocity: dyn_out.velocity_2b,
            reward: dyn_out.reward,
            done_logits: dyn_out.done_logits,
            memory_out: dyn_out.memory_out,
            future_pyramid,
        })
    }

    /// Internal velocity evaluation consuming precomputed [`PreparedObjectPrior`] and allowing
    /// intermediate/CFG-unconditional ODE passes to skip [`OmniRewardDoneHead`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn predict_velocity_omni_prepared(
        &self,
        x_t: &Tensor,
        context: &Tensor,
        t: &Tensor,
        tau: &Tensor,
        action: &Tensor,
        memory: Option<&Tensor>,
        prepared_prior: Option<&PreparedObjectPrior>,
        emit_future: bool,
        compute_reward_done: bool,
    ) -> Result<OmniVelocityOutput> {
        let (prior_spatial, prior_cond, obj_grounding) = match prepared_prior {
            Some(p) => (Some(&p.spatial), Some(&p.cond), p.grounding.as_ref().map(ObjGrounding::Pooled)),
            None => (None, None, None),
        };
        let dyn_out = self.dynamics.forward_inner(
            x_t,
            context,
            t,
            tau,
            action,
            memory,
            prior_spatial,
            prior_cond,
            obj_grounding,
            compute_reward_done,
        )?;
        let future_pyramid = if emit_future {
            Some(self.future_adapter.forward(&dyn_out.d3, &dyn_out.cond_eff)?)
        } else {
            None
        };
        Ok(OmniVelocityOutput {
            velocity: dyn_out.velocity,
            reward: dyn_out.reward,
            done_logits: dyn_out.done_logits,
            memory_out: dyn_out.memory_out,
            future_pyramid,
        })
    }

    /// Decoder-skipping dynamics evaluation returning `(Option<FuturePyramid>, Option<memory_out>)`
    /// without running the UNet upsampling decoder, `out_conv`, or `OmniRewardDoneHead`.
    /// When `emit_future == false`, also skips `prior_spatial`, bottleneck self-attention
    /// (`mid_attn`), and `mid_res2` cleanly (bit-identical `memory_out`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn predict_future_and_memory_only(
        &self,
        x_t: &Tensor,
        context: &Tensor,
        t: &Tensor,
        tau: &Tensor,
        action: &Tensor,
        memory: Option<&Tensor>,
        prepared_prior: Option<&PreparedObjectPrior>,
        emit_future: bool,
    ) -> Result<(Option<FuturePyramid>, Option<Tensor>)> {
        if !emit_future {
            let prior_cond = prepared_prior.map(|p| &p.cond);
            let memory_out =
                self.dynamics.forward_memory_only(x_t, context, t, tau, action, memory, prior_cond)?;
            return Ok((None, memory_out));
        }
        let (prior_spatial, prior_cond) = match prepared_prior {
            Some(p) => (Some(&p.spatial), Some(&p.cond)),
            None => (None, None),
        };
        let (d3, cond_eff, memory_out) = self.dynamics.forward_bottleneck_with_memory(
            x_t,
            context,
            t,
            tau,
            action,
            memory,
            prior_spatial,
            prior_cond,
        )?;
        let fp = self.future_adapter.forward(&d3, &cond_eff)?;
        Ok((Some(fp), memory_out))
    }

    /// Velocity-skipping dynamics evaluation returning [`PredictedPriorOutput`]
    /// for 1-step Euler/Heun non-CFG prior prediction (`TemporalDetectEngine::compute_next_prior`).
    ///
    /// When `compute_reward_done == false`, takes the decoder-skipping `forward_bottleneck_with_memory`
    /// fast path, skipping all 4 UNet upsampling levels and [`crate::OmniRewardDoneHead`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn predict_prior_and_reward_only(
        &self,
        x_t: &Tensor,
        context: &Tensor,
        t: &Tensor,
        tau: &Tensor,
        action: &Tensor,
        memory: Option<&Tensor>,
        prepared_prior: Option<&PreparedObjectPrior>,
        compute_reward_done: bool,
    ) -> Result<PredictedPriorOutput> {
        let (prior_spatial, prior_cond, obj_grounding) = match prepared_prior {
            Some(p) => (
                Some(&p.spatial),
                Some(&p.cond),
                compute_reward_done.then(|| p.grounding.as_ref().map(ObjGrounding::Pooled)).flatten(),
            ),
            None => (None, None, None),
        };
        let out = self.dynamics.forward_prior_and_reward(
            x_t,
            context,
            t,
            tau,
            action,
            memory,
            prior_spatial,
            prior_cond,
            obj_grounding,
            compute_reward_done,
        )?;
        let future_pyramid = self.future_adapter.forward(&out.d3, &out.cond_eff)?;
        Ok(PredictedPriorOutput {
            future_pyramid,
            memory_out: out.memory_out,
            reward: out.reward,
            done_logits: out.done_logits,
        })
    }

    pub(crate) fn forward_vision_eval_u8_planned(
        &self,
        u8_img: &Tensor,
        pixel_hw: [usize; 2],
    ) -> Result<HeadOutputV2> {
        let [px_h, px_w] = pixel_hw;
        let strides = self.detect_head.strides;
        let _ = validated_total_anchors_for_hw(pixel_hw, strides)?;
        let eval_o2o = self.detect_head.head_mode() == HeadMode::O2o && self.detect_head.o2o_cls.is_some();
        let has_iou_head = self.detect_head.has_iou_head;
        let reg_max = self.detect_head.reg_max;
        let num_classes = self.detect_head.num_classes;
        let weight_dt = self.weight_dtype();
        let dev = u8_img.device();
        let dt_tag = match weight_dt {
            DType::F16 => 1u64,
            _ => 0u64,
        };
        let (s01, s2) = pack_strides_key(strides);
        let plan_key = [
            VISION_PLAN_HEAD_TAG,
            eval_o2o as u64,
            has_iou_head as u64,
            dt_tag,
            px_h as u64,
            px_w as u64,
            s01,
            s2,
        ];
        let list_ext = |f: &mut dyn FnMut(&Tensor)| {
            each_module_tensor(&self.encoder, f);
            each_module_tensor(&self.neck, f);
            each_module_tensor(&self.detect_head, f);
        };
        let mut outs = self.vision_plans.run_many::<OmniError>(&plan_key, &[u8_img], &list_ext, |ins| {
            let x = rgb8_u8_to_neg_one_gpu(ins[0], dev, weight_dt)?;
            let pyr = self.encoder.forward_neck_inputs_opt(&x, false)?;
            let neck = self.neck.forward_from_inputs(&pyr)?;
            drop(pyr);
            let (head, _) = self.detect_head.forward_with_cls_maps_mode(&neck, pixel_hw, true)?;
            let mut tensors = Vec::with_capacity(if has_iou_head { 3 } else { 2 });
            tensors.push(head.box_raw);
            tensors.push(head.cls_raw);
            if let Some(iou) = head.iou_raw {
                tensors.push(iou);
            }
            Ok(tensors)
        })?;
        let iou_raw = if has_iou_head { outs.pop() } else { None };
        let (Some(cls_raw), Some(box_raw)) = (outs.pop(), outs.pop()) else {
            return Err(OmniError::Invalid(
                "FoloOmniModel::forward_vision_eval_u8_planned: missing outputs".into(),
            ));
        };
        Ok(HeadOutputV2 {
            box_raw,
            cls_raw,
            iou_raw,
            mode: if eval_o2o { HeadMode::O2o } else { HeadMode::O2m },
            o2o: None,
            anchors: make_anchors(px_h as u32, px_w as u32, &strides, 0.5),
            reg_max,
            num_classes,
        })
    }

    pub(crate) fn detect_image_gpu_planned(
        &self,
        u8_img: &Tensor,
        pixel_hw: [usize; 2],
        nms: &NmsConfig,
        iou_alpha: f32,
    ) -> Result<Option<Vec<Detection>>> {
        let dev = u8_img.device();
        if !can_use_gpu_candidate_decode(dev, nms, iou_alpha) {
            return Ok(None);
        }
        let [px_h, px_w] = pixel_hw;
        let strides = self.detect_head.strides;
        let num_anchors = validated_total_anchors_for_hw(pixel_hw, strides)?;
        let eval_o2o = self.detect_head.head_mode() == HeadMode::O2o && self.detect_head.o2o_cls.is_some();
        let mode = if eval_o2o { HeadMode::O2o } else { HeadMode::O2m };
        let use_iou = self.detect_head.has_iou_head && iou_alpha > 0.0;
        let pre_conf = if use_iou { iou_pre_conf(nms.conf, iou_alpha) } else { nms.conf };
        let reg_max = self.detect_head.reg_max;
        let num_classes = self.detect_head.num_classes;
        let keep_cls = use_iou && num_classes > 1;
        let weight_dt = self.weight_dtype();
        let dt_tag = match weight_dt {
            DType::F16 => 1u64,
            _ => 0u64,
        };
        let anchors_t = cached_omni_anchors_tensor(dev, pixel_hw, strides)?;
        let (s01, s2) = pack_strides_key(strides);
        let plan_key = [
            VISION_PLAN_DETECT_CANDS_TAG,
            eval_o2o as u64,
            use_iou as u64,
            dt_tag,
            px_h as u64,
            px_w as u64,
            pre_conf.to_bits() as u64,
            s01,
            s2,
            num_classes as u64,
        ];
        let list_ext = |f: &mut dyn FnMut(&Tensor)| {
            each_module_tensor(&self.encoder, f);
            each_module_tensor(&self.neck, f);
            each_module_tensor(&self.detect_head, f);
            f(&anchors_t);
        };
        let mut outs = self.vision_plans.run_many::<OmniError>(&plan_key, &[u8_img], &list_ext, |ins| {
            let x = rgb8_u8_to_neg_one_gpu(ins[0], dev, weight_dt)?;
            let pyr = self.encoder.forward_neck_inputs_opt(&x, false)?;
            let neck = self.neck.forward_from_inputs(&pyr)?;
            drop(pyr);
            let (head, _) = self.detect_head.forward_with_cls_maps_mode(&neck, pixel_hw, true)?;
            let Some(gpu_out) = gpu_detect_candidates_in_plan(
                &head.box_raw,
                &head.cls_raw,
                head.iou_raw.as_ref(),
                &anchors_t,
                reg_max,
                num_classes,
                pre_conf,
                use_iou,
            )?
            else {
                return Ok(Vec::new());
            };
            let mut tensors = Vec::with_capacity(3);
            tensors.push(gpu_out.cands);
            if let Some(iou) = gpu_out.iou_packed {
                tensors.push(iou);
            }
            if let Some(cls) = gpu_out.cls_raw {
                tensors.push(cls);
            }
            Ok(tensors)
        })?;
        if outs.is_empty() {
            return Ok(None);
        }
        let cls_raw = if keep_cls { outs.pop() } else { None };
        let iou_packed = if use_iou { outs.pop() } else { None };
        let cands = outs.pop().ok_or_else(|| {
            OmniError::Invalid("FoloOmniModel::detect_image_gpu_planned: missing candidate buffer".into())
        })?;
        let mut batch = finish_gpu_candidate_tensors(
            &cands,
            iou_packed.as_ref(),
            cls_raw.as_ref(),
            num_anchors,
            mode,
            nms,
            iou_alpha,
        )?;
        Ok(Some(batch.pop().unwrap_or_default()))
    }

    /// Decode a batched or single [`FuturePyramid`] into detections using cached GPU
    /// [`ForwardPlans`] (`future_head_plans`, or caller-supplied `plans`) + in-plan
    /// `Tensor::detect_candidates` sparse decode when eligible, falling back cleanly to
    /// `decode_future_head_eval` + `HeadOutputV2::detections` otherwise.
    pub(crate) fn decode_future_detections_planned(
        &self,
        future: &FuturePyramid,
        input_hw: [usize; 2],
        nms: &NmsConfig,
        iou_alpha: f32,
        plans_override: Option<&ForwardPlans>,
    ) -> Result<Vec<Vec<Detection>>> {
        let dev = future.f3.device();
        if dev.is_cpu() {
            let head = self.decode_future_head_eval(future, input_hw)?;
            return Ok(head.detections(nms, iou_alpha)?);
        }
        let strides = self.detect_head.strides;
        let num_anchors = validated_total_anchors_for_hw(input_hw, strides)?;
        let plans = plans_override.unwrap_or(&self.future_head_plans);
        let [px_h, px_w] = input_hw;
        let eval_o2o = self.detect_head.head_mode() == HeadMode::O2o && self.detect_head.o2o_cls.is_some();
        let mode = if eval_o2o { HeadMode::O2o } else { HeadMode::O2m };
        let has_iou_head = self.detect_head.has_iou_head;
        let reg_max = self.detect_head.reg_max;
        let num_classes = self.detect_head.num_classes;
        let dt_tag = match future.f3.dtype() {
            DType::F16 => 1u64,
            _ => 0u64,
        };
        let (s01, s2) = pack_strides_key(strides);
        let inputs = [&future.f3, &future.f4, &future.f5];

        if can_use_gpu_candidate_decode(dev, nms, iou_alpha) {
            let use_iou = has_iou_head && iou_alpha > 0.0;
            let keep_cls = use_iou && num_classes > 1;
            let pre_conf = if use_iou { iou_pre_conf(nms.conf, iou_alpha) } else { nms.conf };
            let anchors_t = cached_omni_anchors_tensor(dev, input_hw, strides)?;
            let plan_key = [
                FUTURE_PLAN_CANDS_TAG,
                eval_o2o as u64,
                use_iou as u64,
                dt_tag,
                px_h as u64,
                px_w as u64,
                pre_conf.to_bits() as u64,
                s01,
                s2,
                num_classes as u64,
            ];
            let list_ext = |f: &mut dyn FnMut(&Tensor)| {
                each_module_tensor(&self.detect_head, f);
                f(&anchors_t);
            };
            let mut outs = plans.run_many::<OmniError>(&plan_key, &inputs, &list_ext, |ins| {
                let fp = FuturePyramid { f3: ins[0].clone(), f4: ins[1].clone(), f5: ins[2].clone() };
                let (head, _) =
                    self.detect_head.forward_with_cls_maps_mode(&fp.as_neck_features(), input_hw, true)?;
                let Some(gpu_out) = gpu_detect_candidates_in_plan(
                    &head.box_raw,
                    &head.cls_raw,
                    head.iou_raw.as_ref(),
                    &anchors_t,
                    reg_max,
                    num_classes,
                    pre_conf,
                    use_iou,
                )?
                else {
                    return Ok(Vec::new());
                };
                let mut tensors = Vec::with_capacity(3);
                tensors.push(gpu_out.cands);
                if let Some(iou) = gpu_out.iou_packed {
                    tensors.push(iou);
                }
                if let Some(cls) = gpu_out.cls_raw {
                    tensors.push(cls);
                }
                Ok(tensors)
            })?;
            if !outs.is_empty() {
                let cls_raw = if keep_cls { outs.pop() } else { None };
                let iou_packed = if use_iou { outs.pop() } else { None };
                let cands = outs.pop().ok_or_else(|| {
                    OmniError::Invalid("decode_future_detections_planned: missing candidate buffer".into())
                })?;
                return finish_gpu_candidate_tensors(
                    &cands,
                    iou_packed.as_ref(),
                    cls_raw.as_ref(),
                    num_anchors,
                    mode,
                    nms,
                    iou_alpha,
                );
            }
        }

        // Fallback for multi_label / DFL / conf == 0 / iou_alpha == 1.0: still cache the head in `plans`.
        let plan_key = [
            FUTURE_PLAN_HEAD_TAG,
            eval_o2o as u64,
            has_iou_head as u64,
            dt_tag,
            px_h as u64,
            px_w as u64,
            s01,
            s2,
        ];
        let list_ext = |f: &mut dyn FnMut(&Tensor)| {
            each_module_tensor(&self.detect_head, f);
        };
        let mut outs = plans.run_many::<OmniError>(&plan_key, &inputs, &list_ext, |ins| {
            let fp = FuturePyramid { f3: ins[0].clone(), f4: ins[1].clone(), f5: ins[2].clone() };
            let (head, _) =
                self.detect_head.forward_with_cls_maps_mode(&fp.as_neck_features(), input_hw, true)?;
            let mut tensors = Vec::with_capacity(if has_iou_head { 3 } else { 2 });
            tensors.push(head.box_raw);
            tensors.push(head.cls_raw);
            if let Some(iou) = head.iou_raw {
                tensors.push(iou);
            }
            Ok(tensors)
        })?;
        let iou_raw = if has_iou_head { outs.pop() } else { None };
        let (Some(cls_raw), Some(box_raw)) = (outs.pop(), outs.pop()) else {
            return Err(OmniError::Invalid("decode_future_detections_planned: missing head outputs".into()));
        };
        let head = HeadOutputV2 {
            box_raw,
            cls_raw,
            iou_raw,
            mode,
            o2o: None,
            anchors: make_anchors(px_h as u32, px_w as u32, &strides, 0.5),
            reg_max,
            num_classes,
        };
        Ok(head.detections(nms, iou_alpha)?)
    }
}
