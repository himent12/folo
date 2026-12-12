//! Fast GPU inference utilities for `FoloOmniModel`:
//! - Direct packed `u8` RGB upload + GPU `[-1, 1]` conversion.
//! - Cached `[3, A]` device anchor tables reclaimed by `GpuContext::release_memory()`.
//! - In-plan GPU candidate-first decoding (`Tensor::detect_candidates_with_iou`) and planned head eval.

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
    finish_gpu_candidate_tensors, gpu_detect_candidates_in_plan, host_tensor_to_f32_vec,
};

const OMNI_ANCHORS_NS: u8 = 11;
const OMNI_ANCHORS_CACHE_CAP: usize = 16;
const PLAN_HEAD_TAG: u64 = 0;
const PLAN_CANDS_TAG: u64 = 1;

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

#[inline]
fn head_plan_key(
    eval_o2o: bool,
    has_iou: bool,
    dtype: DType,
    pixel_hw: [usize; 2],
    strides: [u32; 3],
) -> [u64; 8] {
    let (s01, s2) = pack_strides_key(strides);
    [
        PLAN_HEAD_TAG,
        u64::from(eval_o2o),
        u64::from(has_iou),
        u64::from(dtype == DType::F16),
        pixel_hw[0] as u64,
        pixel_hw[1] as u64,
        s01,
        s2,
    ]
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn cands_plan_key(
    eval_o2o: bool,
    use_iou: bool,
    dtype: DType,
    pixel_hw: [usize; 2],
    floor: f32,
    eff_iou_alpha: f32,
    strides: [u32; 3],
    num_classes: usize,
) -> [u64; 10] {
    let (s01, s2) = pack_strides_key(strides);
    [
        PLAN_CANDS_TAG,
        u64::from(eval_o2o),
        u64::from(use_iou),
        u64::from(dtype == DType::F16),
        pixel_hw[0] as u64,
        pixel_hw[1] as u64,
        (floor.to_bits() as u64) | ((eff_iou_alpha.to_bits() as u64) << 32),
        s01,
        s2,
        num_classes as u64,
    ]
}

fn pack_head_tensors(head: HeadOutputV2) -> Vec<Tensor> {
    let mut out = Vec::with_capacity(if head.iou_raw.is_some() { 3 } else { 2 });
    out.push(head.box_raw);
    out.push(head.cls_raw);
    if let Some(iou) = head.iou_raw {
        out.push(iou);
    }
    out
}

/// Validate `pixel_hw` and `strides` (`> 0`, divides `H` & `W`, checked anchor count arithmetic).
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
        let (h, w) = ((ih_u32 / s) as usize, (iw_u32 / s) as usize);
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

/// Upload an interleaved RGB `u8` [`Image`] directly to `device` as a dense `[H, W, 3]` `U8` tensor.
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
                dst.slice(expected..padded).copy_from_slice(&[0u8; 4][..padded - expected]);
            }
        })
        .map_err(folo_core::Error::from)?;
    let raw = folo_gpu::tensor_from_buffer(device, DType::U8, [padded], buf)?;
    let trimmed = if padded == expected { raw } else { raw.narrow(0, 0, expected)? };
    Ok(Some(trimmed.reshape([h, w, 3])?))
}

/// Convert a device-resident `[H, W, 3]` `U8` RGB tensor into `[1, 3, H, W]` `[-1.0, 1.0]`.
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

/// Return a cached `[3, A]` (`anchor_x, anchor_y, stride`) `F32` tensor on `dev`.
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
    Ok((*ctx.cached_static_value(OMNI_ANCHORS_NS, &key, OMNI_ANCHORS_CACHE_CAP, build)?).clone())
}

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

    #[inline]
    pub(crate) fn can_reuse_future_pyramid_as_prior(&self) -> bool {
        let spec = self.config.scale.spec();
        spec.neck[2] == spec.encoder[5]
    }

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
        let (f3, f4, f5) =
            (match_dtype(&future.f3, wdt)?, match_dtype(&future.f4, wdt)?, match_dtype(&future.f5, wdt)?);
        let (b, c3, h3, w3) = f3.dims4()?;
        let ((b4, c4, _, _), (b5, c5, _, _)) = (f4.dims4()?, f5.dims4()?);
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
        let scene_vec = Tensor::cat(&[f5_mean.clone(), spatial_max_safe(&f5, f5_mean.dtype())?], 1)?;
        Ok(OmniPerceptionContext {
            n3: f3,
            n4: f4,
            n5: f5,
            s3: cls3.sigmoid()?,
            s4: cls4.sigmoid()?,
            s5: cls5.sigmoid()?,
            delta_n3,
            scene_vec,
        })
    }

    pub(crate) fn prepare_object_prior(
        &self,
        ctx: &OmniPerceptionContext,
        include_grounding: bool,
    ) -> Result<Option<PreparedObjectPrior>> {
        self.object_prior.as_ref().map(|inj| inj.prepare(ctx, include_grounding)).transpose()
    }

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
        let future_pyramid = emit_future
            .then(|| {
                self.future_adapter.forward(
                    dyn_out.d3_cond.as_ref().expect("d3_cond"),
                    dyn_out.cond_eff_cond.as_ref().expect("cond_eff_cond"),
                )
            })
            .transpose()?;
        Ok(OmniVelocityOutput {
            velocity: dyn_out.velocity_2b,
            reward: dyn_out.reward,
            done_logits: dyn_out.done_logits,
            memory_out: dyn_out.memory_out,
            future_pyramid,
        })
    }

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
        let future_pyramid =
            emit_future.then(|| self.future_adapter.forward(&dyn_out.d3, &dyn_out.cond_eff)).transpose()?;
        Ok(OmniVelocityOutput {
            velocity: dyn_out.velocity,
            reward: dyn_out.reward,
            done_logits: dyn_out.done_logits,
            memory_out: dyn_out.memory_out,
            future_pyramid,
        })
    }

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
            let mem = self.dynamics.forward_memory_only(
                x_t,
                context,
                t,
                tau,
                action,
                memory,
                prepared_prior.map(|p| &p.cond),
            )?;
            return Ok((None, mem));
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
        Ok((Some(self.future_adapter.forward(&d3, &cond_eff)?), memory_out))
    }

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
                compute_reward_done.then_some(p.grounding.as_ref().map(ObjGrounding::Pooled)).flatten(),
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
        Ok(PredictedPriorOutput {
            future_pyramid: self.future_adapter.forward(&out.d3, &out.cond_eff)?,
            memory_out: out.memory_out,
            reward: out.reward,
            done_logits: out.done_logits,
        })
    }

    fn unpack_head_output(
        &self,
        mut outs: Vec<Tensor>,
        pixel_hw: [usize; 2],
        caller: &str,
    ) -> Result<HeadOutputV2> {
        let iou_raw = if self.detect_head.has_iou_head { outs.pop() } else { None };
        let (Some(cls_raw), Some(box_raw)) = (outs.pop(), outs.pop()) else {
            return Err(OmniError::Invalid(format!("{caller}: missing head outputs")));
        };
        Ok(HeadOutputV2 {
            box_raw,
            cls_raw,
            iou_raw,
            mode: self.detect_head.head_mode(),
            o2o: None,
            anchors: make_anchors(pixel_hw[0] as u32, pixel_hw[1] as u32, &self.detect_head.strides, 0.5),
            reg_max: self.detect_head.reg_max,
            num_classes: self.detect_head.num_classes,
        })
    }

    fn forward_u8_head_eval(
        &self,
        u8_img: &Tensor,
        dev: Device,
        pixel_hw: [usize; 2],
    ) -> Result<HeadOutputV2> {
        let x = rgb8_u8_to_neg_one_gpu(u8_img, dev, self.weight_dtype())?;
        let pyr = self.encoder.forward_neck_inputs_opt(&x, false)?;
        let neck = self.neck.forward_from_inputs(&pyr)?;
        drop(pyr);
        Ok(self.detect_head.forward_with_cls_maps_mode(&neck, pixel_hw, true)?.0)
    }

    pub(crate) fn forward_vision_eval_u8_planned(
        &self,
        u8_img: &Tensor,
        pixel_hw: [usize; 2],
    ) -> Result<HeadOutputV2> {
        let strides = self.detect_head.strides;
        let _ = validated_total_anchors_for_hw(pixel_hw, strides)?;
        let mode = self.detect_head.head_mode();
        let has_iou = self.detect_head.has_iou_head;
        let dev = u8_img.device();
        let plan_key = head_plan_key(mode == HeadMode::O2o, has_iou, self.weight_dtype(), pixel_hw, strides);
        let list_ext = |f: &mut dyn FnMut(&Tensor)| {
            each_module_tensor(&self.encoder, f);
            each_module_tensor(&self.neck, f);
            each_module_tensor(&self.detect_head, f);
        };
        let outs = self.vision_plans.run_many::<OmniError>(&plan_key, &[u8_img], &list_ext, |ins| {
            Ok(pack_head_tensors(self.forward_u8_head_eval(ins[0], dev, pixel_hw)?))
        })?;
        self.unpack_head_output(outs, pixel_hw, "FoloOmniModel::forward_vision_eval_u8_planned")
    }

    pub(crate) fn detect_image_gpu_planned(
        &self,
        u8_img: &Tensor,
        pixel_hw: [usize; 2],
        nms: &NmsConfig,
        iou_alpha: f32,
    ) -> Result<Option<Vec<Detection>>> {
        let dev = u8_img.device();
        if !can_use_gpu_candidate_decode(dev, nms, iou_alpha, &self.detect_head) {
            return Ok(None);
        }
        let strides = self.detect_head.strides;
        let num_anchors = validated_total_anchors_for_hw(pixel_hw, strides)?;
        let mode = self.detect_head.head_mode();
        let use_iou = self.detect_head.has_iou_head && iou_alpha > 0.0;
        let eff_iou_alpha = if use_iou { iou_alpha } else { 0.0 };
        let anchors_t = cached_omni_anchors_tensor(dev, pixel_hw, strides)?;
        let floor = nms.candidate_conf_for(mode);
        let plan_key = cands_plan_key(
            mode == HeadMode::O2o,
            use_iou,
            self.weight_dtype(),
            pixel_hw,
            floor,
            eff_iou_alpha,
            strides,
            self.detect_head.num_classes,
        );
        let list_ext = |f: &mut dyn FnMut(&Tensor)| {
            each_module_tensor(&self.encoder, f);
            each_module_tensor(&self.neck, f);
            each_module_tensor(&self.detect_head, f);
            f(&anchors_t);
        };
        let mut outs = self.vision_plans.run_many::<OmniError>(&plan_key, &[u8_img], &list_ext, |ins| {
            let head = self.forward_u8_head_eval(ins[0], dev, pixel_hw)?;
            let Some(cands) = gpu_detect_candidates_in_plan(
                &head.box_raw,
                &head.cls_raw,
                head.iou_raw.as_ref(),
                &anchors_t,
                self.detect_head.reg_max,
                self.detect_head.num_classes,
                floor,
                eff_iou_alpha,
            )?
            else {
                return Ok(Vec::new());
            };
            Ok(vec![cands])
        })?;
        let Some(cands) = outs.pop() else {
            return Ok(None);
        };
        Ok(Some(finish_gpu_candidate_tensors(&cands, num_anchors, mode, nms)?.pop().unwrap_or_default()))
    }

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
            return Ok(self.decode_future_head_eval(future, input_hw)?.detections(nms, iou_alpha)?);
        }
        let strides = self.detect_head.strides;
        let num_anchors = validated_total_anchors_for_hw(input_hw, strides)?;
        let plans = plans_override.unwrap_or(&self.future_head_plans);
        let mode = self.detect_head.head_mode();
        let has_iou = self.detect_head.has_iou_head;
        let inputs = [&future.f3, &future.f4, &future.f5];
        let run_future_head = |ins: &[&Tensor]| -> Result<HeadOutputV2> {
            let fp = FuturePyramid { f3: ins[0].clone(), f4: ins[1].clone(), f5: ins[2].clone() };
            Ok(self.detect_head.forward_with_cls_maps_mode(&fp.as_neck_features(), input_hw, true)?.0)
        };

        if can_use_gpu_candidate_decode(dev, nms, iou_alpha, &self.detect_head) {
            let use_iou = has_iou && iou_alpha > 0.0;
            let eff_iou_alpha = if use_iou { iou_alpha } else { 0.0 };
            let anchors_t = cached_omni_anchors_tensor(dev, input_hw, strides)?;
            let floor = nms.candidate_conf_for(mode);
            let plan_key = cands_plan_key(
                mode == HeadMode::O2o,
                use_iou,
                future.f3.dtype(),
                input_hw,
                floor,
                eff_iou_alpha,
                strides,
                self.detect_head.num_classes,
            );
            let list_ext = |f: &mut dyn FnMut(&Tensor)| {
                each_module_tensor(&self.detect_head, f);
                f(&anchors_t);
            };
            let mut outs = plans.run_many::<OmniError>(&plan_key, &inputs, &list_ext, |ins| {
                let head = run_future_head(ins)?;
                let Some(cands) = gpu_detect_candidates_in_plan(
                    &head.box_raw,
                    &head.cls_raw,
                    head.iou_raw.as_ref(),
                    &anchors_t,
                    self.detect_head.reg_max,
                    self.detect_head.num_classes,
                    floor,
                    eff_iou_alpha,
                )?
                else {
                    return Ok(Vec::new());
                };
                Ok(vec![cands])
            })?;
            if let Some(cands) = outs.pop() {
                return finish_gpu_candidate_tensors(&cands, num_anchors, mode, nms);
            }
        }

        let plan_key = head_plan_key(mode == HeadMode::O2o, has_iou, future.f3.dtype(), input_hw, strides);
        let list_ext = |f: &mut dyn FnMut(&Tensor)| each_module_tensor(&self.detect_head, f);
        let outs = plans.run_many::<OmniError>(&plan_key, &inputs, &list_ext, |ins| {
            Ok(pack_head_tensors(run_future_head(ins)?))
        })?;
        let head = self.unpack_head_output(outs, input_hw, "decode_future_detections_planned")?;
        Ok(head.detections(nms, iou_alpha)?)
    }
}
