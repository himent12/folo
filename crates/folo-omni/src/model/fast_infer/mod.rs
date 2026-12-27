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

use crate::error::{OmniError, Result, ensure_omni};
use crate::model::dynamics::{DynamicsInput, EncoderMidOutput, ObjGrounding, TrunkPath};
use crate::model::ops::{match_dtype, spatial_max_safe};
use crate::model::{
    FoloOmniModel, FuturePyramid, OmniDetectHead, OmniNeckFeatures, OmniPerceptionContext, OmniVelocityOpts,
    OmniVelocityOutput, PreparedObjectPrior, each_module_tensor,
};

pub(crate) use candidates::{
    can_use_gpu_candidate_decode, candidate_tail_slice, checked_candidate_count, decode_cands_with_tail,
    finish_gpu_candidate_tensors, gpu_detect_candidates_in_plan, host_tensor_to_f32_vec,
    slice_candidate_prefix,
};

const OMNI_ANCHORS_NS: u8 = 11;
const OMNI_ANCHORS_CACHE_CAP: usize = 16;
const PLAN_HEAD_TAG: u64 = 0;
const PLAN_CANDS_TAG: u64 = 1;

#[inline]
pub(crate) fn device_cache_key(dev: Device) -> u64 {
    match dev {
        Device::Cpu => 0,
        Device::Gpu(id) => (id as u64) + 1,
    }
}

#[inline]
pub(crate) fn pack_strides_key(strides: &[u32]) -> (u64, u64) {
    debug_assert!((1..=4).contains(&strides.len()));
    let s = |i: usize| strides.get(i).copied().unwrap_or(0) as u64;
    (s(0) | (s(1) << 32), s(2) | (s(3) << 32))
}

#[inline]
fn plan_mode_flags(eval_o2o: bool, strides_len: usize) -> u64 {
    u64::from(eval_o2o)
        | (u64::from(crate::model::fused_omni_ops_enabled()) << 1)
        | ((strides_len as u64) << 2)
}

#[inline]
fn head_plan_key(
    eval_o2o: bool,
    has_iou: bool,
    dtype: DType,
    pixel_hw: [usize; 2],
    strides: &[u32],
) -> [u64; 8] {
    let (s01, s23) = pack_strides_key(strides);
    [
        PLAN_HEAD_TAG,
        plan_mode_flags(eval_o2o, strides.len()),
        u64::from(has_iou),
        u64::from(dtype == DType::F16),
        pixel_hw[0] as u64,
        pixel_hw[1] as u64,
        s01,
        s23,
    ]
}

#[inline]
fn cands_plan_key(spec: &GpuDetectSpec, dtype: DType, pixel_hw: [usize; 2]) -> [u64; 10] {
    [
        PLAN_CANDS_TAG,
        plan_mode_flags(spec.eval_o2o, spec.strides.len()),
        u64::from(spec.use_iou),
        u64::from(dtype == DType::F16),
        pixel_hw[0] as u64,
        pixel_hw[1] as u64,
        (spec.floor.to_bits() as u64) | ((spec.eff_iou_alpha.to_bits() as u64) << 32),
        spec.strides_key.0,
        spec.strides_key.1,
        spec.num_classes as u64,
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

/// Validate `pixel_hw` and `strides` (`1..=4` levels, each `> 0`, divides `H` & `W`, checked anchor count arithmetic).
pub(crate) fn validated_total_anchors_for_hw(pixel_hw: [usize; 2], strides: &[u32]) -> Result<usize> {
    ensure_omni!(
        (1..=4).contains(&strides.len()),
        "OmniDetectHead: expected 1..=4 detection strides, got {}",
        strides.len()
    );
    let [px_h, px_w] = pixel_hw;
    ensure_omni!(
        px_h > 0 && px_w > 0,
        "OmniDetectHead: pixel_hw must be positive in both dimensions, got {pixel_hw:?}"
    );
    let ih_u32 = u32::try_from(px_h)
        .map_err(|_| OmniError::Invalid(format!("OmniDetectHead: height {px_h} exceeds u32::MAX")))?;
    let iw_u32 = u32::try_from(px_w)
        .map_err(|_| OmniError::Invalid(format!("OmniDetectHead: width {px_w} exceeds u32::MAX")))?;
    let mut total: usize = 0;
    for (i, &s) in strides.iter().enumerate() {
        ensure_omni!(s > 0, "OmniDetectHead: level {i} has zero stride");
        ensure_omni!(
            ih_u32.is_multiple_of(s) && iw_u32.is_multiple_of(s),
            "OmniDetectHead: pixel_hw {pixel_hw:?} is not divisible by level {i} stride {s}"
        );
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

pub(crate) struct GpuDetectSpec {
    pub strides: Vec<u32>,
    pub reg_max: usize,
    pub num_classes: usize,
    pub num_anchors: usize,
    pub eval_o2o: bool,
    pub head_mode: HeadMode,
    pub use_iou: bool,
    pub eff_iou_alpha: f32,
    pub floor: f32,
    pub anchors: Tensor,
    pub strides_key: (u64, u64),
}

impl GpuDetectSpec {
    pub(crate) fn prepare(
        head: &OmniDetectHead,
        device: Device,
        pixel_hw: [usize; 2],
        strides: Vec<u32>,
        nms: &NmsConfig,
        iou_alpha: f32,
    ) -> Result<Self> {
        let num_anchors = validated_total_anchors_for_hw(pixel_hw, &strides)?;
        let eval_o2o = head.head_mode() == HeadMode::O2o;
        let head_mode = if eval_o2o { HeadMode::O2o } else { HeadMode::O2m };
        let use_iou = head.has_iou_head && iou_alpha > 0.0;
        let eff_iou_alpha = if use_iou { iou_alpha } else { 0.0 };
        let floor = nms.candidate_conf_for(head_mode);
        let anchors = cached_omni_anchors_tensor(device, pixel_hw, &strides)?;
        let strides_key = pack_strides_key(&strides);
        Ok(Self {
            strides,
            reg_max: head.reg_max,
            num_classes: head.num_classes,
            num_anchors,
            eval_o2o,
            head_mode,
            use_iou,
            eff_iou_alpha,
            floor,
            anchors,
            strides_key,
        })
    }

    #[inline]
    pub(crate) fn conf_alpha_bits(&self) -> u64 {
        (self.floor.to_bits() as u64)
            | ((crate::engine::helpers::canonical_f32_bits(self.eff_iou_alpha) as u64) << 32)
    }

    pub(crate) fn extract_candidates(&self, head: &HeadOutputV2) -> Result<Option<Tensor>> {
        gpu_detect_candidates_in_plan(
            &head.box_raw,
            &head.cls_raw,
            head.iou_raw.as_ref(),
            &self.anchors,
            self.reg_max,
            self.num_classes,
            self.floor,
            self.eff_iou_alpha,
        )
    }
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
    ensure_omni!(
        img.data.len() == expected,
        "image buffer length {} does not match {w}x{h}x3",
        img.data.len()
    );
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

/// Convert a device-resident `[H, W, 3]` `U8` RGB tensor into `[1, 3, H, W]` `[-1.0, 1.0]`
/// in a single fused GPU dispatch (`2 / 255 * u8 - 1.0`, directly writing `dtype` when supported).
pub(crate) fn rgb8_u8_to_neg_one_gpu(u8_img: &Tensor, device: Device, dtype: DType) -> Result<Tensor> {
    let (h, w, c) = u8_img.dims3().map_err(|_| {
        OmniError::Invalid(format!("rgb8_u8_to_neg_one_gpu: expected [H, W, 3], got {:?}", u8_img.dims()))
    })?;
    ensure_omni!(c == 3, "rgb8_u8_to_neg_one_gpu: expected 3 channels, got {c}");
    let ctx = folo_gpu::context_for(device).ok_or_else(|| {
        OmniError::Invalid(format!("rgb8_u8_to_neg_one_gpu: missing GpuContext for {device:?}"))
    })?;
    if let Some(out) =
        folo_gpu::rgb8_hwc_to_chw_affine_batch(&ctx, device, &[u8_img], h, w, 2.0 / 255.0, -1.0, dtype)?
    {
        return Ok(out);
    }
    if dtype != DType::F32
        && let Some(out_f32) = folo_gpu::rgb8_hwc_to_chw_affine_batch(
            &ctx,
            device,
            &[u8_img],
            h,
            w,
            2.0 / 255.0,
            -1.0,
            DType::F32,
        )?
    {
        return Ok(out_f32.to_dtype(dtype)?);
    }
    Err(OmniError::Invalid("rgb8_u8_to_neg_one_gpu: rgb8_hwc_to_chw_affine_batch rejected layout".into()))
}

/// Return a cached `[3, A]` (`anchor_x, anchor_y, stride`) `F32` tensor on `dev`.
pub(crate) fn cached_omni_anchors_tensor(
    dev: Device,
    pixel_hw: [usize; 2],
    strides: &[u32],
) -> Result<Tensor> {
    let _ = validated_total_anchors_for_hw(pixel_hw, strides)?;
    let [px_h, px_w] = pixel_hw;
    let build = || -> Result<Tensor> {
        let _g = no_grad();
        let anchors = make_anchors(px_h as u32, px_w as u32, strides, 0.5);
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
    let (s01, s23) = pack_strides_key(strides);
    let key = [device_cache_key(dev), px_h as u64, px_w as u64, strides.len() as u64, s01, s23];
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
        ensure_omni!(
            spec.neck[2] == spec.encoder[5],
            "extract_perception_context_from_future: neck_c5 ({}) != enc_c5 ({})",
            spec.neck[2],
            spec.encoder[5]
        );
        let wdt = self.weight_dtype();
        let (f3, f4, f5) =
            (match_dtype(&future.f3, wdt)?, match_dtype(&future.f4, wdt)?, match_dtype(&future.f5, wdt)?);
        let (b, c3, h3, w3) = f3.dims4()?;
        let ((b4, c4, _, _), (b5, c5, _, _)) = (f4.dims4()?, f5.dims4()?);
        ensure_omni!(
            c3 == spec.neck[0] && b4 == b && c4 == spec.neck[1] && b5 == b && c5 == spec.neck[2],
            "extract_perception_context_from_future: mismatched FuturePyramid shapes (f3={:?}, f4={:?}, f5={:?}; expected neck={:?})",
            f3.dims(),
            f4.dims(),
            f5.dims(),
            spec.neck
        );
        let neck_view = OmniNeckFeatures { n2: None, n3: f3.clone(), n4: f4.clone(), n5: f5.clone() };
        let [cls3, cls4, cls5] = self.detect_head.forward_cls_maps_only(&neck_view)?;
        let delta_n3 = if self.config.context_len >= 2
            && let Some(p) = prev_n3
        {
            let p_cast = match_dtype(p, f3.dtype())?;
            ensure_omni!(
                p_cast.dims() == [b, c3, h3, w3],
                "extract_perception_context_from_future: prev_n3 shape {:?} != f3 shape [{b}, {c3}, {h3}, {w3}]",
                p_cast.dims()
            );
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
        input: DynamicsInput<'_>,
        prior_spatial_2b: Option<&Tensor>,
        prior_cond_2b: Option<&Tensor>,
        grounding_cond: Option<&Tensor>,
        cond_batch: usize,
        emit_future: bool,
        compute_reward_done: bool,
        return_memory: bool,
    ) -> Result<OmniVelocityOutput> {
        let dyn_out = self.dynamics.forward_cfg_batched(
            input,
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
            velocity: dyn_out.velocity,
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
        let input = DynamicsInput { x_t, context, t, tau, action, memory };
        self.velocity_with_prior(
            input,
            prepared_prior.map(|p| &p.spatial),
            prepared_prior.map(|p| &p.cond),
            prepared_prior.and_then(|p| p.grounding.as_ref()).map(ObjGrounding::Pooled),
            OmniVelocityOpts { emit_future, compute_reward_done },
        )
    }

    pub(crate) fn predict_future_and_memory_only(
        &self,
        input: DynamicsInput<'_>,
        prepared_prior: Option<&PreparedObjectPrior>,
        emit_future: bool,
    ) -> Result<(Option<FuturePyramid>, Option<Tensor>)> {
        let path = if emit_future { TrunkPath::Bottleneck } else { TrunkPath::Memory };
        let EncoderMidOutput { d3, cond_eff, memory_out, .. } = self.dynamics.forward_encoder_mid(
            input,
            prepared_prior.map(|p| &p.spatial),
            prepared_prior.map(|p| &p.cond),
            path,
        )?;
        let future = emit_future.then(|| self.future_adapter.forward(&d3, &cond_eff)).transpose()?;
        Ok((future, memory_out))
    }

    pub(crate) fn predict_prior_and_reward_only(
        &self,
        input: DynamicsInput<'_>,
        prepared_prior: Option<&PreparedObjectPrior>,
        compute_reward_done: bool,
    ) -> Result<PredictedPriorOutput> {
        let out = self.dynamics.forward_prior_and_reward(
            input,
            prepared_prior.map(|p| &p.spatial),
            prepared_prior.map(|p| &p.cond),
            prepared_prior.and_then(|p| p.grounding.as_ref()).map(ObjGrounding::Pooled),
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
        strides: &[u32],
        caller: &str,
    ) -> Result<HeadOutputV2> {
        let iou_raw = if self.detect_head.has_iou_head { outs.pop() } else { None };
        let (Some(cls_raw), Some(box_raw)) = (outs.pop(), outs.pop()) else {
            return Err(OmniError::Invalid(format!("{caller}: missing head outputs")));
        };
        let mut anchors = make_anchors(pixel_hw[0] as u32, pixel_hw[1] as u32, strides, 0.5);
        anchors.dfl_margin = self.detect_head.dfl_margin;
        Ok(HeadOutputV2 {
            box_raw,
            cls_raw,
            iou_raw,
            aux_box_raw: Vec::new(),
            mode: self.detect_head.head_mode(),
            o2o: None,
            anchors,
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
        let pyr = {
            let x = rgb8_u8_to_neg_one_gpu(u8_img, dev, self.weight_dtype())?;
            self.encoder.forward_neck_inputs_opt(&x, false)?
        };
        let (neck, _) = self.neck.forward_into_inputs_opt(pyr, true)?;
        Ok(self.detect_head.forward_with_cls_maps_mode(&neck, pixel_hw, true)?.0)
    }

    pub(crate) fn forward_vision_eval_u8_planned(
        &self,
        u8_img: &Tensor,
        pixel_hw: [usize; 2],
    ) -> Result<HeadOutputV2> {
        let strides = self.detect_head.active_strides(true);
        let _ = validated_total_anchors_for_hw(pixel_hw, &strides)?;
        let mode = self.detect_head.head_mode();
        let has_iou = self.detect_head.has_iou_head;
        let dev = u8_img.device();
        let plan_key = head_plan_key(mode == HeadMode::O2o, has_iou, self.weight_dtype(), pixel_hw, &strides);
        let list_ext = |f: &mut dyn FnMut(&Tensor)| {
            each_module_tensor(&self.encoder, f);
            each_module_tensor(&self.neck, f);
            each_module_tensor(&self.detect_head, f);
        };
        let outs = self.vision_plans.run_many::<OmniError>(&plan_key, &[u8_img], &list_ext, |ins| {
            Ok(pack_head_tensors(self.forward_u8_head_eval(ins[0], dev, pixel_hw)?))
        })?;
        self.unpack_head_output(outs, pixel_hw, &strides, "FoloOmniModel::forward_vision_eval_u8_planned")
    }

    #[allow(clippy::too_many_arguments)]
    fn run_gpu_cands_plan(
        &self,
        plans: &ForwardPlans,
        dev: Device,
        dtype: DType,
        pixel_hw: [usize; 2],
        strides: &[u32],
        nms: &NmsConfig,
        iou_alpha: f32,
        inputs: &[&Tensor],
        include_backbone_ext: bool,
        run_head: impl Fn(&[&Tensor]) -> Result<HeadOutputV2>,
    ) -> Result<Option<Vec<Vec<Detection>>>> {
        if !can_use_gpu_candidate_decode(dev, nms, iou_alpha, &self.detect_head) {
            return Ok(None);
        }
        let spec =
            GpuDetectSpec::prepare(&self.detect_head, dev, pixel_hw, strides.to_vec(), nms, iou_alpha)?;
        let plan_key = cands_plan_key(&spec, dtype, pixel_hw);
        let list_ext = |f: &mut dyn FnMut(&Tensor)| {
            if include_backbone_ext {
                each_module_tensor(&self.encoder, f);
                each_module_tensor(&self.neck, f);
            }
            each_module_tensor(&self.detect_head, f);
            f(&spec.anchors);
        };
        let mut outs = plans.run_many::<OmniError>(&plan_key, inputs, &list_ext, |ins| {
            let head = run_head(ins)?;
            let Some(cands) = spec.extract_candidates(&head)? else {
                return Ok(Vec::new());
            };
            Ok(vec![cands])
        })?;
        outs.pop()
            .map(|cands| {
                finish_gpu_candidate_tensors(
                    &cands,
                    spec.num_anchors,
                    spec.head_mode,
                    nms,
                    self.detect_head.dfl_margin,
                )
            })
            .transpose()
    }

    pub(crate) fn detect_image_gpu_planned(
        &self,
        u8_img: &Tensor,
        pixel_hw: [usize; 2],
        nms: &NmsConfig,
        iou_alpha: f32,
    ) -> Result<Option<Vec<Detection>>> {
        let dev = u8_img.device();
        let strides = self.detect_head.active_strides(true);
        let dets = self.run_gpu_cands_plan(
            &self.vision_plans,
            dev,
            self.weight_dtype(),
            pixel_hw,
            &strides,
            nms,
            iou_alpha,
            &[u8_img],
            true,
            |ins| self.forward_u8_head_eval(ins[0], dev, pixel_hw),
        )?;
        Ok(dets.map(|mut b| b.pop().unwrap_or_default()))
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
        let strides = &self.detect_head.strides;
        let _ = validated_total_anchors_for_hw(input_hw, strides)?;
        let plans = plans_override.unwrap_or(&self.future_head_plans);
        let inputs = [&future.f3, &future.f4, &future.f5];
        let run_future_head = |ins: &[&Tensor]| -> Result<HeadOutputV2> {
            let fp = FuturePyramid { f3: ins[0].clone(), f4: ins[1].clone(), f5: ins[2].clone() };
            Ok(self.detect_head.forward_with_cls_maps_mode(&fp.as_neck_features(), input_hw, true)?.0)
        };
        if let Some(dets) = self.run_gpu_cands_plan(
            plans,
            dev,
            future.f3.dtype(),
            input_hw,
            strides,
            nms,
            iou_alpha,
            &inputs,
            false,
            run_future_head,
        )? {
            return Ok(dets);
        }
        let plan_key = head_plan_key(
            self.detect_head.head_mode() == HeadMode::O2o,
            self.detect_head.has_iou_head,
            future.f3.dtype(),
            input_hw,
            strides,
        );
        let list_ext = |f: &mut dyn FnMut(&Tensor)| each_module_tensor(&self.detect_head, f);
        let outs = plans.run_many::<OmniError>(&plan_key, &inputs, &list_ext, |ins| {
            Ok(pack_head_tensors(run_future_head(ins)?))
        })?;
        let head = self.unpack_head_output(outs, input_hw, strides, "decode_future_detections_planned")?;
        Ok(head.detections(nms, iou_alpha)?)
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use folo_core::{DType, Device, Tensor};
    use folo_data::Image;

    use super::{rgb8_u8_to_neg_one_gpu, upload_rgb8_image_gpu};

    fn private_gpu_with(ord: usize, enable_f16: bool) -> Option<(Device, folo_gpu::GpuContext)> {
        let mut opts = folo_gpu::GpuOptions::from_env();
        opts.enable_f16 = enable_f16;
        let ctx = match folo_gpu::GpuContext::with_options(&opts) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("note: skipping GPU test, no adapter: {e}");
                return None;
            }
        };
        if ctx.summary().device_type == "Cpu" && std::env::var("FOLO_GPU_TEST_SOFTWARE").is_err() {
            eprintln!("note: skipping GPU test on software adapter {}", ctx.summary().name);
            return None;
        }
        let dev = Device::Gpu(ord);
        folo_gpu::register(ctx.clone(), dev).ok()?;
        Some((dev, ctx))
    }

    fn make_rgb_image(w: u32, h: u32) -> Image {
        let mut data: Vec<u8> =
            (0..(w as usize * h as usize * 3)).map(|i| ((i * 53 + 7) % 256) as u8).collect();
        for (i, &edge) in [0u8, 1, 127, 128, 254, 255].iter().enumerate() {
            if i < data.len() {
                data[i] = edge;
            }
        }
        Image::from_raw(w, h, data).unwrap()
    }

    fn to_cpu_f32(t: &Tensor) -> Vec<f32> {
        let cpu = t.to_device(Device::Cpu).unwrap();
        let f32_t = if cpu.dtype() == DType::F32 { cpu } else { cpu.to_dtype(DType::F32).unwrap() };
        f32_t.to_vec::<f32>().unwrap()
    }

    fn legacy_rgb8_to_neg_one(
        ctx: &folo_gpu::GpuContext,
        u8_img: &Tensor,
        dev: Device,
        h: usize,
        w: usize,
        dt: DType,
    ) -> Tensor {
        let x_02 = folo_gpu::rgb8_hwc_to_chw_norm_batch(ctx, dev, &[u8_img], h, w, 2.0 / 255.0, DType::F32)
            .unwrap()
            .unwrap();
        let neg1 = x_02.sub_scalar(1.0).unwrap();
        if dt == DType::F32 { neg1 } else { neg1.to_dtype(dt).unwrap() }
    }

    #[test]
    fn rgb8_u8_to_neg_one_gpu_matches_legacy_three_op_path_in_single_dispatch() {
        let Some((dev, ctx)) = private_gpu_with(252, true) else { return };
        let mut dtypes = vec![DType::F32];
        if ctx.caps().shader_f16 {
            dtypes.push(DType::F16);
        }
        for (w, h) in [(16u32, 16u32), (7u32, 5u32)] {
            let img = make_rgb_image(w, h);
            let u8_img = upload_rgb8_image_gpu(&img, dev).unwrap().unwrap();
            for &dt in &dtypes {
                ctx.trace_begin();
                let fused = rgb8_u8_to_neg_one_gpu(&u8_img, dev, dt).unwrap();
                let ops: Vec<&'static str> = ctx.trace_end().into_iter().map(|op| op.name).collect();
                assert_eq!(ops, vec!["rgb8_hwc_to_chw_norm"], "{w}x{h} {dt:?}");
                assert_eq!(fused.dims(), [1, 3, h as usize, w as usize]);
                assert_eq!(fused.dtype(), dt);

                let legacy = legacy_rgb8_to_neg_one(&ctx, &u8_img, dev, h as usize, w as usize, dt);
                let tol = if dt == DType::F16 { 1e-3 } else { 2e-7 };
                let (got, want) = (to_cpu_f32(&fused), to_cpu_f32(&legacy));
                assert_eq!(got.len(), want.len());
                for (i, (&g, &w_val)) in got.iter().zip(&want).enumerate() {
                    assert!((g - w_val).abs() <= tol, "{w}x{h} {dt:?} [{i}]: got {g} vs legacy {w_val}");
                }
            }
        }
        assert!(ctx.kernels_without_registry().is_empty());
    }

    #[test]
    fn rgb8_u8_to_neg_one_gpu_f16_falls_back_cleanly_without_shader_f16() {
        let Some((dev, ctx)) = private_gpu_with(253, false) else { return };
        assert!(!ctx.caps().shader_f16);
        let img = make_rgb_image(8, 8);
        let u8_img = upload_rgb8_image_gpu(&img, dev).unwrap().unwrap();
        ctx.trace_begin();
        let out = rgb8_u8_to_neg_one_gpu(&u8_img, dev, DType::F16).unwrap();
        let ops: Vec<&'static str> = ctx.trace_end().into_iter().map(|op| op.name).collect();
        assert_eq!(out.dims(), [1, 3, 8, 8]);
        assert_eq!(out.dtype(), DType::F16);
        assert_eq!(ops.len(), 2, "expected fused F32 affine + cast fallback, got {ops:?}");
        assert_eq!(ops[0], "rgb8_hwc_to_chw_norm");

        let legacy = legacy_rgb8_to_neg_one(&ctx, &u8_img, dev, 8, 8, DType::F16);
        for (i, (&g, &w_val)) in to_cpu_f32(&out).iter().zip(&to_cpu_f32(&legacy)).enumerate() {
            assert!((g - w_val).abs() <= 1e-3, "no-f16 [{i}]: got {g} vs legacy {w_val}");
        }
    }
}
