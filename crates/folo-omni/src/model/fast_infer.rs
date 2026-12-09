//! Fast GPU inference utilities for `FoloOmniModel`:
//! - Direct packed `u8` RGB upload + GPU `[-1, 1]` conversion (avoiding CPU planar loops & F16 casts).
//! - Cached `[3, A]` device anchor tables reclaimed by `GpuContext::release_memory()`.
//! - In-plan GPU candidate-first decoding (`Tensor::detect_candidates`) with optional `iou_raw` score
//!   fusion and single-submission `folo_gpu::download_many` readback.

use folo_core::backend::DETECT_RECORD_WORDS;
use folo_core::{DType, DetectDecode, Device, Tensor, no_grad};
use folo_data::Image;
use folo_vision::boxes::Xyxy;
use folo_vision::decode::make_anchors;
use folo_vision::fusion::{BoxFusion, ScoreRule};
use folo_vision::model::HeadMode;
use folo_vision::nms::{Candidate, Detection, NmsConfig, nms_candidates, topk_candidates};

use crate::error::{OmniError, Result};
use crate::model::dynamics::ObjGrounding;
use crate::model::{
    FoloOmniModel, FuturePyramid, OmniPerceptionContext, OmniVelocityOutput, PreparedObjectPrior,
    each_module_tensor,
};
use folo_gpu::ForwardPlans;
use folo_vision::model::v2::HeadOutputV2;

/// Static cache namespace inside `folo_gpu::GpuContext` for `folo-omni` `[3, A]` anchor tensors
/// (distinct from `folo-vision` namespaces `1, 2, 3`).
const OMNI_ANCHORS_NS: u8 = 11;
const OMNI_ANCHORS_CACHE_CAP: usize = 16;

/// Max candidate records downloaded per image in the first readback (matches `folo-vision`).
pub(crate) const OMNI_CANDIDATE_READBACK: usize = 1024;

#[inline]
fn device_cache_key(dev: Device) -> u64 {
    match dev {
        Device::Cpu => 0,
        Device::Gpu(id) => (id as u64) + 1,
    }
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
/// `dtype` using `folo_gpu`'s packed-u32 `rgb8_hwc_to_chw_norm_batch` kernel. Safe to call inside
/// a `ForwardPlans::run_many` recording closure.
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

/// Total anchor count across the 3 detection strides for pixel size `[px_h, px_w]`.
#[inline]
pub(crate) fn total_anchors_for_hw(pixel_hw: [usize; 2], strides: [u32; 3]) -> usize {
    let [px_h, px_w] = pixel_hw;
    strides.iter().map(|&s| (px_h as u32).div_ceil(s) as usize * (px_w as u32).div_ceil(s) as usize).sum()
}

/// Whether the fast in-plan GPU `Tensor::detect_candidates` sparse decode path applies for
/// `(device, nms, iou_alpha)` without changing semantics.
#[inline]
pub(crate) fn can_use_gpu_candidate_decode(device: Device, nms: &NmsConfig, iou_alpha: f32) -> bool {
    !device.is_cpu()
        && !nms.multi_label
        && nms.fusion == BoxFusion::None
        && nms.score == ScoreRule::None
        && nms.per_class_conf.is_none()
        && !nms.conf_inclusive
        && nms.conf.is_finite()
        && nms.conf > 0.0
        && nms.conf < 1.0
        && iou_alpha.is_finite()
        && (0.0..1.0).contains(&iou_alpha)
}

/// Conservative pre-fusion class probability threshold such that any anchor whose fused score
/// `p_cls^(1 - alpha) * sigmoid(iou_logit)^alpha > conf` satisfies `p_cls > pre_conf`.
#[inline]
pub(crate) fn iou_pre_conf(conf: f32, alpha: f32) -> f32 {
    if !conf.is_finite() || conf <= 0.0 || conf >= 1.0 || alpha <= 0.0 {
        return conf;
    }
    if alpha >= 1.0 {
        return -f32::MIN_POSITIVE;
    }
    let bound = (f64::from(conf)).powf(1.0 / (1.0 - f64::from(alpha))) as f32;
    (bound * (1.0 - 1e-5)).min(bound.next_down()).max(0.0)
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Exact per-candidate IoU score fusion matching `folo_vision::model::v2::fuse_cls_iou_scores`.
#[inline]
fn fuse_one_cls_iou(p_cls: f32, iou_logit: f32, alpha: f32) -> (f32, f32) {
    let p_iou = sigmoid_f32(iou_logit);
    if alpha == 0.0 {
        return (p_cls, p_iou);
    }
    let s = if p_cls.is_nan() { f32::NAN } else { p_cls.clamp(0.0, 1.0) };
    let fused = if alpha == 1.0 {
        p_iou
    } else if alpha == 0.5 {
        (s * p_iou).sqrt()
    } else {
        s.powf(1.0 - alpha) * p_iou.powf(alpha)
    };
    (fused, p_iou)
}

/// Run the single-kernel GPU `Tensor::detect_candidates` decode inside a `ForwardPlans` closure
/// (reading `F16` directly without casting), plus optional `iou_raw -> F32` cast for batched readback.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gpu_detect_candidates_in_plan(
    box_raw: &Tensor,
    cls_raw: &Tensor,
    iou_raw: Option<&Tensor>,
    anchors_t: &Tensor,
    reg_max: usize,
    num_classes: usize,
    pre_conf: f32,
    use_iou: bool,
) -> Result<Option<(Tensor, Option<Tensor>)>> {
    let (box_in, cls_in);
    let (box_ref, cls_ref) = if box_raw.dtype() != cls_raw.dtype() {
        box_in = box_raw.to_dtype(DType::F32)?;
        cls_in = cls_raw.to_dtype(DType::F32)?;
        (&box_in, &cls_in)
    } else {
        (box_raw, cls_raw)
    };
    let params = DetectDecode { reg_max, num_classes, conf: pre_conf };
    let Some(cands) = Tensor::detect_candidates(box_ref, cls_ref, anchors_t, &params)? else {
        return Ok(None);
    };
    let iou_native = match (use_iou, iou_raw) {
        (true, Some(iou)) => Some(iou.clone()),
        _ => None,
    };
    Ok(Some((cands, iou_native)))
}

/// Convert a small host-resident `F32` or `F16` tensor to `Vec<f32>` on CPU (avoiding GPU F16->F32
/// cast dispatches inside `ForwardPlans` and halving PCIe download bytes for F16 tensors).
#[inline]
pub(crate) fn host_tensor_to_f32_vec(t: &Tensor) -> Result<Vec<f32>> {
    if t.dtype() == DType::F32 {
        Ok(t.to_vec::<f32>()?)
    } else {
        Ok(t.to_dtype(DType::F32)?.to_vec::<f32>()?)
    }
}

/// Decode already-downloaded `detect_candidates` host buffer (`[B, row_words]`) and optional
/// `iou_raw` host buffer (`[B, A]`) into per-image [`Detection`] lists.
///
/// Returns `Ok(None)` if any image exceeded `cap = (row_words - 1) / DETECT_RECORD_WORDS` so the
/// caller can perform a full-row readback for the overflowing image(s).
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_candidate_records_host(
    cands_host: &[u32],
    iou_host: Option<&[f32]>,
    batch: usize,
    row_words: usize,
    num_anchors: usize,
    mode: HeadMode,
    nms: &NmsConfig,
    iou_alpha: f32,
) -> Result<Option<Vec<Vec<Detection>>>> {
    const W: usize = DETECT_RECORD_WORDS;
    if row_words < 1 || cands_host.len() != batch * row_words {
        return Err(OmniError::Invalid(format!(
            "decode_candidate_records_host: len {} != batch {batch} * row_words {row_words}",
            cands_host.len()
        )));
    }
    let cap = (row_words - 1) / W;
    let mut out = Vec::with_capacity(batch);
    for (img_idx, row) in cands_host.chunks_exact(row_words).enumerate() {
        let n = row[0] as usize;
        if n > num_anchors {
            return Err(OmniError::Invalid(format!(
                "detect_candidates: {n} candidates for {num_anchors} anchors"
            )));
        }
        if n > cap {
            return Ok(None);
        }
        let iou_img = iou_host.map(|all| &all[img_idx * num_anchors..(img_idx + 1) * num_anchors]);
        out.push(decode_one_image_records(&row[1..1 + W * n], iou_img, mode, nms, iou_alpha));
    }
    Ok(Some(out))
}

fn decode_one_image_records(
    rec: &[u32],
    iou_img: Option<&[f32]>,
    mode: HeadMode,
    nms: &NmsConfig,
    iou_alpha: f32,
) -> Vec<Detection> {
    const W: usize = DETECT_RECORD_WORDS;
    if rec.is_empty() {
        return Vec::new();
    }
    let mut cands = Vec::with_capacity(rec.len() / W);
    for chunk in rec.as_chunks::<W>().0 {
        let anchor = chunk[0];
        let mut class = chunk[1];
        let mut score = f32::from_bits(chunk[2]);
        if let Some(iou_row) = iou_img {
            let (fused, p_iou) = fuse_one_cls_iou(score, iou_row[anchor as usize], iou_alpha);
            if p_iou == 0.0 {
                class = 0;
            }
            if fused.is_nan() || fused <= nms.conf {
                continue;
            }
            score = fused;
        } else if score.is_nan() || score <= nms.conf {
            continue;
        }
        let bbox = Xyxy::new(
            f32::from_bits(chunk[3]),
            f32::from_bits(chunk[4]),
            f32::from_bits(chunk[5]),
            f32::from_bits(chunk[6]),
        );
        cands.push(Candidate { anchor, class, score, bbox });
    }
    if cands.is_empty() {
        return Vec::new();
    }
    cands.sort_unstable_by_key(|c| c.anchor);
    match mode {
        HeadMode::O2m => nms_candidates(&cands, nms),
        HeadMode::O2o => topk_candidates(&cands, nms),
    }
}

/// Download `[B, 1 + 7 * cap]` candidate records (plus optional `[B, 1, A]` `iou_f32`) in ONE
/// `folo_gpu::download_many` submission and finish NMS / top-k on host, handling any overflowing
/// image via a targeted full-row readback.
pub(crate) fn finish_gpu_candidate_tensors(
    cands_u32: &Tensor,
    iou_f32: Option<&Tensor>,
    num_anchors: usize,
    mode: HeadMode,
    nms: &NmsConfig,
    iou_alpha: f32,
) -> Result<Vec<Vec<Detection>>> {
    const W: usize = DETECT_RECORD_WORDS;
    let b = cands_u32.dims()[0];
    let cap = OMNI_CANDIDATE_READBACK.min(num_anchors);
    let row_words = 1 + W * cap;
    let cands_slice = if cands_u32.dims()[1] == row_words {
        cands_u32.clone()
    } else {
        cands_u32.narrow(1, 0, row_words)?
    };

    let (cands_host, iou_host) = if let Some(ctx) = folo_gpu::context_for(cands_u32.device()) {
        if let Some(iou_t) = iou_f32 {
            let mut host = folo_gpu::download_many(&ctx, &[&cands_slice, iou_t])?;
            let iou_v = host_tensor_to_f32_vec(&host.pop().expect("iou"))?;
            let cands_v = host.pop().expect("cands").to_vec::<u32>()?;
            (cands_v, Some(iou_v))
        } else {
            let mut host = folo_gpu::download_many(&ctx, &[&cands_slice])?;
            (host.pop().expect("cands").to_vec::<u32>()?, None)
        }
    } else {
        let cands_v = cands_slice.to_device(Device::Cpu)?.to_vec::<u32>()?;
        let iou_v = match iou_f32 {
            Some(t) => Some(host_tensor_to_f32_vec(&t.to_device(Device::Cpu)?)?),
            None => None,
        };
        (cands_v, iou_v)
    };

    if let Some(dets) = decode_candidate_records_host(
        &cands_host,
        iou_host.as_deref(),
        b,
        row_words,
        num_anchors,
        mode,
        nms,
        iou_alpha,
    )? {
        return Ok(dets);
    }

    // Rare overflow fallback: per-image readback only for images with `n > cap`.
    let mut out = Vec::with_capacity(b);
    for (i, row) in cands_host.chunks_exact(row_words).enumerate() {
        let n = row[0] as usize;
        if n > num_anchors {
            return Err(OmniError::Invalid(format!(
                "detect_candidates: {n} candidates for {num_anchors} anchors"
            )));
        }
        let iou_img = iou_host.as_deref().map(|all| &all[i * num_anchors..(i + 1) * num_anchors]);
        if n <= cap {
            out.push(decode_one_image_records(&row[1..1 + W * n], iou_img, mode, nms, iou_alpha));
        } else {
            let full =
                cands_u32.narrow(0, i, 1)?.narrow(1, 1, W * n)?.to_device(Device::Cpu)?.to_vec::<u32>()?;
            out.push(decode_one_image_records(&full, iou_img, mode, nms, iou_alpha));
        }
    }
    Ok(out)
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

    /// Precompute Vision → World [`PreparedObjectPrior`] (`spatial`, `cond`, and optional pooled
    /// object grounding) ONCE per step outside multi-step ODE / CFG loops.
    pub(crate) fn prepare_object_prior(
        &self,
        ctx: &OmniPerceptionContext,
        include_grounding: bool,
    ) -> Result<Option<PreparedObjectPrior>> {
        self.object_prior.as_ref().map(|inj| inj.prepare(ctx, include_grounding)).transpose()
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
    /// for 1-step non-CFG prior prediction (`TemporalDetectEngine::compute_next_prior`).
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
    ) -> Result<PredictedPriorOutput> {
        let (prior_spatial, prior_cond, obj_grounding) = match prepared_prior {
            Some(p) => (Some(&p.spatial), Some(&p.cond), p.grounding.as_ref().map(ObjGrounding::Pooled)),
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
        let eval_o2o = self.detect_head.head_mode() == HeadMode::O2o && self.detect_head.o2o_cls.is_some();
        let has_iou_head = self.detect_head.has_iou_head;
        let strides = self.detect_head.strides;
        let reg_max = self.detect_head.reg_max;
        let num_classes = self.detect_head.num_classes;
        let weight_dt = self.weight_dtype();
        let dev = u8_img.device();
        let dt_tag = match weight_dt {
            DType::F16 => 1u64,
            _ => 0u64,
        };
        let plan_key =
            [VISION_PLAN_HEAD_TAG, eval_o2o as u64, has_iou_head as u64, dt_tag, px_h as u64, px_w as u64];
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
        let eval_o2o = self.detect_head.head_mode() == HeadMode::O2o && self.detect_head.o2o_cls.is_some();
        let mode = if eval_o2o { HeadMode::O2o } else { HeadMode::O2m };
        let use_iou = self.detect_head.has_iou_head && iou_alpha > 0.0;
        let pre_conf = if use_iou { iou_pre_conf(nms.conf, iou_alpha) } else { nms.conf };
        let strides = self.detect_head.strides;
        let reg_max = self.detect_head.reg_max;
        let num_classes = self.detect_head.num_classes;
        let num_anchors = total_anchors_for_hw(pixel_hw, strides);
        let weight_dt = self.weight_dtype();
        let dt_tag = match weight_dt {
            DType::F16 => 1u64,
            _ => 0u64,
        };
        let anchors_t = cached_omni_anchors_tensor(dev, pixel_hw, strides)?;
        let plan_key = [
            VISION_PLAN_DETECT_CANDS_TAG,
            eval_o2o as u64,
            use_iou as u64,
            dt_tag,
            px_h as u64,
            px_w as u64,
            pre_conf.to_bits() as u64,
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
            let Some((cands, iou_f32)) = gpu_detect_candidates_in_plan(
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
            let mut tensors = Vec::with_capacity(if iou_f32.is_some() { 2 } else { 1 });
            tensors.push(cands);
            if let Some(iou) = iou_f32 {
                tensors.push(iou);
            }
            Ok(tensors)
        })?;
        if outs.is_empty() {
            return Ok(None);
        }
        let iou_f32 = if use_iou { outs.pop() } else { None };
        let cands = outs.pop().ok_or_else(|| {
            OmniError::Invalid("FoloOmniModel::detect_image_gpu_planned: missing candidate buffer".into())
        })?;
        let mut batch =
            finish_gpu_candidate_tensors(&cands, iou_f32.as_ref(), num_anchors, mode, nms, iou_alpha)?;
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
        let plans = plans_override.unwrap_or(&self.future_head_plans);
        let [px_h, px_w] = input_hw;
        let eval_o2o = self.detect_head.head_mode() == HeadMode::O2o && self.detect_head.o2o_cls.is_some();
        let mode = if eval_o2o { HeadMode::O2o } else { HeadMode::O2m };
        let has_iou_head = self.detect_head.has_iou_head;
        let strides = self.detect_head.strides;
        let reg_max = self.detect_head.reg_max;
        let num_classes = self.detect_head.num_classes;
        let dt_tag = match future.f3.dtype() {
            DType::F16 => 1u64,
            _ => 0u64,
        };
        let inputs = [&future.f3, &future.f4, &future.f5];

        if can_use_gpu_candidate_decode(dev, nms, iou_alpha) {
            let use_iou = has_iou_head && iou_alpha > 0.0;
            let pre_conf = if use_iou { iou_pre_conf(nms.conf, iou_alpha) } else { nms.conf };
            let num_anchors = total_anchors_for_hw(input_hw, strides);
            let anchors_t = cached_omni_anchors_tensor(dev, input_hw, strides)?;
            let plan_key = [
                FUTURE_PLAN_CANDS_TAG,
                eval_o2o as u64,
                use_iou as u64,
                dt_tag,
                px_h as u64,
                px_w as u64,
                pre_conf.to_bits() as u64,
            ];
            let list_ext = |f: &mut dyn FnMut(&Tensor)| {
                each_module_tensor(&self.detect_head, f);
                f(&anchors_t);
            };
            let mut outs = plans.run_many::<OmniError>(&plan_key, &inputs, &list_ext, |ins| {
                let fp = FuturePyramid { f3: ins[0].clone(), f4: ins[1].clone(), f5: ins[2].clone() };
                let (head, _) =
                    self.detect_head.forward_with_cls_maps_mode(&fp.as_neck_features(), input_hw, true)?;
                let Some((cands, iou_f32)) = gpu_detect_candidates_in_plan(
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
                let mut tensors = Vec::with_capacity(if iou_f32.is_some() { 2 } else { 1 });
                tensors.push(cands);
                if let Some(iou) = iou_f32 {
                    tensors.push(iou);
                }
                Ok(tensors)
            })?;
            if !outs.is_empty() {
                let iou_f32 = if use_iou { outs.pop() } else { None };
                let cands = outs.pop().ok_or_else(|| {
                    OmniError::Invalid("decode_future_detections_planned: missing candidate buffer".into())
                })?;
                return finish_gpu_candidate_tensors(
                    &cands,
                    iou_f32.as_ref(),
                    num_anchors,
                    mode,
                    nms,
                    iou_alpha,
                );
            }
        }

        // Fallback for multi_label / DFL / conf == 0 / iou_alpha == 1.0: still cache the head in `plans`.
        let plan_key =
            [FUTURE_PLAN_HEAD_TAG, eval_o2o as u64, has_iou_head as u64, dt_tag, px_h as u64, px_w as u64];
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
