//! Vision & detector [`GpuBackend`] op wrappers (`detect_candidates_with_iou`, `peak_suppress`,
//! `peak_suppress_backward`).

use folo_core::backend::{DetectDecode, View};
use folo_core::{DType as CoreDType, Error, Result, Shape, Storage};

use super::convert::{Core, kdt};
use super::norm::check_norm_float;
use super::{BACKEND_NAME, GpuBackend};
use crate::error::GpuError;
use crate::kernels::peak_suppress::{self, PeakSuppressConfig, PeakSuppressGradOut};
use crate::kernels::vision;
use crate::profile;

fn check_shape_eq(op: &'static str, expected: &[usize], actual: &Shape) -> Result<()> {
    if actual.dims() != expected {
        return Err(Error::ShapeMismatch { op, lhs: Shape::new(expected), rhs: actual.clone() });
    }
    Ok(())
}

/// Fused projection of a nearest-neighbor doubled grid and one or two skips, with
/// bias and SiLU. Returns `None` outside the supported inference
/// layout, when autocast needs to convert F32 inputs, or when a cooperative
/// F16 kernel has priority.
pub fn try_project_upcat2x(
    low: &folo_core::Tensor,
    skip: &folo_core::Tensor,
    detail: Option<&folo_core::Tensor>,
    weight: &folo_core::Tensor,
    bias: &folo_core::Tensor,
) -> Result<Option<folo_core::Tensor>> {
    let dt = low.dtype();
    let dev = low.device();
    if folo_core::is_grad_enabled()
        || dev.is_cpu()
        || (dt == CoreDType::F32 && folo_core::autocast_dtype() == Some(CoreDType::F16))
        || !matches!(dt, CoreDType::F16 | CoreDType::F32)
        || [skip, weight, bias].into_iter().chain(detail).any(|t| t.device() != dev || t.dtype() != dt)
    {
        return Ok(None);
    }
    let Some(p) = vision::Projection::new(
        low.dims(),
        skip.dims(),
        detail.map(|t| t.dims()),
        weight.dims(),
        bias.dims(),
    ) else {
        return Ok(None);
    };
    let Some(ctx) = super::context_for(dev) else {
        return Ok(None);
    };
    if ctx.summary().vendor != 0x10de
        || ctx.summary().backend != "Vulkan"
        || ctx.caps().max_storage_buffers < 6
        || ctx.caps().max_workgroup_storage < 8256
        || (dt == CoreDType::F16 && (!ctx.caps().shader_f16 || ctx.tensor_cores()))
    {
        return Ok(None);
    }
    let [Some(x), Some(s), Some(w), Some(b)] = [low, skip, weight, bias].map(super::dense_buffer) else {
        return Ok(None);
    };
    let d = match detail {
        Some(t) => {
            let Some(buf) = super::dense_buffer(t) else {
                return Ok(None);
            };
            Some(buf)
        }
        None => None,
    };
    let out = ctx.alloc(kdt(dt).bytes(p.out * 4 * p.h * p.w)).core()?;
    p.run(&ctx, [&x, &s, d.as_ref().unwrap_or(ctx.dummy()), &w, &b, out.raw()], kdt(dt)).core()?;
    super::tensor_from_buffer(dev, dt, [1, p.out, p.h * 2, p.w * 2], out).map(Some)
}

/// Average two equal-shaped, contiguous GPU predictions in a single dispatch.
/// The input views may occupy different offsets in one allocation. Returns
/// `None` for unsupported layouts, backends, dtypes or gradient recording.
/// F16 values use F32 arithmetic and a single rounding at the output.
pub fn try_forecast_midpoint(
    a: &folo_core::Tensor,
    b: &folo_core::Tensor,
) -> Result<Option<folo_core::Tensor>> {
    let dt = a.dtype();
    let dev = a.device();
    if folo_core::is_grad_enabled()
        || dev.is_cpu()
        || b.device() != dev
        || !matches!(dt, CoreDType::F32 | CoreDType::F16)
        || b.dtype() != dt
        || a.dims() != b.dims()
        || a.numel() == 0
        || !a.is_contiguous()
        || !b.is_contiguous()
    {
        return Ok(None);
    }
    let (Some(ctx), Some(lhs), Some(rhs)) =
        (super::context_for(dev), super::raw_tensor_buf(a), super::raw_tensor_buf(b))
    else {
        return Ok(None);
    };
    let out = ctx.alloc(kdt(dt).bytes(a.numel())).core()?;
    vision::forecast_midpoint(
        &ctx,
        [&lhs, &rhs],
        out.raw(),
        a.numel(),
        [a.layout().offset(), b.layout().offset()],
        kdt(dt),
    )
    .core()?;
    super::tensor_from_buffer(dev, dt, a.shape().clone(), out).map(Some)
}

/// Clamp and smooth GPU predictions `[B, 3, H, W]` using local contrast. Pull
/// colors toward the nearest RGB sample in the last frame of `[B, 3 * L, H, W]`
/// with motion-dependent strength. F32 and F16 storage, F32 arithmetic.
/// This inference-only operation rejects differentiable inputs while recording gradients.
pub fn color_feedback(raw: &folo_core::Tensor, history: &folo_core::Tensor) -> Result<folo_core::Tensor> {
    rgb_feedback::<false>(raw, history)
}

/// Apply the learned temporal correction to RGB predictions on the GPU.
/// Uses the last two frames of NCHW history, repeating the latest when L = 1.
/// This inference-only kernel accepts F32 and F16 storage with F32 arithmetic.
pub fn motion_feedback(raw: &folo_core::Tensor, history: &folo_core::Tensor) -> Result<folo_core::Tensor> {
    rgb_feedback::<true>(raw, history)
}

fn rgb_feedback<const MOTION: bool>(
    raw: &folo_core::Tensor,
    history: &folo_core::Tensor,
) -> Result<folo_core::Tensor> {
    let op = if MOTION { "motion_feedback" } else { "color_feedback" };
    let unsupported = || Error::NotSupported { op, backend: BACKEND_NAME };
    let dev = raw.device();
    let dt = raw.dtype();
    if history.device() != dev {
        return Err(Error::DeviceMismatch { op, lhs: dev, rhs: history.device() });
    }
    if !matches!(dt, CoreDType::F16 | CoreDType::F32) {
        return Err(Error::UnsupportedDType { op, dtype: dt });
    }
    if history.dtype() != dt {
        return Err(Error::DTypeMismatch { op, expected: dt, got: history.dtype() });
    }
    if folo_core::is_grad_enabled() && (raw.requires_grad() || history.requires_grad()) {
        return Err(Error::InvalidArgument { op, msg: "inference only".into() });
    }
    let (b, cc, h, w) = history.dims4()?;
    check_shape_eq(op, &[b, 3, h, w], raw.shape())?;
    let ctx = super::context_for(dev).ok_or_else(unsupported)?;
    let x = raw.contiguous()?;
    let prev = history.contiguous()?;
    let out = ctx.alloc(kdt(dt).bytes(x.numel())).core()?;
    vision::rgb_feedback::<MOTION>(
        &ctx,
        &super::raw_tensor_buf(&x).ok_or_else(unsupported)?,
        &super::raw_tensor_buf(&prev).ok_or_else(unsupported)?,
        out.raw(),
        [b, cc, h, w],
        [x.layout().offset(), prev.layout().offset()],
        kdt(dt),
    )
    .core()?;
    super::tensor_from_buffer(dev, dt, [b, 3, h, w], out)
}

impl GpuBackend {
    pub(super) fn run_detect_candidates(
        &self,
        box_raw: View<'_>,
        cls_raw: View<'_>,
        iou_raw: Option<View<'_>>,
        anchors: View<'_>,
        p: &DetectDecode,
        iou_alpha: f32,
    ) -> Result<Storage> {
        const OP: &str = "detect_candidates";
        let inv_arg = |msg: String| Error::InvalidArgument { op: OP, msg };
        let inv_shape = |msg: String| Error::InvalidShape { op: OP, shape: box_raw.shape().clone(), msg };
        let check_dt = |v: &View<'_>, expected: CoreDType| -> Result<()> {
            if v.storage.dtype() != expected {
                Err(Error::DTypeMismatch { op: OP, expected, got: v.storage.dtype() })
            } else {
                Ok(())
            }
        };

        if self.ctx.caps().max_storage_buffers < 5 {
            return Err(Error::NotSupported { op: OP, backend: BACKEND_NAME });
        }
        if !iou_alpha.is_finite() || !(0.0..=1.0).contains(&iou_alpha) {
            return Err(inv_arg(format!("iou_alpha must be in 0..=1, got {iou_alpha}")));
        }
        for v in [&box_raw, &cls_raw, &anchors].into_iter().chain(iou_raw.as_ref()) {
            self.buf(v)?;
            self.check_fits(v, OP)?;
        }
        let box_dt = check_norm_float(self, &box_raw, OP)?;
        check_dt(&cls_raw, box_dt)?;
        check_dt(&anchors, CoreDType::F32)?;
        if let Some(iv) = &iou_raw {
            check_dt(iv, box_dt)?;
        }
        if p.reg_max == 0 || p.num_classes == 0 {
            return Err(inv_arg(format!("reg_max and num_classes must be non-zero ({p:?})")));
        }
        let box_ch =
            p.reg_max.checked_mul(4).ok_or_else(|| inv_shape(format!("4 * reg_max overflows ({p:?})")))?;
        let [b, r, a] = *box_raw.shape().dims() else {
            return Err(inv_shape("expected [B, 4 * reg_max, A]".into()));
        };
        if a == 0 || r != box_ch {
            return Err(inv_shape(format!("expected [{b}, {box_ch}, A] with A > 0")));
        }
        check_shape_eq(OP, &[b, p.num_classes, a], cls_raw.shape())?;
        check_shape_eq(OP, &[3, a], anchors.shape())?;
        if let Some(iv) = &iou_raw {
            check_shape_eq(OP, &[b, 1, a], iv.shape())?;
        }
        let words = vision::RECORD_WORDS
            .checked_mul(a)
            .and_then(|n| n.checked_add(1))
            .and_then(|row| b.checked_mul(row))
            .ok_or_else(|| inv_shape("candidate output size overflows".into()))?;
        let ba = b.checked_mul(a).ok_or_else(|| inv_shape("batch * anchors overflows".into()))?;
        let max_in = ba
            .checked_mul(p.num_classes.max(box_ch))
            .ok_or_else(|| inv_shape("head input size overflows".into()))?;
        if (words as u64).max(max_in as u64) > u32::MAX as u64 {
            return Err(GpuError::Limit("detect_candidates: head too large".into()).into());
        }
        let use_iou = iou_raw.filter(|_| iou_alpha > 0.0);
        let _p = profile::scope(|| {
            format!("detect_candidates {b}x{a} nc={} iou={}", p.num_classes, use_iou.is_some() as u8)
        });
        self.alloc_wrap(CoreDType::U32, words, |out| {
            let (bd, cd, ad) = (self.dense(&box_raw)?, self.dense(&cls_raw)?, self.dense(&anchors)?);
            let id = use_iou.as_ref().map(|iv| self.dense(iv)).transpose()?;
            vision::detect_candidates_with_iou(
                &self.ctx,
                bd.raw(),
                cd.raw(),
                id.as_ref().map(|d| d.raw()),
                ad.raw(),
                out,
                b,
                a,
                p.num_classes,
                p.reg_max,
                p.conf,
                if use_iou.is_some() { iou_alpha } else { 0.0 },
                kdt(box_dt),
            )
            .core()
        })
    }

    fn validate_peak_suppress(
        &self,
        cls: &View<'_>,
        alpha_raw: &View<'_>,
        gate_logit: &View<'_>,
        op: &'static str,
    ) -> Result<(PeakSuppressConfig, CoreDType, CoreDType, CoreDType)> {
        for v in [cls, alpha_raw, gate_logit] {
            self.buf(v)?;
            self.check_fits(v, op)?;
        }
        let (cls_dt, alpha_dt, gate_dt) = (
            check_norm_float(self, cls, op)?,
            check_norm_float(self, alpha_raw, op)?,
            check_norm_float(self, gate_logit, op)?,
        );
        let [b, c, h, w] = *cls.shape().dims() else {
            return Err(Error::InvalidShape {
                op,
                shape: cls.shape().clone(),
                msg: "expected NCHW [B, C, H, W]".into(),
            });
        };
        check_shape_eq(op, &[c], alpha_raw.shape())?;
        check_shape_eq(op, &[b, 1, h, w], gate_logit.shape())?;
        Ok((
            PeakSuppressConfig {
                b,
                c,
                h,
                w,
                cls_dtype: kdt(cls_dt),
                alpha_dtype: kdt(alpha_dt),
                gate_dtype: kdt(gate_dt),
            },
            cls_dt,
            alpha_dt,
            gate_dt,
        ))
    }

    pub(super) fn run_peak_suppress(
        &self,
        cls: View<'_>,
        alpha_raw: View<'_>,
        gate_logit: View<'_>,
    ) -> Result<Storage> {
        const OP: &str = "peak_suppress";
        if self.ctx.caps().max_storage_buffers < 4 {
            return Err(Error::NotSupported { op: OP, backend: BACKEND_NAME });
        }
        let (cfg, cls_dt, _, _) = self.validate_peak_suppress(&cls, &alpha_raw, &gate_logit, OP)?;
        let _p =
            profile::scope(|| format!("peak_suppress {}x{}x{}x{} {cls_dt:?}", cfg.b, cfg.c, cfg.h, cfg.w));
        self.alloc_wrap_nonempty(cls_dt, cls.layout.numel(), |out| {
            let (cd, ad, gd) = (self.dense(&cls)?, self.dense(&alpha_raw)?, self.dense(&gate_logit)?);
            peak_suppress::peak_suppress_forward(&self.ctx, cd.raw(), ad.raw(), gd.raw(), out, cfg).core()
        })
    }

    pub(super) fn run_peak_suppress_backward(
        &self,
        cls: View<'_>,
        alpha_raw: View<'_>,
        gate_logit: View<'_>,
        grad: View<'_>,
        need: [bool; 3],
    ) -> Result<[Option<Storage>; 3]> {
        const OP: &str = "peak_suppress_backward";
        if self.ctx.caps().max_storage_buffers < 5 {
            return Err(Error::NotSupported { op: OP, backend: BACKEND_NAME });
        }
        let (cfg, cls_dt, _, gate_dt) = self.validate_peak_suppress(&cls, &alpha_raw, &gate_logit, OP)?;
        self.buf(&grad)?;
        self.check_fits(&grad, OP)?;
        let grad_dt = check_norm_float(self, &grad, OP)?;
        check_shape_eq(OP, cls.shape().dims(), grad.shape())?;
        let (total, gate_n) = (cls.layout.numel(), gate_logit.layout.numel());
        let _p = profile::scope(|| {
            format!("peak_suppress_bwd {}x{}x{}x{} {cls_dt:?}/{grad_dt:?}", cfg.b, cfg.c, cfg.h, cfg.w)
        });
        let dc_buf = need[0].then(|| self.alloc(cls_dt, total)).transpose()?;
        let da_buf = need[1].then(|| self.alloc(CoreDType::F32, cfg.c)).transpose()?;
        let dg_buf = need[2].then(|| self.alloc(gate_dt, gate_n)).transpose()?;
        if need.iter().any(|&v| v) {
            let (cd, ad, gd, dyd) =
                (self.dense(&cls)?, self.dense(&alpha_raw)?, self.dense(&gate_logit)?, self.dense(&grad)?);
            let out = PeakSuppressGradOut {
                d_cls: dc_buf.as_ref().map(|b| b.raw()),
                d_alpha: da_buf.as_ref().map(|b| b.raw()),
                d_gate: dg_buf.as_ref().map(|b| b.raw()),
            };
            peak_suppress::peak_suppress_backward(
                &self.ctx,
                cd.raw(),
                ad.raw(),
                gd.raw(),
                dyd.raw(),
                kdt(grad_dt),
                out,
                cfg,
            )
            .core()?;
        }
        Ok([
            dc_buf.map(|b| self.wrap(cls_dt, total, b)),
            da_buf.map(|b| self.wrap(CoreDType::F32, cfg.c, b)),
            dg_buf.map(|b| self.wrap(gate_dt, gate_n, b)),
        ])
    }
}
