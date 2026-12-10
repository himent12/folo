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
        if self.ctx.caps().max_storage_buffers < 5 {
            return Err(Error::NotSupported { op: OP, backend: BACKEND_NAME });
        }
        if !iou_alpha.is_finite() || !(0.0..=1.0).contains(&iou_alpha) {
            return Err(Error::InvalidArgument {
                op: OP,
                msg: format!("iou_alpha must be in 0..=1, got {iou_alpha}"),
            });
        }
        for v in [&box_raw, &cls_raw, &anchors] {
            self.buf(v)?;
            self.check_fits(v, OP)?;
        }
        if let Some(iv) = &iou_raw {
            self.buf(iv)?;
            self.check_fits(iv, OP)?;
        }
        let box_dt = check_norm_float(self, &box_raw, OP)?;
        if cls_raw.storage.dtype() != box_dt {
            return Err(Error::DTypeMismatch { op: OP, expected: box_dt, got: cls_raw.storage.dtype() });
        }
        if anchors.storage.dtype() != CoreDType::F32 {
            return Err(Error::DTypeMismatch {
                op: OP,
                expected: CoreDType::F32,
                got: anchors.storage.dtype(),
            });
        }
        if let Some(iv) = &iou_raw
            && iv.storage.dtype() != box_dt
        {
            return Err(Error::DTypeMismatch { op: OP, expected: box_dt, got: iv.storage.dtype() });
        }
        if p.reg_max == 0 || p.num_classes == 0 {
            return Err(Error::InvalidArgument {
                op: OP,
                msg: format!("reg_max and num_classes must be non-zero ({p:?})"),
            });
        }
        let Some(box_ch) = p.reg_max.checked_mul(4) else {
            return Err(Error::InvalidShape {
                op: OP,
                shape: box_raw.shape().clone(),
                msg: format!("4 * reg_max overflows ({p:?})"),
            });
        };
        let [b, r, a] = *box_raw.shape().dims() else {
            return Err(Error::InvalidShape {
                op: OP,
                shape: box_raw.shape().clone(),
                msg: "expected [B, 4 * reg_max, A]".into(),
            });
        };
        if a == 0 || r != box_ch {
            return Err(Error::InvalidShape {
                op: OP,
                shape: box_raw.shape().clone(),
                msg: format!("expected [{b}, {box_ch}, A] with A > 0"),
            });
        }
        if cls_raw.shape().dims() != [b, p.num_classes, a] {
            return Err(Error::ShapeMismatch {
                op: OP,
                lhs: Shape::new(&[b, p.num_classes, a]),
                rhs: cls_raw.shape().clone(),
            });
        }
        if anchors.shape().dims() != [3, a] {
            return Err(Error::ShapeMismatch {
                op: OP,
                lhs: Shape::new(&[3, a]),
                rhs: anchors.shape().clone(),
            });
        }
        if let Some(iv) = &iou_raw
            && iv.shape().dims() != [b, 1, a]
        {
            return Err(Error::ShapeMismatch {
                op: OP,
                lhs: Shape::new(&[b, 1, a]),
                rhs: iv.shape().clone(),
            });
        }
        let words = vision::RECORD_WORDS
            .checked_mul(a)
            .and_then(|n| n.checked_add(1))
            .and_then(|row| b.checked_mul(row))
            .ok_or_else(|| Error::InvalidShape {
                op: OP,
                shape: box_raw.shape().clone(),
                msg: "candidate output size overflows".into(),
            })?;
        let ba = b.checked_mul(a).ok_or_else(|| Error::InvalidShape {
            op: OP,
            shape: box_raw.shape().clone(),
            msg: "batch * anchors overflows".into(),
        })?;
        let max_in = ba.checked_mul(p.num_classes.max(box_ch)).ok_or_else(|| Error::InvalidShape {
            op: OP,
            shape: box_raw.shape().clone(),
            msg: "head input size overflows".into(),
        })?;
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
        let cls_dt = check_norm_float(self, cls, op)?;
        let alpha_dt = check_norm_float(self, alpha_raw, op)?;
        let gate_dt = check_norm_float(self, gate_logit, op)?;
        if cls.shape().rank() != 4 {
            return Err(Error::InvalidShape {
                op,
                shape: cls.shape().clone(),
                msg: "expected NCHW [B, C, H, W]".into(),
            });
        }
        let cd = cls.shape().dims();
        let (b, c, h, w) = (cd[0], cd[1], cd[2], cd[3]);
        if alpha_raw.shape().dims() != [c] {
            return Err(Error::ShapeMismatch { op, lhs: Shape::new(&[c]), rhs: alpha_raw.shape().clone() });
        }
        if gate_logit.shape().dims() != [b, 1, h, w] {
            return Err(Error::ShapeMismatch {
                op,
                lhs: Shape::new(&[b, 1, h, w]),
                rhs: gate_logit.shape().clone(),
            });
        }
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
        let len = cls.layout.numel();
        let _p =
            profile::scope(|| format!("peak_suppress {}x{}x{}x{} {cls_dt:?}", cfg.b, cfg.c, cfg.h, cfg.w));
        self.alloc_wrap_nonempty(cls_dt, len, |out| {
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
        if grad.shape() != cls.shape() {
            return Err(Error::ShapeMismatch { op: OP, lhs: cls.shape().clone(), rhs: grad.shape().clone() });
        }
        let total = cls.layout.numel();
        let gate_n = gate_logit.layout.numel();
        let _p = profile::scope(|| {
            format!("peak_suppress_bwd {}x{}x{}x{} {cls_dt:?}/{grad_dt:?}", cfg.b, cfg.c, cfg.h, cfg.w)
        });
        let dc_buf = need[0].then(|| self.alloc(cls_dt, total)).transpose()?;
        let da_buf = need[1].then(|| self.alloc(CoreDType::F32, cfg.c)).transpose()?;
        let dg_buf = need[2].then(|| self.alloc(gate_dt, gate_n)).transpose()?;

        if need.iter().any(|&v| v) {
            let (cd, ad, gd, dyd) =
                (self.dense(&cls)?, self.dense(&alpha_raw)?, self.dense(&gate_logit)?, self.dense(&grad)?);
            peak_suppress::peak_suppress_backward(
                &self.ctx,
                cd.raw(),
                ad.raw(),
                gd.raw(),
                dyd.raw(),
                kdt(grad_dt),
                PeakSuppressGradOut {
                    d_cls: dc_buf.as_ref().map(|b| b.raw()),
                    d_alpha: da_buf.as_ref().map(|b| b.raw()),
                    d_gate: dg_buf.as_ref().map(|b| b.raw()),
                },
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
