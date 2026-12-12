//! Candidate-first detection hooks (`conv2d_act_sites`, `detect_class_sites`, `detect_decode_sites`) for
//! [`GpuBackend`], plus the IoU-fused GPU helper [`detect_decode_sites_with_iou`].

use folo_core::backend::{ClassSites, Conv2dParams, SiteLevel, UnaryOp, View};
use folo_core::{DType as CoreDType, Error, Result, Storage, Tensor};

use super::convert::{Core, conv_act, elem, kdt, nchw};
use super::encode::conv_input;
use super::storage::Dense;
use super::{BACKEND_NAME, GpuBackend, context_for, tensor_from_buffer};
use crate::error::GpuError;
use crate::kernels::conv::{self, ConvInput};
use crate::kernels::detect_sites::{
    self, DecodeIouLevel, DecodeLevel, HEADER_WORDS, RECORD_WORDS, SiteLists,
};
use crate::profile;

impl GpuBackend {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn sites_conv(
        &self,
        x: View<'_>,
        w: View<'_>,
        bias: Option<View<'_>>,
        p: &Conv2dParams,
        act: Option<UnaryOp>,
        sites: View<'_>,
        to_map: bool,
    ) -> Result<Storage> {
        let unsupported = || Error::NotSupported { op: "conv2d_act_sites", backend: BACKEND_NAME };
        let dtype = x.storage.dtype();
        let mut d = self.conv_desc(x.shape(), w.shape(), p, dtype);
        d.act = conv_act(act).ok_or_else(unsupported)?;
        if d.groups != 1 || d.n > 65535 {
            return Err(unsupported());
        }
        let (oh, ow) = d.output().core()?;
        let cap = sites.shape().dims()[1] - 1;
        let (xd, at) = match conv_input(&x) {
            Some(at) => (Dense::Borrowed(self.buf(&x)?), at),
            None => (self.dense(&x)?, ConvInput { offset: 0, n_stride: d.c_in * d.h * d.w }),
        };
        let (wd, sd, bd) = (self.dense(&w)?, self.dense(&sites)?, self.dense_opt(&bias)?);
        let len = d.n * d.c_out * cap;
        let out = self.alloc(dtype, len)?;
        match conv::conv2d_sites(
            &self.ctx,
            &d,
            (xd.raw(), at),
            wd.raw(),
            bd.as_ref().map(Dense::raw),
            sd.raw(),
            cap,
            out.raw(),
        ) {
            Err(GpuError::Unsupported(_)) => return Err(unsupported()),
            r => r.core()?,
        }
        if !to_map {
            return Ok(self.wrap(dtype, len, out));
        }
        let full = d.n * d.c_out * oh * ow;
        let map = self.alloc(dtype, full)?;
        detect_sites::scatter_sites(
            &self.ctx,
            out.raw(),
            sd.raw(),
            map.raw(),
            (d.n, d.c_out, cap, oh * ow),
            kdt(dtype),
        )
        .core()?;
        Ok(self.wrap(dtype, full, map))
    }

    pub(super) fn class_sites(&self, cls: View<'_>, p: &ClassSites) -> Result<(Storage, Storage, Storage)> {
        let (b, nc, h, w) = nchw(cls.shape());
        let (cap, fcap) = (p.cap, (9 * p.cap).min(h * w));
        let l = SiteLists { b, h, w, nc, cap, fcap };
        let cd = self.dense(&cls)?;
        let u = CoreDType::U32;
        let lens = [b * (1 + cap), b * 2 * cap, b * (1 + fcap)];
        let [sites, recs, field] =
            [self.alloc(u, lens[0])?, self.alloc(u, lens[1])?, self.alloc(u, lens[2])?];
        let mark = self.alloc(u, b * h * w)?;
        let bufs = (sites.raw(), recs.raw(), field.raw(), mark.raw());
        detect_sites::class_sites(&self.ctx, cd.raw(), &l, p.conf, kdt(cls.storage.dtype()), bufs).core()?;
        Ok((self.wrap(u, lens[0], sites), self.wrap(u, lens[1], recs), self.wrap(u, lens[2], field)))
    }

    pub(super) fn decode_sites(&self, levels: &[SiteLevel<'_>], reg_max: usize) -> Result<Storage> {
        let dtype = levels[0].raw.storage.dtype();
        let b = levels[0].raw.shape().dims()[0];
        let dense = levels
            .iter()
            .map(|l| Ok((self.dense(&l.raw)?, self.dense(&l.sites)?, self.dense(&l.recs)?)))
            .collect::<Result<Vec<_>>>()?;
        let dl: Vec<DecodeLevel<'_>> = levels
            .iter()
            .zip(&dense)
            .map(|(l, (raw, sites, recs))| DecodeLevel {
                raw: raw.raw(),
                sites: sites.raw(),
                recs: recs.raw(),
                cap: l.sites.shape().dims()[1] - 1,
                w: l.width,
                stride: l.stride,
                start: l.start,
            })
            .collect();
        let len = b * (HEADER_WORDS + RECORD_WORDS * dl.iter().map(|l| l.cap).sum::<usize>());
        let out = self.alloc(CoreDType::U32, len)?;
        detect_sites::decode_sites(&self.ctx, &dl, b, reg_max, kdt(dtype), out.raw()).core()?;
        Ok(self.wrap(CoreDType::U32, len, out))
    }
}

struct LevelMeta {
    cap: usize,
    hw: usize,
    nc: usize,
}

/// Decodes per-level candidate-first box logits with fused IoU score modulation and post-fusion strict
/// filtering (`score > conf`) into `U32 [B, 2 + 7·Σ cap]` on a `folo-gpu` device.
///
/// Each element of `parts` is `(raw, sites, recs, width, stride, start)` matching
/// [`Tensor::detect_decode_sites`]:
/// - `raw`: `[B, 4·reg_max, cap]` (`F32` or `F16`)
/// - `sites`: `[B, 1 + cap]` (`U32`)
/// - `recs`: `[B, 2·cap]` (`U32`)
/// - `ious[l]`: `[B, 1, cap]` (same float dtype as `raw`)
/// - `classes[l]`: `[B, nc, H, W]` (or `[B, nc, H·W]`, same float dtype as `raw`), read in place without
///   duplicating class logits for exact post-fusion first-class tie-break rescans.
///
/// Pass the `sites` and `recs` generated from the corresponding `classes` by [`Tensor::detect_class_sites`].
/// Its prefilter must admit every site that could pass after fusion. For a positive floor and
/// `0 < alpha < 1`, leave rounding headroom below `conf.powf(1.0 / (1.0 - alpha))`.
///
/// Uses the exact same `F32` `sigmoid_f`, `fuse_cls_iou_f`, DFL decode, tie-breaking, and NaN semantics as
/// `detect.wgsl` ([`Tensor::detect_candidates_with_iou`]).
///
/// Returns `Ok(None)` when the device is not served by a `folo-gpu` context, lacks 6 storage buffers or
/// `shader-f16` for `F16` inputs, or when `alpha == 1.0` (which ignores class logits including
/// `CLS[c=0] == NaN` and must fall back to the dense `detect_candidates_with_iou` path).
pub fn detect_decode_sites_with_iou(
    parts: &[(&Tensor, &Tensor, &Tensor, usize, f32, usize)],
    ious: &[&Tensor],
    classes: &[&Tensor],
    reg_max: usize,
    conf: f32,
    alpha: f32,
) -> Result<Option<Tensor>> {
    const OP: &str = "detect_decode_sites_with_iou";
    let Some(&(first, ..)) = parts.first() else {
        return Err(Error::InvalidArgument { op: OP, msg: "no levels given".into() });
    };
    if parts.len() > 32 {
        return Err(Error::InvalidArgument { op: OP, msg: "at most 32 levels supported".into() });
    }
    if ious.len() != parts.len() || classes.len() != parts.len() {
        return Err(Error::InvalidArgument {
            op: OP,
            msg: format!(
                "level count mismatch: {} parts, {} ious, {} classes",
                parts.len(),
                ious.len(),
                classes.len()
            ),
        });
    }
    if !alpha.is_finite() || !(0.0..=1.0).contains(&alpha) {
        return Err(Error::InvalidArgument { op: OP, msg: format!("alpha must be in 0..=1, got {alpha}") });
    }
    if reg_max == 0 {
        return Err(Error::InvalidArgument { op: OP, msg: "reg_max must be non-zero".into() });
    }
    let Some(box_ch) = reg_max.checked_mul(4) else {
        return Err(Error::InvalidShape {
            op: OP,
            shape: first.shape().clone(),
            msg: format!("4 * reg_max overflows (reg_max={reg_max})"),
        });
    };
    let device = first.device();
    let dtype = first.dtype();
    if !matches!(dtype, CoreDType::F32 | CoreDType::F16) {
        return Err(Error::UnsupportedDType { op: OP, dtype });
    }
    let [b, _, _] = *first.dims() else {
        return Err(Error::InvalidShape {
            op: OP,
            shape: first.shape().clone(),
            msg: "box logits must be [B, 4·reg_max, cap]".into(),
        });
    };

    let limit = || GpuError::Limit("detect_decode_sites_with_iou: level or output too large".into());
    let mut slots = 0usize;
    let mut meta = Vec::with_capacity(parts.len());
    for ((&(raw, sites, recs, width, _, start), &iou), &cls) in parts.iter().zip(ious).zip(classes) {
        for t in [raw, sites, recs, iou, cls] {
            // Reject oversized broadcast views before gathering or allocating GPU storage.
            t.dims()
                .iter()
                .try_fold(1u32, |n, &d| n.checked_mul(u32::try_from(d).ok()?))
                .ok_or_else(limit)?;
            if t.device() != device {
                return Err(Error::DeviceMismatch { op: OP, lhs: device, rhs: t.device() });
            }
        }
        for t in [raw, iou, cls] {
            if t.dtype() != dtype {
                return Err(Error::DTypeMismatch { op: OP, expected: dtype, got: t.dtype() });
            }
        }
        for t in [sites, recs] {
            if t.dtype() != CoreDType::U32 {
                return Err(Error::DTypeMismatch { op: OP, expected: CoreDType::U32, got: t.dtype() });
            }
        }
        let [sb, s1] = *sites.dims() else {
            return Err(Error::InvalidShape {
                op: OP,
                shape: sites.shape().clone(),
                msg: "sites must be [B, 1 + cap]".into(),
            });
        };
        let cap = s1.saturating_sub(1);
        if sb != b || cap == 0 {
            return Err(Error::InvalidShape {
                op: OP,
                shape: sites.shape().clone(),
                msg: format!("sites must be [{b}, 1 + cap] with cap > 0"),
            });
        }
        if raw.dims() != [b, box_ch, cap] {
            return Err(Error::InvalidShape {
                op: OP,
                shape: raw.shape().clone(),
                msg: format!("box logits must be [{b}, {box_ch}, {cap}]"),
            });
        }
        if cap.checked_mul(2).is_none_or(|c2| recs.dims() != [b, c2]) {
            return Err(Error::InvalidShape {
                op: OP,
                shape: recs.shape().clone(),
                msg: format!("records must be [{b}, 2 * {cap}]"),
            });
        }
        if iou.dims() != [b, 1, cap] {
            return Err(Error::InvalidShape {
                op: OP,
                shape: iou.shape().clone(),
                msg: format!("iou logits must be [{b}, 1, {cap}]"),
            });
        }
        if width == 0 {
            return Err(Error::InvalidArgument { op: OP, msg: "level width must be non-zero".into() });
        }
        let (nc, hw) = match *cls.dims() {
            [cb, nc, h, w] if cb == b && nc > 0 && h > 0 && w == width => {
                let hw = h.checked_mul(w).ok_or_else(|| Error::InvalidShape {
                    op: OP,
                    shape: cls.shape().clone(),
                    msg: "level spatial size overflows".into(),
                })?;
                (nc, hw)
            }
            [cb, nc, hw] if cb == b && nc > 0 && hw > 0 && hw.is_multiple_of(width) => (nc, hw),
            _ => {
                return Err(Error::InvalidShape {
                    op: OP,
                    shape: cls.shape().clone(),
                    msg: format!(
                        "classes must be [{b}, nc, H, {width}] or [{b}, nc, H*{width}] with nc, H > 0"
                    ),
                });
            }
        };
        slots = slots.checked_add(cap).ok_or_else(|| Error::InvalidShape {
            op: OP,
            shape: sites.shape().clone(),
            msg: "total site slots overflow".into(),
        })?;
        if start.checked_add(hw - 1).is_none_or(|last| last > u32::MAX as usize) {
            return Err(limit().into());
        }
        meta.push(LevelMeta { cap, hw, nc });
    }

    let Some(ctx) = context_for(device) else {
        return Ok(None);
    };
    if ctx.caps().max_storage_buffers < 6
        || (dtype == CoreDType::F16 && !ctx.caps().shader_f16)
        || alpha >= 1.0
    {
        return Ok(None);
    }

    let words =
        RECORD_WORDS.checked_mul(slots).and_then(|n| HEADER_WORDS.checked_add(n)).ok_or_else(|| {
            Error::InvalidShape {
                op: OP,
                shape: first.shape().clone(),
                msg: "candidate output size overflows".into(),
            }
        })?;
    let total_len = b.checked_mul(words).ok_or_else(|| Error::InvalidShape {
        op: OP,
        shape: first.shape().clone(),
        msg: "candidate output size overflows".into(),
    })?;
    if words.max(total_len) > u32::MAX as usize {
        return Err(limit().into());
    }

    let _p = profile::scope(|| format!("detect_decode_sites_iou {b}x{slots} rm={reg_max}"));
    let backend = GpuBackend::new(ctx, device);
    // Tensor::with_view lends a storage only for the callback. Hold pooled gathers until dispatch,
    // while the original tensor references already keep the contiguous inputs alive.
    let mut gathers = Vec::new();
    let mut buffer = |t: &Tensor| {
        t.with_view(|v| -> Result<wgpu::Buffer> {
            if !v.layout.fits(v.storage.len()) {
                return Err(Error::InvalidShape {
                    op: OP,
                    shape: v.layout.shape().clone(),
                    msg: "layout reaches outside storage".into(),
                });
            }
            match backend.dense(&v)? {
                Dense::Borrowed(buf) => Ok(buf.clone()),
                Dense::Owned(buf) => {
                    let raw = buf.raw().clone();
                    gathers.push(buf);
                    Ok(raw)
                }
            }
        })
    };
    let buffers = parts
        .iter()
        .zip(ious)
        .zip(classes)
        .map(|((&(raw, sites, recs, ..), &iou), &cls)| {
            Ok([buffer(raw)?, buffer(sites)?, buffer(recs)?, buffer(iou)?, buffer(cls)?])
        })
        .collect::<Result<Vec<_>>>()?;
    let dl: Vec<_> = buffers
        .iter()
        .zip(parts)
        .zip(meta)
        .map(|(([raw, sites, recs, iou, cls], &(_, _, _, w, stride, start)), m)| DecodeIouLevel {
            raw,
            sites,
            recs,
            iou,
            cls,
            cap: m.cap,
            w,
            hw: m.hw,
            nc: m.nc,
            stride,
            start,
        })
        .collect();
    let ctx = &backend.ctx;
    let out_bytes = elem(CoreDType::U32).buffer_bytes(total_len).core()?.max(4);
    let out = ctx.alloc(out_bytes).core()?;
    detect_sites::decode_sites_with_iou(ctx, &dl, b, reg_max, conf, alpha, kdt(dtype), out.raw()).core()?;
    Ok(Some(tensor_from_buffer(device, CoreDType::U32, [b, words], out)?))
}
