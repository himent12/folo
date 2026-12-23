//! Candidate-first detection hooks (`conv2d_act_sites`, `detect_class_sites`, `detect_decode_sites`) for
//! [`GpuBackend`], plus the IoU-fused GPU helper [`detect_decode_sites_with_iou`].

use folo_core::backend::{ClassSites, Conv2dParams, SiteLevel, UnaryOp, View};
use folo_core::{DType as CoreDType, Error, Result, Storage, Tensor};

use super::convert::{Core, conv_act, elem, kdt, nchw};
use super::storage::Dense;
use super::{BACKEND_NAME, GpuBackend, context_for, tensor_from_buffer};
use crate::error::GpuError;
use crate::kernels::conv;
use crate::kernels::detect_sites::{
    self, DecodeIouLevel, DecodeLevel, HEADER_WORDS, RECORD_WORDS, SiteLists,
};
use crate::kernels::vision::{DETECT_STATS_ENTROPY, DETECT_STATS_MOMENTS, detect_record_words};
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
        let (xd, at) = self.conv_input_or_dense(&x, d.c_in * d.h * d.w)?;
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
        detect_sites::class_sites(
            &self.ctx,
            cd.raw(),
            &l,
            p.conf,
            kdt(cls.storage.dtype()),
            (sites.raw(), recs.raw(), field.raw(), mark.raw()),
        )
        .core()?;
        Ok((self.wrap(u, lens[0], sites), self.wrap(u, lens[1], recs), self.wrap(u, lens[2], field)))
    }

    pub(super) fn decode_sites(&self, levels: &[SiteLevel<'_>], reg_max: usize) -> Result<Storage> {
        let (dtype, b) = (levels[0].raw.storage.dtype(), levels[0].raw.shape().dims()[0]);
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

/// Decodes per-level candidate-first box logits into `U32 [B, 2 + W·Σ cap]` on a `folo-gpu` device,
/// packing optional inline DFL side moments (`DETECT_STATS_MOMENTS`) and/or mean 4-side Shannon entropy
/// (`DETECT_STATS_ENTROPY`) into each `detect_record_words(stats_mask)`-word record in one pass.
///
/// Returns `Ok(None)` when the device is not served by a `folo-gpu` context or lacks `shader-f16` for `F16`.
pub fn detect_decode_sites_with_stats(
    parts: &[(&Tensor, &Tensor, &Tensor, usize, f32, usize)],
    reg_max: usize,
    stats_mask: u32,
) -> Result<Option<Tensor>> {
    const OP: &str = "detect_decode_sites_with_stats";
    let inv_arg = |msg: String| Error::InvalidArgument { op: OP, msg };
    let inv_shape = |t: &Tensor, msg: String| Error::InvalidShape { op: OP, shape: t.shape().clone(), msg };
    let check_dt = |t: &Tensor, expected: CoreDType| -> Result<()> {
        if t.dtype() != expected {
            Err(Error::DTypeMismatch { op: OP, expected, got: t.dtype() })
        } else {
            Ok(())
        }
    };

    let Some(&(first, ..)) = parts.first() else { return Err(inv_arg("no levels given".into())) };
    if parts.len() > 32 {
        return Err(inv_arg("at most 32 levels supported".into()));
    }
    if reg_max == 0 {
        return Err(inv_arg("reg_max must be non-zero".into()));
    }
    if stats_mask > (DETECT_STATS_MOMENTS | DETECT_STATS_ENTROPY) {
        return Err(inv_arg(format!("invalid stats_mask {stats_mask}")));
    }
    let box_ch = reg_max
        .checked_mul(4)
        .ok_or_else(|| inv_shape(first, format!("4 * reg_max overflows (reg_max={reg_max})")))?;
    let (device, dtype) = (first.device(), first.dtype());
    if !matches!(dtype, CoreDType::F32 | CoreDType::F16) {
        return Err(Error::UnsupportedDType { op: OP, dtype });
    }
    let [b, _, _] = *first.dims() else {
        return Err(inv_shape(first, "box logits must be [B, 4·reg_max, cap]".into()));
    };

    let limit = || GpuError::Limit("detect_decode_sites_with_stats: level or output too large".into());
    let (mut slots, mut caps) = (0usize, Vec::with_capacity(parts.len()));
    for &(raw, sites, recs, width, _, _) in parts {
        for t in [raw, sites, recs] {
            t.dims()
                .iter()
                .try_fold(1u32, |n, &d| n.checked_mul(u32::try_from(d).ok()?))
                .ok_or_else(limit)?;
            if t.device() != device {
                return Err(Error::DeviceMismatch { op: OP, lhs: device, rhs: t.device() });
            }
        }
        check_dt(raw, dtype)?;
        check_dt(sites, CoreDType::U32)?;
        check_dt(recs, CoreDType::U32)?;
        let [sb, s1] = *sites.dims() else {
            return Err(inv_shape(sites, "sites must be [B, 1 + cap]".into()));
        };
        let cap = s1.saturating_sub(1);
        if sb != b || cap == 0 || width == 0 {
            return Err(inv_shape(sites, format!("sites must be [{b}, 1 + cap] with cap, width > 0")));
        }
        if raw.dims() != [b, box_ch, cap] {
            return Err(inv_shape(raw, format!("box logits must be [{b}, {box_ch}, {cap}]")));
        }
        if cap.checked_mul(2).is_none_or(|c2| recs.dims() != [b, c2]) {
            return Err(inv_shape(recs, format!("records must be [{b}, 2 * {cap}]")));
        }
        slots = slots.checked_add(cap).ok_or_else(|| inv_shape(sites, "total site slots overflow".into()))?;
        caps.push(cap);
    }

    let Some(ctx) = context_for(device) else { return Ok(None) };
    if dtype == CoreDType::F16 && !ctx.caps().shader_f16 {
        return Ok(None);
    }
    let rec_words = detect_record_words(stats_mask);
    let words = rec_words.checked_mul(slots).and_then(|n| HEADER_WORDS.checked_add(n));
    let total_len = words.and_then(|w| b.checked_mul(w));
    let (words, out_bytes) = match (words, total_len) {
        (Some(w), Some(tot)) if w.max(tot) <= u32::MAX as usize => {
            match elem(CoreDType::U32).buffer_bytes(tot) {
                Ok(bytes) if stats_mask == 0 || super::vision::storage_fits(&ctx, bytes) => (w, bytes),
                _ if stats_mask != 0 => return Ok(None),
                Err(e) => return Err(e.into()),
                Ok(bytes) => (w, bytes),
            }
        }
        _ if stats_mask != 0 => return Ok(None),
        (None, _) | (_, None) => return Err(inv_shape(first, "candidate output size overflows".into())),
        (Some(_), Some(_)) => return Err(limit().into()),
    };
    if stats_mask != 0 {
        for &(raw, sites, recs, ..) in parts {
            for t in [raw, sites, recs] {
                let Ok(bytes) = elem(t.dtype()).buffer_bytes(t.numel()) else { return Ok(None) };
                if !super::vision::storage_fits(&ctx, bytes) {
                    return Ok(None);
                }
            }
        }
    }

    let _p = profile::scope(|| format!("detect_decode_sites {b}x{slots} rm={reg_max} stats={stats_mask}"));
    let backend = GpuBackend::new(ctx, device);
    let all_inputs: Vec<&Tensor> =
        parts.iter().flat_map(|&(raw, sites, recs, ..)| [raw, sites, recs]).collect();
    let out = Tensor::with_views(&all_inputs, |views| -> Result<crate::pool::GpuBuffer> {
        let mut dense_bufs = Vec::with_capacity(parts.len());
        for chunk in views.as_chunks::<3>().0 {
            for v in chunk {
                backend.check_fits(v, OP)?;
            }
            dense_bufs.push([
                backend.dense(&chunk[0])?,
                backend.dense(&chunk[1])?,
                backend.dense(&chunk[2])?,
            ]);
        }
        let dl: Vec<_> = dense_bufs
            .iter()
            .zip(parts)
            .zip(caps)
            .map(|(([raw, sites, recs], &(_, _, _, w, stride, start)), cap)| DecodeLevel {
                raw: raw.raw(),
                sites: sites.raw(),
                recs: recs.raw(),
                cap,
                w,
                stride,
                start,
            })
            .collect();
        let out = backend.ctx.alloc(out_bytes.max(4)).core()?;
        detect_sites::decode_sites_with_stats(
            &backend.ctx,
            &dl,
            b,
            reg_max,
            stats_mask,
            kdt(dtype),
            out.raw(),
        )
        .core()?;
        Ok(out)
    })?;
    Ok(Some(tensor_from_buffer(device, CoreDType::U32, [b, words], out)?))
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
///   duplicating the logits when selecting the first maximum of the fused scores.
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
    detect_decode_sites_with_iou_stats(parts, ious, classes, reg_max, conf, alpha, 0)
}

/// Like [`detect_decode_sites_with_iou`], packing optional inline DFL side moments (`DETECT_STATS_MOMENTS`)
/// and/or mean 4-side Shannon entropy (`DETECT_STATS_ENTROPY`) into each `detect_record_words(stats_mask)`-word
/// record (`U32 [B, 2 + W·Σ cap]`) in one pass.
pub fn detect_decode_sites_with_iou_stats(
    parts: &[(&Tensor, &Tensor, &Tensor, usize, f32, usize)],
    ious: &[&Tensor],
    classes: &[&Tensor],
    reg_max: usize,
    conf: f32,
    alpha: f32,
    stats_mask: u32,
) -> Result<Option<Tensor>> {
    const OP: &str = "detect_decode_sites_with_iou";
    let inv_arg = |msg: String| Error::InvalidArgument { op: OP, msg };
    let inv_shape = |t: &Tensor, msg: String| Error::InvalidShape { op: OP, shape: t.shape().clone(), msg };
    let check_dt = |t: &Tensor, expected: CoreDType| -> Result<()> {
        if t.dtype() != expected {
            Err(Error::DTypeMismatch { op: OP, expected, got: t.dtype() })
        } else {
            Ok(())
        }
    };

    let Some(&(first, ..)) = parts.first() else { return Err(inv_arg("no levels given".into())) };
    if parts.len() > 32 {
        return Err(inv_arg("at most 32 levels supported".into()));
    }
    if ious.len() != parts.len() || classes.len() != parts.len() {
        return Err(inv_arg(format!(
            "level count mismatch: {} parts, {} ious, {} classes",
            parts.len(),
            ious.len(),
            classes.len()
        )));
    }
    if !alpha.is_finite() || !(0.0..=1.0).contains(&alpha) {
        return Err(inv_arg(format!("alpha must be in 0..=1, got {alpha}")));
    }
    if reg_max == 0 {
        return Err(inv_arg("reg_max must be non-zero".into()));
    }
    if stats_mask > (DETECT_STATS_MOMENTS | DETECT_STATS_ENTROPY) {
        return Err(inv_arg(format!("invalid stats_mask {stats_mask}")));
    }
    let box_ch = reg_max
        .checked_mul(4)
        .ok_or_else(|| inv_shape(first, format!("4 * reg_max overflows (reg_max={reg_max})")))?;
    let (device, dtype) = (first.device(), first.dtype());
    if !matches!(dtype, CoreDType::F32 | CoreDType::F16) {
        return Err(Error::UnsupportedDType { op: OP, dtype });
    }
    let [b, _, _] = *first.dims() else {
        return Err(inv_shape(first, "box logits must be [B, 4·reg_max, cap]".into()));
    };

    let limit = || GpuError::Limit("detect_decode_sites_with_iou: level or output too large".into());
    let (mut slots, mut meta) = (0usize, Vec::with_capacity(parts.len()));
    for ((&(raw, sites, recs, width, _, start), &iou), &cls) in parts.iter().zip(ious).zip(classes) {
        for t in [raw, sites, recs, iou, cls] {
            t.dims()
                .iter()
                .try_fold(1u32, |n, &d| n.checked_mul(u32::try_from(d).ok()?))
                .ok_or_else(limit)?;
            if t.device() != device {
                return Err(Error::DeviceMismatch { op: OP, lhs: device, rhs: t.device() });
            }
        }
        for t in [raw, iou, cls] {
            check_dt(t, dtype)?;
        }
        for t in [sites, recs] {
            check_dt(t, CoreDType::U32)?;
        }
        let [sb, s1] = *sites.dims() else {
            return Err(inv_shape(sites, "sites must be [B, 1 + cap]".into()));
        };
        let cap = s1.saturating_sub(1);
        if sb != b || cap == 0 {
            return Err(inv_shape(sites, format!("sites must be [{b}, 1 + cap] with cap > 0")));
        }
        if raw.dims() != [b, box_ch, cap] {
            return Err(inv_shape(raw, format!("box logits must be [{b}, {box_ch}, {cap}]")));
        }
        if cap.checked_mul(2).is_none_or(|c2| recs.dims() != [b, c2]) {
            return Err(inv_shape(recs, format!("records must be [{b}, 2 * {cap}]")));
        }
        if iou.dims() != [b, 1, cap] {
            return Err(inv_shape(iou, format!("iou logits must be [{b}, 1, {cap}]")));
        }
        if width == 0 {
            return Err(inv_arg("level width must be non-zero".into()));
        }
        let (nc, hw) = match *cls.dims() {
            [cb, nc, h, w] if cb == b && nc > 0 && h > 0 && w == width => {
                (nc, h.checked_mul(w).ok_or_else(|| inv_shape(cls, "level spatial size overflows".into()))?)
            }
            [cb, nc, hw] if cb == b && nc > 0 && hw > 0 && hw.is_multiple_of(width) => (nc, hw),
            _ => {
                return Err(inv_shape(
                    cls,
                    format!("classes must be [{b}, nc, H, {width}] or [{b}, nc, H*{width}] with nc, H > 0"),
                ));
            }
        };
        slots = slots.checked_add(cap).ok_or_else(|| inv_shape(sites, "total site slots overflow".into()))?;
        if start.checked_add(hw - 1).is_none_or(|last| last > u32::MAX as usize) {
            return Err(limit().into());
        }
        meta.push((cap, hw, nc));
    }

    let Some(ctx) = context_for(device) else { return Ok(None) };
    if ctx.caps().max_storage_buffers < 6
        || (dtype == CoreDType::F16 && !ctx.caps().shader_f16)
        || alpha >= 1.0
    {
        return Ok(None);
    }
    let rec_words = detect_record_words(stats_mask);
    let words = rec_words.checked_mul(slots).and_then(|n| HEADER_WORDS.checked_add(n));
    let total_len = words.and_then(|w| b.checked_mul(w));
    let (words, out_bytes) = match (words, total_len) {
        (Some(w), Some(tot)) if w.max(tot) <= u32::MAX as usize => {
            match elem(CoreDType::U32).buffer_bytes(tot) {
                Ok(bytes) if stats_mask == 0 || super::vision::storage_fits(&ctx, bytes) => (w, bytes),
                _ if stats_mask != 0 => return Ok(None),
                Err(e) => return Err(e.into()),
                Ok(bytes) => (w, bytes),
            }
        }
        _ if stats_mask != 0 => return Ok(None),
        (None, _) | (_, None) => return Err(inv_shape(first, "candidate output size overflows".into())),
        (Some(_), Some(_)) => return Err(limit().into()),
    };
    if stats_mask != 0 {
        for ((&(raw, sites, recs, ..), &iou), &cls) in parts.iter().zip(ious).zip(classes) {
            for t in [raw, sites, recs, iou, cls] {
                let Ok(bytes) = elem(t.dtype()).buffer_bytes(t.numel()) else { return Ok(None) };
                if !super::vision::storage_fits(&ctx, bytes) {
                    return Ok(None);
                }
            }
        }
    }

    let _p =
        profile::scope(|| format!("detect_decode_sites_iou {b}x{slots} rm={reg_max} stats={stats_mask}"));
    let backend = GpuBackend::new(ctx, device);
    let all_inputs: Vec<&Tensor> = parts
        .iter()
        .zip(ious)
        .zip(classes)
        .flat_map(|((&(raw, sites, recs, ..), &iou), &cls)| [raw, sites, recs, iou, cls])
        .collect();
    let out = Tensor::with_views(&all_inputs, |views| -> Result<crate::pool::GpuBuffer> {
        let mut dense_bufs = Vec::with_capacity(parts.len());
        for chunk in views.as_chunks::<5>().0 {
            for v in chunk {
                backend.check_fits(v, OP)?;
            }
            dense_bufs.push([
                backend.dense(&chunk[0])?,
                backend.dense(&chunk[1])?,
                backend.dense(&chunk[2])?,
                backend.dense(&chunk[3])?,
                backend.dense(&chunk[4])?,
            ]);
        }
        let dl: Vec<_> = dense_bufs
            .iter()
            .zip(parts)
            .zip(meta)
            .map(|(([raw, sites, recs, iou, cls], &(_, _, _, w, stride, start)), (cap, hw, nc))| {
                DecodeIouLevel {
                    raw: raw.raw(),
                    sites: sites.raw(),
                    recs: recs.raw(),
                    iou: iou.raw(),
                    cls: cls.raw(),
                    cap,
                    w,
                    hw,
                    nc,
                    stride,
                    start,
                }
            })
            .collect();
        let out = backend.ctx.alloc(out_bytes.max(4)).core()?;
        detect_sites::decode_sites_with_iou_stats(
            &backend.ctx,
            &dl,
            b,
            reg_max,
            conf,
            alpha,
            stats_mask,
            kdt(dtype),
            out.raw(),
        )
        .core()?;
        Ok(out)
    })?;
    Ok(Some(tensor_from_buffer(device, CoreDType::U32, [b, words], out)?))
}
