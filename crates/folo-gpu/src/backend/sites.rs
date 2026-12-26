//! Candidate-first detection hooks (`conv2d_act_sites`, `detect_class_sites`, `detect_decode_sites`) for
//! [`GpuBackend`], plus the IoU-fused GPU helper [`detect_decode_sites_with_iou`].

use folo_core::backend::{ClassSites, Conv2dParams, SiteLevel, UnaryOp, View};
use folo_core::{DType as CoreDType, Device, Error, Result, Storage, Tensor};

use super::convert::{Core, conv_act, kdt, nchw};
use super::storage::Dense;
use super::validate::{
    check_device_eq, check_dtype_eq, check_stats_mask, check_unit_alpha, ctx_ready, detect_output_plan,
};
use super::{BACKEND_NAME, GpuBackend, tensor_from_buffer};
use crate::context::GpuContext;
use crate::error::GpuError;
use crate::kernels::conv;
use crate::kernels::detect_sites::{
    self, DecodeIouLevel, DecodeLevel, HEADER_WORDS, RECORD_WORDS, SiteLists,
};
use crate::pool::GpuBuffer;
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

type SitePart<'a> = (&'a Tensor, &'a Tensor, &'a Tensor, usize, f32, usize);

struct SitesHeader<'a> {
    first: &'a Tensor,
    device: Device,
    dtype: CoreDType,
    batch: usize,
    box_ch: usize,
}

fn inv_site_shape(op: &'static str, t: &Tensor, msg: impl Into<String>) -> Error {
    Error::InvalidShape { op, shape: t.shape().clone(), msg: msg.into() }
}

fn validate_sites_header<'a>(
    op: &'static str,
    parts: &'a [SitePart<'a>],
    iou_args: Option<(&[&Tensor], &[&Tensor], f32)>,
    reg_max: usize,
    stats_mask: u32,
) -> Result<SitesHeader<'a>> {
    let inv_arg = |msg: String| Error::InvalidArgument { op, msg };
    let Some(&(first, ..)) = parts.first() else { return Err(inv_arg("no levels given".into())) };
    if parts.len() > 32 {
        return Err(inv_arg("at most 32 levels supported".into()));
    }
    if let Some((ious, classes, alpha)) = iou_args {
        if ious.len() != parts.len() || classes.len() != parts.len() {
            return Err(inv_arg(format!(
                "level count mismatch: {} parts, {} ious, {} classes",
                parts.len(),
                ious.len(),
                classes.len()
            )));
        }
        check_unit_alpha(op, "alpha", alpha)?;
    }
    if reg_max == 0 {
        return Err(inv_arg("reg_max must be non-zero".into()));
    }
    check_stats_mask(op, stats_mask)?;
    let box_ch = reg_max
        .checked_mul(4)
        .ok_or_else(|| inv_site_shape(op, first, format!("4 * reg_max overflows (reg_max={reg_max})")))?;
    let (device, dtype) = (first.device(), first.dtype());
    if !matches!(dtype, CoreDType::F32 | CoreDType::F16) {
        return Err(Error::UnsupportedDType { op, dtype });
    }
    let [batch, _, _] = *first.dims() else {
        return Err(inv_site_shape(op, first, "box logits must be [B, 4·reg_max, cap]"));
    };
    Ok(SitesHeader { first, device, dtype, batch, box_ch })
}

fn validate_site_level_base(
    op: &'static str,
    hdr: &SitesHeader<'_>,
    (raw, sites, recs, width): (&Tensor, &Tensor, &Tensor, usize),
    extra: &[&Tensor],
    check_width_in_sites: bool,
    limit_msg: &'static str,
) -> Result<usize> {
    for t in [raw, sites, recs].into_iter().chain(extra.iter().copied()) {
        t.dims()
            .iter()
            .try_fold(1u32, |n, &d| n.checked_mul(u32::try_from(d).ok()?))
            .ok_or_else(|| GpuError::Limit(limit_msg.into()))?;
        check_device_eq(op, hdr.device, t.device())?;
    }
    for t in [raw].into_iter().chain(extra.iter().copied()) {
        check_dtype_eq(op, hdr.dtype, t.dtype())?;
    }
    check_dtype_eq(op, CoreDType::U32, sites.dtype())?;
    check_dtype_eq(op, CoreDType::U32, recs.dtype())?;
    let [sb, s1] = *sites.dims() else {
        return Err(inv_site_shape(op, sites, "sites must be [B, 1 + cap]"));
    };
    let cap = s1.saturating_sub(1);
    if sb != hdr.batch || cap == 0 || (check_width_in_sites && width == 0) {
        let msg = if check_width_in_sites {
            format!("sites must be [{}, 1 + cap] with cap, width > 0", hdr.batch)
        } else {
            format!("sites must be [{}, 1 + cap] with cap > 0", hdr.batch)
        };
        return Err(inv_site_shape(op, sites, msg));
    }
    if raw.dims() != [hdr.batch, hdr.box_ch, cap] {
        return Err(inv_site_shape(
            op,
            raw,
            format!("box logits must be [{}, {}, {cap}]", hdr.batch, hdr.box_ch),
        ));
    }
    if cap.checked_mul(2).is_none_or(|c2| recs.dims() != [hdr.batch, c2]) {
        return Err(inv_site_shape(op, recs, format!("records must be [{}, 2 * {cap}]", hdr.batch)));
    }
    Ok(cap)
}

#[allow(clippy::too_many_arguments)]
fn run_sites_decode<const K: usize>(
    hdr: &SitesHeader<'_>,
    op: &'static str,
    limit_msg: &'static str,
    min_bufs: u32,
    slots: usize,
    stats_mask: u32,
    inputs: &[&Tensor],
    dispatch: impl FnOnce(&GpuContext, &[[Dense<'_>; K]], &wgpu::Buffer) -> std::result::Result<(), GpuError>,
) -> Result<Option<Tensor>> {
    let Some(ctx) = ctx_ready(hdr.device, min_bufs, hdr.dtype == CoreDType::F16) else { return Ok(None) };
    let Some((words, out_bytes)) = detect_output_plan(
        &ctx,
        op,
        hdr.first.shape(),
        limit_msg,
        hdr.batch,
        slots,
        HEADER_WORDS,
        0,
        true,
        stats_mask,
        inputs,
    )?
    else {
        return Ok(None);
    };
    let backend = GpuBackend::new(ctx, hdr.device);
    let out = Tensor::with_views(inputs, |views| -> Result<GpuBuffer> {
        for v in views {
            backend.check_fits(v, op)?;
        }
        let dense = views.iter().map(|v| backend.dense(v)).collect::<Result<Vec<_>>>()?;
        let out = backend.ctx.alloc(out_bytes.max(4)).core()?;
        dispatch(&backend.ctx, dense.as_chunks::<K>().0, out.raw()).core()?;
        Ok(out)
    })?;
    Ok(Some(tensor_from_buffer(hdr.device, CoreDType::U32, [hdr.batch, words], out)?))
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
    const LIMIT_MSG: &str = "detect_decode_sites_with_stats: level or output too large";
    let hdr = validate_sites_header(OP, parts, None, reg_max, stats_mask)?;

    let (mut slots, mut caps) = (0usize, Vec::with_capacity(parts.len()));
    for &(raw, sites, recs, width, _, _) in parts {
        let cap = validate_site_level_base(OP, &hdr, (raw, sites, recs, width), &[], true, LIMIT_MSG)?;
        slots =
            slots.checked_add(cap).ok_or_else(|| inv_site_shape(OP, sites, "total site slots overflow"))?;
        caps.push(cap);
    }

    let all_inputs: Vec<&Tensor> =
        parts.iter().flat_map(|&(raw, sites, recs, ..)| [raw, sites, recs]).collect();
    let _p = profile::scope(|| {
        format!("detect_decode_sites {}x{slots} rm={reg_max} stats={stats_mask}", hdr.batch)
    });
    run_sites_decode::<3>(&hdr, OP, LIMIT_MSG, 0, slots, stats_mask, &all_inputs, |ctx, chunks, out| {
        let dl: Vec<_> = chunks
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
        detect_sites::decode_sites_with_stats(ctx, &dl, hdr.batch, reg_max, stats_mask, kdt(hdr.dtype), out)
    })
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
    const LIMIT_MSG: &str = "detect_decode_sites_with_iou: level or output too large";
    let hdr = validate_sites_header(OP, parts, Some((ious, classes, alpha)), reg_max, stats_mask)?;

    let (mut slots, mut meta) = (0usize, Vec::with_capacity(parts.len()));
    for ((&(raw, sites, recs, width, _, start), &iou), &cls) in parts.iter().zip(ious).zip(classes) {
        let cap =
            validate_site_level_base(OP, &hdr, (raw, sites, recs, width), &[iou, cls], false, LIMIT_MSG)?;
        if iou.dims() != [hdr.batch, 1, cap] {
            return Err(inv_site_shape(OP, iou, format!("iou logits must be [{}, 1, {cap}]", hdr.batch)));
        }
        if width == 0 {
            return Err(Error::InvalidArgument { op: OP, msg: "level width must be non-zero".into() });
        }
        let (nc, hw) = match *cls.dims() {
            [cb, nc, h, w] if cb == hdr.batch && nc > 0 && h > 0 && w == width => (
                nc,
                h.checked_mul(w).ok_or_else(|| inv_site_shape(OP, cls, "level spatial size overflows"))?,
            ),
            [cb, nc, hw] if cb == hdr.batch && nc > 0 && hw > 0 && hw.is_multiple_of(width) => (nc, hw),
            _ => {
                return Err(inv_site_shape(
                    OP,
                    cls,
                    format!(
                        "classes must be [{}, nc, H, {width}] or [{}, nc, H*{width}] with nc, H > 0",
                        hdr.batch, hdr.batch
                    ),
                ));
            }
        };
        slots =
            slots.checked_add(cap).ok_or_else(|| inv_site_shape(OP, sites, "total site slots overflow"))?;
        if start.checked_add(hw - 1).is_none_or(|last| last > u32::MAX as usize) {
            return Err(GpuError::Limit(LIMIT_MSG.into()).into());
        }
        meta.push((cap, hw, nc));
    }

    if alpha >= 1.0 {
        return Ok(None);
    }
    let all_inputs: Vec<&Tensor> = parts
        .iter()
        .zip(ious)
        .zip(classes)
        .flat_map(|((&(raw, sites, recs, ..), &iou), &cls)| [raw, sites, recs, iou, cls])
        .collect();
    let _p = profile::scope(|| {
        format!("detect_decode_sites_iou {}x{slots} rm={reg_max} stats={stats_mask}", hdr.batch)
    });
    run_sites_decode::<5>(&hdr, OP, LIMIT_MSG, 6, slots, stats_mask, &all_inputs, |ctx, chunks, out| {
        let dl: Vec<_> = chunks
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
        detect_sites::decode_sites_with_iou_stats(
            ctx,
            &dl,
            hdr.batch,
            reg_max,
            conf,
            alpha,
            stats_mask,
            kdt(hdr.dtype),
            out,
        )
    })
}

#[cfg(test)]
mod tests {
    use folo_core::backend::DetectDecode;
    use folo_core::{DType, Device, Error, Tensor};

    use super::{
        detect_decode_sites_with_iou_stats as decode_iou, detect_decode_sites_with_stats as decode_plain,
    };
    use crate::backend::detect_candidates_with_stats;

    #[test]
    fn site_decode_validation_preserves_error_kinds_and_order() {
        let raw = Tensor::zeros([2, 64, 8]);
        let sites = Tensor::zeros_with([2, 9], DType::U32, Device::Cpu).unwrap();
        let recs = Tensor::zeros_with([2, 16], DType::U32, Device::Cpu).unwrap();
        let quality = Tensor::zeros([2, 1, 8]);
        let cls = Tensor::zeros([2, 6, 4, 2]);
        let bad = Tensor::zeros([2, 2]);

        let valid = [(&raw, &sites, &recs, 2, 8.0, 0)];
        let zero_w = [(&raw, &sites, &recs, 0, 8.0, 0)];
        let wrong_sites = [(&raw, &bad, &recs, 2, 8.0, 0)];

        assert!(matches!(decode_plain(&[], 0, 9), Err(Error::InvalidArgument { .. })));
        assert!(matches!(decode_plain(&valid, 0, 5), Err(Error::InvalidArgument { .. })));
        assert!(matches!(decode_plain(&valid, usize::MAX, 0), Err(Error::InvalidShape { .. })));
        // Plain site decoding reports zero width as InvalidShape before raw/recs checks.
        assert!(matches!(
            decode_plain(&zero_w, 16, 1),
            Err(Error::InvalidShape { ref msg, .. }) if msg.contains("width")
        ));
        assert!(matches!(
            decode_plain(&wrong_sites, 16, 2),
            Err(Error::DTypeMismatch { expected: DType::U32, got: DType::F32, .. })
        ));

        assert!(matches!(decode_iou(&[], &[], &[], 0, 0.5, 2.0, 8), Err(Error::InvalidArgument { .. })));
        assert!(matches!(decode_iou(&valid, &[], &[], 0, 0.5, 2.0, 8), Err(Error::InvalidArgument { .. })));
        assert!(matches!(
            decode_iou(&valid, &[&quality], &[&cls], 0, 0.5, 2.0, 8),
            Err(Error::InvalidArgument { .. })
        ));
        // IoU site decoding checks the IoU tensor shape BEFORE rejecting zero width as InvalidArgument.
        assert!(matches!(
            decode_iou(&zero_w, &[&bad], &[&cls], 16, 0.3, 0.5, 3),
            Err(Error::InvalidShape { .. })
        ));
        assert!(matches!(
            decode_iou(&zero_w, &[&quality], &[&cls], 16, 0.3, 0.5, 3),
            Err(Error::InvalidArgument { .. })
        ));
        assert!(matches!(
            decode_iou(&wrong_sites, &[&quality], &[&cls], 1, 0.3, 0.5, 3),
            Err(Error::DTypeMismatch { expected: DType::U32, got: DType::F32, .. })
        ));

        let Some((_ctx, dev)) = crate::tests::alloc_private_dev() else { return };
        let g_raw = raw.to_device(dev).unwrap();
        let g_recs = recs.to_device(dev).unwrap();
        let g_cls = cls.to_device(dev).unwrap();
        let g_bad = bad.to_device(dev).unwrap();
        let g_anc = Tensor::ones([3, 8]).to_device(dev).unwrap();
        let g_wrong = [(&g_raw, &g_bad, &g_recs, 2, 8.0, 0)];
        let cpu = Tensor::zeros([1, 1, 1]);
        let p = DetectDecode { num_classes: 6, reg_max: 16, conf: 0.3 };

        // Device mismatch is checked before dtype/shape mismatch on IoU levels.
        assert!(matches!(
            decode_iou(&g_wrong, &[&cpu], &[&g_cls], 16, 0.5, 0.5, 1),
            Err(Error::DeviceMismatch { .. })
        ));
        // Dense decode validates iou_alpha, then stats_mask, then device mismatch.
        assert!(matches!(
            detect_candidates_with_stats(&g_raw, &g_bad, None, &g_anc, &p, 1.25, 5),
            Err(Error::InvalidArgument { .. })
        ));
        assert!(matches!(
            detect_candidates_with_stats(&g_bad, &cpu, None, &g_anc, &p, 0.0, 5),
            Err(Error::InvalidArgument { .. })
        ));
        assert!(matches!(
            detect_candidates_with_stats(&g_raw, &cpu, None, &g_anc, &p, 0.0, 0),
            Err(Error::DeviceMismatch { .. })
        ));
    }
}
