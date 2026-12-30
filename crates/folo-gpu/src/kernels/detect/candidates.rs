//! Per-anchor readouts of detection heads: multi-label NMS candidates and DFL statistics.

use super::super::strided::FN_F16_DECODE;
use super::super::{check_buf, prod};
use super::{MAX_REG_MAX, common_prelude, gen_common, preprocess_flags_raw};
use crate::DType;
use crate::context::GpuContext;
use crate::error::{GpuError, Result, shape_err};
use crate::kernels::gemm::check_dtype;
use crate::pipeline::{Access, KernelDef, Params, Spec};

use Access::{Read as R, ReadWrite as RW};

/// Words per record of [`multi_label_candidates`]: `(anchor, class, score bits)`.
pub const CANDIDATE_RECORD_WORDS: usize = 3;

fn gen_candidates(spec: &Spec, has_iou: bool) -> String {
    let body = preprocess_flags_raw(
        include_str!("../../shaders/det_candidates.wgsl"),
        if has_iou { common_prelude("") } else { String::new() },
        |tag| {
            assert_eq!(tag, "IOU");
            has_iou
        },
    );
    if !has_iou {
        return body;
    }
    let (prefix, decode) = if spec.get_bool("IOU_F16") {
        (
            FN_F16_DECODE,
            "    let h = (IOU[i >> 1u] >> ((i & 1u) * 16u)) & 0xffffu;\n\
             \x20   let exp = (h >> 10u) & 0x1fu; let mant = h & 0x3ffu;\n\
             \x20   if (exp == 31u) { if (mant != 0u) { return -1.0; } return select(1.0, 0.0, (h & 0x8000u) != 0u); }\n\
             \x20   let x = bitcast<f32>(f16tof32_bits(h));\n",
        )
    } else {
        (
            "",
            "    let bits = IOU[i]; let am = bits & 0x7fffffffu;\n\
             \x20   if (am > 0x7f800000u) { return -1.0; }\n\
             \x20   if (am == 0x7f800000u) { return select(1.0, 0.0, (bits & 0x80000000u) != 0u); }\n\
             \x20   let x = bitcast<f32>(bits);\n",
        )
    };
    format!(
        "{body}{prefix}fn load_iou_prob(i: u32) -> f32 {{\n{decode}\
         \x20   if (x >= 88.72284) {{ return 1.0; }}\n\
         \x20   if (x <= -88.72284) {{ return 0.0; }}\n\
         \x20   return sigmoid_f(x);\n}}\n",
    )
}

pub(super) static CANDIDATES: KernelDef =
    KernelDef::generated("det_candidates", &[R, RW], |s| gen_candidates(s, false));
pub(super) static CANDIDATES_IOU: KernelDef =
    KernelDef::generated("det_candidates_iou", &[R, R, RW], |s| gen_candidates(s, true));
pub(super) static DFL_STATS: KernelDef = KernelDef::generated("det_dfl_stats", &[R, RW], |_| {
    gen_common(include_str!("../../shaders/dfl_stats.wgsl"))
});

/// Fused single-pass per-anchor DFL statistics: `box_raw [B, 4·rm, A]` → `out [B, ch, A]`.
#[allow(clippy::too_many_arguments)]
pub fn dfl_stats(
    ctx: &GpuContext,
    box_raw: &wgpu::Buffer,
    out: &wgpu::Buffer,
    batch: usize,
    anchors: usize,
    rm: usize,
    want_moments: bool,
    want_ent: bool,
    dtype: DType,
) -> Result<()> {
    check_dtype(ctx, dtype, "dfl_stats")?;
    shape_error_if!(
        anchors == 0 || rm == 0 || rm > MAX_REG_MAX || !(want_moments || want_ent),
        "dfl_stats: invalid reg_max, anchors, or flags"
    );
    let ch = (if want_moments { 8 } else { 0 }) + usize::from(want_ent);
    let ov = || shape_err("dfl_stats: too large");
    let ba = prod(&[batch, anchors]).map_err(|_| ov())?;
    let (in_e, out_e) = (prod(&[ba, 4 * rm]).map_err(|_| ov())?, prod(&[ba, ch]).map_err(|_| ov())?);
    if in_e.max(out_e) > u32::MAX as usize {
        return Err(ov());
    }
    check_buf(box_raw, in_e, dtype, "dfl_stats box_raw")?;
    check_buf(out, out_e, DType::F32, "dfl_stats output")?;
    if batch == 0 {
        return Ok(());
    }
    let spec = Spec::new()
        .f16(dtype == DType::F16)
        .u32("R", rm as u32)
        .bool("MOMENTS", want_moments)
        .bool("ENT", want_ent);
    let k = ctx.kernel(&DFL_STATS, spec)?;
    ctx.dispatch(&k, &[box_raw, out], &Params::new().uz(ba)?.uz(anchors)?, ctx.grid_1d(ba as u64, 256)?)
}

/// Words of one image's region in the output of [`multi_label_candidates`]: a count, then `cap` records.
pub fn candidate_region_words(cap: usize) -> usize {
    1 + CANDIDATE_RECORD_WORDS * cap
}

#[allow(clippy::too_many_arguments)]
fn dispatch_candidates(
    ctx: &GpuContext,
    decoded: &wgpu::Buffer,
    iou: Option<(&wgpu::Buffer, DType)>,
    out: &wgpu::Buffer,
    (batch, anchors, nc, cap): (usize, usize, usize, usize),
    conf: f32,
) -> Result<()> {
    let op = if iou.is_some() { "multi_label_candidates_iou" } else { "multi_label_candidates" };
    if let Some((_, dt)) = iou
        && !matches!(dt, DType::F32 | DType::F16)
    {
        return Err(GpuError::DType { op, dtype: dt });
    }
    shape_error_if!(anchors == 0 || nc == 0 || cap == 0, format!("{op}: empty head or capacity"));
    let ov = || shape_err(format!("{op}: too large"));
    let ba = prod(&[batch, anchors]).map_err(|_| ov())?;
    let dec = prod(&[ba, 4 + nc]).map_err(|_| ov())?;
    let words = prod(&[batch, candidate_region_words(cap)]).map_err(|_| ov())?;
    if dec.max(words) > u32::MAX as usize {
        return Err(ov());
    }
    if let Some((iou_raw, dt)) = iou {
        check_buf(decoded, dec, DType::F32, "candidates_iou decoded_ca")?;
        let packed = if dt == DType::F16 { ba.div_ceil(2) } else { ba };
        check_buf(iou_raw, packed, DType::F32, "candidates_iou iou_raw")?;
        check_buf(out, words, DType::F32, "candidates_iou output")?;
    } else {
        check_buf(decoded, dec, DType::F32, "candidates decoded")?;
        check_buf(out, words, DType::F32, "candidates output")?;
    }
    if batch == 0 {
        return Ok(());
    }
    ctx.clear(out, 4 * words as u64);
    let p = Params::new().uz(ba)?.uz(anchors)?.uz(nc)?.uz(cap)?.f(conf);
    let grid = ctx.grid_1d(ba as u64, 256)?;
    if let Some((iou_raw, dt)) = iou {
        let k = ctx.kernel(&CANDIDATES_IOU, Spec::new().bool("IOU_F16", dt == DType::F16))?;
        ctx.dispatch(&k, &[decoded, iou_raw, out], &p, grid)
    } else {
        let k = ctx.kernel(&CANDIDATES, Spec::new())?;
        ctx.dispatch(&k, &[decoded, out], &p, grid)
    }
}

/// Multi-label candidates of decoded detections (`decoded [B, 4 + nc, A]` → `out u32 [B, 1 + 3·cap]`).
/// Clears `out` first.
#[allow(clippy::too_many_arguments)]
pub fn multi_label_candidates(
    ctx: &GpuContext,
    decoded: &wgpu::Buffer,
    out: &wgpu::Buffer,
    batch: usize,
    anchors: usize,
    nc: usize,
    cap: usize,
    conf: f32,
) -> Result<()> {
    dispatch_candidates(ctx, decoded, None, out, (batch, anchors, nc, cap), conf)
}

/// Multi-label candidates with IoU-quality screening (`decoded_ca [B, 4 + nc, A]` f32 + `iou_raw [B, 1, A]`
/// f32 or packed f16 → `out u32 [B, 1 + 3·cap]`). Emits `(anchor, class, raw_cls bits)` for pairs passing
/// `sqrt(clamp(raw_cls, 0, 1) * sigmoid(iou)) > conf_guard`; works without `shader-f16`; clears `out` first.
#[allow(clippy::too_many_arguments)]
pub fn multi_label_candidates_iou(
    ctx: &GpuContext,
    decoded_ca: &wgpu::Buffer,
    iou_raw: &wgpu::Buffer,
    out: &wgpu::Buffer,
    batch: usize,
    anchors: usize,
    nc: usize,
    cap: usize,
    conf_guard: f32,
    iou_dtype: DType,
) -> Result<()> {
    dispatch_candidates(
        ctx,
        decoded_ca,
        Some((iou_raw, iou_dtype)),
        out,
        (batch, anchors, nc, cap),
        conf_guard,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn candidate_iou_is_checked_before_the_output() {
        let Some(ctx) = crate::tests::ctx() else { return };
        let anchors = 128;
        let decoded = ctx.alloc((6 * anchors * 4) as u64).unwrap();
        assert!(ctx.dummy().size() < (anchors * 4) as u64);
        let err = multi_label_candidates_iou(
            &ctx,
            decoded.raw(),
            ctx.dummy(),
            ctx.dummy(),
            1,
            anchors,
            2,
            anchors,
            0.1,
            DType::F32,
        )
        .unwrap_err();
        assert!(matches!(err, GpuError::Shape(ref s) if s.starts_with("candidates_iou iou_raw:")), "{err}");
    }
}
