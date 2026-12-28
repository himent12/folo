//! Candidate-first detection on the GPU (docs/MODEL.md §9.5): [`class_sites`], [`scatter_sites`],
//! [`decode_sites`], and [`decode_sites_with_iou`].

use super::detect::{CLASS_CHOICE, common_prelude};
use super::vision::{
    DETECT_STATS_ENTROPY, DETECT_STATS_MOMENTS, detect_dfl_emit_wgsl, detect_record_words,
    detect_stats_prelude, detect_stats_spec,
};
use super::{check_buf, prod};
use crate::DType;
use crate::context::GpuContext;
use crate::error::{GpuError, Result};
use crate::kernels::gemm::check_dtype;
use crate::pipeline::{Access, KernelDef, Params, Spec};

use Access::{Read as R, ReadWrite as RW};

static RESET: KernelDef =
    KernelDef::fixed("sites_reset", &[RW, RW, RW], include_str!("../shaders/sites_reset.wgsl"));
static CLASS: KernelDef = KernelDef::generated("sites_class", &[R, RW, RW, RW, RW], |_| {
    format!("{}{CLASS_CHOICE}{}", common_prelude(""), include_str!("../shaders/sites_class.wgsl"))
});
static SCATTER: KernelDef =
    KernelDef::fixed("sites_scatter", &[R, R, RW], include_str!("../shaders/sites_scatter.wgsl"));
const DECODE_MAIN: &str = "\n@compute @workgroup_size(256)\n\
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,\n\
        @builtin(local_invocation_index) lid: u32) {\n\
    let i = linear_id(wid, nwg, lid, 256u);\n\
    if (i >= pu(0u)) { return; }\n\
    let cap = pu(1u); let rm = pu(2u);\n\
    let b = i / cap; let s = i % cap;\n\
    let row = b * (cap + 1u); let n = SITES[row]; let region = b * pu(6u);\n\
    if (s == 0u && n > cap) { atomicOr(&OUT[region + 1u], pu(7u)); }\n\
    if (s >= min(n, cap)) { return; }\n\
    let j = SITES[row + 1u + s]; let rec_at = (b * cap + s) * 2u;\n\
    sites_decode_emit(b, s, cap, rm, j, RECS[rec_at], RECS[rec_at + 1u], region);\n\
}\n";

fn gen_decode(spec: &Spec, tail: &str) -> String {
    format!(
        "{}{}{}{tail}",
        common_prelude(&detect_stats_prelude(spec)),
        include_str!("../shaders/sites_decode.wgsl"),
        detect_dfl_emit_wgsl(spec, "RAW"),
    )
}

static DECODE: KernelDef =
    KernelDef::generated("sites_decode", &[R, R, R, RW], |spec| gen_decode(spec, DECODE_MAIN));
static DECODE_IOU: KernelDef = KernelDef::generated("sites_decode_iou", &[R, R, R, RW, R, R], |spec| {
    gen_decode(spec, &format!("{CLASS_CHOICE}{}", include_str!("../shaders/sites_decode_iou.wgsl")))
});

/// Words per record of [`decode_sites`] (as [`super::vision::RECORD_WORDS`]).
pub const RECORD_WORDS: usize = 7;
/// Words before an image's records in [`decode_sites`]' output: the record count and the overflow bits.
pub const HEADER_WORDS: usize = 2;

/// One level's map and lists for [`class_sites`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SiteLists {
    /// Images.
    pub b: usize,
    /// Map height.
    pub h: usize,
    /// Map width.
    pub w: usize,
    /// Classes.
    pub nc: usize,
    /// Candidate slots per image.
    pub cap: usize,
    /// Field slots per image (`min(9 · cap, h · w)`).
    pub fcap: usize,
}

/// The class pass of one level: records pixels with best class score `> conf` into `sites`/`recs` and their
/// 3×3 windows into `field` (`mark` is scratch). Clears `sites`, `field`, and `mark` first.
#[allow(clippy::too_many_arguments)]
pub fn class_sites(
    ctx: &GpuContext,
    cls: &wgpu::Buffer,
    l: &SiteLists,
    conf: f32,
    dtype: DType,
    (sites, recs, field, mark): (&wgpu::Buffer, &wgpu::Buffer, &wgpu::Buffer, &wgpu::Buffer),
) -> Result<()> {
    check_dtype(ctx, dtype, "class_sites")?;
    let hw = prod(&[l.h, l.w])?;
    shape_error_if!(hw == 0 || l.nc == 0 || l.cap == 0 || l.fcap == 0, "class_sites: empty level");
    let bhw = prod(&[l.b, hw])?;
    let (sites_n, fields_n) = (prod(&[l.b, l.cap + 1])?, prod(&[l.b, l.fcap + 1])?);
    check_buf(cls, prod(&[bhw, l.nc])?, dtype, "class_sites classes")?;
    check_buf(sites, sites_n, DType::F32, "class_sites sites")?;
    check_buf(recs, prod(&[l.b, 2 * l.cap])?, DType::F32, "class_sites records")?;
    check_buf(field, fields_n, DType::F32, "class_sites field")?;
    check_buf(mark, bhw, DType::F32, "class_sites mark")?;
    limit_error_if!(
        (bhw * l.nc).max(sites_n).max(fields_n) > u32::MAX as usize,
        "class_sites: level too large".into()
    );
    if l.b == 0 {
        return Ok(());
    }
    // Encoder clears end the compute pass on each level, including during plan replay.
    // Keep small lists in the pass up to a 640px detector's P3 field plus its count.
    let words = sites_n.max(fields_n).max(bhw);
    if l.b == 1 && words <= 80 * 80 + 1 && ctx.summary().vendor == 0x10de && ctx.summary().backend == "Vulkan"
    {
        let reset = ctx.kernel(&RESET, Spec::new())?;
        let lengths = Params::new().uz(sites_n)?.uz(fields_n)?.uz(bhw)?;
        ctx.dispatch(&reset, &[sites, field, mark], &lengths, ctx.grid_1d(words as u64, 256)?)?;
    } else {
        ctx.clear(sites, 4 * sites_n as u64);
        ctx.clear(field, 4 * fields_n as u64);
        ctx.clear(mark, 4 * bhw as u64);
    }
    let k = ctx.kernel(&CLASS, Spec::new().f16(dtype == DType::F16))?;
    let p = Params::new().uz(bhw)?.uz(hw)?.uz(l.nc)?.f(conf).uz(l.w)?.uz(l.h)?.uz(l.cap)?.uz(l.fcap)?;
    ctx.dispatch(&k, &[cls, sites, recs, field, mark], &p, ctx.grid_1d(bhw as u64, 256)?)
}

/// Scatters `src [B, C, cap]` into `dst [B, C, hw]` at the live slots of `sites`.
#[allow(clippy::too_many_arguments)]
pub fn scatter_sites(
    ctx: &GpuContext,
    src: &wgpu::Buffer,
    sites: &wgpu::Buffer,
    dst: &wgpu::Buffer,
    (b, c, cap, hw): (usize, usize, usize, usize),
    dtype: DType,
) -> Result<()> {
    check_dtype(ctx, dtype, "scatter_sites")?;
    let (n, dst_n) = (prod(&[b, c, cap])?, prod(&[b, c, hw])?);
    check_buf(src, n, dtype, "scatter_sites source")?;
    check_buf(sites, prod(&[b, cap + 1])?, DType::F32, "scatter_sites sites")?;
    check_buf(dst, dst_n, dtype, "scatter_sites target")?;
    if n == 0 {
        return Ok(());
    }
    limit_error_if!(dst_n.max(n) > u32::MAX as usize, "scatter_sites: map too large".into());
    let k = ctx.kernel(&SCATTER, Spec::new().f16(dtype == DType::F16))?;
    ctx.dispatch(
        &k,
        &[src, sites, dst],
        &Params::new().uz(n)?.uz(cap)?.uz(c)?.uz(hw)?,
        ctx.grid_1d(n as u64, 256)?,
    )
}

/// One level of [`decode_sites`].
#[derive(Clone, Copy, Debug)]
pub struct DecodeLevel<'a> {
    /// Box logits at the slots, `[B, 4·reg_max, cap]`.
    pub raw: &'a wgpu::Buffer,
    /// Site list, u32 `[B, 1 + cap]`.
    pub sites: &'a wgpu::Buffer,
    /// Class/score records, u32 `[B, 2·cap]`.
    pub recs: &'a wgpu::Buffer,
    /// Slots per image.
    pub cap: usize,
    /// Map width.
    pub w: usize,
    /// Stride.
    pub stride: f32,
    /// First anchor index of this level.
    pub start: usize,
}

fn decode_header(
    ctx: &GpuContext,
    op: &'static str,
    (n_levels, slots, b, rm, stats_mask): (usize, usize, usize, usize, u32),
    dtype: DType,
    out: &wgpu::Buffer,
) -> Result<(usize, usize, usize)> {
    check_dtype(ctx, dtype, op)?;
    shape_error_if!(
        n_levels == 0 || n_levels > 32 || rm == 0,
        format!("{op}: 1 to 32 levels and reg_max > 0")
    );
    shape_error_if!(
        stats_mask > (DETECT_STATS_MOMENTS | DETECT_STATS_ENTROPY),
        format!("{op}: invalid stats_mask {stats_mask}")
    );
    let rec_words = detect_record_words(stats_mask);
    let box_ch = prod(&[4, rm])?;
    let words = rec_words
        .checked_mul(slots)
        .and_then(|n| HEADER_WORDS.checked_add(n))
        .ok_or_else(|| GpuError::Limit(format!("{op}: output size overflows")))?;
    let total = prod(&[b, words])?;
    check_buf(out, total, DType::F32, op)?;
    Ok((box_ch, words, total))
}

#[allow(clippy::too_many_arguments)]
fn decode_level_params(
    n: usize,
    cap: usize,
    rm: usize,
    w: usize,
    stride: f32,
    start: usize,
    words: usize,
    i: usize,
) -> Result<Params> {
    Ok(Params::new().uz(n)?.uz(cap)?.uz(rm)?.uz(w)?.f(stride).uz(start)?.uz(words)?.u(1 << i))
}

/// Decodes every level's candidates into `out` (`u32 [B, HEADER_WORDS + 7·Σ cap]`). Clears `out` first.
pub fn decode_sites(
    ctx: &GpuContext,
    levels: &[DecodeLevel<'_>],
    b: usize,
    rm: usize,
    dtype: DType,
    out: &wgpu::Buffer,
) -> Result<()> {
    decode_sites_with_stats(ctx, levels, b, rm, 0, dtype, out)
}

/// Like [`decode_sites`], packing optional inline DFL side moments (`DETECT_STATS_MOMENTS`) and/or mean
/// 4-side Shannon entropy (`DETECT_STATS_ENTROPY`) into each `detect_record_words(stats_mask)`-word record
/// (`u32 [B, HEADER_WORDS + W·Σ cap]`). Clears `out` first.
pub fn decode_sites_with_stats(
    ctx: &GpuContext,
    levels: &[DecodeLevel<'_>],
    b: usize,
    rm: usize,
    stats_mask: u32,
    dtype: DType,
    out: &wgpu::Buffer,
) -> Result<()> {
    let slots = levels
        .iter()
        .try_fold(0usize, |acc, l| acc.checked_add(l.cap))
        .ok_or_else(|| GpuError::Limit("decode_sites: slots overflow".into()))?;
    let (box_ch, words, total) =
        decode_header(ctx, "decode_sites", (levels.len(), slots, b, rm, stats_mask), dtype, out)?;
    for l in levels {
        shape_error_if!(l.cap == 0 || l.w == 0, "decode_sites: empty level");
        check_buf(l.raw, prod(&[b, box_ch, l.cap])?, dtype, "decode_sites logits")?;
        check_buf(l.sites, prod(&[b, l.cap + 1])?, DType::F32, "decode_sites sites")?;
        check_buf(l.recs, prod(&[b, 2 * l.cap])?, DType::F32, "decode_sites records")?;
    }
    limit_error_if!(
        total.max(prod(&[b, box_ch, slots])?) > u32::MAX as usize,
        "decode_sites: output too large".into()
    );
    if b == 0 {
        return Ok(());
    }
    ctx.clear(out, 4 * total as u64);
    let k = ctx.kernel(&DECODE, detect_stats_spec(rm, stats_mask, dtype))?;
    for (i, l) in levels.iter().enumerate() {
        let n = b * l.cap;
        let p = decode_level_params(n, l.cap, rm, l.w, l.stride, l.start, words, i)?;
        ctx.dispatch(&k, &[l.raw, l.sites, l.recs, out], &p, ctx.grid_1d(n as u64, 256)?)?;
    }
    Ok(())
}

/// One level of [`decode_sites_with_iou`].
#[derive(Clone, Copy, Debug)]
pub struct DecodeIouLevel<'a> {
    /// Box logits at the slots, `[B, 4·reg_max, cap]`.
    pub raw: &'a wgpu::Buffer,
    /// Site list, u32 `[B, 1 + cap]`.
    pub sites: &'a wgpu::Buffer,
    /// Class/score records from [`class_sites`], u32 `[B, 2·cap]`.
    pub recs: &'a wgpu::Buffer,
    /// IoU quality logits at the slots, `[B, 1, cap]`.
    pub iou: &'a wgpu::Buffer,
    /// Dense per-level class logits, `[B, nc, H, W]` (or `[B, nc, hw]`), for exact class selection after fusion.
    pub cls: &'a wgpu::Buffer,
    /// Slots per image.
    pub cap: usize,
    /// Map width.
    pub w: usize,
    /// Spatial pixels per image (`H · W`).
    pub hw: usize,
    /// Number of classes.
    pub nc: usize,
    /// Stride.
    pub stride: f32,
    /// First anchor index of this level.
    pub start: usize,
}

/// Decodes every level's candidates with fused IoU score modulation and post-fusion strict filtering
/// (`score > conf`) into `out` (`u32 [B, HEADER_WORDS + 7·Σ cap]`), matching `detect.wgsl` bit for bit
/// for `iou_alpha` in `[0, 1)`. Clears `out` first.
#[allow(clippy::too_many_arguments)]
pub fn decode_sites_with_iou(
    ctx: &GpuContext,
    levels: &[DecodeIouLevel<'_>],
    b: usize,
    rm: usize,
    conf: f32,
    iou_alpha: f32,
    dtype: DType,
    out: &wgpu::Buffer,
) -> Result<()> {
    decode_sites_with_iou_stats(ctx, levels, b, rm, conf, iou_alpha, 0, dtype, out)
}

/// Like [`decode_sites_with_iou`], packing optional inline DFL side moments (`DETECT_STATS_MOMENTS`)
/// and/or mean 4-side Shannon entropy (`DETECT_STATS_ENTROPY`) into each `detect_record_words(stats_mask)`-word
/// record (`u32 [B, HEADER_WORDS + W·Σ cap]`). Clears `out` first.
#[allow(clippy::too_many_arguments)]
pub fn decode_sites_with_iou_stats(
    ctx: &GpuContext,
    levels: &[DecodeIouLevel<'_>],
    b: usize,
    rm: usize,
    conf: f32,
    iou_alpha: f32,
    stats_mask: u32,
    dtype: DType,
    out: &wgpu::Buffer,
) -> Result<()> {
    let op = "decode_sites_with_iou";
    limit_error_if!(ctx.caps().max_storage_buffers < 6, format!("{op} requires at least 6 storage buffers"));
    shape_error_if!(
        !iou_alpha.is_finite() || !(0.0..1.0).contains(&iou_alpha),
        format!("{op}: iou_alpha must be in [0, 1), got {iou_alpha}")
    );
    let slots = levels
        .iter()
        .try_fold(0usize, |acc, l| acc.checked_add(l.cap))
        .ok_or_else(|| GpuError::Limit(format!("{op}: slots overflow")))?;
    let (box_ch, words, total) =
        decode_header(ctx, op, (levels.len(), slots, b, rm, stats_mask), dtype, out)?;
    let mut max_idx = total.max(words).max(rm);
    for l in levels {
        shape_error_if!(
            l.cap == 0 || l.w == 0 || l.hw == 0 || l.nc == 0 || !l.hw.is_multiple_of(l.w),
            format!("{op}: invalid or empty level")
        );
        let cap1 = l.cap.checked_add(1).ok_or_else(|| GpuError::Limit(format!("{op}: cap overflows")))?;
        let (sites_n, recs_n, raw_n, iou_n, cls_n) = (
            prod(&[b, cap1])?,
            prod(&[b, 2, l.cap])?,
            prod(&[b, box_ch, l.cap])?,
            prod(&[b, l.cap])?,
            prod(&[b, l.nc, l.hw])?,
        );
        check_buf(l.raw, raw_n, dtype, "decode_sites_with_iou logits")?;
        check_buf(l.sites, sites_n, DType::F32, "decode_sites_with_iou sites")?;
        check_buf(l.recs, recs_n, DType::F32, "decode_sites_with_iou records")?;
        check_buf(l.iou, iou_n, dtype, "decode_sites_with_iou iou")?;
        check_buf(l.cls, cls_n, dtype, "decode_sites_with_iou classes")?;
        let last_anchor = l
            .start
            .checked_add(l.hw - 1)
            .ok_or_else(|| GpuError::Limit(format!("{op}: anchor index overflows")))?;
        max_idx = max_idx.max(sites_n).max(recs_n).max(raw_n).max(cls_n).max(l.hw).max(l.nc).max(last_anchor);
    }
    limit_error_if!(max_idx > u32::MAX as usize, format!("{op}: level or output too large"));
    if b == 0 {
        return Ok(());
    }
    ctx.clear(out, 4 * total as u64);
    let k = ctx.kernel(&DECODE_IOU, detect_stats_spec(rm, stats_mask, dtype))?;
    for (i, l) in levels.iter().enumerate() {
        let n = b * l.cap;
        let p = decode_level_params(n, l.cap, rm, l.w, l.stride, l.start, words, i)?
            .f(conf)
            .f(iou_alpha)
            .uz(l.hw)?
            .uz(l.nc)?;
        ctx.dispatch(&k, &[l.raw, l.sites, l.recs, out, l.iou, l.cls], &p, ctx.grid_1d(n as u64, 256)?)?;
    }
    Ok(())
}

/// This module's kernels, for the precompile registry (`kernels::find_def`).
pub(crate) static DEFS: &[&KernelDef] = &[&RESET, &CLASS, &SCATTER, &DECODE, &DECODE_IOU];
