//! Candidate-first detection on the GPU (docs/MODEL.md §9.5): [`class_sites`], [`scatter_sites`],
//! [`decode_sites`], and [`decode_sites_with_iou`].

use super::detect::{CLASS_CHOICE, common_prelude};
use super::{check_buf, prod};
use crate::DType;
use crate::context::GpuContext;
use crate::error::{GpuError, Result, shape_err};
use crate::kernels::gemm::check_dtype;
use crate::pipeline::{Access, KernelDef, Params, Source, Spec};

static CLASS: KernelDef = KernelDef {
    name: "sites_class",
    storage: &[Access::Read, Access::ReadWrite, Access::ReadWrite, Access::ReadWrite, Access::ReadWrite],
    source: Source::Generated(|_| {
        format!("{}{CLASS_CHOICE}{}", common_prelude(""), include_str!("../shaders/sites_class.wgsl"))
    }),
};
static SCATTER: KernelDef = KernelDef {
    name: "sites_scatter",
    storage: &[Access::Read, Access::Read, Access::ReadWrite],
    source: Source::Static(include_str!("../shaders/sites_scatter.wgsl")),
};
const DECODE_MAIN: &str = "\n@compute @workgroup_size(256)\n\
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,\n\
        @builtin(local_invocation_index) lid: u32) {\n\
    let i = linear_id(wid, nwg, lid, 256u);\n\
    if (i >= pu(0u)) { return; }\n\
    let cap = pu(1u);\n\
    let rm = pu(2u);\n\
    let b = i / cap;\n\
    let s = i % cap;\n\
    let row = b * (cap + 1u);\n\
    let n = SITES[row];\n\
    let region = b * pu(6u);\n\
    if (s == 0u && n > cap) {\n\
        atomicOr(&OUT[region + 1u], pu(7u));\n\
    }\n\
    if (s >= min(n, cap)) { return; }\n\
    let j = SITES[row + 1u + s];\n\
    let rec_at = (b * cap + s) * 2u;\n\
    sites_decode_emit(b, s, cap, rm, j, RECS[rec_at], RECS[rec_at + 1u], region);\n\
}\n";

fn gen_decode(spec: &Spec, tail: &str) -> String {
    let extra = format!("const R_CAP: u32 = {}u;\n", spec.get_u32("R", 0).max(1));
    format!("{}{}{tail}", common_prelude(&extra), include_str!("../shaders/sites_decode.wgsl"))
}

static DECODE: KernelDef = KernelDef {
    name: "sites_decode",
    storage: &[Access::Read, Access::Read, Access::Read, Access::ReadWrite],
    source: Source::Generated(|spec| gen_decode(spec, DECODE_MAIN)),
};
static DECODE_IOU: KernelDef = KernelDef {
    name: "sites_decode_iou",
    storage: &[Access::Read, Access::Read, Access::Read, Access::ReadWrite, Access::Read, Access::Read],
    source: Source::Generated(|spec| {
        gen_decode(spec, &format!("{CLASS_CHOICE}{}", include_str!("../shaders/sites_decode_iou.wgsl")))
    }),
};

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
    if hw == 0 || l.nc == 0 || l.cap == 0 || l.fcap == 0 {
        return Err(shape_err("class_sites: empty level"));
    }
    let bhw = prod(&[l.b, hw])?;
    let (sites_n, fields_n) = (prod(&[l.b, l.cap + 1])?, prod(&[l.b, l.fcap + 1])?);
    check_buf(cls, prod(&[bhw, l.nc])?, dtype, "class_sites classes")?;
    check_buf(sites, sites_n, DType::F32, "class_sites sites")?;
    check_buf(recs, prod(&[l.b, 2 * l.cap])?, DType::F32, "class_sites records")?;
    check_buf(field, fields_n, DType::F32, "class_sites field")?;
    check_buf(mark, bhw, DType::F32, "class_sites mark")?;
    if (bhw * l.nc).max(sites_n).max(fields_n) > u32::MAX as usize {
        return Err(GpuError::Limit("class_sites: level too large".into()));
    }
    if l.b == 0 {
        return Ok(());
    }
    ctx.clear(sites, 4 * sites_n as u64);
    ctx.clear(field, 4 * fields_n as u64);
    ctx.clear(mark, 4 * bhw as u64);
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
    let n = prod(&[b, c, cap])?;
    let dst_n = prod(&[b, c, hw])?;
    check_buf(src, n, dtype, "scatter_sites source")?;
    check_buf(sites, prod(&[b, cap + 1])?, DType::F32, "scatter_sites sites")?;
    check_buf(dst, dst_n, dtype, "scatter_sites target")?;
    if n == 0 {
        return Ok(());
    }
    if dst_n.max(n) > u32::MAX as usize {
        return Err(GpuError::Limit("scatter_sites: map too large".into()));
    }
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

/// Decodes every level's candidates into `out` (`u32 [B, HEADER_WORDS + 7·Σ cap]`). Clears `out` first.
pub fn decode_sites(
    ctx: &GpuContext,
    levels: &[DecodeLevel<'_>],
    b: usize,
    rm: usize,
    dtype: DType,
    out: &wgpu::Buffer,
) -> Result<()> {
    check_dtype(ctx, dtype, "decode_sites")?;
    if levels.is_empty() || levels.len() > 32 || rm == 0 {
        return Err(shape_err("decode_sites: 1 to 32 levels and reg_max > 0"));
    }
    let slots: usize = levels.iter().map(|l| l.cap).sum();
    let words = HEADER_WORDS + RECORD_WORDS * slots;
    let total = prod(&[b, words])?;
    check_buf(out, total, DType::F32, "decode_sites output")?;
    for l in levels {
        if l.cap == 0 || l.w == 0 {
            return Err(shape_err("decode_sites: empty level"));
        }
        check_buf(l.raw, prod(&[b, 4 * rm, l.cap])?, dtype, "decode_sites logits")?;
        check_buf(l.sites, prod(&[b, l.cap + 1])?, DType::F32, "decode_sites sites")?;
        check_buf(l.recs, prod(&[b, 2 * l.cap])?, DType::F32, "decode_sites records")?;
    }
    if total.max(prod(&[b, 4 * rm, slots])?) > u32::MAX as usize {
        return Err(GpuError::Limit("decode_sites: output too large".into()));
    }
    if b == 0 {
        return Ok(());
    }
    ctx.clear(out, 4 * total as u64);
    let r_spec = if rm <= super::detect::MAX_REG_MAX { rm as u32 } else { 0 };
    let k = ctx.kernel(&DECODE, Spec::new().f16(dtype == DType::F16).u32("R", r_spec))?;
    for (i, l) in levels.iter().enumerate() {
        let n = b * l.cap;
        let p =
            Params::new().uz(n)?.uz(l.cap)?.uz(rm)?.uz(l.w)?.f(l.stride).uz(l.start)?.uz(words)?.u(1 << i);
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
    check_dtype(ctx, dtype, "decode_sites_with_iou")?;
    if ctx.caps().max_storage_buffers < 6 {
        return Err(GpuError::Limit("decode_sites_with_iou requires at least 6 storage buffers".into()));
    }
    if levels.is_empty() || levels.len() > 32 || rm == 0 {
        return Err(shape_err("decode_sites_with_iou: 1 to 32 levels and reg_max > 0"));
    }
    if !iou_alpha.is_finite() || !(0.0..1.0).contains(&iou_alpha) {
        return Err(shape_err(format!(
            "decode_sites_with_iou: iou_alpha must be in [0, 1), got {iou_alpha}"
        )));
    }
    let box_ch = prod(&[4, rm])?;
    let slots = levels
        .iter()
        .try_fold(0usize, |acc, l| acc.checked_add(l.cap))
        .ok_or_else(|| GpuError::Limit("decode_sites_with_iou: slots overflow".into()))?;
    let words = RECORD_WORDS
        .checked_mul(slots)
        .and_then(|n| HEADER_WORDS.checked_add(n))
        .ok_or_else(|| GpuError::Limit("decode_sites_with_iou: output size overflows".into()))?;
    let total = prod(&[b, words])?;
    check_buf(out, total, DType::F32, "decode_sites_with_iou output")?;
    let mut max_idx = total.max(words).max(rm);
    for l in levels {
        if l.cap == 0 || l.w == 0 || l.hw == 0 || l.nc == 0 || !l.hw.is_multiple_of(l.w) {
            return Err(shape_err("decode_sites_with_iou: invalid or empty level"));
        }
        let cap1 = l
            .cap
            .checked_add(1)
            .ok_or_else(|| GpuError::Limit("decode_sites_with_iou: cap overflows".into()))?;
        let sites_n = prod(&[b, cap1])?;
        let recs_n = prod(&[b, 2, l.cap])?;
        let raw_n = prod(&[b, box_ch, l.cap])?;
        let iou_n = prod(&[b, l.cap])?;
        let cls_n = prod(&[b, l.nc, l.hw])?;
        check_buf(l.raw, raw_n, dtype, "decode_sites_with_iou logits")?;
        check_buf(l.sites, sites_n, DType::F32, "decode_sites_with_iou sites")?;
        check_buf(l.recs, recs_n, DType::F32, "decode_sites_with_iou records")?;
        check_buf(l.iou, iou_n, dtype, "decode_sites_with_iou iou")?;
        check_buf(l.cls, cls_n, dtype, "decode_sites_with_iou classes")?;
        let last_anchor = l
            .start
            .checked_add(l.hw - 1)
            .ok_or_else(|| GpuError::Limit("decode_sites_with_iou: anchor index overflows".into()))?;
        max_idx = max_idx.max(sites_n).max(recs_n).max(raw_n).max(cls_n).max(l.hw).max(l.nc).max(last_anchor);
    }
    if max_idx > u32::MAX as usize {
        return Err(GpuError::Limit("decode_sites_with_iou: level or output too large".into()));
    }
    if b == 0 {
        return Ok(());
    }
    ctx.clear(out, 4 * total as u64);
    let r_spec = if rm <= super::detect::MAX_REG_MAX { rm as u32 } else { 0 };
    let k = ctx.kernel(&DECODE_IOU, Spec::new().f16(dtype == DType::F16).u32("R", r_spec))?;
    for (i, l) in levels.iter().enumerate() {
        let n = b * l.cap;
        let p = Params::new()
            .uz(n)?
            .uz(l.cap)?
            .uz(rm)?
            .uz(l.w)?
            .f(l.stride)
            .uz(l.start)?
            .uz(words)?
            .u(1 << i)
            .f(conf)
            .f(iou_alpha)
            .uz(l.hw)?
            .uz(l.nc)?;
        ctx.dispatch(&k, &[l.raw, l.sites, l.recs, out, l.iou, l.cls], &p, ctx.grid_1d(n as u64, 256)?)?;
    }
    Ok(())
}

/// This module's kernels, for the precompile registry (`kernels::find_def`).
pub(crate) static DEFS: &[&KernelDef] = &[&CLASS, &SCATTER, &DECODE, &DECODE_IOU];
