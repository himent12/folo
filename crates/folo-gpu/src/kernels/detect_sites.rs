//! Candidate-first detection on the GPU (docs/MODEL.md §9.5): [`class_sites`], [`scatter_sites`], and
//! [`decode_sites`].

use super::detect::common_prelude;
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
        format!("{}{}", common_prelude(""), include_str!("../shaders/sites_class.wgsl"))
    }),
};
static SCATTER: KernelDef = KernelDef {
    name: "sites_scatter",
    storage: &[Access::Read, Access::Read, Access::ReadWrite],
    source: Source::Static(include_str!("../shaders/sites_scatter.wgsl")),
};
static DECODE: KernelDef = KernelDef {
    name: "sites_decode",
    storage: &[Access::Read, Access::Read, Access::Read, Access::ReadWrite],
    source: Source::Generated(|spec| {
        let extra = format!("const R_CAP: u32 = {}u;\n", spec.get_u32("R", 0).max(1));
        format!("{}{}", common_prelude(&extra), include_str!("../shaders/sites_decode.wgsl"))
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

/// This module's kernels, for the precompile registry (`kernels::find_def`).
pub(crate) static DEFS: &[&KernelDef] = &[&CLASS, &SCATTER, &DECODE];
