//! Fused WGSL GroupNorm (+ optional FiLM `(1 + scale) * y + shift` + optional `GELU`/`SiLU`) forward and
//! backward kernels over dense NCHW `[N, C, H, W]`.
//!
//! Forward (`gn_fwd` / `gn_film_fwd`): one 256-thread workgroup per `(n, group)`, native `F32` or `F16`
//! activations and per-channel / per-`(n, c)` FiLM parameters with `F32` statistics/accumulation, `vec4`
//! loads/stores whenever `hw % 4 == 0` (`HW_VEC4`) or `(c/g * hw) % 4 == 0`, per-thread register caching up
//! to 4 units (`M <= 4096` with `VEC4`, `M <= 1024` scalar), 1-barrier 32-wide subgroup reductions with a
//! portable shared-memory tree fallback, scale-normalized `ldexp` variance guard, and zero-copy `(offset,
//! row_stride)` FiLM views (supporting strided `FiLM::project` `[B, 2*C]` slices directly).
//!
//! Backward:
//! 1. `gn_bwd_dx` / `gn_act_bwd_dx` / `gn_film_bwd_dx`: one 256-thread workgroup per `(n, group)` computes
//!    `dx` (recomputing pre-activation `z` in registers when `act != None` so no extra `[N, C, H, W]` tensor
//!    is saved), register-cached when `units <= 1024`.
//! 2. Without FiLM: `gn_bwd_dwb` / `gn_bwd_param` (or `gn_act_bwd_dwb` / `gn_act_bwd_param` when `act != None`)
//!    reduces `(N, H, W)` per channel with split-K finishing via `reduce::reduce_as`.
//! 3. With FiLM: `gn_film_bwd_nc` reduces `(H, W)` per `(split, n, c)` in a single pass over `X` and `G` into
//!    a compact packed `F32` scratch buffer `PART`, followed by tiny `gn_film_bwd_reduce_c` (`dw`/`db`) and
//!    `gn_film_bwd_reduce_nc` (`dfilm_scale`/`dfilm_shift`) finishing passes.
//!
//! Spatial-split two-pass path (`split.rs`, `split_shader.rs`): when `N * G < 256` and per-group units exceed
//! the register-cache threshold (`split::group_split_plan`), forward and backward `dx` split each `(n, group)`
//! across `S <= 32` spatial chunks to saturate wide GPUs:
//! - Forward: `gn_stats_part` (`shaders/group_norm_stats_part.wgsl`) computes anchor-shifted Welford/Chan
//!   partial stats, followed by `gn_apply_split` / `gn_film_apply_split` (`shaders/group_norm_apply_split.wgsl`)
//!   merging partials, writing `STATS`, and applying affine/FiLM/activation.
//! - Backward `dx`: `gn*_bwd_dx_part` (`shaders/group_norm_bwd_dx_part.wgsl`) accumulates partial `(s1, s2, s3)`
//!   sums and copies `STATS`, followed by `gn*_bwd_dx_apply` (`shaders/group_norm_bwd_dx_apply.wgsl`) merging
//!   partials and writing `DX`.

mod shader;
mod split;
mod split_shader;

use super::layer_norm::{check_eps, check_param_buf, check_storage_buf, check_u32_span};
use super::{check_buf, check_storage_slots, prod, reduce, strided, use_subgroups};
use crate::DType;
use crate::context::GpuContext;
use crate::error::{GpuError, Result};
use crate::kernels::gemm::check_dtype;
use crate::pipeline::{Access, KernelDef, Params, Source, Spec};

/// Max per-group units (`M / 4` when `VEC4`, else `M`) cached in per-thread registers (4 units × 256 threads).
const GN_CACHE_MAX: usize = 1024;
/// Minimum per-channel units (`N * hw_u`) before splitting `dweight` / `dbias` channel reduction.
const GN_DWB_SPLIT_MIN_M: usize = 2048;
/// Minimum units per split chunk for `dweight` / `dbias` and per-`(n, c)` FiLM reduction.
const GN_DWB_MIN_CHUNK: usize = 512;

/// Fused activation epilogue for GroupNorm kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GroupNormAct {
    #[default]
    None,
    Gelu,
    Silu,
}

impl GroupNormAct {
    /// WGSL specialisation code (`0 = None`, `1 = Gelu`, `2 = Silu`).
    pub const fn code(self) -> u32 {
        match self {
            Self::None => 0,
            Self::Gelu => 1,
            Self::Silu => 2,
        }
    }
}

/// Per-`(n, c)` FiLM parameter buffer with element `offset` and per-sample `row_stride` (`c_stride == 1`).
#[derive(Clone, Copy)]
pub struct FilmBuf<'a> {
    pub buf: &'a wgpu::Buffer,
    pub dtype: DType,
    pub offset: usize,
    pub row_stride: usize,
}

use Access::{Read as R, ReadWrite as RW};

static GN_FWD: KernelDef = KernelDef {
    name: "gn_fwd",
    storage: &[R, R, R, RW, RW],
    source: Source::Generated(|s| shader::gen_gn_fwd(s, false)),
};
static GN_FILM_FWD: KernelDef = KernelDef {
    name: "gn_film_fwd",
    storage: &[R, R, R, R, R, RW, RW],
    source: Source::Generated(|s| shader::gen_gn_fwd(s, true)),
};
static GN_BWD_DX: KernelDef = KernelDef {
    name: "gn_bwd_dx",
    storage: &[R, R, R, R, RW],
    source: Source::Generated(|s| shader::gen_gn_bwd_dx(s, false, false)),
};
static GN_ACT_BWD_DX: KernelDef = KernelDef {
    name: "gn_act_bwd_dx",
    storage: &[R, R, R, R, R, RW],
    source: Source::Generated(|s| shader::gen_gn_bwd_dx(s, true, false)),
};
static GN_FILM_BWD_DX: KernelDef = KernelDef {
    name: "gn_film_bwd_dx",
    storage: &[R, R, R, R, R, R, R, RW],
    source: Source::Generated(|s| shader::gen_gn_bwd_dx(s, true, true)),
};
static GN_BWD_DWB: KernelDef = KernelDef {
    name: "gn_bwd_dwb",
    storage: &[R, R, R, RW, RW],
    source: Source::Generated(|s| shader::gen_gn_bwd_dwb(s, true, false)),
};
static GN_BWD_PARAM: KernelDef = KernelDef {
    name: "gn_bwd_param",
    storage: &[R, R, R, RW],
    source: Source::Generated(|s| shader::gen_gn_bwd_dwb(s, false, false)),
};
static GN_ACT_BWD_DWB: KernelDef = KernelDef {
    name: "gn_act_bwd_dwb",
    storage: &[R, R, R, R, R, RW, RW],
    source: Source::Generated(|s| shader::gen_gn_bwd_dwb(s, true, true)),
};
static GN_ACT_BWD_PARAM: KernelDef = KernelDef {
    name: "gn_act_bwd_param",
    storage: &[R, R, R, R, R, RW],
    source: Source::Generated(|s| shader::gen_gn_bwd_dwb(s, false, true)),
};
static GN_FILM_BWD_NC: KernelDef = KernelDef {
    name: "gn_film_bwd_nc",
    storage: &[R, R, R, R, R, R, R, RW],
    source: Source::Generated(shader::gen_gn_film_bwd_nc),
};
static GN_FILM_BWD_REDUCE_C: KernelDef = KernelDef {
    name: "gn_film_bwd_reduce_c",
    storage: &[R, RW, RW],
    source: Source::Generated(shader::gen_gn_film_bwd_reduce_c),
};
static GN_FILM_BWD_REDUCE_NC: KernelDef = KernelDef {
    name: "gn_film_bwd_reduce_nc",
    storage: &[R, RW, RW],
    source: Source::Generated(shader::gen_gn_film_bwd_reduce_nc),
};

/// This module's kernels, for the precompile registry (`kernels::find_def`).
pub(crate) static DEFS: &[&KernelDef] = &[
    &GN_FWD,
    &GN_FILM_FWD,
    &GN_BWD_DX,
    &GN_ACT_BWD_DX,
    &GN_FILM_BWD_DX,
    &GN_BWD_DWB,
    &GN_BWD_PARAM,
    &GN_ACT_BWD_DWB,
    &GN_ACT_BWD_PARAM,
    &GN_FILM_BWD_NC,
    &GN_FILM_BWD_REDUCE_C,
    &GN_FILM_BWD_REDUCE_NC,
    split::SPLIT_DEFS[0],
    split::SPLIT_DEFS[1],
    split::SPLIT_DEFS[2],
    split::SPLIT_DEFS[3],
    split::SPLIT_DEFS[4],
    split::SPLIT_DEFS[5],
    split::SPLIT_DEFS[6],
    split::SPLIT_DEFS[7],
    split::SPLIT_DEFS[8],
];

/// Split plan `(splits, chunk_units)` for per-channel `(N, H, W)` or per-`(n, c)` spatial reduction.
fn gn_split_plan(groups_base: usize, units: usize) -> (usize, usize) {
    if units < GN_DWB_SPLIT_MIN_M || groups_base >= 256 {
        return (1, units);
    }
    let s0 = 512usize.div_ceil(groups_base).min((units / GN_DWB_MIN_CHUNK).max(1)).min(64);
    if s0 <= 1 {
        return (1, units);
    }
    let chunk = units.div_ceil(s0);
    (units.div_ceil(chunk), chunk)
}

fn check_gn_dims(
    n: usize,
    c: usize,
    hw: usize,
    num_groups: usize,
    op: &'static str,
) -> Result<(usize, usize, usize, usize)> {
    if num_groups == 0 || c == 0 || !c.is_multiple_of(num_groups) || hw == 0 {
        return Err(GpuError::Shape(format!(
            "{op}: invalid NCHW/groups (n={n}, c={c}, hw={hw}, num_groups={num_groups})"
        )));
    }
    let cpg = c / num_groups;
    let m = prod(&[cpg, hw])?;
    let ng = prod(&[n, num_groups])?;
    let total = prod(&[ng, m])?;
    Ok((cpg, m, ng, total))
}

fn check_film_buf(
    ctx: &GpuContext,
    film: Option<FilmBuf<'_>>,
    n: usize,
    c: usize,
    x_dtype: DType,
    op: &'static str,
) -> Result<()> {
    let Some(f) = film else { return Ok(()) };
    match f.dtype {
        DType::F32 => {}
        DType::F16 if x_dtype == DType::F16 && ctx.caps().shader_f16 => {}
        DType::F16 if x_dtype == DType::F16 => return Err(GpuError::Unsupported("f16")),
        other => {
            return Err(GpuError::Shape(format!(
                "{op}: FiLM parameter dtype {other:?} incompatible with activation dtype {x_dtype:?}"
            )));
        }
    }
    if !f.buf.size().is_multiple_of(4) {
        return Err(GpuError::Shape(format!(
            "{op}: FiLM storage buffer size {} must be a multiple of 4 bytes",
            f.buf.size()
        )));
    }
    if n > 0 {
        let last_row = (n - 1)
            .checked_mul(f.row_stride)
            .and_then(|s| s.checked_add(c))
            .and_then(|s| s.checked_add(f.offset))
            .ok_or_else(|| GpuError::Limit(format!("{op}: FiLM buffer span overflows")))?;
        check_u32_span(last_row, op)?;
        check_buf(f.buf, last_row, f.dtype, op)?;
    }
    Ok(())
}

pub(super) fn spec_with_opt_f16(
    mut spec: Spec,
    weight: Option<(&wgpu::Buffer, DType)>,
    bias: Option<(&wgpu::Buffer, DType)>,
    film_scale: Option<FilmBuf<'_>>,
    film_shift: Option<FilmBuf<'_>>,
    include_b: bool,
    include_film: bool,
) -> Spec {
    if weight.is_some_and(|(_, dt)| dt == DType::F16) {
        spec = spec.bool("W_F16", true);
    }
    if include_b && bias.is_some_and(|(_, dt)| dt == DType::F16) {
        spec = spec.bool("B_F16", true);
    }
    if include_film {
        if film_scale.is_some_and(|f| f.dtype == DType::F16) {
            spec = spec.bool("FS_F16", true);
        }
        if film_shift.is_some_and(|f| f.dtype == DType::F16) {
            spec = spec.bool("FB_F16", true);
        }
    }
    spec
}

pub(super) fn append_bwd_dx_tail(
    mut spec: Spec,
    weight: Option<(&wgpu::Buffer, DType)>,
    bias: Option<(&wgpu::Buffer, DType)>,
    film_scale: Option<FilmBuf<'_>>,
    film_shift: Option<FilmBuf<'_>>,
    act: GroupNormAct,
    has_film: bool,
) -> Spec {
    if weight.is_some_and(|(_, dt)| dt == DType::F16) {
        spec = spec.bool("W_F16", true);
    }
    if has_film {
        spec = spec
            .u32("ACT", act.code())
            .bool("HAS_B", bias.is_some())
            .bool("HAS_FS", film_scale.is_some())
            .bool("HAS_FB", film_shift.is_some());
        spec = spec_with_opt_f16(spec, None, bias, film_scale, film_shift, true, true);
    } else if act != GroupNormAct::None {
        spec = spec.u32("ACT", act.code()).bool("HAS_B", bias.is_some());
        spec = spec_with_opt_f16(spec, None, bias, None, None, true, false);
    }
    spec
}

pub(super) fn push_film_params(
    p: Params,
    film_scale: Option<FilmBuf<'_>>,
    film_shift: Option<FilmBuf<'_>>,
) -> Result<Params> {
    p.uz(film_scale.map_or(0, |f| f.offset))?
        .uz(film_scale.map_or(0, |f| f.row_stride))?
        .uz(film_shift.map_or(0, |f| f.offset))?
        .uz(film_shift.map_or(0, |f| f.row_stride))
}

/// Fused GroupNorm forward over dense NCHW `[n, c, hw]` (`F32` or `F16` activations and params, `F32` stats).
#[allow(clippy::too_many_arguments)]
pub fn group_norm_forward_typed(
    ctx: &GpuContext,
    x: &wgpu::Buffer,
    weight: Option<(&wgpu::Buffer, DType)>,
    bias: Option<(&wgpu::Buffer, DType)>,
    y: &wgpu::Buffer,
    stats: &wgpu::Buffer,
    n: usize,
    c: usize,
    hw: usize,
    num_groups: usize,
    eps: f32,
    dtype: DType,
) -> Result<()> {
    group_norm_film_act_forward(
        ctx,
        x,
        weight,
        bias,
        None,
        None,
        y,
        stats,
        n,
        c,
        hw,
        num_groups,
        eps,
        GroupNormAct::None,
        dtype,
    )
}

/// Fused GroupNorm + optional FiLM `(1 + scale) * y + shift` + optional activation forward over dense NCHW
/// `[n, c, hw]`, writing `y [n, c, hw]` and `stats [n * num_groups, 3]`.
#[allow(clippy::too_many_arguments)]
pub fn group_norm_film_act_forward(
    ctx: &GpuContext,
    x: &wgpu::Buffer,
    weight: Option<(&wgpu::Buffer, DType)>,
    bias: Option<(&wgpu::Buffer, DType)>,
    film_scale: Option<FilmBuf<'_>>,
    film_shift: Option<FilmBuf<'_>>,
    y: &wgpu::Buffer,
    stats: &wgpu::Buffer,
    n: usize,
    c: usize,
    hw: usize,
    num_groups: usize,
    eps: f32,
    act: GroupNormAct,
    dtype: DType,
) -> Result<()> {
    let op = "group_norm_forward";
    check_dtype(ctx, dtype, op)?;
    check_eps(eps, op)?;
    let (cpg, m, ng, total) = check_gn_dims(n, c, hw, num_groups, op)?;
    let stats_len = prod(&[ng, 3])?;
    check_storage_buf(x, total, dtype, op)?;
    check_storage_buf(y, total, dtype, op)?;
    check_storage_buf(stats, stats_len, DType::F32, op)?;
    check_param_buf(ctx, weight, c, dtype, op)?;
    check_param_buf(ctx, bias, c, dtype, op)?;
    check_film_buf(ctx, film_scale, n, c, dtype, op)?;
    check_film_buf(ctx, film_shift, n, c, dtype, op)?;
    let has_film = film_scale.is_some() || film_shift.is_some();
    check_storage_slots(ctx, if has_film { 7 } else { 5 }, op)?;
    if total == 0 {
        return Ok(());
    }
    check_u32_span(total, op)?;
    check_u32_span(stats_len, op)?;
    let vec4 = m.is_multiple_of(4);
    let hw_vec4 = vec4 && hw.is_multiple_of(4);
    let units = if vec4 { m / 4 } else { m };
    let hw_or_hwu = if hw_vec4 { hw / 4 } else { hw };
    let split_slots = if has_film { 8 } else { 6 };
    if ctx.caps().max_storage_buffers >= split_slots
        && let Some((splits, chunk)) = split::group_split_plan(ng, units)
    {
        return split::dispatch_fwd_split(
            ctx, x, weight, bias, film_scale, film_shift, y, stats, ng, cpg, m, units, hw_or_hwu, num_groups,
            vec4, hw_vec4, eps, act, dtype, splits, chunk,
        );
    }
    let mut spec = Spec::new()
        .bool("HAS_W", weight.is_some())
        .bool("HAS_B", bias.is_some())
        .bool("VEC4", vec4)
        .bool("HW_VEC4", hw_vec4)
        .bool("CACHE", units <= GN_CACHE_MAX)
        .f16(dtype == DType::F16)
        .subgroups(use_subgroups(ctx));
    if has_film || act != GroupNormAct::None {
        spec = spec.u32("ACT", act.code());
    }
    spec = spec_with_opt_f16(spec, weight, bias, None, None, true, false);
    if has_film {
        spec = spec_with_opt_f16(
            spec.bool("HAS_FS", film_scale.is_some()).bool("HAS_FB", film_shift.is_some()),
            None,
            None,
            film_scale,
            film_shift,
            false,
            true,
        );
    }
    let mut p = Params::new()
        .uz(ng)?
        .uz(units)?
        .uz(cpg)?
        .uz(hw_or_hwu)?
        .uz(num_groups)?
        .f((1.0 / m as f64) as f32)
        .f(eps)
        .f(eps.sqrt());
    let grid = ctx.grid_1d(ng as u64 * 256, 256)?;
    let (wb, bb) = (weight.map_or(ctx.dummy(), |(b, _)| b), bias.map_or(ctx.dummy(), |(b, _)| b));
    if has_film {
        p = push_film_params(p, film_scale, film_shift)?;
        let k = ctx.kernel(&GN_FILM_FWD, spec)?;
        ctx.dispatch(
            &k,
            &[
                x,
                wb,
                bb,
                film_scale.map_or(ctx.dummy(), |f| f.buf),
                film_shift.map_or(ctx.dummy(), |f| f.buf),
                y,
                stats,
            ],
            &p,
            grid,
        )
    } else {
        let k = ctx.kernel(&GN_FWD, spec)?;
        ctx.dispatch(&k, &[x, wb, bb, y, stats], &p, grid)
    }
}

/// Fused GroupNorm backward over dense NCHW `[n, c, hw]`.
#[allow(clippy::too_many_arguments)]
pub fn group_norm_backward_typed(
    ctx: &GpuContext,
    x: &wgpu::Buffer,
    grad: &wgpu::Buffer,
    weight: Option<(&wgpu::Buffer, DType)>,
    stats: &wgpu::Buffer,
    dx: Option<&wgpu::Buffer>,
    dweight: Option<&wgpu::Buffer>,
    dbias: Option<&wgpu::Buffer>,
    n: usize,
    c: usize,
    hw: usize,
    num_groups: usize,
    dtype: DType,
) -> Result<()> {
    group_norm_film_act_backward(
        ctx,
        x,
        grad,
        weight,
        None,
        None,
        None,
        stats,
        dx,
        dweight,
        dbias,
        None,
        None,
        n,
        c,
        hw,
        num_groups,
        GroupNormAct::None,
        dtype,
    )
}

/// Fused GroupNorm + optional FiLM + optional activation backward over dense NCHW `[n, c, hw]`.
#[allow(clippy::too_many_arguments)]
pub fn group_norm_film_act_backward(
    ctx: &GpuContext,
    x: &wgpu::Buffer,
    grad: &wgpu::Buffer,
    weight: Option<(&wgpu::Buffer, DType)>,
    bias: Option<(&wgpu::Buffer, DType)>,
    film_scale: Option<FilmBuf<'_>>,
    film_shift: Option<FilmBuf<'_>>,
    stats: &wgpu::Buffer,
    dx: Option<&wgpu::Buffer>,
    dweight: Option<&wgpu::Buffer>,
    dbias: Option<&wgpu::Buffer>,
    dfilm_scale: Option<&wgpu::Buffer>,
    dfilm_shift: Option<&wgpu::Buffer>,
    n: usize,
    c: usize,
    hw: usize,
    num_groups: usize,
    act: GroupNormAct,
    dtype: DType,
) -> Result<()> {
    let op = "group_norm_backward";
    check_dtype(ctx, dtype, op)?;
    let (cpg, m, ng, total) = check_gn_dims(n, c, hw, num_groups, op)?;
    let stats_len = prod(&[ng, 3])?;
    let nc = prod(&[n, c])?;
    for buf in [x, grad] {
        check_storage_buf(buf, total, dtype, op)?;
    }
    if let Some(dx_buf) = dx {
        check_storage_buf(dx_buf, total, dtype, op)?;
    }
    check_storage_buf(stats, stats_len, DType::F32, op)?;
    check_param_buf(ctx, weight, c, dtype, op)?;
    check_param_buf(ctx, bias, c, dtype, op)?;
    check_film_buf(ctx, film_scale, n, c, dtype, op)?;
    check_film_buf(ctx, film_shift, n, c, dtype, op)?;
    for opt in [dweight, dbias].into_iter().flatten() {
        check_storage_buf(opt, c, DType::F32, op)?;
    }
    for opt in [dfilm_scale, dfilm_shift].into_iter().flatten() {
        check_storage_buf(opt, nc, DType::F32, op)?;
    }
    let has_film = film_scale.is_some() || film_shift.is_some();
    let need_any_film_grad = dfilm_scale.is_some() || dfilm_shift.is_some();
    let use_film_path = has_film || need_any_film_grad;
    let max_slots = if use_film_path {
        8
    } else if act != GroupNormAct::None {
        7
    } else {
        5
    };
    check_storage_slots(ctx, max_slots, op)?;
    if total == 0 {
        for opt in [dweight, dbias].into_iter().flatten() {
            strided::fill_words(ctx, opt, c, 0, 0)?;
        }
        return Ok(());
    }
    if dx.is_none() && dweight.is_none() && dbias.is_none() && dfilm_scale.is_none() && dfilm_shift.is_none()
    {
        return Ok(());
    }
    check_u32_span(total, op)?;
    check_u32_span(stats_len, op)?;
    let half = dtype == DType::F16;
    let sg = use_subgroups(ctx);

    if let Some(dx_buf) = dx {
        let vec4 = m.is_multiple_of(4);
        let hw_vec4 = vec4 && hw.is_multiple_of(4);
        let units = if vec4 { m / 4 } else { m };
        let hw_or_hwu = if hw_vec4 { hw / 4 } else { hw };
        if let Some((splits, chunk)) = split::group_split_plan(ng, units) {
            split::dispatch_bwd_dx_split(
                ctx, x, grad, weight, bias, film_scale, film_shift, stats, dx_buf, ng, cpg, m, units,
                hw_or_hwu, num_groups, vec4, hw_vec4, act, dtype, splits, chunk,
            )?;
        } else {
            let dx_spec = append_bwd_dx_tail(
                Spec::new()
                    .bool("HAS_W", weight.is_some())
                    .bool("VEC4", vec4)
                    .bool("HW_VEC4", hw_vec4)
                    .bool("CACHE", units <= GN_CACHE_MAX)
                    .f16(half)
                    .subgroups(sg),
                weight,
                bias,
                film_scale,
                film_shift,
                act,
                has_film,
            );
            let mut p_dx = Params::new()
                .uz(ng)?
                .uz(units)?
                .uz(cpg)?
                .uz(hw_or_hwu)?
                .uz(num_groups)?
                .f((1.0 / m as f64) as f32);
            let grid = ctx.grid_1d(ng as u64 * 256, 256)?;
            let (wb, bb) = (weight.map_or(ctx.dummy(), |(b, _)| b), bias.map_or(ctx.dummy(), |(b, _)| b));
            if has_film {
                p_dx = push_film_params(p_dx, film_scale, film_shift)?;
                let k_dx = ctx.kernel(&GN_FILM_BWD_DX, dx_spec)?;
                let (fsb, fbb) =
                    (film_scale.map_or(ctx.dummy(), |f| f.buf), film_shift.map_or(ctx.dummy(), |f| f.buf));
                ctx.dispatch(&k_dx, &[x, grad, wb, bb, fsb, fbb, stats, dx_buf], &p_dx, grid)?;
            } else if act != GroupNormAct::None {
                let k_dx = ctx.kernel(&GN_ACT_BWD_DX, dx_spec)?;
                ctx.dispatch(&k_dx, &[x, grad, wb, bb, stats, dx_buf], &p_dx, grid)?;
            } else {
                let k_dx = ctx.kernel(&GN_BWD_DX, dx_spec)?;
                ctx.dispatch(&k_dx, &[x, grad, wb, stats, dx_buf], &p_dx, grid)?;
            }
        }
    }

    if dweight.is_none() && dbias.is_none() && dfilm_scale.is_none() && dfilm_shift.is_none() {
        return Ok(());
    }
    let dwb_vec4 = hw.is_multiple_of(4);
    let hw_u = if dwb_vec4 { hw / 4 } else { hw };

    if use_film_path {
        let mask: u32 = u32::from(dweight.is_some())
            | (u32::from(dbias.is_some()) << 1)
            | (u32::from(dfilm_scale.is_some()) << 2)
            | (u32::from(dfilm_shift.is_some()) << 3);
        let slots = mask.count_ones() as usize;
        let (splits, chunk) = gn_split_plan(nc, hw_u);
        let plane = prod(&[splits, nc])?;
        let part_len = prod(&[slots, plane])?;
        check_u32_span(plane, op)?;
        check_u32_span(part_len, op)?;
        check_u32_span(prod(&[splits, chunk])?, op)?;
        let part = ctx.alloc(DType::F32.bytes(part_len))?;
        let nc_spec = spec_with_opt_f16(
            Spec::new()
                .u32("ACT", act.code())
                .u32("MASK", mask)
                .bool("HAS_W", weight.is_some())
                .bool("HAS_B", bias.is_some())
                .bool("HAS_FS", film_scale.is_some())
                .bool("HAS_FB", film_shift.is_some())
                .bool("VEC4", dwb_vec4)
                .f16(half)
                .subgroups(sg),
            weight,
            bias,
            film_scale,
            film_shift,
            true,
            true,
        );
        let k_nc = ctx.kernel(&GN_FILM_BWD_NC, nc_spec)?;
        let p_nc = push_film_params(
            Params::new().uz(n)?.uz(c)?.uz(hw_u)?.uz(cpg)?.uz(num_groups)?.uz(splits)?.uz(chunk)?,
            film_scale,
            film_shift,
        )?;
        ctx.dispatch(
            &k_nc,
            &[
                x,
                grad,
                weight.map_or(ctx.dummy(), |(b, _)| b),
                bias.map_or(ctx.dummy(), |(b, _)| b),
                film_scale.map_or(ctx.dummy(), |f| f.buf),
                film_shift.map_or(ctx.dummy(), |f| f.buf),
                stats,
                part.raw(),
            ],
            &p_nc,
            ctx.grid_1d(plane as u64 * 256, 256)?,
        )?;

        let mut next_slot = 0usize;
        let mut take_off = |on: bool| -> usize {
            if on {
                let off = next_slot * plane;
                next_slot += 1;
                off
            } else {
                0
            }
        };
        let off_w = take_off(dweight.is_some());
        let off_b = take_off(dbias.is_some());
        let off_fs = take_off(dfilm_scale.is_some());
        let off_fb = take_off(dfilm_shift.is_some());

        if dweight.is_some() || dbias.is_some() {
            let mode = u32::from(dweight.is_some()) | (u32::from(dbias.is_some()) << 1);
            let k_c = ctx.kernel(&GN_FILM_BWD_REDUCE_C, Spec::new().u32("MODE", mode).subgroups(sg))?;
            let sn = prod(&[splits, n])?;
            check_u32_span(sn, op)?;
            let p_c = Params::new().uz(c)?.uz(sn)?.uz(off_w)?.uz(off_b)?;
            ctx.dispatch(
                &k_c,
                &[part.raw(), dweight.unwrap_or(ctx.dummy()), dbias.unwrap_or(ctx.dummy())],
                &p_c,
                ctx.grid_1d(c as u64 * 256, 256)?,
            )?;
        }
        if dfilm_scale.is_some() || dfilm_shift.is_some() {
            let mode = u32::from(dfilm_scale.is_some()) | (u32::from(dfilm_shift.is_some()) << 1);
            let k_rnc = ctx.kernel(&GN_FILM_BWD_REDUCE_NC, Spec::new().u32("MODE", mode))?;
            let p_rnc = Params::new().uz(nc)?.uz(splits)?.uz(off_fs)?.uz(off_fb)?;
            ctx.dispatch(
                &k_rnc,
                &[part.raw(), dfilm_scale.unwrap_or(ctx.dummy()), dfilm_shift.unwrap_or(ctx.dummy())],
                &p_rnc,
                ctx.grid_1d(nc as u64, 256)?,
            )?;
        }
        return Ok(());
    }

    let m_u = prod(&[n, hw_u])?;
    let (splits, chunk) = gn_split_plan(c, m_u);
    let groups = prod(&[splits, c])?;
    check_u32_span(groups, op)?;
    check_u32_span(prod(&[splits, chunk])?, op)?;
    let p_dwb = Params::new().uz(c)?.uz(hw_u)?.uz(m_u)?.uz(cpg)?.uz(num_groups)?.uz(splits)?.uz(chunk)?;
    let grid = ctx.grid_1d(groups as u64 * 256, 256)?;
    let finish = |part: &wgpu::Buffer, dst: &wgpu::Buffer| {
        reduce::reduce_as(ctx, reduce::ReduceOp::Sum, (part, DType::F32), (dst, DType::F32), 1, splits, c)
    };
    let with_act = act != GroupNormAct::None;
    let mut base_spec = Spec::new().bool("VEC4", dwb_vec4).f16(half).subgroups(sg);
    if with_act {
        base_spec = spec_with_opt_f16(
            base_spec.u32("ACT", act.code()).bool("HAS_W", weight.is_some()).bool("HAS_B", bias.is_some()),
            weight,
            bias,
            None,
            None,
            true,
            false,
        );
    }
    let w_buf = weight.map_or(ctx.dummy(), |(b, _)| b);
    let b_buf = bias.map_or(ctx.dummy(), |(b, _)| b);
    match (dweight, dbias) {
        (Some(dw), Some(db)) => {
            let def = if with_act { &GN_ACT_BWD_DWB } else { &GN_BWD_DWB };
            let k = ctx.kernel(def, base_spec)?;
            let run = |o0: &wgpu::Buffer, o1: &wgpu::Buffer| {
                if with_act {
                    ctx.dispatch(&k, &[x, grad, w_buf, b_buf, stats, o0, o1], &p_dwb, grid)
                } else {
                    ctx.dispatch(&k, &[x, grad, stats, o0, o1], &p_dwb, grid)
                }
            };
            if splits == 1 {
                run(dw, db)?;
            } else {
                let bytes = DType::F32.bytes(groups);
                let (pw, pb) = (ctx.alloc(bytes)?, ctx.alloc(bytes)?);
                run(pw.raw(), pb.raw())?;
                finish(pw.raw(), dw)?;
                finish(pb.raw(), db)?;
            }
        }
        (Some(out), None) | (None, Some(out)) => {
            let mode = u32::from(dweight.is_none());
            let def = if with_act { &GN_ACT_BWD_PARAM } else { &GN_BWD_PARAM };
            let k = ctx.kernel(def, base_spec.u32("MODE", mode))?;
            let run = |o0: &wgpu::Buffer| {
                if with_act {
                    ctx.dispatch(&k, &[x, grad, w_buf, b_buf, stats, o0], &p_dwb, grid)
                } else {
                    ctx.dispatch(&k, &[x, grad, stats, o0], &p_dwb, grid)
                }
            };
            if splits == 1 {
                run(out)?;
            } else {
                let part = ctx.alloc(DType::F32.bytes(groups))?;
                run(part.raw())?;
                finish(part.raw(), out)?;
            }
        }
        (None, None) => unreachable!(),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn group_norm_portable_emits_no_subgroup_tokens() {
        for (def, spec) in [
            (
                &GN_FWD,
                Spec::new()
                    .u32("ACT", 1)
                    .bool("HAS_W", true)
                    .bool("HAS_B", true)
                    .bool("VEC4", true)
                    .bool("HW_VEC4", true)
                    .bool("CACHE", true)
                    .subgroups(false),
            ),
            (
                &GN_FILM_FWD,
                Spec::new()
                    .u32("ACT", 2)
                    .bool("HAS_W", true)
                    .bool("HAS_B", true)
                    .bool("HAS_FS", true)
                    .bool("HAS_FB", true)
                    .bool("VEC4", true)
                    .bool("HW_VEC4", false)
                    .bool("CACHE", true)
                    .subgroups(false),
            ),
            (
                &GN_BWD_DX,
                Spec::new()
                    .bool("HAS_W", true)
                    .bool("VEC4", true)
                    .bool("HW_VEC4", false)
                    .bool("CACHE", false)
                    .subgroups(false),
            ),
            (
                &GN_ACT_BWD_DX,
                Spec::new()
                    .u32("ACT", 1)
                    .bool("HAS_W", true)
                    .bool("HAS_B", true)
                    .bool("VEC4", true)
                    .bool("HW_VEC4", true)
                    .bool("CACHE", true)
                    .subgroups(false),
            ),
            (
                &GN_FILM_BWD_DX,
                Spec::new()
                    .u32("ACT", 2)
                    .bool("HAS_W", true)
                    .bool("HAS_B", true)
                    .bool("HAS_FS", true)
                    .bool("HAS_FB", true)
                    .bool("VEC4", true)
                    .bool("HW_VEC4", false)
                    .bool("CACHE", false)
                    .subgroups(false),
            ),
            (&GN_BWD_DWB, Spec::new().bool("VEC4", true).subgroups(false)),
            (&GN_BWD_PARAM, Spec::new().bool("VEC4", false).u32("MODE", 0).subgroups(false)),
            (
                &GN_ACT_BWD_DWB,
                Spec::new()
                    .u32("ACT", 1)
                    .bool("HAS_W", true)
                    .bool("HAS_B", true)
                    .bool("VEC4", true)
                    .subgroups(false),
            ),
            (
                &GN_ACT_BWD_PARAM,
                Spec::new()
                    .u32("ACT", 2)
                    .u32("MODE", 1)
                    .bool("HAS_W", true)
                    .bool("HAS_B", true)
                    .bool("VEC4", false)
                    .subgroups(false),
            ),
            (
                &GN_FILM_BWD_NC,
                Spec::new()
                    .u32("ACT", 1)
                    .u32("MASK", 15)
                    .bool("HAS_W", true)
                    .bool("HAS_B", true)
                    .bool("HAS_FS", true)
                    .bool("HAS_FB", true)
                    .bool("VEC4", true)
                    .subgroups(false),
            ),
            (&GN_FILM_BWD_REDUCE_C, Spec::new().u32("MODE", 3).subgroups(false)),
            (&GN_FILM_BWD_REDUCE_NC, Spec::new().u32("MODE", 3).subgroups(false)),
        ] {
            let wgsl = crate::pipeline::render(def, &spec);
            assert!(!wgsl.contains("subgroup"), "portable {} emitted subgroup token:\n{wgsl}", def.name);
            if matches!(def.name, "gn_fwd" | "gn_film_fwd") {
                assert!(
                    wgsl.contains("workgroupUniformLoad"),
                    "{} portable must return uniform reduction via workgroupUniformLoad",
                    def.name
                );
            }
        }
    }

    #[test]
    fn gn_fwd_scale_helpers_are_branchless_single_return_for_dx12_fxc() {
        for def in [&GN_FWD, &GN_FILM_FWD] {
            let has_film = def.name == "gn_film_fwd";
            for &cache in &[true, false] {
                for &vec4 in &[true, false] {
                    for &sg in &[false, true] {
                        let mut spec = Spec::new()
                            .u32("ACT", 2)
                            .bool("HAS_W", true)
                            .bool("HAS_B", true)
                            .bool("VEC4", vec4)
                            .bool("HW_VEC4", vec4)
                            .bool("CACHE", cache)
                            .subgroups(sg);
                        if has_film {
                            spec = spec.bool("HAS_FS", true).bool("HAS_FB", true);
                        }
                        let wgsl = crate::pipeline::render(def, &spec);
                        assert!(
                            wgsl.contains("workgroupUniformLoad"),
                            "{} must keep workgroupUniformLoad for uniform reductions",
                            def.name
                        );
                        for fn_hdr in ["fn gn_need_scale(", "fn gn_scale_params("] {
                            let start = wgsl.find(fn_hdr).unwrap_or_else(|| {
                                panic!("{} missing {fn_hdr} ({})", def.name, spec.describe())
                            });
                            let body_end = wgsl[start..].find("\n}\n").unwrap();
                            let body = &wgsl[start..start + body_end];
                            assert_eq!(
                                body.matches("return ").count(),
                                1,
                                "{} {fn_hdr} must stay single-return to avoid DX12 FXC X4000/X3663",
                                def.name
                            );
                            assert!(
                                !body.contains("if ("),
                                "{} {fn_hdr} must stay branchless to avoid DX12 FXC X4000/X3663",
                                def.name
                            );
                        }
                    }
                }
            }
        }
    }
}
