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

use super::layer_norm::{check_eps, check_param_buf};
use super::{
    check_storage_buf, check_storage_slots, check_strided_param_buf, check_u32_span, prod, push_uz,
    run_split_sum_pair, spec_opt_flags, split_k_plan, strided, use_subgroups,
};
use crate::DType;
use crate::context::GpuContext;
use crate::error::{GpuError, Result};
use crate::kernels::gemm::check_dtype;
use crate::pipeline::{Access, KernelDef, Params, Spec};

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

static GN_FWD: KernelDef =
    KernelDef::generated("gn_fwd", &[R, R, R, RW, RW], |s| shader::gen_gn_fwd(s, false));
static GN_FILM_FWD: KernelDef =
    KernelDef::generated("gn_film_fwd", &[R, R, R, R, R, RW, RW], |s| shader::gen_gn_fwd(s, true));
static GN_BWD_DX: KernelDef =
    KernelDef::generated("gn_bwd_dx", &[R, R, R, R, RW], |s| shader::gen_gn_bwd_dx(s, false, false));
static GN_ACT_BWD_DX: KernelDef =
    KernelDef::generated("gn_act_bwd_dx", &[R, R, R, R, R, RW], |s| shader::gen_gn_bwd_dx(s, true, false));
static GN_FILM_BWD_DX: KernelDef = KernelDef::generated("gn_film_bwd_dx", &[R, R, R, R, R, R, R, RW], |s| {
    shader::gen_gn_bwd_dx(s, true, true)
});
static GN_BWD_DWB: KernelDef =
    KernelDef::generated("gn_bwd_dwb", &[R, R, R, RW, RW], |s| shader::gen_gn_bwd_dwb(s, true, false));
static GN_BWD_PARAM: KernelDef =
    KernelDef::generated("gn_bwd_param", &[R, R, R, RW], |s| shader::gen_gn_bwd_dwb(s, false, false));
static GN_ACT_BWD_DWB: KernelDef = KernelDef::generated("gn_act_bwd_dwb", &[R, R, R, R, R, RW, RW], |s| {
    shader::gen_gn_bwd_dwb(s, true, true)
});
static GN_ACT_BWD_PARAM: KernelDef = KernelDef::generated("gn_act_bwd_param", &[R, R, R, R, R, RW], |s| {
    shader::gen_gn_bwd_dwb(s, false, true)
});
static GN_FILM_BWD_NC: KernelDef =
    KernelDef::generated("gn_film_bwd_nc", &[R, R, R, R, R, R, R, RW], shader::gen_gn_film_bwd_nc);
static GN_FILM_BWD_REDUCE_C: KernelDef =
    KernelDef::generated("gn_film_bwd_reduce_c", &[R, RW, RW], shader::gen_gn_film_bwd_reduce_c);
static GN_FILM_BWD_REDUCE_NC: KernelDef =
    KernelDef::generated("gn_film_bwd_reduce_nc", &[R, RW, RW], shader::gen_gn_film_bwd_reduce_nc);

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

/// Optional channel weights, bias and sample-dependent FiLM transforms.
#[derive(Clone, Copy)]
pub(super) struct GnAffine<'a> {
    pub w: Option<(&'a wgpu::Buffer, DType)>,
    pub b: Option<(&'a wgpu::Buffer, DType)>,
    pub fs: Option<FilmBuf<'a>>,
    pub fb: Option<FilmBuf<'a>>,
}

/// Group sizes, vectorization and activation choices for one normalization dispatch.
#[derive(Clone, Copy)]
pub(super) struct GnGeom {
    pub ng: usize,
    pub cpg: usize,
    pub m: usize,
    pub units: usize,
    pub hw_or_hwu: usize,
    pub num_groups: usize,
    pub vec4: bool,
    pub hw_vec4: bool,
    pub act: GroupNormAct,
    pub dtype: DType,
}

impl GnGeom {
    fn new(
        ng: usize,
        cpg: usize,
        m: usize,
        hw: usize,
        num_groups: usize,
        act: GroupNormAct,
        dtype: DType,
    ) -> Self {
        let vec4 = m.is_multiple_of(4);
        let hw_vec4 = vec4 && hw.is_multiple_of(4);
        Self {
            ng,
            cpg,
            m,
            units: if vec4 { m / 4 } else { m },
            hw_or_hwu: if hw_vec4 { hw / 4 } else { hw },
            num_groups,
            vec4,
            hw_vec4,
            act,
            dtype,
        }
    }
}

impl<'a> GnAffine<'a> {
    /// Return whether either sample-dependent transform is present.
    pub(super) fn has_film(&self) -> bool {
        self.fs.is_some() || self.fb.is_some()
    }

    /// Supply the channel weight and bias bindings, substituting dummy buffers when absent.
    pub(super) fn wb_bufs(&self, ctx: &'a GpuContext) -> (&'a wgpu::Buffer, &'a wgpu::Buffer) {
        (self.w.map_or(ctx.dummy(), |(b, _)| b), self.b.map_or(ctx.dummy(), |(b, _)| b))
    }

    /// Supply the FiLM scale and shift bindings, substituting dummy buffers when absent.
    pub(super) fn film_bufs(&self, ctx: &'a GpuContext) -> (&'a wgpu::Buffer, &'a wgpu::Buffer) {
        (self.fs.map_or(ctx.dummy(), |f| f.buf), self.fb.map_or(ctx.dummy(), |f| f.buf))
    }

    fn dtype_flags(&self) -> [(&'static str, bool); 4] {
        [
            ("W_F16", self.w.is_some_and(|(_, dt)| dt == DType::F16)),
            ("B_F16", self.b.is_some_and(|(_, dt)| dt == DType::F16)),
            ("FS_F16", self.fs.is_some_and(|f| f.dtype == DType::F16)),
            ("FB_F16", self.fb.is_some_and(|f| f.dtype == DType::F16)),
        ]
    }

    /// Build a forward key, omitting cache selection for split kernels.
    pub(super) fn fwd_spec(&self, g: &GnGeom, cache: Option<bool>, sg: bool) -> Spec {
        let has_film = self.has_film();
        let mut spec = Spec::new()
            .bool("HAS_W", self.w.is_some())
            .bool("HAS_B", self.b.is_some())
            .bool("VEC4", g.vec4)
            .bool("HW_VEC4", g.hw_vec4);
        if let Some(c) = cache {
            spec = spec.bool("CACHE", c);
        }
        spec = spec.f16(g.dtype == DType::F16).subgroups(sg);
        if has_film || g.act != GroupNormAct::None {
            spec = spec.u32("ACT", g.act.code());
        }
        // Warm-up lists preserve the field order of each kernel, including optional types.
        let [w, b, fs, fb] = self.dtype_flags();
        spec = spec_opt_flags(spec, &[w, b]);
        if has_film {
            spec = spec.bool("HAS_FS", self.fs.is_some()).bool("HAS_FB", self.fb.is_some());
            spec = spec_opt_flags(spec, &[fs, fb]);
        }
        spec
    }

    /// Append the input-gradient flags in the order recorded by the warm-up cache.
    pub(super) fn append_bwd_dx_tail(&self, spec: Spec, act: GroupNormAct) -> Spec {
        let [w, b, fs, fb] = self.dtype_flags();
        let mut spec = spec_opt_flags(spec, &[w]);
        let has_film = self.has_film();
        if has_film || act != GroupNormAct::None {
            spec = spec.u32("ACT", act.code()).bool("HAS_B", self.b.is_some());
            if has_film {
                spec = spec.bool("HAS_FS", self.fs.is_some()).bool("HAS_FB", self.fb.is_some());
            }
            spec = spec_opt_flags(spec, &[b, fs, fb]);
        }
        spec
    }

    /// Append FiLM offsets and strides to the parameter block.
    pub(super) fn push_film(&self, p: Params) -> Result<Params> {
        push_uz(
            p,
            &[
                self.fs.map_or(0, |f| f.offset),
                self.fs.map_or(0, |f| f.row_stride),
                self.fb.map_or(0, |f| f.offset),
                self.fb.map_or(0, |f| f.row_stride),
            ],
        )
    }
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

fn check_gn_params(
    ctx: &GpuContext,
    stats: &wgpu::Buffer,
    aff: &GnAffine<'_>,
    [n, c, stats_len]: [usize; 3],
    dtype: DType,
    op: &'static str,
) -> Result<()> {
    check_storage_buf(stats, stats_len, DType::F32, op)?;
    check_param_buf(ctx, aff.w, c, dtype, op)?;
    check_param_buf(ctx, aff.b, c, dtype, op)?;
    for f in [aff.fs, aff.fb] {
        check_strided_param_buf(
            ctx,
            f.map(|x| (x.buf, x.dtype, x.offset, x.row_stride)),
            n,
            c,
            dtype,
            None,
            op,
        )?;
    }
    Ok(())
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
    let aff = GnAffine { w: weight, b: bias, fs: film_scale, fb: film_shift };
    check_gn_params(ctx, stats, &aff, [n, c, stats_len], dtype, op)?;
    let has_film = aff.has_film();
    check_storage_slots(ctx, if has_film { 7 } else { 5 }, op)?;
    if total == 0 {
        return Ok(());
    }
    check_u32_span(total, op)?;
    check_u32_span(stats_len, op)?;
    let geom = GnGeom::new(ng, cpg, m, hw, num_groups, act, dtype);
    if ctx.caps().max_storage_buffers >= if has_film { 8 } else { 6 }
        && let Some((splits, chunk)) = split::group_split_plan(ng, geom.units)
    {
        return split::dispatch_fwd_split(ctx, x, &aff, y, stats, &geom, eps, splits, chunk);
    }
    let spec = aff.fwd_spec(&geom, Some(geom.units <= GN_CACHE_MAX), use_subgroups(ctx));
    let mut p = push_uz(Params::new(), &[ng, geom.units, cpg, geom.hw_or_hwu, num_groups])?
        .f((1.0 / m as f64) as f32)
        .f(eps)
        .f(eps.sqrt());
    let grid = ctx.grid_1d(ng as u64 * 256, 256)?;
    let (wb, bb) = aff.wb_bufs(ctx);
    if has_film {
        p = aff.push_film(p)?;
        let (fsb, fbb) = aff.film_bufs(ctx);
        let k = ctx.kernel(&GN_FILM_FWD, spec)?;
        ctx.dispatch(&k, &[x, wb, bb, fsb, fbb, y, stats], &p, grid)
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
    let aff = GnAffine { w: weight, b: bias, fs: film_scale, fb: film_shift };
    check_gn_params(ctx, stats, &aff, [n, c, stats_len], dtype, op)?;
    for opt in [dweight, dbias].into_iter().flatten() {
        check_storage_buf(opt, c, DType::F32, op)?;
    }
    for opt in [dfilm_scale, dfilm_shift].into_iter().flatten() {
        check_storage_buf(opt, nc, DType::F32, op)?;
    }
    let has_film = aff.has_film();
    let use_film_path = has_film || dfilm_scale.is_some() || dfilm_shift.is_some();
    check_storage_slots(
        ctx,
        if use_film_path {
            8
        } else if act != GroupNormAct::None {
            7
        } else {
            5
        },
        op,
    )?;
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
    let (half, sg) = (dtype == DType::F16, use_subgroups(ctx));
    let (wb, bb) = aff.wb_bufs(ctx);

    if let Some(dx_buf) = dx {
        let geom = GnGeom::new(ng, cpg, m, hw, num_groups, act, dtype);
        if let Some((splits, chunk)) = split::group_split_plan(ng, geom.units) {
            split::dispatch_bwd_dx_split(ctx, x, grad, &aff, stats, dx_buf, &geom, splits, chunk)?;
        } else {
            let dx_spec = aff.append_bwd_dx_tail(
                Spec::new()
                    .bool("HAS_W", weight.is_some())
                    .bool("VEC4", geom.vec4)
                    .bool("HW_VEC4", geom.hw_vec4)
                    .bool("CACHE", geom.units <= GN_CACHE_MAX)
                    .f16(half)
                    .subgroups(sg),
                act,
            );
            let mut p_dx = push_uz(Params::new(), &[ng, geom.units, cpg, geom.hw_or_hwu, num_groups])?
                .f((1.0 / m as f64) as f32);
            let grid = ctx.grid_1d(ng as u64 * 256, 256)?;
            if has_film {
                p_dx = aff.push_film(p_dx)?;
                let (fsb, fbb) = aff.film_bufs(ctx);
                let k_dx = ctx.kernel(&GN_FILM_BWD_DX, dx_spec)?;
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
        let (splits, chunk) = split_k_plan(nc, hw_u, GN_DWB_SPLIT_MIN_M, GN_DWB_MIN_CHUNK, 64);
        let (plane, part_len) = (prod(&[splits, nc])?, prod(&[slots, splits, nc])?);
        check_u32_span(plane, op)?;
        check_u32_span(part_len, op)?;
        check_u32_span(prod(&[splits, chunk])?, op)?;
        let part = ctx.alloc(DType::F32.bytes(part_len))?;
        let nc_spec = spec_opt_flags(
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
            &aff.dtype_flags(),
        );
        let k_nc = ctx.kernel(&GN_FILM_BWD_NC, nc_spec)?;
        let p_nc = aff.push_film(push_uz(Params::new(), &[n, c, hw_u, cpg, num_groups, splits, chunk])?)?;
        let (fsb, fbb) = aff.film_bufs(ctx);
        ctx.dispatch(
            &k_nc,
            &[x, grad, wb, bb, fsb, fbb, stats, part.raw()],
            &p_nc,
            ctx.grid_1d(plane as u64 * 256, 256)?,
        )?;

        let mut next_slot = 0usize;
        let mut take_off = |on: bool| {
            if on {
                let o = next_slot * plane;
                next_slot += 1;
                o
            } else {
                0
            }
        };
        let (off_w, off_b) = (take_off(dweight.is_some()), take_off(dbias.is_some()));
        let (off_fs, off_fb) = (take_off(dfilm_scale.is_some()), take_off(dfilm_shift.is_some()));

        let dispatch_red = |def: &'static KernelDef,
                            sg_opt: Option<bool>,
                            (a, b): (Option<&wgpu::Buffer>, Option<&wgpu::Buffer>),
                            dims: [usize; 4],
                            grid|
         -> Result<()> {
            if a.is_none() && b.is_none() {
                return Ok(());
            }
            let mut sp = Spec::new().u32("MODE", u32::from(a.is_some()) | (u32::from(b.is_some()) << 1));
            if let Some(s) = sg_opt {
                sp = sp.subgroups(s);
            }
            let k = ctx.kernel(def, sp)?;
            ctx.dispatch(
                &k,
                &[part.raw(), a.unwrap_or(ctx.dummy()), b.unwrap_or(ctx.dummy())],
                &push_uz(Params::new(), &dims)?,
                grid,
            )
        };
        if dweight.is_some() || dbias.is_some() {
            let sn = prod(&[splits, n])?;
            check_u32_span(sn, op)?;
            dispatch_red(
                &GN_FILM_BWD_REDUCE_C,
                Some(sg),
                (dweight, dbias),
                [c, sn, off_w, off_b],
                ctx.grid_1d(c as u64 * 256, 256)?,
            )?;
        }
        return dispatch_red(
            &GN_FILM_BWD_REDUCE_NC,
            None,
            (dfilm_scale, dfilm_shift),
            [nc, splits, off_fs, off_fb],
            ctx.grid_1d(nc as u64, 256)?,
        );
    }

    let m_u = prod(&[n, hw_u])?;
    let (splits, chunk) = split_k_plan(c, m_u, GN_DWB_SPLIT_MIN_M, GN_DWB_MIN_CHUNK, 64);
    let groups = prod(&[splits, c])?;
    check_u32_span(groups, op)?;
    check_u32_span(prod(&[splits, chunk])?, op)?;
    let p_dwb = push_uz(Params::new(), &[c, hw_u, m_u, cpg, num_groups, splits, chunk])?;
    let grid = ctx.grid_1d(groups as u64 * 256, 256)?;
    let with_act = act != GroupNormAct::None;
    let mut base_spec = Spec::new().bool("VEC4", dwb_vec4).f16(half).subgroups(sg);
    if with_act {
        let [w, b, ..] = aff.dtype_flags();
        base_spec = spec_opt_flags(
            base_spec.u32("ACT", act.code()).bool("HAS_W", weight.is_some()).bool("HAS_B", bias.is_some()),
            &[w, b],
        );
    }
    let (outs, def, spec) = match (dweight, dbias) {
        (Some(dw), Some(db)) => {
            ((dw, Some(db)), if with_act { &GN_ACT_BWD_DWB } else { &GN_BWD_DWB }, base_spec)
        }
        (Some(out), None) | (None, Some(out)) => (
            (out, None),
            if with_act { &GN_ACT_BWD_PARAM } else { &GN_BWD_PARAM },
            base_spec.u32("MODE", u32::from(dweight.is_none())),
        ),
        (None, None) => unreachable!(),
    };
    let k = ctx.kernel(def, spec)?;
    run_split_sum_pair(ctx, splits, c, outs, |o0, o1| {
        let mut bufs = [ctx.dummy(); 7];
        let mut n_b = if with_act {
            bufs[..5].copy_from_slice(&[x, grad, wb, bb, stats]);
            5
        } else {
            bufs[..3].copy_from_slice(&[x, grad, stats]);
            3
        };
        bufs[n_b] = o0;
        n_b += 1;
        if let Some(o1) = o1 {
            bufs[n_b] = o1;
            n_b += 1;
        }
        ctx.dispatch(&k, &bufs[..n_b], &p_dwb, grid)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalization_checks_input_before_incompatible_parameters() {
        let Some(ctx) = crate::tests::ctx() else { return };
        let x = ctx.dummy();
        let output = ctx.alloc(4096).unwrap();
        let y = output.raw();
        let weight = Some((y, DType::F16));
        let gn = group_norm_forward_typed(&ctx, x, weight, None, y, y, 1, 4, 256, 1, 1e-5, DType::F32);
        let ln = crate::kernels::layer_norm::layer_norm_adaln_forward(
            &ctx,
            x,
            weight,
            None,
            None,
            None,
            y,
            y,
            1,
            4,
            256,
            1e-5,
            DType::F32,
        );
        for (result, op) in [(gn, "group_norm_forward"), (ln, "layer_norm_adaln_forward")] {
            let GpuError::Shape(msg) = result.unwrap_err() else { panic!("{op} input should fail first") };
            assert!(msg.starts_with(&format!("{op}: buffer of ")), "{msg}");
        }
    }

    #[test]
    fn group_norm_portable_emits_no_subgroup_tokens() {
        let affine = Spec::new().u32("ACT", 1).flags(&["HAS_W", "HAS_B", "VEC4"], true);
        let film = Spec::new()
            .u32("ACT", 2)
            .flags(&["HAS_W", "HAS_B", "HAS_FS", "HAS_FB", "VEC4"], true)
            .bool("HW_VEC4", false);
        for (def, spec) in [
            (&GN_FWD, affine.clone().flags(&["HW_VEC4", "CACHE"], true)),
            (&GN_FILM_FWD, film.clone().bool("CACHE", true)),
            (&GN_BWD_DX, Spec::new().flags(&["HAS_W", "VEC4"], true).flags(&["HW_VEC4", "CACHE"], false)),
            (&GN_ACT_BWD_DX, affine.clone().flags(&["HW_VEC4", "CACHE"], true)),
            (&GN_FILM_BWD_DX, film.bool("CACHE", false)),
            (&GN_BWD_DWB, Spec::new().bool("VEC4", true)),
            (&GN_BWD_PARAM, Spec::new().bool("VEC4", false).u32("MODE", 0)),
            (&GN_ACT_BWD_DWB, affine),
            (
                &GN_ACT_BWD_PARAM,
                Spec::new().u32("ACT", 2).u32("MODE", 1).flags(&["HAS_W", "HAS_B"], true).bool("VEC4", false),
            ),
            (
                &GN_FILM_BWD_NC,
                Spec::new()
                    .u32("ACT", 1)
                    .u32("MASK", 15)
                    .flags(&["HAS_W", "HAS_B", "HAS_FS", "HAS_FB", "VEC4"], true),
            ),
            (&GN_FILM_BWD_REDUCE_C, Spec::new().u32("MODE", 3)),
            (&GN_FILM_BWD_REDUCE_NC, Spec::new().u32("MODE", 3)),
        ] {
            let wgsl = crate::pipeline::portable_wgsl(def, spec);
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
            for (cache, vec4, sg) in [
                (true, true, false),
                (true, true, true),
                (true, false, false),
                (true, false, true),
                (false, true, false),
                (false, true, true),
                (false, false, false),
                (false, false, true),
            ] {
                let spec = spec_opt_flags(
                    Spec::new()
                        .u32("ACT", 2)
                        .flags(&["HAS_W", "HAS_B"], true)
                        .flags(&["VEC4", "HW_VEC4"], vec4)
                        .bool("CACHE", cache)
                        .subgroups(sg),
                    &[("HAS_FS", has_film), ("HAS_FB", has_film)],
                );
                let wgsl = crate::pipeline::render(def, &spec);
                assert!(wgsl.contains("workgroupUniformLoad"), "{} must keep workgroupUniformLoad", def.name);
                for fn_hdr in ["fn gn_need_scale(", "fn gn_scale_params("] {
                    let start = wgsl
                        .find(fn_hdr)
                        .unwrap_or_else(|| panic!("{} missing {fn_hdr} ({})", def.name, spec.describe()));
                    let body = &wgsl[start..start + wgsl[start..].find("\n}\n").unwrap()];
                    assert_eq!(
                        body.matches("return ").count(),
                        1,
                        "{} {fn_hdr} must stay single-return",
                        def.name
                    );
                    assert!(!body.contains("if ("), "{} {fn_hdr} must stay branchless", def.name);
                }
            }
        }
    }
}
