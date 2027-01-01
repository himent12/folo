//! Fused WGSL LayerNorm, LayerNorm + AdaLN modulation, and RMSNorm forward and backward kernels over the
//! last dimension (`[outer, d]` / `[B, S, d]`).
//!
//! Forward (`norm_fwd` / `norm_adaln_fwd` / `norm_res_fwd`): 2-row 64-thread warp-per-row execution
//! (zero barriers, zero shared memory) when 32-wide subgroups are available and `units <= 128` (`d <= 512` with
//! `VEC4`), or from 512 rows on `units <= 256` (192 for F32 RMSNorm and residual rows, see [`WarpRows`]), falling
//! back to one 256-thread workgroup per row (`units <= 1024` register-cached or streaming for wider rows, with
//! 1-barrier subgroup or 8-barrier portable shared-memory reductions). Rows of F16 values skip the
//! scale-normalized fallback below.
//! Native `F32` or `F16` activations and params (`F32` stats/accumulation), `vec4` loads/stores when
//! `d % 4 == 0`, scale-normalized variance/RMS fallback for extreme finite magnitudes (`1e20`, `1e-23`,
//! `eps = 0`), and zero-copy `(offset, row_stride)` AdaLN `scale`/`shift`/`gate` views (directly binding
//! `AdaLNZero` `[B, 6*D]` and `FiLM` `[B, 2*D]` `narrow` slices).
//!
//! Inference residual fusion (`residual`): `norm_res_fwd` fuses `x_out = x + gate * (delta + delta_bias)`
//! with LayerNorm/AdaLN in a single dispatch (zero `stats` buffer writes, optional `WRITE_X`), and
//! `gated_res_add` fuses standalone `[B, S, D]` token and `[B, C, H, W]` NCHW gated residuals.
//!
//! Backward with 32-wide subgroups, `d <= 1024` and all gradients wanted from 256 rows on: `norm_bwd_one_pass`
//! (`one_pass_bwd`) reads the operands once. Otherwise:
//! 1. `norm_bwd_dx` / `norm_adaln_bwd_dx`: one 256-thread workgroup per row computes `dx` (tracking
//!    `sum(x_hat)` in LayerNorm to preserve large-offset translation invariance `sum(dx) == 0`),
//!    register-cached when `units <= 1024`.
//! 2. `norm_bwd_dwb` / `norm_bwd_param`: coalesced `(32, 8)` column reduction over `outer` for `dweight` and
//!    `dbias`, with split-K when `outer` is large and column tiles are few, finishing in `split_col_sum_finish`.
//! 3. `norm_adaln_bwd_ac` (+ optional `norm_adaln_bwd_mod` / `norm_adaln_bwd_wb`): coalesced `(32, 8)`
//!    sequence reduction per `(b, col)` writing `dscale`/`dshift` directly in one dispatch for non-affine
//!    DiT blocks when `splits == 1`, or finishing split-K and optional affine `dw`/`db` in tiny passes.

mod adaln;
mod one_pass_bwd;
mod planes;
mod residual;
mod residual_bwd;
mod shader;

pub use adaln::{AdalnBuf, layer_norm_adaln_backward, layer_norm_adaln_forward};
pub(crate) use one_pass_bwd::MAX_COLS as ONE_PASS_MAX_COLS;
pub(crate) use planes::MAX_COLS as PLANES_MAX_COLS;
pub use planes::{Planes, norm_planes_backward, norm_planes_forward, planes_split_values};
pub use residual::{
    GatedResAddConfig, NormResConfig, gated_residual_add, norm_residual_forward, norm_residual_train_forward,
};
pub use residual_bwd::{
    GatedResBwdConfig, NormResLnBwdConfig, gated_residual_add_backward, norm_residual_ln_backward,
};
pub(super) use shader::{
    LANE_HELPERS, REDUCE_EXTRA_PORTABLE, REDUCE_EXTRA_SG, param_f32_prelude, row_norm_common,
};

use one_pass_bwd::{OnePassBwd, RowStats, norm_backward_one_pass, one_pass_fits};

use super::{
    check_storage_buf, check_u32_span, prod, push_uz, spec_opt_flags, split_k_plan, split_sum, strided,
    use_subgroups,
};
use crate::DType;
use crate::context::GpuContext;
use crate::error::{GpuError, Result};
use crate::kernels::gemm::check_dtype;
use crate::pipeline::{Access, KernelDef, Params, Spec};

/// Max per-row units (`d / 4` when `VEC4`, else `d`) cached in per-thread registers (4 units × 256 threads).
pub(super) const NORM_ROW_CACHE_MAX: usize = 1024;
/// Max per-row units handled by one 32-lane subgroup in the bias-softmax and residual backward kernels,
/// and in the norm forwards for any number of rows (4 units × 32 lanes = 128 units; `d <= 512` with `VEC4`).
pub(crate) const NORM_WARP_CACHE_MAX: usize = 128;
/// Most units a lane holds in the one-row-per-subgroup forwards: 8 × 32 = 256 units, `d <= 1024` with `VEC4`.
pub(crate) const WARP_MAX_COLS: usize = 8;
/// The same for F32 rows of RMSNorm and of the fused residual norm. A wider row keeps most of a 256-thread workgroup
/// busy, and these have too few barriers to save (one reduction) or too much memory traffic for the change to pay.
pub(crate) const WARP_MAX_COLS_SHORT: usize = 6;
/// Fewest rows for which more than [`NORM_WARP_CACHE_MAX`] units go to one subgroup. Below it that was slower in nearly
/// every case measured: the 256-thread workgroups probably all fit on the GPU at once, so idle threads cost nothing.
const WARP_WIDE_MIN_ROWS: usize = 512;
/// Minimum `outer` rows before splitting `dweight` / `dbias` / AdaLN column reduction.
pub(crate) const DWB_SPLIT_MIN_OUTER: usize = 256;
/// Minimum rows per split chunk for `dweight` / `dbias` / AdaLN column reduction.
pub(crate) const DWB_MIN_CHUNK: usize = 32;

use Access::{Read as R, ReadWrite as RW};

static NORM_FWD: KernelDef =
    KernelDef::generated("norm_fwd", &[R, R, R, RW, RW, RW], |s| shader::gen_row_norm_fwd(s, false));
static NORM_BWD_DX: KernelDef =
    KernelDef::generated("norm_bwd_dx", &[R, R, R, R, R, RW], |s| shader::gen_row_norm_bwd_dx(s, false));
static NORM_BWD_DWB: KernelDef = KernelDef::generated("norm_bwd_dwb", &[R, R, R, R, RW, RW], |s| {
    shader::gen_col_reduce_32x8(s, true, false)
});
static NORM_BWD_PARAM: KernelDef = KernelDef::generated("norm_bwd_param", &[R, R, R, R, RW], |s| {
    shader::gen_col_reduce_32x8(s, false, false)
});

/// This module's kernels, for the precompile registry (`kernels::find_def`).
pub(super) static DEFS: &[super::KernelGroup] = &[
    &[&NORM_FWD, &NORM_BWD_DX, &NORM_BWD_DWB, &NORM_BWD_PARAM],
    adaln::ADALN_DEFS,
    residual::RESIDUAL_DEFS,
    residual_bwd::RESIDUAL_BWD_DEFS,
    one_pass_bwd::ONE_PASS_DEFS,
    planes::PLANES_DEFS,
];

/// How a forward runs one row per 32-lane subgroup, two rows per workgroup (`WARP_ROW`).
#[derive(Clone, Copy)]
pub(super) struct WarpRows {
    /// Units of a row that each lane holds.
    cols: u32,
    /// Every value of a row is F16, so its F32 sums stay in range and need no rescaling
    /// (`layer_norm_warp_f16_fwd.wgsl`).
    f16_row: bool,
}

impl WarpRows {
    /// `None` keeps one 256-thread workgroup per row: without 32-wide subgroups, for rows of more than `max_cols`
    /// units per lane ([`WARP_MAX_COLS`] when the normalized values are F16), or for a few wide rows.
    pub(super) fn plan(
        ctx: &GpuContext,
        (outer, units): (usize, usize),
        row_dtype: DType,
        eps: f32,
        max_cols: usize,
    ) -> Option<Self> {
        let half = row_dtype == DType::F16;
        let cols = units.div_ceil(32);
        let fits = cols <= if half { WARP_MAX_COLS } else { max_cols }
            && (units <= NORM_WARP_CACHE_MAX || outer >= WARP_WIDE_MIN_ROWS);
        // Below this `eps` the full kernel also rescales tiny variances.
        let f16_row = half && eps >= 1e-30;
        (use_subgroups(ctx) && fits).then_some(Self { cols: cols as u32, f16_row })
    }

    /// The dispatch grid for `outer` rows, with or without a plan.
    pub(super) fn grid(
        plan: Option<Self>,
        ctx: &GpuContext,
        outer: usize,
        op: &'static str,
    ) -> Result<[u32; 3]> {
        if plan.is_none() {
            return ctx.grid_1d(outer as u64 * 256, 256);
        }
        let grid = ctx.grid_1d(outer.div_ceil(2) as u64 * 64, 64)?;
        residual::check_warp_row_grid(grid, op)?;
        Ok(grid)
    }

    pub(super) fn spec(plan: Option<Self>, spec: Spec) -> Spec {
        let Some(Self { cols, f16_row }) = plan else { return spec };
        spec_opt_flags(spec.bool("WARP_ROW", true).u32("COLS", cols), &[("F16_ROW", f16_row)])
    }
}

pub(super) fn check_eps(eps: f32, op: &'static str) -> Result<()> {
    if !eps.is_finite() || eps < 0.0 {
        return Err(GpuError::Shape(format!("{op}: eps must be finite and >= 0 (got {eps})")));
    }
    Ok(())
}

/// Construct the shared specialization for row normalization.
#[allow(clippy::too_many_arguments)]
pub(super) fn row_norm_spec(
    ctx: &GpuContext,
    rms: Option<bool>,
    vec4: bool,
    units: usize,
    dtype: DType,
    warp: Option<WarpRows>,
    has_flags: &[(&'static str, bool)],
    f16_flags: &[(&'static str, bool)],
) -> Spec {
    let mut sp = Spec::new();
    if let Some(r) = rms {
        sp = sp.bool("RMS", r);
    }
    for &(k, v) in has_flags {
        sp = sp.bool(k, v);
    }
    let sg = use_subgroups(ctx);
    let sp = spec_opt_flags(
        sp.bool("VEC4", vec4)
            .bool("CACHE", units <= NORM_ROW_CACHE_MAX)
            .f16(dtype == DType::F16)
            .subgroups(sg),
        f16_flags,
    );
    WarpRows::spec(warp, sp)
}

pub(super) fn check_param_buf(
    ctx: &GpuContext,
    param: Option<(&wgpu::Buffer, DType)>,
    len: usize,
    x_dtype: DType,
    op: &'static str,
) -> Result<()> {
    let Some((buf, pdt)) = param else { return Ok(()) };
    if pdt == DType::F16 && x_dtype != DType::F16 {
        return Err(GpuError::DType { op, dtype: pdt });
    }
    check_dtype(ctx, pdt, op)?;
    check_storage_buf(buf, len, pdt, op)
}

#[allow(clippy::too_many_arguments)]
fn norm_forward_impl(
    ctx: &GpuContext,
    rms: bool,
    x: &wgpu::Buffer,
    weight: Option<(&wgpu::Buffer, DType)>,
    bias: Option<(&wgpu::Buffer, DType)>,
    y: &wgpu::Buffer,
    mean: Option<&wgpu::Buffer>,
    rstd: &wgpu::Buffer,
    outer: usize,
    d: usize,
    eps: f32,
    dtype: DType,
) -> Result<()> {
    let op = if rms { "rms_norm" } else { "layer_norm" };
    let fn_op = if rms { "rms_norm_forward" } else { "layer_norm_forward" };
    check_dtype(ctx, dtype, fn_op)?;
    check_eps(eps, fn_op)?;
    let total = prod(&[outer, d])?;
    check_storage_buf(x, total, dtype, op)?;
    check_storage_buf(y, total, dtype, op)?;
    check_storage_buf(rstd, outer, DType::F32, op)?;
    if let Some(m) = mean {
        check_storage_buf(m, outer, DType::F32, op)?;
    }
    check_param_buf(ctx, weight, d, dtype, fn_op)?;
    check_param_buf(ctx, bias, d, dtype, fn_op)?;
    if total == 0 {
        return Ok(());
    }
    let vec4 = d.is_multiple_of(4);
    let units = if vec4 { d / 4 } else { d };
    check_u32_span(prod(&[outer, units])?, op)?;
    let warp = WarpRows::plan(
        ctx,
        (outer, units),
        dtype,
        eps,
        if rms { WARP_MAX_COLS_SHORT } else { WARP_MAX_COLS },
    );
    let grid = WarpRows::grid(warp, ctx, outer, op)?;
    let spec = row_norm_spec(
        ctx,
        Some(rms),
        vec4,
        units,
        dtype,
        warp,
        &[("HAS_W", weight.is_some()), ("HAS_B", bias.is_some())],
        &[
            ("W_F16", weight.is_some_and(|(_, dt)| dt == DType::F16)),
            ("B_F16", bias.is_some_and(|(_, dt)| dt == DType::F16)),
        ],
    );
    let k = ctx.kernel(&NORM_FWD, spec)?;
    let p = Params::new().uz(outer)?.uz(units)?.f((1.0 / d as f64) as f32).f(eps).f(eps.sqrt());
    // MEAN binding is never written when `RMS == true`; allocate a tiny scratch dummy so it never aliases `rstd`.
    let dummy_mean = if mean.is_none() { Some(ctx.alloc(4)?) } else { None };
    let mean_buf = mean.unwrap_or_else(|| dummy_mean.as_ref().unwrap().raw());
    ctx.dispatch(
        &k,
        &[x, weight.map_or(ctx.dummy(), |(b, _)| b), bias.map_or(ctx.dummy(), |(b, _)| b), y, mean_buf, rstd],
        &p,
        grid,
    )
}

macro_rules! def_norm_fwd {
    ($typed:ident, $dt:ident, $f32:ident, $rms:expr, $doc:literal, ($($bi:ident: $bt:ty,)?), ($($me:ident: $mt:ty,)?), ($($bo:expr)?), ($($mo:expr)?)) => {
        #[doc = concat!("Fused ", $doc, " forward over dense `[outer, d]` (`F32` or `F16` activations and params, `F32` stats).")]
        #[allow(clippy::too_many_arguments)]
        pub fn $typed(ctx: &GpuContext, x: &wgpu::Buffer, weight: Option<(&wgpu::Buffer, DType)>, $($bi: Option<($bt, DType)>,)? y: &wgpu::Buffer, $($me: $mt,)? rstd: &wgpu::Buffer, outer: usize, d: usize, eps: f32, dtype: DType) -> Result<()> {
            norm_forward_impl(ctx, $rms, x, weight, None $(.or($bi))?, y, None $(.or(Some($me)))?, rstd, outer, d, eps, dtype)
        }
        #[doc = concat!("Fused ", $doc, " forward over dense `[outer, d]` (`F32` or `F16` activations, `F32` params/stats).")]
        #[allow(clippy::too_many_arguments)]
        pub fn $dt(ctx: &GpuContext, x: &wgpu::Buffer, weight: Option<&wgpu::Buffer>, $($bi: Option<$bt>,)? y: &wgpu::Buffer, $($me: $mt,)? rstd: &wgpu::Buffer, outer: usize, d: usize, eps: f32, dtype: DType) -> Result<()> {
            $typed(ctx, x, weight.map(|w| (w, DType::F32)), $($bo,)? y, $($mo,)? rstd, outer, d, eps, dtype)
        }
        #[doc = concat!("Fused ", $doc, " forward over dense f32 `[outer, d]`.")]
        #[allow(clippy::too_many_arguments)]
        pub fn $f32(ctx: &GpuContext, x: &wgpu::Buffer, weight: Option<&wgpu::Buffer>, $($bi: Option<$bt>,)? y: &wgpu::Buffer, $($me: $mt,)? rstd: &wgpu::Buffer, outer: usize, d: usize, eps: f32) -> Result<()> {
            $dt(ctx, x, weight, $($bi,)? y, $($me,)? rstd, outer, d, eps, DType::F32)
        }
    };
}

def_norm_fwd!(layer_norm_forward_typed, layer_norm_forward_dtype, layer_norm_forward, false, "LayerNorm", (bias: &wgpu::Buffer,), (mean: &wgpu::Buffer,), (bias.map(|b| (b, DType::F32))), (mean));
def_norm_fwd!(
    rms_norm_forward_typed,
    rms_norm_forward_dtype,
    rms_norm_forward,
    true,
    "RMSNorm",
    (),
    (),
    (),
    ()
);

/// Shared implementation for LayerNorm (`!rms`) and RMSNorm (`rms`) backward (`F32` or `F16` activations,
/// `F32` or `F16` weight, `F32` statistics and parameter gradients).
#[allow(clippy::too_many_arguments)]
fn norm_backward_impl(
    ctx: &GpuContext,
    rms: bool,
    x: &wgpu::Buffer,
    grad: &wgpu::Buffer,
    weight: Option<(&wgpu::Buffer, DType)>,
    mean: Option<&wgpu::Buffer>,
    rstd: &wgpu::Buffer,
    dx: &wgpu::Buffer,
    dweight: Option<&wgpu::Buffer>,
    dbias: Option<&wgpu::Buffer>,
    outer: usize,
    d: usize,
    dtype: DType,
) -> Result<()> {
    let op = if rms { "rms_norm_backward" } else { "layer_norm_backward" };
    check_dtype(ctx, dtype, op)?;
    let total = prod(&[outer, d])?;
    for buf in [x, grad, dx] {
        check_storage_buf(buf, total, dtype, op)?;
    }
    check_storage_buf(rstd, outer, DType::F32, op)?;
    if let Some(m) = mean {
        check_storage_buf(m, outer, DType::F32, op)?;
    }
    check_param_buf(ctx, weight, d, dtype, op)?;
    for opt in [dweight, dbias].into_iter().flatten() {
        check_storage_buf(opt, d, DType::F32, op)?;
    }
    if outer == 0 || d == 0 {
        if d > 0 {
            for opt in [dweight, dbias].into_iter().flatten() {
                strided::fill_words(ctx, opt, d, 0, 0)?;
            }
        }
        return Ok(());
    }
    let vec4 = d.is_multiple_of(4);
    let units = if vec4 { d / 4 } else { d };
    check_u32_span(prod(&[outer, units])?, op)?;
    if let Some(dweight) = dweight
        && dbias.is_some() != rms
        && one_pass_fits(ctx, outer, units)
    {
        let stats = RowStats::Split(mean, rstd);
        let (x, g) = ((x, dtype), (grad, dtype));
        return norm_backward_one_pass(
            ctx,
            &OnePassBwd { x, g, weight, stats, dx, dweight, dbias, outer, d },
        );
    }
    let half = dtype == DType::F16;
    let mean_buf = mean.unwrap_or(ctx.dummy());
    let dx_spec = row_norm_spec(
        ctx,
        Some(rms),
        vec4,
        units,
        dtype,
        None,
        &[("HAS_W", weight.is_some())],
        &[("W_F16", weight.is_some_and(|(_, dt)| dt == DType::F16))],
    );
    let k_dx = ctx.kernel(&NORM_BWD_DX, dx_spec)?;
    let p_dx = Params::new().uz(outer)?.uz(units)?.f((1.0 / d as f64) as f32);
    ctx.dispatch(
        &k_dx,
        &[x, grad, weight.map_or(ctx.dummy(), |(b, _)| b), mean_buf, rstd, dx],
        &p_dx,
        ctx.grid_1d(outer as u64 * 256, 256)?,
    )?;

    if dweight.is_none() && dbias.is_none() {
        return Ok(());
    }
    let col_groups = units.div_ceil(32);
    let (splits, chunk) = split_k_plan(col_groups, outer, DWB_SPLIT_MIN_OUTER, DWB_MIN_CHUNK, usize::MAX);
    let groups = prod(&[splits, col_groups])?;
    check_u32_span(groups, op)?;
    check_u32_span(prod(&[splits, units])?, op)?;
    check_u32_span(prod(&[splits, chunk])?, op)?;
    let p_dwb = push_uz(Params::new(), &[outer, units, col_groups, splits, chunk])?;
    let grid = ctx.grid_1d(groups as u64 * 256, 256)?;
    let base_spec = Spec::new().bool("RMS", rms).bool("VEC4", vec4).f16(half);
    let (outs, def, spec) = match (dweight, dbias) {
        (Some(dw), Some(db)) => ((dw, Some(db)), &NORM_BWD_DWB, base_spec),
        (Some(out), None) | (None, Some(out)) => {
            ((out, None), &NORM_BWD_PARAM, base_spec.u32("MODE", u32::from(dweight.is_none())))
        }
        (None, None) => unreachable!(),
    };
    let k = ctx.kernel(def, spec)?;
    split_sum::run_split_sum_pair(ctx, splits, d, outs, |o0, o1| {
        if let Some(o1) = o1 {
            ctx.dispatch(&k, &[x, grad, mean_buf, rstd, o0, o1], &p_dwb, grid)
        } else {
            ctx.dispatch(&k, &[x, grad, mean_buf, rstd, o0], &p_dwb, grid)
        }
    })
}

macro_rules! def_norm_bwd {
    ($typed:ident, $dt:ident, $f32:ident, $rms:expr, $doc:literal, ($($me:ident: $mt:ty,)?), ($($db:ident: $dbt:ty,)?)) => {
        #[doc = concat!("Fused ", $doc, " backward over dense `[outer, d]` (`F32` or `F16` activations/weight, `F32` stats and parameter gradients).")]
        #[allow(clippy::too_many_arguments)]
        pub fn $typed(ctx: &GpuContext, x: &wgpu::Buffer, grad: &wgpu::Buffer, weight: Option<(&wgpu::Buffer, DType)>, $($me: $mt,)? rstd: &wgpu::Buffer, dx: &wgpu::Buffer, dweight: Option<&wgpu::Buffer>, $($db: Option<$dbt>,)? outer: usize, d: usize, dtype: DType) -> Result<()> {
            norm_backward_impl(ctx, $rms, x, grad, weight, None $(.or(Some($me)))?, rstd, dx, dweight, None $(.or($db))?, outer, d, dtype)
        }
        #[doc = concat!("Fused ", $doc, " backward over dense `[outer, d]` (`F32` or `F16` activations, `F32` params/stats/grads).")]
        #[allow(clippy::too_many_arguments)]
        pub fn $dt(ctx: &GpuContext, x: &wgpu::Buffer, grad: &wgpu::Buffer, weight: Option<&wgpu::Buffer>, $($me: $mt,)? rstd: &wgpu::Buffer, dx: &wgpu::Buffer, dweight: Option<&wgpu::Buffer>, $($db: Option<$dbt>,)? outer: usize, d: usize, dtype: DType) -> Result<()> {
            $typed(ctx, x, grad, weight.map(|w| (w, DType::F32)), $($me,)? rstd, dx, dweight, $($db,)? outer, d, dtype)
        }
        #[doc = concat!("Fused ", $doc, " backward over dense f32 `[outer, d]`.")]
        #[allow(clippy::too_many_arguments)]
        pub fn $f32(ctx: &GpuContext, x: &wgpu::Buffer, grad: &wgpu::Buffer, weight: Option<&wgpu::Buffer>, $($me: $mt,)? rstd: &wgpu::Buffer, dx: &wgpu::Buffer, dweight: Option<&wgpu::Buffer>, $($db: Option<$dbt>,)? outer: usize, d: usize) -> Result<()> {
            $dt(ctx, x, grad, weight, $($me,)? rstd, dx, dweight, $($db,)? outer, d, DType::F32)
        }
    };
}

def_norm_bwd!(layer_norm_backward_typed, layer_norm_backward_dtype, layer_norm_backward, false, "LayerNorm", (mean: &wgpu::Buffer,), (dbias: &wgpu::Buffer,));
def_norm_bwd!(rms_norm_backward_typed, rms_norm_backward_dtype, rms_norm_backward, true, "RMSNorm", (), ());

#[cfg(test)]
mod tests {
    use super::*;

    /// Every width of the one-row-per-subgroup forwards, F16 rows and others, without a GPU.
    #[test]
    fn warp_row_shaders_are_valid() {
        for cols in 1..=WARP_MAX_COLS as u32 {
            for (vec4, rms, half, f16_row) in [
                (true, false, true, true),
                (false, false, true, true),
                (true, true, true, true),
                (true, false, true, false),
                (false, true, false, false),
                (true, false, false, false),
            ] {
                let warp = Some(WarpRows { cols, f16_row });
                let base = || Spec::new().bool("VEC4", vec4).bool("CACHE", true).f16(half).subgroups(true);
                let affine = base().bool("RMS", rms).bool("HAS_W", true).bool("HAS_B", !rms);
                let adaln = base().flags(&["HAS_W", "HAS_B"], false).flags(&["HAS_SC", "HAS_SH"], true);
                for (def, spec) in [(&NORM_FWD, affine), (adaln::ADALN_DEFS[0], adaln)] {
                    let spec = WarpRows::spec(warp, spec);
                    let wgsl = crate::pipeline::render(def, &spec);
                    crate::pipeline::check_browser(def.name, &spec, &wgsl)
                        .unwrap_or_else(|e| panic!("{} ({}): {e}", def.name, spec.describe()));
                    assert_eq!(wgsl.matches("norm_load_in(base").count(), cols as usize);
                    assert_eq!(wgsl.contains("need_scale = gn_need_scale"), !f16_row);
                }
            }
        }
    }

    #[test]
    fn norm_portable_emits_no_subgroup_tokens() {
        for (def, spec) in [
            (&NORM_FWD, Spec::new().bool("RMS", false).flags(&["HAS_W", "HAS_B", "VEC4", "CACHE"], true)),
            (&NORM_BWD_DX, Spec::new().flags(&["RMS", "HAS_W"], true).flags(&["VEC4", "CACHE"], false)),
        ] {
            let wgsl = crate::pipeline::portable_wgsl(def, spec);
            if def.name == "norm_fwd" {
                assert!(
                    wgsl.contains("workgroupUniformLoad"),
                    "norm_fwd portable must return uniform reduction via workgroupUniformLoad"
                );
            }
        }
    }
}
