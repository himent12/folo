//! Spatial-split two-pass GroupNorm forward and backward `dx` dispatch and kernel registry.
//!
//! When `ng = N * G < 256` and `units > GN_CACHE_MAX`, launching 1 workgroup per `(n, g)` starves
//! wide GPUs (e.g. `8` workgroups on an 80-SM RTX 4080 SUPER or 132-SM H100) and forces 3 global
//! passes in forward. Splitting each `(n, g)` group into `S <= 32` spatial chunks launches
//! `(S, ng, 1)` workgroups (`256`–`512` WGs) in two coalesced passes:
//! - Forward: `gn_stats_part` (single-pass vectorized Welford/Chan partial stats) -> `gn_apply_split`
//!   / `gn_film_apply_split` (in-register subgroup Chan merge + normalize + affine/FiLM/act).
//! - Backward `dx`: `gn*_bwd_dx_part` -> `gn*_bwd_dx_apply` (zero-barrier subgroup sum merge on
//!   subgroup-capable adapters; packs `(mean, rstd_s, scale)` into `PART` so FiLM stays within 8
//!   storage buffers).

use super::{
    FilmBuf, GN_CACHE_MAX, GroupNormAct, append_bwd_dx_tail, push_film_params, spec_with_opt_f16,
    split_shader,
};
use crate::DType;
use crate::context::GpuContext;
use crate::error::{GpuError, Result};
use crate::kernels::layer_norm::check_u32_span;
use crate::kernels::{prod, use_subgroups};
use crate::pipeline::{Access, KernelDef, Params, Source, Spec};

/// Maximum `N * G` groups for spatial-split two-pass GroupNorm.
pub(super) const GN_SPLIT_MAX_NG: usize = 256;
/// Maximum splits per `(n, g)` group (`<= 32` so Pass 2 merges all partials in one 32-wide subgroup).
pub(super) const GN_SPLIT_MAX_S: usize = 32;
/// Minimum units per split chunk (`256` = 1 unit/thread = 4 elements/thread under `VEC4`).
pub(super) const GN_SPLIT_MIN_CHUNK: usize = 256;

use Access::{Read as R, ReadWrite as RW};

static GN_STATS_PART: KernelDef = KernelDef {
    name: "gn_stats_part",
    storage: &[R, RW],
    source: Source::Generated(split_shader::gen_gn_stats_part),
};
static GN_APPLY_SPLIT: KernelDef = KernelDef {
    name: "gn_apply_split",
    storage: &[R, R, R, R, RW, RW],
    source: Source::Generated(|s| split_shader::gen_gn_apply_split(s, false)),
};
static GN_FILM_APPLY_SPLIT: KernelDef = KernelDef {
    name: "gn_film_apply_split",
    storage: &[R, R, R, R, R, R, RW, RW],
    source: Source::Generated(|s| split_shader::gen_gn_apply_split(s, true)),
};
static GN_BWD_DX_PART: KernelDef = KernelDef {
    name: "gn_bwd_dx_part",
    storage: &[R, R, R, R, RW],
    source: Source::Generated(|s| split_shader::gen_gn_bwd_dx_part(s, false, false)),
};
static GN_ACT_BWD_DX_PART: KernelDef = KernelDef {
    name: "gn_act_bwd_dx_part",
    storage: &[R, R, R, R, R, RW],
    source: Source::Generated(|s| split_shader::gen_gn_bwd_dx_part(s, true, false)),
};
static GN_FILM_BWD_DX_PART: KernelDef = KernelDef {
    name: "gn_film_bwd_dx_part",
    storage: &[R, R, R, R, R, R, R, RW],
    source: Source::Generated(|s| split_shader::gen_gn_bwd_dx_part(s, true, true)),
};
static GN_BWD_DX_APPLY: KernelDef = KernelDef {
    name: "gn_bwd_dx_apply",
    storage: &[R, R, R, R, RW],
    source: Source::Generated(|s| split_shader::gen_gn_bwd_dx_apply(s, false, false)),
};
static GN_ACT_BWD_DX_APPLY: KernelDef = KernelDef {
    name: "gn_act_bwd_dx_apply",
    storage: &[R, R, R, R, R, RW],
    source: Source::Generated(|s| split_shader::gen_gn_bwd_dx_apply(s, true, false)),
};
static GN_FILM_BWD_DX_APPLY: KernelDef = KernelDef {
    name: "gn_film_bwd_dx_apply",
    storage: &[R, R, R, R, R, R, R, RW],
    source: Source::Generated(|s| split_shader::gen_gn_bwd_dx_apply(s, true, true)),
};

pub(super) static SPLIT_DEFS: [&KernelDef; 9] = [
    &GN_STATS_PART,
    &GN_APPLY_SPLIT,
    &GN_FILM_APPLY_SPLIT,
    &GN_BWD_DX_PART,
    &GN_ACT_BWD_DX_PART,
    &GN_FILM_BWD_DX_PART,
    &GN_BWD_DX_APPLY,
    &GN_ACT_BWD_DX_APPLY,
    &GN_FILM_BWD_DX_APPLY,
];

/// Minimum per-group units before spatial-split beats single-dispatch execution.
/// Scales with `ng * 128` (floored at `2048`) so smaller tensors whose `ng` already fills most SMs
/// avoid paying two-dispatch launch overhead while large/low-occupancy tensors get full SM saturation.
pub(super) const GN_SPLIT_MIN_UNITS: usize = 2048;
/// Per-group unit threshold scaling with `ng` (`units >= max(GN_SPLIT_MIN_UNITS, ng * 128)`).
pub(super) const GN_SPLIT_UNITS_PER_NG: usize = 128;

/// Returns `Some((splits, chunk_units))` when spatial-split two-pass execution should be used.
pub(super) fn group_split_plan(ng: usize, units: usize) -> Option<(usize, usize)> {
    let min_units = ng.saturating_mul(GN_SPLIT_UNITS_PER_NG).max(GN_SPLIT_MIN_UNITS).max(GN_CACHE_MAX + 1);
    if ng == 0 || ng >= GN_SPLIT_MAX_NG || units < min_units {
        return None;
    }
    let target_s = 512usize.div_ceil(ng);
    let max_by_units = units / GN_SPLIT_MIN_CHUNK;
    let s0 = target_s.min(max_by_units).min(GN_SPLIT_MAX_S);
    if s0 < 2 {
        return None;
    }
    let chunk = units.div_ceil(s0);
    let splits = units.div_ceil(chunk);
    (splits >= 2).then_some((splits, chunk))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn dispatch_fwd_split(
    ctx: &GpuContext,
    x: &wgpu::Buffer,
    weight: Option<(&wgpu::Buffer, DType)>,
    bias: Option<(&wgpu::Buffer, DType)>,
    film_scale: Option<FilmBuf<'_>>,
    film_shift: Option<FilmBuf<'_>>,
    y: &wgpu::Buffer,
    stats: &wgpu::Buffer,
    ng: usize,
    cpg: usize,
    m: usize,
    units: usize,
    hw_or_hwu: usize,
    num_groups: usize,
    vec4: bool,
    hw_vec4: bool,
    eps: f32,
    act: GroupNormAct,
    dtype: DType,
    splits: usize,
    chunk: usize,
) -> Result<()> {
    let op = "group_norm_forward";
    let half = dtype == DType::F16;
    let sg = use_subgroups(ctx);
    let has_film = film_scale.is_some() || film_shift.is_some();

    let part_elems = prod(&[ng, splits, 4])?;
    check_u32_span(part_elems, op)?;
    check_u32_span(prod(&[splits, chunk])?, op)?;
    check_u32_span(
        units.checked_add(256).ok_or_else(|| GpuError::Limit(format!("{op}: units span overflows")))?,
        op,
    )?;
    let part = ctx.alloc(DType::F32.bytes(part_elems))?;
    let grid = [splits as u32, ng as u32, 1];

    // Pass 1: partial Welford/Chan statistics per (row, split).
    let stats_spec = Spec::new().bool("VEC4", vec4).f16(half).subgroups(sg);
    let k1 = ctx.kernel(&GN_STATS_PART, stats_spec)?;
    let p1 = Params::new().uz(units)?.uz(splits)?.uz(chunk)?.f(eps);
    ctx.dispatch(&k1, &[x, part.raw()], &p1, grid)?;

    // Pass 2: merge partials, write STATS on s==0, normalize + affine/FiLM/act.
    let mut spec2 = Spec::new()
        .bool("HAS_W", weight.is_some())
        .bool("HAS_B", bias.is_some())
        .bool("VEC4", vec4)
        .bool("HW_VEC4", hw_vec4)
        .f16(half)
        .subgroups(sg);
    if has_film || act != GroupNormAct::None {
        spec2 = spec2.u32("ACT", act.code());
    }
    spec2 = spec_with_opt_f16(spec2, weight, bias, None, None, true, false);
    if has_film {
        spec2 = spec_with_opt_f16(
            spec2.bool("HAS_FS", film_scale.is_some()).bool("HAS_FB", film_shift.is_some()),
            None,
            None,
            film_scale,
            film_shift,
            false,
            true,
        );
    }
    let (step_c, step_s) = (256 / hw_or_hwu, 256 % hw_or_hwu);
    let mut p2 = Params::new()
        .uz(units)?
        .uz(splits)?
        .uz(chunk)?
        .uz(cpg)?
        .uz(hw_or_hwu)?
        .uz(num_groups)?
        .f((1.0 / m as f64) as f32)
        .f(eps)
        .f(eps.sqrt())
        .uz(step_c)?
        .uz(step_s)?;
    let (wb, bb) = (weight.map_or(ctx.dummy(), |(b, _)| b), bias.map_or(ctx.dummy(), |(b, _)| b));
    if has_film {
        p2 = push_film_params(p2, film_scale, film_shift)?;
        let k2 = ctx.kernel(&GN_FILM_APPLY_SPLIT, spec2)?;
        let (fsb, fbb) =
            (film_scale.map_or(ctx.dummy(), |f| f.buf), film_shift.map_or(ctx.dummy(), |f| f.buf));
        ctx.dispatch(&k2, &[x, wb, bb, fsb, fbb, part.raw(), y, stats], &p2, grid)
    } else {
        let k2 = ctx.kernel(&GN_APPLY_SPLIT, spec2)?;
        ctx.dispatch(&k2, &[x, wb, bb, part.raw(), y, stats], &p2, grid)
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn dispatch_bwd_dx_split(
    ctx: &GpuContext,
    x: &wgpu::Buffer,
    grad: &wgpu::Buffer,
    weight: Option<(&wgpu::Buffer, DType)>,
    bias: Option<(&wgpu::Buffer, DType)>,
    film_scale: Option<FilmBuf<'_>>,
    film_shift: Option<FilmBuf<'_>>,
    stats: &wgpu::Buffer,
    dx_buf: &wgpu::Buffer,
    ng: usize,
    cpg: usize,
    m: usize,
    units: usize,
    hw_or_hwu: usize,
    num_groups: usize,
    vec4: bool,
    hw_vec4: bool,
    act: GroupNormAct,
    dtype: DType,
    splits: usize,
    chunk: usize,
) -> Result<()> {
    let op = "group_norm_backward";
    let half = dtype == DType::F16;
    let sg = use_subgroups(ctx);
    let has_film = film_scale.is_some() || film_shift.is_some();

    let part_stride = splits + 1;
    let part_elems = prod(&[ng, part_stride, 4])?;
    check_u32_span(part_elems, op)?;
    check_u32_span(prod(&[splits, chunk])?, op)?;
    check_u32_span(
        units.checked_add(256).ok_or_else(|| GpuError::Limit(format!("{op}: units span overflows")))?,
        op,
    )?;
    let part = ctx.alloc(DType::F32.bytes(part_elems))?;
    let grid = [splits as u32, ng as u32, 1];

    let (step_c, step_s) = (256 / hw_or_hwu, 256 % hw_or_hwu);
    let spec = append_bwd_dx_tail(
        Spec::new()
            .bool("HAS_W", weight.is_some())
            .bool("VEC4", vec4)
            .bool("HW_VEC4", hw_vec4)
            .f16(half)
            .subgroups(sg),
        weight,
        bias,
        film_scale,
        film_shift,
        act,
        has_film,
    );
    let mut p1 = Params::new()
        .uz(units)?
        .uz(splits)?
        .uz(chunk)?
        .uz(cpg)?
        .uz(hw_or_hwu)?
        .uz(num_groups)?
        .uz(step_c)?
        .uz(step_s)?;
    let mut p2 = Params::new()
        .uz(units)?
        .uz(splits)?
        .uz(chunk)?
        .uz(cpg)?
        .uz(hw_or_hwu)?
        .uz(num_groups)?
        .f((1.0 / m as f64) as f32)
        .uz(step_c)?
        .uz(step_s)?;
    let (w_buf, b_buf) = (weight.map_or(ctx.dummy(), |(b, _)| b), bias.map_or(ctx.dummy(), |(b, _)| b));
    if has_film {
        p1 = push_film_params(p1, film_scale, film_shift)?;
        p2 = push_film_params(p2, film_scale, film_shift)?;
        let (fs_buf, fb_buf) =
            (film_scale.map_or(ctx.dummy(), |f| f.buf), film_shift.map_or(ctx.dummy(), |f| f.buf));
        let k1 = ctx.kernel(&GN_FILM_BWD_DX_PART, spec.clone())?;
        ctx.dispatch(&k1, &[x, grad, w_buf, b_buf, fs_buf, fb_buf, stats, part.raw()], &p1, grid)?;
        let k2 = ctx.kernel(&GN_FILM_BWD_DX_APPLY, spec)?;
        ctx.dispatch(&k2, &[x, grad, w_buf, b_buf, fs_buf, fb_buf, part.raw(), dx_buf], &p2, grid)
    } else if act != GroupNormAct::None {
        let k1 = ctx.kernel(&GN_ACT_BWD_DX_PART, spec.clone())?;
        ctx.dispatch(&k1, &[x, grad, w_buf, b_buf, stats, part.raw()], &p1, grid)?;
        let k2 = ctx.kernel(&GN_ACT_BWD_DX_APPLY, spec)?;
        ctx.dispatch(&k2, &[x, grad, w_buf, b_buf, part.raw(), dx_buf], &p2, grid)
    } else {
        let k1 = ctx.kernel(&GN_BWD_DX_PART, spec.clone())?;
        ctx.dispatch(&k1, &[x, grad, w_buf, stats, part.raw()], &p1, grid)?;
        let k2 = ctx.kernel(&GN_BWD_DX_APPLY, spec)?;
        ctx.dispatch(&k2, &[x, grad, w_buf, part.raw(), dx_buf], &p2, grid)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_group_norm_portable_emits_no_subgroup_tokens() {
        for (def, spec) in [
            (&GN_STATS_PART, Spec::new().bool("VEC4", true).subgroups(false)),
            (&GN_STATS_PART, Spec::new().bool("VEC4", false).f16(true).subgroups(false)),
            (
                &GN_APPLY_SPLIT,
                Spec::new()
                    .u32("ACT", 1)
                    .bool("HAS_W", true)
                    .bool("HAS_B", true)
                    .bool("VEC4", true)
                    .bool("HW_VEC4", true)
                    .subgroups(false),
            ),
            (
                &GN_FILM_APPLY_SPLIT,
                Spec::new()
                    .u32("ACT", 2)
                    .bool("HAS_W", true)
                    .bool("HAS_B", true)
                    .bool("HAS_FS", true)
                    .bool("HAS_FB", true)
                    .bool("VEC4", true)
                    .bool("HW_VEC4", false)
                    .f16(true)
                    .subgroups(false),
            ),
            (
                &GN_BWD_DX_PART,
                Spec::new().bool("HAS_W", true).bool("VEC4", true).bool("HW_VEC4", true).subgroups(false),
            ),
            (
                &GN_ACT_BWD_DX_PART,
                Spec::new()
                    .u32("ACT", 1)
                    .bool("HAS_W", true)
                    .bool("HAS_B", true)
                    .bool("VEC4", true)
                    .bool("HW_VEC4", true)
                    .subgroups(false),
            ),
            (
                &GN_FILM_BWD_DX_PART,
                Spec::new()
                    .u32("ACT", 2)
                    .bool("HAS_W", true)
                    .bool("HAS_B", true)
                    .bool("HAS_FS", true)
                    .bool("HAS_FB", true)
                    .bool("VEC4", true)
                    .bool("HW_VEC4", false)
                    .subgroups(false),
            ),
            (
                &GN_BWD_DX_APPLY,
                Spec::new().bool("HAS_W", true).bool("VEC4", true).bool("HW_VEC4", true).subgroups(false),
            ),
            (
                &GN_ACT_BWD_DX_APPLY,
                Spec::new()
                    .u32("ACT", 2)
                    .bool("HAS_W", true)
                    .bool("HAS_B", true)
                    .bool("VEC4", true)
                    .bool("HW_VEC4", false)
                    .subgroups(false),
            ),
            (
                &GN_FILM_BWD_DX_APPLY,
                Spec::new()
                    .u32("ACT", 1)
                    .bool("HAS_W", true)
                    .bool("HAS_B", true)
                    .bool("HAS_FS", true)
                    .bool("HAS_FB", true)
                    .bool("VEC4", true)
                    .bool("HW_VEC4", true)
                    .f16(true)
                    .subgroups(false),
            ),
        ] {
            let wgsl = crate::pipeline::render(def, &spec);
            assert!(!wgsl.contains("subgroup"), "portable {} emitted subgroup token:\n{wgsl}", def.name);
        }
    }

    #[test]
    fn group_split_plan_respects_bounds() {
        assert_eq!(group_split_plan(0, 4096), None);
        assert_eq!(group_split_plan(256, 65536), None);
        assert_eq!(group_split_plan(8, 1024), None);
        assert_eq!(group_split_plan(8, 1536), None);
        assert_eq!(group_split_plan(32, 2048), None);
        assert_eq!(group_split_plan(64, 4096), None);
        assert_eq!(group_split_plan(8, 65536), Some((32, 2048)));
        assert_eq!(group_split_plan(8, 24576), Some((32, 768)));
        assert_eq!(group_split_plan(8, 4096), Some((16, 256)));
        assert_eq!(group_split_plan(32, 16384), Some((16, 1024)));
        assert_eq!(group_split_plan(32, 6144), Some((16, 384)));
        assert_eq!(group_split_plan(64, 16384), Some((8, 2048)));
        assert_eq!(group_split_plan(1, 2049), Some((8, 257)));
    }
}
