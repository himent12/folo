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

use super::{GN_CACHE_MAX, GnAffine, GnGeom, GroupNormAct, split_shader};
use crate::DType;
use crate::context::GpuContext;
use crate::error::{GpuError, Result};
use crate::kernels::{check_u32_span, prod, push_uz, split_k_plan, use_subgroups};
use crate::pipeline::{Access, KernelDef, Params, Spec};

/// Maximum `N * G` groups for spatial-split two-pass GroupNorm.
pub(super) const GN_SPLIT_MAX_NG: usize = 256;
/// Maximum splits per `(n, g)` group (`<= 32` so Pass 2 merges all partials in one 32-wide subgroup).
pub(super) const GN_SPLIT_MAX_S: usize = 32;
/// Minimum units per split chunk (`256` = 1 unit/thread = 4 elements/thread under `VEC4`).
pub(super) const GN_SPLIT_MIN_CHUNK: usize = 256;

use Access::{Read as R, ReadWrite as RW};

static GN_STATS_PART: KernelDef =
    KernelDef::generated("gn_stats_part", &[R, RW], split_shader::gen_gn_stats_part);
static GN_APPLY_SPLIT: KernelDef = KernelDef::generated("gn_apply_split", &[R, R, R, R, RW, RW], |s| {
    split_shader::gen_gn_apply_split(s, false)
});
static GN_FILM_APPLY_SPLIT: KernelDef =
    KernelDef::generated("gn_film_apply_split", &[R, R, R, R, R, R, RW, RW], |s| {
        split_shader::gen_gn_apply_split(s, true)
    });
static GN_BWD_DX_PART: KernelDef = KernelDef::generated("gn_bwd_dx_part", &[R, R, R, R, RW], |s| {
    split_shader::gen_gn_bwd_dx_split(s, false, false, false)
});
static GN_ACT_BWD_DX_PART: KernelDef =
    KernelDef::generated("gn_act_bwd_dx_part", &[R, R, R, R, R, RW], |s| {
        split_shader::gen_gn_bwd_dx_split(s, true, false, false)
    });
static GN_FILM_BWD_DX_PART: KernelDef =
    KernelDef::generated("gn_film_bwd_dx_part", &[R, R, R, R, R, R, R, RW], |s| {
        split_shader::gen_gn_bwd_dx_split(s, true, true, false)
    });
static GN_BWD_DX_APPLY: KernelDef = KernelDef::generated("gn_bwd_dx_apply", &[R, R, R, R, RW], |s| {
    split_shader::gen_gn_bwd_dx_split(s, false, false, true)
});
static GN_ACT_BWD_DX_APPLY: KernelDef =
    KernelDef::generated("gn_act_bwd_dx_apply", &[R, R, R, R, R, RW], |s| {
        split_shader::gen_gn_bwd_dx_split(s, true, false, true)
    });
static GN_FILM_BWD_DX_APPLY: KernelDef =
    KernelDef::generated("gn_film_bwd_dx_apply", &[R, R, R, R, R, R, R, RW], |s| {
        split_shader::gen_gn_bwd_dx_split(s, true, true, true)
    });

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
    if ng == 0 || ng >= GN_SPLIT_MAX_NG {
        return None;
    }
    let min_units = ng.saturating_mul(GN_SPLIT_UNITS_PER_NG).max(GN_SPLIT_MIN_UNITS).max(GN_CACHE_MAX + 1);
    let (splits, chunk) = split_k_plan(ng, units, min_units, GN_SPLIT_MIN_CHUNK, GN_SPLIT_MAX_S);
    (splits >= 2).then_some((splits, chunk))
}

fn alloc_split_part(
    ctx: &GpuContext,
    ng: usize,
    part_stride: usize,
    splits: usize,
    chunk: usize,
    units: usize,
    op: &'static str,
) -> Result<(crate::pool::GpuBuffer, [u32; 3])> {
    let part_elems = prod(&[ng, part_stride, 4])?;
    check_u32_span(part_elems, op)?;
    check_u32_span(prod(&[splits, chunk])?, op)?;
    check_u32_span(
        units.checked_add(256).ok_or_else(|| GpuError::Limit(format!("{op}: units span overflows")))?,
        op,
    )?;
    Ok((ctx.alloc(DType::F32.bytes(part_elems))?, [splits as u32, ng as u32, 1]))
}

/// Compute statistics in parallel chunks before normalizing each group.
#[allow(clippy::too_many_arguments)]
pub(super) fn dispatch_fwd_split(
    ctx: &GpuContext,
    x: &wgpu::Buffer,
    aff: &GnAffine<'_>,
    y: &wgpu::Buffer,
    stats: &wgpu::Buffer,
    g: &GnGeom,
    eps: f32,
    splits: usize,
    chunk: usize,
) -> Result<()> {
    let (half, sg, has_film) = (g.dtype == DType::F16, use_subgroups(ctx), aff.has_film());
    let (part, grid) = alloc_split_part(ctx, g.ng, splits, splits, chunk, g.units, "group_norm_forward")?;

    let k1 = ctx.kernel(&GN_STATS_PART, Spec::new().bool("VEC4", g.vec4).f16(half).subgroups(sg))?;
    ctx.dispatch(&k1, &[x, part.raw()], &push_uz(Params::new(), &[g.units, splits, chunk])?.f(eps), grid)?;

    let spec2 = aff.fwd_spec(g, None, sg);
    let mut p2 = push_uz(Params::new(), &[g.units, splits, chunk, g.cpg, g.hw_or_hwu, g.num_groups])?
        .f((1.0 / g.m as f64) as f32)
        .f(eps)
        .f(eps.sqrt())
        .uz(256 / g.hw_or_hwu)?
        .uz(256 % g.hw_or_hwu)?;
    let (wb, bb) = aff.wb_bufs(ctx);
    if has_film {
        p2 = aff.push_film(p2)?;
        let (fsb, fbb) = aff.film_bufs(ctx);
        let k2 = ctx.kernel(&GN_FILM_APPLY_SPLIT, spec2)?;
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
    aff: &GnAffine<'_>,
    stats: &wgpu::Buffer,
    dx_buf: &wgpu::Buffer,
    g: &GnGeom,
    splits: usize,
    chunk: usize,
) -> Result<()> {
    let (half, sg, has_film) = (g.dtype == DType::F16, use_subgroups(ctx), aff.has_film());
    let (part, grid) =
        alloc_split_part(ctx, g.ng, splits + 1, splits, chunk, g.units, "group_norm_backward")?;

    let (step_c, step_s) = (256 / g.hw_or_hwu, 256 % g.hw_or_hwu);
    let spec = aff.append_bwd_dx_tail(
        Spec::new()
            .bool("HAS_W", aff.w.is_some())
            .bool("VEC4", g.vec4)
            .bool("HW_VEC4", g.hw_vec4)
            .f16(half)
            .subgroups(sg),
        g.act,
    );
    let mut p1 =
        push_uz(Params::new(), &[g.units, splits, chunk, g.cpg, g.hw_or_hwu, g.num_groups, step_c, step_s])?;
    let mut p2 = push_uz(Params::new(), &[g.units, splits, chunk, g.cpg, g.hw_or_hwu, g.num_groups])?
        .f((1.0 / g.m as f64) as f32)
        .uz(step_c)?
        .uz(step_s)?;
    let (wb, bb) = aff.wb_bufs(ctx);
    let mut b1 = [ctx.dummy(); 8];
    let (d1, d2, n): (&KernelDef, &KernelDef, usize) = if has_film {
        p1 = aff.push_film(p1)?;
        p2 = aff.push_film(p2)?;
        let (fsb, fbb) = aff.film_bufs(ctx);
        b1[..6].copy_from_slice(&[x, grad, wb, bb, fsb, fbb]);
        (&GN_FILM_BWD_DX_PART, &GN_FILM_BWD_DX_APPLY, 6)
    } else if g.act != GroupNormAct::None {
        b1[..4].copy_from_slice(&[x, grad, wb, bb]);
        (&GN_ACT_BWD_DX_PART, &GN_ACT_BWD_DX_APPLY, 4)
    } else {
        b1[..3].copy_from_slice(&[x, grad, wb]);
        (&GN_BWD_DX_PART, &GN_BWD_DX_APPLY, 3)
    };
    b1[n] = stats;
    b1[n + 1] = part.raw();
    let k1 = ctx.kernel(d1, spec.clone())?;
    ctx.dispatch(&k1, &b1[..n + 2], &p1, grid)?;
    b1[n] = part.raw();
    b1[n + 1] = dx_buf;
    let k2 = ctx.kernel(d2, spec)?;
    ctx.dispatch(&k2, &b1[..n + 2], &p2, grid)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_group_norm_portable_emits_no_subgroup_tokens() {
        let gradient = Spec::new().flags(&["HAS_W", "VEC4", "HW_VEC4"], true);
        let affine = |act| Spec::new().u32("ACT", act).flags(&["HAS_W", "HAS_B", "VEC4"], true);
        let film =
            |act| Spec::new().u32("ACT", act).flags(&["HAS_W", "HAS_B", "HAS_FS", "HAS_FB", "VEC4"], true);
        for (def, spec) in [
            (&GN_STATS_PART, Spec::new().bool("VEC4", true)),
            (&GN_STATS_PART, Spec::new().bool("VEC4", false).f16(true)),
            (&GN_APPLY_SPLIT, affine(1).bool("HW_VEC4", true)),
            (&GN_FILM_APPLY_SPLIT, film(2).bool("HW_VEC4", false).f16(true)),
            (&GN_BWD_DX_PART, gradient.clone()),
            (&GN_ACT_BWD_DX_PART, affine(1).bool("HW_VEC4", true)),
            (&GN_FILM_BWD_DX_PART, film(2).bool("HW_VEC4", false)),
            (&GN_BWD_DX_APPLY, gradient),
            (&GN_ACT_BWD_DX_APPLY, affine(2).bool("HW_VEC4", false)),
            (&GN_FILM_BWD_DX_APPLY, film(1).bool("HW_VEC4", true).f16(true)),
        ] {
            crate::pipeline::portable_wgsl(def, spec);
        }
    }

    #[test]
    fn group_split_plan_respects_bounds() {
        for (ng, units, want) in [
            (0, 4096, None),
            (256, 65536, None),
            (8, 1024, None),
            (8, 1536, None),
            (32, 2048, None),
            (64, 4096, None),
            (8, 65536, Some((32, 2048))),
            (8, 24576, Some((32, 768))),
            (8, 4096, Some((16, 256))),
            (32, 16384, Some((16, 1024))),
            (32, 6144, Some((16, 384))),
            (64, 16384, Some((8, 2048))),
            (1, 2049, Some((8, 257))),
        ] {
            assert_eq!(group_split_plan(ng, units), want, "ng={ng} units={units}");
        }
    }
}
