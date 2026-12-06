//! Fused WGSL GroupNorm forward and backward kernels over dense NCHW `[N, C, H, W]`.
//!
//! Forward (`gn_fwd`): one 256-thread workgroup per `(n, group)`, native `F32` or `F16` activations and
//! per-channel parameters with `F32` statistics/accumulation, `vec4` loads/stores whenever `hw % 4 == 0`
//! (`HW_VEC4`, single scalar `W[c]`/`B[c]` per `vec4`) or `(c/g * hw) % 4 == 0`, per-thread register caching
//! up to 4 units (`M <= 4096` with `VEC4`, `M <= 1024` scalar), 1-barrier 32-wide subgroup reductions with a
//! portable shared-memory tree fallback, and scale-normalized `ldexp` variance guard for extreme magnitudes.
//!
//! Backward:
//! 1. `gn_bwd_dx`: one 256-thread workgroup per `(n, group)` computes `dx` (tracking `sum(x_hat)` for
//!    large-offset translation invariance `sum(dx) == 0`), register-cached when `units <= 1024`.
//! 2. `gn_bwd_dwb` / `gn_bwd_param`: one 256-thread workgroup per `(split, c)` reduces `(N, H, W)` per
//!    channel with coalesced `vec4` loads when `hw % 4 == 0`, 1-barrier 32-wide subgroup reduction (portable
//!    tree fallback), and split-K finishing via `reduce::reduce_as` when `N * hw_u` is large and `C` is small.

use super::layer_norm::{
    LANE_HELPERS, REDUCE_EXTRA_PORTABLE, REDUCE_EXTRA_SG, check_eps, check_param_buf, check_storage_buf,
    check_u32_span,
};
use super::{
    WGSL_LANE_SUM, prod, reduce, strided, use_subgroups, vec_prelude_for, wg256_entry, wg256_reduce_sum_fn,
};
use crate::DType;
use crate::context::GpuContext;
use crate::error::{GpuError, Result};
use crate::kernels::gemm::check_dtype;
use crate::pipeline::{Access, KernelDef, Params, Source, Spec};

/// Max per-group units (`M / 4` when `VEC4`, else `M`) cached in per-thread registers (4 units × 256 threads).
const GN_CACHE_MAX: usize = 1024;
/// Minimum per-channel units (`N * hw_u`) before splitting `dweight` / `dbias` channel reduction.
const GN_DWB_SPLIT_MIN_M: usize = 2048;
/// Minimum units per split chunk for `dweight` / `dbias`.
const GN_DWB_MIN_CHUNK: usize = 512;

const GN_XH_HELPER: &str = "
fn gn_xh(x: vec4<f32>, mean: f32, rstd_s: f32, scale: f32) -> vec4<f32> {
    if (scale != 1.0) {
        return (x * scale - vec4<f32>(mean * scale)) * rstd_s;
    }
    return (x - vec4<f32>(mean)) * rstd_s;
}
";

fn scalar_param_prelude(ty: &str, load_fn: &str, f16: bool) -> String {
    if f16 {
        format!("alias {ty} = f16;\nfn {load_fn}(x: {ty}) -> f32 {{ return f32(x); }}\n")
    } else {
        format!("alias {ty} = f32;\nfn {load_fn}(x: {ty}) -> f32 {{ return x; }}\n")
    }
}

fn gen_gn_row(s: &Spec, body: &str, entry_fn: &str, has_bias_binding: bool) -> String {
    let sg = s.is_subgroups();
    let w_f16 = s.is_f16() && s.get_bool("W_F16");
    let b_f16 = s.is_f16() && s.get_bool("B_F16");
    let n = if sg { 8 } else { 256 };
    let extra = if sg { REDUCE_EXTRA_SG } else { REDUCE_EXTRA_PORTABLE };
    let pb = if has_bias_binding { scalar_param_prelude("PB_S", "PBS", b_f16) } else { String::new() };
    format!(
        "{}{}{}const CACHE_ROW: bool = {};\nconst RMS: bool = false;\n{WGSL_LANE_SUM}{LANE_HELPERS}{GN_XH_HELPER}\
         var<workgroup> sh_a: array<f32, {n}>;\n\
         var<workgroup> sh_b: array<f32, {n}>;\n\
         var<workgroup> sh_c: array<f32, {n}>;\n\
         var<workgroup> sh_u: vec2<f32>;\n\
         {}{extra}{body}{}",
        vec_prelude_for(s),
        scalar_param_prelude("PW_S", "PWS", w_f16),
        pb,
        s.get_bool("CACHE"),
        wg256_reduce_sum_fn("reduce_sum1", "sh_a", sg, true),
        wg256_entry(entry_fn, sg),
    )
}

/// Coalesced per-channel reduction over `(N, H, W)` for `F32` `dweight` and/or `dbias` over `X`/`G` (`F32` or `F16`).
/// Params: 0 = channels, 1 = hw_u (`hw / 4` when VEC4 else `hw`), 2 = m_u (`N * hw_u`), 3 = cpg,
/// 4 = num_groups, 5 = splits, 6 = chunk (`ceil(m_u / splits)`).
fn gen_gn_bwd_dwb(spec: &Spec, two_out: bool) -> String {
    let sg = spec.is_subgroups();
    let sh_n = if sg { 8 } else { 256 };
    let pre = vec_prelude_for(spec);
    let (out_binds, sh_decls, acc_decls, loop_body, reduce_store) = if two_out {
        let reduce = if sg {
            "let rw = subgroupAdd(aw); let rb = subgroupAdd(ab);\n\
             let sg = min(sgid, 7u);\n\
             if (lane == 0u) { sh_a[sg] = rw; sh_b[sg] = rb; }\n\
             workgroupBarrier();\n\
             if (lid == 0u && valid) {\n\
                 DW[sidx * channels + c] = ((sh_a[0] + sh_a[1]) + (sh_a[2] + sh_a[3])) + ((sh_a[4] + sh_a[5]) + (sh_a[6] + sh_a[7]));\n\
                 DB[sidx * channels + c] = ((sh_b[0] + sh_b[1]) + (sh_b[2] + sh_b[3])) + ((sh_b[4] + sh_b[5]) + (sh_b[6] + sh_b[7]));\n\
             }"
        } else {
            "sh_a[lid] = aw; sh_b[lid] = ab;\n\
             workgroupBarrier();\n\
             for (var step = 128u; step > 0u; step >>= 1u) {\n\
                 if (lid < step) { sh_a[lid] += sh_a[lid + step]; sh_b[lid] += sh_b[lid + step]; }\n\
                 workgroupBarrier();\n\
             }\n\
             if (lid == 0u && valid) {\n\
                 DW[sidx * channels + c] = sh_a[0];\n\
                 DB[sidx * channels + c] = sh_b[0];\n\
             }"
        };
        (
            "@group(0) @binding(4) var<storage, read_write> DW: array<f32>;\n\
             @group(0) @binding(5) var<storage, read_write> DB: array<f32>;",
            format!("var<workgroup> sh_a: array<f32, {sh_n}>;\nvar<workgroup> sh_b: array<f32, {sh_n}>;"),
            "var aw = 0.0; var ab = 0.0;",
            "let sb = (n * num_groups + g) * 3u;\n\
             aw += lane_sum(gv * gn_xh(V4(X[idx]), STATS[sb], STATS[sb + 1u], STATS[sb + 2u]));\n\
             ab += lane_sum(gv);",
            reduce,
        )
    } else {
        let reduce = if sg {
            "let rv = subgroupAdd(acc);\n\
             let sg = min(sgid, 7u);\n\
             if (lane == 0u) { sh_a[sg] = rv; }\n\
             workgroupBarrier();\n\
             if (lid == 0u && valid) {\n\
                 OUTB[sidx * channels + c] = ((sh_a[0] + sh_a[1]) + (sh_a[2] + sh_a[3])) + ((sh_a[4] + sh_a[5]) + (sh_a[6] + sh_a[7]));\n\
             }"
        } else {
            "sh_a[lid] = acc;\n\
             workgroupBarrier();\n\
             for (var step = 128u; step > 0u; step >>= 1u) {\n\
                 if (lid < step) { sh_a[lid] += sh_a[lid + step]; }\n\
                 workgroupBarrier();\n\
             }\n\
             if (lid == 0u && valid) { OUTB[sidx * channels + c] = sh_a[0]; }"
        };
        (
            "@group(0) @binding(4) var<storage, read_write> OUTB: array<f32>;",
            format!("var<workgroup> sh_a: array<f32, {sh_n}>;"),
            "var acc = 0.0;",
            "if (MODE == 0u) {\n\
                 let sb = (n * num_groups + g) * 3u;\n\
                 acc += lane_sum(gv * gn_xh(V4(X[idx]), STATS[sb], STATS[sb + 1u], STATS[sb + 2u]));\n\
             } else {\n\
                 acc += lane_sum(gv);\n\
             }",
            reduce,
        )
    };
    let entry = wg256_entry("gn_bwd_dwb_run", sg);
    format!(
        "{pre}const RMS: bool = false;\n{WGSL_LANE_SUM}{LANE_HELPERS}{GN_XH_HELPER}\n\
         @group(0) @binding(1) var<storage, read> X: array<E>;\n\
         @group(0) @binding(2) var<storage, read> G: array<E>;\n\
         @group(0) @binding(3) var<storage, read> STATS: array<f32>;\n\
         {out_binds}\n{sh_decls}\n\
         fn gn_bwd_dwb_run(wid: vec3<u32>, nwg: vec3<u32>, lid: u32, sgid: u32, lane: u32) {{\n\
             let gid = wid.y * nwg.x + wid.x;\n\
             let channels = pu(0u); let hw_u = pu(1u); let m_u = pu(2u);\n\
             let cpg = pu(3u); let num_groups = pu(4u); let splits = pu(5u); let chunk = pu(6u);\n\
             let sidx = gid / channels;\n\
             let c = gid % channels;\n\
             let g = c / cpg;\n\
             let valid = sidx < splits;\n\
             {acc_decls}\n\
             if (valid) {{\n\
                 let start = sidx * chunk;\n\
                 let end = min(start + chunk, m_u);\n\
                 for (var e = start + lid; e < end; e += 256u) {{\n\
                     let n = e / hw_u;\n\
                     let s = e - n * hw_u;\n\
                     let idx = (n * channels + c) * hw_u + s;\n\
                     let gv = V4(G[idx]);\n\
                     {loop_body}\n\
                 }}\n\
             }}\n\
             {reduce_store}\n\
         }}{entry}"
    )
}

use Access::{Read as R, ReadWrite as RW};

static GN_FWD: KernelDef = KernelDef {
    name: "gn_fwd",
    storage: &[R, R, R, RW, RW],
    source: Source::Generated(|s| {
        gen_gn_row(s, include_str!("../shaders/group_norm_fwd.wgsl"), "gn_fwd_run", true)
    }),
};
static GN_BWD_DX: KernelDef = KernelDef {
    name: "gn_bwd_dx",
    storage: &[R, R, R, R, RW],
    source: Source::Generated(|s| {
        gen_gn_row(s, include_str!("../shaders/group_norm_bwd_dx.wgsl"), "gn_bwd_dx_run", false)
    }),
};
static GN_BWD_DWB: KernelDef = KernelDef {
    name: "gn_bwd_dwb",
    storage: &[R, R, R, RW, RW],
    source: Source::Generated(|s| gen_gn_bwd_dwb(s, true)),
};
static GN_BWD_PARAM: KernelDef = KernelDef {
    name: "gn_bwd_param",
    storage: &[R, R, R, RW],
    source: Source::Generated(|s| gen_gn_bwd_dwb(s, false)),
};

/// This module's kernels, for the precompile registry (`kernels::find_def`).
pub(crate) static DEFS: &[&KernelDef] = &[&GN_FWD, &GN_BWD_DX, &GN_BWD_DWB, &GN_BWD_PARAM];

/// Split plan `(splits, chunk_units)` for per-channel `(N, H, W)` parameter gradient reduction.
fn gn_dwb_split_plan(channels: usize, m_u: usize) -> (usize, usize) {
    if m_u < GN_DWB_SPLIT_MIN_M || channels >= 256 {
        return (1, m_u);
    }
    let s0 = 512usize.div_ceil(channels).min((m_u / GN_DWB_MIN_CHUNK).max(1)).min(64);
    if s0 <= 1 {
        return (1, m_u);
    }
    let chunk = m_u.div_ceil(s0);
    (m_u.div_ceil(chunk), chunk)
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

/// Fused GroupNorm forward over dense NCHW `[n, c, hw]` (`F32` or `F16` activations and params, `F32` stats),
/// writing `y [n, c, hw]` and `stats [n * num_groups, 3]` where each row holds `(mean, rstd_scaled, scale)`
/// with `rstd = rstd_scaled * scale`.
///
/// All bound storage buffers (including odd-length `F16` activation and parameter buffers) must have byte sizes
/// that are multiples of 4 (as [`GpuContext::alloc`] guarantees).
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
    if total == 0 {
        return Ok(());
    }
    check_u32_span(total, op)?;
    check_u32_span(stats_len, op)?;
    let vec4 = m.is_multiple_of(4);
    let hw_vec4 = vec4 && hw.is_multiple_of(4);
    let units = if vec4 { m / 4 } else { m };
    let hw_or_hwu = if hw_vec4 { hw / 4 } else { hw };
    let mut spec = Spec::new()
        .bool("HAS_W", weight.is_some())
        .bool("HAS_B", bias.is_some())
        .bool("VEC4", vec4)
        .bool("HW_VEC4", hw_vec4)
        .bool("CACHE", units <= GN_CACHE_MAX)
        .f16(dtype == DType::F16)
        .subgroups(use_subgroups(ctx));
    if weight.is_some_and(|(_, dt)| dt == DType::F16) {
        spec = spec.bool("W_F16", true);
    }
    if bias.is_some_and(|(_, dt)| dt == DType::F16) {
        spec = spec.bool("B_F16", true);
    }
    let k = ctx.kernel(&GN_FWD, spec)?;
    let p = Params::new()
        .uz(ng)?
        .uz(units)?
        .uz(cpg)?
        .uz(hw_or_hwu)?
        .uz(num_groups)?
        .f((1.0 / m as f64) as f32)
        .f(eps)
        .f(eps.sqrt());
    ctx.dispatch(
        &k,
        &[x, weight.map_or(ctx.dummy(), |(b, _)| b), bias.map_or(ctx.dummy(), |(b, _)| b), y, stats],
        &p,
        ctx.grid_1d(ng as u64 * 256, 256)?,
    )
}

/// Fused GroupNorm backward over dense NCHW `[n, c, hw]` (`F32` or `F16` activations and weight, `F32`
/// `stats [n * num_groups, 3]` and parameter gradients), writing optional `dx [n, c, hw]` and optional `F32`
/// `dweight [c]` / `dbias [c]`.
///
/// All bound storage buffers (including odd-length `F16` activation and parameter buffers) must have byte sizes
/// that are multiples of 4 (as [`GpuContext::alloc`] guarantees).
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
    let op = "group_norm_backward";
    check_dtype(ctx, dtype, op)?;
    let (cpg, m, ng, total) = check_gn_dims(n, c, hw, num_groups, op)?;
    let stats_len = prod(&[ng, 3])?;
    for buf in [x, grad] {
        check_storage_buf(buf, total, dtype, op)?;
    }
    if let Some(dx_buf) = dx {
        check_storage_buf(dx_buf, total, dtype, op)?;
    }
    check_storage_buf(stats, stats_len, DType::F32, op)?;
    check_param_buf(ctx, weight, c, dtype, op)?;
    for opt in [dweight, dbias].into_iter().flatten() {
        check_storage_buf(opt, c, DType::F32, op)?;
    }
    if total == 0 {
        for opt in [dweight, dbias].into_iter().flatten() {
            strided::fill_words(ctx, opt, c, 0, 0)?;
        }
        return Ok(());
    }
    if dx.is_none() && dweight.is_none() && dbias.is_none() {
        return Ok(());
    }
    check_u32_span(total, op)?;
    check_u32_span(stats_len, op)?;
    let vec4 = m.is_multiple_of(4);
    let hw_vec4 = vec4 && hw.is_multiple_of(4);
    let units = if vec4 { m / 4 } else { m };
    let hw_or_hwu = if hw_vec4 { hw / 4 } else { hw };
    let half = dtype == DType::F16;
    let sg = use_subgroups(ctx);

    if let Some(dx_buf) = dx {
        let mut dx_spec = Spec::new()
            .bool("HAS_W", weight.is_some())
            .bool("VEC4", vec4)
            .bool("HW_VEC4", hw_vec4)
            .bool("CACHE", units <= GN_CACHE_MAX)
            .f16(half)
            .subgroups(sg);
        if weight.is_some_and(|(_, dt)| dt == DType::F16) {
            dx_spec = dx_spec.bool("W_F16", true);
        }
        let k_dx = ctx.kernel(&GN_BWD_DX, dx_spec)?;
        let p_dx = Params::new()
            .uz(ng)?
            .uz(units)?
            .uz(cpg)?
            .uz(hw_or_hwu)?
            .uz(num_groups)?
            .f((1.0 / m as f64) as f32);
        ctx.dispatch(
            &k_dx,
            &[x, grad, weight.map_or(ctx.dummy(), |(b, _)| b), stats, dx_buf],
            &p_dx,
            ctx.grid_1d(ng as u64 * 256, 256)?,
        )?;
    }

    if dweight.is_none() && dbias.is_none() {
        return Ok(());
    }
    let dwb_vec4 = hw.is_multiple_of(4);
    let hw_u = if dwb_vec4 { hw / 4 } else { hw };
    let m_u = prod(&[n, hw_u])?;
    let (splits, chunk) = gn_dwb_split_plan(c, m_u);
    let groups = prod(&[splits, c])?;
    check_u32_span(groups, op)?;
    check_u32_span(prod(&[splits, chunk])?, op)?;
    let p_dwb = Params::new().uz(c)?.uz(hw_u)?.uz(m_u)?.uz(cpg)?.uz(num_groups)?.uz(splits)?.uz(chunk)?;
    let grid = ctx.grid_1d(groups as u64 * 256, 256)?;
    let finish = |part: &wgpu::Buffer, dst: &wgpu::Buffer| {
        reduce::reduce_as(ctx, reduce::ReduceOp::Sum, (part, DType::F32), (dst, DType::F32), 1, splits, c)
    };
    let base_spec = Spec::new().bool("VEC4", dwb_vec4).f16(half).subgroups(sg);
    match (dweight, dbias) {
        (Some(dw), Some(db)) => {
            let k = ctx.kernel(&GN_BWD_DWB, base_spec)?;
            if splits == 1 {
                ctx.dispatch(&k, &[x, grad, stats, dw, db], &p_dwb, grid)?;
            } else {
                let bytes = DType::F32.bytes(prod(&[splits, c])?);
                let (pw, pb) = (ctx.alloc(bytes)?, ctx.alloc(bytes)?);
                ctx.dispatch(&k, &[x, grad, stats, pw.raw(), pb.raw()], &p_dwb, grid)?;
                finish(pw.raw(), dw)?;
                finish(pb.raw(), db)?;
            }
        }
        (Some(out), None) | (None, Some(out)) => {
            let mode = u32::from(dweight.is_none());
            let k = ctx.kernel(&GN_BWD_PARAM, base_spec.u32("MODE", mode))?;
            if splits == 1 {
                ctx.dispatch(&k, &[x, grad, stats, out], &p_dwb, grid)?;
            } else {
                let part = ctx.alloc(DType::F32.bytes(prod(&[splits, c])?))?;
                ctx.dispatch(&k, &[x, grad, stats, part.raw()], &p_dwb, grid)?;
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
                    .bool("HAS_W", true)
                    .bool("HAS_B", true)
                    .bool("VEC4", true)
                    .bool("HW_VEC4", true)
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
            (&GN_BWD_DWB, Spec::new().bool("VEC4", true).subgroups(false)),
            (&GN_BWD_PARAM, Spec::new().bool("VEC4", false).u32("MODE", 0).subgroups(false)),
        ] {
            let wgsl = crate::pipeline::render(def, &spec);
            assert!(!wgsl.contains("subgroup"), "portable {} emitted subgroup token:\n{wgsl}", def.name);
            if def.name == "gn_fwd" {
                assert!(
                    wgsl.contains("workgroupUniformLoad"),
                    "gn_fwd portable must return uniform reduction via workgroupUniformLoad"
                );
            }
        }
    }
}
