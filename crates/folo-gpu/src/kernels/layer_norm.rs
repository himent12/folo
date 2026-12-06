//! Fused WGSL LayerNorm and RMSNorm forward and backward kernels over the last dimension (`[outer, d]`).
//!
//! Forward (`norm_fwd`): one 256-thread workgroup per row, native `F32` or `F16` activations and params
//! (`F32` stats/accumulation), `vec4` loads/stores when `d % 4 == 0`, per-thread register caching up to 4
//! units (`d <= 4096` with `VEC4`, `d <= 1024` scalar), 1-barrier 32-wide subgroup reductions with a portable
//! 8-barrier shared-memory tree fallback, and scale-normalized variance/RMS fallback for extreme finite
//! magnitudes (`1e20`, `1e-23`, `eps = 0`).
//!
//! Backward:
//! 1. `norm_bwd_dx`: one 256-thread workgroup per row computes `dx` (tracking `sum(x_hat)` in LayerNorm to
//!    preserve large-offset translation invariance `sum(dx) == 0`), register-cached when `units <= 1024`.
//! 2. `norm_bwd_dwb` / `norm_bwd_param`: coalesced `(32, 8)` column reduction over `outer` for `dweight` and
//!    `dbias`, with split-K when `outer` is large and column tiles are few, finishing via `reduce::reduce_as`.

use super::{
    WGSL_LANE_SUM, check_buf, prod, reduce, strided, use_subgroups, vec_prelude_for, wg256_entry,
    wg256_reduce_sum_fn,
};
use crate::DType;
use crate::context::GpuContext;
use crate::error::{GpuError, Result};
use crate::kernels::gemm::check_dtype;
use crate::pipeline::{Access, KernelDef, Params, Source, Spec};

fn param_f32_prelude(vec: bool) -> &'static str {
    if vec {
        "alias PF = vec4<f32>;\nfn PF4(x: PF) -> vec4<f32> { return x; }\nfn PFOUT(v: vec4<f32>) -> PF { return v; }\n"
    } else {
        "alias PF = f32;\nfn PF4(x: PF) -> vec4<f32> { return vec4<f32>(x); }\nfn PFOUT(v: vec4<f32>) -> PF { return v.x; }\n"
    }
}

fn param_read_prelude(ty: &str, load_fn: &str, vec: bool, f16: bool) -> String {
    match (vec, f16) {
        (true, false) => {
            format!("alias {ty} = vec4<f32>;\nfn {load_fn}(x: {ty}) -> vec4<f32> {{ return x; }}\n")
        }
        (false, false) => {
            format!("alias {ty} = f32;\nfn {load_fn}(x: {ty}) -> vec4<f32> {{ return vec4<f32>(x); }}\n")
        }
        (true, true) => {
            format!(
                "alias {ty} = vec4<f16>;\nfn {load_fn}(x: {ty}) -> vec4<f32> {{ return vec4<f32>(x); }}\n"
            )
        }
        (false, true) => {
            format!("alias {ty} = f16;\nfn {load_fn}(x: {ty}) -> vec4<f32> {{ return vec4<f32>(f32(x)); }}\n")
        }
    }
}

/// Max per-row units (`d / 4` when `VEC4`, else `d`) cached in per-thread registers (4 units × 256 threads).
const NORM_ROW_CACHE_MAX: usize = 1024;
/// Minimum `outer` rows before splitting `dweight` / `dbias` column reduction along `outer`.
const DWB_SPLIT_MIN_OUTER: usize = 256;
/// Minimum rows per split chunk for `dweight` / `dbias`.
const DWB_MIN_CHUNK: usize = 32;

pub(super) const REDUCE_EXTRA_SG: &str = r#"
fn reduce_sum_max(lid: u32, sgid: u32, lane: u32, s: f32, mx: f32) -> vec2<f32> {
    let rs = subgroupAdd(s); let rm = subgroupMax(mx);
    let sg = min(sgid, 7u);
    if (lane == 0u) { sh_a[sg] = rs; sh_b[sg] = rm; }
    workgroupBarrier();
    if (lid == 0u) {
        let vs = ((sh_a[0] + sh_a[1]) + (sh_a[2] + sh_a[3])) + ((sh_a[4] + sh_a[5]) + (sh_a[6] + sh_a[7]));
        let vm = max(max(max(sh_b[0], sh_b[1]), max(sh_b[2], sh_b[3])), max(max(sh_b[4], sh_b[5]), max(sh_b[6], sh_b[7])));
        sh_u = vec2<f32>(vs, vm);
    }
    return workgroupUniformLoad(&sh_u);
}
fn reduce_sum3(lid: u32, sgid: u32, lane: u32, a: f32, b: f32, c: f32) -> vec3<f32> {
    let ra = subgroupAdd(a); let rb = subgroupAdd(b); let rc = subgroupAdd(c);
    let sg = min(sgid, 7u);
    if (lane == 0u) { sh_a[sg] = ra; sh_b[sg] = rb; sh_c[sg] = rc; }
    workgroupBarrier();
    var va = sh_a[lane & 7u]; var vb = sh_b[lane & 7u]; var vc = sh_c[lane & 7u];
    for (var m = 4u; m > 0u; m >>= 1u) {
        va += subgroupShuffleXor(va, m); vb += subgroupShuffleXor(vb, m); vc += subgroupShuffleXor(vc, m);
    }
    return vec3<f32>(va, vb, vc);
}
"#;

pub(super) const REDUCE_EXTRA_PORTABLE: &str = r#"
fn reduce_sum_max(lid: u32, sgid: u32, lane: u32, s: f32, mx: f32) -> vec2<f32> {
    sh_a[lid] = s; sh_b[lid] = mx;
    workgroupBarrier();
    for (var step = 128u; step > 0u; step >>= 1u) {
        if (lid < step) { sh_a[lid] += sh_a[lid + step]; sh_b[lid] = max(sh_b[lid], sh_b[lid + step]); }
        workgroupBarrier();
    }
    if (lid == 0u) { sh_u = vec2<f32>(sh_a[0], sh_b[0]); }
    return workgroupUniformLoad(&sh_u);
}
fn reduce_sum3(lid: u32, sgid: u32, lane: u32, a: f32, b: f32, c: f32) -> vec3<f32> {
    sh_a[lid] = a; sh_b[lid] = b; sh_c[lid] = c;
    workgroupBarrier();
    for (var step = 128u; step > 0u; step >>= 1u) {
        if (lid < step) { sh_a[lid] += sh_a[lid + step]; sh_b[lid] += sh_b[lid + step]; sh_c[lid] += sh_c[lid + step]; }
        workgroupBarrier();
    }
    let res = vec3<f32>(sh_a[0], sh_b[0], sh_c[0]);
    workgroupBarrier();
    return res;
}
"#;

pub(super) const LANE_HELPERS: &str = r#"
fn lane_amax(v: vec4<f32>) -> f32 {
    let a = abs(v);
    if (VEC) { return max(max(a.x, a.y), max(a.z, a.w)); }
    return a.x;
}
fn is_finite1(x: f32) -> bool { return (bitcast<u32>(x) & 0x7fffffffu) < 0x7f800000u; }
fn is_inf1(x: f32) -> bool { return (bitcast<u32>(x) & 0x7fffffffu) == 0x7f800000u; }
fn norm_xh(x: vec4<f32>, mean: f32, rstd: f32) -> vec4<f32> {
    if (rstd > 0.0 && rstd < 1e-30) {
        let xs = ldexp(x, vec4<i32>(-96i));
        let ms = select(vec4<f32>(ldexp(mean, -96i)), vec4<f32>(0.0), RMS);
        return (xs - ms) * ldexp(rstd, 96i);
    }
    let xc = select(x - vec4<f32>(mean), x, RMS);
    return xc * rstd;
}
"#;

fn sum8(sh: &str) -> String {
    format!(
        "(({sh}[lid.x] + {sh}[32u + lid.x]) + ({sh}[64u + lid.x] + {sh}[96u + lid.x])) \
         + (({sh}[128u + lid.x] + {sh}[160u + lid.x]) + ({sh}[192u + lid.x] + {sh}[224u + lid.x]))"
    )
}

/// Coalesced `(32, 8)` column reduction for `F32` `dweight` and/or `dbias` over `X`/`G` (`F32` or `F16`).
/// Params: 0 = outer, 1 = units_d (`d / 4` when VEC4 else `d`), 2 = col_groups (`ceil(units_d / 32)`),
/// 3 = splits, 4 = chunk_rows (`ceil(outer / splits)`).
fn gen_bwd_dwb(spec: &Spec, two_out: bool) -> String {
    let pre = vec_prelude_for(spec);
    let pf = param_f32_prelude(spec.get_bool("VEC4"));
    let (out_binds, sh_decls, acc_decls, loop_body, sh_store, reduce_store) = if two_out {
        (
            "@group(0) @binding(5) var<storage, read_write> DW: array<PF>;\n\
             @group(0) @binding(6) var<storage, read_write> DB: array<PF>;",
            "var<workgroup> sh_w: array<vec4<f32>, 256>;\nvar<workgroup> sh_b: array<vec4<f32>, 256>;",
            "var aw = vec4<f32>(0.0); var ab = vec4<f32>(0.0);",
            "var mean = 0.0; if (!RMS) { mean = MEAN[o]; }\n\
             aw += gv * norm_xh(V4(X[idx]), mean, RSTD[o]); ab += gv;",
            "sh_w[slot] = aw; sh_b[slot] = ab;",
            format!(
                "DW[sidx * units + col] = PFOUT({}); DB[sidx * units + col] = PFOUT({});",
                sum8("sh_w"),
                sum8("sh_b")
            ),
        )
    } else {
        // MODE 0 = dweight, MODE 1 = dbias.
        (
            "@group(0) @binding(5) var<storage, read_write> OUTB: array<PF>;",
            "var<workgroup> sh_v: array<vec4<f32>, 256>;",
            "var acc = vec4<f32>(0.0);",
            "if (MODE == 0u) { var mean = 0.0; if (!RMS) { mean = MEAN[o]; } acc += gv * norm_xh(V4(X[idx]), mean, RSTD[o]); } else { acc += gv; }",
            "sh_v[slot] = acc;",
            format!("OUTB[sidx * units + col] = PFOUT({});", sum8("sh_v")),
        )
    };
    format!(
        "{pre}{pf}{WGSL_LANE_SUM}{LANE_HELPERS}\n\
         @group(0) @binding(1) var<storage, read> X: array<E>;\n\
         @group(0) @binding(2) var<storage, read> G: array<E>;\n\
         @group(0) @binding(3) var<storage, read> MEAN: array<f32>;\n\
         @group(0) @binding(4) var<storage, read> RSTD: array<f32>;\n\
         {out_binds}\n{sh_decls}\n\
         @compute @workgroup_size(32, 8)\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,\n\
                 @builtin(local_invocation_id) lid: vec3<u32>) {{\n\
             let g = wid.y * nwg.x + wid.x;\n\
             let outer = pu(0u); let units = pu(1u); let col_groups = pu(2u); let splits = pu(3u); let chunk = pu(4u);\n\
             let sidx = g / col_groups;\n\
             let col = (g % col_groups) * 32u + lid.x;\n\
             {acc_decls}\n\
             let valid = sidx < splits && col < units;\n\
             if (valid) {{\n\
                 let start = sidx * chunk;\n\
                 let end = min(start + chunk, outer);\n\
                 for (var o = start + lid.y; o < end; o += 8u) {{\n\
                     let idx = o * units + col;\n\
                     let gv = V4(G[idx]);\n\
                     {loop_body}\n\
                 }}\n\
             }}\n\
             let slot = lid.y * 32u + lid.x;\n\
             {sh_store}\n\
             workgroupBarrier();\n\
             if (lid.y == 0u && valid) {{\n\
                 {reduce_store}\n\
             }}\n\
         }}\n"
    )
}

fn gen_row_norm(s: &Spec, body: &str, entry_fn: &str, has_bias_binding: bool) -> String {
    let sg = s.is_subgroups();
    let vec = s.get_bool("VEC4");
    let w_f16 = s.is_f16() && s.get_bool("W_F16");
    let b_f16 = s.is_f16() && s.get_bool("B_F16");
    let n = if sg { 8 } else { 256 };
    let extra = if sg { REDUCE_EXTRA_SG } else { REDUCE_EXTRA_PORTABLE };
    let pb = if has_bias_binding { param_read_prelude("PB", "PB4", vec, b_f16) } else { String::new() };
    format!(
        "{}{}{}const CACHE_ROW: bool = {};\n{WGSL_LANE_SUM}{LANE_HELPERS}\
         var<workgroup> sh_a: array<f32, {n}>;\n\
         var<workgroup> sh_b: array<f32, {n}>;\n\
         var<workgroup> sh_c: array<f32, {n}>;\n\
         var<workgroup> sh_u: vec2<f32>;\n\
         {}{extra}{body}{}",
        vec_prelude_for(s),
        param_read_prelude("PW", "PW4", vec, w_f16),
        pb,
        s.get_bool("CACHE"),
        wg256_reduce_sum_fn("reduce_sum1", "sh_a", sg, true),
        wg256_entry(entry_fn, sg),
    )
}

use Access::{Read as R, ReadWrite as RW};

static NORM_FWD: KernelDef = KernelDef {
    name: "norm_fwd",
    storage: &[R, R, R, RW, RW, RW],
    source: Source::Generated(|s| {
        gen_row_norm(s, include_str!("../shaders/layer_norm_fwd.wgsl"), "norm_fwd_run", true)
    }),
};
static NORM_BWD_DX: KernelDef = KernelDef {
    name: "norm_bwd_dx",
    storage: &[R, R, R, R, R, RW],
    source: Source::Generated(|s| {
        gen_row_norm(s, include_str!("../shaders/layer_norm_bwd_dx.wgsl"), "norm_bwd_dx_run", false)
    }),
};
static NORM_BWD_DWB: KernelDef = KernelDef {
    name: "norm_bwd_dwb",
    storage: &[R, R, R, R, RW, RW],
    source: Source::Generated(|s| gen_bwd_dwb(s, true)),
};
static NORM_BWD_PARAM: KernelDef = KernelDef {
    name: "norm_bwd_param",
    storage: &[R, R, R, R, RW],
    source: Source::Generated(|s| gen_bwd_dwb(s, false)),
};

/// This module's kernels, for the precompile registry (`kernels::find_def`).
pub(crate) static DEFS: &[&KernelDef] = &[&NORM_FWD, &NORM_BWD_DX, &NORM_BWD_DWB, &NORM_BWD_PARAM];

/// Split plan `(splits, chunk_rows)` for column-reducing `[outer, d]` parameter gradients.
fn dwb_split_plan(outer: usize, units_d: usize) -> (usize, usize) {
    let col_groups = units_d.div_ceil(32);
    if outer < DWB_SPLIT_MIN_OUTER || col_groups >= 256 {
        return (1, outer);
    }
    let s0 = 512usize.div_ceil(col_groups).min((outer / DWB_MIN_CHUNK).max(1));
    if s0 <= 1 {
        return (1, outer);
    }
    let chunk = outer.div_ceil(s0);
    (outer.div_ceil(chunk), chunk)
}

pub(super) fn check_storage_buf(buf: &wgpu::Buffer, elems: usize, dtype: DType, what: &str) -> Result<()> {
    check_buf(buf, elems, dtype, what)?;
    if !buf.size().is_multiple_of(4) {
        return Err(GpuError::Shape(format!(
            "{what}: storage buffer size {} must be a multiple of 4 bytes",
            buf.size()
        )));
    }
    Ok(())
}

pub(super) fn check_eps(eps: f32, op: &'static str) -> Result<()> {
    if !eps.is_finite() || eps < 0.0 {
        return Err(GpuError::Shape(format!("{op}: eps must be finite and >= 0 (got {eps})")));
    }
    Ok(())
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

pub(super) fn check_u32_span(n: usize, op: &'static str) -> Result<()> {
    u32::try_from(n).map(drop).map_err(|_| GpuError::Limit(format!("{op}: {n} units exceed u32 indexing")))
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
    let mut spec = Spec::new()
        .bool("RMS", rms)
        .bool("HAS_W", weight.is_some())
        .bool("HAS_B", bias.is_some())
        .bool("VEC4", vec4)
        .bool("CACHE", units <= NORM_ROW_CACHE_MAX)
        .f16(dtype == DType::F16)
        .subgroups(use_subgroups(ctx));
    if weight.is_some_and(|(_, dt)| dt == DType::F16) {
        spec = spec.bool("W_F16", true);
    }
    if bias.is_some_and(|(_, dt)| dt == DType::F16) {
        spec = spec.bool("B_F16", true);
    }
    let k = ctx.kernel(&NORM_FWD, spec)?;
    let p = Params::new().uz(outer)?.uz(units)?.f((1.0 / d as f64) as f32).f(eps).f(eps.sqrt());
    // MEAN binding is never written when `RMS == true`; allocate a tiny scratch dummy so it never aliases `rstd`.
    let dummy_mean = if mean.is_none() { Some(ctx.alloc(4)?) } else { None };
    let mean_buf = mean.unwrap_or_else(|| dummy_mean.as_ref().unwrap().raw());
    ctx.dispatch(
        &k,
        &[x, weight.map_or(ctx.dummy(), |(b, _)| b), bias.map_or(ctx.dummy(), |(b, _)| b), y, mean_buf, rstd],
        &p,
        ctx.grid_1d(outer as u64 * 256, 256)?,
    )
}

/// Fused LayerNorm forward over dense `[outer, d]` (`F32` or `F16` activations, `F32` or `F16` params, `F32` stats),
/// writing `y [outer, d]`, `mean [outer]`, `rstd [outer]`.
///
/// All bound storage buffers (including odd-length `F16` activation and parameter buffers) must have byte sizes
/// that are multiples of 4 (as [`GpuContext::alloc`] guarantees).
#[allow(clippy::too_many_arguments)]
pub fn layer_norm_forward_typed(
    ctx: &GpuContext,
    x: &wgpu::Buffer,
    weight: Option<(&wgpu::Buffer, DType)>,
    bias: Option<(&wgpu::Buffer, DType)>,
    y: &wgpu::Buffer,
    mean: &wgpu::Buffer,
    rstd: &wgpu::Buffer,
    outer: usize,
    d: usize,
    eps: f32,
    dtype: DType,
) -> Result<()> {
    norm_forward_impl(ctx, false, x, weight, bias, y, Some(mean), rstd, outer, d, eps, dtype)
}

/// Fused LayerNorm forward over dense `[outer, d]` (`F32` or `F16` activations, `F32` params/stats),
/// writing `y [outer, d]`, `mean [outer]`, `rstd [outer]`.
#[allow(clippy::too_many_arguments)]
pub fn layer_norm_forward_dtype(
    ctx: &GpuContext,
    x: &wgpu::Buffer,
    weight: Option<&wgpu::Buffer>,
    bias: Option<&wgpu::Buffer>,
    y: &wgpu::Buffer,
    mean: &wgpu::Buffer,
    rstd: &wgpu::Buffer,
    outer: usize,
    d: usize,
    eps: f32,
    dtype: DType,
) -> Result<()> {
    layer_norm_forward_typed(
        ctx,
        x,
        weight.map(|b| (b, DType::F32)),
        bias.map(|b| (b, DType::F32)),
        y,
        mean,
        rstd,
        outer,
        d,
        eps,
        dtype,
    )
}

/// Fused LayerNorm forward over dense f32 `[outer, d]`, writing `y [outer, d]`, `mean [outer]`, `rstd [outer]`.
#[allow(clippy::too_many_arguments)]
pub fn layer_norm_forward(
    ctx: &GpuContext,
    x: &wgpu::Buffer,
    weight: Option<&wgpu::Buffer>,
    bias: Option<&wgpu::Buffer>,
    y: &wgpu::Buffer,
    mean: &wgpu::Buffer,
    rstd: &wgpu::Buffer,
    outer: usize,
    d: usize,
    eps: f32,
) -> Result<()> {
    layer_norm_forward_dtype(ctx, x, weight, bias, y, mean, rstd, outer, d, eps, DType::F32)
}

/// Fused RMSNorm forward over dense `[outer, d]` (`F32` or `F16` activations, `F32` or `F16` weight, `F32` stats),
/// writing `y [outer, d]` and `rstd [outer]`.
///
/// All bound storage buffers (including odd-length `F16` activation and parameter buffers) must have byte sizes
/// that are multiples of 4 (as [`GpuContext::alloc`] guarantees).
#[allow(clippy::too_many_arguments)]
pub fn rms_norm_forward_typed(
    ctx: &GpuContext,
    x: &wgpu::Buffer,
    weight: Option<(&wgpu::Buffer, DType)>,
    y: &wgpu::Buffer,
    rstd: &wgpu::Buffer,
    outer: usize,
    d: usize,
    eps: f32,
    dtype: DType,
) -> Result<()> {
    norm_forward_impl(ctx, true, x, weight, None, y, None, rstd, outer, d, eps, dtype)
}

/// Fused RMSNorm forward over dense `[outer, d]` (`F32` or `F16` activations, `F32` params/stats),
/// writing `y [outer, d]` and `rstd [outer]`.
#[allow(clippy::too_many_arguments)]
pub fn rms_norm_forward_dtype(
    ctx: &GpuContext,
    x: &wgpu::Buffer,
    weight: Option<&wgpu::Buffer>,
    y: &wgpu::Buffer,
    rstd: &wgpu::Buffer,
    outer: usize,
    d: usize,
    eps: f32,
    dtype: DType,
) -> Result<()> {
    rms_norm_forward_typed(ctx, x, weight.map(|b| (b, DType::F32)), y, rstd, outer, d, eps, dtype)
}

/// Fused RMSNorm forward over dense f32 `[outer, d]`, writing `y [outer, d]` and `rstd [outer]`.
#[allow(clippy::too_many_arguments)]
pub fn rms_norm_forward(
    ctx: &GpuContext,
    x: &wgpu::Buffer,
    weight: Option<&wgpu::Buffer>,
    y: &wgpu::Buffer,
    rstd: &wgpu::Buffer,
    outer: usize,
    d: usize,
    eps: f32,
) -> Result<()> {
    rms_norm_forward_dtype(ctx, x, weight, y, rstd, outer, d, eps, DType::F32)
}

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
    let half = dtype == DType::F16;
    let mean_buf = mean.unwrap_or(ctx.dummy());
    let mut dx_spec = Spec::new()
        .bool("RMS", rms)
        .bool("HAS_W", weight.is_some())
        .bool("VEC4", vec4)
        .bool("CACHE", units <= NORM_ROW_CACHE_MAX)
        .f16(half)
        .subgroups(use_subgroups(ctx));
    if weight.is_some_and(|(_, dt)| dt == DType::F16) {
        dx_spec = dx_spec.bool("W_F16", true);
    }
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
    let (splits, chunk) = dwb_split_plan(outer, units);
    let groups = prod(&[splits, col_groups])?;
    check_u32_span(groups, op)?;
    check_u32_span(prod(&[splits, units])?, op)?;
    check_u32_span(prod(&[splits, chunk])?, op)?;
    let p_dwb = Params::new().uz(outer)?.uz(units)?.uz(col_groups)?.uz(splits)?.uz(chunk)?;
    let grid = ctx.grid_1d(groups as u64 * 256, 256)?;
    let finish = |part: &wgpu::Buffer, dst: &wgpu::Buffer| {
        reduce::reduce_as(ctx, reduce::ReduceOp::Sum, (part, DType::F32), (dst, DType::F32), 1, splits, d)
    };
    let base_spec = Spec::new().bool("RMS", rms).bool("VEC4", vec4).f16(half);
    match (dweight, dbias) {
        (Some(dw), Some(db)) => {
            let k = ctx.kernel(&NORM_BWD_DWB, base_spec)?;
            if splits == 1 {
                ctx.dispatch(&k, &[x, grad, mean_buf, rstd, dw, db], &p_dwb, grid)?;
            } else {
                let bytes = DType::F32.bytes(prod(&[splits, d])?);
                let (pw, pb) = (ctx.alloc(bytes)?, ctx.alloc(bytes)?);
                ctx.dispatch(&k, &[x, grad, mean_buf, rstd, pw.raw(), pb.raw()], &p_dwb, grid)?;
                finish(pw.raw(), dw)?;
                finish(pb.raw(), db)?;
            }
        }
        (Some(out), None) | (None, Some(out)) => {
            let mode = u32::from(dweight.is_none());
            let k = ctx.kernel(&NORM_BWD_PARAM, base_spec.u32("MODE", mode))?;
            if splits == 1 {
                ctx.dispatch(&k, &[x, grad, mean_buf, rstd, out], &p_dwb, grid)?;
            } else {
                let part = ctx.alloc(DType::F32.bytes(prod(&[splits, d])?))?;
                ctx.dispatch(&k, &[x, grad, mean_buf, rstd, part.raw()], &p_dwb, grid)?;
                finish(part.raw(), out)?;
            }
        }
        (None, None) => unreachable!(),
    }
    Ok(())
}

/// Fused LayerNorm backward over dense `[outer, d]` (`F32` or `F16` activations, `F32` or `F16` weight,
/// `F32` stats and parameter gradients).
///
/// All bound storage buffers (including odd-length `F16` activation and parameter buffers) must have byte sizes
/// that are multiples of 4 (as [`GpuContext::alloc`] guarantees).
#[allow(clippy::too_many_arguments)]
pub fn layer_norm_backward_typed(
    ctx: &GpuContext,
    x: &wgpu::Buffer,
    grad: &wgpu::Buffer,
    weight: Option<(&wgpu::Buffer, DType)>,
    mean: &wgpu::Buffer,
    rstd: &wgpu::Buffer,
    dx: &wgpu::Buffer,
    dweight: Option<&wgpu::Buffer>,
    dbias: Option<&wgpu::Buffer>,
    outer: usize,
    d: usize,
    dtype: DType,
) -> Result<()> {
    norm_backward_impl(ctx, false, x, grad, weight, Some(mean), rstd, dx, dweight, dbias, outer, d, dtype)
}

/// Fused LayerNorm backward over dense `[outer, d]` (`F32` or `F16` activations, `F32` params/stats/grads).
#[allow(clippy::too_many_arguments)]
pub fn layer_norm_backward_dtype(
    ctx: &GpuContext,
    x: &wgpu::Buffer,
    grad: &wgpu::Buffer,
    weight: Option<&wgpu::Buffer>,
    mean: &wgpu::Buffer,
    rstd: &wgpu::Buffer,
    dx: &wgpu::Buffer,
    dweight: Option<&wgpu::Buffer>,
    dbias: Option<&wgpu::Buffer>,
    outer: usize,
    d: usize,
    dtype: DType,
) -> Result<()> {
    layer_norm_backward_typed(
        ctx,
        x,
        grad,
        weight.map(|b| (b, DType::F32)),
        mean,
        rstd,
        dx,
        dweight,
        dbias,
        outer,
        d,
        dtype,
    )
}

/// Fused LayerNorm backward over dense f32 `[outer, d]`, writing `dx` and optional `dweight` / `dbias`.
#[allow(clippy::too_many_arguments)]
pub fn layer_norm_backward(
    ctx: &GpuContext,
    x: &wgpu::Buffer,
    grad: &wgpu::Buffer,
    weight: Option<&wgpu::Buffer>,
    mean: &wgpu::Buffer,
    rstd: &wgpu::Buffer,
    dx: &wgpu::Buffer,
    dweight: Option<&wgpu::Buffer>,
    dbias: Option<&wgpu::Buffer>,
    outer: usize,
    d: usize,
) -> Result<()> {
    layer_norm_backward_dtype(ctx, x, grad, weight, mean, rstd, dx, dweight, dbias, outer, d, DType::F32)
}

/// Fused RMSNorm backward over dense `[outer, d]` (`F32` or `F16` activations, `F32` or `F16` weight,
/// `F32` stats and parameter gradients).
///
/// All bound storage buffers (including odd-length `F16` activation and parameter buffers) must have byte sizes
/// that are multiples of 4 (as [`GpuContext::alloc`] guarantees).
#[allow(clippy::too_many_arguments)]
pub fn rms_norm_backward_typed(
    ctx: &GpuContext,
    x: &wgpu::Buffer,
    grad: &wgpu::Buffer,
    weight: Option<(&wgpu::Buffer, DType)>,
    rstd: &wgpu::Buffer,
    dx: &wgpu::Buffer,
    dweight: Option<&wgpu::Buffer>,
    outer: usize,
    d: usize,
    dtype: DType,
) -> Result<()> {
    norm_backward_impl(ctx, true, x, grad, weight, None, rstd, dx, dweight, None, outer, d, dtype)
}

/// Fused RMSNorm backward over dense `[outer, d]` (`F32` or `F16` activations, `F32` params/stats/grads).
#[allow(clippy::too_many_arguments)]
pub fn rms_norm_backward_dtype(
    ctx: &GpuContext,
    x: &wgpu::Buffer,
    grad: &wgpu::Buffer,
    weight: Option<&wgpu::Buffer>,
    rstd: &wgpu::Buffer,
    dx: &wgpu::Buffer,
    dweight: Option<&wgpu::Buffer>,
    outer: usize,
    d: usize,
    dtype: DType,
) -> Result<()> {
    rms_norm_backward_typed(ctx, x, grad, weight.map(|b| (b, DType::F32)), rstd, dx, dweight, outer, d, dtype)
}

/// Fused RMSNorm backward over dense f32 `[outer, d]`, writing `dx` and optional `dweight`.
#[allow(clippy::too_many_arguments)]
pub fn rms_norm_backward(
    ctx: &GpuContext,
    x: &wgpu::Buffer,
    grad: &wgpu::Buffer,
    weight: Option<&wgpu::Buffer>,
    rstd: &wgpu::Buffer,
    dx: &wgpu::Buffer,
    dweight: Option<&wgpu::Buffer>,
    outer: usize,
    d: usize,
) -> Result<()> {
    rms_norm_backward_dtype(ctx, x, grad, weight, rstd, dx, dweight, outer, d, DType::F32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn norm_portable_emits_no_subgroup_tokens() {
        for (def, spec) in [
            (
                &NORM_FWD,
                Spec::new()
                    .bool("RMS", false)
                    .bool("HAS_W", true)
                    .bool("HAS_B", true)
                    .bool("VEC4", true)
                    .bool("CACHE", true)
                    .subgroups(false),
            ),
            (
                &NORM_BWD_DX,
                Spec::new()
                    .bool("RMS", true)
                    .bool("HAS_W", true)
                    .bool("VEC4", false)
                    .bool("CACHE", false)
                    .subgroups(false),
            ),
        ] {
            let wgsl = crate::pipeline::render(def, &spec);
            assert!(!wgsl.contains("subgroup"), "portable {} emitted subgroup token:\n{wgsl}", def.name);
            if def.name == "norm_fwd" {
                assert!(
                    wgsl.contains("workgroupUniformLoad"),
                    "norm_fwd portable must return uniform reduction via workgroupUniformLoad"
                );
            }
        }
    }
}
