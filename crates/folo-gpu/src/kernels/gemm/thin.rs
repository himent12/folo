//! Warp-per-column thin-`M` GEMM/GEMV kernel (`M <= 8`, `!trans_a && trans_b`, `K >= 64`):
//! streams coalesced `vec4` (or scalar) rows of `B` (`[N, K]`) directly into registers while
//! broadcasting `A` (`[M, K]`) from L1, reducing along `K` with a barrier-free 32-wide
//! `subgroupAdd` on native GPUs or a 256-byte shared-memory tree on WebGPU/portable adapters.

use std::fmt::Write as _;

use super::shader::wgsl_ty;
use super::{GemmBias, GemmDesc, bias_code, extent, gemm_params};
use crate::DType;
use crate::context::GpuContext;
use crate::error::Result;
use crate::kernels::{UNARY_FN, use_subgroups};
use crate::pipeline::{Access, KernelDef, Spec, SpecVal};

use Access::{Read as R, ReadWrite as RW};

/// Minimum reduction length `K` for [`GEMM_THIN`] (below this, 32-lane warp reductions underfill).
pub(crate) const MIN_THIN_K: usize = 64;
/// Maximum rows `M` handled by [`GEMM_THIN`] on F32 and non-tensor-core F16.
pub(crate) const MAX_THIN_M: usize = 8;
/// Maximum rows `M` where [`GEMM_THIN`] beats 16×16 tensor-core MMA tiles on F16.
pub(crate) const MAX_THIN_M_COOP: usize = 4;

const WARPS: u32 = 2;
const LANE_STRIDE: u32 = 32;
const MAX_GRID_DIM: usize = 65_535;

pub(crate) static GEMM_THIN: KernelDef = KernelDef::generated("gemm_thin", &[R, R, R, RW], gen_gemm_thin);

pub(crate) fn thin_fits(spec: &Spec) -> bool {
    let in_f16 = spec.get_bool("IN_F16");
    let out_f16 = spec.get_bool("OUT_F16");
    let opt_bools = ["VEC", "CHECK_M", "IN_F16", "OUT_F16"]
        .iter()
        .all(|k| matches!(spec.get(k), None | Some(SpecVal::Bool(_))));
    opt_bools
        && matches!(spec.get("ROWS"), Some(SpecVal::U32(1 | 2 | 4 | 8)))
        && matches!(spec.get("WARPS"), None | Some(SpecVal::U32(WARPS)))
        && matches!(spec.get("BIAS_KIND"), None | Some(SpecVal::U32(0..=2)))
        && matches!(spec.get("ACT"), Some(SpecVal::U32(_)))
        && (!out_f16 || in_f16)
        && spec.is_f16() == in_f16
}

fn rows_bucket(m: usize) -> u32 {
    match m {
        0..=1 => 1,
        2 => 2,
        3..=4 => 4,
        _ => 8,
    }
}

fn gen_gemm_thin(spec: &Spec) -> String {
    let rows = spec.get_u32("ROWS", 1);
    let warps = spec.get_u32("WARPS", WARPS);
    let vec = spec.get_bool("VEC");
    let check_m = spec.get_bool("CHECK_M");
    let bias = spec.get_u32("BIAS_KIND", 0);
    let in_f16 = spec.is_f16() && spec.get_bool("IN_F16");
    let out_f16 = in_f16 && spec.get_bool("OUT_F16");
    let sg = spec.is_subgroups();
    let threads = warps * LANE_STRIDE;

    let ab_ty = wgsl_ty(in_f16, vec);
    let ct = if out_f16 { "f16" } else { "f32" };
    let mut s = String::with_capacity(4096);
    s.push_str(UNARY_FN);
    let _ = writeln!(s, "alias CT = {ct};");
    let _ = writeln!(s, "@group(0) @binding(1) var<storage, read> MA: array<{ab_ty}>;");
    let _ = writeln!(s, "@group(0) @binding(2) var<storage, read> MB: array<{ab_ty}>;");
    let _ = writeln!(s, "@group(0) @binding(3) var<storage, read> MBIAS: array<CT>;");
    let _ = writeln!(s, "@group(0) @binding(4) var<storage, read_write> MC: array<CT>;");
    if !sg {
        let _ = writeln!(s, "var<workgroup> sh: array<f32, {threads}>;");
    }
    if sg {
        let _ = writeln!(
            s,
            "@compute @workgroup_size({threads})\n\
             fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(subgroup_id) sgid: u32, @builtin(subgroup_invocation_id) lane: u32) {{\n\
             \x20 let warp = min(sgid, {}u);",
            warps - 1
        );
    } else {
        let _ = writeln!(
            s,
            "@compute @workgroup_size({threads})\n\
             fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {{\n\
             \x20 let warp = lid >> 5u; let lane = lid & 31u;"
        );
    }
    let _ = writeln!(
        s,
        "  let M = pu(0u); let N = pu(1u); let K = pu(2u); let lda = pu(3u); let ldb = pu(4u); let ldc = pu(5u);\n\
         \x20 let b1 = wid.z / pu(6u); let b2 = wid.z % pu(6u);\n\
         \x20 let offA = pu(8u) + b1 * pu(9u) + b2 * pu(10u);\n\
         \x20 let offB = pu(11u) + b1 * pu(12u) + b2 * pu(13u);\n\
         \x20 let offC = pu(14u) + b1 * pu(15u) + b2 * pu(16u);\n\
         \x20 let offBias = pu(18u) + b1 * pu(19u) + b2 * pu(20u);\n\
         \x20 let col = wid.x * {warps}u + warp;\n\
         \x20 let col_ok = col < N;"
    );
    for m in 0..rows {
        let _ = writeln!(s, "  var acc{m}: f32 = 0.0;");
    }
    if vec {
        s.push_str(
            "  let k_units = K >> 2u;\n\
             \x20 let a_off = offA >> 2u; let a_ld = lda >> 2u;\n\
             \x20 let b_row = (offB + col * ldb) >> 2u;\n",
        );
    } else {
        s.push_str("  let k_units = K;\n  let b_row = offB + col * ldb;\n");
    }
    for m in 0..rows {
        if check_m {
            let _ = writeln!(s, "  let m_ok{m} = {m}u < M;");
        }
        if vec {
            let _ = writeln!(s, "  let a_row{m} = a_off + {m}u * a_ld;");
        } else {
            let _ = writeln!(s, "  let a_row{m} = offA + {m}u * lda;");
        }
    }
    s.push_str("  if (col_ok) {\n    for (var k = lane; k < k_units; k += 32u) {\n");
    if vec {
        let bv = if in_f16 { "vec4<f32>(MB[b_row + k])" } else { "MB[b_row + k]" };
        let _ = writeln!(s, "      let bv = {bv};");
        for m in 0..rows {
            let av =
                if in_f16 { format!("vec4<f32>(MA[a_row{m} + k])") } else { format!("MA[a_row{m} + k]") };
            if check_m {
                let _ = writeln!(s, "      if (m_ok{m}) {{ acc{m} += dot({av}, bv); }}");
            } else {
                let _ = writeln!(s, "      acc{m} += dot({av}, bv);");
            }
        }
    } else {
        let bv = if in_f16 { "f32(MB[b_row + k])" } else { "MB[b_row + k]" };
        let _ = writeln!(s, "      let bv = {bv};");
        for m in 0..rows {
            let av = if in_f16 { format!("f32(MA[a_row{m} + k])") } else { format!("MA[a_row{m} + k]") };
            if check_m {
                let _ = writeln!(s, "      if (m_ok{m}) {{ acc{m} = fma({av}, bv, acc{m}); }}");
            } else {
                let _ = writeln!(s, "      acc{m} = fma({av}, bv, acc{m});");
            }
        }
    }
    s.push_str("    }\n  }\n");

    s.push_str("  let alpha = pf(7u); let act_alpha = pf(17u);\n");

    let emit_epilogue = |s: &mut String, m: u32, sum_expr: &str, ind: &str| {
        let _ = writeln!(s, "{ind}var v = ({sum_expr}) * alpha;");
        if bias == 1 {
            let _ = writeln!(s, "{ind}v += f32(MBIAS[offBias + {m}u]);");
        } else if bias == 2 {
            let _ = writeln!(s, "{ind}v += bcol;");
        }
        let _ = writeln!(s, "{ind}v = unary1(ACT, v, act_alpha);");
        let _ = writeln!(s, "{ind}MC[offC + {m}u * ldc + col] = CT(v);");
    };

    if sg {
        for m in 0..rows {
            let _ = writeln!(s, "  let s{m} = subgroupAdd(acc{m});");
        }
        s.push_str("  if (lane == 0u && col_ok) {\n");
        if bias == 2 {
            s.push_str("    let bcol = f32(MBIAS[offBias + col]);\n");
        }
        for m in 0..rows {
            if check_m {
                let _ = writeln!(s, "    if (m_ok{m}) {{");
                emit_epilogue(&mut s, m, &format!("s{m}"), "      ");
                s.push_str("    }\n");
            } else {
                s.push_str("    {\n");
                emit_epilogue(&mut s, m, &format!("s{m}"), "      ");
                s.push_str("    }\n");
            }
        }
        s.push_str("  }\n");
    } else {
        if bias == 2 {
            s.push_str(
                "  var bcol: f32 = 0.0; if (lane == 0u && col_ok) { bcol = f32(MBIAS[offBias + col]); }\n",
            );
        }
        for m in 0..rows {
            let _ = writeln!(
                s,
                "  sh[lid] = acc{m}; workgroupBarrier();\n\
                 \x20 if (lane < 16u) {{ sh[lid] += sh[lid + 16u]; }} workgroupBarrier();\n\
                 \x20 if (lane < 8u)  {{ sh[lid] += sh[lid + 8u];  }} workgroupBarrier();\n\
                 \x20 if (lane < 4u)  {{ sh[lid] += sh[lid + 4u];  }} workgroupBarrier();\n\
                 \x20 if (lane < 2u)  {{ sh[lid] += sh[lid + 2u];  }} workgroupBarrier();"
            );
            let m_guard = if check_m { format!(" && m_ok{m}") } else { String::new() };
            let _ = writeln!(s, "  if (lane == 0u && col_ok{m_guard}) {{");
            emit_epilogue(&mut s, m, "sh[lid] + sh[lid + 1u]", "    ");
            s.push_str("  }\n");
            if m + 1 < rows {
                s.push_str("  workgroupBarrier();\n");
            }
        }
    }
    s.push_str("}\n");
    s
}

/// Returns `true` when `d` should use the thin-`M` warp-per-column GEMM kernel.
pub(crate) fn thin_eligible(ctx: &GpuContext, d: &GemmDesc, out: DType, will_use_coop: bool) -> bool {
    let max_m = if will_use_coop { MAX_THIN_M_COOP } else { MAX_THIN_M };
    if d.m == 0
        || d.m > max_m
        || d.n == 0
        || d.k < MIN_THIN_K
        || d.trans_a
        || !d.trans_b
        || d.batch.0 == 0
        || d.batch.1 == 0
    {
        return false;
    }
    let Some(batch) = d.batch.0.checked_mul(d.batch.1) else {
        return false;
    };
    if batch > MAX_GRID_DIM || d.n.div_ceil(WARPS as usize) > MAX_GRID_DIM {
        return false;
    }
    if out == DType::F16 && d.dtype != DType::F16 {
        return false;
    }
    if !use_subgroups(ctx) && ctx.caps().max_workgroup_storage < WARPS * LANE_STRIDE * 4 {
        return false;
    }
    // Guard against u32 index overflow in WGSL address arithmetic.
    let fits_u32 = |ext: Result<usize>| ext.is_ok_and(|e| e <= u32::MAX as usize);
    let bias_len = match d.bias {
        GemmBias::None => 0,
        GemmBias::Row => d.m,
        GemmBias::Col => d.n,
    };
    fits_u32(extent(&d.a, d.batch, d.m, d.k, d.lda))
        && fits_u32(extent(&d.b, d.batch, d.n, d.k, d.ldb))
        && fits_u32(extent(&d.c, d.batch, d.m, d.n, d.ldc))
        && (bias_len == 0 || fits_u32(extent(&d.bias_strides, d.batch, 1, bias_len, bias_len)))
}

/// Encodes a validated plain GEMM via [`GEMM_THIN`] when eligible. Returns `Ok(true)` if dispatched.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_encode_thin(
    ctx: &GpuContext,
    d: &GemmDesc,
    out: DType,
    a: &wgpu::Buffer,
    b: &wgpu::Buffer,
    bias: &wgpu::Buffer,
    c: &wgpu::Buffer,
    will_use_coop: bool,
) -> Result<bool> {
    if !thin_eligible(ctx, d, out, will_use_coop) {
        return Ok(false);
    }
    let rows = rows_bucket(d.m);
    let vec = d.k.is_multiple_of(4)
        && d.lda.is_multiple_of(4)
        && d.ldb.is_multiple_of(4)
        && d.a.aligned4()
        && d.b.aligned4();
    let in_f16 = d.dtype == DType::F16;
    let out_f16 = out == DType::F16;
    let spec = Spec::new()
        .u32("ROWS", rows)
        .u32("WARPS", WARPS)
        .bool("VEC", vec)
        .bool("CHECK_M", d.m < rows as usize)
        .u32("BIAS_KIND", bias_code(d.bias))
        .u32("ACT", d.act.code())
        .bool("IN_F16", in_f16)
        .bool("OUT_F16", out_f16)
        .f16(in_f16)
        .subgroups(use_subgroups(ctx));
    let k = ctx.kernel(&GEMM_THIN, spec)?;
    let batch = (d.batch.0 * d.batch.1) as u32;
    let grid = [d.n.div_ceil(WARPS as usize) as u32, 1, batch];
    ctx.dispatch(&k, &[a, b, bias, c], &gemm_params(d)?, grid)?;
    Ok(true)
}
