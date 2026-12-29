//! Split-K for plain (`CONV_MODE == 0`) GEMMs (both regular tiled `gemm` and tensor-core `coop_gemm`):
//! splits long-`K`, low-occupancy GEMMs into `S` `F32` partial slabs and sums them in [`GEMM_SPLIT_FINISH`]
//! (applying `alpha`, optional row/column bias, optional residual, and activation once in F32 registers).

use std::fmt::Write as _;

use super::shader::bias_col_vec4;
use super::{BatchStrides, GemmBias, GemmDesc, bias_code, gemm_params, grid_mn};
use crate::context::GpuContext;
use crate::error::Result;
use crate::kernels::{UNARY_FN, WGSL_MAIN_1D, emit_binds, prod};
use crate::pipeline::{Access, Kernel, KernelDef, Params, Spec, SpecVal};
use crate::{DType, UnaryOp};

const MAX_SPLITS: usize = 8;
const MAX_PARTIAL_ELEMS: usize = 16 << 20;
const TARGET_GROUPS: usize = 256;
const MIN_GROUPS: usize = 128;
const MIN_CHUNK_TILES_REGULAR: usize = 8;
const MIN_CHUNK_TILES_COOP: usize = 7;
const MIN_SPLIT_OUT_ELEMS: usize = 4_096;
const MAX_GRID_Z: usize = 65_535;

use Access::{Read as R, ReadWrite as RW};

pub(crate) static GEMM_SPLIT_FINISH: KernelDef =
    KernelDef::generated("gemm_split_finish", &[R, R, RW], gen_gemm_split_finish);
pub(crate) static GEMM_SPLIT_FINISH_RES: KernelDef =
    KernelDef::generated("gemm_split_finish_res", &[R, R, RW, R], gen_gemm_split_finish);

pub(crate) fn split_finish_fits(spec: &Spec, has_res: bool) -> bool {
    let opt_bools = ["VEC", "HAS_RESIDUAL", "OUT_F16"]
        .iter()
        .all(|k| matches!(spec.get(k), None | Some(SpecVal::Bool(_))));
    opt_bools
        && !spec.is_subgroups()
        && matches!(spec.get("S"), Some(SpecVal::U32(s)) if (2..=MAX_SPLITS as u32).contains(&s))
        && matches!(spec.get("BIAS_KIND"), None | Some(SpecVal::U32(0..=2)))
        && matches!(spec.get("ACT"), Some(SpecVal::U32(_)))
        && spec.get_bool("HAS_RESIDUAL") == has_res
        && spec.is_f16() == spec.get_bool("OUT_F16")
}

fn gen_gemm_split_finish(spec: &Spec) -> String {
    let splits = spec.get_u32("S", 2);
    let vec = spec.get_bool("VEC");
    let bias = spec.get_u32("BIAS_KIND", 0);
    let has_res = spec.get_bool("HAS_RESIDUAL");
    let out_f16 = spec.is_f16() && spec.get_bool("OUT_F16");
    let ct = if out_f16 { "f16" } else { "f32" };
    let (pt, yt, wide) =
        if vec { ("vec4<f32>", format!("vec4<{ct}>"), 4u32) } else { ("f32", ct.to_string(), 1u32) };
    let mut s = String::with_capacity(2048);
    s.push_str(UNARY_FN);
    let _ = writeln!(s, "alias CT = {ct};");
    s.push_str(&emit_binds(&[("PART", pt), ("BIAS", "CT")], &[("C", &yt)]));
    if has_res {
        let _ = writeln!(s, "@group(0) @binding(4) var<storage, read> RES: array<{yt}>;");
    }
    s.push_str(WGSL_MAIN_1D);
    s.push_str(
        "  let i = linear_id(wid, nwg, lid, 256u);\n\
         \x20 if (i >= pu(0u)) { return; }\n\
         \x20 let slab = pu(1u);\n\
         \x20 var v = PART[i];\n",
    );
    for k in 1..splits {
        let _ = writeln!(s, "  v += PART[i + {k}u * slab];");
    }
    s.push_str("  v *= pf(4u);\n");
    if bias != 0 {
        let _ = writeln!(
            s,
            "  let elem = i * {wide}u; let N = pu(2u); let mn = pu(3u);\n\
             \x20 let b_idx = elem / mn; let in_mat = elem - b_idx * mn;\n\
             \x20 let b_in = pu(5u); let b1 = b_idx / b_in; let b2 = b_idx % b_in;\n\
             \x20 let offBias = pu(6u) + b1 * pu(7u) + b2 * pu(8u);"
        );
        if bias == 1 {
            let _ = writeln!(s, "  let row = in_mat / N; v += {pt}(f32(BIAS[offBias + row]));");
        } else if vec {
            let _ = writeln!(s, "  let col = in_mat % N; v += {};", bias_col_vec4("BIAS", false));
        } else {
            s.push_str("  let col = in_mat % N; v += f32(BIAS[offBias + col]);\n");
        }
    }
    if has_res {
        let _ = writeln!(s, "  v += {pt}(RES[i]);");
    }
    if vec {
        let _ = writeln!(s, "  C[i] = vec4<CT>(unary4(ACT, v, pf(9u)));\n}}");
    } else {
        let _ = writeln!(s, "  C[i] = CT(unary1(ACT, v, pf(9u)));\n}}");
    }
    s
}

/// Returns `true` when `d.c` is tightly packed from offset 0 so split-K partial slabs can be reduced 1-D.
pub(crate) fn dense_output(d: &GemmDesc) -> bool {
    let mn = d.m.saturating_mul(d.n);
    d.c.offset == 0
        && d.ldc == d.n
        && (d.batch.1 <= 1 || d.c.inner == mn)
        && (d.batch.0 <= 1 || d.c.outer == d.batch.1.saturating_mul(mn))
}

/// Plans `(splits, chunk)` for a plain GEMM (`CONV_MODE == 0`). Returns `(1, d.k)` when split-K is skipped.
pub(crate) fn plan(d: &GemmDesc, (bm, bn, bk): (u32, u32, u32), is_coop: bool) -> (usize, usize) {
    if !dense_output(d) || d.m == 0 || d.n == 0 || d.k == 0 || d.batch.0 == 0 || d.batch.1 == 0 {
        return (1, d.k);
    }
    let Some(batch) = d.batch.0.checked_mul(d.batch.1) else {
        return (1, d.k);
    };
    let Some(total_elems) = batch.checked_mul(d.m).and_then(|v| v.checked_mul(d.n)) else {
        return (1, d.k);
    };
    if total_elems < MIN_SPLIT_OUT_ELEMS || total_elems > u32::MAX as usize {
        return (1, d.k);
    }
    let tiles = d.m.div_ceil(bm as usize).saturating_mul(d.n.div_ceil(bn as usize));
    let groups = tiles.saturating_mul(batch);
    if groups >= MIN_GROUPS {
        return (1, d.k);
    }
    let bk_u = bk as usize;
    let k_tiles = d.k.div_ceil(bk_u);
    let min_chunk = if is_coop { MIN_CHUNK_TILES_COOP } else { MIN_CHUNK_TILES_REGULAR };
    let cap =
        MAX_SPLITS.min(k_tiles).min(MAX_PARTIAL_ELEMS / total_elems.max(1)).min(MAX_GRID_Z / batch.max(1));
    let splits = TARGET_GROUPS.div_ceil(groups.max(1)).min(k_tiles / min_chunk).min(cap).max(1);
    if splits <= 1 {
        return (1, d.k);
    }
    let chunk = k_tiles.div_ceil(splits) * bk_u;
    let actual_splits = d.k.div_ceil(chunk);
    if actual_splits <= 1 || actual_splits.checked_mul(total_elems).is_none_or(|e| e > u32::MAX as usize) {
        return (1, d.k);
    }
    (actual_splits, chunk)
}

/// Runs a plain GEMM split across `splits` `K`-chunks and reduces the `F32` slabs into `c`.
/// Returns `Ok(false)` only if `build_partial` declines (e.g. coop pipeline fallback).
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_gemm_split(
    ctx: &GpuContext,
    d: &GemmDesc,
    out: DType,
    (bm, bn, _bk): (u32, u32, u32),
    (splits, chunk): (usize, usize),
    (a, b, bias, res, c): (&wgpu::Buffer, &wgpu::Buffer, &wgpu::Buffer, Option<&wgpu::Buffer>, &wgpu::Buffer),
    build_partial: impl FnOnce(&GemmDesc) -> Result<Option<std::sync::Arc<Kernel>>>,
) -> Result<bool> {
    let batch = prod(&[d.batch.0, d.batch.1])?;
    let mn = prod(&[d.m, d.n])?;
    let total_elems = prod(&[batch, mn])?;
    let mut pg = d.clone();
    pg.c = BatchStrides { offset: 0, outer: d.batch.1 * mn, inner: mn };
    pg.ldc = d.n;
    pg.alpha = 1.0;
    pg.bias = GemmBias::None;
    pg.act = UnaryOp::Identity;

    let Some(kernel) = build_partial(&pg)? else {
        return Ok(false);
    };
    let part = ctx.alloc(DType::F32.bytes(prod(&[splits, total_elems])?))?;
    let p = gemm_params(&pg)?.at(28).uz(splits)?.uz(chunk)?.uz(total_elems)?;
    let grid = grid_mn(pg.m, pg.n, bm, bn, batch * splits, MAX_GRID_Z)?;
    ctx.dispatch(&kernel, &[a, b, ctx.dummy(), part.raw()], &p, grid)?;

    let vec = d.n.is_multiple_of(4);
    let units = if vec { total_elems / 4 } else { total_elems };
    let mut fspec = Spec::new()
        .u32("S", splits as u32)
        .bool("VEC", vec)
        .u32("BIAS_KIND", bias_code(d.bias))
        .u32("ACT", d.act.code())
        .bool("OUT_F16", out == DType::F16)
        .f16(out == DType::F16);
    let fp = Params::new()
        .uz(units)?
        .uz(units)?
        .uz(d.n)?
        .uz(mn)?
        .f(d.alpha)
        .uz(d.batch.1)?
        .uz(d.bias_strides.offset)?
        .uz(d.bias_strides.outer)?
        .uz(d.bias_strides.inner)?
        .f(d.act.alpha());
    let fgrid = ctx.grid_1d(units as u64, 256)?;
    if let Some(res_buf) = res {
        fspec = fspec.bool("HAS_RESIDUAL", true);
        let fk = ctx.kernel(&GEMM_SPLIT_FINISH_RES, fspec)?;
        ctx.dispatch(&fk, &[part.raw(), bias, c, res_buf], &fp, fgrid)?;
    } else {
        let fk = ctx.kernel(&GEMM_SPLIT_FINISH, fspec)?;
        ctx.dispatch(&fk, &[part.raw(), bias, c], &fp, fgrid)?;
    }
    Ok(true)
}
