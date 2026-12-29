//! Differentiable backward GPU kernels for fused `Gated-Residual Add (+ optional delta_bias)`
//! (`gated_res_bwd_dd`, `gated_res_bwd`, `split_col_sum_finish`) and mixed-dtype affine LayerNorm
//! backward over interleaved `(mean, rstd)` stats (`norm_res_bwd_dx`, `norm_res_bwd_dwb`).
//!
//! - `gated_res_bwd`: fused single-pass coalesced `(32, 8)` split-K backward reading `G` once to
//!   compute `d_delta = cast(g * gate)` alongside deterministic `F32` `d_bias = sum(g * gate)` and
//!   `d_gate = sum(g * (delta + bias))` (7 storage buffers, WebGPU baseline compatible, zero atomics).
//! - `gated_res_bwd_dd`: lightweight 1-D `vec4` fallback when only `d_delta` is needed (3 buffers).
//! - `norm_res_bwd_dx`: mixed-dtype (`X_F16`, `G_F16`, `W_F16`) LayerNorm `dx` kernel over interleaved
//!   `STATS [outer, 2]`, using zero-barrier 2-row 64-thread `WARP_ROW` execution for `units <= 128`
//!   (`d <= 512` with `VEC4`) and falling back to 256-thread cached/streaming/portable execution.
//! - `norm_res_bwd_dwb`: mixed-dtype coalesced `(32, 8)` split-K column reduction for `F32` `dweight`
//!   and `dbias`, finishing multi-split pairs in 1 dispatch via `split_col_sum_finish`.

use super::residual::{check_no_rw_alias, check_warp_row_grid, vec4_io};
use super::shader::{LANE_HELPERS, REDUCE_EXTRA_PORTABLE, REDUCE_EXTRA_SG, param_f32_prelude};
use super::{DWB_MIN_CHUNK, DWB_SPLIT_MIN_OUTER, NORM_ROW_CACHE_MAX, NORM_WARP_CACHE_MAX};
use crate::DType;
use crate::context::GpuContext;
use crate::error::{GpuError, Result};
use crate::kernels::gemm::check_dtype;
use crate::kernels::{
    WGSL_LANE_SUM, WGSL_MAIN_1D, check_storage_buf, check_storage_slots, check_u32_span, emit_binds, prod,
    push_uz, spec_opt_flags, split_k_plan, strided, use_subgroups, wg_entry, wg256_entry,
    wg256_reduce_sum_fn, wgsl_sh_decls, wgsl_sum8_col,
};
use crate::pipeline::{Access, KernelDef, Params, Spec};

use Access::{Read as R, ReadWrite as RW};

static GATED_RES_BWD_DD: KernelDef =
    KernelDef::generated("gated_res_bwd_dd", &[R, R, RW], gen_gated_res_bwd_dd);
static GATED_RES_BWD: KernelDef =
    KernelDef::generated("gated_res_bwd", &[R, R, R, R, RW, RW, RW], gen_gated_res_bwd);
static SPLIT_COL_SUM_FINISH: KernelDef =
    KernelDef::generated("split_col_sum_finish", &[R, R, RW, RW], gen_split_col_sum_finish);
static NORM_RES_BWD_DX: KernelDef =
    KernelDef::generated("norm_res_bwd_dx", &[R, R, R, R, RW], gen_norm_res_bwd_dx);
static NORM_RES_BWD_DWB: KernelDef =
    KernelDef::generated("norm_res_bwd_dwb", &[R, R, R, RW, RW], gen_norm_res_bwd_dwb);

/// Residual-backward kernel definitions registered into `layer_norm::DEFS`.
pub(super) static RESIDUAL_BWD_DEFS: &[&KernelDef] =
    &[&GATED_RES_BWD_DD, &GATED_RES_BWD, &SPLIT_COL_SUM_FINISH, &NORM_RES_BWD_DX, &NORM_RES_BWD_DWB];

fn gen_gated_res_bwd_dd(s: &Spec) -> String {
    let vec = s.get_bool("VEC4");
    let f16 = s.is_f16();
    let io_pre = [
        vec4_io("EG", "VG_IN", None, f16 && s.get_bool("G_F16"), vec),
        vec4_io("EGT", "VGT", None, f16 && s.get_bool("GATE_F16"), vec),
        vec4_io("EDD", "VDD", Some("DDOUT"), f16 && s.get_bool("DD_F16"), vec),
    ]
    .concat();
    let binds = emit_binds(&[("G", "EG"), ("GATE", "EGT")], &[("D_DELTA", "EDD")]);
    format!(
        "{io_pre}{binds}{WGSL_MAIN_1D}\
         \x20 let gid = linear_id(wid, nwg, lid, 256u);\n\
         \x20 if (gid >= pu(0u)) {{ return; }}\n\
         \x20 let units = pu(1u); let u = gid % units;\n\
         \x20 var v = VG_IN(G[gid]);\n\
         \x20 if (HAS_GATE) {{ v *= VGT(GATE[u]); }}\n\
         \x20 D_DELTA[gid] = DDOUT(v);\n\
         }}\n"
    )
}

fn gen_gated_res_bwd(s: &Spec) -> String {
    let vec = s.get_bool("VEC4");
    let f16 = s.is_f16();
    let need_dd = s.get_bool("NEED_DD");
    let need_db = s.get_bool("NEED_DB");
    let need_gate = s.get_bool("NEED_GATE");
    let io_pre = [
        vec4_io("EG", "VG_IN", None, f16 && s.get_bool("G_F16"), vec),
        vec4_io("ED", "VD", None, f16 && s.get_bool("D_F16"), vec),
        vec4_io("EDB", "VDB", None, f16 && s.get_bool("DB_F16"), vec),
        vec4_io("EGT", "VGT", None, f16 && s.get_bool("GATE_F16"), vec),
        vec4_io("EDD", "VDD", Some("DDOUT"), f16 && s.get_bool("DD_F16"), vec),
        param_f32_prelude(vec).to_string(),
    ]
    .concat();
    let binds = emit_binds(
        &[("G", "EG"), ("DELTA", "ED"), ("DB", "EDB"), ("GATE", "EGT")],
        &[("D_DELTA", "EDD"), ("OUT_DB", "PF"), ("OUT_GATE", "PF")],
    );
    let mut sh = String::new();
    if need_db {
        sh.push_str("var<workgroup> sh_db: array<vec4<f32>, 256>;\n");
    }
    if need_gate {
        sh.push_str("var<workgroup> sh_gt: array<vec4<f32>, 256>;\n");
    }
    let dd_stmt = if need_dd { "      D_DELTA[idx] = DDOUT(gs);\n" } else { "" };
    let db_stmt = if need_db { "      a_db += gs;\n" } else { "" };
    let gt_stmt = if need_gate {
        "      var d = VD(DELTA[idx]); if (HAS_DB) { d += db_v; } a_gt += gv * d;\n"
    } else {
        ""
    };
    let sh_wr = format!(
        "{}{}",
        if need_db { "  sh_db[slot] = a_db;\n" } else { "" },
        if need_gate { "  sh_gt[slot] = a_gt;\n" } else { "" },
    );
    let out_wr = format!(
        "{}{}",
        if need_db {
            format!("    OUT_DB[out_i] = PFOUT({});\n", wgsl_sum8_col("sh_db"))
        } else {
            String::new()
        },
        if need_gate {
            format!("    OUT_GATE[out_i] = PFOUT({});\n", wgsl_sum8_col("sh_gt"))
        } else {
            String::new()
        },
    );
    format!(
        "{io_pre}{binds}{sh}\
         @compute @workgroup_size(32, 8)\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,\n\
         \x20       @builtin(local_invocation_id) lid: vec3<u32>) {{\n\
         \x20 let g = wid.y * nwg.x + wid.x;\n\
         \x20 let outer = pu(0u); let units = pu(1u); let col_groups = pu(2u);\n\
         \x20 let splits = pu(3u); let chunk = pu(4u);\n\
         \x20 let sidx = g / col_groups; let col = (g % col_groups) * 32u + lid.x;\n\
         \x20 let valid = sidx < splits && col < units;\n\
         \x20 var a_db = vec4<f32>(0.0); var a_gt = vec4<f32>(0.0);\n\
         \x20 if (valid) {{\n\
         \x20   var gt_v = vec4<f32>(1.0); if (HAS_GATE) {{ gt_v = VGT(GATE[col]); }}\n\
         \x20   var db_v = vec4<f32>(0.0); if (HAS_DB) {{ db_v = VDB(DB[col]); }}\n\
         \x20   let start = sidx * chunk; let end = min(start + chunk, outer);\n\
         \x20   for (var o = start + lid.y; o < end; o += 8u) {{\n\
         \x20     let idx = o * units + col;\n\
         \x20     let gv = VG_IN(G[idx]);\n\
         \x20     let gs = select(gv, gv * gt_v, HAS_GATE);\n\
         {dd_stmt}{db_stmt}{gt_stmt}\
         \x20   }}\n\
         \x20 }}\n\
         \x20 let slot = lid.y * 32u + lid.x;\n\
         {sh_wr}\
         \x20 workgroupBarrier();\n\
         \x20 if (lid.y == 0u && valid) {{\n\
         \x20   let out_i = sidx * units + col;\n\
         {out_wr}\
         \x20 }}\n\
         }}\n"
    )
}

fn gen_split_col_sum_finish(s: &Spec) -> String {
    let vec = s.get_bool("VEC4");
    let pf = param_f32_prelude(vec);
    let binds = emit_binds(&[("PA", "PF"), ("PB", "PF")], &[("OA", "PF"), ("OB", "PF")]);
    format!(
        "{pf}{binds}{WGSL_MAIN_1D}\
         \x20 let col = linear_id(wid, nwg, lid, 256u);\n\
         \x20 let units = pu(0u); let splits = pu(1u);\n\
         \x20 if (col >= units) {{ return; }}\n\
         \x20 var sa = vec4<f32>(0.0); var sb = vec4<f32>(0.0);\n\
         \x20 let do_a = (MODE & 1u) != 0u; let do_b = (MODE & 2u) != 0u;\n\
         \x20 for (var sp = 0u; sp < splits; sp += 1u) {{\n\
         \x20   let p = sp * units + col;\n\
         \x20   if (do_a) {{ sa += PF4(PA[p]); }}\n\
         \x20   if (do_b) {{ sb += PF4(PB[p]); }}\n\
         \x20 }}\n\
         \x20 if (do_a) {{ OA[col] = PFOUT(sa); }}\n\
         \x20 if (do_b) {{ OB[col] = PFOUT(sb); }}\n\
         }}\n"
    )
}

fn gen_norm_res_bwd_dx(s: &Spec) -> String {
    let vec = s.get_bool("VEC4");
    let f16 = s.is_f16();
    let warp = s.get_bool("WARP_ROW");
    let sg = s.is_subgroups();
    let vec_const = if vec { "const VEC: bool = true;\n" } else { "const VEC: bool = false;\n" };
    let io_pre = [
        vec4_io("EX", "VX", Some("XOUT"), f16 && s.get_bool("X_F16"), vec),
        vec4_io("EG", "VG_IN", None, f16 && s.get_bool("G_F16"), vec),
        vec4_io("EW", "VW", None, f16 && s.get_bool("W_F16"), vec),
    ]
    .concat();
    let binds = emit_binds(&[("X", "EX"), ("G", "EG"), ("W", "EW"), ("STATS", "f32")], &[("DX", "EX")]);
    if warp {
        format!(
            "{vec_const}{io_pre}const RMS: bool = false;\n{WGSL_LANE_SUM}{LANE_HELPERS}{binds}\
             fn norm_warp_bwd_dx_run(wid: vec3<u32>, nwg: vec3<u32>, lid: u32, sgid: u32, lane: u32) {{\n\
             \x20 let sg = min(sgid, 1u);\n\
             \x20 let row = (wid.y * nwg.x + wid.x) * 2u + sg;\n\
             \x20 let rows = pu(0u); let units = pu(1u); let inv_m = pf(2u);\n\
             \x20 let valid = row < rows; let base = row * units;\n\
             \x20 var mean = 0.0; var rstd = 0.0;\n\
             \x20 if (valid) {{ mean = STATS[row * 2u]; rstd = STATS[row * 2u + 1u]; }}\n\
             \x20 let u0 = lane; let u1 = lane + 32u; let u2 = lane + 64u; let u3 = lane + 96u;\n\
             \x20 var xh0 = vec4<f32>(0.0); var xh1 = vec4<f32>(0.0); var xh2 = vec4<f32>(0.0); var xh3 = vec4<f32>(0.0);\n\
             \x20 var gw0 = vec4<f32>(0.0); var gw1 = vec4<f32>(0.0); var gw2 = vec4<f32>(0.0); var gw3 = vec4<f32>(0.0);\n\
             \x20 var s1 = 0.0; var s2 = 0.0; var s3 = 0.0;\n\
             \x20 if (valid) {{\n\
             \x20   if (u0 < units) {{\n\
             \x20     xh0 = norm_xh(VX(X[base + u0]), mean, rstd);\n\
             \x20     gw0 = VG_IN(G[base + u0]); if (HAS_W) {{ gw0 *= VW(W[u0]); }}\n\
             \x20     s1 += lane_sum(gw0); s2 += lane_sum(gw0 * xh0); s3 += lane_sum(xh0);\n\
             \x20   }}\n\
             \x20   if (u1 < units) {{\n\
             \x20     xh1 = norm_xh(VX(X[base + u1]), mean, rstd);\n\
             \x20     gw1 = VG_IN(G[base + u1]); if (HAS_W) {{ gw1 *= VW(W[u1]); }}\n\
             \x20     s1 += lane_sum(gw1); s2 += lane_sum(gw1 * xh1); s3 += lane_sum(xh1);\n\
             \x20   }}\n\
             \x20   if (u2 < units) {{\n\
             \x20     xh2 = norm_xh(VX(X[base + u2]), mean, rstd);\n\
             \x20     gw2 = VG_IN(G[base + u2]); if (HAS_W) {{ gw2 *= VW(W[u2]); }}\n\
             \x20     s1 += lane_sum(gw2); s2 += lane_sum(gw2 * xh2); s3 += lane_sum(xh2);\n\
             \x20   }}\n\
             \x20   if (u3 < units) {{\n\
             \x20     xh3 = norm_xh(VX(X[base + u3]), mean, rstd);\n\
             \x20     gw3 = VG_IN(G[base + u3]); if (HAS_W) {{ gw3 *= VW(W[u3]); }}\n\
             \x20     s1 += lane_sum(gw3); s2 += lane_sum(gw3 * xh3); s3 += lane_sum(xh3);\n\
             \x20   }}\n\
             \x20 }}\n\
             \x20 let sum1 = subgroupAdd(s1); let sum2 = subgroupAdd(s2); let sum3 = subgroupAdd(s3);\n\
             \x20 let c2_d = sum2 * inv_m; let c1_adj = sum1 * inv_m - (sum3 * inv_m) * c2_d;\n\
             \x20 if (!valid) {{ return; }}\n\
             \x20 if (u0 < units) {{ DX[base + u0] = XOUT(rstd * (gw0 - (vec4<f32>(c1_adj) + xh0 * c2_d))); }}\n\
             \x20 if (u1 < units) {{ DX[base + u1] = XOUT(rstd * (gw1 - (vec4<f32>(c1_adj) + xh1 * c2_d))); }}\n\
             \x20 if (u2 < units) {{ DX[base + u2] = XOUT(rstd * (gw2 - (vec4<f32>(c1_adj) + xh2 * c2_d))); }}\n\
             \x20 if (u3 < units) {{ DX[base + u3] = XOUT(rstd * (gw3 - (vec4<f32>(c1_adj) + xh3 * c2_d))); }}\n\
             }}\n{}",
            wg_entry(64, "norm_warp_bwd_dx_run", true),
        )
    } else {
        let n = if sg { 8 } else { 256 };
        let extra = if sg { REDUCE_EXTRA_SG } else { REDUCE_EXTRA_PORTABLE };
        format!(
            "{vec_const}{io_pre}const RMS: bool = false;\nconst CACHE_ROW: bool = {};\n\
             {WGSL_LANE_SUM}{LANE_HELPERS}{}var<workgroup> sh_u: vec2<f32>;\n{}{extra}{binds}\
             fn norm_res_bwd_dx_run(wid: vec3<u32>, nwg: vec3<u32>, lid: u32, sgid: u32, lane: u32) {{\n\
             \x20 let row = wid.y * nwg.x + wid.x;\n\
             \x20 let rows = pu(0u); let units = pu(1u); let inv_m = pf(2u);\n\
             \x20 let valid = row < rows; let base = row * units;\n\
             \x20 var mean = 0.0; var rstd = 0.0;\n\
             \x20 if (valid) {{ mean = STATS[row * 2u]; rstd = STATS[row * 2u + 1u]; }}\n\
             \x20 let u0 = lid; let u1 = lid + 256u; let u2 = lid + 512u; let u3 = lid + 768u;\n\
             \x20 var xh0 = vec4<f32>(0.0); var xh1 = vec4<f32>(0.0); var xh2 = vec4<f32>(0.0); var xh3 = vec4<f32>(0.0);\n\
             \x20 var gw0 = vec4<f32>(0.0); var gw1 = vec4<f32>(0.0); var gw2 = vec4<f32>(0.0); var gw3 = vec4<f32>(0.0);\n\
             \x20 var s1 = 0.0; var s2 = 0.0; var s3 = 0.0;\n\
             \x20 if (CACHE_ROW && valid) {{\n\
             \x20   if (u0 < units) {{\n\
             \x20     xh0 = norm_xh(VX(X[base + u0]), mean, rstd);\n\
             \x20     gw0 = VG_IN(G[base + u0]); if (HAS_W) {{ gw0 *= VW(W[u0]); }}\n\
             \x20     s1 += lane_sum(gw0); s2 += lane_sum(gw0 * xh0); s3 += lane_sum(xh0);\n\
             \x20   }}\n\
             \x20   if (u1 < units) {{\n\
             \x20     xh1 = norm_xh(VX(X[base + u1]), mean, rstd);\n\
             \x20     gw1 = VG_IN(G[base + u1]); if (HAS_W) {{ gw1 *= VW(W[u1]); }}\n\
             \x20     s1 += lane_sum(gw1); s2 += lane_sum(gw1 * xh1); s3 += lane_sum(xh1);\n\
             \x20   }}\n\
             \x20   if (u2 < units) {{\n\
             \x20     xh2 = norm_xh(VX(X[base + u2]), mean, rstd);\n\
             \x20     gw2 = VG_IN(G[base + u2]); if (HAS_W) {{ gw2 *= VW(W[u2]); }}\n\
             \x20     s1 += lane_sum(gw2); s2 += lane_sum(gw2 * xh2); s3 += lane_sum(xh2);\n\
             \x20   }}\n\
             \x20   if (u3 < units) {{\n\
             \x20     xh3 = norm_xh(VX(X[base + u3]), mean, rstd);\n\
             \x20     gw3 = VG_IN(G[base + u3]); if (HAS_W) {{ gw3 *= VW(W[u3]); }}\n\
             \x20     s1 += lane_sum(gw3); s2 += lane_sum(gw3 * xh3); s3 += lane_sum(xh3);\n\
             \x20   }}\n\
             \x20 }} else if (!CACHE_ROW && valid) {{\n\
             \x20   for (var i = lid; i < units; i += 256u) {{\n\
             \x20     let xh = norm_xh(VX(X[base + i]), mean, rstd);\n\
             \x20     var gw = VG_IN(G[base + i]); if (HAS_W) {{ gw *= VW(W[i]); }}\n\
             \x20     s1 += lane_sum(gw); s2 += lane_sum(gw * xh); s3 += lane_sum(xh);\n\
             \x20   }}\n\
             \x20 }}\n\
             \x20 let sums = reduce_sum3(lid, sgid, lane, s1, s2, s3);\n\
             \x20 let c2_d = sums.y * inv_m; let c1_adj = sums.x * inv_m - (sums.z * inv_m) * c2_d;\n\
             \x20 if (!valid) {{ return; }}\n\
             \x20 if (CACHE_ROW) {{\n\
             \x20   if (u0 < units) {{ DX[base + u0] = XOUT(rstd * (gw0 - (vec4<f32>(c1_adj) + xh0 * c2_d))); }}\n\
             \x20   if (u1 < units) {{ DX[base + u1] = XOUT(rstd * (gw1 - (vec4<f32>(c1_adj) + xh1 * c2_d))); }}\n\
             \x20   if (u2 < units) {{ DX[base + u2] = XOUT(rstd * (gw2 - (vec4<f32>(c1_adj) + xh2 * c2_d))); }}\n\
             \x20   if (u3 < units) {{ DX[base + u3] = XOUT(rstd * (gw3 - (vec4<f32>(c1_adj) + xh3 * c2_d))); }}\n\
             \x20 }} else {{\n\
             \x20   for (var i = lid; i < units; i += 256u) {{\n\
             \x20     let xh = norm_xh(VX(X[base + i]), mean, rstd);\n\
             \x20     var gw = VG_IN(G[base + i]); if (HAS_W) {{ gw *= VW(W[i]); }}\n\
             \x20     DX[base + i] = XOUT(rstd * (gw - (vec4<f32>(c1_adj) + xh * c2_d)));\n\
             \x20   }}\n\
             \x20 }}\n\
             }}\n{}",
            s.get_bool("CACHE"),
            wgsl_sh_decls(&["sh_a", "sh_b", "sh_c"], "f32", n),
            wg256_reduce_sum_fn("reduce_sum1", "sh_a", sg, true),
            wg256_entry("norm_res_bwd_dx_run", sg),
        )
    }
}

fn gen_norm_res_bwd_dwb(s: &Spec) -> String {
    let vec = s.get_bool("VEC4");
    let f16 = s.is_f16();
    let mode = s.get_u32("MODE", 3);
    let do_w = (mode & 1) != 0;
    let do_b = (mode & 2) != 0;
    let vec_const = if vec { "const VEC: bool = true;\n" } else { "const VEC: bool = false;\n" };
    let io_pre = [
        vec4_io("EX", "VX", None, f16 && s.get_bool("X_F16"), vec),
        vec4_io("EG", "VG_IN", None, f16 && s.get_bool("G_F16"), vec),
        param_f32_prelude(vec).to_string(),
    ]
    .concat();
    let binds =
        emit_binds(&[("X", "EX"), ("G", "EG"), ("STATS", "f32")], &[("OUT_W", "PF"), ("OUT_B", "PF")]);
    let mut sh = String::new();
    if do_w {
        sh.push_str("var<workgroup> sh_w: array<vec4<f32>, 256>;\n");
    }
    if do_b {
        sh.push_str("var<workgroup> sh_b: array<vec4<f32>, 256>;\n");
    }
    let w_step =
        if do_w { "      aw += gv * norm_xh(VX(X[idx]), STATS[o * 2u], STATS[o * 2u + 1u]);\n" } else { "" };
    let b_step = if do_b { "      ab += gv;\n" } else { "" };
    let sh_wr = format!(
        "{}{}",
        if do_w { "  sh_w[slot] = aw;\n" } else { "" },
        if do_b { "  sh_b[slot] = ab;\n" } else { "" },
    );
    let out_wr = format!(
        "{}{}",
        if do_w { format!("    OUT_W[out_i] = PFOUT({});\n", wgsl_sum8_col("sh_w")) } else { String::new() },
        if do_b { format!("    OUT_B[out_i] = PFOUT({});\n", wgsl_sum8_col("sh_b")) } else { String::new() },
    );
    format!(
        "{vec_const}{io_pre}const RMS: bool = false;\n{WGSL_LANE_SUM}{LANE_HELPERS}{binds}{sh}\
         @compute @workgroup_size(32, 8)\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,\n\
         \x20       @builtin(local_invocation_id) lid: vec3<u32>) {{\n\
         \x20 let g = wid.y * nwg.x + wid.x;\n\
         \x20 let outer = pu(0u); let units = pu(1u); let col_groups = pu(2u);\n\
         \x20 let splits = pu(3u); let chunk = pu(4u);\n\
         \x20 let sidx = g / col_groups; let col = (g % col_groups) * 32u + lid.x;\n\
         \x20 let valid = sidx < splits && col < units;\n\
         \x20 var aw = vec4<f32>(0.0); var ab = vec4<f32>(0.0);\n\
         \x20 if (valid) {{\n\
         \x20   let start = sidx * chunk; let end = min(start + chunk, outer);\n\
         \x20   for (var o = start + lid.y; o < end; o += 8u) {{\n\
         \x20     let idx = o * units + col;\n\
         \x20     let gv = VG_IN(G[idx]);\n\
         {w_step}{b_step}\
         \x20   }}\n\
         \x20 }}\n\
         \x20 let slot = lid.y * 32u + lid.x;\n\
         {sh_wr}\
         \x20 workgroupBarrier();\n\
         \x20 if (lid.y == 0u && valid) {{\n\
         \x20   let out_i = sidx * units + col;\n\
         {out_wr}\
         \x20 }}\n\
         }}\n"
    )
}

fn dispatch_split_col_finish(
    ctx: &GpuContext,
    parts: (Option<&wgpu::Buffer>, Option<&wgpu::Buffer>),
    outs: (Option<&wgpu::Buffer>, Option<&wgpu::Buffer>),
    units: usize,
    splits: usize,
    vec4: bool,
) -> Result<()> {
    let (part_a, part_b) = parts;
    let (out_a, out_b) = outs;
    let mode = u32::from(out_a.is_some()) | (u32::from(out_b.is_some()) << 1);
    debug_assert!(mode != 0);
    let dummy = ctx.dummy();
    let sc0 = out_a.is_none().then(|| ctx.alloc(16)).transpose()?;
    let sc1 = out_b.is_none().then(|| ctx.alloc(16)).transpose()?;
    let oa = out_a.unwrap_or_else(|| sc0.as_ref().unwrap().raw());
    let ob = out_b.unwrap_or_else(|| sc1.as_ref().unwrap().raw());
    let k = ctx.kernel(&SPLIT_COL_SUM_FINISH, Spec::new().u32("MODE", mode).bool("VEC4", vec4))?;
    let p = push_uz(Params::new(), &[units, splits])?;
    ctx.dispatch(
        &k,
        &[part_a.unwrap_or(dummy), part_b.unwrap_or(dummy), oa, ob],
        &p,
        ctx.grid_1d(units as u64, 256)?,
    )
}

/// Configuration for [`gated_residual_add_backward`].
#[derive(Clone, Copy, Debug)]
pub struct GatedResBwdConfig {
    /// Total token rows `outer = B * S`.
    pub outer: usize,
    /// Feature width `D` (`D > 0` when any parameter gradient is requested).
    pub d: usize,
    /// Upstream gradient `g` dtype (`F32` or `F16`).
    pub g_dtype: DType,
    /// Saved `delta` dtype (`F32` or `F16`, also `d_delta` output dtype).
    pub delta_dtype: DType,
}

/// Fused backward for token-layout `y = x + gate * (delta + delta_bias)` with 1-D `[D]` `delta_bias`
/// and `gate`.
///
/// Computes optional `d_delta` (in `cfg.delta_dtype`), `d_db` (in `F32`), and `d_gate` (in `F32`) in
/// 1 read of `g` (1 dispatch when `splits == 1`, or 1 fused split-K pass + 1 tiny `split_col_sum_finish`
/// dispatch when `splits > 1`). Zero float atomics; 100% deterministic.
#[allow(clippy::too_many_arguments)]
pub fn gated_residual_add_backward(
    ctx: &GpuContext,
    g: &wgpu::Buffer,
    delta: Option<&wgpu::Buffer>,
    delta_bias: Option<(&wgpu::Buffer, DType)>,
    gate: Option<(&wgpu::Buffer, DType)>,
    d_delta: Option<&wgpu::Buffer>,
    d_db: Option<&wgpu::Buffer>,
    d_gate: Option<&wgpu::Buffer>,
    cfg: GatedResBwdConfig,
) -> Result<()> {
    const OP: &str = "gated_res_bwd";
    let (need_dd, need_db, need_gate) = (d_delta.is_some(), d_db.is_some(), d_gate.is_some());
    if !need_dd && !need_db && !need_gate {
        return Ok(());
    }
    check_dtype(ctx, cfg.g_dtype, OP)?;
    check_dtype(ctx, cfg.delta_dtype, OP)?;
    if let Some((_, dt)) = delta_bias {
        check_dtype(ctx, dt, OP)?;
    }
    if let Some((_, dt)) = gate {
        check_dtype(ctx, dt, OP)?;
    }
    let total = prod(&[cfg.outer, cfg.d])?;
    if need_gate && total > 0 && delta.is_none() {
        return Err(GpuError::Shape(format!("{OP}: d_gate requires saved delta")));
    }
    let use_gate = gate.is_some() && (need_dd || need_db);
    let use_db = delta_bias.is_some() && need_gate;
    check_storage_buf(g, total, cfg.g_dtype, OP)?;
    if let Some(dl) = delta {
        check_storage_buf(dl, total, cfg.delta_dtype, OP)?;
    }
    if let Some((db, dt)) = delta_bias {
        check_storage_buf(db, cfg.d, dt, OP)?;
    }
    if let Some((gt, dt)) = gate {
        check_storage_buf(gt, cfg.d, dt, OP)?;
    }
    if let Some(dd) = d_delta {
        check_storage_buf(dd, total, cfg.delta_dtype, OP)?;
    }
    for out in [d_db, d_gate].into_iter().flatten() {
        check_storage_buf(out, cfg.d, DType::F32, OP)?;
    }
    let dummy = ctx.dummy();
    let reads = [
        g,
        delta.filter(|_| need_gate).unwrap_or(dummy),
        delta_bias.filter(|_| use_db).map_or(dummy, |(b, _)| b),
        gate.filter(|_| use_gate).map_or(dummy, |(b, _)| b),
    ];
    let mut writes = Vec::with_capacity(3);
    for w in [d_delta, d_db, d_gate].into_iter().flatten() {
        writes.push(w);
    }
    check_no_rw_alias(&reads, &writes, OP)?;
    if total == 0 {
        if cfg.d > 0 {
            for out in [d_db, d_gate].into_iter().flatten() {
                strided::fill_words(ctx, out, cfg.d, 0, 0)?;
            }
        }
        return Ok(());
    }
    let vec4 = cfg.d.is_multiple_of(4);
    let div = if vec4 { 4 } else { 1 };
    let units = cfg.d / div;
    let total_units = prod(&[cfg.outer, units])?;
    check_u32_span(total_units, OP)?;

    if !need_db && !need_gate {
        check_storage_slots(ctx, 3, OP)?;
        let f16_flags = [
            ("G_F16", cfg.g_dtype == DType::F16),
            ("GATE_F16", gate.is_some_and(|(_, dt)| dt == DType::F16)),
            ("DD_F16", cfg.delta_dtype == DType::F16),
        ];
        let any_f16 = f16_flags.iter().any(|&(_, on)| on);
        let spec = spec_opt_flags(
            Spec::new().bool("HAS_GATE", gate.is_some()).bool("VEC4", vec4).f16(any_f16),
            &f16_flags,
        );
        let k = ctx.kernel(&GATED_RES_BWD_DD, spec)?;
        let p = push_uz(Params::new(), &[total_units, units])?;
        return ctx.dispatch(
            &k,
            &[g, gate.map_or(dummy, |(b, _)| b), d_delta.unwrap()],
            &p,
            ctx.grid_1d(total_units as u64, 256)?,
        );
    }

    check_storage_slots(ctx, 7, OP)?;
    let col_groups = units.div_ceil(32);
    let (splits, chunk) = split_k_plan(col_groups, cfg.outer, DWB_SPLIT_MIN_OUTER, DWB_MIN_CHUNK, usize::MAX);
    let groups = prod(&[splits, col_groups])?;
    check_u32_span(groups, OP)?;
    check_u32_span(prod(&[splits, units])?, OP)?;
    check_u32_span(prod(&[splits, chunk])?, OP)?;

    let part_bytes = DType::F32.bytes(prod(&[splits, cfg.d])?);
    let part_db = (splits > 1 && need_db).then(|| ctx.alloc(part_bytes)).transpose()?;
    let part_gt = (splits > 1 && need_gate).then(|| ctx.alloc(part_bytes)).transpose()?;
    let sc_dd = (!need_dd).then(|| ctx.alloc(16)).transpose()?;
    let sc_db = (!need_db).then(|| ctx.alloc(16)).transpose()?;
    let sc_gt = (!need_gate).then(|| ctx.alloc(16)).transpose()?;
    let dd_buf = d_delta.unwrap_or_else(|| sc_dd.as_ref().unwrap().raw());
    let db_out = part_db.as_ref().map(|b| b.raw()).or(d_db).unwrap_or_else(|| sc_db.as_ref().unwrap().raw());
    let gt_out =
        part_gt.as_ref().map(|b| b.raw()).or(d_gate).unwrap_or_else(|| sc_gt.as_ref().unwrap().raw());

    let f16_flags = [
        ("G_F16", cfg.g_dtype == DType::F16),
        ("D_F16", need_gate && cfg.delta_dtype == DType::F16),
        ("DB_F16", use_db && delta_bias.is_some_and(|(_, dt)| dt == DType::F16)),
        ("GATE_F16", use_gate && gate.is_some_and(|(_, dt)| dt == DType::F16)),
        ("DD_F16", need_dd && cfg.delta_dtype == DType::F16),
    ];
    let any_f16 = f16_flags.iter().any(|&(_, on)| on);
    let spec = spec_opt_flags(
        Spec::new()
            .bool("NEED_DD", need_dd)
            .bool("NEED_DB", need_db)
            .bool("NEED_GATE", need_gate)
            .bool("HAS_DB", use_db)
            .bool("HAS_GATE", use_gate)
            .bool("VEC4", vec4)
            .f16(any_f16),
        &f16_flags,
    );
    let k = ctx.kernel(&GATED_RES_BWD, spec)?;
    let p = push_uz(Params::new(), &[cfg.outer, units, col_groups, splits, chunk])?;
    ctx.dispatch(
        &k,
        &[reads[0], reads[1], reads[2], reads[3], dd_buf, db_out, gt_out],
        &p,
        ctx.grid_1d(groups as u64 * 256, 256)?,
    )?;

    if splits > 1 {
        dispatch_split_col_finish(
            ctx,
            (part_db.as_ref().map(|b| b.raw()), part_gt.as_ref().map(|b| b.raw())),
            (d_db, d_gate),
            units,
            splits,
            vec4,
        )?;
    }
    Ok(())
}

/// Configuration for [`norm_residual_ln_backward`].
#[derive(Clone, Copy, Debug)]
pub struct NormResLnBwdConfig {
    /// Total token rows `outer = B * S`.
    pub outer: usize,
    /// Feature width `D` (`D > 0`).
    pub d: usize,
    /// Storage dtype of saved `x_out` and output `dx` (`F32` or `F16`).
    pub x_dtype: DType,
    /// Storage dtype of upstream gradient `g` (`F32` or `F16`, independent of `x_dtype`).
    pub g_dtype: DType,
}

/// Mixed-dtype LayerNorm backward over interleaved `F32` `stats [outer, 2]` (`(mean, rstd)`),
/// computing optional `dx` (`x_dtype`) via 2-row warp-per-row `norm_res_bwd_dx` (falling back to
/// 256-thread cached/streaming/portable) and optional `F32` `dweight`/`dbias` via coalesced split-K
/// `norm_res_bwd_dwb` + `split_col_sum_finish`.
#[allow(clippy::too_many_arguments)]
pub fn norm_residual_ln_backward(
    ctx: &GpuContext,
    x: Option<&wgpu::Buffer>,
    g: &wgpu::Buffer,
    weight: Option<(&wgpu::Buffer, DType)>,
    stats: Option<&wgpu::Buffer>,
    dx: Option<&wgpu::Buffer>,
    dweight: Option<&wgpu::Buffer>,
    dbias: Option<&wgpu::Buffer>,
    cfg: NormResLnBwdConfig,
) -> Result<()> {
    const OP: &str = "norm_res_bwd";
    if cfg.d == 0 {
        return Err(GpuError::Shape(format!("{OP}: d must be > 0")));
    }
    if dx.is_none() && dweight.is_none() && dbias.is_none() {
        return Ok(());
    }
    let need_x_stats = dx.is_some() || dweight.is_some();
    if need_x_stats && cfg.outer > 0 && (x.is_none() || stats.is_none()) {
        return Err(GpuError::Shape(format!("{OP}: dx/dweight require saved x and stats")));
    }
    check_storage_slots(ctx, 5, OP)?;
    if need_x_stats || x.is_some() {
        check_dtype(ctx, cfg.x_dtype, OP)?;
    }
    check_dtype(ctx, cfg.g_dtype, OP)?;
    if let Some((_, dt)) = weight {
        check_dtype(ctx, dt, OP)?;
    }
    let total = prod(&[cfg.outer, cfg.d])?;
    let stats_len = prod(&[cfg.outer, 2])?;
    if let Some(xb) = x {
        check_storage_buf(xb, total, cfg.x_dtype, OP)?;
    }
    check_storage_buf(g, total, cfg.g_dtype, OP)?;
    if let Some(sb) = stats {
        check_storage_buf(sb, stats_len, DType::F32, OP)?;
    }
    if let Some((w, dt)) = weight {
        check_storage_buf(w, cfg.d, dt, OP)?;
    }
    if let Some(dx_b) = dx {
        check_storage_buf(dx_b, total, cfg.x_dtype, OP)?;
    }
    for out in [dweight, dbias].into_iter().flatten() {
        check_storage_buf(out, cfg.d, DType::F32, OP)?;
    }
    let dummy = ctx.dummy();
    let x_buf = x.filter(|_| need_x_stats).unwrap_or(dummy);
    let w_buf = weight.filter(|_| dx.is_some()).map_or(dummy, |(b, _)| b);
    let s_buf = stats.filter(|_| need_x_stats).unwrap_or(dummy);
    let reads = [x_buf, g, w_buf, s_buf];
    let mut writes = Vec::with_capacity(3);
    for w in [dx, dweight, dbias].into_iter().flatten() {
        writes.push(w);
    }
    check_no_rw_alias(&reads, &writes, OP)?;
    if cfg.outer == 0 {
        for out in [dweight, dbias].into_iter().flatten() {
            strided::fill_words(ctx, out, cfg.d, 0, 0)?;
        }
        return Ok(());
    }
    let vec4 = cfg.d.is_multiple_of(4);
    let units = if vec4 { cfg.d / 4 } else { cfg.d };
    check_u32_span(prod(&[cfg.outer, units])?, OP)?;
    if need_x_stats {
        check_u32_span(stats_len, OP)?;
    }

    if let Some(dx_b) = dx {
        let sg = use_subgroups(ctx);
        let warp_row = sg && units <= NORM_WARP_CACHE_MAX;
        let grid = if warp_row {
            let gr = ctx.grid_1d(cfg.outer.div_ceil(2) as u64 * 64, 64)?;
            check_warp_row_grid(gr, OP)?;
            gr
        } else {
            ctx.grid_1d(cfg.outer as u64 * 256, 256)?
        };
        let f16_flags = [
            ("X_F16", cfg.x_dtype == DType::F16),
            ("G_F16", cfg.g_dtype == DType::F16),
            ("W_F16", weight.is_some_and(|(_, dt)| dt == DType::F16)),
        ];
        let any_f16 = f16_flags.iter().any(|&(_, on)| on);
        let mut spec = Spec::new()
            .bool("HAS_W", weight.is_some())
            .bool("VEC4", vec4)
            .bool("CACHE", units <= NORM_ROW_CACHE_MAX)
            .f16(any_f16)
            .subgroups(sg);
        spec = spec_opt_flags(spec, &[("WARP_ROW", warp_row)]);
        spec = spec_opt_flags(spec, &f16_flags);
        let k_dx = ctx.kernel(&NORM_RES_BWD_DX, spec)?;
        let p_dx = Params::new().uz(cfg.outer)?.uz(units)?.f((1.0 / cfg.d as f64) as f32);
        ctx.dispatch(&k_dx, &[x_buf, g, w_buf, s_buf, dx_b], &p_dx, grid)?;
    }

    if dweight.is_none() && dbias.is_none() {
        return Ok(());
    }
    let col_groups = units.div_ceil(32);
    let (splits, chunk) = split_k_plan(col_groups, cfg.outer, DWB_SPLIT_MIN_OUTER, DWB_MIN_CHUNK, usize::MAX);
    let groups = prod(&[splits, col_groups])?;
    check_u32_span(groups, OP)?;
    check_u32_span(prod(&[splits, units])?, OP)?;
    check_u32_span(prod(&[splits, chunk])?, OP)?;
    let (need_w, need_b) = (dweight.is_some(), dbias.is_some());
    let mode = u32::from(need_w) | (u32::from(need_b) << 1);
    let part_bytes = DType::F32.bytes(prod(&[splits, cfg.d])?);
    let part_w = (splits > 1 && need_w).then(|| ctx.alloc(part_bytes)).transpose()?;
    let part_b = (splits > 1 && need_b).then(|| ctx.alloc(part_bytes)).transpose()?;
    let sc_w = (!need_w).then(|| ctx.alloc(16)).transpose()?;
    let sc_b = (!need_b).then(|| ctx.alloc(16)).transpose()?;
    let ow = part_w.as_ref().map(|b| b.raw()).or(dweight).unwrap_or_else(|| sc_w.as_ref().unwrap().raw());
    let ob = part_b.as_ref().map(|b| b.raw()).or(dbias).unwrap_or_else(|| sc_b.as_ref().unwrap().raw());
    let f16_flags = [("X_F16", need_w && cfg.x_dtype == DType::F16), ("G_F16", cfg.g_dtype == DType::F16)];
    let any_f16 = f16_flags.iter().any(|&(_, on)| on);
    let spec = spec_opt_flags(Spec::new().u32("MODE", mode).bool("VEC4", vec4).f16(any_f16), &f16_flags);
    let k_dwb = ctx.kernel(&NORM_RES_BWD_DWB, spec)?;
    let p_dwb = push_uz(Params::new(), &[cfg.outer, units, col_groups, splits, chunk])?;
    ctx.dispatch(&k_dwb, &[x_buf, g, s_buf, ow, ob], &p_dwb, ctx.grid_1d(groups as u64 * 256, 256)?)?;
    if splits > 1 {
        dispatch_split_col_finish(
            ctx,
            (part_w.as_ref().map(|b| b.raw()), part_b.as_ref().map(|b| b.raw())),
            (dweight, dbias),
            units,
            splits,
            vec4,
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn residual_bwd_portable_emits_no_subgroup_tokens() {
        for (def, spec) in [
            (&GATED_RES_BWD_DD, Spec::new().flags(&["HAS_GATE", "VEC4"], true)),
            (
                &GATED_RES_BWD,
                Spec::new().flags(&["NEED_DD", "NEED_DB", "NEED_GATE", "HAS_DB", "HAS_GATE", "VEC4"], true),
            ),
            (&SPLIT_COL_SUM_FINISH, Spec::new().u32("MODE", 3).bool("VEC4", true)),
            (&NORM_RES_BWD_DX, Spec::new().flags(&["HAS_W", "VEC4", "CACHE"], true)),
            (&NORM_RES_BWD_DX, Spec::new().flags(&["HAS_W", "VEC4", "CACHE"], false)),
            (&NORM_RES_BWD_DWB, Spec::new().u32("MODE", 3).bool("VEC4", true)),
        ] {
            let _ = crate::pipeline::portable_wgsl(def, spec);
        }
    }

    #[test]
    fn residual_bwd_raw_validation_rejects_missing_undersized_and_aliased_buffers() {
        let Some(ctx) = crate::tests::ctx() else { return };
        let tiny = ctx.alloc(4).unwrap();
        // Size `d` strictly above the buffer pool's minimum allocation bucket so `tiny` is guaranteed undersized.
        let d = (tiny.raw().size() as usize / 4) + 16;
        let big = ctx.alloc((4 * d * 4) as u64).unwrap();
        let out_a = ctx.alloc((4 * d * 4) as u64).unwrap();
        let out_b = ctx.alloc((4 * d * 4) as u64).unwrap();
        let stats = ctx.alloc(4 * 2 * 4).unwrap();

        let gr_cfg = GatedResBwdConfig { outer: 4, d, g_dtype: DType::F32, delta_dtype: DType::F32 };
        // Missing `delta` when `d_gate` requested.
        assert!(
            gated_residual_add_backward(
                &ctx,
                big.raw(),
                None,
                None,
                None,
                None,
                None,
                Some(out_a.raw()),
                gr_cfg
            )
            .is_err()
        );
        // Undersized `gate` or `delta_bias` rejected both when used and when unused by active outputs.
        assert!(
            gated_residual_add_backward(
                &ctx,
                big.raw(),
                Some(big.raw()),
                None,
                Some((tiny.raw(), DType::F32)),
                Some(out_a.raw()),
                None,
                None,
                gr_cfg,
            )
            .is_err()
        );
        assert!(
            gated_residual_add_backward(
                &ctx,
                big.raw(),
                Some(big.raw()),
                None,
                Some((tiny.raw(), DType::F32)),
                None,
                None,
                Some(out_a.raw()),
                gr_cfg,
            )
            .is_err()
        );
        assert!(
            gated_residual_add_backward(
                &ctx,
                big.raw(),
                Some(big.raw()),
                Some((tiny.raw(), DType::F32)),
                None,
                Some(out_a.raw()),
                None,
                None,
                gr_cfg,
            )
            .is_err()
        );
        assert!(
            gated_residual_add_backward(
                &ctx,
                big.raw(),
                Some(big.raw()),
                Some((tiny.raw(), DType::F32)),
                None,
                None,
                None,
                Some(out_a.raw()),
                gr_cfg,
            )
            .is_err()
        );
        // Output aliasing read buffer rejected.
        assert!(
            gated_residual_add_backward(
                &ctx,
                big.raw(),
                None,
                None,
                None,
                Some(big.raw()),
                None,
                None,
                gr_cfg,
            )
            .is_err()
        );
        // Output-output aliasing rejected.
        assert!(
            gated_residual_add_backward(
                &ctx,
                big.raw(),
                Some(big.raw()),
                None,
                None,
                None,
                Some(out_a.raw()),
                Some(out_a.raw()),
                gr_cfg,
            )
            .is_err()
        );

        let ln_cfg = NormResLnBwdConfig { outer: 4, d, x_dtype: DType::F32, g_dtype: DType::F32 };
        // Missing `x` or `stats` when `dx` or `dweight` requested.
        assert!(
            norm_residual_ln_backward(
                &ctx,
                None,
                big.raw(),
                None,
                Some(stats.raw()),
                Some(out_a.raw()),
                None,
                None,
                ln_cfg
            )
            .is_err()
        );
        assert!(
            norm_residual_ln_backward(
                &ctx,
                Some(big.raw()),
                big.raw(),
                None,
                None,
                None,
                Some(out_a.raw()),
                None,
                ln_cfg
            )
            .is_err()
        );
        // Undersized `weight` buffer rejected.
        assert!(
            norm_residual_ln_backward(
                &ctx,
                Some(big.raw()),
                big.raw(),
                Some((tiny.raw(), DType::F32)),
                Some(stats.raw()),
                Some(out_a.raw()),
                None,
                None,
                ln_cfg,
            )
            .is_err()
        );
        // `d == 0` rejected.
        assert!(
            norm_residual_ln_backward(
                &ctx,
                Some(big.raw()),
                big.raw(),
                None,
                Some(stats.raw()),
                Some(out_a.raw()),
                None,
                None,
                NormResLnBwdConfig { d: 0, ..ln_cfg },
            )
            .is_err()
        );
        // Output-output aliasing (`dweight == dbias`) rejected.
        assert!(
            norm_residual_ln_backward(
                &ctx,
                Some(big.raw()),
                big.raw(),
                None,
                Some(stats.raw()),
                None,
                Some(out_b.raw()),
                Some(out_b.raw()),
                ln_cfg,
            )
            .is_err()
        );
    }
}
