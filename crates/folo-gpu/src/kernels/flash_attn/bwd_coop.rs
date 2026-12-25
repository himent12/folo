//! Tensor-Core (`coop_mat16x16<f16> -> f32`) FlashAttention-2 backward kernels (`dQ` and `dK`/`dV`).
//!
//! - Disjoint atomic-free workgroups (each workgroup owns `BR` query rows for `dQ` or `BC` key/value rows
//!   for `dK`/`dV`).
//! - Zero shared-memory transposes across all 6 backward GEMMs (`Q@K^T`, `dO@V^T`, `dS@K`, `K@Q^T`, `V@dO^T`,
//!   `P^T@dO`, `dS^T@Q`).
//! - Per-row `subgroupShuffleXor` dynamic scaling of `dS` (and `P^T`) into `[-1, 1]` before `f16` conversion,
//!   preventing `F16` overflow under `GradScaler(65536.0)` and underflow on tiny gradients while keeping each
//!   row's dynamic range and `NaN`/`Inf` propagation isolated.

use std::fmt::Write as _;

use super::{FlashAttnConfig, TILED_MAX_HD, WGSL_FLASH_HELPERS, check_grid_2d, scalar_x_prelude};
use crate::DType;
use crate::context::GpuContext;
use crate::error::Result;
use crate::pipeline::{Access, KernelDef, Params, Source, Spec};

const INNER_BLK: u32 = 32;
const PAD: u32 = 8;
const STRIDE_C: u32 = INNER_BLK + PAD;

use Access::{Read as R, ReadWrite as RW};

static FLASH_BWD_DQ_COOP: KernelDef = KernelDef {
    name: "flash_attn_bwd_dq_coop",
    storage: &[R, R, R, R, R, R, RW],
    source: Source::Generated(gen_bwd_dq_coop),
};
static FLASH_BWD_DKV_COOP: KernelDef = KernelDef {
    name: "flash_attn_bwd_dkv_coop",
    storage: &[R, R, R, R, R, R, RW, RW],
    source: Source::Generated(gen_bwd_dkv_coop),
};

pub(super) static DEFS: &[&KernelDef] = &[&FLASH_BWD_DQ_COOP, &FLASH_BWD_DKV_COOP];

fn bwd_shared_bytes(outer: u32, hd: u32, extra_ld: u32) -> u32 {
    let n_sg = outer / 16;
    let sd = hd + PAD;
    let resident = 2 * outer * sd * 2;
    let streamed = 2 * INNER_BLK * sd * 2;
    let ss = n_sg * 512 * 4;
    let ps = n_sg * 16 * STRIDE_C * 2;
    resident + streamed + ss + ps + extra_ld
}

/// Minimum sequence length where `bwd_coop` is selected over subgroup-tiled `bwd_scalar` `F16`.
/// For `N <= 512` (including P4 `AreaAttention` and P5 `AIFI` at `N = 400`), `bwd_scalar` `F16`
/// (`vec4<f16>` I/O with pure `f32` accumulators) is 1.4x–1.8x faster than `bwd_coop` on RTX 4080 SUPER
/// while keeping `fwd_coop` Tensor Cores enabled for forward.
const BWD_COOP_MIN_SEQ: usize = 513;

pub(super) fn can_use_coop(ctx: &GpuContext, cfg: FlashAttnConfig) -> bool {
    ctx.tensor_cores()
        && cfg.dtype == DType::F16
        && cfg.n_q.max(cfg.n_kv) >= BWD_COOP_MIN_SEQ
        && cfg.head_dim >= 16
        && cfg.head_dim <= TILED_MAX_HD
        && cfg.head_dim.is_multiple_of(16)
        && bwd_shared_bytes(16, cfg.head_dim as u32, 256) <= ctx.caps().max_workgroup_storage
}

fn pick_outer(ctx: &GpuContext, cfg: FlashAttnConfig, n_outer: usize, extra_ld: u32) -> u32 {
    if n_outer <= 128 {
        return 16;
    }
    if bwd_shared_bytes(32, cfg.head_dim as u32, extra_ld) <= ctx.caps().max_workgroup_storage {
        32
    } else {
        16
    }
}

fn clamp_hd(spec: &Spec) -> u32 {
    let hd = spec.get_u32("HD", 64);
    if (16..=128).contains(&hd) && hd.is_multiple_of(16) { hd } else { 64 }
}

fn clamp_outer(spec: &Spec) -> u32 {
    match spec.get_u32("OUTER", 16) {
        16 | 32 => spec.get_u32("OUTER", 16),
        _ => 16,
    }
}

/// Emit `A_res @ B_str^T` (`16 x 32`) into `Ss[s_base]` (stride 32) + `subgroupBarrier()`.
fn emit_matmul_t(s: &mut String, a_arr: &str, b_arr: &str, k_tiles: u32, stride_d: u32) {
    let _ = writeln!(s, "    {{\n      var c0 = coop_mat16x16<f32, C>(); var c1 = coop_mat16x16<f32, C>();");
    for kt in 0..k_tiles {
        let _ = writeln!(
            s,
            "      {{\n\
             \x20       let fa = coopLoadT<coop_mat16x16<f16, A>>(&{a_arr}[(sg * 16u) * {stride_d}u + {}u], {stride_d}u);\n\
             \x20       let fb0 = coopLoad<coop_mat16x16<f16, B>>(&{b_arr}[{}u], {stride_d}u);\n\
             \x20       let fb1 = coopLoad<coop_mat16x16<f16, B>>(&{b_arr}[{}u], {stride_d}u);\n\
             \x20       c0 = coopMultiplyAdd(fa, fb0, c0); c1 = coopMultiplyAdd(fa, fb1, c1);\n      }}",
            kt * 16,
            kt * 16,
            16 * stride_d + kt * 16
        );
    }
    let _ = writeln!(
        s,
        "      coopStoreT(c0, &Ss[s_base], 32u); coopStoreT(c1, &Ss[s_base + 16u], 32u);\n\
         \x20     subgroupBarrier();\n    }}"
    );
}

/// Emit `acc += scale_var * (Ps @ B_str)` (`16 x HD` using `fp0, fp1` loaded from `Ps`).
fn emit_accum_pv(s: &mut String, b_arr: &str, acc: &str, scale_var: &str, k_tiles: u32, stride_d: u32) {
    let _ = writeln!(
        s,
        "    {{\n\
         \x20     let fp0 = coopLoadT<coop_mat16x16<f16, A>>(&Ps[p_base], {STRIDE_C}u);\n\
         \x20     let fp1 = coopLoadT<coop_mat16x16<f16, A>>(&Ps[p_base + 16u], {STRIDE_C}u);"
    );
    let mut dt = 0u32;
    while dt < k_tiles {
        if dt + 1 < k_tiles {
            let _ = writeln!(
                s,
                "      {{\n\
                 \x20       let fb00 = coopLoadT<coop_mat16x16<f16, B>>(&{b_arr}[{}u], {stride_d}u);\n\
                 \x20       let fb10 = coopLoadT<coop_mat16x16<f16, B>>(&{b_arr}[{}u], {stride_d}u);\n\
                 \x20       let fb01 = coopLoadT<coop_mat16x16<f16, B>>(&{b_arr}[{}u], {stride_d}u);\n\
                 \x20       let fb11 = coopLoadT<coop_mat16x16<f16, B>>(&{b_arr}[{}u], {stride_d}u);\n\
                 \x20       var r0 = coopMultiplyAdd(fp0, fb00, coop_mat16x16<f32, C>()); r0 = coopMultiplyAdd(fp1, fb10, r0);\n\
                 \x20       var r1 = coopMultiplyAdd(fp0, fb01, coop_mat16x16<f32, C>()); r1 = coopMultiplyAdd(fp1, fb11, r1);\n\
                 \x20       coopStoreT(r0, &Ss[s_base], 32u); coopStoreT(r1, &Ss[s_base + 16u], 32u);\n\
                 \x20       subgroupBarrier();\n\
                 \x20       let ob = s_base + r_loc * 32u + half * 8u;",
                dt * 16,
                16 * stride_d + dt * 16,
                (dt + 1) * 16,
                16 * stride_d + (dt + 1) * 16
            );
            for j in 0..8 {
                let _ = writeln!(
                    s,
                    "        {acc}[{}] += {scale_var} * Ss[ob + {j}u]; {acc}[{}] += {scale_var} * Ss[ob + 16u + {j}u];",
                    dt * 8 + j,
                    (dt + 1) * 8 + j
                );
            }
            if dt + 2 < k_tiles {
                let _ = writeln!(s, "        subgroupBarrier();");
            }
            let _ = writeln!(s, "      }}");
            dt += 2;
        } else {
            let _ = writeln!(
                s,
                "      {{\n\
                 \x20       let fb0 = coopLoadT<coop_mat16x16<f16, B>>(&{b_arr}[{}u], {stride_d}u);\n\
                 \x20       let fb1 = coopLoadT<coop_mat16x16<f16, B>>(&{b_arr}[{}u], {stride_d}u);\n\
                 \x20       var r0 = coopMultiplyAdd(fp0, fb0, coop_mat16x16<f32, C>()); r0 = coopMultiplyAdd(fp1, fb1, r0);\n\
                 \x20       coopStoreT(r0, &Ss[s_base], 16u); subgroupBarrier();\n\
                 \x20       let ob = s_base + r_loc * 16u + half * 8u;",
                dt * 16,
                16 * stride_d + dt * 16
            );
            for j in 0..8 {
                let _ = writeln!(s, "        {acc}[{}] += {scale_var} * Ss[ob + {j}u];", dt * 8 + j);
            }
            let _ = writeln!(s, "      }}");
            dt += 1;
        }
    }
    let _ = writeln!(s, "    }}");
}

/// Emit per-row `subgroupShuffleXor` dynamic scaling of `arr_var[0..16]` into `Ps[p_row + c]`, returning `out_scale`.
fn emit_scale_to_ps(s: &mut String, arr_var: &str, out_scale: &str) {
    let _ = writeln!(
        s,
        "    var {out_scale}: f32 = 0.0;\n\
         \x20   {{\n\
         \x20     var lm = 0.0; var lnf = 0.0;\n\
         \x20     for (var c = 0u; c < 16u; c += 1u) {{\n\
         \x20       let v = {arr_var}[c];\n\
         \x20       if ((bitcast<u32>(v) & 0x7fffffffu) < 0x7f800000u) {{ lm = max(lm, abs(v)); }} else {{ lnf = 1.0; }}\n\
         \x20     }}\n\
         \x20     let gm = max(lm, subgroupShuffleXor(lm, 1u));\n\
         \x20     let any_nf = max(lnf, subgroupShuffleXor(lnf, 1u)) > 0.0;\n\
         \x20     let use_sc = (!any_nf) && (gm > 1e-35);\n\
         \x20     {out_scale} = select(select(0.0, 1.0, any_nf), gm, use_sc);\n\
         \x20     let inv_sc = select(1.0, 1.0 / gm, use_sc);\n\
         \x20     let p_row = p_base + r_loc * {STRIDE_C}u + half * 16u;\n\
         \x20     for (var c = 0u; c < 16u; c += 1u) {{\n\
         \x20       let v = {arr_var}[c];\n\
         \x20       Ps[p_row + c] = select(select(f16(0.0), XOUT(v), any_nf), f16(clamp(v * inv_sc, -1.0, 1.0)), use_sc);\n\
         \x20     }}\n\
         \x20   }}\n    subgroupBarrier();"
    );
}

fn gen_bwd_dq_coop(spec: &Spec) -> String {
    let hd = clamp_hd(spec);
    let br = clamp_outer(spec);
    let n_sg = br / 16;
    let threads = 32 * n_sg;
    let k_tiles = hd / 16;
    let stride_d = hd + PAD;
    let causal = spec.get_bool("CAUSAL");
    let out_bnhd = spec.get_bool("OUT_BNHD");

    let q_len = br * stride_d;
    let kv_len = INNER_BLK * stride_d;
    let ss_len = n_sg * 512;
    let ps_len = n_sg * 16 * STRIDE_C;
    assert!(
        ((n_sg - 1) * 16) * stride_d + (k_tiles - 1) * 16 + 15 * stride_d + 16 <= q_len
            && 16 * stride_d + (k_tiles - 1) * 16 + 15 * stride_d + 16 <= kv_len
            && (n_sg - 1) * 512 + 16 + 15 * 32 + 16 <= ss_len
            && (n_sg - 1) * 16 * STRIDE_C + 16 + 15 * STRIDE_C + 16 <= ps_len,
        "flash_attn_bwd_dq_coop fragment out of bounds"
    );

    let mut s = String::with_capacity(6144);
    s.push_str(&scalar_x_prelude(true));
    s.push_str(WGSL_FLASH_HELPERS);
    let _ = writeln!(
        s,
        "@group(0) @binding(1) var<storage, read> Q: array<f16>;\n\
         @group(0) @binding(2) var<storage, read> K: array<f16>;\n\
         @group(0) @binding(3) var<storage, read> V: array<f16>;\n\
         @group(0) @binding(4) var<storage, read> DO: array<f16>;\n\
         @group(0) @binding(5) var<storage, read> LSE: array<f32>;\n\
         @group(0) @binding(6) var<storage, read> D: array<f32>;\n\
         @group(0) @binding(7) var<storage, read_write> DQ: array<f16>;\n\
         var<workgroup> Qs: array<f16, {q_len}>;\n\
         var<workgroup> dOs: array<f16, {q_len}>;\n\
         var<workgroup> Ks: array<f16, {kv_len}>;\n\
         var<workgroup> Vs: array<f16, {kv_len}>;\n\
         var<workgroup> Ss: array<f32, {ss_len}>;\n\
         var<workgroup> Ps: array<f16, {ps_len}>;\n\
         @compute @workgroup_size({threads})\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) tid: u32,\n\
         \x20       @builtin(subgroup_id) sgid: u32, @builtin(subgroup_invocation_id) lane: u32) {{\n\
         \x20 let heads = pu(0u); let n_q = pu(1u); let n_kv = pu(2u); let past = pu(3u); let scale = pf(4u);\n\
         \x20 let q0 = wid.x * {br}u; let bh = wid.y; let bi = bh / heads; let hi = bh - bi * heads;\n\
         \x20 let sg = min(sgid, {}u); let r_loc = lane >> 1u; let half = lane & 1u;\n\
         \x20 let q_row = q0 + sg * 16u + r_loc;\n\
         \x20 let q_base = bh * n_q * {hd}u; let kv_base = bh * n_kv * {hd}u;\n\
         \x20 let s_base = sg * 512u; let p_base = sg * {}u;",
        n_sg - 1,
        16 * STRIDE_C
    );

    let do_off = if out_bnhd { "((bi * n_q + gr) * heads + hi) * " } else { "(bh * n_q + gr) * " };
    let _ = writeln!(
        s,
        "  for (var idx = tid; idx < {}u; idx += {threads}u) {{\n\
         \x20   let r = idx / {hd}u; let d = idx - r * {hd}u; let gr = q0 + r;\n\
         \x20   var qv = f16(0.0); var dov = f16(0.0);\n\
         \x20   if (gr < n_q) {{ qv = Q[q_base + gr * {hd}u + d]; dov = DO[{do_off}{hd}u + d]; }}\n\
         \x20   Qs[r * {stride_d}u + d] = qv; dOs[r * {stride_d}u + d] = dov;\n\
         \x20 }}\n  workgroupBarrier();\n\
         \x20 var l_i = bitcast<f32>(0xff800000u); var d_i = 0.0;\n\
         \x20 if (q_row < n_q) {{ l_i = LSE[bh * n_q + q_row]; d_i = D[bh * n_q + q_row]; }}",
        br * hd
    );

    let acc_len = hd / 2;
    let _ = writeln!(s, "  var dq_acc: array<f32, {acc_len}>;");
    for i in 0..acc_len {
        let _ = writeln!(s, "  dq_acc[{i}] = 0.0;");
    }
    if causal {
        let _ = writeln!(s, "  let max_k = min(n_kv, past + min(q0 + {br}u, n_q));");
    } else {
        let _ = writeln!(s, "  let max_k = n_kv;");
    }

    let causal_cond = if causal { " && (k_col <= past + q_row)" } else { "" };
    let _ = writeln!(
        s,
        "  for (var k0 = 0u; k0 < max_k; k0 += {INNER_BLK}u) {{\n\
         \x20   for (var idx = tid; idx < {}u; idx += {threads}u) {{\n\
         \x20     let r = idx / {hd}u; let d = idx - r * {hd}u; let gk = k0 + r;\n\
         \x20     var kv = f16(0.0); var vv = f16(0.0);\n\
         \x20     if (gk < n_kv) {{ let o = kv_base + gk * {hd}u + d; kv = K[o]; vv = V[o]; }}\n\
         \x20     Ks[r * {stride_d}u + d] = kv; Vs[r * {stride_d}u + d] = vv;\n\
         \x20   }}\n    workgroupBarrier();",
        INNER_BLK * hd
    );
    emit_matmul_t(&mut s, "Qs", "Ks", k_tiles, stride_d);
    let _ = writeln!(
        s,
        "    var p_reg: array<f32, 16>;\n\
         \x20   let s_row = s_base + r_loc * 32u + half * 16u;\n\
         \x20   let row_ok = (q_row < n_q) && lse_valid(l_i);\n\
         \x20   for (var c = 0u; c < 16u; c += 1u) {{\n\
         \x20     let k_col = k0 + half * 16u + c;\n\
         \x20     let ok = row_ok && (k_col < n_kv){causal_cond};\n\
         \x20     p_reg[c] = select(0.0, exp(Ss[s_row + c] * scale - l_i), ok);\n\
         \x20   }}\n    subgroupBarrier();"
    );
    emit_matmul_t(&mut s, "dOs", "Vs", k_tiles, stride_d);
    let _ = writeln!(
        s,
        "    var ds_reg: array<f32, 16>;\n\
         \x20   for (var c = 0u; c < 16u; c += 1u) {{\n\
         \x20     let k_col = k0 + half * 16u + c;\n\
         \x20     let ok = row_ok && (k_col < n_kv){causal_cond};\n\
         \x20     ds_reg[c] = select(0.0, p_reg[c] * (Ss[s_row + c] - d_i) * scale, ok);\n\
         \x20   }}"
    );
    emit_scale_to_ps(&mut s, "ds_reg", "ds_scale");
    emit_accum_pv(&mut s, "Ks", "dq_acc", "ds_scale", k_tiles, stride_d);
    let _ = writeln!(s, "    workgroupBarrier();\n  }}");

    let _ = writeln!(s, "  if (q_row < n_q) {{\n    let dq_row = q_base + q_row * {hd}u;");
    for kt in 0..k_tiles {
        for j in 0..8 {
            let _ = writeln!(
                s,
                "    DQ[dq_row + {}u + half * 8u + {j}u] = XOUT(dq_acc[{}]);",
                kt * 16,
                kt * 8 + j
            );
        }
    }
    let _ = writeln!(s, "  }}\n}}");
    s
}

fn gen_bwd_dkv_coop(spec: &Spec) -> String {
    let hd = clamp_hd(spec);
    let bc = clamp_outer(spec);
    let n_sg = bc / 16;
    let threads = 32 * n_sg;
    let k_tiles = hd / 16;
    let stride_d = hd + PAD;
    let causal = spec.get_bool("CAUSAL");
    let out_bnhd = spec.get_bool("OUT_BNHD");
    let need_dk = spec.get_bool("NEED_DK");
    let need_dv = spec.get_bool("NEED_DV");

    let kv_len = bc * stride_d;
    let q_len = INNER_BLK * stride_d;
    let ss_len = n_sg * 512;
    let ps_len = n_sg * 16 * STRIDE_C;
    assert!(
        ((n_sg - 1) * 16) * stride_d + (k_tiles - 1) * 16 + 15 * stride_d + 16 <= kv_len
            && 16 * stride_d + (k_tiles - 1) * 16 + 15 * stride_d + 16 <= q_len
            && (n_sg - 1) * 512 + 16 + 15 * 32 + 16 <= ss_len
            && (n_sg - 1) * 16 * STRIDE_C + 16 + 15 * STRIDE_C + 16 <= ps_len,
        "flash_attn_bwd_dkv_coop fragment out of bounds"
    );

    let mut s = String::with_capacity(6144);
    s.push_str(&scalar_x_prelude(true));
    s.push_str(WGSL_FLASH_HELPERS);
    let _ = writeln!(
        s,
        "@group(0) @binding(1) var<storage, read> Q: array<f16>;\n\
         @group(0) @binding(2) var<storage, read> K: array<f16>;\n\
         @group(0) @binding(3) var<storage, read> V: array<f16>;\n\
         @group(0) @binding(4) var<storage, read> DO: array<f16>;\n\
         @group(0) @binding(5) var<storage, read> LSE: array<f32>;\n\
         @group(0) @binding(6) var<storage, read> D: array<f32>;\n\
         @group(0) @binding(7) var<storage, read_write> DK: array<f16>;\n\
         @group(0) @binding(8) var<storage, read_write> DV: array<f16>;\n\
         var<workgroup> Ks: array<f16, {kv_len}>;\n\
         var<workgroup> Vs: array<f16, {kv_len}>;\n\
         var<workgroup> Qs: array<f16, {q_len}>;\n\
         var<workgroup> dOs: array<f16, {q_len}>;\n\
         var<workgroup> Ls: array<f32, {INNER_BLK}>;\n\
         var<workgroup> Ds: array<f32, {INNER_BLK}>;\n\
         var<workgroup> Ss: array<f32, {ss_len}>;\n\
         var<workgroup> Ps: array<f16, {ps_len}>;\n\
         @compute @workgroup_size({threads})\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) tid: u32,\n\
         \x20       @builtin(subgroup_id) sgid: u32, @builtin(subgroup_invocation_id) lane: u32) {{\n\
         \x20 let heads = pu(0u); let n_q = pu(1u); let n_kv = pu(2u); let past = pu(3u); let scale = pf(4u);\n\
         \x20 let k0 = wid.x * {bc}u; let bh = wid.y; let bi = bh / heads; let hi = bh - bi * heads;\n\
         \x20 let sg = min(sgid, {}u); let r_loc = lane >> 1u; let half = lane & 1u;\n\
         \x20 let k_row = k0 + sg * 16u + r_loc;\n\
         \x20 let q_base = bh * n_q * {hd}u; let kv_base = bh * n_kv * {hd}u;\n\
         \x20 let s_base = sg * 512u; let p_base = sg * {}u;",
        n_sg - 1,
        16 * STRIDE_C
    );

    let _ = writeln!(
        s,
        "  for (var idx = tid; idx < {}u; idx += {threads}u) {{\n\
         \x20   let r = idx / {hd}u; let d = idx - r * {hd}u; let gk = k0 + r;\n\
         \x20   var kv = f16(0.0); var vv = f16(0.0);\n\
         \x20   if (gk < n_kv) {{ let o = kv_base + gk * {hd}u + d; kv = K[o]; vv = V[o]; }}\n\
         \x20   Ks[r * {stride_d}u + d] = kv; Vs[r * {stride_d}u + d] = vv;\n\
         \x20 }}\n  workgroupBarrier();",
        bc * hd
    );

    let acc_len = hd / 2;
    if need_dk {
        let _ = writeln!(s, "  var dk_acc: array<f32, {acc_len}>;");
        for i in 0..acc_len {
            let _ = writeln!(s, "  dk_acc[{i}] = 0.0;");
        }
    }
    if need_dv {
        let _ = writeln!(s, "  var dv_acc: array<f32, {acc_len}>;");
        for i in 0..acc_len {
            let _ = writeln!(s, "  dv_acc[{i}] = 0.0;");
        }
    }
    if causal {
        let _ = writeln!(s, "  let q0_start = select(0u, k0 - past, k0 > past);");
    } else {
        let _ = writeln!(s, "  let q0_start = 0u;");
    }

    let do_off = if out_bnhd { "((bi * n_q + gq) * heads + hi) * " } else { "(bh * n_q + gq) * " };
    let causal_cond = if causal { " && (k_row <= past + q_col)" } else { "" };
    let _ = writeln!(
        s,
        "  for (var q0 = q0_start; q0 < n_q; q0 += {INNER_BLK}u) {{\n\
         \x20   for (var idx = tid; idx < {}u; idx += {threads}u) {{\n\
         \x20     let r = idx / {hd}u; let d = idx - r * {hd}u; let gq = q0 + r;\n\
         \x20     var qv = f16(0.0); var dov = f16(0.0);\n\
         \x20     if (gq < n_q) {{ qv = Q[q_base + gq * {hd}u + d]; dov = DO[{do_off}{hd}u + d]; }}\n\
         \x20     Qs[r * {stride_d}u + d] = qv; dOs[r * {stride_d}u + d] = dov;\n\
         \x20   }}\n\
         \x20   if (tid < {INNER_BLK}u) {{\n\
         \x20     let gq = q0 + tid;\n\
         \x20     var lv = bitcast<f32>(0xff800000u); var dv_s = 0.0;\n\
         \x20     if (gq < n_q) {{ lv = LSE[bh * n_q + gq]; dv_s = D[bh * n_q + gq]; }}\n\
         \x20     Ls[tid] = lv; Ds[tid] = dv_s;\n\
         \x20   }}\n    workgroupBarrier();",
        INNER_BLK * hd
    );

    // 1. S^T = K @ Q^T -> P^T in registers.
    emit_matmul_t(&mut s, "Ks", "Qs", k_tiles, stride_d);
    let _ = writeln!(
        s,
        "    var p_reg: array<f32, 16>;\n\
         \x20   let s_row = s_base + r_loc * 32u + half * 16u;\n\
         \x20   for (var c = 0u; c < 16u; c += 1u) {{\n\
         \x20     let lc = half * 16u + c; let q_col = q0 + lc; let l_q = Ls[lc];\n\
         \x20     let ok = (k_row < n_kv) && (q_col < n_q) && lse_valid(l_q){causal_cond};\n\
         \x20     p_reg[c] = select(0.0, exp(Ss[s_row + c] * scale - l_q), ok);\n\
         \x20   }}\n    subgroupBarrier();"
    );

    // 2. dV += P^T @ dO.
    if need_dv {
        emit_scale_to_ps(&mut s, "p_reg", "p_scale");
        emit_accum_pv(&mut s, "dOs", "dv_acc", "p_scale", k_tiles, stride_d);
        if need_dk {
            let _ = writeln!(s, "    subgroupBarrier();");
        }
    }

    // 3. dP^T = V @ dO^T -> dS^T -> dK += dS^T @ Q.
    if need_dk {
        emit_matmul_t(&mut s, "Vs", "dOs", k_tiles, stride_d);
        let _ = writeln!(
            s,
            "    var ds_reg: array<f32, 16>;\n\
             \x20   for (var c = 0u; c < 16u; c += 1u) {{\n\
             \x20     let lc = half * 16u + c; let q_col = q0 + lc; let l_q = Ls[lc];\n\
             \x20     let ok = (k_row < n_kv) && (q_col < n_q) && lse_valid(l_q){causal_cond};\n\
             \x20     ds_reg[c] = select(0.0, p_reg[c] * (Ss[s_row + c] - Ds[lc]) * scale, ok);\n\
             \x20   }}"
        );
        emit_scale_to_ps(&mut s, "ds_reg", "ds_scale");
        emit_accum_pv(&mut s, "Qs", "dk_acc", "ds_scale", k_tiles, stride_d);
    }
    let _ = writeln!(s, "    workgroupBarrier();\n  }}");

    let _ = writeln!(s, "  if (k_row < n_kv) {{\n    let kv_row = kv_base + k_row * {hd}u;");
    for kt in 0..k_tiles {
        for j in 0..8 {
            if need_dk {
                let _ = writeln!(
                    s,
                    "    DK[kv_row + {}u + half * 8u + {j}u] = XOUT(dk_acc[{}]);",
                    kt * 16,
                    kt * 8 + j
                );
            }
            if need_dv {
                let _ = writeln!(
                    s,
                    "    DV[kv_row + {}u + half * 8u + {j}u] = XOUT(dv_acc[{}]);",
                    kt * 16,
                    kt * 8 + j
                );
            }
        }
    }
    let _ = writeln!(s, "  }}\n}}");
    s
}

#[allow(clippy::too_many_arguments)]
pub(super) fn dispatch_bwd_dq_coop(
    ctx: &GpuContext,
    q: &wgpu::Buffer,
    k: &wgpu::Buffer,
    v: &wgpu::Buffer,
    grad_o: &wgpu::Buffer,
    lse: &wgpu::Buffer,
    d_buf: &wgpu::Buffer,
    dq: &wgpu::Buffer,
    cfg: FlashAttnConfig,
) -> Result<()> {
    let br = pick_outer(ctx, cfg, cfg.n_q, 0);
    let spec = Spec::new()
        .u32("HD", cfg.head_dim as u32)
        .u32("OUTER", br)
        .bool("CAUSAL", cfg.causal)
        .bool("OUT_BNHD", cfg.out_bnhd)
        .f16(true)
        .coop(true)
        .subgroups(true);
    let kern = ctx.kernel(&FLASH_BWD_DQ_COOP, spec)?;
    let p = Params::new().uz(cfg.heads)?.uz(cfg.n_q)?.uz(cfg.n_kv)?.uz(cfg.past_len)?.f(cfg.scale);
    let grid = check_grid_2d(ctx, cfg.n_q.div_ceil(br as usize), cfg.b * cfg.heads, FLASH_BWD_DQ_COOP.name)?;
    ctx.dispatch(&kern, &[q, k, v, grad_o, lse, d_buf, dq], &p, grid)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn dispatch_bwd_dkv_coop(
    ctx: &GpuContext,
    q: &wgpu::Buffer,
    k: &wgpu::Buffer,
    v: &wgpu::Buffer,
    grad_o: &wgpu::Buffer,
    lse: &wgpu::Buffer,
    d_buf: &wgpu::Buffer,
    dk: Option<&wgpu::Buffer>,
    dv: Option<&wgpu::Buffer>,
    cfg: FlashAttnConfig,
) -> Result<()> {
    let bc = pick_outer(ctx, cfg, cfg.n_kv, 256);
    let spec = Spec::new()
        .u32("HD", cfg.head_dim as u32)
        .u32("OUTER", bc)
        .bool("CAUSAL", cfg.causal)
        .bool("OUT_BNHD", cfg.out_bnhd)
        .bool("NEED_DK", dk.is_some())
        .bool("NEED_DV", dv.is_some())
        .f16(true)
        .coop(true)
        .subgroups(true);
    let kern = ctx.kernel(&FLASH_BWD_DKV_COOP, spec)?;
    let p = Params::new().uz(cfg.heads)?.uz(cfg.n_q)?.uz(cfg.n_kv)?.uz(cfg.past_len)?.f(cfg.scale);
    let grid =
        check_grid_2d(ctx, cfg.n_kv.div_ceil(bc as usize), cfg.b * cfg.heads, FLASH_BWD_DKV_COOP.name)?;
    let dummy = ctx.dummy();
    ctx.dispatch(&kern, &[q, k, v, grad_o, lse, d_buf, dk.unwrap_or(dummy), dv.unwrap_or(dummy)], &p, grid)
}
