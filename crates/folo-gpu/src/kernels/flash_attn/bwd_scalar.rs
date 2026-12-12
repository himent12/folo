//! Workgroup-tiled `F32`/`F16` FlashAttention-2 backward kernels (`dQ` and `dK`/`dV`).
//!
//! Uses a 32-wide subgroup shuffle fast path (zero `sh_dot`, zero local arrays, 2 barriers per tile) when
//! `use_subgroups(ctx)` holds, and a portable shared-memory fallback (zero subgroup/cooperative extensions,
//! zero atomics) for WebGPU, `wasm32`, and non-32-wide adapters.

use std::fmt::Write as _;

use super::{
    FlashAttnConfig, GEN_MAX_HD, WGSL_FLASH_HELPERS, check_grid_2d, scalar_x_prelude, vec4_x_prelude,
};
use crate::DType;
use crate::context::GpuContext;
use crate::error::Result;
use crate::kernels::use_subgroups;
use crate::pipeline::{Access, KernelDef, Params, Source, Spec};

const TP: u32 = 4;

use Access::{Read as R, ReadWrite as RW};

static FLASH_BWD_DQ_SCALAR: KernelDef = KernelDef {
    name: "flash_attn_bwd_dq_scalar",
    storage: &[R, R, R, R, R, R, RW],
    source: Source::Generated(gen_bwd_dq_scalar),
};
static FLASH_BWD_DKV_SCALAR: KernelDef = KernelDef {
    name: "flash_attn_bwd_dkv_scalar",
    storage: &[R, R, R, R, R, R, RW, RW],
    source: Source::Generated(gen_bwd_dkv_scalar),
};
static FLASH_BWD_DQ_GEN: KernelDef = KernelDef {
    name: "flash_attn_bwd_dq_gen",
    storage: &[R, R, R, R, R, R, RW],
    source: Source::Generated(gen_bwd_dq_gen),
};
static FLASH_BWD_DKV_GEN: KernelDef = KernelDef {
    name: "flash_attn_bwd_dkv_gen",
    storage: &[R, R, R, R, R, R, RW, RW],
    source: Source::Generated(gen_bwd_dkv_gen),
};

pub(super) static DEFS: &[&KernelDef] =
    &[&FLASH_BWD_DQ_SCALAR, &FLASH_BWD_DKV_SCALAR, &FLASH_BWD_DQ_GEN, &FLASH_BWD_DKV_GEN];

fn clamp_regs(spec: &Spec) -> u32 {
    match spec.get_u32("REGS", 4) {
        1 | 2 | 3 | 4 | 6 | 8 => spec.get_u32("REGS", 4),
        _ => 4,
    }
}

fn clamp_blk(spec: &Spec, key: &str) -> u32 {
    match spec.get_u32(key, 16) {
        16 | 32 => spec.get_u32(key, 16),
        _ => 16,
    }
}

fn pick_regs(hd: usize) -> u32 {
    match (hd / 4).div_ceil(TP as usize) {
        0..=1 => 1,
        2 => 2,
        3 => 3,
        4 => 4,
        5..=6 => 6,
        _ => 8,
    }
}

fn dkv_shared_bytes(sh_d: u32, bq: u32, sg: bool) -> u32 {
    let dot = if sg { 0 } else { 16 * bq * TP * 4 };
    2 * bq * sh_d * 16 + dot + 2 * bq * 4
}

pub(super) fn can_use_dkv_tiled(ctx: &GpuContext, cfg: FlashAttnConfig) -> bool {
    let sh_d = pick_regs(cfg.head_dim) * TP;
    dkv_shared_bytes(sh_d, 16, use_subgroups(ctx)) <= ctx.caps().max_workgroup_storage
}

fn gen_bwd_dq_scalar(spec: &Spec) -> String {
    let regs = clamp_regs(spec);
    let sg = spec.is_subgroups();
    let br = if sg { clamp_blk(spec, "BR") } else { 16 };
    let bc = if sg && regs <= 4 { clamp_blk(spec, "BC") } else { 16 };
    let threads = br * TP;
    let sh_d = regs * TP;
    let kv_len = bc * sh_d;
    let x_f16 = spec.is_f16() && spec.get_bool("X_F16");
    let causal = spec.get_bool("CAUSAL");
    let out_bnhd = spec.get_bool("OUT_BNHD");

    let mut s = String::with_capacity(6144);
    s.push_str(vec4_x_prelude(x_f16));
    s.push_str(WGSL_FLASH_HELPERS);
    let do_off = if out_bnhd { "((bi * n_q + q_row) * heads + hi) * d4" } else { "(bh * n_q + q_row) * d4" };
    let max_k = if causal { format!("min(n_kv, past + min(q0 + {br}u, n_q))") } else { "n_kv".into() };
    let causal_cond = if causal { " && (k_col <= past + q_row)" } else { "" };
    let _ = writeln!(
        s,
        "@group(0) @binding(1) var<storage, read> Q: array<XV>;\n\
         @group(0) @binding(2) var<storage, read> K: array<XV>;\n\
         @group(0) @binding(3) var<storage, read> V: array<XV>;\n\
         @group(0) @binding(4) var<storage, read> DO: array<XV>;\n\
         @group(0) @binding(5) var<storage, read> LSE: array<f32>;\n\
         @group(0) @binding(6) var<storage, read> D: array<f32>;\n\
         @group(0) @binding(7) var<storage, read_write> DQ: array<XV>;"
    );
    if sg {
        let _ = writeln!(
            s,
            "var<workgroup> Ks: array<vec4<f32>, {kv_len}>;\nvar<workgroup> Vs: array<vec4<f32>, {kv_len}>;"
        );
    } else {
        let dot_len = br * bc * TP;
        let _ = writeln!(
            s,
            "var<workgroup> KVs: array<vec4<f32>, {kv_len}>;\nvar<workgroup> sh_dot: array<f32, {dot_len}>;"
        );
    }
    let _ = writeln!(
        s,
        "@compute @workgroup_size({threads})\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) tid: u32) {{\n\
         \x20 let heads = pu(0u); let n_q = pu(1u); let n_kv = pu(2u); let d4 = pu(3u);\n\
         \x20 let past = pu(4u); let scale = pf(5u);\n\
         \x20 let q0 = wid.x * {br}u; let bh = wid.y; let bi = bh / heads; let hi = bh - bi * heads;\n\
         \x20 let r = tid / {TP}u; let tp = tid - r * {TP}u; let q_row = q0 + r;\n\
         \x20 let q_base = bh * n_q * d4; let kv_base = bh * n_kv * d4; let do_row = {do_off};"
    );
    for u in 0..regs {
        let _ = writeln!(
            s,
            "  var q_{u} = vec4<f32>(0.0); var do_{u} = vec4<f32>(0.0); var dq_{u} = vec4<f32>(0.0);\n\
             \x20 if (q_row < n_q && tp + {}u < d4) {{ q_{u} = XVL(Q[q_base + q_row * d4 + tp + {}u]); do_{u} = XVL(DO[do_row + tp + {}u]); }}",
            u * TP,
            u * TP,
            u * TP
        );
    }
    let _ = writeln!(
        s,
        "  var l_i = bitcast<f32>(0xff800000u); var d_i = 0.0;\n\
         \x20 if (q_row < n_q) {{ l_i = LSE[bh * n_q + q_row]; d_i = D[bh * n_q + q_row]; }}\n\
         \x20 let row_ok = (q_row < n_q) && lse_valid(l_i);\n\
         \x20 let max_k = {max_k};\n\
         \x20 for (var k0 = 0u; k0 < max_k; k0 += {bc}u) {{"
    );

    if sg {
        let _ = writeln!(
            s,
            "    for (var idx = tid; idx < {kv_len}u; idx += {threads}u) {{\n\
             \x20     let c = idx / {sh_d}u; let d = idx - c * {sh_d}u; let gk = k0 + c;\n\
             \x20     if (gk < n_kv && d < d4) {{\n\
             \x20       let off = kv_base + gk * d4 + d; Ks[idx] = XVL(K[off]); Vs[idx] = XVL(V[off]);\n\
             \x20     }} else {{ Ks[idx] = vec4<f32>(0.0); Vs[idx] = vec4<f32>(0.0); }}\n\
             \x20   }}\n    workgroupBarrier();\n\
             \x20   for (var c = 0u; c < {bc}u; c += 1u) {{\n\
             \x20     let k_col = k0 + c; let ok = row_ok && (k_col < n_kv){causal_cond};\n\
             \x20     let kb = c * {sh_d}u + tp;\n\
             \x20     var s_acc = 0.0; var dp_acc = 0.0;"
        );
        for u in 0..regs {
            let _ = writeln!(
                s,
                "      let kv_{u} = Ks[kb + {}u]; s_acc += dot(q_{u}, kv_{u}); dp_acc += dot(do_{u}, Vs[kb + {}u]);",
                u * TP,
                u * TP
            );
        }
        let _ = writeln!(
            s,
            "      s_acc += subgroupShuffleXor(s_acc, 1u); s_acc += subgroupShuffleXor(s_acc, 2u);\n\
             \x20     dp_acc += subgroupShuffleXor(dp_acc, 1u); dp_acc += subgroupShuffleXor(dp_acc, 2u);\n\
             \x20     let p = select(0.0, exp(s_acc * scale - l_i), ok);\n\
             \x20     let ds = select(0.0, p * (dp_acc - d_i) * scale, ok);\n\
             \x20     if (ok) {{"
        );
        for u in 0..regs {
            let _ = writeln!(s, "        dq_{u} += ds * kv_{u};");
        }
        let _ = writeln!(s, "      }}\n    }}\n    workgroupBarrier();\n  }}");
    } else {
        let _ = writeln!(
            s,
            "    for (var idx = tid; idx < {kv_len}u; idx += {threads}u) {{\n\
             \x20     let c = idx / {sh_d}u; let d = idx - c * {sh_d}u; let gk = k0 + c;\n\
             \x20     if (gk < n_kv && d < d4) {{ KVs[idx] = XVL(V[kv_base + gk * d4 + d]); }} else {{ KVs[idx] = vec4<f32>(0.0); }}\n\
             \x20   }}\n    workgroupBarrier();\n\
             \x20   for (var c = 0u; c < {bc}u; c += 1u) {{\n      var acc = 0.0; let kb = c * {sh_d}u + tp;"
        );
        for u in 0..regs {
            let _ = writeln!(s, "      acc += dot(do_{u}, KVs[kb + {}u]);", u * TP);
        }
        let _ = writeln!(
            s,
            "      sh_dot[(r * {bc}u + c) * {TP}u + tp] = acc;\n    }}\n    workgroupBarrier();\n\
             \x20   var dp_reg: array<f32, {bc}>;\n\
             \x20   for (var c = 0u; c < {bc}u; c += 1u) {{\n\
             \x20     let db = (r * {bc}u + c) * {TP}u;\n\
             \x20     dp_reg[c] = (sh_dot[db] + sh_dot[db + 1u]) + (sh_dot[db + 2u] + sh_dot[db + 3u]);\n\
             \x20   }}\n    workgroupBarrier();\n\
             \x20   for (var idx = tid; idx < {kv_len}u; idx += {threads}u) {{\n\
             \x20     let c = idx / {sh_d}u; let d = idx - c * {sh_d}u; let gk = k0 + c;\n\
             \x20     if (gk < n_kv && d < d4) {{ KVs[idx] = XVL(K[kv_base + gk * d4 + d]); }} else {{ KVs[idx] = vec4<f32>(0.0); }}\n\
             \x20   }}\n    workgroupBarrier();\n\
             \x20   for (var c = 0u; c < {bc}u; c += 1u) {{\n      var acc = 0.0; let kb = c * {sh_d}u + tp;"
        );
        for u in 0..regs {
            let _ = writeln!(s, "      acc += dot(q_{u}, KVs[kb + {}u]);", u * TP);
        }
        let _ = writeln!(
            s,
            "      sh_dot[(r * {bc}u + c) * {TP}u + tp] = acc;\n    }}\n    workgroupBarrier();\n\
             \x20   for (var c = 0u; c < {bc}u; c += 1u) {{\n\
             \x20     let k_col = k0 + c; let ok = row_ok && (k_col < n_kv){causal_cond};\n\
             \x20     let db = (r * {bc}u + c) * {TP}u;\n\
             \x20     let s_v = ((sh_dot[db] + sh_dot[db + 1u]) + (sh_dot[db + 2u] + sh_dot[db + 3u])) * scale;\n\
             \x20     let p = select(0.0, exp(s_v - l_i), ok);\n\
             \x20     let ds = select(0.0, p * (dp_reg[c] - d_i) * scale, ok); let kb = c * {sh_d}u + tp;\n\
             \x20     if (ok) {{"
        );
        for u in 0..regs {
            let _ = writeln!(s, "        dq_{u} += ds * KVs[kb + {}u];", u * TP);
        }
        let _ = writeln!(s, "      }}\n    }}\n    workgroupBarrier();\n  }}");
    }

    let _ = writeln!(s, "  if (q_row < n_q) {{");
    for u in 0..regs {
        let _ = writeln!(
            s,
            "    if (tp + {}u < d4) {{ DQ[q_base + q_row * d4 + tp + {}u] = XVOUT(dq_{u}); }}",
            u * TP,
            u * TP
        );
    }
    let _ = writeln!(s, "  }}\n}}");
    s
}

fn gen_bwd_dkv_scalar(spec: &Spec) -> String {
    let regs = clamp_regs(spec);
    let sg = spec.is_subgroups();
    let br = if sg { clamp_blk(spec, "BR") } else { 16 };
    let bq = if sg && regs <= 4 { clamp_blk(spec, "BC") } else { 16 };
    let threads = br * TP;
    let sh_d = regs * TP;
    let q_len = bq * sh_d;
    let x_f16 = spec.is_f16() && spec.get_bool("X_F16");
    let causal = spec.get_bool("CAUSAL");
    let out_bnhd = spec.get_bool("OUT_BNHD");
    let need_dk = spec.get_bool("NEED_DK");
    let need_dv = spec.get_bool("NEED_DV");
    let cache_qdo = sg && regs <= 4;

    let mut s = String::with_capacity(6144);
    s.push_str(vec4_x_prelude(x_f16));
    s.push_str(WGSL_FLASH_HELPERS);
    let do_off = if out_bnhd { "((bi * n_q + gq) * heads + hi) * d4" } else { "(bh * n_q + gq) * d4" };
    let q0_start = if causal { "select(0u, k0 - past, k0 > past)" } else { "0u" };
    let causal_cond = if causal { " && (k_row <= past + q_col)" } else { "" };
    let _ = writeln!(
        s,
        "@group(0) @binding(1) var<storage, read> Q: array<XV>;\n\
         @group(0) @binding(2) var<storage, read> K: array<XV>;\n\
         @group(0) @binding(3) var<storage, read> V: array<XV>;\n\
         @group(0) @binding(4) var<storage, read> DO: array<XV>;\n\
         @group(0) @binding(5) var<storage, read> LSE: array<f32>;\n\
         @group(0) @binding(6) var<storage, read> D: array<f32>;\n\
         @group(0) @binding(7) var<storage, read_write> DK: array<XV>;\n\
         @group(0) @binding(8) var<storage, read_write> DV: array<XV>;\n\
         var<workgroup> Qs: array<vec4<f32>, {q_len}>;\n\
         var<workgroup> dOs: array<vec4<f32>, {q_len}>;\n\
         var<workgroup> Ls: array<f32, {bq}>;\n\
         var<workgroup> Ds: array<f32, {bq}>;"
    );
    if !sg {
        let dot_len = br * bq * TP;
        let _ = writeln!(s, "var<workgroup> sh_dot: array<f32, {dot_len}>;");
    }
    let _ = writeln!(
        s,
        "@compute @workgroup_size({threads})\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) tid: u32) {{\n\
         \x20 let heads = pu(0u); let n_q = pu(1u); let n_kv = pu(2u); let d4 = pu(3u);\n\
         \x20 let past = pu(4u); let scale = pf(5u);\n\
         \x20 let k0 = wid.x * {br}u; let bh = wid.y; let bi = bh / heads; let hi = bh - bi * heads;\n\
         \x20 let r = tid / {TP}u; let tp = tid - r * {TP}u; let k_row = k0 + r;\n\
         \x20 let q_base = bh * n_q * d4; let kv_base = bh * n_kv * d4;"
    );
    for u in 0..regs {
        let _ = writeln!(
            s,
            "  var k_{u} = vec4<f32>(0.0); var v_{u} = vec4<f32>(0.0);\n\
             \x20 var dk_{u} = vec4<f32>(0.0); var dv_{u} = vec4<f32>(0.0);\n\
             \x20 if (k_row < n_kv && tp + {}u < d4) {{ let off = kv_base + k_row * d4 + tp + {}u; k_{u} = XVL(K[off]); v_{u} = XVL(V[off]); }}",
            u * TP,
            u * TP
        );
    }
    let _ = writeln!(
        s,
        "  let q0_start = {q0_start};\n\
         \x20 for (var q0 = q0_start; q0 < n_q; q0 += {bq}u) {{\n\
         \x20   for (var idx = tid; idx < {q_len}u; idx += {threads}u) {{\n\
         \x20     let c = idx / {sh_d}u; let d = idx - c * {sh_d}u; let gq = q0 + c;\n\
         \x20     if (gq < n_q && d < d4) {{ Qs[idx] = XVL(Q[q_base + gq * d4 + d]); dOs[idx] = XVL(DO[{do_off} + d]); }}\n\
         \x20     else {{ Qs[idx] = vec4<f32>(0.0); dOs[idx] = vec4<f32>(0.0); }}\n\
         \x20   }}\n\
         \x20   if (tid < {bq}u) {{\n\
         \x20     let gq = q0 + tid;\n\
         \x20     var lv = bitcast<f32>(0xff800000u); var dv_s = 0.0;\n\
         \x20     if (gq < n_q) {{ lv = LSE[bh * n_q + gq]; dv_s = D[bh * n_q + gq]; }}\n\
         \x20     Ls[tid] = lv; Ds[tid] = dv_s;\n\
         \x20   }}\n    workgroupBarrier();"
    );

    if sg {
        let _ = writeln!(
            s,
            "    for (var c = 0u; c < {bq}u; c += 1u) {{\n\
             \x20     let q_col = q0 + c; let l_q = Ls[c];\n\
             \x20     let ok = (k_row < n_kv) && (q_col < n_q) && lse_valid(l_q){causal_cond};\n\
             \x20     let qb = c * {sh_d}u + tp;\n\
             \x20     var s_acc = 0.0; var dp_acc = 0.0;"
        );
        for u in 0..regs {
            if cache_qdo {
                let _ = writeln!(s, "      let qv_{u} = Qs[qb + {}u]; s_acc += dot(k_{u}, qv_{u});", u * TP);
                if need_dk || need_dv {
                    let _ = writeln!(s, "      let dov_{u} = dOs[qb + {}u];", u * TP);
                }
                if need_dk {
                    let _ = writeln!(s, "      dp_acc += dot(v_{u}, dov_{u});");
                }
            } else {
                let _ = writeln!(s, "      s_acc += dot(k_{u}, Qs[qb + {}u]);", u * TP);
                if need_dk {
                    let _ = writeln!(s, "      dp_acc += dot(v_{u}, dOs[qb + {}u]);", u * TP);
                }
            }
        }
        let _ = writeln!(
            s,
            "      s_acc += subgroupShuffleXor(s_acc, 1u); s_acc += subgroupShuffleXor(s_acc, 2u);\n\
             \x20     let p = select(0.0, exp(s_acc * scale - l_q), ok);"
        );
        if need_dv {
            let _ = writeln!(s, "      if (ok) {{");
            for u in 0..regs {
                if cache_qdo {
                    let _ = writeln!(s, "        dv_{u} += p * dov_{u};");
                } else {
                    let _ = writeln!(s, "        dv_{u} += p * dOs[qb + {}u];", u * TP);
                }
            }
            let _ = writeln!(s, "      }}");
        }
        if need_dk {
            let _ = writeln!(
                s,
                "      dp_acc += subgroupShuffleXor(dp_acc, 1u); dp_acc += subgroupShuffleXor(dp_acc, 2u);\n\
                 \x20     let ds = select(0.0, p * (dp_acc - Ds[c]) * scale, ok);\n\
                 \x20     if (ok) {{"
            );
            for u in 0..regs {
                if cache_qdo {
                    let _ = writeln!(s, "        dk_{u} += ds * qv_{u};");
                } else {
                    let _ = writeln!(s, "        dk_{u} += ds * Qs[qb + {}u];", u * TP);
                }
            }
            let _ = writeln!(s, "      }}");
        }
        let _ = writeln!(s, "    }}\n    workgroupBarrier();\n  }}");
    } else {
        let _ = writeln!(
            s,
            "    for (var c = 0u; c < {bq}u; c += 1u) {{\n      var acc = 0.0; let qb = c * {sh_d}u + tp;"
        );
        for u in 0..regs {
            let _ = writeln!(s, "      acc += dot(k_{u}, Qs[qb + {}u]);", u * TP);
        }
        let _ = writeln!(
            s,
            "      sh_dot[(r * {bq}u + c) * {TP}u + tp] = acc;\n    }}\n    workgroupBarrier();\n\
             \x20   var p_reg: array<f32, {bq}>;\n\
             \x20   for (var c = 0u; c < {bq}u; c += 1u) {{\n\
             \x20     let q_col = q0 + c; let l_q = Ls[c];\n\
             \x20     let ok = (k_row < n_kv) && (q_col < n_q) && lse_valid(l_q){causal_cond};\n\
             \x20     let db = (r * {bq}u + c) * {TP}u;\n\
             \x20     let s_v = ((sh_dot[db] + sh_dot[db + 1u]) + (sh_dot[db + 2u] + sh_dot[db + 3u])) * scale;\n\
             \x20     p_reg[c] = select(0.0, exp(s_v - l_q), ok);\n\
             \x20   }}"
        );
        if need_dv {
            let _ = writeln!(
                s,
                "    for (var c = 0u; c < {bq}u; c += 1u) {{\n\
                 \x20     let q_col = q0 + c; let l_q = Ls[c];\n\
                 \x20     let ok = (k_row < n_kv) && (q_col < n_q) && lse_valid(l_q){causal_cond};\n\
                 \x20     if (ok) {{ let p = p_reg[c]; let qb = c * {sh_d}u + tp;"
            );
            for u in 0..regs {
                let _ = writeln!(s, "        dv_{u} += p * dOs[qb + {}u];", u * TP);
            }
            let _ = writeln!(s, "      }}\n    }}");
        }
        if need_dk {
            let _ = writeln!(
                s,
                "    workgroupBarrier();\n\
                 \x20   for (var c = 0u; c < {bq}u; c += 1u) {{\n      var acc = 0.0; let qb = c * {sh_d}u + tp;"
            );
            for u in 0..regs {
                let _ = writeln!(s, "      acc += dot(v_{u}, dOs[qb + {}u]);", u * TP);
            }
            let _ = writeln!(
                s,
                "      sh_dot[(r * {bq}u + c) * {TP}u + tp] = acc;\n    }}\n    workgroupBarrier();\n\
                 \x20   for (var c = 0u; c < {bq}u; c += 1u) {{\n\
                 \x20     let q_col = q0 + c; let l_q = Ls[c];\n\
                 \x20     let ok = (k_row < n_kv) && (q_col < n_q) && lse_valid(l_q){causal_cond};\n\
                 \x20     let db = (r * {bq}u + c) * {TP}u;\n\
                 \x20     let dp = (sh_dot[db] + sh_dot[db + 1u]) + (sh_dot[db + 2u] + sh_dot[db + 3u]);\n\
                 \x20     let ds = select(0.0, p_reg[c] * (dp - Ds[c]) * scale, ok); let qb = c * {sh_d}u + tp;\n\
                 \x20     if (ok) {{"
            );
            for u in 0..regs {
                let _ = writeln!(s, "        dk_{u} += ds * Qs[qb + {}u];", u * TP);
            }
            let _ = writeln!(s, "      }}\n    }}");
        }
        let _ = writeln!(s, "    workgroupBarrier();\n  }}");
    }

    let _ = writeln!(s, "  if (k_row < n_kv) {{");
    for u in 0..regs {
        let _ = writeln!(s, "    if (tp + {}u < d4) {{", u * TP);
        if need_dk {
            let _ = writeln!(s, "      DK[kv_base + k_row * d4 + tp + {}u] = XVOUT(dk_{u});", u * TP);
        }
        if need_dv {
            let _ = writeln!(s, "      DV[kv_base + k_row * d4 + tp + {}u] = XVOUT(dv_{u});", u * TP);
        }
        let _ = writeln!(s, "    }}");
    }
    let _ = writeln!(s, "  }}\n}}");
    s
}

fn gen_bwd_dq_gen(spec: &Spec) -> String {
    let x_f16 = spec.is_f16() && spec.get_bool("X_F16");
    let causal = spec.get_bool("CAUSAL");
    let out_bnhd = spec.get_bool("OUT_BNHD");
    let max_u = (GEN_MAX_HD / 64) as u32;
    let do_off = if out_bnhd { "((bi * n_q + q_row) * heads + hi) * hd" } else { "(bh * n_q + q_row) * hd" };
    let max_k = if causal { "min(n_kv, past + q_row + 1u)" } else { "n_kv" };
    let mut s = String::with_capacity(2048);
    s.push_str(&scalar_x_prelude(x_f16));
    s.push_str(WGSL_FLASH_HELPERS);
    let _ = writeln!(
        s,
        "@group(0) @binding(1) var<storage, read> Q: array<XE>;\n\
         @group(0) @binding(2) var<storage, read> K: array<XE>;\n\
         @group(0) @binding(3) var<storage, read> V: array<XE>;\n\
         @group(0) @binding(4) var<storage, read> DO: array<XE>;\n\
         @group(0) @binding(5) var<storage, read> LSE: array<f32>;\n\
         @group(0) @binding(6) var<storage, read> D: array<f32>;\n\
         @group(0) @binding(7) var<storage, read_write> DQ: array<XE>;\n\
         var<workgroup> sh_a: array<f32, 64>; var<workgroup> sh_b: array<f32, 64>;\n\
         @compute @workgroup_size(64)\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) tid: u32) {{\n\
         \x20 let heads = pu(0u); let n_q = pu(1u); let n_kv = pu(2u); let hd = pu(3u);\n\
         \x20 let past = pu(4u); let scale = pf(5u);\n\
         \x20 let q_row = wid.x; let bh = wid.y; let bi = bh / heads; let hi = bh - bi * heads;\n\
         \x20 let q_off = (bh * n_q + q_row) * hd; let do_off = {do_off}; let kv_base = bh * n_kv * hd;\n\
         \x20 let l_i = LSE[bh * n_q + q_row]; let d_i = D[bh * n_q + q_row];\n\
         \x20 let row_ok = lse_valid(l_i);\n\
         \x20 var q_reg: array<f32, {max_u}>; var do_reg: array<f32, {max_u}>; var dq_acc: array<f32, {max_u}>;\n\
         \x20 for (var u = 0u; u < {max_u}u; u += 1u) {{\n\
         \x20   let d = tid + u * 64u; dq_acc[u] = 0.0;\n\
         \x20   if (d < hd) {{ q_reg[u] = XL(Q[q_off + d]); do_reg[u] = XL(DO[do_off + d]); }} else {{ q_reg[u] = 0.0; do_reg[u] = 0.0; }}\n\
         \x20 }}\n\
         \x20 let max_k = {max_k};\n\
         \x20 for (var k = 0u; k < max_k; k += 1u) {{\n\
         \x20   let ko = kv_base + k * hd; var a = 0.0; var b = 0.0;\n\
         \x20   for (var u = 0u; u < {max_u}u; u += 1u) {{\n\
         \x20     let d = tid + u * 64u;\n\
         \x20     if (d < hd) {{ a += q_reg[u] * XL(K[ko + d]); b += do_reg[u] * XL(V[ko + d]); }}\n\
         \x20   }}\n\
         \x20   sh_a[tid] = a; sh_b[tid] = b; workgroupBarrier();\n\
         \x20   for (var st = 32u; st > 0u; st >>= 1u) {{\n\
         \x20     if (tid < st) {{ sh_a[tid] += sh_a[tid + st]; sh_b[tid] += sh_b[tid + st]; }}\n\
         \x20     workgroupBarrier();\n\
         \x20   }}\n\
         \x20   let p = select(0.0, exp(sh_a[0] * scale - l_i), row_ok);\n\
         \x20   let ds = select(0.0, p * (sh_b[0] - d_i) * scale, row_ok);\n\
         \x20   if (row_ok) {{\n\
         \x20     for (var u = 0u; u < {max_u}u; u += 1u) {{\n\
         \x20       let d = tid + u * 64u; if (d < hd) {{ dq_acc[u] += ds * XL(K[ko + d]); }}\n\
         \x20     }}\n\
         \x20   }}\n    workgroupBarrier();\n  }}\n\
         \x20 for (var u = 0u; u < {max_u}u; u += 1u) {{\n\
         \x20   let d = tid + u * 64u; if (d < hd) {{ DQ[q_off + d] = XOUT(dq_acc[u]); }}\n\
         \x20 }}\n}}"
    );
    s
}

fn gen_bwd_dkv_gen(spec: &Spec) -> String {
    let x_f16 = spec.is_f16() && spec.get_bool("X_F16");
    let causal = spec.get_bool("CAUSAL");
    let out_bnhd = spec.get_bool("OUT_BNHD");
    let need_dk = spec.get_bool("NEED_DK");
    let need_dv = spec.get_bool("NEED_DV");
    let max_u = (GEN_MAX_HD / 64) as u32;
    let do_off = if out_bnhd { "((bi * n_q + q) * heads + hi) * hd" } else { "(bh * n_q + q) * hd" };
    let q_start = if causal { "select(0u, k_row - past, k_row > past)" } else { "0u" };
    let mut s = String::with_capacity(2048);
    s.push_str(&scalar_x_prelude(x_f16));
    s.push_str(WGSL_FLASH_HELPERS);
    let _ = writeln!(
        s,
        "@group(0) @binding(1) var<storage, read> Q: array<XE>;\n\
         @group(0) @binding(2) var<storage, read> K: array<XE>;\n\
         @group(0) @binding(3) var<storage, read> V: array<XE>;\n\
         @group(0) @binding(4) var<storage, read> DO: array<XE>;\n\
         @group(0) @binding(5) var<storage, read> LSE: array<f32>;\n\
         @group(0) @binding(6) var<storage, read> D: array<f32>;\n\
         @group(0) @binding(7) var<storage, read_write> DK: array<XE>;\n\
         @group(0) @binding(8) var<storage, read_write> DV: array<XE>;\n\
         var<workgroup> sh_a: array<f32, 64>; var<workgroup> sh_b: array<f32, 64>;\n\
         @compute @workgroup_size(64)\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) tid: u32) {{\n\
         \x20 let heads = pu(0u); let n_q = pu(1u); let n_kv = pu(2u); let hd = pu(3u);\n\
         \x20 let past = pu(4u); let scale = pf(5u);\n\
         \x20 let k_row = wid.x; let bh = wid.y; let bi = bh / heads; let hi = bh - bi * heads;\n\
         \x20 let q_base = bh * n_q * hd; let ko = (bh * n_kv + k_row) * hd;\n\
         \x20 var k_reg: array<f32, {max_u}>; var v_reg: array<f32, {max_u}>;\n\
         \x20 var dk_acc: array<f32, {max_u}>; var dv_acc: array<f32, {max_u}>;\n\
         \x20 for (var u = 0u; u < {max_u}u; u += 1u) {{\n\
         \x20   let d = tid + u * 64u; dk_acc[u] = 0.0; dv_acc[u] = 0.0;\n\
         \x20   if (d < hd) {{ k_reg[u] = XL(K[ko + d]); v_reg[u] = XL(V[ko + d]); }} else {{ k_reg[u] = 0.0; v_reg[u] = 0.0; }}\n\
         \x20 }}\n\
         \x20 for (var q = {q_start}; q < n_q; q += 1u) {{\n\
         \x20   let l_q = LSE[bh * n_q + q]; let d_q = D[bh * n_q + q];\n\
         \x20   let qo = q_base + q * hd; let doo = {do_off};\n\
         \x20   var a = 0.0; var b = 0.0;\n\
         \x20   for (var u = 0u; u < {max_u}u; u += 1u) {{\n\
         \x20     let d = tid + u * 64u;\n\
         \x20     if (d < hd) {{ a += k_reg[u] * XL(Q[qo + d]); b += v_reg[u] * XL(DO[doo + d]); }}\n\
         \x20   }}\n\
         \x20   sh_a[tid] = a; sh_b[tid] = b; workgroupBarrier();\n\
         \x20   for (var st = 32u; st > 0u; st >>= 1u) {{\n\
         \x20     if (tid < st) {{ sh_a[tid] += sh_a[tid + st]; sh_b[tid] += sh_b[tid + st]; }}\n\
         \x20     workgroupBarrier();\n\
         \x20   }}\n\
         \x20   let q_ok = lse_valid(l_q);\n\
         \x20   let p = select(0.0, exp(sh_a[0] * scale - l_q), q_ok);\n\
         \x20   let ds = select(0.0, p * (sh_b[0] - d_q) * scale, q_ok);\n\
         \x20   if (q_ok) {{\n\
         \x20     for (var u = 0u; u < {max_u}u; u += 1u) {{\n\
         \x20       let d = tid + u * 64u;\n\
         \x20       if (d < hd) {{"
    );
    if need_dk {
        let _ = writeln!(s, "          dk_acc[u] += ds * XL(Q[qo + d]);");
    }
    if need_dv {
        let _ = writeln!(s, "          dv_acc[u] += p * XL(DO[doo + d]);");
    }
    let _ = writeln!(
        s,
        "        }}\n      }}\n    }}\n    workgroupBarrier();\n  }}\n\
         \x20 for (var u = 0u; u < {max_u}u; u += 1u) {{\n\
         \x20   let d = tid + u * 64u; if (d < hd) {{"
    );
    if need_dk {
        let _ = writeln!(s, "      DK[ko + d] = XOUT(dk_acc[u]);");
    }
    if need_dv {
        let _ = writeln!(s, "      DV[ko + d] = XOUT(dv_acc[u]);");
    }
    let _ = writeln!(s, "    }}\n  }}\n}}");
    s
}

#[allow(clippy::too_many_arguments)]
pub(super) fn dispatch_bwd_dq_scalar(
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
    let sg = use_subgroups(ctx);
    let regs = pick_regs(cfg.head_dim);
    let br = if sg && cfg.n_q > 128 { 32u32 } else { 16u32 };
    let bc = if sg && regs <= 4 { 32u32 } else { 16u32 };
    let x_f16 = cfg.dtype == DType::F16;
    let spec = Spec::new()
        .u32("REGS", regs)
        .u32("BR", br)
        .u32("BC", bc)
        .bool("X_F16", x_f16)
        .bool("CAUSAL", cfg.causal)
        .bool("OUT_BNHD", cfg.out_bnhd)
        .f16(x_f16)
        .subgroups(sg);
    let kern = ctx.kernel(&FLASH_BWD_DQ_SCALAR, spec)?;
    let p = Params::new()
        .uz(cfg.heads)?
        .uz(cfg.n_q)?
        .uz(cfg.n_kv)?
        .uz(cfg.head_dim / 4)?
        .uz(cfg.past_len)?
        .f(cfg.scale);
    let grid =
        check_grid_2d(ctx, cfg.n_q.div_ceil(br as usize), cfg.b * cfg.heads, FLASH_BWD_DQ_SCALAR.name)?;
    ctx.dispatch(&kern, &[q, k, v, grad_o, lse, d_buf, dq], &p, grid)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn dispatch_bwd_dkv_scalar(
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
    let sg = use_subgroups(ctx);
    let regs = pick_regs(cfg.head_dim);
    let br = if sg && cfg.n_kv > 128 { 32u32 } else { 16u32 };
    let bq = if sg && regs <= 4 && dkv_shared_bytes(regs * TP, 32, true) <= ctx.caps().max_workgroup_storage {
        32u32
    } else {
        16u32
    };
    let x_f16 = cfg.dtype == DType::F16;
    let spec = Spec::new()
        .u32("REGS", regs)
        .u32("BR", br)
        .u32("BC", bq)
        .bool("X_F16", x_f16)
        .bool("CAUSAL", cfg.causal)
        .bool("OUT_BNHD", cfg.out_bnhd)
        .bool("NEED_DK", dk.is_some())
        .bool("NEED_DV", dv.is_some())
        .f16(x_f16)
        .subgroups(sg);
    let kern = ctx.kernel(&FLASH_BWD_DKV_SCALAR, spec)?;
    let p = Params::new()
        .uz(cfg.heads)?
        .uz(cfg.n_q)?
        .uz(cfg.n_kv)?
        .uz(cfg.head_dim / 4)?
        .uz(cfg.past_len)?
        .f(cfg.scale);
    let grid =
        check_grid_2d(ctx, cfg.n_kv.div_ceil(br as usize), cfg.b * cfg.heads, FLASH_BWD_DKV_SCALAR.name)?;
    let dummy = ctx.dummy();
    ctx.dispatch(&kern, &[q, k, v, grad_o, lse, d_buf, dk.unwrap_or(dummy), dv.unwrap_or(dummy)], &p, grid)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn dispatch_bwd_dq_gen(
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
    let x_f16 = cfg.dtype == DType::F16;
    let spec =
        Spec::new().bool("X_F16", x_f16).bool("CAUSAL", cfg.causal).bool("OUT_BNHD", cfg.out_bnhd).f16(x_f16);
    let kern = ctx.kernel(&FLASH_BWD_DQ_GEN, spec)?;
    let p = Params::new()
        .uz(cfg.heads)?
        .uz(cfg.n_q)?
        .uz(cfg.n_kv)?
        .uz(cfg.head_dim)?
        .uz(cfg.past_len)?
        .f(cfg.scale);
    let grid = check_grid_2d(ctx, cfg.n_q, cfg.b * cfg.heads, FLASH_BWD_DQ_GEN.name)?;
    ctx.dispatch(&kern, &[q, k, v, grad_o, lse, d_buf, dq], &p, grid)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn dispatch_bwd_dkv_gen(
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
    let x_f16 = cfg.dtype == DType::F16;
    let spec = Spec::new()
        .bool("X_F16", x_f16)
        .bool("CAUSAL", cfg.causal)
        .bool("OUT_BNHD", cfg.out_bnhd)
        .bool("NEED_DK", dk.is_some())
        .bool("NEED_DV", dv.is_some())
        .f16(x_f16);
    let kern = ctx.kernel(&FLASH_BWD_DKV_GEN, spec)?;
    let p = Params::new()
        .uz(cfg.heads)?
        .uz(cfg.n_q)?
        .uz(cfg.n_kv)?
        .uz(cfg.head_dim)?
        .uz(cfg.past_len)?
        .f(cfg.scale);
    let grid = check_grid_2d(ctx, cfg.n_kv, cfg.b * cfg.heads, FLASH_BWD_DKV_GEN.name)?;
    let dummy = ctx.dummy();
    ctx.dispatch(&kern, &[q, k, v, grad_o, lse, d_buf, dk.unwrap_or(dummy), dv.unwrap_or(dummy)], &p, grid)
}
