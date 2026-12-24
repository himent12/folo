//! Workgroup-tiled `F32`/`F16` FlashAttention forward kernels (32-wide subgroup shuffle fast path +
//! portable shared-memory fallback; `<= 16 KiB` shared memory; runs on Vulkan, DX12, Metal, WebGPU, and `wasm32`).
//!
//! - `flash_attn_fwd_scalar[_lse]`: `vec4` tiled path for `hd % 4 == 0 && hd <= 128` (`TP = 4` threads per
//!   query row, `BR = 16` for `N_q <= 128` and `BR = 32` for `N_q > 128`; `BC = 32` on 32-wide subgroups
//!   for `hd <= 64`, `BC = 16` otherwise; unrolled scalar-register accumulators with zero local arrays).
//! - `flash_attn_fwd_gen[_lse]`: general streaming fallback for any `hd <= 1024` (including non-4-aligned dims).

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

static FLASH_FWD_SCALAR: KernelDef = KernelDef {
    name: "flash_attn_fwd_scalar",
    storage: &[R, R, R, RW],
    source: Source::Generated(|s| gen_fwd_scalar(s, false)),
};
static FLASH_FWD_SCALAR_LSE: KernelDef = KernelDef {
    name: "flash_attn_fwd_scalar_lse",
    storage: &[R, R, R, RW, RW],
    source: Source::Generated(|s| gen_fwd_scalar(s, true)),
};
static FLASH_FWD_GEN: KernelDef = KernelDef {
    name: "flash_attn_fwd_gen",
    storage: &[R, R, R, RW],
    source: Source::Generated(|s| gen_fwd_gen(s, false)),
};
static FLASH_FWD_GEN_LSE: KernelDef = KernelDef {
    name: "flash_attn_fwd_gen_lse",
    storage: &[R, R, R, RW, RW],
    source: Source::Generated(|s| gen_fwd_gen(s, true)),
};

pub(super) static DEFS: &[&KernelDef] =
    &[&FLASH_FWD_SCALAR, &FLASH_FWD_SCALAR_LSE, &FLASH_FWD_GEN, &FLASH_FWD_GEN_LSE];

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

fn gen_fwd_scalar(spec: &Spec, save_lse: bool) -> String {
    let regs = clamp_regs(spec);
    let br = clamp_blk(spec, "BR");
    let sg = spec.is_subgroups();
    let bc = if sg && regs <= 4 { clamp_blk(spec, "BC") } else { 16 };
    let threads = br * TP;
    let sh_d = regs * TP;
    let separate_kv = sg || regs <= 4;
    let x_f16 = spec.is_f16() && spec.get_bool("X_F16");
    let causal = spec.get_bool("CAUSAL");
    let out_bnhd = spec.get_bool("OUT_BNHD");

    let mut s = String::with_capacity(6144);
    s.push_str(vec4_x_prelude(x_f16));
    s.push_str(WGSL_FLASH_HELPERS);
    let _ = writeln!(
        s,
        "@group(0) @binding(1) var<storage, read> Q: array<XV>;\n\
         @group(0) @binding(2) var<storage, read> K: array<XV>;\n\
         @group(0) @binding(3) var<storage, read> V: array<XV>;\n\
         @group(0) @binding(4) var<storage, read_write> O: array<XV>;"
    );
    if save_lse {
        let _ = writeln!(s, "@group(0) @binding(5) var<storage, read_write> LSE: array<f32>;");
    }
    let kv_len = bc * sh_d;
    if separate_kv {
        let _ = writeln!(
            s,
            "var<workgroup> Ks: array<vec4<f32>, {kv_len}>;\nvar<workgroup> Vs: array<vec4<f32>, {kv_len}>;"
        );
    } else {
        let _ = writeln!(s, "var<workgroup> KVs: array<vec4<f32>, {kv_len}>;");
    }
    if !sg {
        let dot_len = br * bc * TP;
        let _ = writeln!(s, "var<workgroup> sh_dot: array<f32, {dot_len}>;");
    }
    let _ = writeln!(
        s,
        "@compute @workgroup_size({threads})\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) tid: u32) {{\n\
         \x20 let heads = pu(0u); let n_q = pu(1u); let n_kv = pu(2u); let d4 = pu(3u);\n\
         \x20 let past = pu(4u); let scale = pf(5u);\n\
         \x20 let q0 = wid.x * {br}u; let bh = wid.y; let bi = bh / heads; let hi = bh - bi * heads;\n\
         \x20 let r = tid / {TP}u; let tp = tid - r * {TP}u; let q_row = q0 + r;\n\
         \x20 let q_base = bh * n_q * d4; let kv_base = bh * n_kv * d4;"
    );
    for u in 0..regs {
        let _ = writeln!(
            s,
            "  var q_{u} = vec4<f32>(0.0); var o_{u} = vec4<f32>(0.0);\n\
             \x20 if (q_row < n_q && tp + {}u < d4) {{ q_{u} = XVL(Q[q_base + q_row * d4 + tp + {}u]); }}",
            u * TP,
            u * TP
        );
    }
    let _ = writeln!(s, "  var has_m = false; var m_i = 0.0; var l_i = 0.0;");
    if causal {
        let _ = writeln!(s, "  let max_k = min(n_kv, past + min(q0 + {br}u, n_q));");
    } else {
        let _ = writeln!(s, "  let max_k = n_kv;");
    }

    let k_arr = if separate_kv { "Ks" } else { "KVs" };
    let v_arr = if separate_kv { "Vs" } else { "KVs" };
    let causal_cond = if causal { " && (k_col <= past + q_row)" } else { "" };
    let _ = writeln!(s, "  for (var k0 = 0u; k0 < max_k; k0 += {bc}u) {{");
    if separate_kv {
        let _ = writeln!(
            s,
            "    for (var idx = tid; idx < {kv_len}u; idx += {threads}u) {{\n\
             \x20     let c = idx / {sh_d}u; let d = idx - c * {sh_d}u; let gk = k0 + c;\n\
             \x20     if (gk < n_kv && d < d4) {{\n\
             \x20       let off = kv_base + gk * d4 + d;\n\
             \x20       Ks[idx] = XVL(K[off]); Vs[idx] = XVL(V[off]);\n\
             \x20     }} else {{ Ks[idx] = vec4<f32>(0.0); Vs[idx] = vec4<f32>(0.0); }}\n\
             \x20   }}\n    workgroupBarrier();"
        );
    } else {
        let _ = writeln!(
            s,
            "    for (var idx = tid; idx < {kv_len}u; idx += {threads}u) {{\n\
             \x20     let c = idx / {sh_d}u; let d = idx - c * {sh_d}u; let gk = k0 + c;\n\
             \x20     if (gk < n_kv && d < d4) {{ KVs[idx] = XVL(K[kv_base + gk * d4 + d]); }} else {{ KVs[idx] = vec4<f32>(0.0); }}\n\
             \x20   }}\n    workgroupBarrier();"
        );
    }

    if sg {
        // Process 8 keys per online-softmax chunk in pure scalar registers (zero local arrays, zero extra barriers).
        let _ = writeln!(s, "    for (var c0 = 0u; c0 < {bc}u; c0 += 8u) {{");
        let _ = writeln!(s, "      var has_blk = false; var m_blk = 0.0; var blk_nan = false;");
        for k in 0..8u32 {
            let _ = writeln!(s, "      var s_{k} = 0.0; {{ let kb = (c0 + {k}u) * {sh_d}u + tp;");
            for u in 0..regs {
                let _ = writeln!(s, "        s_{k} += dot(q_{u}, Ks[kb + {}u]);", u * TP);
            }
            let _ = writeln!(
                s,
                "      }}\n\
                 \x20     s_{k} += subgroupShuffleXor(s_{k}, 1u); s_{k} += subgroupShuffleXor(s_{k}, 2u);\n\
                 \x20     {{ let k_col = k0 + c0 + {k}u; let ok = (k_col < n_kv){causal_cond};\n\
                 \x20       let sv = s_{k} * scale; s_{k} = select(0.0, sv, ok);\n\
                 \x20       if (ok) {{ if (isnan1(sv)) {{ blk_nan = true; has_blk = true; }} else if (!has_blk) {{ m_blk = sv; has_blk = true; }} else {{ m_blk = max(m_blk, sv); }} }}\n      }}"
            );
        }
        let _ = writeln!(
            s,
            "      if (blk_nan) {{ m_blk = qnan_f(); }}\n\
             \x20     let m_new = select(m_i, select(m_blk, max_nan(m_i, m_blk), has_m), has_blk);\n\
             \x20     let m_i_neginf = !has_m || (bitcast<u32>(m_i) == 0xff800000u);\n\
             \x20     let alpha = select(1.0, select(exp(select(m_new, m_i, !m_i_neginf) - m_new), 0.0, m_i_neginf), has_blk);\n\
             \x20     let m_new_nan = isnan1(m_new);"
        );
        for u in 0..regs {
            let _ = writeln!(s, "      o_{u} *= alpha;");
        }
        let _ = writeln!(s, "      var l_blk = 0.0;");
        for k in 0..8u32 {
            let _ = writeln!(
                s,
                "      {{ let k_col = k0 + c0 + {k}u; let ok = (k_col < n_kv){causal_cond};\n\
                 \x20       let valid_p = has_blk && ok && (m_new_nan || bitcast<u32>(s_{k}) != 0xff800000u);\n\
                 \x20       let p = select(0.0, exp(select(m_new, s_{k}, valid_p) - m_new), valid_p); l_blk += p;\n\
                 \x20       if (valid_p) {{ let vb = (c0 + {k}u) * {sh_d}u + tp;"
            );
            for u in 0..regs {
                let _ = writeln!(s, "          o_{u} += p * Vs[vb + {}u];", u * TP);
            }
            let _ = writeln!(s, "        }}\n      }}");
        }
        let _ =
            writeln!(s, "      l_i = l_i * alpha + l_blk; m_i = m_new; has_m = has_m || has_blk;\n    }}");
        let _ = writeln!(s, "    workgroupBarrier();\n  }}");
    } else {
        // Portable shared-memory fallback (no subgroup extensions).
        let _ = writeln!(
            s,
            "    for (var c = 0u; c < {bc}u; c += 1u) {{\n      var acc = 0.0; let kb = c * {sh_d}u + tp;"
        );
        for u in 0..regs {
            let _ = writeln!(s, "      acc += dot(q_{u}, {k_arr}[kb + {}u]);", u * TP);
        }
        let _ =
            writeln!(s, "      sh_dot[(r * {bc}u + c) * {TP}u + tp] = acc;\n    }}\n    workgroupBarrier();");
        if !separate_kv {
            let _ = writeln!(
                s,
                "    for (var idx = tid; idx < {kv_len}u; idx += {threads}u) {{\n\
                 \x20     let c = idx / {sh_d}u; let d = idx - c * {sh_d}u; let gk = k0 + c;\n\
                 \x20     if (gk < n_kv && d < d4) {{ KVs[idx] = XVL(V[kv_base + gk * d4 + d]); }} else {{ KVs[idx] = vec4<f32>(0.0); }}\n\
                 \x20   }}\n    workgroupBarrier();"
            );
        }
        let _ = writeln!(
            s,
            "    var sc: array<f32, {bc}>; var has_blk = false; var m_blk = 0.0; var blk_nan = false;\n\
             \x20   for (var c = 0u; c < {bc}u; c += 1u) {{\n\
             \x20     let k_col = k0 + c; let ok = (k_col < n_kv){causal_cond};\n\
             \x20     let db = (r * {bc}u + c) * {TP}u;\n\
             \x20     let s_v = ((sh_dot[db] + sh_dot[db + 1u]) + (sh_dot[db + 2u] + sh_dot[db + 3u])) * scale;\n\
             \x20     sc[c] = select(0.0, s_v, ok);\n\
             \x20     if (ok) {{ if (isnan1(s_v)) {{ blk_nan = true; has_blk = true; }} else if (!has_blk) {{ m_blk = s_v; has_blk = true; }} else {{ m_blk = max(m_blk, s_v); }} }}\n\
             \x20   }}\n\
             \x20   if (blk_nan) {{ m_blk = qnan_f(); }}\n\
             \x20   let m_new = select(m_i, select(m_blk, max_nan(m_i, m_blk), has_m), has_blk);\n\
             \x20   let m_i_neginf = !has_m || (bitcast<u32>(m_i) == 0xff800000u);\n\
             \x20   let alpha = select(1.0, select(exp(select(m_new, m_i, !m_i_neginf) - m_new), 0.0, m_i_neginf), has_blk);\n\
             \x20   let m_new_nan = isnan1(m_new);"
        );
        for u in 0..regs {
            let _ = writeln!(s, "    o_{u} *= alpha;");
        }
        let _ = writeln!(
            s,
            "    var l_blk = 0.0;\n\
             \x20   for (var c = 0u; c < {bc}u; c += 1u) {{\n\
             \x20     let k_col = k0 + c; let ok = (k_col < n_kv){causal_cond};\n\
             \x20     let valid_p = has_blk && ok && (m_new_nan || bitcast<u32>(sc[c]) != 0xff800000u);\n\
             \x20     let p = select(0.0, exp(select(m_new, sc[c], valid_p) - m_new), valid_p);\n\
             \x20     l_blk += p; if (valid_p) {{ let vb = c * {sh_d}u + tp;"
        );
        for u in 0..regs {
            let _ = writeln!(s, "        o_{u} += p * {v_arr}[vb + {}u];", u * TP);
        }
        let _ = writeln!(
            s,
            "      }}\n    }}\n    l_i = l_i * alpha + l_blk; m_i = m_new; has_m = has_m || has_blk;\n    workgroupBarrier();\n  }}"
        );
    }

    let o_off = if out_bnhd { "((bi * n_q + q_row) * heads + hi) * d4" } else { "(bh * n_q + q_row) * d4" };
    let _ = writeln!(
        s,
        "  if (q_row < n_q) {{\n    let empty = (bitcast<u32>(l_i) & 0x7fffffffu) == 0u;\n    let inv_l = select(1.0 / l_i, 0.0, empty); let o_row = {o_off};"
    );
    for u in 0..regs {
        let _ = writeln!(
            s,
            "    if (tp + {}u < d4) {{ O[o_row + tp + {}u] = XVOUT(o_{u} * inv_l); }}",
            u * TP,
            u * TP
        );
    }
    if save_lse {
        let _ = writeln!(
            s,
            "    if (tp == 0u) {{ if (empty) {{ LSE[bh * n_q + q_row] = neg_inf_f(); }} else {{ LSE[bh * n_q + q_row] = m_i + log(l_i); }} }}"
        );
    }
    let _ = writeln!(s, "  }}\n}}");
    s
}

/// General streaming scalar FlashAttention forward (1 workgroup of 64 threads per query row, arbitrary `hd <= 1024`).
fn gen_fwd_gen(spec: &Spec, save_lse: bool) -> String {
    let x_f16 = spec.is_f16() && spec.get_bool("X_F16");
    let causal = spec.get_bool("CAUSAL");
    let out_bnhd = spec.get_bool("OUT_BNHD");
    let max_u = (GEN_MAX_HD / 64) as u32;

    let mut s = String::with_capacity(2048);
    s.push_str(&scalar_x_prelude(x_f16));
    s.push_str(WGSL_FLASH_HELPERS);
    let _ = writeln!(
        s,
        "@group(0) @binding(1) var<storage, read> Q: array<XE>;\n\
         @group(0) @binding(2) var<storage, read> K: array<XE>;\n\
         @group(0) @binding(3) var<storage, read> V: array<XE>;\n\
         @group(0) @binding(4) var<storage, read_write> O: array<XE>;"
    );
    if save_lse {
        let _ = writeln!(s, "@group(0) @binding(5) var<storage, read_write> LSE: array<f32>;");
    }
    let o_off = if out_bnhd { "((bi * n_q + q_row) * heads + hi) * hd" } else { "(bh * n_q + q_row) * hd" };
    let max_k = if causal { "min(n_kv, past + q_row + 1u)" } else { "n_kv" };
    let _ = writeln!(
        s,
        "var<workgroup> sh: array<f32, 64>;\n\
         @compute @workgroup_size(64)\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) tid: u32) {{\n\
         \x20 let heads = pu(0u); let n_q = pu(1u); let n_kv = pu(2u); let hd = pu(3u);\n\
         \x20 let past = pu(4u); let scale = pf(5u);\n\
         \x20 let q_row = wid.x; let bh = wid.y; let bi = bh / heads; let hi = bh - bi * heads;\n\
         \x20 let q_row_off = (bh * n_q + q_row) * hd; let kv_base = bh * n_kv * hd;\n\
         \x20 var q_reg: array<f32, {max_u}>; var o_acc: array<f32, {max_u}>;\n\
         \x20 for (var u = 0u; u < {max_u}u; u += 1u) {{\n\
         \x20   let d = tid + u * 64u; o_acc[u] = 0.0;\n\
         \x20   if (d < hd) {{ q_reg[u] = XL(Q[q_row_off + d]); }} else {{ q_reg[u] = 0.0; }}\n\
         \x20 }}\n\
         \x20 var has_m = false; var m_i = 0.0; var l_i = 0.0;\n\
         \x20 let max_k = {max_k};\n\
         \x20 for (var k = 0u; k < max_k; k += 1u) {{\n\
         \x20   let k_off = kv_base + k * hd;\n\
         \x20   var acc = 0.0;\n\
         \x20   for (var u = 0u; u < {max_u}u; u += 1u) {{\n\
         \x20     let d = tid + u * 64u; if (d < hd) {{ acc += q_reg[u] * XL(K[k_off + d]); }}\n\
         \x20   }}\n\
         \x20   sh[tid] = acc; workgroupBarrier();\n\
         \x20   for (var st = 32u; st > 0u; st >>= 1u) {{\n\
         \x20     if (tid < st) {{ sh[tid] += sh[tid + st]; }}\n\
         \x20     workgroupBarrier();\n\
         \x20   }}\n\
         \x20   let sc = sh[0] * scale;\n\
         \x20   let m_new = select(sc, max_nan(m_i, sc), has_m);\n\
         \x20   let m_i_neginf = !has_m || (bitcast<u32>(m_i) == 0xff800000u);\n\
         \x20   let alpha = select(exp(select(m_new, m_i, !m_i_neginf) - m_new), 0.0, m_i_neginf);\n\
         \x20   let valid_p = isnan1(m_new) || (bitcast<u32>(sc) != 0xff800000u);\n\
         \x20   let p = select(0.0, exp(select(m_new, sc, valid_p) - m_new), valid_p);\n\
         \x20   l_i = l_i * alpha + p; m_i = m_new; has_m = true;\n\
         \x20   for (var u = 0u; u < {max_u}u; u += 1u) {{\n\
         \x20     let d = tid + u * 64u;\n\
         \x20     if (d < hd) {{ o_acc[u] = o_acc[u] * alpha + p * XL(V[k_off + d]); }}\n\
         \x20   }}\n    workgroupBarrier();\n  }}\n\
         \x20 let empty = (bitcast<u32>(l_i) & 0x7fffffffu) == 0u;\n\
         \x20 let inv_l = select(1.0 / l_i, 0.0, empty); let o_row = {o_off};\n\
         \x20 for (var u = 0u; u < {max_u}u; u += 1u) {{\n\
         \x20   let d = tid + u * 64u; if (d < hd) {{ O[o_row + d] = XOUT(o_acc[u] * inv_l); }}\n\
         \x20 }}"
    );
    if save_lse {
        let _ = writeln!(
            s,
            "  if (tid == 0u) {{ if (empty) {{ LSE[bh * n_q + q_row] = neg_inf_f(); }} else {{ LSE[bh * n_q + q_row] = m_i + log(l_i); }} }}"
        );
    }
    let _ = writeln!(s, "}}");
    s
}

pub(super) fn dispatch_fwd_scalar(
    ctx: &GpuContext,
    q: &wgpu::Buffer,
    k: &wgpu::Buffer,
    v: &wgpu::Buffer,
    o: &wgpu::Buffer,
    lse: Option<&wgpu::Buffer>,
    cfg: FlashAttnConfig,
) -> Result<()> {
    let sg = use_subgroups(ctx);
    let regs = pick_regs(cfg.head_dim);
    let br = if cfg.n_q <= 128 { 16u32 } else { 32u32 };
    let bc = if sg && regs <= 4 { 32u32 } else { 16u32 };
    let def = if lse.is_some() { &FLASH_FWD_SCALAR_LSE } else { &FLASH_FWD_SCALAR };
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
    let kern = ctx.kernel(def, spec)?;
    let p = Params::new()
        .uz(cfg.heads)?
        .uz(cfg.n_q)?
        .uz(cfg.n_kv)?
        .uz(cfg.head_dim / 4)?
        .uz(cfg.past_len)?
        .f(cfg.scale);
    let grid = check_grid_2d(ctx, cfg.n_q.div_ceil(br as usize), cfg.b * cfg.heads, def.name)?;
    if let Some(l) = lse {
        ctx.dispatch(&kern, &[q, k, v, o, l], &p, grid)
    } else {
        ctx.dispatch(&kern, &[q, k, v, o], &p, grid)
    }
}

pub(super) fn dispatch_fwd_gen(
    ctx: &GpuContext,
    q: &wgpu::Buffer,
    k: &wgpu::Buffer,
    v: &wgpu::Buffer,
    o: &wgpu::Buffer,
    lse: Option<&wgpu::Buffer>,
    cfg: FlashAttnConfig,
) -> Result<()> {
    let def = if lse.is_some() { &FLASH_FWD_GEN_LSE } else { &FLASH_FWD_GEN };
    let x_f16 = cfg.dtype == DType::F16;
    let spec =
        Spec::new().bool("X_F16", x_f16).bool("CAUSAL", cfg.causal).bool("OUT_BNHD", cfg.out_bnhd).f16(x_f16);
    let kern = ctx.kernel(def, spec)?;
    let p = Params::new()
        .uz(cfg.heads)?
        .uz(cfg.n_q)?
        .uz(cfg.n_kv)?
        .uz(cfg.head_dim)?
        .uz(cfg.past_len)?
        .f(cfg.scale);
    let grid = check_grid_2d(ctx, cfg.n_q, cfg.b * cfg.heads, def.name)?;
    if let Some(l) = lse {
        ctx.dispatch(&kern, &[q, k, v, o, l], &p, grid)
    } else {
        ctx.dispatch(&kern, &[q, k, v, o], &p, grid)
    }
}
