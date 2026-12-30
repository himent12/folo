//! Workgroup-tiled `F32`/`F16` FlashAttention-2 backward kernels (`dQ` and `dK`/`dV`).
//!
//! Uses a 32-wide subgroup shuffle fast path (zero `sh_dot`, zero local arrays, 2 barriers per tile) when
//! `use_subgroups(ctx)` holds, and a portable shared-memory fallback (zero subgroup/cooperative extensions,
//! zero atomics) for WebGPU, `wasm32`, and non-32-wide adapters.

use std::fmt::Write as _;

use super::{
    BwdIn, FlashAttnConfig, GEN_MAX_HD, SH_DOT4, TP, WGSL_FLASH_HELPERS, bnhd_off, bwd_reads, clamp_blk,
    clamp_regs, dispatch_flash_bwd, emit_gen_main_hdr, emit_gen_reduce64, emit_gen_u_loop, emit_load_ls_ds,
    emit_scalar_main_hdr, emit_scalar_sh_dot, emit_scalar_tile_load, flash_base_spec, pick_regs,
    vec4_x_prelude,
};
use crate::context::GpuContext;
use crate::error::Result;
use crate::kernels::{emit_binds, use_subgroups};
use crate::pipeline::{Access, KernelDef, Spec};

use Access::{Read as R, ReadWrite as RW};

static FLASH_BWD_DQ_SCALAR: KernelDef =
    KernelDef::generated("flash_attn_bwd_dq_scalar", &[R, R, R, R, R, R, RW], gen_bwd_dq_scalar);
static FLASH_BWD_DKV_SCALAR: KernelDef =
    KernelDef::generated("flash_attn_bwd_dkv_scalar", &[R, R, R, R, R, R, RW, RW], gen_bwd_dkv_scalar);
static FLASH_BWD_DQ_GEN: KernelDef =
    KernelDef::generated("flash_attn_bwd_dq_gen", &[R, R, R, R, R, R, RW], |s| gen_bwd_gen(s, false));
static FLASH_BWD_DKV_GEN: KernelDef =
    KernelDef::generated("flash_attn_bwd_dkv_gen", &[R, R, R, R, R, R, RW, RW], |s| gen_bwd_gen(s, true));

pub(super) static DEFS: &[&KernelDef] =
    &[&FLASH_BWD_DQ_SCALAR, &FLASH_BWD_DKV_SCALAR, &FLASH_BWD_DQ_GEN, &FLASH_BWD_DKV_GEN];

fn dkv_shared_bytes(sh_d: u32, bq: u32, sg: bool) -> u32 {
    let dot = if sg { 0 } else { 16 * bq * TP * 4 };
    2 * bq * sh_d * 16 + dot + 2 * bq * 4
}

pub(super) fn can_use_dkv_tiled(ctx: &GpuContext, cfg: FlashAttnConfig) -> bool {
    let sh_d = pick_regs(cfg.head_dim) * TP;
    dkv_shared_bytes(sh_d, 16, use_subgroups(ctx)) <= ctx.caps().max_workgroup_storage
}

fn scalar_bwd_setup(spec: &Spec) -> (u32, bool, u32, u32, u32, u32, u32, bool, bool, bool, bool) {
    let (regs, sg) = (clamp_regs(spec), spec.is_subgroups());
    let (br, bc) = (
        if sg { clamp_blk(spec, "BR") } else { 16 },
        if sg && regs <= 4 { clamp_blk(spec, "BC") } else { 16 },
    );
    let (threads, sh_d) = (br * TP, regs * TP);
    (
        regs,
        sg,
        br,
        bc,
        threads,
        sh_d,
        bc * sh_d,
        spec.is_f16() && spec.get_bool("X_F16"),
        spec.get_bool("CAUSAL"),
        spec.get_bool("OUT_BNHD"),
        spec.get_bool("HAS_KEY_MASK"),
    )
}

fn gen_bwd_dq_scalar(spec: &Spec) -> String {
    let (regs, sg, br, bc, threads, sh_d, kv_len, x_f16, causal, out_bnhd, has_key_mask) =
        scalar_bwd_setup(spec);

    let mut s = String::with_capacity(6144);
    s.push_str(&vec4_x_prelude(x_f16));
    s.push_str(WGSL_FLASH_HELPERS);
    let do_off = bnhd_off(out_bnhd, "q_row", "d4");
    let max_k = if causal { format!("min(n_kv, past + min(q0 + {br}u, n_q))") } else { "n_kv".into() };
    let causal_cond = if causal { " && (k_col <= past + q_row)" } else { "" };
    let km_load = if has_key_mask { " && key_valid(KEY_MASK[mask_base + gk])" } else { "" };
    let km_kcol = if has_key_mask { " && key_valid(KEY_MASK[mask_base + k_col])" } else { "" };
    s.push_str(&emit_binds(&bwd_reads("XV", has_key_mask), &[("DQ", "XV")]));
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
    emit_scalar_main_hdr(
        &mut s,
        threads,
        br,
        has_key_mask,
        "q0",
        "q_row",
        &format!(" let do_row = {do_off};"),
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
    let ld_load = if has_key_mask {
        "let ld_v = LD[bh * n_q + q_row]; l_i = ld_v.x; d_i = ld_v.y;"
    } else {
        "l_i = LSE[bh * n_q + q_row]; d_i = D[bh * n_q + q_row];"
    };
    let _ = writeln!(
        s,
        "  var l_i = -1e38; var d_i = 0.0;\n\
         \x20 if (q_row < n_q) {{ {ld_load} }}\n\
         \x20 let row_ok = (q_row < n_q) && lse_valid(l_i);\n\
         \x20 let max_k = {max_k};\n\
         \x20 for (var k0 = 0u; k0 < max_k; k0 += {bc}u) {{"
    );

    if sg {
        emit_scalar_tile_load(
            &mut s,
            (kv_len, threads, sh_d),
            ("k0", "n_kv", "gk", km_load),
            (
                "let off = kv_base + gk * d4 + d; Ks[idx] = XVL(K[off]); Vs[idx] = XVL(V[off]);",
                "Ks[idx] = vec4<f32>(0.0); Vs[idx] = vec4<f32>(0.0);",
                "",
            ),
        );
        let _ = writeln!(
            s,
            "    for (var c = 0u; c < {bc}u; c += 1u) {{\n\
             \x20     let k_col = k0 + c; let ok = row_ok && (k_col < n_kv){causal_cond}{km_kcol};\n\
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
        emit_scalar_tile_load(
            &mut s,
            (kv_len, threads, sh_d),
            ("k0", "n_kv", "gk", km_load),
            ("KVs[idx] = XVL(V[kv_base + gk * d4 + d]);", "KVs[idx] = vec4<f32>(0.0);", ""),
        );
        emit_scalar_sh_dot(&mut s, bc, sh_d, regs, "do", "KVs");
        let _ = writeln!(
            s,
            "    var dp_reg: array<f32, {bc}>;\n\
             \x20   for (var c = 0u; c < {bc}u; c += 1u) {{ let db = (r * {bc}u + c) * {TP}u; dp_reg[c] = {SH_DOT4}; }}\n\
             \x20   workgroupBarrier();"
        );
        emit_scalar_tile_load(
            &mut s,
            (kv_len, threads, sh_d),
            ("k0", "n_kv", "gk", km_load),
            ("KVs[idx] = XVL(K[kv_base + gk * d4 + d]);", "KVs[idx] = vec4<f32>(0.0);", ""),
        );
        emit_scalar_sh_dot(&mut s, bc, sh_d, regs, "q", "KVs");
        let _ = writeln!(
            s,
            "    for (var c = 0u; c < {bc}u; c += 1u) {{\n\
             \x20     let k_col = k0 + c; let ok = row_ok && (k_col < n_kv){causal_cond}{km_kcol};\n\
             \x20     let db = (r * {bc}u + c) * {TP}u; let s_v = ({SH_DOT4}) * scale;\n\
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
    let (regs, sg, br, bq, threads, sh_d, q_len, x_f16, causal, out_bnhd, has_key_mask) =
        scalar_bwd_setup(spec);
    let (need_dk, need_dv, cache_qdo) = (spec.get_bool("NEED_DK"), spec.get_bool("NEED_DV"), sg && regs <= 4);

    let mut s = String::with_capacity(6144);
    s.push_str(&vec4_x_prelude(x_f16));
    s.push_str(WGSL_FLASH_HELPERS);
    let do_off = bnhd_off(out_bnhd, "gq", "d4");
    let q0_start = if causal { "select(0u, k0 - past, k0 > past)" } else { "0u" };
    let causal_cond = if causal { " && (k_row <= past + q_col)" } else { "" };
    s.push_str(&emit_binds(&bwd_reads("XV", has_key_mask), &[("DK", "XV"), ("DV", "XV")]));
    let _ = writeln!(
        s,
        "var<workgroup> Qs: array<vec4<f32>, {q_len}>;\n\
         var<workgroup> dOs: array<vec4<f32>, {q_len}>;\n\
         var<workgroup> Ls: array<f32, {bq}>;\n\
         var<workgroup> Ds: array<f32, {bq}>;"
    );
    if !sg {
        let dot_len = br * bq * TP;
        let _ = writeln!(s, "var<workgroup> sh_dot: array<f32, {dot_len}>;");
    }
    emit_scalar_main_hdr(&mut s, threads, br, has_key_mask, "k0", "k_row", "");
    let k_ok_decl = if has_key_mask {
        "  let k_ok = (k_row < n_kv) && key_valid(KEY_MASK[mask_base + k_row]);"
    } else {
        "  let k_ok = k_row < n_kv;"
    };
    let _ = writeln!(s, "{k_ok_decl}");
    for u in 0..regs {
        let _ = writeln!(
            s,
            "  var k_{u} = vec4<f32>(0.0); var v_{u} = vec4<f32>(0.0);\n\
             \x20 var dk_{u} = vec4<f32>(0.0); var dv_{u} = vec4<f32>(0.0);\n\
             \x20 if (k_ok && tp + {}u < d4) {{ let off = kv_base + k_row * d4 + tp + {}u; k_{u} = XVL(K[off]); v_{u} = XVL(V[off]); }}",
            u * TP,
            u * TP
        );
    }
    let _ = writeln!(s, "  let q0_start = {q0_start};\n  for (var q0 = q0_start; q0 < n_q; q0 += {bq}u) {{");
    emit_scalar_tile_load(
        &mut s,
        (q_len, threads, sh_d),
        ("q0", "n_q", "gq", ""),
        (
            &format!("Qs[idx] = XVL(Q[q_base + gq * d4 + d]); dOs[idx] = XVL(DO[{do_off} + d]);"),
            "Qs[idx] = vec4<f32>(0.0); dOs[idx] = vec4<f32>(0.0);",
            &emit_load_ls_ds(bq, has_key_mask),
        ),
    );

    let ok_hdr = format!(
        "let q_col = q0 + c; let l_q = Ls[c]; let ok = k_ok && (q_col < n_q) && lse_valid(l_q){causal_cond};"
    );
    if sg {
        let qv = |u: u32| if cache_qdo { format!("qv_{u}") } else { format!("Qs[qb + {}u]", u * TP) };
        let dov = |u: u32| if cache_qdo { format!("dov_{u}") } else { format!("dOs[qb + {}u]", u * TP) };
        let _ = writeln!(
            s,
            "    for (var c = 0u; c < {bq}u; c += 1u) {{\n\
             \x20     {ok_hdr}\n\
             \x20     let qb = c * {sh_d}u + tp; var s_acc = 0.0; var dp_acc = 0.0;"
        );
        for u in 0..regs {
            if cache_qdo {
                let _ = writeln!(s, "      let qv_{u} = Qs[qb + {}u];", u * TP);
                if need_dk || need_dv {
                    let _ = writeln!(s, "      let dov_{u} = dOs[qb + {}u];", u * TP);
                }
            }
            let _ = writeln!(s, "      s_acc += dot(k_{u}, {});", qv(u));
            if need_dk {
                let _ = writeln!(s, "      dp_acc += dot(v_{u}, {});", dov(u));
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
                let _ = writeln!(s, "        dv_{u} += p * {};", dov(u));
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
                let _ = writeln!(s, "        dk_{u} += ds * {};", qv(u));
            }
            let _ = writeln!(s, "      }}");
        }
        let _ = writeln!(s, "    }}\n    workgroupBarrier();\n  }}");
    } else {
        emit_scalar_sh_dot(&mut s, bq, sh_d, regs, "k", "Qs");
        let _ = writeln!(
            s,
            "    var p_reg: array<f32, {bq}>;\n\
             \x20   for (var c = 0u; c < {bq}u; c += 1u) {{\n\
             \x20     {ok_hdr} let db = (r * {bq}u + c) * {TP}u; let s_v = ({SH_DOT4}) * scale;\n\
             \x20     p_reg[c] = select(0.0, exp(s_v - l_q), ok);\n    }}"
        );
        if need_dv {
            let _ = writeln!(
                s,
                "    for (var c = 0u; c < {bq}u; c += 1u) {{\n\
                 \x20     {ok_hdr}\n\
                 \x20     if (ok) {{ let p = p_reg[c]; let qb = c * {sh_d}u + tp;"
            );
            for u in 0..regs {
                let _ = writeln!(s, "        dv_{u} += p * dOs[qb + {}u];", u * TP);
            }
            let _ = writeln!(s, "      }}\n    }}");
        }
        if need_dk {
            let _ = writeln!(s, "    workgroupBarrier();");
            emit_scalar_sh_dot(&mut s, bq, sh_d, regs, "v", "dOs");
            let _ = writeln!(
                s,
                "    for (var c = 0u; c < {bq}u; c += 1u) {{\n\
                 \x20     {ok_hdr} let db = (r * {bq}u + c) * {TP}u; let dp = {SH_DOT4};\n\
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

fn gen_bwd_gen(spec: &Spec, dkv: bool) -> String {
    let x_f16 = spec.is_f16() && spec.get_bool("X_F16");
    let (causal, out_bnhd, has_key_mask, max_u) = (
        spec.get_bool("CAUSAL"),
        spec.get_bool("OUT_BNHD"),
        spec.get_bool("HAS_KEY_MASK"),
        (GEN_MAX_HD / 64) as u32,
    );
    let (need_dk, need_dv) = (spec.get_bool("NEED_DK"), spec.get_bool("NEED_DV"));
    let do_off = bnhd_off(out_bnhd, if dkv { "q" } else { "q_row" }, "hd");
    let (rws, row_var, load_u, dot_u, ok_var, l_var, d_var) = if dkv {
        (
            &[("DK", "XE"), ("DV", "XE")][..],
            "k_row",
            if has_key_mask {
                "dk_acc[u] = 0.0; dv_acc[u] = 0.0; if (k_ok && d < hd) { k_reg[u] = XL(K[ko + d]); v_reg[u] = XL(V[ko + d]); } else { k_reg[u] = 0.0; v_reg[u] = 0.0; }"
            } else {
                "dk_acc[u] = 0.0; dv_acc[u] = 0.0; if (d < hd) { k_reg[u] = XL(K[ko + d]); v_reg[u] = XL(V[ko + d]); } else { k_reg[u] = 0.0; v_reg[u] = 0.0; }"
            },
            if has_key_mask {
                "if (q_ok && d < hd) { a += k_reg[u] * XL(Q[qo + d]); b += v_reg[u] * XL(DO[doo + d]); }"
            } else {
                "if (d < hd) { a += k_reg[u] * XL(Q[qo + d]); b += v_reg[u] * XL(DO[doo + d]); }"
            },
            "q_ok",
            "l_q",
            "d_q",
        )
    } else {
        (
            &[("DQ", "XE")][..],
            "q_row",
            "dq_acc[u] = 0.0; if (d < hd) { q_reg[u] = XL(Q[q_off + d]); do_reg[u] = XL(DO[do_off + d]); } else { q_reg[u] = 0.0; do_reg[u] = 0.0; }",
            if has_key_mask {
                "if (k_ok && d < hd) { a += q_reg[u] * XL(K[ko + d]); b += do_reg[u] * XL(V[ko + d]); }"
            } else {
                "if (d < hd) { a += q_reg[u] * XL(K[ko + d]); b += do_reg[u] * XL(V[ko + d]); }"
            },
            if has_key_mask { "k_ok" } else { "row_ok" },
            "l_i",
            "d_i",
        )
    };
    let (setup, loop_hdr, upd_u, store_u) = if dkv {
        let q_start = if causal { "select(0u, k_row - past, k_row > past)" } else { "0u" };
        let sel = |a, b| {
            format!("if (d < hd) {{ {}{} }}", if need_dk { a } else { "" }, if need_dv { b } else { "" })
        };
        let k_ok_line = if has_key_mask { " let k_ok = key_valid(KEY_MASK[mask_base + k_row]);" } else { "" };
        let ld_q = if has_key_mask {
            "let ld_v = LD[bh * n_q + q]; let l_q = ld_v.x; let d_q = ld_v.y; let q_ok = k_ok && lse_valid(l_q);"
        } else {
            "let l_q = LSE[bh * n_q + q]; let d_q = D[bh * n_q + q];"
        };
        (
            format!(
                "  let q_base = bh * n_q * hd; let ko = (bh * n_kv + k_row) * hd;{k_ok_line}\n\
                 \x20 var k_reg: array<f32, {max_u}>; var v_reg: array<f32, {max_u}>; var dk_acc: array<f32, {max_u}>; var dv_acc: array<f32, {max_u}>;"
            ),
            format!(
                "  for (var q = {q_start}; q < n_q; q += 1u) {{\n\
                 \x20   {ld_q} let qo = q_base + q * hd; let doo = {do_off}; var a = 0.0; var b = 0.0;"
            ),
            sel("dk_acc[u] += ds * XL(Q[qo + d]); ", "dv_acc[u] += p * XL(DO[doo + d]);"),
            sel("DK[ko + d] = XOUT(dk_acc[u]); ", "DV[ko + d] = XOUT(dv_acc[u]);"),
        )
    } else {
        let max_k = if causal { "min(n_kv, past + q_row + 1u)" } else { "n_kv" };
        let ld_i = if has_key_mask {
            "let ld_v = LD[bh * n_q + q_row]; let l_i = ld_v.x; let d_i = ld_v.y;"
        } else {
            "let l_i = LSE[bh * n_q + q_row]; let d_i = D[bh * n_q + q_row];"
        };
        let k_ok_line =
            if has_key_mask { " let k_ok = row_ok && key_valid(KEY_MASK[mask_base + k]);" } else { "" };
        (
            format!(
                "  let q_off = (bh * n_q + q_row) * hd; let do_off = {do_off}; let kv_base = bh * n_kv * hd;\n\
                 \x20 {ld_i} let row_ok = lse_valid(l_i);\n\
                 \x20 var q_reg: array<f32, {max_u}>; var do_reg: array<f32, {max_u}>; var dq_acc: array<f32, {max_u}>;"
            ),
            format!(
                "  let max_k = {max_k};\n  for (var k = 0u; k < max_k; k += 1u) {{\n    let ko = kv_base + k * hd;{k_ok_line} var a = 0.0; var b = 0.0;"
            ),
            "if (d < hd) { dq_acc[u] += ds * XL(K[ko + d]); }".into(),
            "if (d < hd) { DQ[q_off + d] = XOUT(dq_acc[u]); }".into(),
        )
    };
    let mut s = String::with_capacity(2048);
    emit_gen_main_hdr(
        &mut s,
        x_f16,
        has_key_mask,
        &bwd_reads("XE", has_key_mask),
        rws,
        "var<workgroup> sh_a: array<f32, 64>; var<workgroup> sh_b: array<f32, 64>;",
        row_var,
        &setup,
    );
    emit_gen_u_loop(&mut s, "  ", max_u, load_u);
    let _ = writeln!(s, "{loop_hdr}");
    emit_gen_u_loop(&mut s, "    ", max_u, dot_u);
    emit_gen_reduce64(&mut s, true);
    let ok_decl = if dkv && !has_key_mask { "    let q_ok = lse_valid(l_q);\n" } else { "" };
    let _ = writeln!(
        s,
        "{ok_decl}    let p = select(0.0, exp(sh_a[0] * scale - {l_var}), {ok_var});\n\
         \x20   let ds = select(0.0, p * (sh_b[0] - {d_var}) * scale, {ok_var});\n    if ({ok_var}) {{"
    );
    emit_gen_u_loop(&mut s, "      ", max_u, &upd_u);
    let _ = writeln!(s, "    }}\n    workgroupBarrier();\n  }}");
    emit_gen_u_loop(&mut s, "  ", max_u, &store_u);
    s.push_str("}\n");
    s
}

#[allow(clippy::too_many_arguments)]
fn dispatch_bwd_dkv_impl(
    ctx: &GpuContext,
    def: &'static KernelDef,
    spec: Spec,
    bwd_in: BwdIn<'_>,
    (dk, dv): (Option<&wgpu::Buffer>, Option<&wgpu::Buffer>),
    cfg: FlashAttnConfig,
    num_win: Option<usize>,
    (dim_p, outer_blocks): (Option<usize>, usize),
) -> Result<()> {
    let d = ctx.dummy();
    let spec = spec.bool("NEED_DK", dk.is_some()).bool("NEED_DV", dv.is_some());
    dispatch_flash_bwd(
        ctx,
        def,
        spec,
        bwd_in,
        &[dk.unwrap_or(d), dv.unwrap_or(d)],
        cfg,
        dim_p,
        num_win,
        outer_blocks,
    )
}

pub(super) fn dispatch_bwd_dq_scalar(
    ctx: &GpuContext,
    bwd_in: BwdIn<'_>,
    dq: &wgpu::Buffer,
    cfg: FlashAttnConfig,
    num_win: Option<usize>,
) -> Result<()> {
    let (sg, regs) = (use_subgroups(ctx), pick_regs(cfg.head_dim));
    let (br, bc) = (if sg && cfg.n_q > 128 { 32u32 } else { 16 }, if sg && regs <= 4 { 32u32 } else { 16 });
    let spec =
        flash_base_spec(Spec::new().u32("REGS", regs).u32("BR", br).u32("BC", bc), cfg, true).subgroups(sg);
    dispatch_flash_bwd(
        ctx,
        &FLASH_BWD_DQ_SCALAR,
        spec,
        bwd_in,
        &[dq],
        cfg,
        Some(cfg.head_dim / 4),
        num_win,
        cfg.n_q.div_ceil(br as usize),
    )
}

pub(super) fn dispatch_bwd_dkv_scalar(
    ctx: &GpuContext,
    bwd_in: BwdIn<'_>,
    dk: Option<&wgpu::Buffer>,
    dv: Option<&wgpu::Buffer>,
    cfg: FlashAttnConfig,
    num_win: Option<usize>,
) -> Result<()> {
    let (sg, regs) = (use_subgroups(ctx), pick_regs(cfg.head_dim));
    let br = if sg && cfg.n_kv > 128 { 32u32 } else { 16 };
    let bq = if sg && regs <= 4 && dkv_shared_bytes(regs * TP, 32, true) <= ctx.caps().max_workgroup_storage {
        32
    } else {
        16
    };
    let spec =
        flash_base_spec(Spec::new().u32("REGS", regs).u32("BR", br).u32("BC", bq), cfg, true).subgroups(sg);
    dispatch_bwd_dkv_impl(
        ctx,
        &FLASH_BWD_DKV_SCALAR,
        spec,
        bwd_in,
        (dk, dv),
        cfg,
        num_win,
        (Some(cfg.head_dim / 4), cfg.n_kv.div_ceil(br as usize)),
    )
}

pub(super) fn dispatch_bwd_dq_gen(
    ctx: &GpuContext,
    bwd_in: BwdIn<'_>,
    dq: &wgpu::Buffer,
    cfg: FlashAttnConfig,
    num_win: Option<usize>,
) -> Result<()> {
    dispatch_flash_bwd(
        ctx,
        &FLASH_BWD_DQ_GEN,
        flash_base_spec(Spec::new(), cfg, true),
        bwd_in,
        &[dq],
        cfg,
        Some(cfg.head_dim),
        num_win,
        cfg.n_q,
    )
}

pub(super) fn dispatch_bwd_dkv_gen(
    ctx: &GpuContext,
    bwd_in: BwdIn<'_>,
    dk: Option<&wgpu::Buffer>,
    dv: Option<&wgpu::Buffer>,
    cfg: FlashAttnConfig,
    num_win: Option<usize>,
) -> Result<()> {
    dispatch_bwd_dkv_impl(
        ctx,
        &FLASH_BWD_DKV_GEN,
        flash_base_spec(Spec::new(), cfg, true),
        bwd_in,
        (dk, dv),
        cfg,
        num_win,
        (Some(cfg.head_dim), cfg.n_kv),
    )
}
