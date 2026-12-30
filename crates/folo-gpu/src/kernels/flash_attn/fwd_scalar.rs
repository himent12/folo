//! Portable `F32`/`F16` FlashAttention forward kernels (no subgroups; `<= 16 KiB` shared memory; runs on Vulkan,
//! DX12, Metal, WebGPU, and `wasm32`).
//!
//! - `flash_attn_fwd_scalar[_lse]`: `vec4` tiled path for `hd % 4 == 0 && hd <= 128` (`TP = 4` threads per
//!   query row, `BR = 16` for `N_q <= 128` and `BR = 32` for `N_q > 128`; `BC = 16`; unrolled scalar-register
//!   accumulators with zero local arrays). With 32-wide subgroups, [`scalar_sg`] generates these kernels.
//! - `flash_attn_fwd_gen[_lse]`: general streaming fallback for any `hd <= 1024` (including non-4-aligned dims).

use std::fmt::Write as _;

use super::{
    FlashAttnConfig, FwdArgs, GEN_MAX_HD, SH_DOT4, ScalarKernel, ScalarTile, TP, WGSL_FLASH_HELPERS,
    bnhd_off, clamp_blk, clamp_regs, dispatch_flash_fwd, emit_gen_main_hdr, emit_gen_reduce64,
    emit_gen_u_loop, emit_scalar_main_hdr, emit_scalar_sh_dot, emit_scalar_tile_load, flash_base_spec,
    scalar_sg, scalar_tile_spec, vec4_x_prelude,
};
use crate::context::GpuContext;
use crate::error::Result;
use crate::kernels::emit_binds;
use crate::pipeline::{Access, KernelDef, Spec};

use Access::{Read as R, ReadWrite as RW};

static FLASH_FWD_SCALAR: KernelDef =
    KernelDef::generated("flash_attn_fwd_scalar", &[R, R, R, RW], |s| gen_fwd_scalar(s, false, false));
static FLASH_FWD_SCALAR_LSE: KernelDef =
    KernelDef::generated("flash_attn_fwd_scalar_lse", &[R, R, R, RW, RW], |s| gen_fwd_scalar(s, true, false));
static FLASH_FWD_SCALAR_MASK: KernelDef =
    KernelDef::generated("flash_attn_fwd_scalar_mask", &[R, R, R, R, RW], |s| gen_fwd_scalar(s, false, true));
static FLASH_FWD_SCALAR_MASK_LSE: KernelDef =
    KernelDef::generated("flash_attn_fwd_scalar_mask_lse", &[R, R, R, R, RW, RW], |s| {
        gen_fwd_scalar(s, true, true)
    });
static FLASH_FWD_GEN: KernelDef =
    KernelDef::generated("flash_attn_fwd_gen", &[R, R, R, RW], |s| gen_fwd_gen(s, false, false));
static FLASH_FWD_GEN_LSE: KernelDef =
    KernelDef::generated("flash_attn_fwd_gen_lse", &[R, R, R, RW, RW], |s| gen_fwd_gen(s, true, false));
static FLASH_FWD_GEN_MASK: KernelDef =
    KernelDef::generated("flash_attn_fwd_gen_mask", &[R, R, R, R, RW], |s| gen_fwd_gen(s, false, true));
static FLASH_FWD_GEN_MASK_LSE: KernelDef =
    KernelDef::generated("flash_attn_fwd_gen_mask_lse", &[R, R, R, R, RW, RW], |s| {
        gen_fwd_gen(s, true, true)
    });

pub(super) static DEFS: &[&KernelDef] = &[
    &FLASH_FWD_SCALAR,
    &FLASH_FWD_SCALAR_LSE,
    &FLASH_FWD_SCALAR_MASK,
    &FLASH_FWD_SCALAR_MASK_LSE,
    &FLASH_FWD_GEN,
    &FLASH_FWD_GEN_LSE,
    &FLASH_FWD_GEN_MASK,
    &FLASH_FWD_GEN_MASK_LSE,
];

fn gen_fwd_scalar(spec: &Spec, save_lse: bool, has_key_mask: bool) -> String {
    if spec.is_subgroups() {
        return scalar_sg::gen_fwd(spec, save_lse, has_key_mask);
    }
    let regs = clamp_regs(spec);
    let br = clamp_blk(spec, "BR");
    let bc = 16;
    let threads = br * TP;
    let sh_d = regs * TP;
    let separate_kv = regs <= 4;
    let x_f16 = spec.is_f16() && spec.get_bool("X_F16");
    let causal = spec.get_bool("CAUSAL");
    let out_bnhd = spec.get_bool("OUT_BNHD");

    let mut s = String::with_capacity(6144);
    s.push_str(&vec4_x_prelude(x_f16));
    s.push_str(WGSL_FLASH_HELPERS);
    let reads: &[(&str, &str)] = if has_key_mask {
        &[("Q", "XV"), ("K", "XV"), ("V", "XV"), ("KEY_MASK", "f32")]
    } else {
        &[("Q", "XV"), ("K", "XV"), ("V", "XV")]
    };
    let rws: &[(&str, &str)] = if save_lse { &[("O", "XV"), ("LSE", "f32")] } else { &[("O", "XV")] };
    s.push_str(&emit_binds(reads, rws));
    let kv_len = bc * sh_d;
    if separate_kv {
        let _ =
            writeln!(s, "var<workgroup> Ks: array<XV, {kv_len}>;\nvar<workgroup> Vs: array<XV, {kv_len}>;");
    } else {
        let _ = writeln!(s, "var<workgroup> KVs: array<XV, {kv_len}>;");
    }
    let _ = writeln!(s, "var<workgroup> sh_dot: array<f32, {}>;", br * bc * TP);
    emit_scalar_main_hdr(&mut s, threads, br, has_key_mask, "q0", "q_row", "");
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
    let _ = writeln!(
        s,
        "  let max_k = {};",
        if causal { format!("min(n_kv, past + min(q0 + {br}u, n_q))") } else { "n_kv".into() }
    );

    let (k_arr, v_arr) = if separate_kv { ("Ks", "Vs") } else { ("KVs", "KVs") };
    let causal_cond = if causal { " && (k_col <= past + q_row)" } else { "" };
    let km_load = if has_key_mask { "key_valid(KEY_MASK[mask_base + g])" } else { "" };
    let km_kcol_cond = if has_key_mask { " && key_valid(KEY_MASK[mask_base + k_col])" } else { "" };
    let emit_rescale = |s: &mut String, ind: &str| {
        let _ = writeln!(
            s,
            "{ind}if (blk_nan) {{ m_blk = qnan_f(); }}\n\
             {ind}let m_new = select(m_i, select(m_blk, max_nan(m_i, m_blk), has_m), has_blk);\n\
             {ind}let m_i_neginf = !has_m || (bitcast<u32>(m_i) == 0xff800000u);\n\
             {ind}let alpha = select(1.0, select(exp(select(m_new, m_i, !m_i_neginf) - m_new), 0.0, m_i_neginf), has_blk);\n\
             {ind}let m_new_nan = isnan1(m_new);"
        );
        for u in 0..regs {
            let _ = writeln!(s, "{ind}o_{u} *= alpha;");
        }
        let _ = writeln!(s, "{ind}var l_blk = 0.0;");
    };
    let emit_p_v = |s: &mut String, ind: &str, ok_expr: &str, sc_expr: &str, c_expr: &str| {
        let _ = writeln!(
            s,
            "{ind}let valid_p = has_blk && ({ok_expr}) && (m_new_nan || bitcast<u32>({sc_expr}) != 0xff800000u);\n\
             {ind}let p = select(0.0, exp(select(m_new, {sc_expr}, valid_p) - m_new), valid_p); l_blk += p;\n\
             {ind}if (valid_p) {{ let vb = {c_expr} * {sh_d}u + tp;"
        );
        for u in 0..regs {
            let _ = writeln!(s, "{ind}  o_{u} += p * XVL({v_arr}[vb + {}u]);", u * TP);
        }
        let _ = writeln!(s, "{ind}}}");
    };
    let _ = writeln!(s, "  for (var k0 = 0u; k0 < max_k; k0 += {bc}u) {{");
    let tile = ScalarTile { size: (kv_len, threads, sh_d), rows: ("k0", "n_kv"), visible: km_load };
    let (k_src, v_src) = ("K[kv_base + g * d4 + d]", "V[kv_base + g * d4 + d]");
    if separate_kv {
        emit_scalar_tile_load(&mut s, tile, &[("Ks", k_src), ("Vs", v_src)], "");
    } else {
        emit_scalar_tile_load(&mut s, tile, &[("KVs", k_src)], "");
    }

    // Portable shared-memory fallback (no subgroup extensions, zero extra workgroup storage).
    emit_scalar_sh_dot(&mut s, bc, sh_d, regs, "q", k_arr);
    if !separate_kv {
        emit_scalar_tile_load(&mut s, tile, &[("KVs", v_src)], "");
    }
    let _ = writeln!(
        s,
        "    var sc: array<f32, {bc}>; var ok_bits = 0u; var has_blk = false; var m_blk = 0.0; var blk_nan = false;\n\
         \x20   for (var c = 0u; c < {bc}u; c += 1u) {{\n\
         \x20     let k_col = k0 + c; let ok = (k_col < n_kv){causal_cond}{km_kcol_cond};\n\
         \x20     let db = (r * {bc}u + c) * {TP}u; let s_v = logit({SH_DOT4}, scale);\n\
         \x20     sc[c] = select(0.0, s_v, ok);\n\
         \x20     if (ok) {{ ok_bits |= (1u << c); if (isnan1(s_v)) {{ blk_nan = true; has_blk = true; }} else if (!has_blk) {{ m_blk = s_v; has_blk = true; }} else {{ m_blk = max(m_blk, s_v); }} }}\n    }}"
    );
    emit_rescale(&mut s, "    ");
    let _ = writeln!(s, "    for (var c = 0u; c < {bc}u; c += 1u) {{");
    emit_p_v(&mut s, "      ", "((ok_bits >> c) & 1u) != 0u", "sc[c]", "c");
    let _ = writeln!(s, "    }}\n    l_i = l_i * alpha + l_blk; m_i = m_new; has_m = has_m || has_blk;");
    let _ = writeln!(s, "    workgroupBarrier();\n  }}");

    let o_off = bnhd_off(out_bnhd, "q_row", "d4");
    let _ = writeln!(
        s,
        "  if (q_row < n_q) {{\n    let empty = (bitcast<u32>(l_i) & 0x7fffffffu) == 0u;\n    let inv_l = select(1.0 / l_i, 0.0, empty); let o_row = {o_off};"
    );
    for u in 0..regs {
        let _ = writeln!(
            s,
            "    if (tp + {}u < d4) {{ O[o_row + tp + {}u] = XVOUT(select(o_{u} * inv_l, vec4<f32>(0.0), empty)); }}",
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
fn gen_fwd_gen(spec: &Spec, save_lse: bool, has_key_mask: bool) -> String {
    let x_f16 = spec.is_f16() && spec.get_bool("X_F16");
    let causal = spec.get_bool("CAUSAL");
    let out_bnhd = spec.get_bool("OUT_BNHD");
    let max_u = (GEN_MAX_HD / 64) as u32;

    let mut s = String::with_capacity(2048);
    let reads: &[(&str, &str)] = if has_key_mask {
        &[("Q", "XE"), ("K", "XE"), ("V", "XE"), ("KEY_MASK", "f32")]
    } else {
        &[("Q", "XE"), ("K", "XE"), ("V", "XE")]
    };
    let rws: &[(&str, &str)] = if save_lse { &[("O", "XE"), ("LSE", "f32")] } else { &[("O", "XE")] };
    let o_off = bnhd_off(out_bnhd, "q_row", "hd");
    let max_k = if causal { "min(n_kv, past + q_row + 1u)" } else { "n_kv" };
    emit_gen_main_hdr(
        &mut s,
        x_f16,
        has_key_mask,
        reads,
        rws,
        "var<workgroup> sh: array<f32, 64>;",
        "q_row",
        &format!(
            "  let q_row_off = (bh * n_q + q_row) * hd; let kv_base = bh * n_kv * hd;\n\
             \x20 var q_reg: array<f32, {max_u}>; var o_acc: array<f32, {max_u}>;"
        ),
    );
    emit_gen_u_loop(
        &mut s,
        "  ",
        max_u,
        "o_acc[u] = 0.0; if (d < hd) { q_reg[u] = XL(Q[q_row_off + d]); } else { q_reg[u] = 0.0; }",
    );
    let k_ok_decl = if has_key_mask { " let k_ok = key_valid(KEY_MASK[mask_base + k]);" } else { "" };
    let dot_cond = if has_key_mask { "k_ok && d < hd" } else { "d < hd" };
    let _ = writeln!(
        s,
        "  var has_m = false; var m_i = 0.0; var l_i = 0.0; let max_k = {max_k};\n\
         \x20 for (var k = 0u; k < max_k; k += 1u) {{ let k_off = kv_base + k * hd;{k_ok_decl} var acc = 0.0;"
    );
    emit_gen_u_loop(
        &mut s,
        "    ",
        max_u,
        &format!("if ({dot_cond}) {{ acc += q_reg[u] * XL(K[k_off + d]); }}"),
    );
    emit_gen_reduce64(&mut s, false);
    if has_key_mask {
        let _ = writeln!(s, "    if (k_ok) {{");
    }
    let ind = if has_key_mask { "      " } else { "    " };
    let _ = writeln!(
        s,
        "{ind}let sc = logit(sh[0], scale);\n\
         {ind}let m_new = select(sc, max_nan(m_i, sc), has_m);\n\
         {ind}let m_i_neginf = !has_m || (bitcast<u32>(m_i) == 0xff800000u);\n\
         {ind}let alpha = select(exp(select(m_new, m_i, !m_i_neginf) - m_new), 0.0, m_i_neginf);\n\
         {ind}let valid_p = isnan1(m_new) || (bitcast<u32>(sc) != 0xff800000u);\n\
         {ind}let p = select(0.0, exp(select(m_new, sc, valid_p) - m_new), valid_p);\n\
         {ind}l_i = l_i * alpha + p; m_i = m_new; has_m = true;"
    );
    emit_gen_u_loop(
        &mut s,
        ind,
        max_u,
        "if (d < hd) { o_acc[u] = o_acc[u] * alpha + p * XL(V[k_off + d]); }",
    );
    if has_key_mask {
        let _ = writeln!(s, "    }}");
    }
    let _ = writeln!(
        s,
        "    workgroupBarrier();\n  }}\n\
         \x20 let empty = (bitcast<u32>(l_i) & 0x7fffffffu) == 0u;\n\
         \x20 let inv_l = select(1.0 / l_i, 0.0, empty); let o_row = {o_off};"
    );
    emit_gen_u_loop(
        &mut s,
        "  ",
        max_u,
        "if (d < hd) { O[o_row + d] = XOUT(select(o_acc[u] * inv_l, 0.0, empty)); }",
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

/// Run the tiled scalar attention forward pass.
pub(super) fn dispatch_fwd_scalar(ctx: &GpuContext, args: FwdArgs<'_>, cfg: FlashAttnConfig) -> Result<()> {
    let (spec, br) = scalar_tile_spec(ctx, cfg, ScalarKernel::Fwd);
    dispatch_flash_fwd(
        ctx,
        [&FLASH_FWD_SCALAR, &FLASH_FWD_SCALAR_LSE, &FLASH_FWD_SCALAR_MASK, &FLASH_FWD_SCALAR_MASK_LSE],
        spec,
        args,
        cfg,
        Some(cfg.head_dim / 4),
        cfg.n_q.div_ceil(br as usize),
    )
}

/// Run the general attention kernel for dimensions outside the scalar tile set.
pub(super) fn dispatch_fwd_gen(ctx: &GpuContext, args: FwdArgs<'_>, cfg: FlashAttnConfig) -> Result<()> {
    dispatch_flash_fwd(
        ctx,
        [&FLASH_FWD_GEN, &FLASH_FWD_GEN_LSE, &FLASH_FWD_GEN_MASK, &FLASH_FWD_GEN_MASK_LSE],
        flash_base_spec(Spec::new(), cfg, true),
        args,
        cfg,
        Some(cfg.head_dim),
        cfg.n_q,
    )
}
