//! Tensor-Core (`coop_mat16x16<f16> -> f32`) online-softmax FlashAttention forward kernel.
//!
//! - Coalesced `vec4<f16>` global loads/stores for `Q`, `K`, `V`, and `O` (`[B, H, N_q, hd]` or `[B, N_q, H, hd]`),
//!   unrolled without integer divisions whenever tile dimensions align with workgroup size.
//! - Resident `Q` is staged once through `Buf` into persistent `coop_mat16x16<f16, A>` registers (`fq_0..`),
//!   eliminating `Qs` shared memory and inner-loop `Q` `ldmatrix` loads while keeping workgroup storage
//!   `<= 32 KiB` (`3–4+` resident workgroups/SM across `hd ∈ {16, ..., 128}`).
//! - Adaptive tiling: `BR ∈ {16, 32, 64}` (`1..=4` subgroups of 32 lanes, `16` query rows per subgroup) and
//!   `BC ∈ {32, 64}` (`BC = 64` for `hd <= 32` to halve KV barriers and `PV` shared-memory roundtrips while
//!   staying `<= 28 KiB`, `BC = 32` for `hd >= 48` to maximize SM warp occupancy).
//! - Unrolled scalar `F32` `O` accumulators (zero local-memory arrays), bank-conflict-free swizzled `Ss`
//!   (`STRIDE_S = 36`) reused across 32-column score chunks and paired `P @ V` tiles with fused `o * alpha + pv`
//!   FMA updates, balanced tree reductions, 4-at-a-time `P` accumulation, and exact power-of-two `32768.0`
//!   (`2^15`) `P` prescaling before `f16` conversion (unscaled in the epilogue via `(1.0 / 32768.0) / l_i`)
//!   so peaked softmax weights down to `~2e-9` stay in normal `f16` without underflow.
//! - Non-contracted `Ss * scale` via a uniform zero bitmask `no_fma` prevents driver `FMUL+FSUB -> FFMA`
//!   cancellation on large equal logits, with a branchless subgroup-uniform interior fast path and exact
//!   `NaN`/`-Inf`/causal fallback.

use std::fmt::Write as _;

use super::{
    COOP_PAD as PAD, COOP_SS_ELEMS_PER_SG as SS_ELEMS_PER_SG, COOP_STRIDE_S as STRIDE_S, FlashAttnConfig,
    FwdArgs, assert_coop_bounds, bnhd_off, clamp_hd, clamp_outer_blk, coop_eligible, dispatch_flash_fwd,
    emit_coop_header, emit_coop_matmul_t, emit_coop_stage_a, emit_load_vec4, flash_base_spec,
    pick_coop_outer,
};
use crate::context::GpuContext;
use crate::error::Result;
use crate::pipeline::{Access, KernelDef, Spec};

use Access::{Read as R, ReadWrite as RW};

static FLASH_FWD_COOP: KernelDef =
    KernelDef::generated("flash_attn_fwd_coop", &[R, R, R, RW], |s| gen_fwd_coop(s, false, false));
static FLASH_FWD_COOP_LSE: KernelDef =
    KernelDef::generated("flash_attn_fwd_coop_lse", &[R, R, R, RW, RW], |s| gen_fwd_coop(s, true, false));
static FLASH_FWD_COOP_MASK: KernelDef =
    KernelDef::generated("flash_attn_fwd_coop_mask", &[R, R, R, R, RW], |s| gen_fwd_coop(s, false, true));
static FLASH_FWD_COOP_MASK_LSE: KernelDef =
    KernelDef::generated("flash_attn_fwd_coop_mask_lse", &[R, R, R, R, RW, RW], |s| {
        gen_fwd_coop(s, true, true)
    });

/// Cooperative-matrix forward kernel definitions.
pub(super) static FLASH_FWD_COOP_DEFS: &[&KernelDef] =
    &[&FLASH_FWD_COOP, &FLASH_FWD_COOP_LSE, &FLASH_FWD_COOP_MASK, &FLASH_FWD_COOP_MASK_LSE];

fn coop_shared_bytes(br: u32, bc: u32, hd: u32, has_key_mask: bool) -> u32 {
    let n_sg = br / 16;
    let sd = hd + PAD;
    let stride_p = bc + PAD;
    let buf_rows = (2 * bc).max(br);
    let buf_bytes = buf_rows * sd * 2;
    let ss = n_sg * SS_ELEMS_PER_SG * 4;
    let ps = n_sg * 16 * stride_p * 2;
    let km = if has_key_mask { bc * 4 } else { 0 };
    buf_bytes + ss + ps + km
}

pub(super) fn can_use_coop(ctx: &GpuContext, cfg: FlashAttnConfig, has_key_mask: bool) -> bool {
    coop_eligible(ctx, cfg, coop_shared_bytes(16, 32, cfg.head_dim as u32, has_key_mask))
}

fn pick_tile(ctx: &GpuContext, cfg: FlashAttnConfig, has_key_mask: bool) -> (u32, u32) {
    let hd = cfg.head_dim as u32;
    let br = pick_coop_outer(ctx, cfg, cfg.n_q, |b| coop_shared_bytes(b, 32, hd, has_key_mask));
    let bc = if hd <= 32
        && cfg.n_kv > 32
        && coop_shared_bytes(br, 64, hd, has_key_mask) <= ctx.caps().max_workgroup_storage
    {
        64
    } else {
        32
    };
    (br, bc)
}

fn clamp_bc(spec: &Spec) -> u32 {
    match spec.get_u32("BC", 32) {
        32 | 64 => spec.get_u32("BC", 32),
        _ => 32,
    }
}

fn emit_exact_softmax(
    s: &mut String,
    ind: &str,
    bc_chunks: u32,
    causal_cond: &str,
    has_key_mask: bool,
    masked: bool,
) {
    let km_cond = if has_key_mask { " && (Km[lc] != 0u)" } else { "" };
    let _ = writeln!(s, "{ind}var has_loc = 0u; var m_loc = 0.0; var any_nan = 0u;");
    for ch in 0..bc_chunks {
        let k_off = ch * 32;
        for c in 0..16u32 {
            let idx = ch * 16 + c;
            let upd = format!(
                "if (isnan1(s_{idx})) {{ any_nan = 1u; has_loc = 1u; }} else if (has_loc == 0u) {{ m_loc = s_{idx}; has_loc = 1u; }} else {{ m_loc = max(m_loc, s_{idx}); }}"
            );
            if masked {
                let _ = writeln!(
                    s,
                    "{ind}{{ let col = {c}u ^ shift; let lc = {k_off}u + half * 16u + col; let k_col = k0 + lc;\n\
                     {ind}  let ok = (k_col < n_kv){causal_cond}{km_cond};\n\
                     {ind}  if (ok) {{ {upd} }} }}"
                );
            } else {
                let _ = writeln!(s, "{ind}{upd}");
            }
        }
    }
    let _ = writeln!(
        s,
        "{ind}let other_has = subgroupShuffleXor(has_loc, 1u);\n\
         {ind}let other_m = subgroupShuffleXor(m_loc, 1u);\n\
         {ind}let m_pair = select(select(0.0, other_m, other_has != 0u), select(m_loc, max(m_loc, other_m), other_has != 0u), has_loc != 0u);\n\
         {ind}let blk_nan = (any_nan | subgroupShuffleXor(any_nan, 1u)) != 0u;\n\
         {ind}var m_blk = m_pair; if (blk_nan) {{ m_blk = qnan_f(); }}\n\
         {ind}let m_i_neginf = !has_m || (bitcast<u32>(m_i) == 0xff800000u);"
    );
    let m_base = "select(m_blk, max_nan(m_i, m_blk), has_m)";
    let a_base = "select(exp(select(m_new, m_i, !m_i_neginf) - m_new), 0.0, m_i_neginf)";
    if masked {
        let _ = writeln!(
            s,
            "{ind}let has_blk = (has_loc | other_has) != 0u;\n\
             {ind}let m_new = select(m_i, {m_base}, has_blk);\n\
             {ind}alpha = select(1.0, {a_base}, has_blk);"
        );
    } else {
        let _ = writeln!(s, "{ind}let m_new = {m_base};\n{ind}alpha = {a_base};");
    }
    let _ = writeln!(s, "{ind}let m_new_nan = isnan1(m_new);\n{ind}var l_loc = 0.0;");
    for ch in 0..bc_chunks {
        let k_off = ch * 32;
        for c in 0..16u32 {
            let idx = ch * 16 + c;
            let (guard, pre) = if masked {
                (
                    format!(
                        "let lc = {k_off}u + half * 16u + col; let k_col = k0 + lc; let ok = (k_col < n_kv){causal_cond}{km_cond}; "
                    ),
                    "has_blk && ok && (",
                )
            } else {
                (String::new(), "(")
            };
            let _ = writeln!(
                s,
                "{ind}{{ let col = {c}u ^ shift; {guard}let valid_p = {pre}m_new_nan || bitcast<u32>(s_{idx}) != 0xff800000u);\n\
                 {ind}  let p = select(0.0, exp(select(m_new, s_{idx}, valid_p) - m_new), valid_p);\n\
                 {ind}  l_loc += p; Ps[p_row + {k_off}u + col] = f16(p * 32768.0); }}"
            );
        }
    }
    let has_upd = if masked { "has_m || has_blk" } else { "true" };
    let _ = writeln!(
        s,
        "{ind}let l_blk = l_loc + subgroupShuffleXor(l_loc, 1u);\n\
         {ind}l_i = l_i * alpha + l_blk; m_i = m_new; has_m = {has_upd};"
    );
}

fn tree_expr(op: &str, pfx: &str, base: u32, len: u32) -> String {
    if len == 1 {
        return format!("{pfx}_{base}");
    }
    let half = len / 2;
    let a = tree_expr(op, pfx, base, half);
    let b = tree_expr(op, pfx, base + half, len - half);
    if op == "+" { format!("({a} + {b})") } else { format!("{op}({a}, {b})") }
}

fn gen_fwd_coop(spec: &Spec, save_lse: bool, has_key_mask: bool) -> String {
    let hd = clamp_hd(spec);
    let br = clamp_outer_blk(spec, "BR");
    let bc = clamp_bc(spec);
    let n_sg = br / 16;
    let threads = 32 * n_sg;
    let k_tiles = hd / 16;
    let d4 = hd / 4;
    let stride_d = hd + PAD;
    let stride_p = bc + PAD;
    let ps_elems_per_sg = 16 * stride_p;
    let bc_chunks = bc / 32;
    let cols_per_lane = bc / 2;
    let causal = spec.get_bool("CAUSAL");
    let out_bnhd = spec.get_bool("OUT_BNHD");

    let half_buf = bc * stride_d;
    let buf_len = (2 * bc).max(br) * stride_d;
    let ss_len = n_sg * SS_ELEMS_PER_SG;
    let ps_len = n_sg * ps_elems_per_sg;

    assert_coop_bounds(
        "flash_attn_fwd_coop",
        (n_sg, k_tiles, stride_d, stride_p),
        (half_buf, bc - 16),
        (buf_len, ss_len, ps_len),
        bc - 16,
    );

    let mut s = String::with_capacity(12288);
    let reads: &[(&str, &str)] = if has_key_mask {
        &[("Q", "vec4<f16>"), ("K", "vec4<f16>"), ("V", "vec4<f16>"), ("KEY_MASK", "f32")]
    } else {
        &[("Q", "vec4<f16>"), ("K", "vec4<f16>"), ("V", "vec4<f16>")]
    };
    let rws: &[(&str, &str)] =
        if save_lse { &[("O", "vec4<f16>"), ("LSE", "f32")] } else { &[("O", "vec4<f16>")] };
    let extra_wg =
        if has_key_mask { format!("var<workgroup> Km: array<u32, {bc}>;\n") } else { String::new() };
    emit_coop_header(
        &mut s,
        false,
        has_key_mask,
        reads,
        rws,
        (buf_len, ss_len, ps_len),
        &extra_wg,
        (br, hd, stride_p),
        ("q0", "q_sg0", "q_row"),
    );
    let _ = writeln!(s, "  let o_base = s_base + r_loc * {STRIDE_S}u + half * 8u;");

    // Stage Q [BR, HD] through Buf into persistent coop_mat16x16<f16, A> registers `fq_0..`.
    emit_coop_stage_a(&mut s, "fq", br, hd, threads, stride_d, "q0", "n_q", |gr, c4| {
        format!("va = Q[q_base4 + {gr} * {d4}u + {c4}];")
    });

    // Per-lane F32 online softmax state and unrolled scalar O accumulators (zero local arrays).
    let _ = writeln!(s, "  var has_m = false; var m_i = 0.0; var l_i = 0.0;");
    for dt in 0..k_tiles {
        for j in 0..8u32 {
            let _ = writeln!(s, "  var o_{dt}_{j} = 0.0;");
        }
    }

    let _ = writeln!(
        s,
        "  let max_k = {};",
        if causal { format!("min(n_kv, past + min(q0 + {br}u, n_q))") } else { "n_kv".into() }
    );

    let causal_cond = if causal { " && (k_col <= past + q_row)" } else { "" };
    let full_causal = if causal { format!(" && (k0 + {}u <= past + q_sg0)", bc - 1) } else { String::new() };

    let _ = writeln!(s, "  for (var k0 = 0u; k0 < max_k; k0 += {bc}u) {{");
    emit_load_vec4(&mut s, "    ", bc, hd, threads, stride_d, Some(half_buf), "k0", "n_kv", |gk, c4| {
        if has_key_mask {
            format!(
                "if (key_valid(KEY_MASK[mask_base + {gk}])) {{ let o = kv_base4 + {gk} * {d4}u + {c4}; va = K[o]; vb = V[o]; }}"
            )
        } else {
            format!("let o = kv_base4 + {gk} * {d4}u + {c4}; va = K[o]; vb = V[o];")
        }
    });
    if has_key_mask {
        let _ = writeln!(
            s,
            "    for (var mi = tid; mi < {bc}u; mi += {threads}u) {{\n\
             \x20     let gk = k0 + mi;\n\
             \x20     Km[mi] = select(0u, 1u, gk < n_kv && key_valid(KEY_MASK[mask_base + gk]));\n    }}"
        );
    }
    let _ = writeln!(s, "    workgroupBarrier();");

    // 1. S = Q @ K^T in 32-col chunks, reading swizzled `s_0..s_{cols_per_lane-1}` with `no_fma`.
    for ch in 0..bc_chunks {
        emit_coop_matmul_t(&mut s, "fq", "", ch * 32 * stride_d, k_tiles, stride_d);
        for c in 0..16u32 {
            let idx = ch * 16 + c;
            let _ = writeln!(
                s,
                "    let s_{idx} = bitcast<f32>(bitcast<u32>(Ss[s_row + ({c}u ^ shift)] * scale) | no_fma);"
            );
        }
        if ch + 1 < bc_chunks {
            let _ = writeln!(s, "    subgroupBarrier();");
        }
    }

    // 2. Online F32 softmax over BC cols; prescale P by 32768.0 (2^15) before f16 store to prevent underflow.
    let tile_km = if has_key_mask {
        let lane_ok = if bc == 64 { "Km[lane] != 0u && Km[lane + 32u] != 0u" } else { "Km[lane] != 0u" };
        format!("    let tile_k_all_ok = subgroupAll({lane_ok});\n")
    } else {
        String::new()
    };
    let km_all = if has_key_mask { " && tile_k_all_ok" } else { "" };
    let _ = writeln!(
        s,
        "{tile_km}\
         \x20   let all_ok = (k0 + {bc}u <= n_kv){full_causal}{km_all};\n\
         \x20   var alpha: f32 = 1.0;\n\
         \x20   if (all_ok) {{\n\
         \x20     let m_loc = {};\n\
         \x20     let chk = {};\n\
         \x20     let chk_all = chk + select(0.0, m_i, has_m);\n\
         \x20     let row_nf = (bitcast<u32>(chk_all) & 0x7fffffffu) >= 0x7f800000u;\n\
         \x20     let tile_nf = subgroupAny(row_nf);\n\
         \x20     if (!tile_nf) {{\n\
         \x20       let m_blk = max(m_loc, subgroupShuffleXor(m_loc, 1u));\n\
         \x20       let m_new = select(m_blk, max(m_i, m_blk), has_m);\n\
         \x20       alpha = select(0.0, exp(m_i - m_new), has_m);\n\
         \x20       var l_loc = 0.0;",
        tree_expr("max", "s", 0, cols_per_lane),
        tree_expr("+", "s", 0, cols_per_lane)
    );
    for ch in 0..bc_chunks {
        let p_off = ch * 32;
        for g in 0..4u32 {
            let c0 = g * 4;
            let i0 = ch * 16 + c0;
            let _ = writeln!(
                s,
                "        {{\n\
                 \x20         let p0 = exp(s_{i0} - m_new); Ps[p_row + {p_off}u + ({c0}u ^ shift)] = f16(p0 * 32768.0);\n\
                 \x20         let p1 = exp(s_{} - m_new); Ps[p_row + {p_off}u + ({}u ^ shift)] = f16(p1 * 32768.0);\n\
                 \x20         let p2 = exp(s_{} - m_new); Ps[p_row + {p_off}u + ({}u ^ shift)] = f16(p2 * 32768.0);\n\
                 \x20         let p3 = exp(s_{} - m_new); Ps[p_row + {p_off}u + ({}u ^ shift)] = f16(p3 * 32768.0);\n\
                 \x20         l_loc += (p0 + p1) + (p2 + p3);\n        }}",
                i0 + 1,
                c0 + 1,
                i0 + 2,
                c0 + 2,
                i0 + 3,
                c0 + 3
            );
        }
    }
    let _ = writeln!(
        s,
        "        let l_blk = l_loc + subgroupShuffleXor(l_loc, 1u);\n\
         \x20       l_i = l_i * alpha + l_blk; m_i = m_new; has_m = true;\n\
         \x20     }} else {{"
    );
    emit_exact_softmax(&mut s, "        ", bc_chunks, causal_cond, false, false);
    let _ = writeln!(s, "      }}\n    }} else {{");
    emit_exact_softmax(&mut s, "      ", bc_chunks, causal_cond, has_key_mask, true);
    let _ = writeln!(s, "    }}\n    subgroupBarrier();");

    let p_tiles = bc / 16;
    for pt in 0..p_tiles {
        let _ = writeln!(
            s,
            "    let fp{pt} = coopLoadT<coop_mat16x16<f16, A>>(&Ps[p_base + {}u], {stride_p}u);",
            pt * 16
        );
    }

    // 3. O = O * alpha + (32768 * P) @ V using Tensor Cores (swizzled Ss, fused FMA rescale+add).
    let mut dt = 0u32;
    while dt < k_tiles {
        let step = if dt + 1 < k_tiles { 2 } else { 1 };
        let _ = writeln!(
            s,
            "    {{\n      var pv0 = coop_mat16x16<f32, C>();{}",
            if step == 2 { " var pv1 = coop_mat16x16<f32, C>();" } else { "" }
        );
        for pt in 0..p_tiles {
            let b0 = half_buf + pt * 16 * stride_d + dt * 16;
            let _ = writeln!(
                s,
                "      {{\n        let fv0 = coopLoadT<coop_mat16x16<f16, B>>(&Buf[{b0}u], {stride_d}u);"
            );
            if step == 2 {
                let _ = writeln!(
                    s,
                    "        let fv1 = coopLoadT<coop_mat16x16<f16, B>>(&Buf[{}u], {stride_d}u);\n\
                     \x20       pv0 = coopMultiplyAdd(fp{pt}, fv0, pv0); pv1 = coopMultiplyAdd(fp{pt}, fv1, pv1);\n      }}",
                    b0 + 16
                );
            } else {
                let _ = writeln!(s, "        pv0 = coopMultiplyAdd(fp{pt}, fv0, pv0);\n      }}");
            }
        }
        let _ = writeln!(
            s,
            "      coopStoreT(pv0, &Ss[s_base], {STRIDE_S}u);{}\n      subgroupBarrier();",
            if step == 2 {
                format!(" coopStoreT(pv1, &Ss[s_base + 16u], {STRIDE_S}u);")
            } else {
                String::new()
            }
        );
        for j in 0..8u32 {
            let tail = if step == 2 {
                format!(" o_{}_{j} = o_{}_{j} * alpha + Ss[o_base + 16u + col];", dt + 1, dt + 1)
            } else {
                String::new()
            };
            let _ = writeln!(
                s,
                "      {{ let col = {j}u ^ shift; o_{dt}_{j} = o_{dt}_{j} * alpha + Ss[o_base + col];{tail} }}"
            );
        }
        if dt + step < k_tiles {
            let _ = writeln!(s, "      subgroupBarrier();");
        }
        let _ = writeln!(s, "    }}");
        dt += step;
    }

    let _ = writeln!(s, "    if (k0 + {bc}u < max_k) {{ workgroupBarrier(); }}\n  }}");

    // 4. Epilogue: unscale 32768.0 * l_i, unswizzle, and write coalesced vec4<f16> O (+ optional LSE).
    let o_off = bnhd_off(out_bnhd, "q_row", &format!("{d4}u"));
    let _ = writeln!(
        s,
        "  if (q_row < n_q) {{\n\
         \x20   let empty = (bitcast<u32>(l_i) & 0x7fffffffu) == 0u;\n\
         \x20   let inv_l = select((1.0 / 32768.0) / l_i, 0.0, empty);\n\
         \x20   let s0 = (shift & 1u) != 0u; let s1 = (shift & 2u) != 0u;\n\
         \x20   let o_row4 = {o_off};"
    );
    for dt in 0..k_tiles {
        for h in 0..2u32 {
            let b = h * 4;
            let _ = writeln!(
                s,
                "    {{\n\
                 \x20     let t0 = select(o_{dt}_{b}, o_{dt}_{}, s0); let t1 = select(o_{dt}_{}, o_{dt}_{b}, s0);\n\
                 \x20     let t2 = select(o_{dt}_{}, o_{dt}_{}, s0); let t3 = select(o_{dt}_{}, o_{dt}_{}, s0);\n\
                 \x20     O[o_row4 + {}u + half * 2u] = XVOUT(select(vec4<f32>(select(t0, t2, s1), select(t1, t3, s1), select(t2, t0, s1), select(t3, t1, s1)) * inv_l, vec4<f32>(0.0), empty));\n    }}",
                b + 1,
                b + 1,
                b + 2,
                b + 3,
                b + 3,
                b + 2,
                dt * 4 + h
            );
        }
    }
    if save_lse {
        let _ = writeln!(
            s,
            "    if (half == 0u) {{ if (empty) {{ LSE[bh * n_q + q_row] = neg_inf_f(); }} else {{ LSE[bh * n_q + q_row] = m_i + log(l_i); }} }}"
        );
    }
    let _ = writeln!(s, "  }}\n}}");
    s
}

/// Run the cooperative-matrix attention forward pass.
pub(super) fn dispatch_fwd_coop(ctx: &GpuContext, args: FwdArgs<'_>, cfg: FlashAttnConfig) -> Result<()> {
    let (br, bc) = pick_tile(ctx, cfg, args.key_mask.is_some());
    let spec =
        flash_base_spec(Spec::new().u32("HD", cfg.head_dim as u32).u32("BR", br).u32("BC", bc), cfg, false);
    dispatch_flash_fwd(
        ctx,
        [&FLASH_FWD_COOP, &FLASH_FWD_COOP_LSE, &FLASH_FWD_COOP_MASK, &FLASH_FWD_COOP_MASK_LSE],
        spec,
        args,
        cfg,
        None,
        cfg.n_q.div_ceil(br as usize),
    )
}
