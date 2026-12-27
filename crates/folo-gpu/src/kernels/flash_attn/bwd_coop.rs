//! Tensor-Core (`coop_mat16x16<f16> -> f32`) FlashAttention-2 backward kernels (`dQ` and `dK`/`dV`).
//!
//! - Disjoint atomic-free workgroups: each workgroup owns `OUTER ∈ {16, 32, 64}` query rows for `dQ` or
//!   key/value rows for `dK`/`dV` (`1..=4` subgroups of 32 lanes, `16` rows per subgroup), streaming
//!   `INNER = 32` inner rows per shared-memory tile via coalesced 64-bit `vec4<f16>` loads.
//! - Resident operands (`Q`/`dO` in `bwd_dq`, `K`/`V` in `bwd_dkv`) are staged once through `Buf` into
//!   persistent `coop_mat16x16<f16, A>` registers (`fq_*`/`fdo_*` or `fk_*`/`fv_*`), eliminating resident
//!   shared-memory arrays and inner-loop `A`-fragment `ldmatrix` loads while cutting shared memory nearly
//!   in half (`OUTER = 64` fits in `<= 32 KiB` even at `hd = 128`).
//! - `bwd_dq` enables double-buffered register prefetching (`DOUBLE_BUF = true`) for `hd <= 64`,
//!   overlapping global/L2 loads of tile `t + 1` with Tensor-Core MMAs of tile `t` with 1 workgroup
//!   barrier per tile; `bwd_dkv` stays single-buffered for higher SM warp occupancy (4–5 WGs/SM).
//! - Zero shared-memory transposes across all backward GEMMs (`Q@K^T`, `dO@V^T`, `dS@K`, `K@Q^T`,
//!   `P^T@dO`, `V@dO^T`, `dS^T@Q`) and persistent `coop_mat16x16<f32, C>` register accumulators for
//!   `dQ`, `dK`, and `dV` (zero per-tile shared-memory accumulator roundtrips, coalesced `vec4<f16>`
//!   epilogue stores with hoisted `* scale`).
//! - Bank-conflict-free swizzled `Ss` (`STRIDE_S = 36`) reads with unrolled scalar registers, non-contracted
//!   `exp(f32(Ss * scale) - LSE)` matching `fwd_coop` (using a uniform zero bitmask `no_fma` to prevent
//!   driver `FMUL+FSUB -> FFMA` contraction on non-power-of-2 `scale`), subgroup-uniform interior fast paths,
//!   branchless `chk` non-finite detection, and scaled `Ps` reload (`f32(Ps) * p_scale`) for `dK` so `P`
//!   occupies only 1 live `p_scale` register across `dV`/`dP^T`.
//! - Subgroup-uniform finite-max dynamic scaling (`subgroupMax`, targeting `16384.0` in `f16` for `~10^9`
//!   intra-tile normal dynamic range and all-small subgroup support down to `1e-35`) for both `P^T` (in `dV`
//!   and `Ps` reload) and `dS`/`dS^T` (in `dQ`/`dK`), with per-element non-finite isolation (`NaN`/`Inf`
//!   never pollutes the scale or neighboring rows).

use std::fmt::Write as _;

use super::{
    BwdIn, COOP_PAD as PAD, COOP_SS_ELEMS_PER_SG as SS_ELEMS_PER_SG, COOP_STRIDE_S as STRIDE_S,
    FlashAttnConfig, assert_coop_bounds, bwd_reads, clamp_hd, clamp_outer_blk, coop_eligible,
    dispatch_flash_bwd, emit_coop_header, emit_coop_matmul_t, emit_coop_stage_a, emit_load_ls_ds,
    emit_load_vec4, flash_base_spec, pick_coop_outer,
};
use crate::context::GpuContext;
use crate::error::Result;
use crate::pipeline::{Access, KernelDef, Spec};

const INNER: u32 = 32;
const STRIDE_P: u32 = INNER + PAD; // 40 f16s (80 B): 16-B aligned for coopLoadT.
const PS_ELEMS_PER_SG: u32 = 16 * STRIDE_P; // 640 f16s

use Access::{Read as R, ReadWrite as RW};

static FLASH_BWD_DQ_COOP: KernelDef =
    KernelDef::generated("flash_attn_bwd_dq_coop", &[R, R, R, R, R, R, RW], gen_bwd_dq_coop);
static FLASH_BWD_DKV_COOP: KernelDef =
    KernelDef::generated("flash_attn_bwd_dkv_coop", &[R, R, R, R, R, R, RW, RW], gen_bwd_dkv_coop);

pub(super) static DEFS: &[&KernelDef] = &[&FLASH_BWD_DQ_COOP, &FLASH_BWD_DKV_COOP];

fn bwd_shared_bytes(outer: u32, hd: u32, with_ld: bool, double_buf: bool) -> u32 {
    let n_sg = outer / 16;
    let sd = hd + PAD;
    let buf_rows = if double_buf { 4 * INNER } else { 2 * INNER }.max(outer);
    let buf_bytes = buf_rows * sd * 2;
    let ss = n_sg * SS_ELEMS_PER_SG * 4;
    let ps = n_sg * PS_ELEMS_PER_SG * 2;
    let extra_ld = if with_ld { 2 * INNER * 4 } else { 0 };
    buf_bytes + ss + ps + extra_ld
}

pub(super) fn can_use_coop(ctx: &GpuContext, cfg: FlashAttnConfig) -> bool {
    coop_eligible(ctx, cfg, bwd_shared_bytes(16, cfg.head_dim as u32, true, false))
}

fn pick_outer(ctx: &GpuContext, cfg: FlashAttnConfig, n_outer: usize, with_ld: bool) -> u32 {
    let hd = cfg.head_dim as u32;
    pick_coop_outer(ctx, cfg, n_outer, |b| bwd_shared_bytes(b, hd, with_ld, false))
}

fn pick_dq_double_buf(ctx: &GpuContext, cfg: FlashAttnConfig, outer: u32) -> bool {
    let hd = cfg.head_dim as u32;
    let d4 = hd / 4;
    let threads = 32 * (outer / 16);
    hd <= 64
        && cfg.n_kv > INNER as usize
        && threads.is_multiple_of(d4)
        && (INNER * d4).is_multiple_of(threads)
        && bwd_shared_bytes(outer, hd, false, true) <= ctx.caps().max_workgroup_storage
}

/// Emit `if (all_ok) { ... } else { ... }` over `c in 0..16`, passing `(c, masked)` to `body`.
fn emit_all_ok_16(s: &mut String, ind: &str, mut body: impl FnMut(&mut String, u32, bool)) {
    let _ = writeln!(s, "{ind}if (all_ok) {{");
    for c in 0..16u32 {
        body(s, c, false);
    }
    let _ = writeln!(s, "{ind}}} else {{");
    for c in 0..16u32 {
        body(s, c, true);
    }
    let _ = writeln!(s, "{ind}}}");
}

/// Emit register prefetch of `[INNER, hd]` pair into `pa_0..`, `pb_0..` (requires `d4 | threads`).
fn emit_prefetch_pair_regs(
    s: &mut String,
    indent: &str,
    hd: u32,
    threads: u32,
    base_row: &str,
    limit: &str,
    load_body: impl Fn(&str, &str, &str, &str) -> String,
) {
    let row_step = threads / (hd / 4);
    for u in 0..(INNER / row_step) {
        let r_expr = if u == 0 { "ld_r0".to_string() } else { format!("(ld_r0 + {}u)", u * row_step) };
        let _ = writeln!(
            s,
            "{indent}{{ let gr = {base_row} + {r_expr};\n\
             {indent}  if (gr < {limit}) {{ {} }} else {{ pa_{u} = vec4<f16>(f16(0.0)); pb_{u} = vec4<f16>(f16(0.0)); }} }}",
            load_body("gr", "ld_c4", &format!("pa_{u}"), &format!("pb_{u}"))
        );
    }
}

/// Emit shared-memory store of prefetched registers `pa_0..`, `pb_0..` into `Buf[slot_expr ..]`.
fn emit_store_pair_regs(
    s: &mut String,
    indent: &str,
    hd: u32,
    threads: u32,
    stride_d: u32,
    slot_expr: &str,
    b_off: u32,
) {
    let row_step = threads / (hd / 4);
    for u in 0..(INNER / row_step) {
        let _ = writeln!(
            s,
            "{indent}{{ let sb = {slot_expr} + (ld_r0 + {}u) * {stride_d}u + ld_c0;\n\
             {indent}  Buf[sb] = pa_{u}.x; Buf[sb + 1u] = pa_{u}.y; Buf[sb + 2u] = pa_{u}.z; Buf[sb + 3u] = pa_{u}.w;\n\
             {indent}  Buf[sb + {b_off}u] = pb_{u}.x; Buf[sb + {}u] = pb_{u}.y; Buf[sb + {}u] = pb_{u}.z; Buf[sb + {}u] = pb_{u}.w; }}",
            u * row_step,
            b_off + 1,
            b_off + 2,
            b_off + 3
        );
    }
}

/// Emit `acc_{dt} += (Ps @ Buf[slot_expr + b_off]) * scale_var` directly into persistent `coop_mat16x16<f32, C>` registers.
#[allow(clippy::too_many_arguments)]
fn emit_accum_scaled(
    s: &mut String,
    slot_expr: &str,
    b_off: u32,
    acc_pfx: &str,
    scale_var: &str,
    k_tiles: u32,
    stride_d: u32,
    pair_ilp: bool,
) {
    let _ = writeln!(
        s,
        "    {{\n\
         \x20     let fp0 = coopLoadT<coop_mat16x16<f16, A>>(&Ps[p_base], {STRIDE_P}u);\n\
         \x20     let fp1 = coopLoadT<coop_mat16x16<f16, A>>(&Ps[p_base + 16u], {STRIDE_P}u);"
    );
    let mut dt = 0u32;
    while dt < k_tiles {
        let step = if pair_ilp && dt + 1 < k_tiles { 2 } else { 1 };
        let _ = writeln!(s, "      {{");
        for k in 0..step {
            let _ = writeln!(
                s,
                "        let fb0{k} = coopLoadT<coop_mat16x16<f16, B>>(&Buf[{slot_expr} + {}u], {stride_d}u);",
                b_off + (dt + k) * 16
            );
        }
        for k in 0..step {
            let _ = writeln!(s, "        var r{k} = coopMultiplyAdd(fp0, fb0{k}, coop_mat16x16<f32, C>());");
        }
        for k in 0..step {
            let _ = writeln!(
                s,
                "        let fb1{k} = coopLoadT<coop_mat16x16<f16, B>>(&Buf[{slot_expr} + {}u], {stride_d}u);",
                b_off + 16 * stride_d + (dt + k) * 16
            );
        }
        for k in 0..step {
            let _ = writeln!(
                s,
                "        r{k} = coopMultiplyAdd(fp1, fb1{k}, r{k});\n        {acc_pfx}_{} = {acc_pfx}_{} + r{k} * {scale_var};",
                dt + k,
                dt + k
            );
        }
        let _ = writeln!(s, "      }}");
        dt += step;
    }
    let _ = writeln!(s, "    }}");
}

fn emit_scale_factors(s: &mut String, max_var: &str, out_scale: &str) {
    let _ = writeln!(
        s,
        "      let gm = subgroupMax({max_var});\n\
         \x20     let use_sc = gm > 1e-35; let hi_sc = gm > 1e-30;\n\
         \x20     let inv_sc = select(0.0, select(1.0 / gm, 16384.0 / gm, hi_sc), use_sc);\n\
         \x20     {out_scale} = select(1.0, select(gm, gm * (1.0 / 16384.0), hi_sc), use_sc);"
    );
}

/// Emit subgroup-uniform finite-max dynamic scaling of 16 per-lane values (`val_expr(0..16)`) into
/// `Ps[p_row + (c ^ shift)]`, using a branchless fast path when `!subgroupAny(has_nf)`, writing
/// caller-declared `out_scale` (`f32`) + `subgroupBarrier()`.
fn emit_scale_to_ps(s: &mut String, out_scale: &str, val_expr: impl Fn(u32) -> String) {
    let _ = writeln!(
        s,
        "    let has_nf = (bitcast<u32>(chk) & 0x7fffffffu) >= 0x7f800000u;\n\
         \x20   let tile_nf = subgroupAny(has_nf);\n\
         \x20   if (!tile_nf) {{"
    );
    emit_scale_factors(s, "lm", out_scale);
    for c in 0..16u32 {
        let v = val_expr(c);
        let _ = writeln!(s, "      Ps[p_row + ({c}u ^ shift)] = f16({v} * inv_sc);");
    }
    let _ = writeln!(s, "    }} else {{\n      var lm_fin = 0.0;");
    for c in 0..16u32 {
        let v = val_expr(c);
        let _ = writeln!(
            s,
            "      {{ let v = {v}; if ((bitcast<u32>(v) & 0x7fffffffu) < 0x7f800000u) {{ lm_fin = max(lm_fin, abs(v)); }} }}"
        );
    }
    emit_scale_factors(s, "lm_fin", out_scale);
    for c in 0..16u32 {
        let v = val_expr(c);
        let _ = writeln!(
            s,
            "      {{ let v = {v}; let fin = (bitcast<u32>(v) & 0x7fffffffu) < 0x7f800000u;\n\
             \x20       Ps[p_row + ({c}u ^ shift)] = select(XOUT(v), f16(clamp(v * inv_sc, -32768.0, 32768.0)), fin); }}"
        );
    }
    let _ = writeln!(s, "    }}\n    subgroupBarrier();");
}

/// Emit coalesced `vec4<f16>` epilogue storing `acc_0..acc_{k_tiles-1}` (with optional `* scale_expr`) via `Ss`.
#[allow(clippy::too_many_arguments)]
fn emit_epilogue_vec4(
    s: &mut String,
    acc_pfx: &str,
    out_buf: &str,
    base_v4: &str,
    outer0: &str,
    limit: &str,
    k_tiles: u32,
    scale_expr: Option<&str>,
) {
    let d4 = k_tiles * 4;
    let mul_s = scale_expr.map(|e| format!(" * {e}")).unwrap_or_default();
    let _ = writeln!(
        s,
        "  {{\n\
         \x20   let er = lane >> 2u; let ec4 = lane & 3u; let ec = ec4 * 4u;\n\
         \x20   let row0 = {outer0} + sg * 16u + er; let row1 = row0 + 8u;\n\
         \x20   let e0 = s_base + er * {STRIDE_S}u + ec; let e1 = e0 + {}u;",
        8 * STRIDE_S
    );
    let mut dt = 0u32;
    while dt < k_tiles {
        let pair = dt + 1 < k_tiles;
        let last = if pair { dt + 2 >= k_tiles } else { dt + 1 >= k_tiles };
        let _ = writeln!(s, "    coopStoreT({acc_pfx}_{dt}, &Ss[s_base], {STRIDE_S}u);");
        if pair {
            let _ = writeln!(s, "    coopStoreT({acc_pfx}_{}, &Ss[s_base + 16u], {STRIDE_S}u);", dt + 1);
        }
        let _ = writeln!(s, "    subgroupBarrier();");
        for (row, e) in [("row0", "e0"), ("row1", "e1")] {
            let _ =
                writeln!(s, "    if ({row} < {limit}) {{\n      let o = {base_v4} + {row} * {d4}u + ec4;");
            for p in 0..=u32::from(pair) {
                let s0 = p * 16;
                let _ = writeln!(
                    s,
                    "      {out_buf}[o + {}u] = XVOUT(vec4<f32>(Ss[{e} + {s0}u], Ss[{e} + {}u], Ss[{e} + {}u], Ss[{e} + {}u]){mul_s});",
                    (dt + p) * 4,
                    s0 + 1,
                    s0 + 2,
                    s0 + 3
                );
            }
            let _ = writeln!(s, "    }}");
        }
        if !last {
            let _ = writeln!(s, "    subgroupBarrier();");
        }
        dt += if pair { 2 } else { 1 };
    }
    let _ = writeln!(s, "  }}");
}

fn emit_ds_scale_accum(
    s: &mut String,
    (slot_expr, acc_pfx, ds_pfx): (&str, &str, &str),
    (ok_decl, lc_decl): (&str, &str),
    (k_tiles, stride_d, pair_ilp): (u32, u32, bool),
    raw_expr: impl Fn(u32) -> String,
) {
    let _ = writeln!(s, "    var lm = 0.0; var chk = 0.0;");
    emit_all_ok_16(s, "    ", |s, c, masked| {
        let raw = raw_expr(c);
        let (ok, ds_expr) = if masked { (ok_decl, format!("select(0.0, {raw}, ok)")) } else { ("", raw) };
        let _ = writeln!(
            s,
            "      {{ let col = {c}u ^ shift; {lc_decl}{ok}let ds = {ds_expr}; {ds_pfx}_{c} = ds; let a = abs(ds); lm = max(lm, a); chk += a; }}"
        );
    });
    let _ = writeln!(s, "    var ds_scale: f32 = 1.0;");
    emit_scale_to_ps(s, "ds_scale", |c| format!("{ds_pfx}_{c}"));
    emit_accum_scaled(s, slot_expr, 0, acc_pfx, "ds_scale", k_tiles, stride_d, pair_ilp);
}

fn gen_bwd_dq_coop(spec: &Spec) -> String {
    let (hd, br) = (clamp_hd(spec), clamp_outer_blk(spec, "OUTER"));
    let (n_sg, k_tiles, d4, stride_d) = (br / 16, hd / 16, hd / 4, hd + PAD);
    let threads = 32 * n_sg;
    let (causal, out_bnhd) = (spec.get_bool("CAUSAL"), spec.get_bool("OUT_BNHD"));
    let double_buf = spec.get_bool("DOUBLE_BUF")
        && hd <= 64
        && threads.is_multiple_of(d4)
        && (INNER * d4).is_multiple_of(threads);

    let (half_buf, ss_len, ps_len) = (INNER * stride_d, n_sg * SS_ELEMS_PER_SG, n_sg * PS_ELEMS_PER_SG);
    let slot_stride = 2 * half_buf;
    let buf_len = (if double_buf { 4 * INNER } else { 2 * INNER }).max(br) * stride_d;
    let max_slot = if double_buf { slot_stride } else { 0 };
    assert_coop_bounds(
        "flash_attn_bwd_dq_coop",
        (n_sg, k_tiles, stride_d, STRIDE_P),
        (max_slot + half_buf, 16),
        (buf_len, ss_len, ps_len),
        16,
    );

    let mut s = String::with_capacity(8192);
    emit_coop_header(
        &mut s,
        true,
        &bwd_reads("vec4<f16>"),
        &[("DQ", "vec4<f16>")],
        (buf_len, ss_len, ps_len),
        "",
        (br, hd, STRIDE_P),
        ("q0", "q_sg0", "q_row"),
    );

    emit_coop_stage_a(&mut s, "fq", br, hd, threads, stride_d, "q0", "n_q", |gr, c4| {
        format!("va = Q[q_base4 + {gr} * {d4}u + {c4}];")
    });
    emit_coop_stage_a(&mut s, "fdo", br, hd, threads, stride_d, "q0", "n_q", |gr, c4| {
        if out_bnhd {
            format!("va = DO[((bi * n_q + {gr}) * heads + hi) * {d4}u + {c4}];")
        } else {
            format!("va = DO[q_base4 + {gr} * {d4}u + {c4}];")
        }
    });
    let _ = writeln!(
        s,
        "  var l_i = -1e38; var d_i = 0.0;\n\
         \x20 if (q_row < n_q) {{ l_i = LSE[bh * n_q + q_row]; d_i = D[bh * n_q + q_row]; }}\n\
         \x20 let row_ok = (q_row < n_q) && lse_valid(l_i);\n\
         \x20 let sg_rows_ok = subgroupAll(row_ok);"
    );

    for dt in 0..k_tiles {
        let _ = writeln!(s, "  var dq_{dt} = coop_mat16x16<f32, C>();");
    }
    let _ = writeln!(
        s,
        "  let max_k = {};",
        if causal { format!("min(n_kv, past + min(q0 + {br}u, n_q))") } else { "n_kv".into() }
    );

    let causal_cond = if causal { " && (k_col <= past + q_row)" } else { "" };
    let full_causal = if causal { " && (k0 + 31u <= past + q_sg0)" } else { "" };
    let slot_expr = if double_buf { "cur_off" } else { "0u" };

    if double_buf {
        let iters = INNER / (threads / d4);
        let _ = writeln!(
            s,
            "  let ld_r0 = tid / {d4}u; let ld_c4 = tid - ld_r0 * {d4}u; let ld_c0 = ld_c4 * 4u;\n\
             \x20 let nt = (max_k + {}u) / {INNER}u;",
            INNER - 1
        );
        for u in 0..iters {
            let _ = writeln!(s, "  var pa_{u} = vec4<f16>(f16(0.0)); var pb_{u} = vec4<f16>(f16(0.0));");
        }
        let _ = writeln!(s, "  if (nt > 0u) {{");
        emit_prefetch_pair_regs(&mut s, "    ", hd, threads, "0u", "n_kv", |gk, c4, a, b| {
            format!("let o = kv_base4 + {gk} * {d4}u + {c4}; {a} = K[o]; {b} = V[o];")
        });
        emit_store_pair_regs(&mut s, "    ", hd, threads, stride_d, "0u", half_buf);
        let _ = writeln!(
            s,
            "  }}\n  workgroupBarrier();\n\
             \x20 for (var t = 0u; t < nt; t += 1u) {{\n\
             \x20   let k0 = t * {INNER}u; let cur_off = (t & 1u) * {slot_stride}u;\n\
             \x20   let nxt_off = ((t + 1u) & 1u) * {slot_stride}u; let more = t + 1u < nt;\n\
             \x20   if (more) {{\n      let k_nxt = k0 + {INNER}u;"
        );
        emit_prefetch_pair_regs(&mut s, "      ", hd, threads, "k_nxt", "n_kv", |gk, c4, a, b| {
            format!("let o = kv_base4 + {gk} * {d4}u + {c4}; {a} = K[o]; {b} = V[o];")
        });
        let _ = writeln!(s, "    }}");
    } else {
        let _ = writeln!(s, "  for (var k0 = 0u; k0 < max_k; k0 += {INNER}u) {{");
        emit_load_vec4(
            &mut s,
            "    ",
            INNER,
            hd,
            threads,
            stride_d,
            Some(half_buf),
            "k0",
            "n_kv",
            |gk, c4| format!("let o = kv_base4 + {gk} * {d4}u + {c4}; va = K[o]; vb = V[o];"),
        );
        let _ = writeln!(s, "    workgroupBarrier();");
    }

    let _ = writeln!(s, "    let all_ok = sg_rows_ok && (k0 + 32u <= n_kv){full_causal};");
    emit_coop_matmul_t(&mut s, "fq", slot_expr, 0, k_tiles, stride_d);
    for c in 0..16u32 {
        let _ = writeln!(s, "    var p_{c}: f32;");
    }
    let dq_ok =
        format!("let k_col = k0 + half * 16u + col; let ok = row_ok && (k_col < n_kv){causal_cond}; ");
    emit_all_ok_16(&mut s, "    ", |s, c, masked| {
        let (ok_decl, p_expr) =
            if masked { (dq_ok.as_str(), "select(0.0, exp(sv - l_i), ok)") } else { ("", "exp(sv - l_i)") };
        let _ = writeln!(
            s,
            "      {{ let col = {c}u ^ shift; {ok_decl}let sv = bitcast<f32>(bitcast<u32>(Ss[s_row + col] * scale) | no_fma); p_{c} = {p_expr}; }}"
        );
    });
    let _ = writeln!(s, "    subgroupBarrier();");

    emit_coop_matmul_t(&mut s, "fdo", slot_expr, half_buf, k_tiles, stride_d);
    emit_ds_scale_accum(
        &mut s,
        (slot_expr, "dq", "p"),
        (&dq_ok, ""),
        (k_tiles, stride_d, k_tiles <= 4),
        |c| format!("p_{c} * (Ss[s_row + col] - d_i)"),
    );

    if double_buf {
        let _ = writeln!(s, "    if (more) {{");
        emit_store_pair_regs(&mut s, "      ", hd, threads, stride_d, "nxt_off", half_buf);
        let _ = writeln!(s, "      workgroupBarrier();\n    }}\n  }}");
    } else {
        let _ = writeln!(s, "    workgroupBarrier();\n  }}");
    }

    emit_epilogue_vec4(&mut s, "dq", "DQ", "q_base4", "q0", "n_q", k_tiles, Some("scale"));
    let _ = writeln!(s, "}}");
    s
}

fn gen_bwd_dkv_coop(spec: &Spec) -> String {
    let (hd, bc) = (clamp_hd(spec), clamp_outer_blk(spec, "OUTER"));
    let (n_sg, k_tiles, d4, stride_d) = (bc / 16, hd / 16, hd / 4, hd + PAD);
    let threads = 32 * n_sg;
    let (causal, out_bnhd, need_dk, need_dv) = (
        spec.get_bool("CAUSAL"),
        spec.get_bool("OUT_BNHD"),
        spec.get_bool("NEED_DK"),
        spec.get_bool("NEED_DV"),
    );

    let (half_buf, ss_len, ps_len) = (INNER * stride_d, n_sg * SS_ELEMS_PER_SG, n_sg * PS_ELEMS_PER_SG);
    let buf_len = (2 * INNER).max(bc) * stride_d;
    assert_coop_bounds(
        "flash_attn_bwd_dkv_coop",
        (n_sg, k_tiles, stride_d, STRIDE_P),
        (half_buf, 16),
        (buf_len, ss_len, ps_len),
        16,
    );

    let mut s = String::with_capacity(8192);
    emit_coop_header(
        &mut s,
        true,
        &bwd_reads("vec4<f16>"),
        &[("DK", "vec4<f16>"), ("DV", "vec4<f16>")],
        (buf_len, ss_len, ps_len),
        &format!("var<workgroup> Ls: array<f32, {INNER}>;\nvar<workgroup> Ds: array<f32, {INNER}>;\n"),
        (bc, hd, STRIDE_P),
        ("k0", "k_sg0", "k_row"),
    );
    let _ = writeln!(s, "  let sg_k_ok = k_sg0 + 16u <= n_kv;");

    if !need_dk && !need_dv {
        let _ = writeln!(s, "}}");
        return s;
    }

    emit_coop_stage_a(&mut s, "fk", bc, hd, threads, stride_d, "k0", "n_kv", |gk, c4| {
        format!("va = K[kv_base4 + {gk} * {d4}u + {c4}];")
    });
    if need_dk {
        emit_coop_stage_a(&mut s, "fv", bc, hd, threads, stride_d, "k0", "n_kv", |gk, c4| {
            format!("va = V[kv_base4 + {gk} * {d4}u + {c4}];")
        });
        for dt in 0..k_tiles {
            let _ = writeln!(s, "  var dk_{dt} = coop_mat16x16<f32, C>();");
        }
    }
    if need_dv {
        for dt in 0..k_tiles {
            let _ = writeln!(s, "  var dv_{dt} = coop_mat16x16<f32, C>();");
        }
    }
    let _ =
        writeln!(s, "  let q0_start = {};", if causal { "select(0u, k0 - past, k0 > past)" } else { "0u" });

    let causal_cond = if causal { " && (k_row <= past + q_col)" } else { "" };
    let full_causal = if causal { " && (k_sg0 + 15u <= past + q0)" } else { "" };
    let reload_p_from_ps = need_dv && need_dk;

    let _ = writeln!(s, "  for (var q0 = q0_start; q0 < n_q; q0 += {INNER}u) {{");
    emit_load_vec4(&mut s, "    ", INNER, hd, threads, stride_d, Some(half_buf), "q0", "n_q", |gq, c4| {
        if out_bnhd {
            format!(
                "va = Q[q_base4 + {gq} * {d4}u + {c4}]; vb = DO[((bi * n_q + {gq}) * heads + hi) * {d4}u + {c4}];"
            )
        } else {
            format!("let o = q_base4 + {gq} * {d4}u + {c4}; va = Q[o]; vb = DO[o];")
        }
    });
    s.push_str(&emit_load_ls_ds(INNER));
    let _ = writeln!(
        s,
        "    workgroupBarrier();\n\
         \x20   let ls_ok = subgroupAll(lse_valid(Ls[lane]));\n\
         \x20   let all_ok = sg_k_ok && (q0 + 32u <= n_q){full_causal} && ls_ok;"
    );

    emit_coop_matmul_t(&mut s, "fk", "0u", 0, k_tiles, stride_d);
    let p_ind = if need_dv { "      " } else { "    " };
    if need_dv {
        // Scope `p_0..p_15` so only scalar `p_scale` stays live across `dV` and `dP^T`.
        let _ = writeln!(s, "    var p_scale: f32 = 1.0;\n    {{");
    }
    for c in 0..16u32 {
        let _ = writeln!(s, "{p_ind}var p_{c}: f32;");
    }
    if need_dv {
        let _ = writeln!(s, "{p_ind}var lm = 0.0; var chk = 0.0;");
    }
    let dkv_ok = format!(
        "let q_col = q0 + lc; let l_q = Ls[lc]; let ok = (k_row < n_kv) && (q_col < n_q) && lse_valid(l_q){causal_cond}; "
    );
    emit_all_ok_16(&mut s, p_ind, |s, c, masked| {
        let tail = if need_dv { " lm = max(lm, pv); chk += pv;" } else { "" };
        let (ok_decl, pv_expr) = if masked {
            (dkv_ok.as_str(), "select(0.0, exp(sv - l_q), ok)")
        } else {
            ("", "exp(sv - Ls[lc])")
        };
        let _ = writeln!(
            s,
            "{p_ind}  {{ let col = {c}u ^ shift; let lc = half * 16u + col; {ok_decl}\
             let sv = bitcast<f32>(bitcast<u32>(Ss[s_row + col] * scale) | no_fma); let pv = {pv_expr}; p_{c} = pv;{tail} }}"
        );
    });
    if need_dv {
        emit_scale_to_ps(&mut s, "p_scale", |c| format!("p_{c}"));
        let _ = writeln!(s, "    }}");
        emit_accum_scaled(&mut s, "0u", half_buf, "dv", "p_scale", k_tiles, stride_d, k_tiles <= 2);
    } else {
        let _ = writeln!(s, "    subgroupBarrier();");
    }

    if need_dk {
        emit_coop_matmul_t(&mut s, "fv", "0u", half_buf, k_tiles, stride_d);
        let ds_pfx = if reload_p_from_ps { "ds" } else { "p" };
        if reload_p_from_ps {
            for c in 0..16u32 {
                let _ = writeln!(s, "    var ds_{c}: f32;");
            }
        }
        emit_ds_scale_accum(
            &mut s,
            ("0u", "dk", ds_pfx),
            (&dkv_ok, "let lc = half * 16u + col; "),
            (k_tiles, stride_d, k_tiles <= 2),
            |c| {
                let p_val = if reload_p_from_ps {
                    "(f32(Ps[p_row + col]) * p_scale)".into()
                } else {
                    format!("p_{c}")
                };
                format!("{p_val} * (Ss[s_row + col] - Ds[lc])")
            },
        );
    }
    let _ = writeln!(s, "    workgroupBarrier();\n  }}");

    if need_dk {
        emit_epilogue_vec4(&mut s, "dk", "DK", "kv_base4", "k0", "n_kv", k_tiles, Some("scale"));
        if need_dv {
            let _ = writeln!(s, "  subgroupBarrier();");
        }
    }
    if need_dv {
        emit_epilogue_vec4(&mut s, "dv", "DV", "kv_base4", "k0", "n_kv", k_tiles, None);
    }
    let _ = writeln!(s, "}}");
    s
}

pub(super) fn dispatch_bwd_dq_coop(
    ctx: &GpuContext,
    bwd_in: BwdIn<'_>,
    dq: &wgpu::Buffer,
    cfg: FlashAttnConfig,
) -> Result<()> {
    let br = pick_outer(ctx, cfg, cfg.n_q, false);
    let spec = flash_base_spec(
        Spec::new()
            .u32("HD", cfg.head_dim as u32)
            .u32("OUTER", br)
            .bool("DOUBLE_BUF", pick_dq_double_buf(ctx, cfg, br)),
        cfg,
        false,
    );
    dispatch_flash_bwd(ctx, &FLASH_BWD_DQ_COOP, spec, bwd_in, &[dq], cfg, None, cfg.n_q.div_ceil(br as usize))
}

pub(super) fn dispatch_bwd_dkv_coop(
    ctx: &GpuContext,
    bwd_in: BwdIn<'_>,
    dk: Option<&wgpu::Buffer>,
    dv: Option<&wgpu::Buffer>,
    cfg: FlashAttnConfig,
) -> Result<()> {
    let bc = pick_outer(ctx, cfg, cfg.n_kv, true);
    let spec = flash_base_spec(Spec::new().u32("HD", cfg.head_dim as u32).u32("OUTER", bc), cfg, false)
        .bool("NEED_DK", dk.is_some())
        .bool("NEED_DV", dv.is_some());
    let d = ctx.dummy();
    dispatch_flash_bwd(
        ctx,
        &FLASH_BWD_DKV_COOP,
        spec,
        bwd_in,
        &[dk.unwrap_or(d), dv.unwrap_or(d)],
        cfg,
        None,
        cfg.n_kv.div_ceil(bc as usize),
    )
}
