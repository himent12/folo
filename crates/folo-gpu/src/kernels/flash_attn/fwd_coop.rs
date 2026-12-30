//! Tensor-Core (`coop_mat16x16<f16> -> f32`) online-softmax FlashAttention forward kernel.
//!
//! - One workgroup owns `BR ∈ {16, 32, 64}` query rows (16 per 32-lane subgroup) and streams `BC` keys per
//!   tile. `Q` stays in persistent cooperative registers; `K`, `V`, scores, `P` and `P @ V` pass through
//!   `vec4` shared arrays ([`CoopTile`]), with one staging buffer and all loads of a tile in flight together.
//! - `O` accumulates in `vec4<f32>` registers as `O * alpha + P @ V`, one 16-column fragment at a time. Keeping
//!   it in cooperative registers and rescaling only when the running max grows was faster on flat logits, but
//!   needs cooperative loads in a branch that differs between subgroups (condition 3 of
//!   `coop::support::experimental_opt_in` forbids that), and the workgroup-uniform form was slower than this.
//! - `P` is scaled by `2^15` before the `f16` conversion (undone by `(1 / 32768) / l_i` in the epilogue), so
//!   weights down to `~2e-9` stay normal `f16` numbers.
//! - Finite tiles take a vectorized path, with a bit mask for the keys a row may see (causal, key mask, end of
//!   the sequence); tiles with `NaN` or `Inf` logits take the exact scalar path.
//! - Causal tiles keep `NaN` and `Inf` in `V` away from the rows that must not see them (`coop_wgsl::WGSL_FLAGS`).
//! - A key mask is read once per tile as a subgroup ballot, one tile ahead, and tiles without a visible key are
//!   skipped before their `K` and `V` are read.

use std::fmt::Write as _;

use super::coop_wgsl::{
    CoopTile, clamp_hd, clamp_outer_blk, coop_eligible, emit_flagged_rows, emit_key_ballot, emit_next_keys,
    key_bit_guard, lane_of, pick_coop_outer, reduce4,
};
use super::{FlashAttnConfig, FwdArgs, bnhd_off, dispatch_flash_fwd, flash_base_spec};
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

/// Padded score stride: the forward reads 16-column `P @ V` fragments, which conflict less at 40 than at 36.
const STRIDE_S: u32 = 40;

fn tile(hd: u32, outer: u32, inner: u32) -> CoopTile {
    CoopTile { hd, outer, inner, stride_s: STRIDE_S }
}

pub(super) fn can_use_coop(ctx: &GpuContext, cfg: FlashAttnConfig) -> bool {
    coop_eligible(ctx, cfg, tile(cfg.head_dim as u32, 16, 32).shared_bytes())
}

fn pick_tile(ctx: &GpuContext, cfg: FlashAttnConfig) -> (u32, u32) {
    let hd = cfg.head_dim as u32;
    let br = pick_coop_outer(ctx, cfg, cfg.n_q, |b| tile(hd, b, 32).shared_bytes());
    let bc =
        if hd <= 32 && cfg.n_kv > 32 && tile(hd, br, 64).shared_bytes() <= ctx.caps().max_workgroup_storage {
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

/// Emit `ok_{g}`, the visible keys of the lane's logits `sv_{g}`. Only partial and non-finite tiles need them.
fn emit_ok(s: &mut String, ind: &str, n_vec: u32) {
    for g in 0..n_vec {
        let _ = writeln!(s, "{ind}let ok_{g} = ok4(okb_{} >> (16u * half), {}u);", g / 4, g % 4);
    }
}

/// Emit the online softmax of a finite tile: updates `alpha`, `m_i`, `l_i`, `has_m` and stores `P`.
///
/// With `partial`, only the columns in `okb_{chunk}` count and `row_any` tells whether the row has one.
fn emit_finite_softmax(s: &mut String, ind: &str, n_vec: u32, partial: bool) {
    if partial {
        emit_ok(s, ind, n_vec);
    }
    // Hidden keys count as `-F32::MAX`, which no finite logit is below.
    let sv = |g: u32| {
        if partial {
            format!("select(vec4<f32>(-3.4028234663852886e38), sv_{g}, ok_{g})")
        } else {
            format!("sv_{g}")
        }
    };
    let mut mx = sv(0);
    for g in 1..n_vec {
        mx = format!("max({mx}, {})", sv(g));
    }
    let _ = writeln!(
        s,
        "{ind}let mx = {mx}; let m_loc = {};\n\
         {ind}let m_blk = max(m_loc, subgroupShuffleXor(m_loc, 1u));",
        reduce4("max", "mx")
    );
    if partial {
        let _ = writeln!(
            s,
            "{ind}let m_new = select(m_i, select(m_blk, max(m_i, m_blk), has_m), row_any);\n\
             {ind}alpha = select(1.0, select(0.0, exp(m_i - m_new), has_m), row_any);"
        );
    } else {
        let _ = writeln!(
            s,
            "{ind}let m_new = select(m_blk, max(m_i, m_blk), has_m);\n\
             {ind}alpha = select(0.0, exp(m_i - m_new), has_m);"
        );
    }
    let _ = writeln!(s, "{ind}var l4 = vec4<f32>(0.0);");
    for g in 0..n_vec {
        let p = format!("exp(sv_{g} - m_new)");
        let p = if partial { format!("select(vec4<f32>(0.0), {p}, ok_{g})") } else { p };
        let _ = writeln!(
            s,
            "{ind}{{ let p = {p}; l4 += p; Ps[p_row + {}u] = vec4<f16>(p * 32768.0); }}",
            g / 4 * 8 + g % 4
        );
    }
    let _ = writeln!(
        s,
        "{ind}let l_loc = {};\n\
         {ind}l_i = l_i * alpha + (l_loc + subgroupShuffleXor(l_loc, 1u)); m_i = m_new; has_m = {};",
        reduce4("+", "l4"),
        if partial { "has_m || row_any" } else { "true" }
    );
}

/// Emit the online softmax of a tile that holds `NaN` or `Inf` logits (or follows one), over the columns in
/// `ok_{g}`: `NaN` poisons its row only, and `-Inf` logits weigh exactly zero.
fn emit_exact_softmax(s: &mut String, ind: &str, n_vec: u32) {
    emit_ok(s, ind, n_vec);
    let _ = writeln!(s, "{ind}var has_loc = 0u; var m_loc = 0.0; var any_nan = 0u;");
    for i in 0..4 * n_vec {
        let (v, ok) = (lane_of("sv", i), lane_of("ok", i));
        let _ = writeln!(
            s,
            "{ind}if ({ok}) {{ if (isnan1({v})) {{ any_nan = 1u; }} else {{ m_loc = select(max(m_loc, {v}), {v}, has_loc == 0u); has_loc = 1u; }} }}"
        );
    }
    let _ = writeln!(
        s,
        "{ind}let other_has = subgroupShuffleXor(has_loc, 1u) != 0u; let other_m = subgroupShuffleXor(m_loc, 1u);\n\
         {ind}let blk_nan = (any_nan | subgroupShuffleXor(any_nan, 1u)) != 0u;\n\
         {ind}var m_blk = select(other_m, select(m_loc, max(m_loc, other_m), other_has), has_loc != 0u);\n\
         {ind}if (blk_nan) {{ m_blk = qnan_f(); }}\n\
         {ind}let m_i_neginf = !has_m || (bitcast<u32>(m_i) == 0xff800000u);\n\
         {ind}let m_new = select(m_i, select(m_blk, max_nan(m_i, m_blk), has_m), row_any);\n\
         {ind}alpha = select(1.0, select(exp(select(m_new, m_i, !m_i_neginf) - m_new), 0.0, m_i_neginf), row_any);\n\
         {ind}let m_new_nan = isnan1(m_new); var l4 = vec4<f32>(0.0);"
    );
    for g in 0..n_vec {
        let _ = writeln!(
            s,
            "{ind}{{ let live = ok_{g} & (vec4<bool>(m_new_nan) | (bitcast<vec4<u32>>(sv_{g}) != vec4<u32>(0xff800000u)));\n\
             {ind}  let p = select(vec4<f32>(0.0), exp(select(vec4<f32>(m_new), sv_{g}, live) - m_new), live);\n\
             {ind}  l4 += p; Ps[p_row + {}u] = vec4<f16>(p * 32768.0); }}",
            g / 4 * 8 + g % 4
        );
    }
    let _ = writeln!(
        s,
        "{ind}let l_loc = {};\n\
         {ind}l_i = l_i * alpha + (l_loc + subgroupShuffleXor(l_loc, 1u)); m_i = m_new; has_m = has_m || row_any;",
        reduce4("+", "l4")
    );
}

fn gen_fwd_coop(spec: &Spec, save_lse: bool, has_key_mask: bool) -> String {
    let bc = clamp_bc(spec);
    let t = tile(clamp_hd(spec), clamp_outer_blk(spec, "BR"), bc);
    let (k_tiles, d4, chunks) = (t.k_tiles(), t.d4(), bc / 32);
    let n_vec = 4 * chunks;
    let (causal, out_bnhd) = (spec.get_bool("CAUSAL"), spec.get_bool("OUT_BNHD"));

    let mut s = String::with_capacity(12288);
    let mut reads = vec![("Q", "vec4<f16>"), ("K", "vec4<f16>"), ("V", "vec4<f16>")];
    if has_key_mask {
        reads.push(("KEY_MASK", "f32"));
    }
    let mut rws = vec![("O", "vec4<f16>")];
    if save_lse {
        rws.push(("LSE", "f32"));
    }
    t.emit_header(
        &mut s,
        "flash_attn_fwd_coop",
        &reads,
        &rws,
        (causal, has_key_mask),
        "",
        ("q0", "q_sg0", "q_row"),
    );
    t.emit_stage(&mut s, "fq", "q0", "n_q", |_, g, c, u| format!("va_{u} = Q[q_base4 + {g} * {d4}u + {c}];"));

    let _ = writeln!(
        s,
        "  let o_row = s_base + r_loc * {}u + half * 2u;\n\
         \x20 var has_m = false; var m_i = 0.0; var l_i = 0.0;",
        STRIDE_S / 4
    );
    for dt in 0..k_tiles {
        let _ = writeln!(s, "  var o_{dt}_0 = vec4<f32>(0.0); var o_{dt}_1 = vec4<f32>(0.0);");
    }
    // `max_k` bounds the keys any row of this workgroup sees; `row_k` those of this row.
    let (max_k, row_k) = if causal {
        (format!("min(n_kv, past + min(q0 + {}u, n_q))", t.outer), "min(n_kv, past + q_row + 1u)")
    } else {
        ("n_kv".into(), "n_kv")
    };
    let _ = writeln!(s, "  let max_k = {max_k}; let row_k = {row_k};");
    if causal {
        let _ = writeln!(s, "  let nf0 = (past + q0 + 1u) / {bc}u * {bc}u;");
    }
    if has_key_mask {
        emit_key_ballot(&mut s, "  ", "var ", chunks, "lane");
    }

    let _ = writeln!(s, "  for (var k0 = 0u; k0 < max_k; k0 += {bc}u) {{");
    if has_key_mask {
        emit_next_keys(&mut s, bc, chunks);
    }
    if causal {
        let _ = writeln!(s, "    let tri = k0 >= nf0;");
    }
    let isolate = if causal { &["vb"][..] } else { &[] };
    t.emit_load(&mut s, "    ", bc, true, "k0", "n_kv", isolate, |r, g, c, u| {
        let load = format!("let o = kv_base4 + {g} * {d4}u + {c}; va_{u} = K[o]; vb_{u} = V[o];");
        if has_key_mask { key_bit_guard(r, bc, &load) } else { load }
    });
    let _ = writeln!(s, "    workgroupBarrier();");

    // 1. S = Q @ K^T, 32 keys at a time.
    for ch in 0..chunks {
        t.emit_matmul_t(&mut s, "fq", ch * (t.half_buf() / chunks));
        t.emit_logits(&mut s, ch * 4);
        if ch + 1 < chunks {
            let _ = writeln!(s, "    subgroupBarrier();");
        }
    }

    // 2. Online softmax. `okb_{ch}` holds the keys of chunk `ch` this row may see.
    for ch in 0..chunks {
        let km = if has_key_mask { format!(" & km_{ch}") } else { String::new() };
        let _ = writeln!(s, "    let okb_{ch} = bits_below(sat_sub(row_k, k0 + {}u)){km};", ch * 32);
    }
    let all = |f: &dyn Fn(u32) -> String, op: &str| (0..chunks).map(f).collect::<Vec<_>>().join(op);
    let row_all = all(&|ch| format!("okb_{ch}"), " & ");
    let _ = writeln!(s, "    let row_any = ({}) != 0u;", all(&|ch| format!("okb_{ch}"), " | "));
    let sum = (0..n_vec).map(|g| format!("sv_{g}")).collect::<Vec<_>>().join(" + ");
    let _ = writeln!(
        s,
        "    var alpha = 1.0;\n\
         \x20   let sum = {sum}; let nf = nonfinite1({} + select(0.0, m_i, has_m));\n\
         \x20   let kind = subgroupOr(select(0u, 1u, ({row_all}) != 0xffffffffu) | select(0u, 2u, nf));\n\
         \x20   if (kind >= 2u) {{",
        reduce4("+", "sum")
    );
    emit_exact_softmax(&mut s, "      ", n_vec);
    let _ = writeln!(s, "    }} else if (kind == 0u) {{");
    emit_finite_softmax(&mut s, "      ", n_vec, false);
    let _ = writeln!(s, "    }} else {{");
    emit_finite_softmax(&mut s, "      ", n_vec, true);
    let _ = writeln!(s, "    }}\n    subgroupBarrier();");

    // 3. O = O * alpha + (32768 * P) @ V.
    t.emit_p_matmul(&mut s, t.half_buf(), |dt| {
        format!(
            "coopStoreT(r, {}); subgroupBarrier();\n\
             \x20     o_{dt}_0 = o_{dt}_0 * alpha + Ss[o_row]; o_{dt}_1 = o_{dt}_1 * alpha + Ss[o_row + 1u];\n\
             \x20     subgroupBarrier();",
            t.ss(0)
        )
    });
    if has_key_mask {
        emit_key_ballot(&mut s, "    ", "", chunks, "");
    }
    let _ = writeln!(s, "    if (k0 + {bc}u < max_k) {{ workgroupBarrier(); }}\n  }}");

    // 4. Add the flagged `vec4`s of `V`, by the rule of the exact path: `-Inf` logits weigh nothing.
    if causal {
        let mut body = format!(
            "    let kv = kv_base4 + k * {d4}u; var sc = 0.0;\n\
             \x20   for (var c = 0u; c < {d4}u; c += 1u) {{ sc += dot(XVL(Q[q_base4 + q_row * {d4}u + c]), XVL(K[kv + c])); }}\n\
             \x20   sc = logit(sc, scale); if (bitcast<u32>(sc) == 0xff800000u) {{ continue; }}\n\
             \x20   let p = exp(sc - m_i) * 32768.0; let v0 = kv + half * 2u;\n"
        );
        for (dt, h) in (0..k_tiles).flat_map(|dt| [(dt, 0), (dt, 1)]) {
            let _ = writeln!(
                body,
                "    {{ let v = V[v0 + {}u]; if (nonfinite4(v)) {{ o_{dt}_{h} += p * XVL(v); }} }}",
                dt * 4 + h
            );
        }
        emit_flagged_rows(&mut s, "q_row < n_q", "k", ["nf0", "row_k"], &body);
    }

    // 5. Normalize and write O (and LSE).
    let _ = writeln!(
        s,
        "  if (q_row < n_q) {{\n\
         \x20   let empty = (bitcast<u32>(l_i) & 0x7fffffffu) == 0u;\n\
         \x20   let inv_l = select((1.0 / 32768.0) / l_i, 0.0, empty);\n\
         \x20   let o_row4 = {} + half * 2u;",
        bnhd_off(out_bnhd, "q_row", &format!("{d4}u"))
    );
    for dt in 0..k_tiles {
        for h in 0..2 {
            let _ = writeln!(
                s,
                "    O[o_row4 + {}u] = XVOUT(select(o_{dt}_{h} * inv_l, vec4<f32>(0.0), empty));",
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
    let (br, bc) = pick_tile(ctx, cfg);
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
