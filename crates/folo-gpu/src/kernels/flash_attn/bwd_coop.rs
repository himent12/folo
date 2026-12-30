//! Tensor-Core (`coop_mat16x16<f16> -> f32`) FlashAttention-2 backward kernels (`dQ` and `dK`/`dV`).
//!
//! - One workgroup owns `OUTER ∈ {16, 32, 64}` query rows (`dQ`) or key rows (`dK`/`dV`), 16 per 32-lane
//!   subgroup, and streams `INNER = 32` rows of the other side per tile. No atomics: outputs are disjoint.
//! - The resident operands (`Q`/`dO`, or `K`/`V`) stay in cooperative `A` registers and the gradients in
//!   cooperative `f32` accumulators for the whole loop. Streamed rows, scores and weights pass through `vec4`
//!   shared arrays ([`CoopTile`]) with one staging buffer: a second one (prefetching the next tile) cost more
//!   in fewer resident workgroups than it saved in waiting.
//! - `dK`/`dV` streams every row of `dO` once per 64 keys, so `bwd.rs` hands it a head-contiguous copy when
//!   `dO` is laid out `[B, N, H, hd]`.
//! - `P` is recomputed as `exp(S * scale - LSE)`, with `no_fma` as in `fwd_coop`. `P` and `dS` are scaled per
//!   subgroup and tile so their largest finite value is `16384` in `f16` (down to `1e-35`), and `NaN`/`Inf`
//!   entries neither set that scale nor touch other rows.
//! - With `HAS_KEY_MASK`, a zero weight is not enough to drop a row, because the MMAs still compute
//!   `0 * Inf = NaN`: masked `K`/`V` rows and the `Q`/`dO` rows of queries with no visible key are staged as
//!   zeros, and the `dK`/`dV` rows of masked keys and `dQ` rows of such queries are stored as exact zeros.
//!   Tiles with nothing visible are skipped, as is the whole loop of a workgroup whose keys are all masked.

use std::fmt::Write as _;

use super::coop_wgsl::{
    CoopTile, clamp_hd, clamp_outer_blk, coop_eligible, emit_key_ballot, emit_next_keys, key_bit_guard,
    pick_coop_outer, reduce4,
};
use super::{BwdIn, FlashAttnConfig, bwd_reads, dispatch_flash_bwd, flash_base_spec};
use crate::context::GpuContext;
use crate::error::Result;
use crate::pipeline::{Access, KernelDef, Spec};

const INNER: u32 = 32;
/// Padded score stride: both backward score reads span 32 columns, which `144`-byte rows spread best.
const STRIDE_S: u32 = 36;
/// Shared `(LSE, D)` tile of `bwd_dkv`, in bytes.
const LD_BYTES: u32 = 2 * INNER * 4;

use Access::{Read as R, ReadWrite as RW};

static FLASH_BWD_DQ_COOP: KernelDef =
    KernelDef::generated("flash_attn_bwd_dq_coop", &[R, R, R, R, R, R, RW], gen_bwd_dq_coop);
static FLASH_BWD_DKV_COOP: KernelDef =
    KernelDef::generated("flash_attn_bwd_dkv_coop", &[R, R, R, R, R, R, RW, RW], gen_bwd_dkv_coop);

pub(super) static DEFS: &[&KernelDef] = &[&FLASH_BWD_DQ_COOP, &FLASH_BWD_DKV_COOP];

fn tile(hd: u32, outer: u32) -> CoopTile {
    CoopTile { hd, outer, inner: INNER, stride_s: STRIDE_S }
}

pub(super) fn can_use_coop(ctx: &GpuContext, cfg: FlashAttnConfig) -> bool {
    coop_eligible(ctx, cfg, tile(cfg.head_dim as u32, 16).shared_bytes() + LD_BYTES)
}

/// Emit `{x}_g = value(g)` for the four `vec4`s of a lane, and zero where `ok(g)` is false unless the tile is
/// `full`. The masks exist only in the partial branch: keeping them live through a tile costs registers, and
/// with them resident workgroups.
fn emit_masked4(s: &mut String, x: &str, ok: impl Fn(u32) -> String, value: impl Fn(u32) -> String) {
    let _ = writeln!(
        s,
        "    var {x}_0: vec4<f32>; var {x}_1: vec4<f32>; var {x}_2: vec4<f32>; var {x}_3: vec4<f32>;"
    );
    let _ = writeln!(s, "    if (full) {{");
    for g in 0..4 {
        let _ = writeln!(s, "      {x}_{g} = {};", value(g));
    }
    let _ = writeln!(s, "    }} else {{");
    for g in 0..4 {
        let _ = writeln!(s, "      {x}_{g} = select(vec4<f32>(0.0), {}, {});", value(g), ok(g));
    }
    let _ = writeln!(s, "    }}");
}

/// Store the lane's `{v}_0..{v}_3` to `Ps` as `f16`, scaled so the subgroup's largest finite magnitude is
/// `16384`, and declare `{out_scale}`, the factor that undoes it. Ends with `subgroupBarrier()`.
///
/// `NaN` and `Inf` do not affect the scale (see `mag4`) and survive the multiplication by it (it is never zero).
fn emit_scale_to_ps(s: &mut String, v: &str, out_scale: &str) {
    let _ = writeln!(
        s,
        "    var {out_scale}: f32;\n    {{\n\
         \x20     let mx = max(max(mag4({v}_0), mag4({v}_1)), max(mag4({v}_2), mag4({v}_3)));\n\
         \x20     let gm = mag_f32(subgroupMax({})); let use_sc = gm > 1e-35; let hi_sc = gm > 1e-30;\n\
         \x20     let inv_sc = select(1.0, select(1.0 / gm, 16384.0 / gm, hi_sc), use_sc);\n\
         \x20     {out_scale} = select(1.0, select(gm, gm * (1.0 / 16384.0), hi_sc), use_sc);",
        reduce4("max", "mx"),
    );
    for g in 0..4 {
        let _ = writeln!(s, "      Ps[p_row + {g}u] = vec4<f16>({v}_{g} * inv_sc);");
    }
    let _ = writeln!(s, "    }}\n    subgroupBarrier();");
}

/// Emit `{acc}_dt += (Ps @ Buf[b_off..]) * scale_var` on the cooperative accumulators.
fn emit_accum(s: &mut String, t: CoopTile, b_off: u32, acc: &str, scale_var: &str) {
    t.emit_p_matmul(s, b_off, |dt| format!("{acc}_{dt} = {acc}_{dt} + r * {scale_var};"));
}

fn emit_accs(s: &mut String, t: CoopTile, acc: &str) {
    for dt in 0..t.k_tiles() {
        let _ = writeln!(s, "  var {acc}_{dt} = coop_mat16x16<f32, C>();");
    }
}

/// Store the accumulators `{acc}_0..` (times `mul`) to `out` through `Ss`, two fragments at a time.
///
/// `keep` is a WGSL test on this lane's `row`; rows that fail it are stored as exact zeros.
fn emit_epilogue(
    s: &mut String,
    t: CoopTile,
    acc: &str,
    (out, base4, row, limit): (&str, &str, &str, &str),
    mul: &str,
    keep: Option<&str>,
) {
    for dt in (0..t.k_tiles()).step_by(2) {
        let pair = dt + 1 < t.k_tiles();
        let _ = writeln!(s, "  coopStoreT({acc}_{dt}, {});", t.ss(0));
        if pair {
            let _ = writeln!(s, "  coopStoreT({acc}_{}, {});", dt + 1, t.ss(16));
        }
        let lanes = if pair { "" } else { " && half == 0u" };
        let _ = writeln!(
            s,
            "  subgroupBarrier();\n  if ({row} < {limit}{lanes}) {{\n    let e = {base4} + {row} * {}u + {}u + half * 4u;",
            t.d4(),
            dt * 4
        );
        for g in 0..4 {
            let v = format!("Ss[s_row + {g}u]{mul}");
            let v = keep.map_or(v.clone(), |k| format!("select(vec4<f32>(0.0), {v}, {k})"));
            let _ = writeln!(s, "    {out}[e + {g}u] = XVOUT({v});");
        }
        let _ = writeln!(s, "  }}\n  subgroupBarrier();");
    }
}

/// `bwd_dkv` stages `DEAD_LSE` (`2^127`) for queries that see no key or do not exist: `exp(S - DEAD_LSE)` is zero
/// for every finite `S`, and `live4` tells them apart from a real (possibly `NaN`) LSE where `S` is not finite.
const WGSL_DEAD_LSE: &str = "const DEAD_LSE: f32 = 0x1p127f;\n\
fn live4(l: vec4<f32>) -> vec4<bool> { return bitcast<vec4<u32>>(l) != vec4<u32>(0x7f000000u); }\n";

fn load_do(out_bnhd: bool, d4: u32, g: &str, c: &str) -> String {
    if out_bnhd {
        format!("DO[((bi * n_q + {g}) * heads + hi) * {d4}u + {c}]")
    } else {
        format!("DO[q_base4 + {g} * {d4}u + {c}]")
    }
}

fn gen_bwd_dq_coop(spec: &Spec) -> String {
    let t = tile(clamp_hd(spec), clamp_outer_blk(spec, "OUTER"));
    let d4 = t.d4();
    let (causal, out_bnhd, has_key_mask) =
        (spec.get_bool("CAUSAL"), spec.get_bool("OUT_BNHD"), spec.get_bool("HAS_KEY_MASK"));

    let mut s = String::with_capacity(8192);
    t.emit_header(
        &mut s,
        "flash_attn_bwd_dq_coop",
        &bwd_reads("vec4<f16>", has_key_mask),
        &[("DQ", "vec4<f16>")],
        has_key_mask,
        "",
        ("q0", "q_sg0", "q_row"),
    );
    t.emit_stage(&mut s, "fq", "q0", "n_q", |_, g, c, u| format!("va_{u} = Q[q_base4 + {g} * {d4}u + {c}];"));
    t.emit_stage(&mut s, "fdo", "q0", "n_q", |_, g, c, u| {
        format!("va_{u} = {};", load_do(out_bnhd, d4, g, c))
    });
    let ld_load = if has_key_mask {
        "let ld_v = LD[bh * n_q + q_row]; l_i = ld_v.x; d_i = ld_v.y;"
    } else {
        "l_i = LSE[bh * n_q + q_row]; d_i = D[bh * n_q + q_row];"
    };
    let (max_k, row_k) = if causal {
        (format!("min(n_kv, past + min(q0 + {}u, n_q))", t.outer), "min(n_kv, past + q_row + 1u)")
    } else {
        ("n_kv".into(), "n_kv")
    };
    let _ = writeln!(
        s,
        "  var l_i = -1e38; var d_i = 0.0;\n\
         \x20 if (q_row < n_q) {{ {ld_load} }}\n\
         \x20 let row_ok = (q_row < n_q) && lse_valid(l_i);\n\
         \x20 let max_k = {max_k}; let row_k = select(0u, {row_k}, row_ok);"
    );
    emit_accs(&mut s, t, "dq");
    if has_key_mask {
        emit_key_ballot(&mut s, "  ", "var ", 1, "lane");
    }

    let _ = writeln!(s, "  for (var k0 = 0u; k0 < max_k; k0 += {INNER}u) {{");
    if has_key_mask {
        emit_next_keys(&mut s, INNER, 1);
    }
    t.emit_load(&mut s, "    ", INNER, true, "k0", "n_kv", |r, g, c, u| {
        let load = format!("let o = kv_base4 + {g} * {d4}u + {c}; va_{u} = K[o]; vb_{u} = V[o];");
        if has_key_mask { key_bit_guard(r, INNER, &load) } else { load }
    });
    let km = if has_key_mask { " & km_0" } else { "" };
    let _ = writeln!(
        s,
        "    workgroupBarrier();\n\
         \x20   let okb = bits_below(sat_sub(row_k, k0)){km}; let full = subgroupAll(okb == 0xffffffffu);"
    );
    let ok = |g: u32| format!("ok4(okb >> (16u * half), {g}u)");

    // P = exp(Q @ K^T * scale - LSE), then dS = P * (dO @ V^T - D) and dQ += dS @ K.
    t.emit_matmul_t(&mut s, "fq", 0);
    t.emit_logits(&mut s, 0);
    emit_masked4(&mut s, "p", ok, |g| format!("exp(sv_{g} - l_i)"));
    let _ = writeln!(s, "    subgroupBarrier();");
    t.emit_matmul_t(&mut s, "fdo", t.half_buf());
    emit_masked4(&mut s, "ds", ok, |g| format!("p_{g} * (Ss[s_row + {g}u] - d_i)"));
    emit_scale_to_ps(&mut s, "ds", "ds_scale");
    emit_accum(&mut s, t, 0, "dq", "ds_scale");
    if has_key_mask {
        emit_key_ballot(&mut s, "    ", "", 1, "");
    }
    let _ = writeln!(s, "    workgroupBarrier();\n  }}");

    let keep = has_key_mask.then_some("row_ok");
    emit_epilogue(&mut s, t, "dq", ("DQ", "q_base4", "q_row", "n_q"), " * scale", keep);
    let _ = writeln!(s, "}}");
    s
}

/// WGSL test that query `q` exists and sees a key (key-masked kernels, which bind `LD`).
fn q_visible(q: &str) -> String {
    format!("({q} < n_q && lse_valid(LD[bh * n_q + {q}].x))")
}

fn gen_bwd_dkv_coop(spec: &Spec) -> String {
    let t = tile(clamp_hd(spec), clamp_outer_blk(spec, "OUTER"));
    let d4 = t.d4();
    let (causal, out_bnhd, need_dk, need_dv, has_key_mask) = (
        spec.get_bool("CAUSAL"),
        spec.get_bool("OUT_BNHD"),
        spec.get_bool("NEED_DK"),
        spec.get_bool("NEED_DV"),
        spec.get_bool("HAS_KEY_MASK"),
    );

    let mut s = String::with_capacity(8192);
    t.emit_header(
        &mut s,
        "flash_attn_bwd_dkv_coop",
        &bwd_reads("vec4<f16>", has_key_mask),
        &[("DK", "vec4<f16>"), ("DV", "vec4<f16>")],
        has_key_mask,
        &format!(
            "{WGSL_DEAD_LSE}var<workgroup> Ls: array<vec4<f32>, {0}>;\nvar<workgroup> Ds: array<vec4<f32>, {0}>;\n",
            INNER / 4
        ),
        ("k0", "k_sg0", "k_row"),
    );
    if !need_dk && !need_dv {
        let _ = writeln!(s, "}}");
        return s;
    }

    // Which resident keys are visible (`ko_0`, `ko_1`: 32 each, the same in every subgroup).
    if has_key_mask {
        let _ =
            writeln!(s, "  let ka = k0 + lane; let kb = ka + 32u; let k_end = min(n_kv, k0 + {}u);", t.outer);
        for (ch, k) in ["ka", "kb"].iter().enumerate() {
            let _ = writeln!(
                s,
                "  let ko_{ch} = subgroupBallot({k} < k_end && key_valid(KEY_MASK[mask_base + {k}])).x;"
            );
        }
        let _ = writeln!(
            s,
            "  let k_ok = ((select(ko_0, ko_1, sg >= 2u) >> (((sg & 1u) << 4u) + r_loc)) & 1u) != 0u;\n\
             \x20 let q_end = select(n_q, 0u, (ko_0 | ko_1) == 0u);"
        );
    } else {
        let _ = writeln!(s, "  let k_ok = k_row < n_kv; let q_end = n_q;");
    }
    let stage = |s: &mut String, pfx: &str, buf: &str| {
        t.emit_stage(s, pfx, "k0", "n_kv", |r, g, c, u| {
            let load = format!("va_{u} = {buf}[kv_base4 + {g} * {d4}u + {c}];");
            if has_key_mask {
                format!("if (((select(ko_0, ko_1, {r} >= 32u) >> ({r} & 31u)) & 1u) != 0u) {{ {load} }}")
            } else {
                load
            }
        });
    };
    stage(&mut s, "fk", "K");
    if need_dk {
        stage(&mut s, "fv", "V");
        emit_accs(&mut s, t, "dk");
    }
    if need_dv {
        emit_accs(&mut s, t, "dv");
    }
    // A causal query `q` sees key `k` when `k <= past + q`.
    let _ = writeln!(
        s,
        "  let q0_start = {}; let row_q = {};",
        if causal { "sat_sub(k0, past)" } else { "0u" },
        if causal { "sat_sub(k_row, past)" } else { "0u" }
    );
    if has_key_mask {
        let _ = writeln!(
            s,
            "  let q_first = q0_start + lane; var qm = subgroupBallot({}).x;",
            q_visible("q_first")
        );
    }

    let _ = writeln!(s, "  for (var q0 = q0_start; q0 < q_end; q0 += {INNER}u) {{");
    if has_key_mask {
        let _ = writeln!(
            s,
            "    let qn = q0 + {INNER}u + lane; let qn_ok = {};\n\
             \x20   if (qm == 0u) {{ qm = subgroupBallot(qn_ok).x; continue; }}",
            q_visible("qn")
        );
    }
    let _ = writeln!(
        s,
        "    var ls_v = vec4<f32>(-1e38); var ds_v = vec4<f32>(0.0);\n\
         \x20   if (tid < {}u) {{ let q = q0 + tid * 4u; let o = bh * n_q + q;",
        INNER / 4
    );
    for (i, c) in ["x", "y", "z", "w"].iter().enumerate() {
        let load = if has_key_mask {
            format!("let ld_v = LD[o + {i}u]; ls_v.{c} = ld_v.x; ds_v.{c} = ld_v.y;")
        } else {
            format!("ls_v.{c} = LSE[o + {i}u]; ds_v.{c} = D[o + {i}u];")
        };
        let _ = writeln!(s, "      if (q + {i}u < n_q) {{ {load} }}");
    }
    let _ = writeln!(s, "    }}");
    t.emit_load(&mut s, "    ", INNER, true, "q0", "n_q", |r, g, c, u| {
        let load =
            format!("va_{u} = Q[q_base4 + {g} * {d4}u + {c}]; vb_{u} = {};", load_do(out_bnhd, d4, g, c));
        if has_key_mask { format!("if (((qm >> {r}) & 1u) != 0u) {{ {load} }}") } else { load }
    });
    let _ = writeln!(
        s,
        "    if (tid < {}u) {{ let live = lse_valid4(ls_v); Ls[tid] = select(vec4<f32>(DEAD_LSE), ls_v, live); Ds[tid] = select(vec4<f32>(0.0), ds_v, live); }}\n\
         \x20   workgroupBarrier();",
        INNER / 4
    );

    // P^T = exp(K @ Q^T * scale - LSE), and dV += P^T @ dO.
    t.emit_matmul_t(&mut s, "fk", 0);
    t.emit_logits(&mut s, 0);
    for g in 0..4 {
        let _ = writeln!(s, "    let l_{g} = Ls[half * 4u + {g}u];");
    }
    // Only a causal tile can hide some of its queries from some of its keys.
    let ok = |g: u32| format!("ok4(okb >> (16u * half), {g}u)");
    if causal {
        let q_bits = if has_key_mask { "qm" } else { "bits_below(sat_sub(n_q, q0))" };
        let _ = writeln!(
            s,
            "    let okb = select(0u, {q_bits} & ~bits_below(sat_sub(row_q, q0)), k_ok);\n\
             \x20   let full = subgroupAll(okb == 0xffffffffu);"
        );
        emit_masked4(&mut s, "p", ok, |g| format!("exp(sv_{g} - l_{g})"));
    } else {
        for g in 0..4 {
            let _ = writeln!(
                s,
                "    let p_{g} = select(vec4<f32>(0.0), exp(sv_{g} - l_{g}), vec4<bool>(k_ok) & live4(l_{g}));"
            );
        }
    }
    if need_dv {
        emit_scale_to_ps(&mut s, "p", "p_scale");
        emit_accum(&mut s, t, t.half_buf(), "dv", "p_scale");
    } else {
        let _ = writeln!(s, "    subgroupBarrier();");
    }
    // dS^T = P^T * (V @ dO^T - D), and dK += dS^T @ Q.
    if need_dk {
        t.emit_matmul_t(&mut s, "fv", t.half_buf());
        let ds_of = |g: u32| format!("p_{g} * (Ss[s_row + {g}u] - Ds[half * 4u + {g}u])");
        if causal {
            emit_masked4(&mut s, "ds", ok, ds_of);
        } else {
            for g in 0..4 {
                let _ = writeln!(s, "    let ds_{g} = {};", ds_of(g));
            }
        }
        emit_scale_to_ps(&mut s, "ds", "ds_scale");
        emit_accum(&mut s, t, 0, "dk", "ds_scale");
    }
    if has_key_mask {
        let _ = writeln!(s, "    qm = subgroupBallot(qn_ok).x;");
    }
    let _ = writeln!(s, "    workgroupBarrier();\n  }}");

    let keep = has_key_mask.then_some("k_ok");
    if need_dk {
        emit_epilogue(&mut s, t, "dk", ("DK", "kv_base4", "k_row", "n_kv"), " * scale", keep);
    }
    if need_dv {
        emit_epilogue(&mut s, t, "dv", ("DV", "kv_base4", "k_row", "n_kv"), "", keep);
    }
    let _ = writeln!(s, "}}");
    s
}

pub(super) fn dispatch_bwd_dq_coop(
    ctx: &GpuContext,
    bwd_in: BwdIn<'_>,
    dq: &wgpu::Buffer,
    cfg: FlashAttnConfig,
    num_win: Option<usize>,
) -> Result<()> {
    let br = pick_coop_outer(ctx, cfg, cfg.n_q, 0, |b| tile(cfg.head_dim as u32, b).shared_bytes());
    let spec = flash_base_spec(Spec::new().u32("HD", cfg.head_dim as u32).u32("OUTER", br), cfg, false);
    dispatch_flash_bwd(
        ctx,
        &FLASH_BWD_DQ_COOP,
        spec,
        bwd_in,
        &[dq],
        cfg,
        None,
        num_win,
        cfg.n_q.div_ceil(br as usize),
    )
}

pub(super) fn dispatch_bwd_dkv_coop(
    ctx: &GpuContext,
    bwd_in: BwdIn<'_>,
    dk: Option<&wgpu::Buffer>,
    dv: Option<&wgpu::Buffer>,
    cfg: FlashAttnConfig,
    num_win: Option<usize>,
) -> Result<()> {
    // A causal block starts at the query of its first key. Small blocks keep small inputs from reading earlier
    // queries, whose `NaN` or `Inf` rows reach every key of the block (`0 * NaN` in the MMA).
    let bc =
        pick_coop_outer(ctx, cfg, cfg.n_kv, 64, |b| tile(cfg.head_dim as u32, b).shared_bytes() + LD_BYTES);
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
        num_win,
        cfg.n_kv.div_ceil(bc as usize),
    )
}
