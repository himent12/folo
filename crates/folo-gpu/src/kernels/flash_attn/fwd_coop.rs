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
    FlashAttnConfig, TILED_MAX_HD, WGSL_FLASH_HELPERS, check_grid_2d, scalar_x_prelude, vec4_x_prelude,
};
use crate::DType;
use crate::context::GpuContext;
use crate::error::Result;
use crate::pipeline::{Access, KernelDef, Params, Source, Spec};

const PAD: u32 = 8;
const STRIDE_S: u32 = 36; // 32 + 4 f32s (144 B): 16-B aligned for coopStoreT, bank-conflict-free swizzle.
const SS_ELEMS_PER_SG: u32 = 16 * STRIDE_S; // 576 f32s

use Access::{Read as R, ReadWrite as RW};

static FLASH_FWD_COOP: KernelDef = KernelDef {
    name: "flash_attn_fwd_coop",
    storage: &[R, R, R, RW],
    source: Source::Generated(|s| gen_fwd_coop(s, false)),
};
static FLASH_FWD_COOP_LSE: KernelDef = KernelDef {
    name: "flash_attn_fwd_coop_lse",
    storage: &[R, R, R, RW, RW],
    source: Source::Generated(|s| gen_fwd_coop(s, true)),
};

/// Cooperative-matrix forward kernel definitions.
pub(super) static FLASH_FWD_COOP_DEFS: &[&KernelDef] = &[&FLASH_FWD_COOP, &FLASH_FWD_COOP_LSE];

fn coop_shared_bytes(br: u32, bc: u32, hd: u32) -> u32 {
    let n_sg = br / 16;
    let sd = hd + PAD;
    let stride_p = bc + PAD;
    let buf_rows = (2 * bc).max(br);
    let buf_bytes = buf_rows * sd * 2;
    let ss = n_sg * SS_ELEMS_PER_SG * 4;
    let ps = n_sg * 16 * stride_p * 2;
    buf_bytes + ss + ps
}

pub(super) fn can_use_coop(ctx: &GpuContext, cfg: FlashAttnConfig) -> bool {
    ctx.tensor_cores()
        && cfg.dtype == DType::F16
        && cfg.head_dim >= 16
        && cfg.head_dim <= TILED_MAX_HD
        && cfg.head_dim.is_multiple_of(16)
        && coop_shared_bytes(16, 32, cfg.head_dim as u32) <= ctx.caps().max_workgroup_storage
}

fn pick_tile(ctx: &GpuContext, cfg: FlashAttnConfig) -> (u32, u32) {
    let hd = cfg.head_dim as u32;
    let max_wg = ctx.caps().max_workgroup_storage;
    let bh = cfg.b * cfg.heads;
    let br: u32 =
        if cfg.n_q > 32 && bh * cfg.n_q.div_ceil(64) >= 128 && coop_shared_bytes(64, 32, hd) <= max_wg {
            64
        } else if cfg.n_q > 16 && bh * cfg.n_q.div_ceil(32) >= 64 && coop_shared_bytes(32, 32, hd) <= max_wg {
            32
        } else {
            16
        };
    let bc = if hd <= 32 && cfg.n_kv > 32 && coop_shared_bytes(br, 64, hd) <= max_wg { 64 } else { 32 };
    (br, bc)
}

fn clamp_hd(spec: &Spec) -> u32 {
    let hd = spec.get_u32("HD", 64);
    if (16..=128).contains(&hd) && hd.is_multiple_of(16) { hd } else { 64 }
}

fn clamp_br(spec: &Spec) -> u32 {
    match spec.get_u32("BR", 16) {
        16 | 32 | 64 => spec.get_u32("BR", 16),
        _ => 16,
    }
}

fn clamp_bc(spec: &Spec) -> u32 {
    match spec.get_u32("BC", 32) {
        32 | 64 => spec.get_u32("BC", 32),
        _ => 32,
    }
}

/// Emit coalesced `vec4<f16>` load into `Buf[0..]` (and `Buf[b_off..]` when `b_off` is `Some`).
#[allow(clippy::too_many_arguments)]
fn emit_load_vec4(
    s: &mut String,
    indent: &str,
    rows: u32,
    hd: u32,
    threads: u32,
    stride_d: u32,
    b_off: Option<u32>,
    base_row: &str,
    limit: &str,
    load_body: impl Fn(&str, &str) -> String,
) {
    let d4 = hd / 4;
    let total_v4 = rows * d4;
    let decls = if b_off.is_some() {
        "var va = vec4<f16>(f16(0.0)); var vb = vec4<f16>(f16(0.0));"
    } else {
        "var va = vec4<f16>(f16(0.0));"
    };
    let store_b = b_off.map_or(String::new(), |b| {
        format!(
            "\n{indent}    Buf[sb + {b}u] = vb.x; Buf[sb + {}u] = vb.y; Buf[sb + {}u] = vb.z; Buf[sb + {}u] = vb.w;",
            b + 1,
            b + 2,
            b + 3
        )
    });
    if threads.is_multiple_of(d4) && total_v4.is_multiple_of(threads) {
        let row_step = threads / d4;
        let _ = writeln!(
            s,
            "{indent}{{\n{indent}  let r0 = tid / {d4}u; let c4 = tid - r0 * {d4}u; let c0 = c4 * 4u;"
        );
        for u in 0..(rows / row_step) {
            let r_expr = if u == 0 { "r0".to_string() } else { format!("(r0 + {}u)", u * row_step) };
            let _ = writeln!(
                s,
                "{indent}  {{ let r = {r_expr}; let gr = {base_row} + r; {decls}\n\
                 {indent}    if (gr < {limit}) {{ {} }}\n\
                 {indent}    let sb = r * {stride_d}u + c0;\n\
                 {indent}    Buf[sb] = va.x; Buf[sb + 1u] = va.y; Buf[sb + 2u] = va.z; Buf[sb + 3u] = va.w;{store_b} }}",
                load_body("gr", "c4")
            );
        }
        let _ = writeln!(s, "{indent}}}");
    } else {
        let _ = writeln!(
            s,
            "{indent}for (var idx = tid; idx < {total_v4}u; idx += {threads}u) {{\n\
             {indent}  let r = idx / {d4}u; let c4 = idx - r * {d4}u; let gr = {base_row} + r; {decls}\n\
             {indent}  if (gr < {limit}) {{ {} }}\n\
             {indent}  let sb = r * {stride_d}u + c4 * 4u;\n\
             {indent}  Buf[sb] = va.x; Buf[sb + 1u] = va.y; Buf[sb + 2u] = va.z; Buf[sb + 3u] = va.w;{store_b}\n\
             {indent}}}",
            load_body("gr", "c4")
        );
    }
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

fn gen_fwd_coop(spec: &Spec, save_lse: bool) -> String {
    let hd = clamp_hd(spec);
    let br = clamp_br(spec);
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

    // Condition 2 of `coop::support::experimental_opt_in`: assert every coopLoad/Store lies in bounds.
    assert!(
        ((n_sg - 1) * 16) * stride_d + (k_tiles - 1) * 16 + 15 * stride_d + 16 <= buf_len
            && half_buf + (bc - 16) * stride_d + (k_tiles - 1) * 16 + 15 * stride_d + 16 <= buf_len
            && (n_sg - 1) * SS_ELEMS_PER_SG + 16 + 15 * STRIDE_S + 16 <= ss_len
            && (n_sg - 1) * ps_elems_per_sg + (bc - 16) + 15 * stride_p + 16 <= ps_len,
        "flash_attn_fwd_coop fragment out of bounds (br={br}, bc={bc}, hd={hd})"
    );

    let mut s = String::with_capacity(12288);
    s.push_str(&scalar_x_prelude(true));
    s.push_str(vec4_x_prelude(true));
    s.push_str(WGSL_FLASH_HELPERS);
    let _ = writeln!(
        s,
        "@group(0) @binding(1) var<storage, read> Q: array<vec4<f16>>;\n\
         @group(0) @binding(2) var<storage, read> K: array<vec4<f16>>;\n\
         @group(0) @binding(3) var<storage, read> V: array<vec4<f16>>;\n\
         @group(0) @binding(4) var<storage, read_write> O: array<vec4<f16>>;"
    );
    if save_lse {
        let _ = writeln!(s, "@group(0) @binding(5) var<storage, read_write> LSE: array<f32>;");
    }
    let _ = writeln!(
        s,
        "var<workgroup> Buf: array<f16, {buf_len}>;\n\
         var<workgroup> Ss: array<f32, {ss_len}>;\n\
         var<workgroup> Ps: array<f16, {ps_len}>;\n\
         @compute @workgroup_size({threads})\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) tid: u32,\n\
         \x20       @builtin(subgroup_id) sgid: u32, @builtin(subgroup_invocation_id) lane: u32) {{\n\
         \x20 let heads = pu(0u); let n_q = pu(1u); let n_kv = pu(2u); let past = pu(3u); let scale = pf(4u);\n\
         \x20 let no_fma = select(0u, 1u, heads == 0u);\n\
         \x20 let q0 = wid.x * {br}u; let bh = wid.y; let bi = bh / heads; let hi = bh - bi * heads;\n\
         \x20 let sg = min(sgid, {}u); let r_loc = lane >> 1u; let half = lane & 1u;\n\
         \x20 let shift = ((r_loc >> 3u) << 1u) | half;\n\
         \x20 let q_sg0 = q0 + sg * 16u; let q_row = q_sg0 + r_loc;\n\
         \x20 let q_base4 = bh * n_q * {d4}u; let kv_base4 = bh * n_kv * {d4}u;\n\
         \x20 let s_base = sg * {SS_ELEMS_PER_SG}u; let p_base = sg * {ps_elems_per_sg}u;\n\
         \x20 let s_row = s_base + r_loc * {STRIDE_S}u + half * 16u;\n\
         \x20 let p_row = p_base + r_loc * {stride_p}u + half * 16u;\n\
         \x20 let o_base = s_base + r_loc * {STRIDE_S}u + half * 8u;",
        n_sg - 1
    );

    // Stage Q [BR, HD] through Buf into persistent coop_mat16x16<f16, A> registers `fq_0..`.
    emit_load_vec4(&mut s, "  ", br, hd, threads, stride_d, None, "q0", "n_q", |gr, c4| {
        format!("va = Q[q_base4 + {gr} * {d4}u + {c4}];")
    });
    let _ = writeln!(s, "  workgroupBarrier();");
    for kt in 0..k_tiles {
        let _ = writeln!(
            s,
            "  let fq_{kt} = coopLoadT<coop_mat16x16<f16, A>>(&Buf[(sg * 16u) * {stride_d}u + {}u], {stride_d}u);",
            kt * 16
        );
    }
    let _ = writeln!(s, "  workgroupBarrier();");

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
        format!("let o = kv_base4 + {gk} * {d4}u + {c4}; va = K[o]; vb = V[o];")
    });
    let _ = writeln!(s, "    workgroupBarrier();");

    // 1. S = Q @ K^T in 32-col chunks, reading swizzled `s_0..s_{cols_per_lane-1}` with `no_fma`.
    for ch in 0..bc_chunks {
        let row_off = ch * 32;
        let _ =
            writeln!(s, "    {{\n      var s0 = coop_mat16x16<f32, C>(); var s1 = coop_mat16x16<f32, C>();");
        for kt in 0..k_tiles {
            let _ = writeln!(
                s,
                "      {{\n\
                 \x20       let fk0 = coopLoad<coop_mat16x16<f16, B>>(&Buf[{}u], {stride_d}u);\n\
                 \x20       let fk1 = coopLoad<coop_mat16x16<f16, B>>(&Buf[{}u], {stride_d}u);\n\
                 \x20       s0 = coopMultiplyAdd(fq_{kt}, fk0, s0); s1 = coopMultiplyAdd(fq_{kt}, fk1, s1);\n      }}",
                row_off * stride_d + kt * 16,
                (row_off + 16) * stride_d + kt * 16
            );
        }
        let _ = writeln!(
            s,
            "      coopStoreT(s0, &Ss[s_base], {STRIDE_S}u); coopStoreT(s1, &Ss[s_base + 16u], {STRIDE_S}u);\n\
             \x20     subgroupBarrier();\n    }}"
        );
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
    let _ = writeln!(
        s,
        "    let all_ok = (k0 + {bc}u <= n_kv){full_causal};\n\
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
         \x20     }} else {{\n\
         \x20       var has_loc = 0u; var m_ex = 0.0; var any_nan = 0u;"
    );
    for idx in 0..cols_per_lane {
        let _ = writeln!(
            s,
            "        if (isnan1(s_{idx})) {{ any_nan = 1u; has_loc = 1u; }} else if (has_loc == 0u) {{ m_ex = s_{idx}; has_loc = 1u; }} else {{ m_ex = max(m_ex, s_{idx}); }}"
        );
    }
    let _ = writeln!(
        s,
        "        let other_has = subgroupShuffleXor(has_loc, 1u);\n\
         \x20       let other_m = subgroupShuffleXor(m_ex, 1u);\n\
         \x20       let m_pair = select(select(0.0, other_m, other_has != 0u), select(m_ex, max(m_ex, other_m), other_has != 0u), has_loc != 0u);\n\
         \x20       let blk_nan = (any_nan | subgroupShuffleXor(any_nan, 1u)) != 0u;\n\
         \x20       var m_blk = m_pair; if (blk_nan) {{ m_blk = qnan_f(); }}\n\
         \x20       let m_new = select(m_blk, max_nan(m_i, m_blk), has_m);\n\
         \x20       let m_i_neginf = !has_m || (bitcast<u32>(m_i) == 0xff800000u);\n\
         \x20       alpha = select(exp(select(m_new, m_i, !m_i_neginf) - m_new), 0.0, m_i_neginf);\n\
         \x20       let m_new_nan = isnan1(m_new);\n\
         \x20       var l_loc = 0.0;"
    );
    for ch in 0..bc_chunks {
        let p_off = ch * 32;
        for c in 0..16u32 {
            let idx = ch * 16 + c;
            let _ = writeln!(
                s,
                "        {{ let valid_p = m_new_nan || bitcast<u32>(s_{idx}) != 0xff800000u;\n\
                 \x20         let p = select(0.0, exp(select(m_new, s_{idx}, valid_p) - m_new), valid_p);\n\
                 \x20         l_loc += p; Ps[p_row + {p_off}u + ({c}u ^ shift)] = f16(p * 32768.0); }}"
            );
        }
    }
    let _ = writeln!(
        s,
        "        let l_blk = l_loc + subgroupShuffleXor(l_loc, 1u);\n\
         \x20       l_i = l_i * alpha + l_blk; m_i = m_new; has_m = true;\n\
         \x20     }}\n\
         \x20   }} else {{\n\
         \x20     var has_loc = 0u; var m_loc = 0.0; var any_nan = 0u;"
    );
    for ch in 0..bc_chunks {
        let k_off = ch * 32;
        for c in 0..16u32 {
            let idx = ch * 16 + c;
            let _ = writeln!(
                s,
                "      {{ let col = {c}u ^ shift; let k_col = k0 + {k_off}u + half * 16u + col;\n\
                 \x20       let ok = (k_col < n_kv){causal_cond};\n\
                 \x20       if (ok) {{ if (isnan1(s_{idx})) {{ any_nan = 1u; has_loc = 1u; }} else if (has_loc == 0u) {{ m_loc = s_{idx}; has_loc = 1u; }} else {{ m_loc = max(m_loc, s_{idx}); }} }} }}"
            );
        }
    }
    let _ = writeln!(
        s,
        "      let other_has = subgroupShuffleXor(has_loc, 1u);\n\
         \x20     let other_m = subgroupShuffleXor(m_loc, 1u);\n\
         \x20     let has_blk = (has_loc | other_has) != 0u;\n\
         \x20     let m_pair = select(select(0.0, other_m, other_has != 0u), select(m_loc, max(m_loc, other_m), other_has != 0u), has_loc != 0u);\n\
         \x20     let blk_nan = (any_nan | subgroupShuffleXor(any_nan, 1u)) != 0u;\n\
         \x20     var m_blk = m_pair; if (blk_nan) {{ m_blk = qnan_f(); }}\n\
         \x20     let m_new = select(m_i, select(m_blk, max_nan(m_i, m_blk), has_m), has_blk);\n\
         \x20     let m_i_neginf = !has_m || (bitcast<u32>(m_i) == 0xff800000u);\n\
         \x20     alpha = select(1.0, select(exp(select(m_new, m_i, !m_i_neginf) - m_new), 0.0, m_i_neginf), has_blk);\n\
         \x20     let m_new_nan = isnan1(m_new);\n\
         \x20     var l_loc = 0.0;"
    );
    for ch in 0..bc_chunks {
        let k_off = ch * 32;
        for c in 0..16u32 {
            let idx = ch * 16 + c;
            let _ = writeln!(
                s,
                "      {{ let col = {c}u ^ shift; let k_col = k0 + {k_off}u + half * 16u + col;\n\
                 \x20       let ok = (k_col < n_kv){causal_cond};\n\
                 \x20       let valid_p = has_blk && ok && (m_new_nan || bitcast<u32>(s_{idx}) != 0xff800000u);\n\
                 \x20       let p = select(0.0, exp(select(m_new, s_{idx}, valid_p) - m_new), valid_p);\n\
                 \x20       l_loc += p; Ps[p_row + {k_off}u + col] = f16(p * 32768.0); }}"
            );
        }
    }
    let _ = writeln!(
        s,
        "      let l_blk = l_loc + subgroupShuffleXor(l_loc, 1u);\n\
         \x20     l_i = l_i * alpha + l_blk; m_i = m_new; has_m = has_m || has_blk;\n\
         \x20   }}\n\
         \x20   subgroupBarrier();"
    );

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
        let pair = dt + 1 < k_tiles;
        if pair {
            let _ = writeln!(
                s,
                "    {{\n      var pv0 = coop_mat16x16<f32, C>(); var pv1 = coop_mat16x16<f32, C>();"
            );
            for pt in 0..p_tiles {
                let _ = writeln!(
                    s,
                    "      {{\n\
                     \x20       let fv0 = coopLoadT<coop_mat16x16<f16, B>>(&Buf[{}u], {stride_d}u);\n\
                     \x20       let fv1 = coopLoadT<coop_mat16x16<f16, B>>(&Buf[{}u], {stride_d}u);\n\
                     \x20       pv0 = coopMultiplyAdd(fp{pt}, fv0, pv0); pv1 = coopMultiplyAdd(fp{pt}, fv1, pv1);\n      }}",
                    half_buf + pt * 16 * stride_d + dt * 16,
                    half_buf + pt * 16 * stride_d + (dt + 1) * 16
                );
            }
            let _ = writeln!(
                s,
                "      coopStoreT(pv0, &Ss[s_base], {STRIDE_S}u); coopStoreT(pv1, &Ss[s_base + 16u], {STRIDE_S}u);\n\
                 \x20     subgroupBarrier();"
            );
            for j in 0..8u32 {
                let _ = writeln!(
                    s,
                    "      {{ let col = {j}u ^ shift; o_{dt}_{j} = o_{dt}_{j} * alpha + Ss[o_base + col]; o_{}_{j} = o_{}_{j} * alpha + Ss[o_base + 16u + col]; }}",
                    dt + 1,
                    dt + 1
                );
            }
            if dt + 2 < k_tiles {
                let _ = writeln!(s, "      subgroupBarrier();");
            }
            let _ = writeln!(s, "    }}");
            dt += 2;
        } else {
            let _ = writeln!(s, "    {{\n      var pv = coop_mat16x16<f32, C>();");
            for pt in 0..p_tiles {
                let _ = writeln!(
                    s,
                    "      {{\n\
                     \x20       let fv = coopLoadT<coop_mat16x16<f16, B>>(&Buf[{}u], {stride_d}u);\n\
                     \x20       pv = coopMultiplyAdd(fp{pt}, fv, pv);\n      }}",
                    half_buf + pt * 16 * stride_d + dt * 16
                );
            }
            let _ = writeln!(s, "      coopStoreT(pv, &Ss[s_base], {STRIDE_S}u); subgroupBarrier();");
            for j in 0..8u32 {
                let _ = writeln!(s, "      o_{dt}_{j} = o_{dt}_{j} * alpha + Ss[o_base + ({j}u ^ shift)];");
            }
            let _ = writeln!(s, "    }}");
            dt += 1;
        }
    }

    let _ = writeln!(s, "    if (k0 + {bc}u < max_k) {{ workgroupBarrier(); }}\n  }}");

    // 4. Epilogue: unscale 32768.0 * l_i, unswizzle, and write coalesced vec4<f16> O (+ optional LSE).
    let o_off = if out_bnhd { "((bi * n_q + q_row) * heads + hi) * " } else { "(bh * n_q + q_row) * " };
    let _ = writeln!(
        s,
        "  if (q_row < n_q) {{\n\
         \x20   let empty = (bitcast<u32>(l_i) & 0x7fffffffu) == 0u;\n\
         \x20   let inv_l = select((1.0 / 32768.0) / l_i, 0.0, empty);\n\
         \x20   let s0 = (shift & 1u) != 0u; let s1 = (shift & 2u) != 0u;\n\
         \x20   let o_row4 = {o_off}{d4}u;"
    );
    for dt in 0..k_tiles {
        let _ = writeln!(
            s,
            "    {{\n\
             \x20     let t0 = select(o_{dt}_0, o_{dt}_1, s0); let t1 = select(o_{dt}_1, o_{dt}_0, s0);\n\
             \x20     let t2 = select(o_{dt}_2, o_{dt}_3, s0); let t3 = select(o_{dt}_3, o_{dt}_2, s0);\n\
             \x20     O[o_row4 + {}u + half * 2u] = XVOUT(vec4<f32>(select(t0, t2, s1), select(t1, t3, s1), select(t2, t0, s1), select(t3, t1, s1)) * inv_l);\n\
             \x20     let u0 = select(o_{dt}_4, o_{dt}_5, s0); let u1 = select(o_{dt}_5, o_{dt}_4, s0);\n\
             \x20     let u2 = select(o_{dt}_6, o_{dt}_7, s0); let u3 = select(o_{dt}_7, o_{dt}_6, s0);\n\
             \x20     O[o_row4 + {}u + half * 2u] = XVOUT(vec4<f32>(select(u0, u2, s1), select(u1, u3, s1), select(u2, u0, s1), select(u3, u1, s1)) * inv_l);\n    }}",
            dt * 4,
            dt * 4 + 1
        );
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

pub(super) fn dispatch_fwd_coop(
    ctx: &GpuContext,
    q: &wgpu::Buffer,
    k: &wgpu::Buffer,
    v: &wgpu::Buffer,
    o: &wgpu::Buffer,
    lse: Option<&wgpu::Buffer>,
    cfg: FlashAttnConfig,
) -> Result<()> {
    let (br, bc) = pick_tile(ctx, cfg);
    let def = if lse.is_some() { &FLASH_FWD_COOP_LSE } else { &FLASH_FWD_COOP };
    let spec = Spec::new()
        .u32("HD", cfg.head_dim as u32)
        .u32("BR", br)
        .u32("BC", bc)
        .bool("CAUSAL", cfg.causal)
        .bool("OUT_BNHD", cfg.out_bnhd)
        .f16(true)
        .coop(true)
        .subgroups(true);
    let kern = ctx.kernel(def, spec)?;
    let p = Params::new().uz(cfg.heads)?.uz(cfg.n_q)?.uz(cfg.n_kv)?.uz(cfg.past_len)?.f(cfg.scale);
    let grid = check_grid_2d(ctx, cfg.n_q.div_ceil(br as usize), cfg.b * cfg.heads, def.name)?;
    if let Some(l) = lse {
        ctx.dispatch(&kern, &[q, k, v, o, l], &p, grid)
    } else {
        ctx.dispatch(&kern, &[q, k, v, o], &p, grid)
    }
}
