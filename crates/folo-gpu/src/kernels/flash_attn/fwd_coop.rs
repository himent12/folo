//! Tensor-Core (`coop_mat16x16<f16> -> f32`) online-softmax FlashAttention forward kernel.
//!
//! Each 32-lane subgroup owns `16` query rows (`2` lanes per query row, exchanging softmax max/sum in 1 cycle
//! via `subgroupShuffleXor(..., 1u)` with zero workgroup barriers), keeps the running `O` accumulator in `F32`
//! registers (`HD / 2` floats per lane), and computes both `Q @ K^T` (`coopLoadT` + column-major `coopLoad`)
//! and `P @ V` (`coopLoadT` + `coopLoadT`) with zero shared-memory transposes.

use std::fmt::Write as _;

use super::{FlashAttnConfig, TILED_MAX_HD, WGSL_FLASH_HELPERS, check_grid_2d, scalar_x_prelude};
use crate::DType;
use crate::context::GpuContext;
use crate::error::Result;
use crate::pipeline::{Access, KernelDef, Params, Source, Spec};

const BC: u32 = 32;
const PAD: u32 = 8;
const STRIDE_C: u32 = BC + PAD;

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

fn coop_shared_bytes(br: u32, hd: u32) -> u32 {
    let n_sg = br / 16;
    let sd = hd + PAD;
    let qs = br * sd * 2;
    let ks = BC * sd * 2;
    let vs = BC * sd * 2;
    let ss = n_sg * 512 * 4;
    let ps = n_sg * 16 * STRIDE_C * 2;
    qs + ks + vs + ss + ps
}

pub(super) fn can_use_coop(ctx: &GpuContext, cfg: FlashAttnConfig) -> bool {
    ctx.tensor_cores()
        && cfg.dtype == DType::F16
        && cfg.head_dim >= 16
        && cfg.head_dim <= TILED_MAX_HD
        && cfg.head_dim.is_multiple_of(16)
        && coop_shared_bytes(16, cfg.head_dim as u32) <= ctx.caps().max_workgroup_storage
}

fn pick_br(ctx: &GpuContext, cfg: FlashAttnConfig) -> u32 {
    let hd = cfg.head_dim as u32;
    let max_wg = ctx.caps().max_workgroup_storage;
    if cfg.n_q <= 128 {
        return 16;
    }
    let bh = cfg.b * cfg.heads;
    if bh * cfg.n_q.div_ceil(64) >= 64 && coop_shared_bytes(64, hd) <= max_wg {
        64
    } else if coop_shared_bytes(32, hd) <= max_wg {
        32
    } else {
        16
    }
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

fn gen_fwd_coop(spec: &Spec, save_lse: bool) -> String {
    let hd = clamp_hd(spec);
    let br = clamp_br(spec);
    let n_sg = br / 16;
    let threads = 32 * n_sg;
    let k_tiles = hd / 16;
    let stride_d = hd + PAD;
    let causal = spec.get_bool("CAUSAL");
    let out_bnhd = spec.get_bool("OUT_BNHD");

    let q_len = br * stride_d;
    let kv_len = BC * stride_d;
    let ss_len = n_sg * 512;
    let ps_len = n_sg * 16 * STRIDE_C;

    // Condition 2 of `coop::support::experimental_opt_in`: assert every coopLoad/Store lies in bounds.
    assert!(
        ((n_sg - 1) * 16) * stride_d + (k_tiles - 1) * 16 + 15 * stride_d + 16 <= q_len
            && 16 * stride_d + (k_tiles - 1) * 16 + 15 * stride_d + 16 <= kv_len
            && (n_sg - 1) * 512 + 16 + 15 * 32 + 16 <= ss_len
            && (n_sg - 1) * 16 * STRIDE_C + 16 + 15 * STRIDE_C + 16 <= ps_len,
        "flash_attn_fwd_coop fragment out of bounds (br={br}, hd={hd})"
    );

    let mut s = String::with_capacity(6144);
    s.push_str(&scalar_x_prelude(true));
    s.push_str(WGSL_FLASH_HELPERS);
    let _ = writeln!(
        s,
        "@group(0) @binding(1) var<storage, read> Q: array<f16>;\n\
         @group(0) @binding(2) var<storage, read> K: array<f16>;\n\
         @group(0) @binding(3) var<storage, read> V: array<f16>;\n\
         @group(0) @binding(4) var<storage, read_write> O: array<f16>;"
    );
    if save_lse {
        let _ = writeln!(s, "@group(0) @binding(5) var<storage, read_write> LSE: array<f32>;");
    }
    let _ = writeln!(
        s,
        "var<workgroup> Qs: array<f16, {q_len}>;\n\
         var<workgroup> Ks: array<f16, {kv_len}>;\n\
         var<workgroup> Vs: array<f16, {kv_len}>;\n\
         var<workgroup> Ss: array<f32, {ss_len}>;\n\
         var<workgroup> Ps: array<f16, {ps_len}>;\n\
         @compute @workgroup_size({threads})\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) tid: u32,\n\
         \x20       @builtin(subgroup_id) sgid: u32, @builtin(subgroup_invocation_id) lane: u32) {{\n\
         \x20 let heads = pu(0u); let n_q = pu(1u); let n_kv = pu(2u); let past = pu(3u); let scale = pf(4u);\n\
         \x20 let q0 = wid.x * {br}u; let bh = wid.y; let bi = bh / heads; let hi = bh - bi * heads;\n\
         \x20 let sg = min(sgid, {}u);\n\
         \x20 let r_loc = lane >> 1u; let half = lane & 1u;\n\
         \x20 let q_row = q0 + sg * 16u + r_loc;\n\
         \x20 let q_base_g = bh * n_q * {hd}u; let kv_base_g = bh * n_kv * {hd}u;\n\
         \x20 let s_base = sg * 512u; let p_base = sg * {}u;",
        n_sg - 1,
        16 * STRIDE_C
    );

    // Load Q block [BR, HD] into Qs (zero-padded for q_row >= n_q).
    let _ = writeln!(
        s,
        "  for (var idx = tid; idx < {}u; idx += {threads}u) {{\n\
         \x20   let r = idx / {hd}u; let d = idx - r * {hd}u; let gr = q0 + r;\n\
         \x20   var val = f16(0.0); if (gr < n_q) {{ val = Q[q_base_g + gr * {hd}u + d]; }}\n\
         \x20   Qs[r * {stride_d}u + d] = val;\n\
         \x20 }}\n  workgroupBarrier();",
        br * hd
    );

    // Per-lane F32 online softmax state and O accumulator (HD / 2 floats per lane).
    let acc_len = hd / 2;
    let _ = writeln!(
        s,
        "  var has_m = false; var m_i = 0.0; var l_i = 0.0;\n  var o_acc: array<f32, {acc_len}>;"
    );
    for i in 0..acc_len {
        let _ = writeln!(s, "  o_acc[{i}] = 0.0;");
    }

    // Workgroup-uniform causal upper bound on KV columns.
    if causal {
        let _ = writeln!(s, "  let max_k = min(n_kv, past + min(q0 + {br}u, n_q));");
    } else {
        let _ = writeln!(s, "  let max_k = n_kv;");
    }

    // Main KV loop.
    let _ = writeln!(
        s,
        "  for (var k0 = 0u; k0 < max_k; k0 += {BC}u) {{\n\
         \x20   for (var idx = tid; idx < {}u; idx += {threads}u) {{\n\
         \x20     let r = idx / {hd}u; let d = idx - r * {hd}u; let gk = k0 + r;\n\
         \x20     var kv = f16(0.0); var vv = f16(0.0);\n\
         \x20     if (gk < n_kv) {{ let o = kv_base_g + gk * {hd}u + d; kv = K[o]; vv = V[o]; }}\n\
         \x20     Ks[r * {stride_d}u + d] = kv; Vs[r * {stride_d}u + d] = vv;\n\
         \x20   }}\n    workgroupBarrier();",
        BC * hd
    );

    // 1. S = Q @ K^T -> two 16x16 tiles (cols 0..16 and 16..32), zero transpose via col-major coopLoad.
    let _ = writeln!(s, "    var s0 = coop_mat16x16<f32, C>(); var s1 = coop_mat16x16<f32, C>();");
    for kt in 0..k_tiles {
        let _ = writeln!(
            s,
            "    {{\n\
             \x20     let fq = coopLoadT<coop_mat16x16<f16, A>>(&Qs[(sg * 16u) * {stride_d}u + {}u], {stride_d}u);\n\
             \x20     let fk0 = coopLoad<coop_mat16x16<f16, B>>(&Ks[{}u], {stride_d}u);\n\
             \x20     let fk1 = coopLoad<coop_mat16x16<f16, B>>(&Ks[{}u], {stride_d}u);\n\
             \x20     s0 = coopMultiplyAdd(fq, fk0, s0); s1 = coopMultiplyAdd(fq, fk1, s1);\n    }}",
            kt * 16,
            kt * 16,
            16 * stride_d + kt * 16
        );
    }
    let _ = writeln!(
        s,
        "    coopStoreT(s0, &Ss[s_base], 32u); coopStoreT(s1, &Ss[s_base + 16u], 32u);\n\
         \x20   subgroupBarrier();"
    );

    // 2. Online F32 softmax over 32 cols (2 lanes/row, 16 cols/lane, 1-cycle subgroupShuffleXor).
    let causal_cond = if causal { " && (k_col <= past + q_row)" } else { "" };
    let _ = writeln!(
        s,
        "    var sc: array<f32, 16>; var has_loc = 0u; var m_loc = 0.0; var any_nan = 0u;\n\
         \x20   let s_row = s_base + r_loc * 32u + half * 16u;\n\
         \x20   for (var c = 0u; c < 16u; c += 1u) {{\n\
         \x20     let k_col = k0 + half * 16u + c;\n\
         \x20     let ok = (k_col < n_kv){causal_cond};\n\
         \x20     let sv = Ss[s_row + c] * scale;\n\
         \x20     sc[c] = select(0.0, sv, ok);\n\
         \x20     if (ok) {{ if (isnan1(sv)) {{ any_nan = 1u; has_loc = 1u; }} else if (has_loc == 0u) {{ m_loc = sv; has_loc = 1u; }} else {{ m_loc = max(m_loc, sv); }} }}\n\
         \x20   }}\n\
         \x20   let other_has = subgroupShuffleXor(has_loc, 1u);\n\
         \x20   let other_m = subgroupShuffleXor(m_loc, 1u);\n\
         \x20   let has_blk = (has_loc | other_has) != 0u;\n\
         \x20   let m_pair = select(select(0.0, other_m, other_has != 0u), select(m_loc, max(m_loc, other_m), other_has != 0u), has_loc != 0u);\n\
         \x20   let blk_nan = (any_nan | subgroupShuffleXor(any_nan, 1u)) != 0u;\n\
         \x20   var m_blk = m_pair;\n\
         \x20   if (blk_nan) {{ m_blk = qnan_f(); }}\n\
         \x20   let m_new = select(m_i, select(m_blk, max_nan(m_i, m_blk), has_m), has_blk);\n\
         \x20   let m_i_neginf = !has_m || (bitcast<u32>(m_i) == 0xff800000u);\n\
         \x20   let alpha = select(1.0, select(exp(select(m_new, m_i, !m_i_neginf) - m_new), 0.0, m_i_neginf), has_blk);\n\
         \x20   let m_new_nan = isnan1(m_new);\n\
         \x20   var l_loc = 0.0;\n\
         \x20   let p_row = p_base + r_loc * {STRIDE_C}u + half * 16u;\n\
         \x20   for (var c = 0u; c < 16u; c += 1u) {{\n\
         \x20     let k_col = k0 + half * 16u + c;\n\
         \x20     let ok = (k_col < n_kv){causal_cond};\n\
         \x20     let valid_p = has_blk && ok && (m_new_nan || bitcast<u32>(sc[c]) != 0xff800000u);\n\
         \x20     let p = select(0.0, exp(select(m_new, sc[c], valid_p) - m_new), valid_p);\n\
         \x20     l_loc += p; Ps[p_row + c] = f16(p);\n\
         \x20   }}\n\
         \x20   let l_blk = l_loc + subgroupShuffleXor(l_loc, 1u);\n\
         \x20   l_i = l_i * alpha + l_blk; m_i = m_new; has_m = has_m || has_blk;"
    );
    for i in 0..acc_len {
        let _ = writeln!(s, "    o_acc[{i}] *= alpha;");
    }
    let _ = writeln!(
        s,
        "    subgroupBarrier();\n\
         \x20   let fp0 = coopLoadT<coop_mat16x16<f16, A>>(&Ps[p_base], {STRIDE_C}u);\n\
         \x20   let fp1 = coopLoadT<coop_mat16x16<f16, A>>(&Ps[p_base + 16u], {STRIDE_C}u);"
    );

    // 3. O += P @ V using Tensor Cores (2 head-dim tiles at a time into Ss[s_base], stride 32).
    let mut dt = 0u32;
    while dt < k_tiles {
        let pair = dt + 1 < k_tiles;
        if pair {
            let _ = writeln!(
                s,
                "    {{\n\
                 \x20     let fv00 = coopLoadT<coop_mat16x16<f16, B>>(&Vs[{}u], {stride_d}u);\n\
                 \x20     let fv10 = coopLoadT<coop_mat16x16<f16, B>>(&Vs[{}u], {stride_d}u);\n\
                 \x20     let fv01 = coopLoadT<coop_mat16x16<f16, B>>(&Vs[{}u], {stride_d}u);\n\
                 \x20     let fv11 = coopLoadT<coop_mat16x16<f16, B>>(&Vs[{}u], {stride_d}u);\n\
                 \x20     var pv0 = coopMultiplyAdd(fp0, fv00, coop_mat16x16<f32, C>());\n\
                 \x20     pv0 = coopMultiplyAdd(fp1, fv10, pv0);\n\
                 \x20     var pv1 = coopMultiplyAdd(fp0, fv01, coop_mat16x16<f32, C>());\n\
                 \x20     pv1 = coopMultiplyAdd(fp1, fv11, pv1);\n\
                 \x20     coopStoreT(pv0, &Ss[s_base], 32u); coopStoreT(pv1, &Ss[s_base + 16u], 32u);\n\
                 \x20     subgroupBarrier();\n\
                 \x20     let ob = s_base + r_loc * 32u + half * 8u;",
                dt * 16,
                16 * stride_d + dt * 16,
                (dt + 1) * 16,
                16 * stride_d + (dt + 1) * 16
            );
            for j in 0..8 {
                let _ = writeln!(
                    s,
                    "      o_acc[{}] += Ss[ob + {j}u]; o_acc[{}] += Ss[ob + 16u + {j}u];",
                    dt * 8 + j,
                    (dt + 1) * 8 + j
                );
            }
            if dt + 2 < k_tiles {
                let _ = writeln!(s, "      subgroupBarrier();");
            }
            let _ = writeln!(s, "    }}");
            dt += 2;
        } else {
            let _ = writeln!(
                s,
                "    {{\n\
                 \x20     let fv0 = coopLoadT<coop_mat16x16<f16, B>>(&Vs[{}u], {stride_d}u);\n\
                 \x20     let fv1 = coopLoadT<coop_mat16x16<f16, B>>(&Vs[{}u], {stride_d}u);\n\
                 \x20     var pv = coopMultiplyAdd(fp0, fv0, coop_mat16x16<f32, C>());\n\
                 \x20     pv = coopMultiplyAdd(fp1, fv1, pv);\n\
                 \x20     coopStoreT(pv, &Ss[s_base], 16u); subgroupBarrier();\n\
                 \x20     let ob = s_base + r_loc * 16u + half * 8u;",
                dt * 16,
                16 * stride_d + dt * 16
            );
            for j in 0..8 {
                let _ = writeln!(s, "      o_acc[{}] += Ss[ob + {j}u];", dt * 8 + j);
            }
            let _ = writeln!(s, "    }}");
            dt += 1;
        }
    }
    let _ = writeln!(s, "    workgroupBarrier();\n  }}");

    // 4. Epilogue: normalize O and write O (+ optional LSE).
    let o_off = if out_bnhd { "((bi * n_q + q_row) * heads + hi) * " } else { "(bh * n_q + q_row) * " };
    let _ = writeln!(
        s,
        "  if (q_row < n_q) {{\n\
         \x20   let empty = (bitcast<u32>(l_i) & 0x7fffffffu) == 0u;\n\
         \x20   let inv_l = select(1.0 / l_i, 0.0, empty);\n\
         \x20   let o_row = {o_off}{hd}u;"
    );
    for kt in 0..k_tiles {
        for j in 0..8 {
            let _ = writeln!(
                s,
                "    O[o_row + {}u + half * 8u + {j}u] = XOUT(o_acc[{}] * inv_l);",
                kt * 16,
                kt * 8 + j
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

pub(super) fn dispatch_fwd_coop(
    ctx: &GpuContext,
    q: &wgpu::Buffer,
    k: &wgpu::Buffer,
    v: &wgpu::Buffer,
    o: &wgpu::Buffer,
    lse: Option<&wgpu::Buffer>,
    cfg: FlashAttnConfig,
) -> Result<()> {
    let br = pick_br(ctx, cfg);
    let def = if lse.is_some() { &FLASH_FWD_COOP_LSE } else { &FLASH_FWD_COOP };
    let spec = Spec::new()
        .u32("HD", cfg.head_dim as u32)
        .u32("BR", br)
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
