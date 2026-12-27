//! Fused FlashAttention-2 forward and backward GPU kernels with online `F32` softmax.
//!
//! - [`fwd_coop`] / [`bwd_coop`]: Tensor-Core (`coop_mat16x16<f16> -> f32`) fast path when
//!   `ctx.tensor_cores() && dtype == F16 && hd ∈ {16, 32, ..., 128}` (`hd % 16 == 0`), with zero
//!   shared-memory transposes, register-resident `A` fragments, unrolled `F32` forward accumulators
//!   (`BR ∈ {16, 32, 64}`, `BC ∈ {32, 64}`, `32768.0` `P` prescaling, bank-conflict-free swizzled `Ss`,
//!   non-contracted `no_fma` logit scaling) and persistent `coop_mat16x16<f32, C>` backward accumulators,
//!   coalesced `vec4<f16>` I/O, and subgroup-uniform finite-max `P^T`/`dS` dynamic scaling so
//!   `GradScaler(65536.0)` and peaked softmaxes never overflow or underflow `F16` across all sequence lengths `N`.
//! - [`fwd_scalar`] / [`bwd_scalar`]: Workgroup-tiled `F32`/`F16` path (32-wide subgroup shuffle fast path
//!   plus portable shared-memory fallback with zero subgroup/cooperative instructions, `<= 16 KiB` shared
//!   memory on `hd <= 64`, running on DX12/Metal/WebGPU/`wasm32`), plus a general streaming fallback for
//!   non-4-aligned or `hd > 128` (`<= 1024`) head dims.
//! - High SM occupancy across both small `N` (`p5_attn`: `N = 36..64` uses `Br = 16`) and large `N`
//!   (`BottleneckAttnBlock`: `N = 256..1024` uses `Br = 32/64`), never materialising `[B, H, N_q, N_kv]`.

mod bwd;
mod bwd_coop;
mod bwd_scalar;
mod fwd_coop;
mod fwd_scalar;

pub use bwd::flash_attn_backward;

use super::{
    check_storage_buf, check_storage_bufs, check_storage_slots, check_u32_span, emit_binds, prod, scalar_io,
    strided, typed_io,
};
use crate::DType;
use crate::context::GpuContext;
use crate::error::{GpuError, Result};
use crate::kernels::gemm::check_dtype;
use crate::pipeline::{KernelDef, Params, Spec};
use std::fmt::Write as _;

/// Padding in the cooperative attention shared-memory layout.
pub(super) const COOP_PAD: u32 = 8;
/// Padded row stride of the score tile, in f32 elements.
pub(super) const COOP_STRIDE_S: u32 = 36; // 32 + 4 f32s (144 B): 16-B aligned for coopStoreT, bank-conflict-free swizzle.
/// Per-subgroup storage for a padded 16-row score tile.
pub(super) const COOP_SS_ELEMS_PER_SG: u32 = 16 * COOP_STRIDE_S; // 576 f32s
/// Pairwise sum of four shared dot-product partials in the required addition order.
pub(super) const SH_DOT4: &str = "(sh_dot[db] + sh_dot[db + 1u]) + (sh_dot[db + 2u] + sh_dot[db + 3u])";

/// Forward input and output bindings, including optional saved log-sum-exp values.
pub(super) type FwdBufs<'a> =
    (&'a wgpu::Buffer, &'a wgpu::Buffer, &'a wgpu::Buffer, &'a wgpu::Buffer, Option<&'a wgpu::Buffer>);
/// Backward read bindings in shader order.
pub(super) type BwdIn<'a> = [&'a wgpu::Buffer; 6];

/// Describe the read-only bindings used by the backward attention kernels.
pub(super) fn bwd_reads(ty: &'static str) -> [(&'static str, &'static str); 6] {
    [("Q", ty), ("K", ty), ("V", ty), ("DO", ty), ("LSE", "f32"), ("D", "f32")]
}

/// Condition 2 of `coop::support::experimental_opt_in`: prove every cooperative fragment in bounds.
#[allow(clippy::too_many_arguments)]
pub(super) fn assert_coop_bounds(
    tag: &str,
    (n_sg, k_tiles, stride_d, stride_p): (u32, u32, u32, u32),
    (second_off, inner_last_row): (u32, u32),
    (buf_len, ss_len, ps_len): (u32, u32, u32),
    p_tail: u32,
) {
    let ps_per_sg = 16 * stride_p;
    assert!(
        ((n_sg - 1) * 16) * stride_d + (k_tiles - 1) * 16 + 15 * stride_d + 16 <= buf_len
            && second_off + inner_last_row * stride_d + (k_tiles - 1) * 16 + 15 * stride_d + 16 <= buf_len
            && (n_sg - 1) * COOP_SS_ELEMS_PER_SG + 16 + 15 * COOP_STRIDE_S + 16 <= ss_len
            && (n_sg - 1) * ps_per_sg + p_tail + 15 * stride_p + 16 <= ps_len,
        "{tag} fragment out of bounds"
    );
}

/// Emit `A_reg @ Buf[slot_expr + b_off]^T` (`16 x 32`) into `Ss[s_base]` (stride `COOP_STRIDE_S`) + `subgroupBarrier()`.
pub(super) fn emit_coop_matmul_t(
    s: &mut String,
    a_pfx: &str,
    slot_expr: &str,
    b_off: u32,
    k_tiles: u32,
    stride_d: u32,
) {
    let _ = writeln!(s, "    {{\n      var c0 = coop_mat16x16<f32, C>(); var c1 = coop_mat16x16<f32, C>();");
    let pfx = if slot_expr.is_empty() { String::new() } else { format!("{slot_expr} + ") };
    for kt in 0..k_tiles {
        let _ = writeln!(
            s,
            "      {{\n\
             \x20       let fb0 = coopLoad<coop_mat16x16<f16, B>>(&Buf[{pfx}{}u], {stride_d}u);\n\
             \x20       let fb1 = coopLoad<coop_mat16x16<f16, B>>(&Buf[{pfx}{}u], {stride_d}u);\n\
             \x20       c0 = coopMultiplyAdd({a_pfx}_{kt}, fb0, c0); c1 = coopMultiplyAdd({a_pfx}_{kt}, fb1, c1);\n      }}",
            b_off + kt * 16,
            b_off + 16 * stride_d + kt * 16
        );
    }
    let _ = writeln!(
        s,
        "      coopStoreT(c0, &Ss[s_base], {COOP_STRIDE_S}u); coopStoreT(c1, &Ss[s_base + 16u], {COOP_STRIDE_S}u);\n\
         \x20     subgroupBarrier();\n    }}"
    );
}

/// Stage saved row statistics for the backward pass.
pub(super) fn emit_load_ls_ds(count: u32) -> String {
    format!(
        "    if (tid < {count}u) {{\n\
         \x20     let gq = q0 + tid; var lv = -1e38; var dv_s = 0.0;\n\
         \x20     if (gq < n_q) {{ lv = LSE[bh * n_q + gq]; dv_s = D[bh * n_q + gq]; }}\n\
         \x20     Ls[tid] = lv; Ds[tid] = dv_s;\n    }}\n"
    )
}

/// Emit the bounded component loop used by the general attention kernels.
pub(super) fn emit_gen_u_loop(s: &mut String, ind: &str, max_u: u32, body: &str) {
    let _ = writeln!(s, "{ind}for (var u = 0u; u < {max_u}u; u += 1u) {{ let d = tid + u * 64u; {body} }}");
}

fn clamp_hd(spec: &Spec) -> u32 {
    let hd = spec.get_u32("HD", 64);
    if (16..=128).contains(&hd) && hd.is_multiple_of(16) { hd } else { 64 }
}

/// Restrict the requested outer block to a supported tile size.
pub(super) fn clamp_outer_blk(spec: &Spec, key: &str) -> u32 {
    match spec.get_u32(key, 16) {
        16 | 32 | 64 => spec.get_u32(key, 16),
        _ => 16,
    }
}

/// Check precision, device features and the shared-memory budget for cooperative attention.
pub(super) fn coop_eligible(ctx: &GpuContext, cfg: FlashAttnConfig, min_smem: u32) -> bool {
    ctx.tensor_cores()
        && cfg.dtype == DType::F16
        && cfg.head_dim >= 16
        && cfg.head_dim <= TILED_MAX_HD
        && cfg.head_dim.is_multiple_of(16)
        && min_smem <= ctx.caps().max_workgroup_storage
}

/// Select a cooperative outer tile within the workgroup storage limit.
pub(super) fn pick_coop_outer(
    ctx: &GpuContext,
    cfg: FlashAttnConfig,
    n_outer: usize,
    smem_for: impl Fn(u32) -> u32,
) -> u32 {
    let max_wg = ctx.caps().max_workgroup_storage;
    let bh = cfg.b * cfg.heads;
    if n_outer > 32 && bh * n_outer.div_ceil(64) >= 128 && smem_for(64) <= max_wg {
        64
    } else if n_outer > 16 && bh * n_outer.div_ceil(32) >= 64 && smem_for(32) <= max_wg {
        32
    } else {
        16
    }
}

/// Stage `[rows, hd]` from global memory via `Buf` into persistent `coop_mat16x16<f16, A>` registers `{pfx}_0..`.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_coop_stage_a(
    s: &mut String,
    pfx: &str,
    rows: u32,
    hd: u32,
    threads: u32,
    stride_d: u32,
    base_row: &str,
    limit: &str,
    load_body: impl Fn(&str, &str) -> String,
) {
    emit_load_vec4(s, "  ", rows, hd, threads, stride_d, None, base_row, limit, load_body);
    let _ = writeln!(s, "  workgroupBarrier();");
    for kt in 0..(hd / 16) {
        let _ = writeln!(
            s,
            "  let {pfx}_{kt} = coopLoadT<coop_mat16x16<f16, A>>(&Buf[(sg * 16u) * {stride_d}u + {}u], {stride_d}u);",
            kt * 16
        );
    }
    let _ = writeln!(s, "  workgroupBarrier();");
}

/// Emit common cooperative-matrix FlashAttention shader header (prelude, bindings, workgroup tiles, and
/// subgroup/lane index setup).
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_coop_header(
    s: &mut String,
    with_scalar_io: bool,
    reads: &[(&str, &str)],
    rws: &[(&str, &str)],
    (buf_len, ss_len, ps_len): (u32, u32, u32),
    extra_wg: &str,
    (outer_blk, hd, stride_p): (u32, u32, u32),
    (tile0, sg0, row_var): (&str, &str, &str),
) {
    let n_sg = outer_blk / 16;
    let threads = 32 * n_sg;
    let d4 = hd / 4;
    let ps_elems_per_sg = 16 * stride_p;
    if with_scalar_io {
        s.push_str(&scalar_x_prelude(true));
    }
    s.push_str(&vec4_x_prelude(true));
    s.push_str(WGSL_FLASH_HELPERS);
    s.push_str(&emit_binds(reads, rws));
    let _ = writeln!(
        s,
        "var<workgroup> Buf: array<f16, {buf_len}>;\n\
         {extra_wg}\
         var<workgroup> Ss: array<f32, {ss_len}>;\n\
         var<workgroup> Ps: array<f16, {ps_len}>;\n\
         @compute @workgroup_size({threads})\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) tid: u32,\n\
         \x20       @builtin(subgroup_id) sgid: u32, @builtin(subgroup_invocation_id) lane: u32) {{\n\
         \x20 let heads = pu(0u); let n_q = pu(1u); let n_kv = pu(2u); let past = pu(3u); let scale = pf(4u);\n\
         \x20 let no_fma = select(0u, 1u, heads == 0u);\n\
         \x20 let {tile0} = wid.x * {outer_blk}u; let bh = wid.y; let bi = bh / heads; let hi = bh - bi * heads;\n\
         \x20 let sg = min(sgid, {}u); let r_loc = lane >> 1u; let half = lane & 1u;\n\
         \x20 let shift = ((r_loc >> 3u) << 1u) | half;\n\
         \x20 let {sg0} = {tile0} + sg * 16u; let {row_var} = {sg0} + r_loc;\n\
         \x20 let q_base4 = bh * n_q * {d4}u; let kv_base4 = bh * n_kv * {d4}u;\n\
         \x20 let s_base = sg * {COOP_SS_ELEMS_PER_SG}u; let p_base = sg * {ps_elems_per_sg}u;\n\
         \x20 let s_row = s_base + r_loc * {COOP_STRIDE_S}u + half * 16u;\n\
         \x20 let p_row = p_base + r_loc * {stride_p}u + half * 16u;",
        n_sg - 1
    );
}

/// Append layout flags after the tile fields to match persisted warm-up keys.
pub(super) fn flash_base_spec(tile: Spec, cfg: FlashAttnConfig, with_x_f16: bool) -> Spec {
    let spec = if with_x_f16 {
        let x_f16 = cfg.dtype == DType::F16;
        tile.bool("X_F16", x_f16).f16(x_f16)
    } else {
        tile.f16(true).coop(true).subgroups(true)
    };
    spec.bool("CAUSAL", cfg.causal).bool("OUT_BNHD", cfg.out_bnhd)
}

/// Compute the row offset for the requested attention output layout.
pub(super) fn bnhd_off(out_bnhd: bool, row: &str, stride: &str) -> String {
    if out_bnhd {
        format!("((bi * n_q + {row}) * heads + hi) * {stride}")
    } else {
        format!("(bh * n_q + {row}) * {stride}")
    }
}

/// Emit common 4-thread-per-row scalar FlashAttention `main` header and index setup.
pub(super) fn emit_scalar_main_hdr(
    s: &mut String,
    threads: u32,
    br: u32,
    tile0: &str,
    row_var: &str,
    extra: &str,
) {
    let _ = writeln!(
        s,
        "@compute @workgroup_size({threads})\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) tid: u32) {{\n\
         \x20 let heads = pu(0u); let n_q = pu(1u); let n_kv = pu(2u); let d4 = pu(3u);\n\
         \x20 let past = pu(4u); let scale = pf(5u);\n\
         \x20 let {tile0} = wid.x * {br}u; let bh = wid.y; let bi = bh / heads; let hi = bh - bi * heads;\n\
         \x20 let r = tid / {TP}u; let tp = tid - r * {TP}u; let {row_var} = {tile0} + r;\n\
         \x20 let q_base = bh * n_q * d4; let kv_base = bh * n_kv * d4;{extra}"
    );
}

/// Emit common 64-thread general streaming FlashAttention header (prelude, bindings, workgroup scratch, `main`).
pub(super) fn emit_gen_main_hdr(
    s: &mut String,
    x_f16: bool,
    reads: &[(&str, &str)],
    rws: &[(&str, &str)],
    sh_decl: &str,
    row_var: &str,
    extra: &str,
) {
    s.push_str(&scalar_x_prelude(x_f16));
    s.push_str(WGSL_FLASH_HELPERS);
    s.push_str(&emit_binds(reads, rws));
    let _ = writeln!(
        s,
        "{sh_decl}\n\
         @compute @workgroup_size(64)\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) tid: u32) {{\n\
         \x20 let heads = pu(0u); let n_q = pu(1u); let n_kv = pu(2u); let hd = pu(3u);\n\
         \x20 let past = pu(4u); let scale = pf(5u);\n\
         \x20 let {row_var} = wid.x; let bh = wid.y; let bi = bh / heads; let hi = bh - bi * heads;\n\
         {extra}"
    );
}

/// Emit a tiled `vec4<f32>` shared-memory loader loop + optional pre-barrier snippet + `workgroupBarrier()`.
pub(super) fn emit_scalar_tile_load(
    s: &mut String,
    (tile_len, threads, sh_d): (u32, u32, u32),
    (base_tile, lim, g_var): (&str, &str, &str),
    (load_stmts, zero_stmts, extra_before_barrier): (&str, &str, &str),
) {
    let _ = writeln!(
        s,
        "    for (var idx = tid; idx < {tile_len}u; idx += {threads}u) {{\n\
         \x20     let c = idx / {sh_d}u; let d = idx - c * {sh_d}u; let {g_var} = {base_tile} + c;\n\
         \x20     if ({g_var} < {lim} && d < d4) {{ {load_stmts} }}\n\
         \x20     else {{ {zero_stmts} }}\n\
         \x20   }}\n{extra_before_barrier}    workgroupBarrier();"
    );
}

/// Emit portable `sh_dot` accumulation loop over `bc` rows for 4-thread-per-row scalar FlashAttention kernels.
pub(super) fn emit_scalar_sh_dot(s: &mut String, bc: u32, sh_d: u32, regs: u32, reg_pfx: &str, arr: &str) {
    let _ = writeln!(
        s,
        "    for (var c = 0u; c < {bc}u; c += 1u) {{\n      var acc = 0.0; let kb = c * {sh_d}u + tp;"
    );
    for u in 0..regs {
        let _ = writeln!(s, "      acc += dot({reg_pfx}_{u}, {arr}[kb + {}u]);", u * TP);
    }
    let _ = writeln!(s, "      sh_dot[(r * {bc}u + c) * {TP}u + tp] = acc;\n    }}\n    workgroupBarrier();");
}

/// Emit 64-thread workgroup tree reduction for general streaming FlashAttention kernels.
pub(super) fn emit_gen_reduce64(s: &mut String, two_vars: bool) {
    if two_vars {
        s.push_str(
            "    sh_a[tid] = a; sh_b[tid] = b; workgroupBarrier();\n\
             \x20   for (var st = 32u; st > 0u; st >>= 1u) {\n\
             \x20     if (tid < st) { sh_a[tid] += sh_a[tid + st]; sh_b[tid] += sh_b[tid + st]; }\n\
             \x20     workgroupBarrier();\n    }\n",
        );
    } else {
        s.push_str(
            "    sh[tid] = acc; workgroupBarrier();\n\
             \x20   for (var st = 32u; st > 0u; st >>= 1u) {\n\
             \x20     if (tid < st) { sh[tid] += sh[tid + st]; }\n\
             \x20     workgroupBarrier();\n    }\n",
        );
    }
}

/// Build uniform `Params` and dispatch a FlashAttention kernel on a 2-D `(grid_x, B * H)` grid.
pub(super) fn dispatch_flash(
    ctx: &GpuContext,
    def: &'static KernelDef,
    spec: Spec,
    bufs: &[&wgpu::Buffer],
    cfg: FlashAttnConfig,
    d_stride: Option<usize>,
    grid_x: usize,
) -> Result<()> {
    let kern = ctx.kernel(def, spec)?;
    let mut p = Params::new().uz(cfg.heads)?.uz(cfg.n_q)?.uz(cfg.n_kv)?;
    if let Some(ds) = d_stride {
        p = p.uz(ds)?;
    }
    let p = p.uz(cfg.past_len)?.f(cfg.scale);
    let grid = check_grid_2d(ctx, grid_x, cfg.b * cfg.heads, def.name)?;
    ctx.dispatch(&kern, bufs, &p, grid)
}

/// Choose the kernel variant according to whether the caller saves log-sum-exp values.
#[allow(clippy::too_many_arguments)]
pub(super) fn dispatch_flash_fwd(
    ctx: &GpuContext,
    defs: [&'static KernelDef; 2],
    spec: Spec,
    (q, k, v, o, lse): FwdBufs<'_>,
    cfg: FlashAttnConfig,
    d_stride: Option<usize>,
    grid_x: usize,
) -> Result<()> {
    if let Some(l) = lse {
        dispatch_flash(ctx, defs[1], spec, &[q, k, v, o, l], cfg, d_stride, grid_x)
    } else {
        dispatch_flash(ctx, defs[0], spec, &[q, k, v, o], cfg, d_stride, grid_x)
    }
}

/// Bind inputs and requested gradient outputs in the order expected by the backward kernel.
#[allow(clippy::too_many_arguments)]
pub(super) fn dispatch_flash_bwd(
    ctx: &GpuContext,
    def: &'static KernelDef,
    spec: Spec,
    [q, k, v, grad_o, lse, d_buf]: BwdIn<'_>,
    outs: &[&wgpu::Buffer],
    cfg: FlashAttnConfig,
    d_stride: Option<usize>,
    grid_x: usize,
) -> Result<()> {
    let d = ctx.dummy();
    let mut all = [q, k, v, grad_o, lse, d_buf, d, d];
    all[6..6 + outs.len()].copy_from_slice(outs);
    dispatch_flash(ctx, def, spec, &all[..6 + outs.len()], cfg, d_stride, grid_x)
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
    let body = format!(
        "let gr = {base_row} + r; {decls}\n\
         {indent}    if (gr < {limit}) {{ {} }}\n\
         {indent}    let sb = r * {stride_d}u + c0;\n\
         {indent}    Buf[sb] = va.x; Buf[sb + 1u] = va.y; Buf[sb + 2u] = va.z; Buf[sb + 3u] = va.w;{store_b}",
        load_body("gr", "c4")
    );
    if threads.is_multiple_of(d4) && total_v4.is_multiple_of(threads) {
        let row_step = threads / d4;
        let _ = writeln!(
            s,
            "{indent}{{\n{indent}  let r0 = tid / {d4}u; let c4 = tid - r0 * {d4}u; let c0 = c4 * 4u;"
        );
        for u in 0..(rows / row_step) {
            let r_expr = if u == 0 { "r0".to_string() } else { format!("(r0 + {}u)", u * row_step) };
            let _ = writeln!(s, "{indent}  {{ let r = {r_expr}; {body} }}");
        }
        let _ = writeln!(s, "{indent}}}");
    } else {
        let _ = writeln!(
            s,
            "{indent}for (var idx = tid; idx < {total_v4}u; idx += {threads}u) {{\n\
             {indent}  let r = idx / {d4}u; let c4 = idx - r * {d4}u; let c0 = c4 * 4u; {body}\n{indent}}}"
        );
    }
}

// Both scalar kernels assign four threads to each row.
const TP: u32 = 4;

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

/// Maximum head dimension handled by the tiled FlashAttention kernels.
pub(crate) const TILED_MAX_HD: usize = 128;
/// Maximum head dimension handled by the general streaming FlashAttention kernels.
pub(crate) const GEN_MAX_HD: usize = 1024;

/// Configuration for [`flash_attn_forward`] and [`flash_attn_backward`].
#[derive(Clone, Copy, Debug)]
pub struct FlashAttnConfig {
    /// Batch size `B`.
    pub b: usize,
    /// Number of attention heads `H`.
    pub heads: usize,
    /// Query sequence length `N_q`.
    pub n_q: usize,
    /// Key/value sequence length `N_kv`.
    pub n_kv: usize,
    /// Per-head dimension `hd` (`1..=1024`).
    pub head_dim: usize,
    /// Softmax logit scale (typically `head_dim^(-0.5)`).
    pub scale: f32,
    /// Mask out key positions `k_col > past_len + q_row`.
    pub causal: bool,
    /// KV-cache prefix length offset for causal masking.
    pub past_len: usize,
    /// Layout of `O` and `dO`: `[B, N_q, H, hd]` when `true`, `[B, H, N_q, hd]` when `false`.
    pub out_bnhd: bool,
    /// Element dtype (`F32` or `F16`) of `Q`, `K`, `V`, `O`, and their gradients.
    pub dtype: DType,
}

/// Optional gradient output buffers `(dQ, dK, dV)` for [`flash_attn_backward`].
pub struct FlashAttnGradOut<'a> {
    /// Optional query gradient buffer `[B, H, N_q, hd]`.
    pub dq: Option<&'a wgpu::Buffer>,
    /// Optional key gradient buffer `[B, H, N_kv, hd]`.
    pub dk: Option<&'a wgpu::Buffer>,
    /// Optional value gradient buffer `[B, H, N_kv, hd]`.
    pub dv: Option<&'a wgpu::Buffer>,
}

/// Fast-math-safe WGSL helpers for NaN propagation and valid-LSE checks in FlashAttention kernels.
/// Runtime `let bits` avoids WGSL const-evaluation rejection of non-finite `bitcast<f32>` in Chrome Dawn/Tint.
pub(super) const WGSL_FLASH_HELPERS: &str = "\
fn isnan1(v: f32) -> bool { return (bitcast<u32>(v) & 0x7fffffffu) > 0x7f800000u; }\n\
fn neg_inf_f() -> f32 { let bits = 0xff800000u; return bitcast<f32>(bits); }\n\
fn qnan_f() -> f32 { let bits = 0x7fc00000u; return bitcast<f32>(bits); }\n\
fn max_nan(a: f32, b: f32) -> f32 { if (isnan1(a) || isnan1(b)) { return qnan_f(); } return max(a, b); }\n\
fn lse_valid(l: f32) -> bool { return isnan1(l) || !(l <= -1e37); }\n";

/// All fixed kernel definitions in this module, registered in `kernels::all_defs`.
pub(crate) static DEFS: &[&KernelDef] = &[
    fwd_coop::FLASH_FWD_COOP_DEFS[0],
    fwd_coop::FLASH_FWD_COOP_DEFS[1],
    fwd_scalar::DEFS[0],
    fwd_scalar::DEFS[1],
    fwd_scalar::DEFS[2],
    fwd_scalar::DEFS[3],
    bwd::BWD_D_DEF,
    bwd_coop::DEFS[0],
    bwd_coop::DEFS[1],
    bwd_scalar::DEFS[0],
    bwd_scalar::DEFS[1],
    bwd_scalar::DEFS[2],
    bwd_scalar::DEFS[3],
];

pub(super) fn scalar_x_prelude(f16: bool) -> String {
    scalar_io("XE", "XL", Some("XOUT"), f16)
}

/// Emit vector load and store conversions for attention inputs.
pub(super) fn vec4_x_prelude(f16: bool) -> String {
    typed_io("XV", "XVL", Some("XVOUT"), f16, true)
}

pub(super) fn check_grid_2d(ctx: &GpuContext, gx: usize, gy: usize, op: &str) -> Result<[u32; 3]> {
    let lim = ctx.caps().max_workgroups_per_dim as usize;
    if gx > lim || gy > lim {
        return Err(GpuError::Limit(format!("{op}: grid ({gx}, {gy}) exceeds workgroup limit {lim}")));
    }
    Ok([gx as u32, gy as u32, 1])
}

pub(super) fn validate_common(
    ctx: &GpuContext,
    mut cfg: FlashAttnConfig,
    op: &'static str,
) -> Result<(FlashAttnConfig, usize, usize)> {
    check_dtype(ctx, cfg.dtype, op)?;
    if cfg.head_dim == 0 || cfg.head_dim > GEN_MAX_HD {
        return Err(GpuError::Limit(format!(
            "{op}: head_dim {} outside supported 1..={GEN_MAX_HD}",
            cfg.head_dim
        )));
    }
    if !cfg.scale.is_finite() {
        return Err(GpuError::Shape(format!("{op}: scale must be finite (got {})", cfg.scale)));
    }
    let bh = prod(&[cfg.b, cfg.heads])?;
    let q_elems = prod(&[bh, cfg.n_q, cfg.head_dim])?;
    let kv_elems = prod(&[bh, cfg.n_kv, cfg.head_dim])?;
    check_u32_span(q_elems, op)?;
    check_u32_span(kv_elems, op)?;
    if !cfg.causal || cfg.past_len >= cfg.n_kv {
        cfg.causal = false;
        cfg.past_len = 0;
    }
    if cfg.causal {
        let causal_span = cfg
            .past_len
            .checked_add(cfg.n_q)
            .and_then(|v| v.checked_add(64))
            .ok_or_else(|| GpuError::Limit(format!("{op}: past_len + n_q overflow")))?;
        check_u32_span(causal_span, op)?;
    }
    Ok((cfg, q_elems, kv_elems))
}

/// Fused online-softmax FlashAttention forward pass.
///
/// Writes `o` (`[B, N_q, H, hd]` when `cfg.out_bnhd`, else `[B, H, N_q, hd]`) and optionally `lse`
/// (`[B, H, N_q]` `F32`) in a single GPU dispatch.
#[allow(clippy::too_many_arguments)]
pub fn flash_attn_forward(
    ctx: &GpuContext,
    q: &wgpu::Buffer,
    k: &wgpu::Buffer,
    v: &wgpu::Buffer,
    o: &wgpu::Buffer,
    lse: Option<&wgpu::Buffer>,
    cfg: FlashAttnConfig,
) -> Result<()> {
    let op = "flash_attn_fwd";
    check_storage_slots(ctx, if lse.is_some() { 5 } else { 4 }, op)?;
    let (cfg, q_elems, kv_elems) = validate_common(ctx, cfg, op)?;
    let lse_elems = prod(&[cfg.b, cfg.heads, cfg.n_q])?;
    check_storage_bufs(
        &[
            (q, q_elems, cfg.dtype),
            (k, kv_elems, cfg.dtype),
            (v, kv_elems, cfg.dtype),
            (o, q_elems, cfg.dtype),
        ],
        op,
    )?;
    if let Some(l) = lse {
        check_storage_buf(l, lse_elems, DType::F32, op)?;
    }
    if q_elems == 0 || kv_elems == 0 {
        if q_elems > 0 {
            strided::fill_words(ctx, o, (q_elems * cfg.dtype.size()).div_ceil(4), 0, 0)?;
            if let Some(l) = lse {
                let ni = f32::NEG_INFINITY.to_bits();
                strided::fill_words(ctx, l, lse_elems, ni, ni)?;
            }
        }
        return Ok(());
    }
    let bufs = (q, k, v, o, lse);
    if fwd_coop::can_use_coop(ctx, cfg) {
        fwd_coop::dispatch_fwd_coop(ctx, bufs, cfg)
    } else if cfg.head_dim <= TILED_MAX_HD && cfg.head_dim.is_multiple_of(4) {
        fwd_scalar::dispatch_fwd_scalar(ctx, bufs, cfg)
    } else {
        fwd_scalar::dispatch_fwd_gen(ctx, bufs, cfg)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::assert_close_slice;
    use crate::tests::{read_pod, sg_guard, upload_pod};

    fn test_cfg(
        b: usize,
        heads: usize,
        n_q: usize,
        n_kv: usize,
        hd: usize,
        causal: bool,
        out_bnhd: bool,
    ) -> FlashAttnConfig {
        FlashAttnConfig {
            b,
            heads,
            n_q,
            n_kv,
            head_dim: hd,
            scale: (hd as f32).powf(-0.5),
            causal,
            past_len: 0,
            out_bnhd,
            dtype: DType::F32,
        }
    }

    #[test]
    fn portable_no_subgroup_scalar_matches_subgroup_path() {
        let Some(ctx) = crate::tests::ctx() else { return };
        // Cover separate_kv (hd=48, REGS=3), shared KVs (hd=96, REGS=6), and BR=32 (n=136 > 128, hd=64).
        for &(n, hd, causal, out_bnhd) in
            &[(36usize, 48usize, false, true), (25, 96, true, false), (136, 64, true, true)]
        {
            let (b, heads) = (1usize, 2usize);
            let (q_elems, lse_elems) = (b * heads * n * hd, b * heads * n);
            // Restart each buffer's original input stream for every shape.
            let [qb, kb, vb, gob] = [1u32, 2, 3, 4].map(|mut x| {
                let values: Vec<f32> = (0..q_elems)
                    .map(|_| {
                        x = x.wrapping_mul(1664525).wrapping_add(1013904223);
                        ((x >> 9) as f32 / (1u32 << 23) as f32) * 1.4 - 0.7
                    })
                    .collect();
                upload_pod(&ctx, &values)
            });
            let cfg = test_cfg(b, heads, n, n, hd, causal, out_bnhd);
            let run = |portable| {
                let _g = sg_guard(portable);
                let alloc = |m| ctx.alloc(DType::F32.bytes(m)).unwrap();
                let (o, lse, dq, dk, dv) =
                    (alloc(q_elems), alloc(lse_elems), alloc(q_elems), alloc(q_elems), alloc(q_elems));
                flash_attn_forward(&ctx, qb.raw(), kb.raw(), vb.raw(), o.raw(), Some(lse.raw()), cfg)
                    .unwrap();
                let grads = FlashAttnGradOut { dq: Some(dq.raw()), dk: Some(dk.raw()), dv: Some(dv.raw()) };
                flash_attn_backward(
                    &ctx,
                    qb.raw(),
                    kb.raw(),
                    vb.raw(),
                    o.raw(),
                    gob.raw(),
                    lse.raw(),
                    grads,
                    cfg,
                )
                .unwrap();
                [o, dq, dk, dv].map(|buf| read_pod::<f32>(&ctx, buf.raw(), q_elems))
            };
            let (sg_out, p_out) = (run(false), run(true));
            for (tag, a, bv) in
                ["O", "dQ", "dK", "dV"].into_iter().zip(sg_out).zip(p_out).map(|((t, a), b)| (t, a, b))
            {
                assert_close_slice(&a, &bv, ..1e-5, &format!("{tag} (n={n} hd={hd} causal={causal})"));
            }
        }
    }

    #[test]
    fn zero_dim_fills_poisoned_buffers_and_past_len_normalizes() {
        let Some(ctx) = crate::tests::ctx() else { return };
        let (nan, b, heads, hd) = (0x7fc0_0000u32, 1usize, 2usize, 16usize);
        let (elems, lse_elems, dummy) = (b * heads * 4 * hd, b * heads * 4, ctx.alloc(16).unwrap());
        let poison = |m| {
            let buf = ctx.alloc(DType::F32.bytes(m)).unwrap();
            strided::fill_words(&ctx, buf.raw(), m, nan, nan).unwrap();
            buf
        };
        let all_eq = |buf: &wgpu::Buffer, m, v| read_pod::<f32>(&ctx, buf, m).iter().all(|&x| x == v);

        // 1. q_elems > 0, n_kv == 0: o -> 0.0, lse -> -inf, dq -> 0.0.
        let (q, o, lse, dq) =
            (ctx.alloc(DType::F32.bytes(elems)).unwrap(), poison(elems), poison(lse_elems), poison(elems));
        let (dr, qr, or, lr) = (dummy.raw(), q.raw(), o.raw(), lse.raw());
        let cfg_empty_kv = test_cfg(b, heads, 4, 0, hd, true, false);
        flash_attn_forward(&ctx, qr, dr, dr, or, Some(lr), cfg_empty_kv).unwrap();
        assert!(all_eq(or, elems, 0.0) && all_eq(lr, lse_elems, f32::NEG_INFINITY));
        let dq_only = FlashAttnGradOut { dq: Some(dq.raw()), dk: None, dv: None };
        flash_attn_backward(&ctx, qr, dr, dr, or, or, lr, dq_only, cfg_empty_kv).unwrap();
        assert!(all_eq(dq.raw(), elems, 0.0));

        // 2. q_elems == 0, kv_elems > 0: dk -> 0.0, dv -> 0.0.
        let (dk, dv) = (poison(elems), poison(elems));
        let cfg_empty_q = FlashAttnConfig { n_q: 0, n_kv: 4, ..cfg_empty_kv };
        let dkv_only = FlashAttnGradOut { dq: None, dk: Some(dk.raw()), dv: Some(dv.raw()) };
        flash_attn_backward(&ctx, dr, qr, qr, dr, dr, dr, dkv_only, cfg_empty_q).unwrap();
        assert!(all_eq(dk.raw(), elems, 0.0) && all_eq(dv.raw(), elems, 0.0));

        // 3. !causal or past_len >= n_kv normalizes cleanly (even huge past_len does not fail Params::uz).
        for causal in [true, false] {
            let cfg_huge = FlashAttnConfig { n_q: 4, n_kv: 4, causal, past_len: usize::MAX, ..cfg_empty_kv };
            let (norm_cfg, _, _) = validate_common(&ctx, cfg_huge, "test").unwrap();
            assert!(!norm_cfg.causal && norm_cfg.past_len == 0);
        }
    }

    #[test]
    fn flash_attn_wgsl_avoids_const_nonfinite_bitcasts() {
        use crate::pipeline::{Source, Spec};

        for def in DEFS {
            let Source::Generated(gen_fn) = def.source else { continue };
            for (sg, causal, x_f16) in [(false, false, false), (true, true, false), (true, false, true)] {
                let spec = Spec::new()
                    .u32("REGS", 4)
                    .u32("BR", if x_f16 { 64 } else { 16 })
                    .u32("BC", if x_f16 { 64 } else { 16 })
                    .u32("BQ", 16)
                    .u32("OUTER", 64)
                    .u32("HD", if x_f16 { 32 } else { 64 })
                    .flags(&["VEC4", "OUT_BNHD", "NEED_DK", "NEED_DV"], true)
                    .flags(&["DOUBLE_BUF", "X_F16"], x_f16)
                    .bool("CAUSAL", causal)
                    .f16(x_f16)
                    .subgroups(sg);
                let wgsl = gen_fn(&spec);
                crate::kernels::assert_no_const_nonfinite(
                    &wgsl,
                    &format!("{} (sg={sg}, causal={causal}, f16={x_f16})", def.name),
                );
                if matches!(def.name, "flash_attn_fwd_scalar" | "flash_attn_fwd_gen" | "flash_attn_fwd_coop")
                {
                    let main_body = wgsl.split("fn main(").nth(1).expect("main entry");
                    assert!(
                        !main_body.contains("neg_inf_f()"),
                        "{} inference shader should not materialize -Inf",
                        def.name
                    );
                }
            }
            // Empty/default `Spec::new()` must stay total (valid WGSL even when `!NEED_DK && !NEED_DV`).
            let empty_wgsl = gen_fn(&Spec::new());
            assert!(empty_wgsl.contains("fn main("), "{} default Spec missing main", def.name);
            if def.name == "flash_attn_bwd_dkv_coop" {
                assert!(
                    !empty_wgsl.contains("p_0 ="),
                    "flash_attn_bwd_dkv_coop(&Spec::new()) must not reference undeclared p_0"
                );
            }
        }
    }
}
