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

pub use bwd::{flash_attn_backward, flash_attn_backward_masked};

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

/// Optional per-window binary key-padding mask (`[num_win, n_kv]` `F32`, broadcast across batch and
/// heads via `win_idx = (bh / heads) % num_win`).
///
/// Entries `>= 0.0` (conventionally `0.0`) mark valid keys; entries `< 0.0` (conventionally `-1e9`
/// or `-inf`) or `NaN` mask the key out completely (`P[:, k] = 0`, `dK[k] = 0`, `dV[k] = 0`, zero
/// leakage even from non-finite masked `K`/`V` rows).
#[derive(Clone, Copy)]
pub struct KeyMask<'a> {
    /// Storage buffer holding `num_win * n_kv` `f32` mask values.
    pub buf: &'a wgpu::Buffer,
    /// Number of distinct windows (`num_win >= 1` when `cfg.b > 0`, must divide `cfg.b`).
    pub num_win: usize,
}

/// Forward input, output, optional LSE, and optional key-padding mask bindings.
#[derive(Clone, Copy)]
pub(super) struct FwdArgs<'a> {
    pub q: &'a wgpu::Buffer,
    pub k: &'a wgpu::Buffer,
    pub v: &'a wgpu::Buffer,
    pub o: &'a wgpu::Buffer,
    pub lse: Option<&'a wgpu::Buffer>,
    pub key_mask: Option<KeyMask<'a>>,
}

/// Backward read bindings in shader order.
///
/// Unmasked: `[Q, K, V, DO, LSE, D]`; key-masked: `[Q, K, V, DO, LD, KEY_MASK]` (`<= 8` total slots).
pub(super) type BwdIn<'a> = [&'a wgpu::Buffer; 6];

/// Describe the read-only bindings used by the backward attention kernels.
pub(super) fn bwd_reads(ty: &'static str, has_key_mask: bool) -> [(&'static str, &'static str); 6] {
    if has_key_mask {
        [("Q", ty), ("K", ty), ("V", ty), ("DO", ty), ("LD", "vec2<f32>"), ("KEY_MASK", "f32")]
    } else {
        [("Q", ty), ("K", ty), ("V", ty), ("DO", ty), ("LSE", "f32"), ("D", "f32")]
    }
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
pub(super) fn emit_load_ls_ds(count: u32, has_key_mask: bool) -> String {
    let load = if has_key_mask {
        "let ld_v = LD[bh * n_q + gq]; lv = ld_v.x; dv_s = ld_v.y;"
    } else {
        "lv = LSE[bh * n_q + gq]; dv_s = D[bh * n_q + gq];"
    };
    format!(
        "    if (tid < {count}u) {{\n\
         \x20     let gq = q0 + tid; var lv = -1e38; var dv_s = 0.0;\n\
         \x20     if (gq < n_q) {{ {load} }}\n\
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
    has_key_mask: bool,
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
    let mask_setup =
        if has_key_mask { "  let num_win = pu(5u); let mask_base = (bi % num_win) * n_kv;\n" } else { "" };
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
         {mask_setup}\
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
    has_key_mask: bool,
    tile0: &str,
    row_var: &str,
    extra: &str,
) {
    let mask_setup =
        if has_key_mask { "\n  let num_win = pu(6u); let mask_base = (bi % num_win) * n_kv;" } else { "" };
    let _ = writeln!(
        s,
        "@compute @workgroup_size({threads})\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) tid: u32) {{\n\
         \x20 let heads = pu(0u); let n_q = pu(1u); let n_kv = pu(2u); let d4 = pu(3u);\n\
         \x20 let past = pu(4u); let scale = pf(5u);\n\
         \x20 let {tile0} = wid.x * {br}u; let bh = wid.y; let bi = bh / heads; let hi = bh - bi * heads;{mask_setup}\n\
         \x20 let r = tid / {TP}u; let tp = tid - r * {TP}u; let {row_var} = {tile0} + r;\n\
         \x20 let q_base = bh * n_q * d4; let kv_base = bh * n_kv * d4;{extra}"
    );
}

/// Emit common 64-thread general streaming FlashAttention header (prelude, bindings, workgroup scratch, `main`).
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_gen_main_hdr(
    s: &mut String,
    x_f16: bool,
    has_key_mask: bool,
    reads: &[(&str, &str)],
    rws: &[(&str, &str)],
    sh_decl: &str,
    row_var: &str,
    extra: &str,
) {
    s.push_str(&scalar_x_prelude(x_f16));
    s.push_str(WGSL_FLASH_HELPERS);
    s.push_str(&emit_binds(reads, rws));
    let mask_setup =
        if has_key_mask { "  let num_win = pu(6u); let mask_base = (bi % num_win) * n_kv;\n" } else { "" };
    let _ = writeln!(
        s,
        "{sh_decl}\n\
         @compute @workgroup_size(64)\n\
         fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) tid: u32) {{\n\
         \x20 let heads = pu(0u); let n_q = pu(1u); let n_kv = pu(2u); let hd = pu(3u);\n\
         \x20 let past = pu(4u); let scale = pf(5u);\n\
         \x20 let {row_var} = wid.x; let bh = wid.y; let bi = bh / heads; let hi = bh - bi * heads;\n\
         {mask_setup}\
         {extra}"
    );
}

/// Emit a tiled `vec4<f32>` shared-memory loader loop + optional pre-barrier snippet + `workgroupBarrier()`.
pub(super) fn emit_scalar_tile_load(
    s: &mut String,
    (tile_len, threads, sh_d): (u32, u32, u32),
    (base_tile, lim, g_var, extra_cond): (&str, &str, &str, &str),
    (load_stmts, zero_stmts, extra_before_barrier): (&str, &str, &str),
) {
    let _ = writeln!(
        s,
        "    for (var idx = tid; idx < {tile_len}u; idx += {threads}u) {{\n\
         \x20     let c = idx / {sh_d}u; let d = idx - c * {sh_d}u; let {g_var} = {base_tile} + c;\n\
         \x20     if ({g_var} < {lim} && d < d4{extra_cond}) {{ {load_stmts} }}\n\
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
#[allow(clippy::too_many_arguments)]
pub(super) fn dispatch_flash(
    ctx: &GpuContext,
    def: &'static KernelDef,
    spec: Spec,
    bufs: &[&wgpu::Buffer],
    cfg: FlashAttnConfig,
    d_stride: Option<usize>,
    num_win: Option<usize>,
    grid_x: usize,
) -> Result<()> {
    let kern = ctx.kernel(def, spec)?;
    let mut p = Params::new().uz(cfg.heads)?.uz(cfg.n_q)?.uz(cfg.n_kv)?;
    if let Some(ds) = d_stride {
        p = p.uz(ds)?;
    }
    p = p.uz(cfg.past_len)?.f(cfg.scale);
    if let Some(nw) = num_win {
        p = p.uz(nw)?;
    }
    let grid = check_grid_2d(ctx, grid_x, cfg.b * cfg.heads, def.name)?;
    ctx.dispatch(&kern, bufs, &p, grid)
}

/// Choose the kernel variant according to whether the caller saves LSE and/or supplies a key mask.
///
/// `defs` order: `[unmasked, unmasked_lse, masked, masked_lse]`.
#[allow(clippy::too_many_arguments)]
pub(super) fn dispatch_flash_fwd(
    ctx: &GpuContext,
    defs: [&'static KernelDef; 4],
    spec: Spec,
    args: FwdArgs<'_>,
    cfg: FlashAttnConfig,
    d_stride: Option<usize>,
    grid_x: usize,
) -> Result<()> {
    match (args.key_mask, args.lse) {
        (None, None) => {
            dispatch_flash(ctx, defs[0], spec, &[args.q, args.k, args.v, args.o], cfg, d_stride, None, grid_x)
        }
        (None, Some(l)) => dispatch_flash(
            ctx,
            defs[1],
            spec,
            &[args.q, args.k, args.v, args.o, l],
            cfg,
            d_stride,
            None,
            grid_x,
        ),
        (Some(km), None) => dispatch_flash(
            ctx,
            defs[2],
            spec,
            &[args.q, args.k, args.v, km.buf, args.o],
            cfg,
            d_stride,
            Some(km.num_win),
            grid_x,
        ),
        (Some(km), Some(l)) => dispatch_flash(
            ctx,
            defs[3],
            spec,
            &[args.q, args.k, args.v, km.buf, args.o, l],
            cfg,
            d_stride,
            Some(km.num_win),
            grid_x,
        ),
    }
}

/// Bind inputs and requested gradient outputs in the order expected by the backward kernel.
#[allow(clippy::too_many_arguments)]
pub(super) fn dispatch_flash_bwd(
    ctx: &GpuContext,
    def: &'static KernelDef,
    spec: Spec,
    [q, k, v, grad_o, b4, b5]: BwdIn<'_>,
    outs: &[&wgpu::Buffer],
    cfg: FlashAttnConfig,
    d_stride: Option<usize>,
    num_win: Option<usize>,
    grid_x: usize,
) -> Result<()> {
    let d = ctx.dummy();
    let mut all = [q, k, v, grad_o, b4, b5, d, d];
    all[6..6 + outs.len()].copy_from_slice(outs);
    let spec = if num_win.is_some() { spec.bool("HAS_KEY_MASK", true) } else { spec };
    dispatch_flash(ctx, def, spec, &all[..6 + outs.len()], cfg, d_stride, num_win, grid_x)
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
fn lse_valid(l: f32) -> bool { return isnan1(l) || !(l <= -1e37); }\n\
fn key_valid(m: f32) -> bool { let b = bitcast<u32>(m); return !isnan1(m) && ((b & 0x80000000u) == 0u || (b & 0x7fffffffu) == 0u); }\n";

/// All fixed kernel definitions in this module, registered in `kernels::all_defs`.
pub(super) static DEFS: &[super::KernelGroup] =
    &[fwd_coop::FLASH_FWD_COOP_DEFS, fwd_scalar::DEFS, bwd::BWD_D_DEFS, bwd_coop::DEFS, bwd_scalar::DEFS];

/// Precompile spec bounds for all FlashAttention kernels (called by `kernels::bounds::precompilable`).
pub(crate) fn flash_attn_fits(name: &str, spec: &Spec) -> bool {
    use crate::pipeline::SpecVal;
    let req_bools = |ks: &[&str]| ks.iter().all(|k| matches!(spec.get(k), Some(SpecVal::Bool(_))));
    let opt_bools = |ks: &[&str]| ks.iter().all(|k| matches!(spec.get(k), None | Some(SpecVal::Bool(_))));
    let hd_ok =
        || matches!(spec.get("HD"), Some(SpecVal::U32(h)) if (16..=128).contains(&h) && h.is_multiple_of(16));
    let outer_ok = |k: &str| matches!(spec.get(k), Some(SpecVal::U32(16 | 32 | 64)));
    let regs_ok = || matches!(spec.get("REGS"), Some(SpecVal::U32(1 | 2 | 3 | 4 | 6 | 8)));
    let blk_ok = |k: &str| matches!(spec.get(k), Some(SpecVal::U32(16 | 32)));
    let f16_ok = || req_bools(&["X_F16"]) && spec.is_f16() == spec.get_bool("X_F16");
    let coop_flags = || spec.is_f16() && spec.is_coop() && spec.is_subgroups();
    let base_flags = || req_bools(&["CAUSAL", "OUT_BNHD"]);
    let dkv_flags =
        || req_bools(&["NEED_DK", "NEED_DV"]) && (spec.get_bool("NEED_DK") || spec.get_bool("NEED_DV"));
    match name {
        "flash_attn_fwd_coop"
        | "flash_attn_fwd_coop_lse"
        | "flash_attn_fwd_coop_mask"
        | "flash_attn_fwd_coop_mask_lse" => {
            hd_ok()
                && outer_ok("BR")
                && matches!(spec.get("BC"), Some(SpecVal::U32(32 | 64)))
                && (spec.get_u32("BC", 32) == 32 || spec.get_u32("HD", 64) <= 32)
                && coop_flags()
                && base_flags()
        }
        "flash_attn_fwd_scalar"
        | "flash_attn_fwd_scalar_lse"
        | "flash_attn_fwd_scalar_mask"
        | "flash_attn_fwd_scalar_mask_lse" => {
            regs_ok()
                && blk_ok("BR")
                && blk_ok("BC")
                && (spec.get_u32("BC", 16) == 16 || (spec.is_subgroups() && spec.get_u32("REGS", 4) <= 4))
                && !spec.is_coop()
                && f16_ok()
                && base_flags()
        }
        "flash_attn_fwd_gen"
        | "flash_attn_fwd_gen_lse"
        | "flash_attn_fwd_gen_mask"
        | "flash_attn_fwd_gen_mask_lse" => {
            !spec.is_coop() && !spec.is_subgroups() && f16_ok() && base_flags()
        }
        "flash_attn_bwd_d" | "flash_attn_bwd_d_ld" => {
            matches!(spec.get("GRP"), Some(SpecVal::U32(8 | 16 | 32 | 256)))
                && req_bools(&["VEC4", "OUT_BNHD"])
                && f16_ok()
                && !spec.is_coop()
                && !(spec.is_subgroups() && spec.get_u32("GRP", 16) > 32)
        }
        "flash_attn_bwd_dq_coop" => {
            hd_ok()
                && outer_ok("OUTER")
                && req_bools(&["DOUBLE_BUF"])
                && (!spec.get_bool("DOUBLE_BUF")
                    || bwd_coop::dq_double_buf_supported(spec.get_u32("HD", 64), spec.get_u32("OUTER", 16)))
                && opt_bools(&["HAS_KEY_MASK"])
                && coop_flags()
                && base_flags()
        }
        "flash_attn_bwd_dkv_coop" => {
            hd_ok()
                && outer_ok("OUTER")
                && dkv_flags()
                && opt_bools(&["HAS_KEY_MASK"])
                && coop_flags()
                && base_flags()
        }
        "flash_attn_bwd_dq_scalar" | "flash_attn_bwd_dkv_scalar" => {
            regs_ok()
                && blk_ok("BR")
                && blk_ok("BC")
                && (spec.is_subgroups() || (spec.get_u32("BR", 16) == 16 && spec.get_u32("BC", 16) == 16))
                && (spec.get_u32("BC", 16) == 16 || spec.get_u32("REGS", 4) <= 4)
                && (name == "flash_attn_bwd_dq_scalar" || dkv_flags())
                && opt_bools(&["HAS_KEY_MASK"])
                && !spec.is_coop()
                && f16_ok()
                && base_flags()
        }
        "flash_attn_bwd_dq_gen" | "flash_attn_bwd_dkv_gen" => {
            (name == "flash_attn_bwd_dq_gen" || dkv_flags())
                && opt_bools(&["HAS_KEY_MASK"])
                && !spec.is_coop()
                && !spec.is_subgroups()
                && f16_ok()
                && base_flags()
        }
        _ => false,
    }
}

pub(super) fn scalar_x_prelude(f16: bool) -> String {
    scalar_io("XE", "XL", Some("XOUT"), f16)
}

/// Emit vector load and store conversions for attention inputs.
pub(super) fn vec4_x_prelude(f16: bool) -> String {
    typed_io("XV", "XVL", Some("XVOUT"), f16, true)
}

pub(super) fn check_grid_2d(ctx: &GpuContext, gx: usize, gy: usize, op: &str) -> Result<[u32; 3]> {
    let lim = ctx.caps().max_workgroups_per_dim as usize;
    limit_error_if!(gx > lim || gy > lim, format!("{op}: grid ({gx}, {gy}) exceeds workgroup limit {lim}"));
    Ok([gx as u32, gy as u32, 1])
}

pub(super) fn validate_common(
    ctx: &GpuContext,
    mut cfg: FlashAttnConfig,
    op: &'static str,
) -> Result<(FlashAttnConfig, usize, usize)> {
    check_dtype(ctx, cfg.dtype, op)?;
    limit_error_if!(
        cfg.head_dim == 0 || cfg.head_dim > GEN_MAX_HD,
        format!("{op}: head_dim {} outside supported 1..={GEN_MAX_HD}", cfg.head_dim)
    );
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

pub(super) fn validate_key_mask(
    key_mask: Option<KeyMask<'_>>,
    cfg: FlashAttnConfig,
    op: &'static str,
) -> Result<()> {
    let Some(km) = key_mask else { return Ok(()) };
    if km.num_win == 0 {
        shape_error_if!(cfg.b > 0, format!("{op}: key_mask num_win must be positive when b > 0"));
        return Ok(());
    }
    shape_error_if!(
        !cfg.b.is_multiple_of(km.num_win),
        format!("{op}: batch {} is not divisible by key_mask num_win {}", cfg.b, km.num_win)
    );
    let mask_elems = prod(&[km.num_win, cfg.n_kv])?;
    check_u32_span(mask_elems, op)?;
    check_storage_buf(km.buf, mask_elems, DType::F32, op)
}

pub(super) fn check_no_rw_alias(
    reads: &[&wgpu::Buffer],
    writes: &[&wgpu::Buffer],
    op: &'static str,
) -> Result<()> {
    for (i, w) in writes.iter().enumerate() {
        if writes[i + 1..].contains(w) {
            return Err(GpuError::Shape(format!("{op}: writable output buffers must not alias each other")));
        }
        if reads.contains(w) {
            return Err(GpuError::Shape(format!("{op}: output buffer must not alias an input buffer")));
        }
    }
    Ok(())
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
    flash_attn_forward_masked(ctx, q, k, v, o, lse, None, cfg)
}

/// [`flash_attn_forward`] with an optional broadcast per-window binary key-padding mask ([`KeyMask`]).
#[allow(clippy::too_many_arguments)]
pub fn flash_attn_forward_masked(
    ctx: &GpuContext,
    q: &wgpu::Buffer,
    k: &wgpu::Buffer,
    v: &wgpu::Buffer,
    o: &wgpu::Buffer,
    lse: Option<&wgpu::Buffer>,
    key_mask: Option<KeyMask<'_>>,
    cfg: FlashAttnConfig,
) -> Result<()> {
    let op = "flash_attn_fwd";
    let slots = 4 + u32::from(lse.is_some()) + u32::from(key_mask.is_some());
    check_storage_slots(ctx, slots, op)?;
    let (cfg, q_elems, kv_elems) = validate_common(ctx, cfg, op)?;
    validate_key_mask(key_mask, cfg, op)?;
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
    let reads_arr: [&wgpu::Buffer; 4];
    let reads: &[&wgpu::Buffer] = if let Some(km) = key_mask {
        reads_arr = [q, k, v, km.buf];
        &reads_arr
    } else {
        reads_arr = [q, k, v, q];
        &reads_arr[..3]
    };
    let writes_arr: [&wgpu::Buffer; 2];
    let writes: &[&wgpu::Buffer] = if let Some(l) = lse {
        writes_arr = [o, l];
        &writes_arr
    } else {
        writes_arr = [o, o];
        &writes_arr[..1]
    };
    check_no_rw_alias(reads, writes, op)?;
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
    let args = FwdArgs { q, k, v, o, lse, key_mask };
    if fwd_coop::can_use_coop(ctx, cfg, key_mask.is_some()) {
        fwd_coop::dispatch_fwd_coop(ctx, args, cfg)
    } else if cfg.head_dim <= TILED_MAX_HD && cfg.head_dim.is_multiple_of(4) {
        fwd_scalar::dispatch_fwd_scalar(ctx, args, cfg)
    } else {
        fwd_scalar::dispatch_fwd_gen(ctx, args, cfg)
    }
}

#[cfg(test)]
mod tests;
