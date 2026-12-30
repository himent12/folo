//! Fused FlashAttention-2 forward and backward GPU kernels with online `F32` softmax.
//!
//! - [`fwd_coop`] / [`bwd_coop`]: Tensor-Core (`coop_mat16x16<f16> -> f32`) fast path when
//!   `ctx.tensor_cores() && dtype == F16 && hd ∈ {16, 32, ..., 128}` (`hd % 16 == 0`). A subgroup owns 16 rows of
//!   one side and streams tiles of the other through one shared-memory buffer ([`coop_wgsl`]), in `vec4`s, with
//!   `F32` accumulators, `P` scaled by `32768.0` in the forward and by `16384 / max` per subgroup in the backward,
//!   so `GradScaler(65536.0)` and peaked softmaxes neither overflow nor underflow `F16` at any `N`.
//! - [`scalar_sg`]: `F32`/`F16` tiles for devices with 32-wide subgroups, `hd % 4 == 0 && hd <= 128`.
//! - [`fwd_scalar`] / [`bwd_scalar`]: the same tiles without subgroups (at most 16 KiB of shared memory for
//!   `hd <= 64`; DX12, Metal, WebGPU, `wasm32`), plus a general streaming fallback for non-4-aligned or `hd > 128`
//!   (`<= 1024`) head dims.
//!
//! Every tiled path skips key tiles that a key mask hides completely where it has subgroups to agree on that, and
//! none materialises `[B, H, N_q, N_kv]`.

mod bwd;
mod bwd_coop;
mod bwd_scalar;
mod coop_wgsl;
mod fwd_coop;
mod fwd_scalar;
mod scalar_sg;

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

/// Stage saved row statistics for the backward pass.
pub(super) fn emit_load_ls_ds(count: u32, has_key_mask: bool) -> String {
    let load = if has_key_mask {
        "let ld_v = LD[bh * n_q + gq]; lv = ld_v.x; dv_s = ld_v.y;"
    } else {
        "lv = LSE[bh * n_q + gq]; dv_s = D[bh * n_q + gq];"
    };
    format!(
        "    if (tid < {count}u) {{\n\
         \x20     let gq = q0 + tid; var lv = neg_inf_f(); var dv_s = 0.0;\n\
         \x20     if (gq < n_q) {{ {load} }}\n\
         \x20     Ls[tid] = lv; Ds[tid] = dv_s;\n    }}\n"
    )
}

/// Emit the bounded component loop used by the general attention kernels.
pub(super) fn emit_gen_u_loop(s: &mut String, ind: &str, max_u: u32, body: &str) {
    let _ = writeln!(s, "{ind}for (var u = 0u; u < {max_u}u; u += 1u) {{ let d = tid + u * 64u; {body} }}");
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

/// Loads a scalar kernel issues before it stores their values; more of them only cost registers.
const LOADS_IN_FLIGHT: u32 = 4;

/// Tile of streamed rows that a scalar kernel stages in shared memory.
#[derive(Clone, Copy)]
pub(super) struct ScalarTile<'a> {
    /// `(shared vec4s, workgroup threads, vec4s per row)`.
    pub size: (u32, u32, u32),
    /// First global row of the tile, and the row count that bounds it.
    pub rows: (&'a str, &'a str),
    /// Whether tile row `c` (global row `g`) counts; other rows stage as zeros. Empty when all do.
    pub visible: &'a str,
}

/// Emit loads of a tile into shared memory + optional `before_barrier` snippet + `workgroupBarrier()`.
///
/// Each `(array, source)` pair stages `source`, a WGSL expression over the global row `g` and `vec4` column `d`.
/// Every invocation issues [`LOADS_IN_FLIGHT`] loads before it stores any of them, so that it waits for memory
/// less often. For the same reason `visible` is tested on the loaded value, not in front of the load.
pub(super) fn emit_scalar_tile_load(
    s: &mut String,
    tile: ScalarTile<'_>,
    arrays: &[(&str, &str)],
    before_barrier: &str,
) {
    let ((tile_len, threads, sh_d), (base, limit)) = (tile.size, tile.rows);
    let loads = tile_len.div_ceil(threads);
    // Only the first threads take part in the last load of a tile that does not fill the workgroup.
    let partial = |u: u32| (u + 1) * threads > tile_len;
    let masked = !tile.visible.is_empty();
    let batch = (LOADS_IN_FLIGHT / arrays.len() as u32).max(1);
    let _ = writeln!(s, "    {{");
    for first in (0..loads).step_by(batch as usize) {
        let units = first..(first + batch).min(loads);
        for u in units.clone() {
            for a in 0..arrays.len() {
                let _ = write!(s, "      var x{a}_{u}: XV;");
            }
            let _ = writeln!(
                s,
                "{}\n\
                 \x20     {{ let idx = tid + {}u; let c = idx / {sh_d}u; let d = idx - c * {sh_d}u; let g = {base} + c;",
                if masked { format!(" var on_{u} = false;") } else { String::new() },
                u * threads
            );
            let mut load: String =
                arrays.iter().enumerate().map(|(a, (_, src))| format!(" x{a}_{u} = {src};")).collect();
            if masked {
                let _ = write!(load, " on_{u} = {};", tile.visible);
            }
            let inside = if partial(u) { format!("idx < {tile_len}u && ") } else { String::new() };
            let _ = writeln!(s, "        if ({inside}g < {limit} && d < d4) {{{load} }} }}");
        }
        for u in units {
            for (a, (dst, _)) in arrays.iter().enumerate() {
                // `x` starts as zeros, which is what rows past the end stage.
                let value =
                    if masked { format!("select(XV(), x{a}_{u}, on_{u})") } else { format!("x{a}_{u}") };
                let first = u * threads;
                let inside =
                    if partial(u) { format!("if (tid < {}u) ", tile_len - first) } else { String::new() };
                let _ = writeln!(s, "      {inside}{{ {dst}[tid + {first}u] = {value}; }}");
            }
        }
    }
    let _ = writeln!(s, "    }}\n{before_barrier}    workgroupBarrier();");
}

/// Emit portable `sh_dot` accumulation loop over `bc` rows for 4-thread-per-row scalar FlashAttention kernels.
pub(super) fn emit_scalar_sh_dot(s: &mut String, bc: u32, sh_d: u32, regs: u32, reg_pfx: &str, arr: &str) {
    let _ = writeln!(
        s,
        "    for (var c = 0u; c < {bc}u; c += 1u) {{\n      var acc = 0.0; let kb = c * {sh_d}u + tp;"
    );
    for u in 0..regs {
        let _ = writeln!(s, "      acc += dot({reg_pfx}_{u}, XVL({arr}[kb + {}u]));", u * TP);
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

/// The tiled scalar kernels.
#[derive(Clone, Copy, PartialEq)]
enum ScalarKernel {
    Fwd,
    Dq,
    Dkv,
}

/// Tile of a scalar kernel, as `(spec, rows per workgroup)`.
///
/// `RR` rows of a thread share every read of shared memory, which is what limits these kernels, but they divide the
/// number of threads and multiply the registers of each.
fn scalar_tile_spec(ctx: &GpuContext, cfg: FlashAttnConfig, kernel: ScalarKernel) -> (Spec, u32) {
    let regs = pick_regs(cfg.head_dim);
    let sg = super::use_subgroups(ctx);
    let n_outer = if kernel == ScalarKernel::Dkv { cfg.n_kv } else { cfg.n_q };
    let (rr, br, bc) = match kernel {
        ScalarKernel::Fwd if !sg => (1, if n_outer > 128 { 32 } else { 16 }, 16),
        _ if !sg => (1, 16, 16),
        ScalarKernel::Fwd => (2, 32, if regs <= 4 { 32 } else { 16 }),
        ScalarKernel::Dq => (if regs <= 4 { 2 } else { 1 }, 32, if regs <= 4 { 32 } else { 16 }),
        ScalarKernel::Dkv => {
            // Four registers of state per thread and column, and too few threads on a small job.
            let one = regs > 4 || cfg.b * cfg.heads * n_outer < 32768;
            (if one { 1 } else { 2 }, 32, bwd_scalar::pick_dkv_tile(ctx, cfg))
        }
    };
    let spec = Spec::new().u32("REGS", regs).u32("BR", br).u32("BC", bc);
    let spec = if sg { spec.u32("RR", rr) } else { spec };
    (flash_base_spec(spec, cfg, true).subgroups(sg), br)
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
/// `qnan_f` also takes a bit from `heads` in `pu(0)` (`>= 1` in every dispatch), because NVIDIA's Vulkan
/// compiler folds arithmetic on a NaN it knows at compile time to a finite value.
///
/// Only a row without a visible key has an LSE of `-Inf`; every other value, however low, belongs to a live row.
///
/// `logit(s, scale)` scales a finished dot product. Every kernel must do that in the same order, or a large
/// `S - LSE` of the backward pass keeps the difference in rounding; and the bit it takes from `heads` stops the
/// compiler from contracting `s * scale - m` into one `FMA`, which does not cancel for equal logits.
pub(super) const WGSL_FLASH_HELPERS: &str = "\
fn isnan1(v: f32) -> bool { return (bitcast<u32>(v) & 0x7fffffffu) > 0x7f800000u; }\n\
fn neg_inf_f() -> f32 { let bits = 0xff800000u; return bitcast<f32>(bits); }\n\
fn qnan_f() -> f32 { let bits = 0x7fc00000u | min(pu(0u), 1u); return bitcast<f32>(bits); }\n\
fn max_nan(a: f32, b: f32) -> f32 { if (isnan1(a) || isnan1(b)) { return qnan_f(); } return max(a, b); }\n\
fn lse_valid(l: f32) -> bool { return bitcast<u32>(l) != 0xff800000u; }\n\
fn logit(s: f32, scale: f32) -> f32 { return bitcast<f32>(bitcast<u32>(s * scale) | select(0u, 1u, pu(0u) == 0u)); }\n\
fn key_valid(m: f32) -> bool { let b = bitcast<u32>(m); return !isnan1(m) && ((b & 0x80000000u) == 0u || (b & 0x7fffffffu) == 0u); }\n";

/// `bits_below(n)`: the lowest `n` bits set. `sat_sub(a, b)`: `a - b`, or zero.
pub(super) const WGSL_BIT_HELPERS: &str = "\
fn bits_below(n: u32) -> u32 { return select((1u << (n & 31u)) - 1u, 0xffffffffu, n >= 32u); }\n\
fn sat_sub(a: u32, b: u32) -> u32 { return select(0u, a - b, a > b); }";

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
    let rows_ok = || matches!(spec.get("RR"), Some(SpecVal::U32(1 | 2)));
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
                && if spec.is_subgroups() {
                    rows_ok() && (spec.get_u32("BC", 16) == 16 || spec.get_u32("REGS", 4) <= 4)
                } else {
                    spec.get("RR").is_none() && spec.get_u32("BC", 16) == 16
                }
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
        "flash_attn_bwd_d" | "flash_attn_bwd_d_ld" | "flash_attn_bwd_d_copy" | "flash_attn_bwd_d_ld_copy" => {
            matches!(spec.get("GRP"), Some(SpecVal::U32(8 | 16 | 32 | 256)))
                && req_bools(&["VEC4", "OUT_BNHD"])
                && f16_ok()
                && !spec.is_coop()
                && !(spec.is_subgroups() && spec.get_u32("GRP", 16) > 32)
        }
        "flash_attn_bwd_dq_coop" => {
            hd_ok()
                && outer_ok("OUTER")
                && spec.get("DOUBLE_BUF").is_none() // Warm-up keys of older versions.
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
                && if spec.is_subgroups() {
                    // `dK`/`dV` picks its tile by shared memory, `dQ` by registers.
                    let dkv = name == "flash_attn_bwd_dkv_scalar";
                    rows_ok() && (dkv || spec.get_u32("BC", 16) == 16 || spec.get_u32("REGS", 4) <= 4)
                } else {
                    spec.get("RR").is_none() && spec.get_u32("BR", 16) == 16 && spec.get_u32("BC", 16) == 16
                }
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
    if fwd_coop::can_use_coop(ctx, cfg) {
        fwd_coop::dispatch_fwd_coop(ctx, args, cfg)
    } else if cfg.head_dim <= TILED_MAX_HD && cfg.head_dim.is_multiple_of(4) {
        fwd_scalar::dispatch_fwd_scalar(ctx, args, cfg)
    } else {
        fwd_scalar::dispatch_fwd_gen(ctx, args, cfg)
    }
}

#[cfg(test)]
mod tests;
