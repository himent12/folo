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

use super::layer_norm::{check_storage_buf, check_u32_span};
use super::{check_storage_slots, prod, scalar_io, strided};
use crate::DType;
use crate::context::GpuContext;
use crate::error::{GpuError, Result};
use crate::kernels::gemm::check_dtype;
use crate::pipeline::{KernelDef, Spec};
use std::fmt::Write as _;

fn clamp_hd(spec: &Spec) -> u32 {
    let hd = spec.get_u32("HD", 64);
    if (16..=128).contains(&hd) && hd.is_multiple_of(16) { hd } else { 64 }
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

pub(super) fn vec4_x_prelude(f16: bool) -> &'static str {
    if f16 {
        "alias XV = vec4<f16>;\nfn XVL(x: XV) -> vec4<f32> { return vec4<f32>(x); }\n\
         fn XVOUT(v: vec4<f32>) -> XV {\n\
           let b = bitcast<vec4<u32>>(v); let a = b & vec4<u32>(0x7fffffffu);\n\
           let inf = bitcast<vec4<f32>>((b & vec4<u32>(0x80000000u)) | vec4<u32>(0x7f800000u));\n\
           let fin = clamp(v, vec4<f32>(-65504.0), vec4<f32>(65504.0));\n\
           return vec4<f16>(select(select(fin, inf, a >= vec4<u32>(0x477ff000u)), v, a > vec4<u32>(0x7f800000u)));\n\
         }\n"
    } else {
        "alias XV = vec4<f32>;\nfn XVL(x: XV) -> vec4<f32> { return x; }\nfn XVOUT(v: vec4<f32>) -> XV { return v; }\n"
    }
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
    check_storage_buf(q, q_elems, cfg.dtype, op)?;
    check_storage_buf(k, kv_elems, cfg.dtype, op)?;
    check_storage_buf(v, kv_elems, cfg.dtype, op)?;
    check_storage_buf(o, q_elems, cfg.dtype, op)?;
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
    if fwd_coop::can_use_coop(ctx, cfg) {
        fwd_coop::dispatch_fwd_coop(ctx, q, k, v, o, lse, cfg)
    } else if cfg.head_dim <= TILED_MAX_HD && cfg.head_dim.is_multiple_of(4) {
        fwd_scalar::dispatch_fwd_scalar(ctx, q, k, v, o, lse, cfg)
    } else {
        fwd_scalar::dispatch_fwd_gen(ctx, q, k, v, o, lse, cfg)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::{read_pod, sg_guard};

    #[test]
    fn portable_no_subgroup_scalar_matches_subgroup_path() {
        let Some(ctx) = crate::tests::ctx() else { return };
        // Cover separate_kv (hd=48, REGS=3), shared KVs (hd=96, REGS=6), and BR=32 (n=136 > 128, hd=64).
        for &(n, hd, causal, out_bnhd) in
            &[(36usize, 48usize, false, true), (25, 96, true, false), (136, 64, true, true)]
        {
            let (b, heads) = (1usize, 2usize);
            let q_elems = b * heads * n * hd;
            let lse_elems = b * heads * n;
            let mk = |seed: u32| -> Vec<f32> {
                let mut x = seed;
                (0..q_elems)
                    .map(|_| {
                        x = x.wrapping_mul(1664525).wrapping_add(1013904223);
                        ((x >> 9) as f32 / (1u32 << 23) as f32) * 1.4 - 0.7
                    })
                    .collect()
            };
            let q_buf = ctx.upload(bytemuck::cast_slice(&mk(1))).unwrap();
            let k_buf = ctx.upload(bytemuck::cast_slice(&mk(2))).unwrap();
            let v_buf = ctx.upload(bytemuck::cast_slice(&mk(3))).unwrap();
            let go_buf = ctx.upload(bytemuck::cast_slice(&mk(4))).unwrap();
            let cfg = FlashAttnConfig {
                b,
                heads,
                n_q: n,
                n_kv: n,
                head_dim: hd,
                scale: (hd as f32).powf(-0.5),
                causal,
                past_len: 0,
                out_bnhd,
                dtype: DType::F32,
            };
            let run = || {
                let o = ctx.alloc(DType::F32.bytes(q_elems)).unwrap();
                let lse = ctx.alloc(DType::F32.bytes(lse_elems)).unwrap();
                let dq = ctx.alloc(DType::F32.bytes(q_elems)).unwrap();
                let dk = ctx.alloc(DType::F32.bytes(q_elems)).unwrap();
                let dv = ctx.alloc(DType::F32.bytes(q_elems)).unwrap();
                flash_attn_forward(
                    &ctx,
                    q_buf.raw(),
                    k_buf.raw(),
                    v_buf.raw(),
                    o.raw(),
                    Some(lse.raw()),
                    cfg,
                )
                .unwrap();
                flash_attn_backward(
                    &ctx,
                    q_buf.raw(),
                    k_buf.raw(),
                    v_buf.raw(),
                    o.raw(),
                    go_buf.raw(),
                    lse.raw(),
                    FlashAttnGradOut { dq: Some(dq.raw()), dk: Some(dk.raw()), dv: Some(dv.raw()) },
                    cfg,
                )
                .unwrap();
                (
                    read_pod::<f32>(&ctx, o.raw(), q_elems),
                    read_pod::<f32>(&ctx, dq.raw(), q_elems),
                    read_pod::<f32>(&ctx, dk.raw(), q_elems),
                    read_pod::<f32>(&ctx, dv.raw(), q_elems),
                )
            };
            let (o_sg, dq_sg, dk_sg, dv_sg) = run();
            let (o_p, dq_p, dk_p, dv_p) = {
                let _g = sg_guard(true);
                run()
            };
            for (tag, a, b_v) in
                [("O", o_sg, o_p), ("dQ", dq_sg, dq_p), ("dK", dk_sg, dk_p), ("dV", dv_sg, dv_p)]
            {
                let max_diff = a.iter().zip(&b_v).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
                assert!(max_diff < 1e-5, "{tag} (n={n} hd={hd} causal={causal}): !SG vs SG diff {max_diff}");
            }
        }
    }

    #[test]
    fn zero_dim_fills_poisoned_buffers_and_past_len_normalizes() {
        let Some(ctx) = crate::tests::ctx() else { return };
        let nan = 0x7fc0_0000u32;
        let (b, heads, hd) = (1usize, 2usize, 16usize);
        let elems = b * heads * 4 * hd;
        let lse_elems = b * heads * 4;
        let dummy = ctx.alloc(16).unwrap();

        // 1. q_elems > 0, n_kv == 0: o -> 0.0, lse -> -inf, dq -> 0.0.
        let q = ctx.alloc(DType::F32.bytes(elems)).unwrap();
        let o = ctx.alloc(DType::F32.bytes(elems)).unwrap();
        let lse = ctx.alloc(DType::F32.bytes(lse_elems)).unwrap();
        let dq = ctx.alloc(DType::F32.bytes(elems)).unwrap();
        strided::fill_words(&ctx, o.raw(), elems, nan, nan).unwrap();
        strided::fill_words(&ctx, lse.raw(), lse_elems, nan, nan).unwrap();
        strided::fill_words(&ctx, dq.raw(), elems, nan, nan).unwrap();
        let cfg_empty_kv = FlashAttnConfig {
            b,
            heads,
            n_q: 4,
            n_kv: 0,
            head_dim: hd,
            scale: 0.25,
            causal: true,
            past_len: 0,
            out_bnhd: false,
            dtype: DType::F32,
        };
        flash_attn_forward(&ctx, q.raw(), dummy.raw(), dummy.raw(), o.raw(), Some(lse.raw()), cfg_empty_kv)
            .unwrap();
        assert!(read_pod::<f32>(&ctx, o.raw(), elems).iter().all(|&v| v == 0.0));
        assert!(read_pod::<f32>(&ctx, lse.raw(), lse_elems).iter().all(|&v| v == f32::NEG_INFINITY));
        flash_attn_backward(
            &ctx,
            q.raw(),
            dummy.raw(),
            dummy.raw(),
            o.raw(),
            o.raw(),
            lse.raw(),
            FlashAttnGradOut { dq: Some(dq.raw()), dk: None, dv: None },
            cfg_empty_kv,
        )
        .unwrap();
        assert!(read_pod::<f32>(&ctx, dq.raw(), elems).iter().all(|&v| v == 0.0));

        // 2. q_elems == 0, kv_elems > 0: dk -> 0.0, dv -> 0.0.
        let dk = ctx.alloc(DType::F32.bytes(elems)).unwrap();
        let dv = ctx.alloc(DType::F32.bytes(elems)).unwrap();
        strided::fill_words(&ctx, dk.raw(), elems, nan, nan).unwrap();
        strided::fill_words(&ctx, dv.raw(), elems, nan, nan).unwrap();
        let cfg_empty_q = FlashAttnConfig { n_q: 0, n_kv: 4, ..cfg_empty_kv };
        flash_attn_backward(
            &ctx,
            dummy.raw(),
            q.raw(),
            q.raw(),
            dummy.raw(),
            dummy.raw(),
            dummy.raw(),
            FlashAttnGradOut { dq: None, dk: Some(dk.raw()), dv: Some(dv.raw()) },
            cfg_empty_q,
        )
        .unwrap();
        assert!(read_pod::<f32>(&ctx, dk.raw(), elems).iter().all(|&v| v == 0.0));
        assert!(read_pod::<f32>(&ctx, dv.raw(), elems).iter().all(|&v| v == 0.0));

        // 3. !causal or past_len >= n_kv normalizes cleanly (even huge past_len does not fail Params::uz).
        for causal in [true, false] {
            let cfg_huge_past =
                FlashAttnConfig { n_q: 4, n_kv: 4, causal, past_len: usize::MAX, ..cfg_empty_kv };
            let (norm_cfg, _, _) = validate_common(&ctx, cfg_huge_past, "test").unwrap();
            assert!(!norm_cfg.causal && norm_cfg.past_len == 0);
        }
    }

    #[test]
    fn flash_attn_wgsl_avoids_const_nonfinite_bitcasts() {
        use crate::pipeline::{Source, Spec};

        let forbidden =
            ["bitcast<f32>(0xff800000u)", "bitcast<f32>(0x7f800000u)", "bitcast<f32>(0x7fc00000u)"];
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
                    .bool("VEC4", true)
                    .bool("DOUBLE_BUF", x_f16)
                    .bool("X_F16", x_f16)
                    .bool("CAUSAL", causal)
                    .bool("OUT_BNHD", true)
                    .bool("NEED_DK", true)
                    .bool("NEED_DV", true)
                    .f16(x_f16)
                    .subgroups(sg);
                let wgsl = gen_fn(&spec);
                for pat in forbidden {
                    assert!(
                        !wgsl.contains(pat),
                        "{} (sg={sg}, causal={causal}, f16={x_f16}) contains const-eval non-finite {pat}",
                        def.name
                    );
                }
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
