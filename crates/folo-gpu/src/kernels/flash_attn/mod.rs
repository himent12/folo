//! Fused FlashAttention-2 forward and backward GPU kernels with online `F32` softmax.
//!
//! - [`fwd_coop`] / [`bwd_coop`]: Tensor-Core (`coop_mat16x16<f16> -> f32`) fast path when
//!   `ctx.tensor_cores() && dtype == F16 && hd ∈ {16, 32, ..., 128}` (`hd % 16 == 0`), with zero
//!   shared-memory transposes and per-subgroup dynamic `dS`/`P` scaling so `GradScaler(65536.0)`
//!   never overflows or underflows `F16`.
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
use super::prod;
use crate::DType;
use crate::context::GpuContext;
use crate::error::{GpuError, Result};
use crate::kernels::gemm::check_dtype;
use crate::pipeline::KernelDef;

/// Maximum head dimension handled by the tiled FlashAttention kernels.
pub(crate) const TILED_MAX_HD: usize = 128;
/// Maximum head dimension handled by the general streaming FlashAttention kernels.
pub(crate) const GEN_MAX_HD: usize = 1024;

/// Configuration for [`flash_attn_forward`] and [`flash_attn_backward`].
#[derive(Clone, Copy, Debug)]
pub struct FlashAttnConfig {
    pub b: usize,
    pub heads: usize,
    pub n_q: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub scale: f32,
    pub causal: bool,
    pub past_len: usize,
    pub out_bnhd: bool,
    pub dtype: DType,
}

/// Optional gradient output buffers `(dQ, dK, dV)` for [`flash_attn_backward`].
pub struct FlashAttnGradOut<'a> {
    pub dq: Option<&'a wgpu::Buffer>,
    pub dk: Option<&'a wgpu::Buffer>,
    pub dv: Option<&'a wgpu::Buffer>,
}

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

pub(super) fn scalar_x_prelude(f16: bool) -> &'static str {
    if f16 {
        "alias XE = f16;\nfn XL(x: XE) -> f32 { return f32(x); }\n\
         fn XOUT(x: f32) -> XE {\n\
           let b = bitcast<u32>(x); let a = b & 0x7fffffffu;\n\
           let inf = bitcast<f32>((b & 0x80000000u) | 0x7f800000u);\n\
           let fin = clamp(x, -65504.0, 65504.0);\n\
           return f16(select(select(fin, inf, a >= 0x477ff000u), x, a > 0x7f800000u));\n\
         }\n"
    } else {
        "alias XE = f32;\nfn XL(x: XE) -> f32 { return x; }\nfn XOUT(x: f32) -> XE { return x; }\n"
    }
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
    cfg: FlashAttnConfig,
    op: &'static str,
) -> Result<(usize, usize)> {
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
    if cfg.causal && cfg.past_len.checked_add(cfg.n_q).is_none() {
        return Err(GpuError::Limit(format!("{op}: past_len + n_q overflow")));
    }
    Ok((q_elems, kv_elems))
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
    let (q_elems, kv_elems) = validate_common(ctx, cfg, op)?;
    let lse_elems = prod(&[cfg.b, cfg.heads, cfg.n_q])?;
    check_storage_buf(q, q_elems, cfg.dtype, op)?;
    check_storage_buf(k, kv_elems, cfg.dtype, op)?;
    check_storage_buf(v, kv_elems, cfg.dtype, op)?;
    check_storage_buf(o, q_elems, cfg.dtype, op)?;
    if let Some(l) = lse {
        check_storage_buf(l, lse_elems, DType::F32, op)?;
    }
    if q_elems == 0 || kv_elems == 0 {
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
        // Cover both separate_kv (hd=48, REGS=3) and shared KVs (hd=96, REGS=6), causal & non-causal.
        for &(n, hd, causal, out_bnhd) in &[(36usize, 48usize, false, true), (25, 96, true, false)] {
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
}
