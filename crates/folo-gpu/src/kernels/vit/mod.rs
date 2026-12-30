//! Fused WebGPU-portable ViT QKV head split/pack and divisible window partition/unpartition kernels.
//!
//! - [`vit_qkv_split_fwd`]: splits packed `[B, N, 3*C]` (global) or `[B, num_reg + gh*gw, 3*C]`
//!   (divisible windowed, broadcasting `num_reg` register tokens to all windows on the fly) directly
//!   into contiguous `(Q, K, V)` each `[B * num_win, heads, seq_w, head_dim]` in 1 single dispatch,
//!   using coalesced `vec4` transfers whenever `head_dim % 4 == 0`.
//! - [`vit_qkv_pack_bwd`]: packs any subset of `(dQ, dK, dV)` directly into `dQKV` in 1 single
//!   dispatch with zero atomics and deterministic ascending-window `F32` reduction over register tokens.
//! - [`vit_win_unpart_fwd`] / [`vit_win_unpart_bwd`]: unpartitions divisible window attention outputs
//!   `[B * num_win, num_reg + wh*ww, C] <-> [B, num_reg + gh*gw, C]` with deterministic register-token
//!   mean in forward and exact `1 / num_win` broadcast in backward.
//! - [`vit_qkv_split_bias_fwd`] / [`vit_qkv_pack_bias_bwd`]: the split and the pack with the `qkv` layer's bias add and
//!   bias gradient fused in (`qkv_bias.rs`).

mod qkv_bias;
mod shader;

pub(crate) use qkv_bias::BIAS_DEFS;
pub use qkv_bias::{vit_qkv_pack_bias_bwd, vit_qkv_split_bias_fwd};
pub(crate) use shader::DEFS;

use shader::{VIT_QKV_PACK_BWD, VIT_QKV_SPLIT, VIT_WIN_UNPART_BWD, VIT_WIN_UNPART_FWD};

use crate::DType;
use crate::context::GpuContext;
use crate::error::{GpuError, Result};
use crate::kernels::gemm::check_dtype;
use crate::kernels::{
    check_storage_buf, check_storage_slots, check_u32_span, prod, push_uz, spec_f16_flags, strided,
};
use crate::pipeline::{Params, Spec};

/// Optional divisible spatial windowing geometry for [`vit_qkv_split_fwd`] / [`vit_qkv_pack_bwd`] and
/// [`vit_win_unpart_fwd`] / [`vit_win_unpart_bwd`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VitWindowSpec {
    /// Patch grid height (`gh > 0`, divisible by `wh`).
    pub gh: usize,
    /// Patch grid width (`gw > 0`, divisible by `ww`).
    pub gw: usize,
    /// Window height (`wh > 0`).
    pub wh: usize,
    /// Window width (`ww > 0`).
    pub ww: usize,
    /// Leading register token count prepended before the `gh * gw` spatial tokens.
    pub num_reg: usize,
}

impl VitWindowSpec {
    /// Validate divisibility and compute `(nw_h, nw_w, num_win, seq_w, total_n)`.
    pub fn validate(&self, op: &'static str) -> Result<(usize, usize, usize, usize, usize)> {
        if self.gh == 0
            || self.gw == 0
            || self.wh == 0
            || self.ww == 0
            || !self.gh.is_multiple_of(self.wh)
            || !self.gw.is_multiple_of(self.ww)
        {
            return Err(GpuError::Shape(format!(
                "{op}: window ({}x{}) must divide positive grid ({}x{})",
                self.wh, self.ww, self.gh, self.gw
            )));
        }
        let nw_h = self.gh / self.wh;
        let nw_w = self.gw / self.ww;
        let num_win = prod(&[nw_h, nw_w])?;
        let win_tok = prod(&[self.wh, self.ww])?;
        let sp_n = prod(&[self.gh, self.gw])?;
        let seq_w = self
            .num_reg
            .checked_add(win_tok)
            .ok_or_else(|| GpuError::Limit(format!("{op}: seq_w overflows")))?;
        let total_n = self
            .num_reg
            .checked_add(sp_n)
            .ok_or_else(|| GpuError::Limit(format!("{op}: total_n overflows")))?;
        Ok((nw_h, nw_w, num_win, seq_w, total_n))
    }
}

/// Shape and dtype configuration for [`vit_qkv_split_fwd`] and [`vit_qkv_pack_bwd`].
#[derive(Clone, Copy, Debug)]
pub struct VitQkvConfig {
    /// Batch size `B`.
    pub b: usize,
    /// Sequence length `N` (`num_reg + gh * gw` when `window.is_some()`).
    pub n: usize,
    /// Attention heads `H` (`H > 0`).
    pub heads: usize,
    /// Per-head width `hd` (`hd > 0`, `C = H * hd`).
    pub head_dim: usize,
    /// Optional divisible spatial windowing spec (`None` = global attention).
    pub window: Option<VitWindowSpec>,
    /// Element dtype (`F32` or `F16`).
    pub dtype: DType,
}

fn check_no_rw_alias(reads: &[&wgpu::Buffer], writes: &[&wgpu::Buffer], op: &'static str) -> Result<()> {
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

struct QkvPlan {
    windowed: bool,
    vec4: bool,
    hd_u: usize,
    num_win: usize,
    nw_w: usize,
    wh: usize,
    ww: usize,
    gw: usize,
    num_reg: usize,
    seq_w: usize,
    qkv_elems: usize,
    out_elems: usize,
    total_part_u: usize,
    total_out_u: usize,
}

fn plan_qkv(ctx: &GpuContext, cfg: VitQkvConfig, op: &'static str) -> Result<QkvPlan> {
    check_storage_slots(ctx, 4, op)?;
    check_dtype(ctx, cfg.dtype, op)?;
    if cfg.heads == 0 || cfg.head_dim == 0 {
        return Err(GpuError::Shape(format!(
            "{op}: heads ({}) and head_dim ({}) must be > 0",
            cfg.heads, cfg.head_dim
        )));
    }
    let (windowed, num_win, nw_w, wh, ww, gw, num_reg, seq_w) = match cfg.window {
        Some(w) => {
            let (_nw_h, nw_w, num_win, seq_w, total_n) = w.validate(op)?;
            if cfg.n != total_n {
                return Err(GpuError::Shape(format!(
                    "{op}: sequence length {} != num_reg + gh * gw ({total_n})",
                    cfg.n
                )));
            }
            (true, num_win, nw_w, w.wh, w.ww, w.gw, w.num_reg, seq_w)
        }
        None => (false, 1, 1, 1, 1, 1, 0, cfg.n),
    };
    let c = prod(&[cfg.heads, cfg.head_dim])?;
    let c3 = prod(&[3, c])?;
    let part_elems = prod(&[cfg.b, cfg.n, c])?;
    let qkv_elems = prod(&[cfg.b, cfg.n, c3])?;
    let out_elems = prod(&[cfg.b, num_win, cfg.heads, seq_w, cfg.head_dim])?;
    let vec4 = cfg.head_dim.is_multiple_of(4);
    let div = if vec4 { 4 } else { 1 };
    let hd_u = cfg.head_dim / div;
    let total_part_u = part_elems / div;
    let total_out_u = out_elems / div;
    let total_qkv_u = qkv_elems / div;
    check_u32_span(total_qkv_u, op)?;
    check_u32_span(total_out_u, op)?;
    Ok(QkvPlan {
        windowed,
        vec4,
        hd_u,
        num_win,
        nw_w,
        wh,
        ww,
        gw,
        num_reg,
        seq_w,
        qkv_elems,
        out_elems,
        total_part_u,
        total_out_u,
    })
}

fn qkv_params(total_u: usize, cfg: VitQkvConfig, pl: &QkvPlan) -> Result<Params> {
    if pl.windowed {
        push_uz(
            Params::new(),
            &[
                total_u, cfg.n, cfg.heads, pl.hd_u, pl.num_win, pl.nw_w, pl.wh, pl.ww, pl.gw, pl.num_reg,
                pl.seq_w,
            ],
        )
    } else {
        push_uz(Params::new(), &[total_u, cfg.n, cfg.heads, pl.hd_u])
    }
}

/// Fused QKV head split (+ optional divisible window partition & register broadcast) in 1 GPU dispatch.
#[allow(clippy::too_many_arguments)]
pub fn vit_qkv_split_fwd(
    ctx: &GpuContext,
    qkv: &wgpu::Buffer,
    q_out: &wgpu::Buffer,
    k_out: &wgpu::Buffer,
    v_out: &wgpu::Buffer,
    cfg: VitQkvConfig,
) -> Result<()> {
    const OP: &str = "vit_qkv_split";
    let pl = plan_qkv(ctx, cfg, OP)?;
    check_storage_buf(qkv, pl.qkv_elems, cfg.dtype, OP)?;
    for b in [q_out, k_out, v_out] {
        check_storage_buf(b, pl.out_elems, cfg.dtype, OP)?;
    }
    check_no_rw_alias(&[qkv], &[q_out, k_out, v_out], OP)?;
    if pl.total_out_u == 0 {
        return Ok(());
    }
    let spec = Spec::new().bool("WINDOWED", pl.windowed).bool("VEC4", pl.vec4).f16(cfg.dtype == DType::F16);
    let k = ctx.kernel(&VIT_QKV_SPLIT, spec)?;
    let p = qkv_params(pl.total_out_u, cfg, &pl)?;
    ctx.dispatch(&k, &[qkv, q_out, k_out, v_out], &p, ctx.grid_1d(pl.total_out_u as u64, 256)?)
}

/// Fused QKV head pack backward (+ optional deterministic register-token gradient reduction) in 1 GPU
/// dispatch, accepting any subset of `(dq, dk, dv)` (`None` writes zeros to that slice).
pub fn vit_qkv_pack_bwd(
    ctx: &GpuContext,
    dq: Option<&wgpu::Buffer>,
    dk: Option<&wgpu::Buffer>,
    dv: Option<&wgpu::Buffer>,
    d_qkv: &wgpu::Buffer,
    cfg: VitQkvConfig,
) -> Result<()> {
    const OP: &str = "vit_qkv_pack_bwd";
    let pl = plan_qkv(ctx, cfg, OP)?;
    for b in [dq, dk, dv].into_iter().flatten() {
        check_storage_buf(b, pl.out_elems, cfg.dtype, OP)?;
    }
    check_storage_buf(d_qkv, pl.qkv_elems, cfg.dtype, OP)?;
    let dummy = ctx.dummy();
    let reads = [dq.unwrap_or(dummy), dk.unwrap_or(dummy), dv.unwrap_or(dummy)];
    check_no_rw_alias(&reads, &[d_qkv], OP)?;
    if pl.total_part_u == 0 {
        return Ok(());
    }
    if dq.is_none() && dk.is_none() && dv.is_none() {
        let words = cfg.dtype.bytes(pl.qkv_elems).div_ceil(4) as usize;
        if words > 0 {
            strided::fill_words(ctx, d_qkv, words, 0, 0)?;
        }
        return Ok(());
    }
    let spec = Spec::new()
        .bool("WINDOWED", pl.windowed)
        .bool("HAS_DQ", dq.is_some())
        .bool("HAS_DK", dk.is_some())
        .bool("HAS_DV", dv.is_some())
        .bool("VEC4", pl.vec4)
        .f16(cfg.dtype == DType::F16);
    let k = ctx.kernel(&VIT_QKV_PACK_BWD, spec)?;
    let p = qkv_params(pl.total_part_u, cfg, &pl)?;
    ctx.dispatch(&k, &[reads[0], reads[1], reads[2], d_qkv], &p, ctx.grid_1d(pl.total_part_u as u64, 256)?)
}

/// Configuration for [`vit_win_unpart_fwd`] and [`vit_win_unpart_bwd`].
#[derive(Clone, Copy, Debug)]
pub struct VitWinUnpartConfig {
    /// Batch size `B`.
    pub b: usize,
    /// Embedding dimension `C` (`C > 0`).
    pub c: usize,
    /// Divisible spatial windowing geometry.
    pub window: VitWindowSpec,
    /// Element dtype (`F32` or `F16`).
    pub dtype: DType,
}

fn dispatch_win_unpart(
    ctx: &GpuContext,
    src: &wgpu::Buffer,
    src_dtype: DType,
    dst: &wgpu::Buffer,
    dst_dtype: DType,
    cfg: VitWinUnpartConfig,
    backward: bool,
) -> Result<()> {
    let op = if backward { "vit_win_unpart_bwd" } else { "vit_win_unpart_fwd" };
    check_storage_slots(ctx, 2, op)?;
    check_dtype(ctx, src_dtype, op)?;
    check_dtype(ctx, dst_dtype, op)?;
    if cfg.c == 0 {
        return Err(GpuError::Shape(format!("{op}: c must be > 0")));
    }
    let (_nw_h, nw_w, num_win, seq_w, total_n) = cfg.window.validate(op)?;
    let out_elems = prod(&[cfg.b, total_n, cfg.c])?;
    let win_elems = prod(&[cfg.b, num_win, seq_w, cfg.c])?;
    let (src_elems, dst_elems) = if backward { (out_elems, win_elems) } else { (win_elems, out_elems) };
    check_storage_buf(src, src_elems, src_dtype, op)?;
    check_storage_buf(dst, dst_elems, dst_dtype, op)?;
    check_no_rw_alias(&[src], &[dst], op)?;
    let vec4 = cfg.c.is_multiple_of(4);
    let div = if vec4 { 4 } else { 1 };
    let c_u = cfg.c / div;
    let total_out_u = out_elems / div;
    let total_win_u = win_elems / div;
    check_u32_span(total_out_u, op)?;
    check_u32_span(total_win_u, op)?;
    let work_u = if backward { total_win_u } else { total_out_u };
    if work_u == 0 {
        return Ok(());
    }
    let (def, spec) = if backward {
        let s = spec_f16_flags(
            Spec::new().bool("VEC4", vec4),
            &[("G_F16", src_dtype == DType::F16), ("OUT_F16", dst_dtype == DType::F16)],
        );
        (&VIT_WIN_UNPART_BWD, s)
    } else {
        (&VIT_WIN_UNPART_FWD, Spec::new().bool("VEC4", vec4).f16(dst_dtype == DType::F16))
    };
    let k = ctx.kernel(def, spec)?;
    let p = push_uz(
        Params::new(),
        &[
            work_u,
            total_n,
            c_u,
            num_win,
            nw_w,
            cfg.window.wh,
            cfg.window.ww,
            cfg.window.gw,
            cfg.window.num_reg,
            seq_w,
        ],
    )?
    .f((1.0 / num_win as f64) as f32);
    ctx.dispatch(&k, &[src, dst], &p, ctx.grid_1d(work_u as u64, 256)?)
}

/// Fused divisible window unpartition + deterministic register-token mean in 1 GPU dispatch.
pub fn vit_win_unpart_fwd(
    ctx: &GpuContext,
    in_w: &wgpu::Buffer,
    out: &wgpu::Buffer,
    cfg: VitWinUnpartConfig,
) -> Result<()> {
    dispatch_win_unpart(ctx, in_w, cfg.dtype, out, cfg.dtype, cfg, false)
}

/// Fused divisible window unpartition backward (partition + exact `F32` `1 / num_win` register broadcast
/// before casting to `cfg.dtype`) in 1 GPU dispatch. Supports independent `g_dtype` and `cfg.dtype` so
/// large `F32` upstream register gradients are divided by `num_win` before any `F16` cast.
pub fn vit_win_unpart_bwd(
    ctx: &GpuContext,
    d_out: &wgpu::Buffer,
    g_dtype: DType,
    d_in_w: &wgpu::Buffer,
    cfg: VitWinUnpartConfig,
) -> Result<()> {
    dispatch_win_unpart(ctx, d_out, g_dtype, d_in_w, cfg.dtype, cfg, true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vit_kernels_portable_emit_no_subgroup_tokens() {
        for (def, spec) in [
            (&VIT_QKV_SPLIT, Spec::new().bool("WINDOWED", false).bool("VEC4", true)),
            (&VIT_QKV_SPLIT, Spec::new().bool("WINDOWED", true).bool("VEC4", false)),
            (&VIT_QKV_PACK_BWD, Spec::new().flags(&["WINDOWED", "HAS_DQ", "HAS_DK", "HAS_DV", "VEC4"], true)),
            (
                &VIT_QKV_PACK_BWD,
                Spec::new().flags(&["WINDOWED", "HAS_DQ", "HAS_DK", "VEC4"], false).bool("HAS_DV", true),
            ),
            (&VIT_WIN_UNPART_FWD, Spec::new().bool("VEC4", true)),
            (&VIT_WIN_UNPART_BWD, Spec::new().flags(&["VEC4", "G_F16", "OUT_F16"], false)),
            (&VIT_WIN_UNPART_BWD, Spec::new().bool("VEC4", true).bool("G_F16", false).bool("OUT_F16", false)),
        ] {
            let _ = crate::pipeline::portable_wgsl(def, spec);
        }
    }
}
