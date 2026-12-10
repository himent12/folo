//! Fused QKV split + optional per-head QK-RMSNorm + optional 2-D spatial RoPE dispatch and tests.

use super::qkv_shader::{
    QKV_BWD_DW, QKV_BWD_DX, QKV_FWD, QKV_FWD_RSTD, QKV_ROPE_BWD_DW, QKV_ROPE_BWD_DX, QKV_ROPE_FWD,
    QKV_ROPE_FWD_RSTD,
};
use super::{Rope2dBufs, check_rope_bufs};
use crate::DType;
use crate::context::GpuContext;
use crate::error::{GpuError, Result};
use crate::kernels::gemm::check_dtype;
use crate::kernels::layer_norm::{check_storage_buf, check_u32_span};
use crate::kernels::{prod, reduce, strided, use_subgroups};
use crate::pipeline::{KernelDef, Params, Spec};

/// Shape and normalisation parameters for [`qkv_qk_norm_rope2d_fwd`] and [`qkv_qk_norm_rope2d_bwd`].
#[derive(Clone, Copy, Debug)]
pub struct QkvNormRopeConfig {
    /// Batch size `B`.
    pub b: usize,
    /// Sequence length `N` (`grid_h * grid_w` when 2-D RoPE is enabled).
    pub n: usize,
    /// Number of attention heads `H`.
    pub heads: usize,
    /// Per-head dimension `hd` (`3 * D` input has `D = H * hd`).
    pub head_dim: usize,
    /// Apply per-head RMSNorm to `Q` and `K` before optional 2-D RoPE.
    pub qk_norm: bool,
    /// RMSNorm epsilon for `Q`.
    pub eps_q: f32,
    /// RMSNorm epsilon for `K`.
    pub eps_k: f32,
    /// Activation element dtype (`F32` or `F16`) for `QKV`, `Q`, `K`, `V`, and their gradients.
    pub x_dtype: DType,
    /// Optional dtype (`F32` or `F16`) of the `Q` RMSNorm weight `[head_dim]`.
    pub wq_dtype: Option<DType>,
    /// Optional dtype (`F32` or `F16`) of the `K` RMSNorm weight `[head_dim]`.
    pub wk_dtype: Option<DType>,
}

/// Optional gradient input buffers `(dQ, dK, dV)` for [`qkv_qk_norm_rope2d_bwd`].
pub struct QkvGradIn<'a> {
    /// Upstream query gradient `[B, H, N, head_dim]`.
    pub dq: Option<&'a wgpu::Buffer>,
    /// Upstream key gradient `[B, H, N, head_dim]`.
    pub dk: Option<&'a wgpu::Buffer>,
    /// Upstream value gradient `[B, H, N, head_dim]`.
    pub dv: Option<&'a wgpu::Buffer>,
}

/// Optional gradient output buffers `(dQKV, dW_Q, dW_K)` for [`qkv_qk_norm_rope2d_bwd`].
pub struct QkvGradOut<'a> {
    /// Output gradient for packed `QKV` `[B, N, 3 * H * head_dim]`.
    pub dqkv: Option<&'a wgpu::Buffer>,
    /// Output `F32` gradient for the `Q` RMSNorm weight `[head_dim]`.
    pub dw_q: Option<&'a wgpu::Buffer>,
    /// Output `F32` gradient for the `K` RMSNorm weight `[head_dim]`.
    pub dw_k: Option<&'a wgpu::Buffer>,
}

fn pick_t(head_dim: usize) -> u32 {
    if head_dim <= 32 {
        8
    } else if head_dim <= 64 {
        16
    } else if head_dim <= 128 {
        32
    } else {
        256
    }
}

fn check_qkv_common(
    ctx: &GpuContext,
    qkv: &wgpu::Buffer,
    rope: Option<&Rope2dBufs<'_>>,
    cfg: QkvNormRopeConfig,
    op: &'static str,
) -> Result<(usize, usize, usize)> {
    check_dtype(ctx, cfg.x_dtype, op)?;
    for dt in [cfg.wq_dtype, cfg.wk_dtype].into_iter().flatten() {
        check_dtype(ctx, dt, op)?;
    }
    let total_items = prod(&[cfg.b, cfg.n, cfg.heads])?;
    let part_elems = prod(&[total_items, cfg.head_dim])?;
    let qkv_elems = prod(&[part_elems, 3])?;
    check_storage_buf(qkv, qkv_elems, cfg.x_dtype, op)?;
    if let Some(rp) = rope {
        check_rope_bufs(ctx, rp, cfg.n, cfg.head_dim, op)?;
    }
    Ok((total_items, part_elems, qkv_elems))
}

fn qkv_f16_flags(cfg: QkvNormRopeConfig, rope: Option<&Rope2dBufs<'_>>) -> (bool, bool, bool, bool) {
    (
        cfg.x_dtype == DType::F16,
        cfg.wq_dtype == Some(DType::F16),
        cfg.wk_dtype == Some(DType::F16),
        rope.is_some_and(|r| r.dtype == DType::F16),
    )
}

fn check_buf_limit(ctx: &GpuContext, def: &KernelDef, op: &'static str) -> Result<()> {
    if (ctx.caps().max_storage_buffers as usize) < def.storage.len() {
        return Err(GpuError::Limit(format!("{op}: requires {} storage buffers", def.storage.len())));
    }
    Ok(())
}

fn check_qkv_weights(
    w_q: Option<&wgpu::Buffer>,
    w_k: Option<&wgpu::Buffer>,
    cfg: QkvNormRopeConfig,
    op: &'static str,
) -> Result<()> {
    for (name, w, dt) in [("w_q", w_q, cfg.wq_dtype), ("w_k", w_k, cfg.wk_dtype)] {
        match (w, dt) {
            (Some(b), Some(d)) => check_storage_buf(b, cfg.head_dim, d, op)?,
            (None, None) => {}
            (Some(_), None) => {
                return Err(GpuError::Shape(format!("{op}: {name} buffer provided without dtype")));
            }
            (None, Some(_)) => {
                return Err(GpuError::Shape(format!("{op}: {name} dtype set without buffer")));
            }
        }
    }
    Ok(())
}

/// Fused QKV split + optional QK-RMSNorm + optional 2-D RoPE forward in a single GPU dispatch.
#[allow(clippy::too_many_arguments)]
pub fn qkv_qk_norm_rope2d_fwd(
    ctx: &GpuContext,
    qkv: &wgpu::Buffer,
    w_q: Option<&wgpu::Buffer>,
    w_k: Option<&wgpu::Buffer>,
    rope: Option<&Rope2dBufs<'_>>,
    q_out: &wgpu::Buffer,
    k_out: &wgpu::Buffer,
    v_out: &wgpu::Buffer,
    rstd_qk: Option<&wgpu::Buffer>,
    cfg: QkvNormRopeConfig,
) -> Result<()> {
    let op = "qkv_qk_norm_rope2d";
    let save_rstd = cfg.qk_norm && rstd_qk.is_some();
    let def = match (rope.is_some(), save_rstd) {
        (false, false) => &QKV_FWD,
        (false, true) => &QKV_FWD_RSTD,
        (true, false) => &QKV_ROPE_FWD,
        (true, true) => &QKV_ROPE_FWD_RSTD,
    };
    check_buf_limit(ctx, def, op)?;
    let (total_items, part_elems, qkv_elems) = check_qkv_common(ctx, qkv, rope, cfg, op)?;
    for b in [q_out, k_out, v_out] {
        check_storage_buf(b, part_elems, cfg.x_dtype, op)?;
    }
    check_qkv_weights(w_q, w_k, cfg, op)?;
    let rstd_elems = prod(&[2, total_items])?;
    if let Some(r) = rstd_qk.filter(|_| save_rstd) {
        check_storage_buf(r, rstd_elems, DType::F32, op)?;
    }
    if part_elems == 0 {
        if rstd_elems > 0
            && let Some(r) = rstd_qk.filter(|_| save_rstd)
        {
            strided::fill_words(ctx, r, rstd_elems, 0, 0)?;
        }
        return Ok(());
    }
    check_u32_span(qkv_elems, op)?;

    let t = pick_t(cfg.head_dim);
    let sg = cfg.qk_norm && t <= 32 && use_subgroups(ctx);
    let (x_f16, wq_f16, wk_f16, t_f16) = qkv_f16_flags(cfg, rope);
    let spec = Spec::new()
        .u32("GRP", t)
        .bool("HAS_QK_NORM", cfg.qk_norm)
        .bool("HAS_WQ", cfg.qk_norm && w_q.is_some())
        .bool("HAS_WK", cfg.qk_norm && w_k.is_some())
        .bool("X_F16", x_f16)
        .bool("WQ_F16", wq_f16)
        .bool("WK_F16", wk_f16)
        .bool("T_F16", t_f16)
        .f16(x_f16 || wq_f16 || wk_f16 || t_f16)
        .subgroups(sg);
    let k = ctx.kernel(def, spec)?;
    let dummy = ctx.dummy();
    let p = Params::new()
        .uz(total_items)?
        .uz(cfg.n)?
        .uz(cfg.heads)?
        .uz(cfg.head_dim)?
        .f(cfg.eps_q)
        .f(cfg.eps_k)
        .uz(rope.map_or(1, |r| r.grid_w))?;
    let mut bufs: Vec<&wgpu::Buffer> = vec![qkv, w_q.unwrap_or(dummy), w_k.unwrap_or(dummy)];
    if let Some(rp) = rope {
        bufs.extend([rp.cos_h, rp.sin_h, rp.cos_w, rp.sin_w]);
    }
    bufs.extend([q_out, k_out, v_out]);
    if let Some(r) = rstd_qk.filter(|_| save_rstd) {
        bufs.push(r);
    }
    ctx.dispatch(&k, &bufs, &p, ctx.grid_1d(total_items as u64, 256 / t)?)
}

/// Fused QKV split + optional QK-RMSNorm + optional 2-D RoPE backward (`dQKV` + optional `dW_Q`/`dW_K` in `F32`).
#[allow(clippy::too_many_arguments)]
pub fn qkv_qk_norm_rope2d_bwd(
    ctx: &GpuContext,
    qkv: &wgpu::Buffer,
    grads_in: QkvGradIn<'_>,
    rstd_qk: Option<&wgpu::Buffer>,
    w_q: Option<&wgpu::Buffer>,
    w_k: Option<&wgpu::Buffer>,
    rope: Option<&Rope2dBufs<'_>>,
    grads_out: QkvGradOut<'_>,
    cfg: QkvNormRopeConfig,
) -> Result<()> {
    let op = "qkv_qk_norm_rope2d_bwd";
    let (total_items, part_elems, qkv_elems) = check_qkv_common(ctx, qkv, rope, cfg, op)?;
    for g in [grads_in.dq, grads_in.dk, grads_in.dv].into_iter().flatten() {
        check_storage_buf(g, part_elems, cfg.x_dtype, op)?;
    }
    check_qkv_weights(w_q, w_k, cfg, op)?;
    if cfg.qk_norm {
        let r = rstd_qk.ok_or_else(|| GpuError::Shape(format!("{op}: missing rstd_qk")))?;
        check_storage_buf(r, prod(&[2, total_items])?, DType::F32, op)?;
    }
    if let Some(dqkv) = grads_out.dqkv {
        check_storage_buf(dqkv, qkv_elems, cfg.x_dtype, op)?;
    }
    for dw in [grads_out.dw_q, grads_out.dw_k].into_iter().flatten() {
        check_storage_buf(dw, cfg.head_dim, DType::F32, op)?;
    }
    if part_elems == 0 {
        if cfg.head_dim > 0 {
            for dw in [grads_out.dw_q, grads_out.dw_k].into_iter().flatten() {
                strided::fill_words(ctx, dw, cfg.head_dim, 0, 0)?;
            }
        }
        return Ok(());
    }
    check_u32_span(qkv_elems, op)?;
    let dummy = ctx.dummy();
    let (x_f16, wq_f16, wk_f16, t_f16) = qkv_f16_flags(cfg, rope);
    let grid_w = rope.map_or(1, |r| r.grid_w);

    if let Some(dqkv) = grads_out.dqkv {
        let def = if rope.is_some() { &QKV_ROPE_BWD_DX } else { &QKV_BWD_DX };
        check_buf_limit(ctx, def, op)?;
        let t = pick_t(cfg.head_dim);
        let sg =
            cfg.qk_norm && (grads_in.dq.is_some() || grads_in.dk.is_some()) && t <= 32 && use_subgroups(ctx);
        let spec = Spec::new()
            .u32("GRP", t)
            .bool("HAS_QK_NORM", cfg.qk_norm)
            .bool("HAS_WQ", cfg.qk_norm && w_q.is_some())
            .bool("HAS_WK", cfg.qk_norm && w_k.is_some())
            .bool("HAS_DQ", grads_in.dq.is_some())
            .bool("HAS_DK", grads_in.dk.is_some())
            .bool("HAS_DV", grads_in.dv.is_some())
            .bool("X_F16", x_f16)
            .bool("WQ_F16", wq_f16)
            .bool("WK_F16", wk_f16)
            .bool("T_F16", t_f16)
            .f16(x_f16 || wq_f16 || wk_f16 || t_f16)
            .subgroups(sg);
        let k = ctx.kernel(def, spec)?;
        let p = Params::new().uz(total_items)?.uz(cfg.n)?.uz(cfg.heads)?.uz(cfg.head_dim)?.uz(grid_w)?;
        let mut bufs = vec![
            qkv,
            grads_in.dq.unwrap_or(dummy),
            grads_in.dk.unwrap_or(dummy),
            grads_in.dv.unwrap_or(dummy),
            rstd_qk.unwrap_or(dummy),
            w_q.unwrap_or(dummy),
            w_k.unwrap_or(dummy),
        ];
        if let Some(rp) = rope {
            bufs.extend([rp.cos_h, rp.sin_h, rp.cos_w, rp.sin_w]);
        }
        bufs.push(dqkv);
        ctx.dispatch(&k, &bufs, &p, ctx.grid_1d(total_items as u64, 256 / t)?)?;
    }

    let (need_wq, need_wk) = (
        cfg.qk_norm && grads_out.dw_q.is_some() && grads_in.dq.is_some(),
        cfg.qk_norm && grads_out.dw_k.is_some() && grads_in.dk.is_some(),
    );
    if !need_wq
        && cfg.head_dim > 0
        && let Some(dwq) = grads_out.dw_q
    {
        strided::fill_words(ctx, dwq, cfg.head_dim, 0, 0)?;
    }
    if !need_wk
        && cfg.head_dim > 0
        && let Some(dwk) = grads_out.dw_k
    {
        strided::fill_words(ctx, dwk, cfg.head_dim, 0, 0)?;
    }
    if need_wq || need_wk {
        let def = if rope.is_some() { &QKV_ROPE_BWD_DW } else { &QKV_BWD_DW };
        check_buf_limit(ctx, def, op)?;
        let col_groups = cfg.head_dim.div_ceil(32);
        let lim = ctx.caps().max_workgroups_per_dim as usize;
        if col_groups > lim {
            return Err(GpuError::Limit(format!(
                "{op}: col_groups ({col_groups}) exceeds workgroup limit {lim}"
            )));
        }
        let (splits, chunk) = if total_items < 256 || col_groups >= 256 {
            (1, total_items)
        } else {
            let c = total_items.div_ceil(64usize.min((total_items / 32).max(1)));
            (total_items.div_ceil(c), c)
        };
        if splits > lim {
            return Err(GpuError::Limit(format!("{op}: splits ({splits}) exceeds workgroup limit {lim}")));
        }
        let part_q = (splits > 1 && need_wq)
            .then(|| ctx.alloc(DType::F32.bytes(splits * cfg.head_dim)))
            .transpose()?;
        let part_k = (splits > 1 && need_wk)
            .then(|| ctx.alloc(DType::F32.bytes(splits * cfg.head_dim)))
            .transpose()?;
        let rw_dummy = (!need_wq || !need_wk).then(|| ctx.alloc(4)).transpose()?;
        let rw_d = rw_dummy.as_ref().map(|b| b.raw()).unwrap_or(dummy);
        let spec = Spec::new()
            .bool("NEED_WQ", need_wq)
            .bool("NEED_WK", need_wk)
            .bool("X_F16", x_f16)
            .bool("T_F16", t_f16)
            .f16(x_f16 || t_f16);
        let k = ctx.kernel(def, spec)?;
        let p = Params::new()
            .uz(total_items)?
            .uz(cfg.n)?
            .uz(cfg.heads)?
            .uz(cfg.head_dim)?
            .uz(chunk)?
            .uz(grid_w)?;
        let mut bufs =
            vec![qkv, grads_in.dq.unwrap_or(dummy), grads_in.dk.unwrap_or(dummy), rstd_qk.unwrap_or(dummy)];
        if let Some(rp) = rope {
            bufs.extend([rp.cos_h, rp.sin_h, rp.cos_w, rp.sin_w]);
        }
        bufs.extend([
            if need_wq { part_q.as_ref().map(|b| b.raw()).or(grads_out.dw_q).unwrap_or(rw_d) } else { rw_d },
            if need_wk { part_k.as_ref().map(|b| b.raw()).or(grads_out.dw_k).unwrap_or(rw_d) } else { rw_d },
        ]);
        ctx.dispatch(&k, &bufs, &p, [col_groups as u32, splits as u32, 1])?;
        for (part, dst) in [(part_q, grads_out.dw_q), (part_k, grads_out.dw_k)] {
            if let (Some(pb), Some(out)) = (part, dst) {
                reduce::reduce_split_as(
                    ctx,
                    reduce::ReduceOp::Sum,
                    (pb.raw(), DType::F32),
                    (out, DType::F32),
                    1,
                    splits,
                    cfg.head_dim,
                )?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::{read_pod, sg_guard};

    fn mk_vals(n: usize, seed: u32) -> Vec<f32> {
        let mut x = seed;
        (0..n)
            .map(|_| {
                x = x.wrapping_mul(1664525).wrapping_add(1013904223);
                ((x >> 9) as f32 / (1u32 << 23) as f32) * 1.4 - 0.7
            })
            .collect()
    }

    #[test]
    fn portable_no_subgroup_qkv_matches_subgroup_path() {
        let Some(ctx) = crate::tests::ctx() else { return };
        let (b, gh, gw, heads, hd) = (2usize, 4usize, 4usize, 2usize, 48usize);
        let n = gh * gw;
        let part_elems = b * heads * n * hd;
        let qkv_elems = 3 * part_elems;
        let rstd_elems = 2 * b * heads * n;
        let qkv_buf = ctx.upload(bytemuck::cast_slice(&mk_vals(qkv_elems, 11))).unwrap();
        let wq_buf = ctx.upload(bytemuck::cast_slice(&mk_vals(hd, 12))).unwrap();
        let wk_buf = ctx.upload(bytemuck::cast_slice(&mk_vals(hd, 13))).unwrap();
        let dq_buf = ctx.upload(bytemuck::cast_slice(&mk_vals(part_elems, 14))).unwrap();
        let dk_buf = ctx.upload(bytemuck::cast_slice(&mk_vals(part_elems, 15))).unwrap();
        let dv_buf = ctx.upload(bytemuck::cast_slice(&mk_vals(part_elems, 16))).unwrap();
        let tab_h: Vec<f32> = mk_vals(gh * (hd / 4), 17).into_iter().map(f32::cos).collect();
        let tab_hs: Vec<f32> = mk_vals(gh * (hd / 4), 17).into_iter().map(f32::sin).collect();
        let tab_w: Vec<f32> = mk_vals(gw * (hd / 4), 18).into_iter().map(f32::cos).collect();
        let tab_ws: Vec<f32> = mk_vals(gw * (hd / 4), 18).into_iter().map(f32::sin).collect();
        let ch = ctx.upload(bytemuck::cast_slice(&tab_h)).unwrap();
        let sh = ctx.upload(bytemuck::cast_slice(&tab_hs)).unwrap();
        let cw = ctx.upload(bytemuck::cast_slice(&tab_w)).unwrap();
        let sw = ctx.upload(bytemuck::cast_slice(&tab_ws)).unwrap();
        let rope_b = Rope2dBufs {
            cos_h: ch.raw(),
            sin_h: sh.raw(),
            cos_w: cw.raw(),
            sin_w: sw.raw(),
            grid_h: gh,
            grid_w: gw,
            dtype: DType::F32,
        };
        let cfg = QkvNormRopeConfig {
            b,
            n,
            heads,
            head_dim: hd,
            qk_norm: true,
            eps_q: 1e-6,
            eps_k: 1e-6,
            x_dtype: DType::F32,
            wq_dtype: Some(DType::F32),
            wk_dtype: Some(DType::F32),
        };
        for use_rope in [false, true] {
            if use_rope && ctx.caps().max_storage_buffers < 12 {
                continue;
            }
            let rope_opt = use_rope.then_some(&rope_b);
            let run = || {
                let q = ctx.alloc(DType::F32.bytes(part_elems)).unwrap();
                let k = ctx.alloc(DType::F32.bytes(part_elems)).unwrap();
                let v = ctx.alloc(DType::F32.bytes(part_elems)).unwrap();
                let rstd = ctx.alloc(DType::F32.bytes(rstd_elems)).unwrap();
                let dqkv = ctx.alloc(DType::F32.bytes(qkv_elems)).unwrap();
                let dwq = ctx.alloc(DType::F32.bytes(hd)).unwrap();
                let dwk = ctx.alloc(DType::F32.bytes(hd)).unwrap();
                qkv_qk_norm_rope2d_fwd(
                    &ctx,
                    qkv_buf.raw(),
                    Some(wq_buf.raw()),
                    Some(wk_buf.raw()),
                    rope_opt,
                    q.raw(),
                    k.raw(),
                    v.raw(),
                    Some(rstd.raw()),
                    cfg,
                )
                .unwrap();
                qkv_qk_norm_rope2d_bwd(
                    &ctx,
                    qkv_buf.raw(),
                    QkvGradIn { dq: Some(dq_buf.raw()), dk: Some(dk_buf.raw()), dv: Some(dv_buf.raw()) },
                    Some(rstd.raw()),
                    Some(wq_buf.raw()),
                    Some(wk_buf.raw()),
                    rope_opt,
                    QkvGradOut { dqkv: Some(dqkv.raw()), dw_q: Some(dwq.raw()), dw_k: Some(dwk.raw()) },
                    cfg,
                )
                .unwrap();
                (
                    read_pod::<f32>(&ctx, q.raw(), part_elems),
                    read_pod::<f32>(&ctx, k.raw(), part_elems),
                    read_pod::<f32>(&ctx, dqkv.raw(), qkv_elems),
                    read_pod::<f32>(&ctx, dwq.raw(), hd),
                    read_pod::<f32>(&ctx, dwk.raw(), hd),
                )
            };
            let (q_sg, k_sg, dqkv_sg, dwq_sg, dwk_sg) = run();
            let (q_p, k_p, dqkv_p, dwq_p, dwk_p) = {
                let _g = sg_guard(true);
                run()
            };
            for (tag, a, bv) in [
                ("Q", q_sg, q_p),
                ("K", k_sg, k_p),
                ("dQKV", dqkv_sg, dqkv_p),
                ("dWQ", dwq_sg, dwq_p),
                ("dWK", dwk_sg, dwk_p),
            ] {
                let diff = a.iter().zip(&bv).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
                assert!(diff < 1e-5, "qkv {tag} (rope={use_rope}): !SG vs SG diff {diff}");
            }
        }
    }

    #[test]
    fn zero_dim_and_absent_grad_fills_poisoned_dw_buffers() {
        let Some(ctx) = crate::tests::ctx() else { return };
        let nan = 0x7fc0_0000u32;
        let hd = 16usize;
        let dummy = ctx.alloc(16).unwrap();
        let dwq = ctx.alloc(DType::F32.bytes(hd)).unwrap();
        let dwk = ctx.alloc(DType::F32.bytes(hd)).unwrap();

        // 1. part_elems == 0 (b == 0), dw_q / dw_k requested -> both zero-filled.
        strided::fill_words(&ctx, dwq.raw(), hd, nan, nan).unwrap();
        strided::fill_words(&ctx, dwk.raw(), hd, nan, nan).unwrap();
        let cfg0 = QkvNormRopeConfig {
            b: 0,
            n: 4,
            heads: 2,
            head_dim: hd,
            qk_norm: true,
            eps_q: 1e-6,
            eps_k: 1e-6,
            x_dtype: DType::F32,
            wq_dtype: None,
            wk_dtype: None,
        };
        qkv_qk_norm_rope2d_bwd(
            &ctx,
            dummy.raw(),
            QkvGradIn { dq: None, dk: None, dv: None },
            Some(dummy.raw()),
            None,
            None,
            None,
            QkvGradOut { dqkv: None, dw_q: Some(dwq.raw()), dw_k: Some(dwk.raw()) },
            cfg0,
        )
        .unwrap();
        assert!(read_pod::<f32>(&ctx, dwq.raw(), hd).iter().all(|&v| v == 0.0));
        assert!(read_pod::<f32>(&ctx, dwk.raw(), hd).iter().all(|&v| v == 0.0));

        // 2. Non-empty QKV, grads_in.dq = None / dk = None while dw_q / dw_k = Some -> zero-filled.
        let part_elems = 2 * 4 * hd;
        let qkv = ctx.upload(bytemuck::cast_slice(&mk_vals(3 * part_elems, 21))).unwrap();
        let rstd = ctx.upload(bytemuck::cast_slice(&[1.0f32; 2 * 2 * 4])).unwrap();
        strided::fill_words(&ctx, dwq.raw(), hd, nan, nan).unwrap();
        strided::fill_words(&ctx, dwk.raw(), hd, nan, nan).unwrap();
        let cfg1 = QkvNormRopeConfig { b: 1, ..cfg0 };
        qkv_qk_norm_rope2d_bwd(
            &ctx,
            qkv.raw(),
            QkvGradIn { dq: None, dk: None, dv: None },
            Some(rstd.raw()),
            None,
            None,
            None,
            QkvGradOut { dqkv: None, dw_q: Some(dwq.raw()), dw_k: Some(dwk.raw()) },
            cfg1,
        )
        .unwrap();
        assert!(read_pod::<f32>(&ctx, dwq.raw(), hd).iter().all(|&v| v == 0.0));
        assert!(read_pod::<f32>(&ctx, dwk.raw(), hd).iter().all(|&v| v == 0.0));

        // 3. One-sided grad (dq = None, dk = Some) with both dw_q and dw_k requested binds rw_d for dw_q.
        let dk = ctx.upload(bytemuck::cast_slice(&mk_vals(part_elems, 22))).unwrap();
        strided::fill_words(&ctx, dwq.raw(), hd, nan, nan).unwrap();
        strided::fill_words(&ctx, dwk.raw(), hd, nan, nan).unwrap();
        qkv_qk_norm_rope2d_bwd(
            &ctx,
            qkv.raw(),
            QkvGradIn { dq: None, dk: Some(dk.raw()), dv: None },
            Some(rstd.raw()),
            None,
            None,
            None,
            QkvGradOut { dqkv: None, dw_q: Some(dwq.raw()), dw_k: Some(dwk.raw()) },
            cfg1,
        )
        .unwrap();
        assert!(read_pod::<f32>(&ctx, dwq.raw(), hd).iter().all(|&v| v == 0.0));
        assert!(read_pod::<f32>(&ctx, dwk.raw(), hd).iter().all(|v| v.is_finite()));

        // 4. Mismatched weight buffer vs dtype returns GpuError::Shape on fwd and bwd.
        let qo = ctx.alloc(DType::F32.bytes(part_elems)).unwrap();
        let ko = ctx.alloc(DType::F32.bytes(part_elems)).unwrap();
        let vo = ctx.alloc(DType::F32.bytes(part_elems)).unwrap();
        let bad_no_dt = qkv_qk_norm_rope2d_fwd(
            &ctx,
            qkv.raw(),
            Some(dummy.raw()),
            None,
            None,
            qo.raw(),
            ko.raw(),
            vo.raw(),
            None,
            cfg1,
        );
        assert!(matches!(bad_no_dt, Err(GpuError::Shape(_))));
        let bad_no_buf = qkv_qk_norm_rope2d_bwd(
            &ctx,
            qkv.raw(),
            QkvGradIn { dq: None, dk: None, dv: None },
            Some(rstd.raw()),
            None,
            None,
            None,
            QkvGradOut { dqkv: None, dw_q: None, dw_k: None },
            QkvNormRopeConfig { wq_dtype: Some(DType::F32), ..cfg1 },
        );
        assert!(matches!(bad_no_buf, Err(GpuError::Shape(_))));
    }
}
