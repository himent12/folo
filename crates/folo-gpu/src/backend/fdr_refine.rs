//! Building blocks of the fused FOLO v2 `LoopedFdrHead` refinement step. They record no autograd state:
//! `folo_vision` composes them, together with the `1×1` convolutions, into one step with one backward.

use folo_core::{DType as CoreDType, Device, Result, Tensor};

use super::convert::{Core, kdt};
use super::storage::{alloc_poison_min4, alloc_poison_opt, detached_dense_tensor, wrap_opt};
use super::tensor_from_buffer;
use super::validate::{
    check_device_eq, check_dtype_eq, check_float_dt, check_shape_eq, ctx_ready, inv_arg, not_supported,
    storage_bytes_fit,
};
use crate::context::GpuContext;
use crate::kernels::vision::{self, DWFILM_PACK_STRIDE, EdgeReach, FDR_MAX_EDGE_CHANNELS};
use crate::profile;

/// Channels of the localization summary in front of the edge samples.
const SUMMARY: usize = 8;

/// Context for one fused kernel over activations of `dtype`, or why it cannot run.
fn ready(op: &'static str, dev: Device, dtype: CoreDType, bufs: u32) -> Result<GpuContext> {
    check_float_dt(op, dtype)?;
    ctx_ready(dev, bufs, dtype == CoreDType::F16).ok_or_else(|| not_supported(op))
}

/// Dense buffer of `t` after checking its device, dtype and shape.
fn operand(
    ctx: &GpuContext,
    op: &'static str,
    t: &Tensor,
    like: (Device, CoreDType),
    dims: &[usize],
) -> Result<(Tensor, wgpu::Buffer)> {
    check_device_eq(op, like.0, t.device())?;
    check_dtype_eq(op, like.1, t.dtype())?;
    check_shape_eq(op, dims, t.shape())?;
    detached_dense_tensor(ctx, like.0, t, op)
}

type BufPair = (Tensor, wgpu::Buffer);

fn dwfilm_operands(
    ctx: &GpuContext,
    op: &'static str,
    pre: &Tensor,
    cls: Option<&Tensor>,
    table: &Tensor,
) -> Result<([usize; 4], BufPair, Option<BufPair>, BufPair)> {
    let (dev, dt, (b, c, h, w)) = (pre.device(), pre.dtype(), pre.dims4()?);
    let dims = [b, c, h, w];
    Ok((
        dims,
        operand(ctx, op, pre, (dev, dt), &dims)?,
        cls.map(|t| operand(ctx, op, t, (dev, dt), &dims)).transpose()?,
        operand(ctx, op, table, (dev, CoreDType::F32), &[c, DWFILM_PACK_STRIDE])?,
    ))
}

/// `(dims, reg_max, c_e)` of a step's box logits and compressed edge features.
fn step_dims(op: &'static str, box_logits: &Tensor, edge_feat: &Tensor) -> Result<([usize; 4], usize)> {
    let ((b, c, h, w), (_, c_e, _, _)) = (box_logits.dims4()?, edge_feat.dims4()?);
    if c < SUMMARY || !c.is_multiple_of(4) {
        return Err(inv_arg(op, format!("box logits need 4·reg_max channels with reg_max >= 2, got {c}")));
    }
    check_shape_eq(op, &[b, c_e, h, w], edge_feat.shape())?;
    Ok(([b, c / 4, h, w], c_e))
}

/// `(a + b) / 2` of two `F16` tensors, added in `F32` and rounded once, so it is finite whenever both inputs are;
/// an `F16` sum of two large gradients is not. Returns `Ok(None)` on CPU, without `shader-f16`, and unless both are
/// `F16` tensors of one shape that fit the kernel.
pub fn try_fdr_half_sum(a: &Tensor, b: &Tensor) -> Result<Option<Tensor>> {
    const OP: &str = "fdr_half_sum";
    let (dev, dt, n) = (a.device(), CoreDType::F16, a.numel());
    let ok = |t: &Tensor| t.device() == dev && t.dtype() == dt && t.shape() == a.shape();
    if dev.is_cpu() || !ok(a) || !ok(b) {
        return Ok(None);
    }
    let Some(ctx) = ctx_ready(dev, 3, true) else { return Ok(None) };
    if n > u32::MAX as usize || storage_bytes_fit(&ctx, dt, n).is_none() {
        return Ok(None);
    }
    let ((_a, a_buf), (_b, b_buf)) =
        (detached_dense_tensor(&ctx, dev, a, OP)?, detached_dense_tensor(&ctx, dev, b, OP)?);
    let y = alloc_poison_min4(&ctx, dt, n)?;
    let _p = profile::scope(|| format!("fdr_half_sum {:?}", a.dims()));
    vision::fdr_half_sum(&ctx, &a_buf, &b_buf, y.raw(), n).core()?;
    tensor_from_buffer(dev, dt, a.shape().clone(), y).map(Some)
}

/// Whether the fused refinement step can run on `dev` for activations `[b, c, h, w]` of `dtype`, with
/// `4·reg_max` box channels and `c_e` compressed edge channels. When `false`, callers use the separate ops.
pub fn fdr_refine_supported(
    dev: Device,
    dtype: CoreDType,
    [b, c, h, w]: [usize; 4],
    reg_max: usize,
    c_e: usize,
) -> bool {
    if dev.is_cpu()
        || reg_max < 2
        || !(1..=FDR_MAX_EDGE_CHANNELS).contains(&c_e)
        || !matches!(dtype, CoreDType::F32 | CoreDType::F16)
        || [b, c, h, w].contains(&0)
    {
        return false;
    }
    // The concatenated 1×1 convolutions around the kernels here bind up to 7 storage buffers.
    let Some(ctx) = ctx_ready(dev, 7, dtype == CoreDType::F16) else { return false };
    let elems =
        |ch: usize| b.checked_mul(ch)?.checked_mul(h)?.checked_mul(w).filter(|&n| n <= u32::MAX as usize);
    let fits =
        |ch: Option<usize>, dt| ch.and_then(elems).is_some_and(|n| storage_bytes_fit(&ctx, dt, n).is_some());
    fits(Some(c), dtype)
        && fits(reg_max.checked_mul(4), dtype)
        && fits(Some(SUMMARY + 4 * c_e), dtype)
        && fits(Some(4), CoreDType::F32)
        && vision::fdr_dwfilm_part_elems([b, c, h, w])
            .is_ok_and(|n| storage_bytes_fit(&ctx, CoreDType::F32, n).is_some())
}

/// Localization summary of `box_logits [B, 4·R, H, W]` followed by the samples of `edge_feat [B, C_e, H, W]`
/// at the four predicted edges: `[B, 8 + 4·C_e, H, W]` in the inputs' dtype. With `distances`, also returns
/// the unrounded normalized distances (`F32 [B, 4, H, W]`) that [`fdr_edge_feat_backward`] needs.
pub fn fdr_edge_summary(
    box_logits: &Tensor,
    edge_feat: &Tensor,
    distances: bool,
) -> Result<(Tensor, Option<Tensor>)> {
    const OP: &str = "fdr_edge_summary";
    let (dev, dt) = (box_logits.device(), box_logits.dtype());
    let ctx = ready(OP, dev, dt, 4)?;
    let (dims @ [b, r, h, w], c_e) = step_dims(OP, box_logits, edge_feat)?;
    let (_box, box_buf) = operand(&ctx, OP, box_logits, (dev, dt), &[b, 4 * r, h, w])?;
    let (_feat, feat_buf) = operand(&ctx, OP, edge_feat, (dev, dt), &[b, c_e, h, w])?;
    let ch = SUMMARY + 4 * c_e;
    let out = alloc_poison_min4(&ctx, dt, b * ch * h * w)?;
    let dist = alloc_poison_opt(&ctx, distances, CoreDType::F32, b * 4 * h * w)?;
    let _p = profile::scope(|| format!("fdr_edge_summary_fwd {b}x{r}x{h}x{w} ce={c_e} {dt:?}"));
    vision::fdr_edge_summary_fwd(
        &ctx,
        &box_buf,
        &feat_buf,
        out.raw(),
        dist.as_ref().map(|d| d.raw()),
        dims,
        c_e,
        (r - 1) as f32,
        kdt(dt),
    )
    .core()?;
    Ok((tensor_from_buffer(dev, dt, [b, ch, h, w], out)?, wrap_opt(dev, CoreDType::F32, [b, 4, h, w], dist)?))
}

/// Gradient of the box logits through [`fdr_edge_summary`] plus the residual gradient that already flows into
/// them: `residual + Jᵀ g`, where `g [B, 8 + 4·C_e, H, W]` is the gradient of the fused output.
pub fn fdr_edge_summary_backward(
    box_logits: &Tensor,
    edge_feat: &Tensor,
    g: &Tensor,
    residual: &Tensor,
) -> Result<Tensor> {
    const OP: &str = "fdr_edge_summary_backward";
    let (dev, dt) = (box_logits.device(), box_logits.dtype());
    let ctx = ready(OP, dev, dt, 5)?;
    let (dims @ [b, r, h, w], c_e) = step_dims(OP, box_logits, edge_feat)?;
    let ch = SUMMARY + 4 * c_e;
    let (_box, box_buf) = operand(&ctx, OP, box_logits, (dev, dt), &[b, 4 * r, h, w])?;
    let (_feat, feat_buf) = operand(&ctx, OP, edge_feat, (dev, dt), &[b, c_e, h, w])?;
    let (_g, g_buf) = operand(&ctx, OP, g, (dev, dt), &[b, ch, h, w])?;
    let (_res, res_buf) = operand(&ctx, OP, residual, (dev, dt), &[b, 4 * r, h, w])?;
    let out = alloc_poison_min4(&ctx, dt, b * 4 * r * h * w)?;
    let _p = profile::scope(|| format!("fdr_edge_summary_bwd {b}x{r}x{h}x{w} ce={c_e} {dt:?}"));
    vision::fdr_edge_summary_bwd(
        &ctx,
        &box_buf,
        &feat_buf,
        &g_buf,
        (0, ch),
        &res_buf,
        out.raw(),
        dims,
        c_e,
        (r - 1) as f32,
        kdt(dt),
    )
    .core()?;
    tensor_from_buffer(dev, dt, [b, 4 * r, h, w], out)
}

/// Gradient of `edge_feat [B, C_e, H, W]` through [`fdr_edge_summary`], from its `distances` and the gradient
/// `g [B, 8 + 4·C_e, H, W]` of the fused output.
pub fn fdr_edge_feat_backward(distances: &Tensor, g: &Tensor, reg_max: usize) -> Result<Tensor> {
    const OP: &str = "fdr_edge_feat_backward";
    let (dev, dt) = (g.device(), g.dtype());
    let ctx = ready(OP, dev, dt, 3)?;
    let (b, ch, h, w) = g.dims4()?;
    if ch <= SUMMARY || !ch.is_multiple_of(4) || reg_max < 2 {
        return Err(inv_arg(
            OP,
            format!("need 8 + 4·C_e gradient channels and reg_max >= 2, got {ch}, {reg_max}"),
        ));
    }
    let c_e = (ch - SUMMARY) / 4;
    let (_dist, dist_buf) = operand(&ctx, OP, distances, (dev, CoreDType::F32), &[b, 4, h, w])?;
    let (_g, g_buf) = operand(&ctx, OP, g, (dev, dt), &[b, ch, h, w])?;
    let out = alloc_poison_min4(&ctx, dt, b * c_e * h * w)?;
    let _p = profile::scope(|| format!("fdr_edge_feat_bwd {b}x{c_e}x{h}x{w} {dt:?}"));
    vision::fdr_edge_feat_bwd(
        &ctx,
        &dist_buf,
        &g_buf,
        (SUMMARY, ch),
        out.raw(),
        [b, c_e, h, w],
        4,
        (reg_max - 1) as f32,
        EdgeReach::Forward(reg_max - 1),
        [kdt(dt), crate::DType::F32, kdt(dt)],
    )
    .core()?;
    tensor_from_buffer(dev, dt, [b, c_e, h, w], out)
}

/// Packs the depthwise `weight [C, 1, 3, 3]`, its `bias`, `gamma` and `shift` (`[C]`, one dtype) into the
/// `F32` table read by [`fdr_dwfilm`] and [`fdr_dwfilm_backward`].
pub fn fdr_dwfilm_table(weight: &Tensor, bias: &Tensor, gamma: &Tensor, shift: &Tensor) -> Result<Tensor> {
    const OP: &str = "fdr_dwfilm_table";
    let (dev, dt, c) = (weight.device(), weight.dtype(), gamma.numel());
    let ctx = ready(OP, dev, dt, 5)?;
    let (_w, w_buf) = operand(&ctx, OP, weight, (dev, dt), &[c, 1, 3, 3])?;
    let (_b, b_buf) = operand(&ctx, OP, bias, (dev, dt), &[c])?;
    let (_g, g_buf) = operand(&ctx, OP, gamma, (dev, dt), &[c])?;
    let (_s, s_buf) = operand(&ctx, OP, shift, (dev, dt), &[c])?;
    let out = alloc_poison_min4(&ctx, CoreDType::F32, c * DWFILM_PACK_STRIDE)?;
    vision::fdr_dwfilm_pack(&ctx, [&w_buf, &b_buf, &g_buf, &s_buf], out.raw(), c, kdt(dt)).core()?;
    tensor_from_buffer(dev, CoreDType::F32, [c, DWFILM_PACK_STRIDE], out)
}

/// `silu(dw3x3(silu(pre + cls)) · (1 + tanh(gamma)) + shift)` over `[B, C, H, W]` in one pass.
pub fn fdr_dwfilm(pre: &Tensor, cls: Option<&Tensor>, table: &Tensor) -> Result<Tensor> {
    const OP: &str = "fdr_dwfilm";
    let (dev, dt) = (pre.device(), pre.dtype());
    let ctx = ready(OP, dev, dt, 4)?;
    let (dims @ [b, c, h, w], (_pre, pre_buf), cls, (_t, t_buf)) =
        dwfilm_operands(&ctx, OP, pre, cls, table)?;
    let out = alloc_poison_min4(&ctx, dt, b * c * h * w)?;
    let _p = profile::scope(|| format!("fdr_dwfilm_fwd {b}x{c}x{h}x{w} {dt:?}"));
    vision::fdr_dwfilm_fwd(
        &ctx,
        &pre_buf,
        cls.as_ref().map(|(_, buf)| buf),
        &t_buf,
        out.raw(),
        dims,
        kdt(dt),
    )
    .core()?;
    tensor_from_buffer(dev, dt, dims, out)
}

/// Backward of [`fdr_dwfilm`] for output gradient `dy`: the gradient of `pre + cls`, then the `F32` gradients of
/// the depthwise weight `[C, 1, 3, 3]`, its bias, `gamma` and `shift`.
pub fn fdr_dwfilm_backward(
    pre: &Tensor,
    cls: Option<&Tensor>,
    dy: &Tensor,
    table: &Tensor,
) -> Result<(Tensor, [Tensor; 4])> {
    const OP: &str = "fdr_dwfilm_backward";
    let (dev, dt) = (pre.device(), pre.dtype());
    let ctx = ready(OP, dev, dt, 6)?;
    let (dims @ [b, c, h, w], (_pre, pre_buf), cls, (_t, t_buf)) =
        dwfilm_operands(&ctx, OP, pre, cls, table)?;
    let (_dy, dy_buf) = operand(&ctx, OP, dy, (dev, dt), &dims)?;
    let dz = alloc_poison_min4(&ctx, dt, b * c * h * w)?;
    let (dw, db, dg, ds) = (
        alloc_poison_min4(&ctx, CoreDType::F32, c * 9)?,
        alloc_poison_min4(&ctx, CoreDType::F32, c)?,
        alloc_poison_min4(&ctx, CoreDType::F32, c)?,
        alloc_poison_min4(&ctx, CoreDType::F32, c)?,
    );
    let _p = profile::scope(|| format!("fdr_dwfilm_bwd {b}x{c}x{h}x{w} {dt:?}"));
    vision::fdr_dwfilm_bwd(
        &ctx,
        &pre_buf,
        cls.as_ref().map(|(_, buf)| buf),
        &dy_buf,
        &t_buf,
        dz.raw(),
        [dw.raw(), db.raw(), dg.raw(), ds.raw()],
        dims,
        kdt(dt),
    )
    .core()?;
    let wrap = |buf, shape: &[usize]| tensor_from_buffer(dev, CoreDType::F32, shape, buf);
    Ok((
        tensor_from_buffer(dev, dt, dims, dz)?,
        [wrap(dw, &[c, 1, 3, 3])?, wrap(db, &[c])?, wrap(dg, &[c])?, wrap(ds, &[c])?],
    ))
}
