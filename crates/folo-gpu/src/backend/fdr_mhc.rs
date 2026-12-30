//! FOLO v2 Looped-FDR and Birkhoff mHC GPU op wrappers (differentiable `try_channel_scale_f32_gate`,
//! `try_fdr_summary` and `try_fdr_film_silu`, and `try_conv1x1_sites_add`).

use folo_core::{DType as CoreDType, Device, Error, Result, Tensor, no_grad};

use super::convert::{Core, elem, kdt};
use super::storage::{alloc_opt_min4, detached_dense_tensor, require_dense_buf};
use super::validate::{check_device_eq, check_shape_eq, ctx_ready, storage_bytes_fit};
use super::vision::storage_fits;
use super::{raw_storage_buf, tensor_from_buffer};
use crate::context::GpuContext;
use crate::kernels::vision::{self, SitesBaseMode};
use crate::pool::GpuBuffer;
use crate::profile;

/// Acquire deduplicated non-blocking storage read guards across `inputs`, verify each tensor is dense
/// (`contiguous`, `offset == 0`, fits storage, matches expected dtype) with a live `wgpu::Buffer`, and
/// invoke `f` while all input storage read guards remain held across GPU dispatch. Returns `Ok(None)`
/// immediately if any input storage is write-locked or does not match the dense contract.
fn with_dense_bufs<R>(
    inputs: &[(&Tensor, CoreDType)],
    f: impl FnOnce(&[&wgpu::Buffer]) -> Result<Option<R>>,
) -> Result<Option<R>> {
    debug_assert!(!inputs.is_empty() && inputs.len() <= 5);
    let mut ts = [inputs[0].0; 5];
    for (slot, &(t, _)) in ts.iter_mut().zip(inputs) {
        *slot = t;
    }
    Tensor::try_with_views(&ts[..inputs.len()], |views| {
        let mut bufs: [Option<&wgpu::Buffer>; 5] = [None; 5];
        for ((v, &(_, want_dt)), slot) in views.iter().zip(inputs).zip(&mut bufs) {
            if !v.layout.is_contiguous()
                || v.layout.offset() != 0
                || v.storage.dtype() != want_dt
                || !v.layout.fits(v.storage.len())
            {
                return Ok(None);
            }
            let Some(buf) = raw_storage_buf(v.storage) else { return Ok(None) };
            *slot = Some(buf);
        }
        let first = bufs[0].expect("non-empty inputs");
        let refs = bufs.map(|b| b.unwrap_or(first));
        f(&refs[..inputs.len()])
    })
    .unwrap_or(Ok(None))
}

pub(super) fn prep_grad_tensor(
    ctx: &GpuContext,
    g: &Tensor,
    dev: Device,
    expected: &[usize],
    op: &'static str,
) -> Result<Tensor> {
    check_device_eq(op, dev, g.device())?;
    check_shape_eq(op, expected, g.shape())?;
    match g.dtype() {
        CoreDType::F32 => Ok(g.detach()),
        CoreDType::F16 if ctx.caps().shader_f16 => Ok(g.detach()),
        CoreDType::F16 => {
            let _ng = no_grad();
            g.detach().to_dtype(CoreDType::F32)
        }
        dtype => Err(Error::UnsupportedDType { op, dtype }),
    }
}

/// Single-dispatch per-`(batch, channel)` `F32` gate scaling over a contiguous NCHW GPU tensor (`F32` or
/// `F16`, computing `cast(f32(x[b, c, p]) * gate[b, c])`). Differentiable: the tape holds `x` in its own dtype
/// and the gate, and one backward pass returns both gradients. Returns `Ok(None)` on CPU and for unsupported
/// dtypes and layouts, including `F16` with gradients on a device without `shader-f16`.
pub fn try_channel_scale_f32_gate(x: &Tensor, gate: &Tensor) -> Result<Option<Tensor>> {
    let (dt, dev) = (x.dtype(), x.device());
    if dev.is_cpu()
        || gate.device() != dev
        || !matches!(dt, CoreDType::F32 | CoreDType::F16)
        || gate.dtype() != CoreDType::F32
    {
        return Ok(None);
    }
    let Ok((b, c, h, w)) = x.dims4() else { return Ok(None) };
    if (gate.dims() != [b, c] && gate.dims() != [b, c, 1, 1]) || x.numel() == 0 {
        return Ok(None);
    }
    let track = folo_core::is_grad_enabled() && (x.requires_grad() || gate.requires_grad());
    let slots = if track { 5 } else { 3 };
    let Some(ctx) = ctx_ready(dev, slots, track && dt == CoreDType::F16) else { return Ok(None) };
    let out_bytes = elem(dt).buffer_bytes(x.numel()).core()?;
    let _p = profile::scope(|| format!("channel_scale_f32_gate {b}x{c}x{h}x{w} {dt:?}"));
    let out = with_dense_bufs(&[(x, dt), (gate, CoreDType::F32)], |bufs| {
        let out = ctx.alloc(out_bytes).core()?;
        vision::channel_scale_f32_gate(&ctx, bufs[0], bufs[1], out.raw(), [b, c, h, w], kdt(dt)).core()?;
        tensor_from_buffer(dev, dt, [b, c, h, w], out).map(Some)
    })?;
    match out {
        Some(y) if track => record_channel_scale(&ctx, x, gate, y).map(Some),
        out => Ok(out),
    }
}

/// Attach the backward of [`try_channel_scale_f32_gate`] to its result `y`. `x` and `gate` are dense.
fn record_channel_scale(ctx: &GpuContext, x: &Tensor, gate: &Tensor, y: Tensor) -> Result<Tensor> {
    const OP: &str = "channel_scale_f32_gate_bwd";
    let (dev, dt, (b, c, h, w)) = (x.device(), x.dtype(), x.dims4()?);
    let (need_x, need_gate) = (x.requires_grad(), gate.requires_grad());
    let (ctx, gate_shape, gate_saved) = (ctx.clone(), gate.shape().clone(), gate.detach());
    // Only the gate's gradient reads `x`.
    let x_saved = need_gate.then(|| x.detach());
    let saved = if need_gate { vec![x, gate] } else { vec![gate] };
    Tensor::custom_op_only_saved("channel_scale_gpu", &[x, gate], &saved, y, move |g| {
        let _ng = no_grad();
        let g = prep_grad_tensor(&ctx, g, dev, &[b, c, h, w], OP)?;
        // A root gradient may be wider than `x`: narrowing it before the products could overflow.
        let work = if g.dtype() == dt { dt } else { CoreDType::F32 };
        let (g, dy) = detached_dense_tensor(&ctx, dev, &g.to_dtype(work)?, OP)?;
        let Some(x_saved) = &x_saved else {
            let dx = try_channel_scale_f32_gate(&g, &gate_saved)?;
            let dx = dx.ok_or(Error::NotSupported { op: OP, backend: "wgpu" })?;
            return Ok(vec![Some(dx.to_dtype(dt)?), None]);
        };
        let (_x, xb) = detached_dense_tensor(&ctx, dev, &x_saved.to_dtype(work)?, OP)?;
        let gb = require_dense_buf(&gate_saved, OP)?;
        let dx = alloc_opt_min4(&ctx, need_x, work, b * c * h * w)?;
        let dg = alloc_opt_min4(&ctx, true, CoreDType::F32, b * c)?.expect("requested");
        let _p = profile::scope(|| format!("{OP} {b}x{c}x{h}x{w} {work:?}"));
        let (reads, dims) = ([&xb, &gb, &dy], [b, c, h, w]);
        vision::channel_scale_f32_gate_bwd(
            &ctx,
            reads,
            dx.as_ref().map(GpuBuffer::raw),
            dg.raw(),
            dims,
            kdt(work),
        )
        .core()?;
        Ok(vec![
            dx.map(|buf| tensor_from_buffer(dev, work, dims, buf)?.to_dtype(dt)).transpose()?,
            Some(tensor_from_buffer(dev, CoreDType::F32, gate_shape.clone(), dg)?),
        ])
    })
}

/// Single-dispatch differentiable `[B, 4·reg_max, H, W] -> [B, 8, H, W]` scale-invariant FDR localization
/// summary on GPU (`F32`/`F16` input, `out_dtype` `F32` or `F16`).
///
/// Under `!is_grad_enabled()` (or when `!box_logits.requires_grad()`), runs with zero autograd tape overhead
/// (`ForwardPlans`-compatible, including packed-half `F16` inputs without `shader-f16`). Under
/// `is_grad_enabled()`, saves only dense `box_logits` on the autograd tape and computes analytical gradients
/// in a single fused `fdr_summary_bwd` pass. Returns `Ok(None)` on CPU or when unsupported.
pub fn try_fdr_summary(box_logits: &Tensor, reg_max: usize, out_dtype: CoreDType) -> Result<Option<Tensor>> {
    const OP: &str = "fdr_summary";
    const OP_BWD: &str = "fdr_summary_bwd";

    let (in_dt, dev) = (box_logits.dtype(), box_logits.device());
    if dev.is_cpu()
        || reg_max < 2
        || !matches!(in_dt, CoreDType::F32 | CoreDType::F16)
        || !matches!(out_dtype, CoreDType::F32 | CoreDType::F16)
    {
        return Ok(None);
    }
    let Ok((b, c, h, w)) = box_logits.dims4() else { return Ok(None) };
    if reg_max.checked_mul(4) != Some(c) || b == 0 || h == 0 || w == 0 {
        return Ok(None);
    }
    let track = folo_core::is_grad_enabled() && box_logits.requires_grad();
    let Some(ctx) = ctx_ready(dev, if track { 3 } else { 2 }, false) else { return Ok(None) };
    let Some(pixels) = b.checked_mul(h).and_then(|n| n.checked_mul(w)) else { return Ok(None) };
    let (Some(in_elems), Some(out_elems)) = (pixels.checked_mul(c), pixels.checked_mul(8)) else {
        return Ok(None);
    };
    if in_elems.max(out_elems) > u32::MAX as usize {
        return Ok(None);
    }

    let has_f16 = ctx.caps().shader_f16;
    let work_in_dt = if track && !has_f16 { CoreDType::F32 } else { in_dt };
    let kernel_out_dt = if out_dtype == CoreDType::F16 && !has_f16 { CoreDType::F32 } else { out_dtype };
    let (Some(_), Some(out_bytes)) =
        (storage_bytes_fit(&ctx, work_in_dt, in_elems), storage_bytes_fit(&ctx, kernel_out_dt, out_elems))
    else {
        return Ok(None);
    };

    let x_cast = (track && work_in_dt != in_dt).then(|| box_logits.to_dtype(work_in_dt)).transpose()?;
    let x_ref = x_cast.as_ref().unwrap_or(box_logits);
    let (x_saved, x_buf) = detached_dense_tensor(&ctx, dev, x_ref, OP)?;
    let _p =
        profile::scope(|| format!("fdr_summary {b}x{reg_max}x{h}x{w} {work_in_dt:?}->{kernel_out_dt:?}"));
    let out_buf = ctx.alloc(out_bytes).core()?;
    vision::fdr_summary(&ctx, &x_buf, out_buf.raw(), [b, reg_max, h, w], kdt(work_in_dt), kdt(kernel_out_dt))
        .core()?;
    let mut out = tensor_from_buffer(dev, kernel_out_dt, [b, 8, h, w], out_buf)?;
    if track {
        let ctx_bwd = ctx.clone();
        out = Tensor::custom_op("fdr_summary_gpu", &[x_ref], out, move |g| {
            let g_work = prep_grad_tensor(&ctx_bwd, g, dev, &[b, 8, h, w], OP_BWD)?;
            let g_dt = g_work.dtype();
            let (_g_dense, g_buf) = detached_dense_tensor(&ctx_bwd, dev, &g_work, OP_BWD)?;
            let x_b = require_dense_buf(&x_saved, OP_BWD)?;
            let d_box = ctx_bwd.alloc(elem(work_in_dt).buffer_bytes(in_elems).core()?).core()?;
            let _p =
                profile::scope(|| format!("fdr_summary_bwd {b}x{reg_max}x{h}x{w} {work_in_dt:?}<-{g_dt:?}"));
            vision::fdr_summary_bwd(
                &ctx_bwd,
                &x_b,
                &g_buf,
                d_box.raw(),
                [b, reg_max, h, w],
                kdt(work_in_dt),
                kdt(g_dt),
            )
            .core()?;
            Ok(vec![Some(tensor_from_buffer(dev, work_in_dt, [b, c, h, w], d_box)?)])
        })?;
    }
    Ok(Some(if kernel_out_dt == out_dtype { out } else { out.to_dtype(out_dtype)? }))
}

/// Fused differentiable GPU `FdrStepFilm::apply`: computes
/// `Y[b, c, p] = cast(silu(f32(h[b, c, p]) * (1 + tanh(step_gamma[c])) + bias[c]))` in `h.dtype()`,
/// supporting independent `F32`/`F16` dtypes for `h`, `step_gamma`, and `bias`.
///
/// Works seamlessly under both `no_grad` (1 dispatch, zero tape overhead, `ForwardPlans`-compatible) and
/// `is_grad_enabled()` (saving only native-dtype `h`, `step_gamma`, `bias` with zero `[B, C, H, W]` `F32`
/// intermediates). Returns `Ok(None)` on CPU, when any operand is `F16` without `shader-f16`, or when
/// shapes/limits fall outside the kernel contract; returns `Err(DeviceMismatch)` when inputs are on
/// different devices.
pub fn try_fdr_film_silu(h: &Tensor, step_gamma: &Tensor, bias: &Tensor) -> Result<Option<Tensor>> {
    const OP: &str = "fdr_film_silu";
    const OP_BWD: &str = "fdr_film_silu_bwd";

    let dev = h.device();
    if dev.is_cpu() {
        return Ok(None);
    }
    check_device_eq(OP, dev, step_gamma.device())?;
    check_device_eq(OP, dev, bias.device())?;
    let (h_dt, g_dt, b_dt) = (h.dtype(), step_gamma.dtype(), bias.dtype());
    if [h_dt, g_dt, b_dt].iter().any(|dt| !matches!(dt, CoreDType::F32 | CoreDType::F16)) {
        return Ok(None);
    }
    let Ok((b, c, hh, ww)) = h.dims4() else { return Ok(None) };
    if step_gamma.dims() != [c] || bias.dims() != [c] {
        return Ok(None);
    }
    let any_f16 = [h_dt, g_dt, b_dt].contains(&CoreDType::F16);
    let track = folo_core::is_grad_enabled()
        && (h.requires_grad() || step_gamma.requires_grad() || bias.requires_grad());
    let Some(ctx) = ctx_ready(dev, if track { 6 } else { 4 }, any_f16) else { return Ok(None) };
    let Some(hw) = hh.checked_mul(ww) else { return Ok(None) };
    let Some(total) =
        b.checked_mul(c).and_then(|bc| bc.checked_mul(hw)).filter(|&n| n.max(c) <= u32::MAX as usize)
    else {
        return Ok(None);
    };
    let (Some(h_bytes), Some(_), Some(_)) = (
        storage_bytes_fit(&ctx, h_dt, total),
        storage_bytes_fit(&ctx, g_dt, c),
        storage_bytes_fit(&ctx, b_dt, c),
    ) else {
        return Ok(None);
    };
    if track && total > 0 {
        let plane_u = if hw.is_multiple_of(4) { hw / 4 } else { hw };
        let Some(part_bytes) = b
            .checked_mul(plane_u)
            .and_then(|m| c.checked_mul(vision::film_bwd_tiles(m)))
            .filter(|&wgs| wgs <= u32::MAX as usize)
            .and_then(|wgs| (wgs as u64).checked_mul(8))
        else {
            return Ok(None);
        };
        if !storage_fits(&ctx, part_bytes) {
            return Ok(None);
        }
    }

    let (h_saved, h_buf) = detached_dense_tensor(&ctx, dev, h, OP)?;
    let (g_saved, g_buf) = detached_dense_tensor(&ctx, dev, step_gamma, OP)?;
    let (b_saved, b_buf) = detached_dense_tensor(&ctx, dev, bias, OP)?;
    let _p = profile::scope(|| format!("fdr_film_silu_fwd {b}x{c}x{hh}x{ww} {h_dt:?}/{g_dt:?}/{b_dt:?}"));
    let y_buf = ctx.alloc(h_bytes.max(4)).core()?;
    if total > 0 {
        vision::fdr_film_silu_fwd(
            &ctx,
            &h_buf,
            &g_buf,
            &b_buf,
            y_buf.raw(),
            [b, c, hh, ww],
            [kdt(h_dt), kdt(g_dt), kdt(b_dt)],
        )
        .core()?;
    }
    let out = tensor_from_buffer(dev, h_dt, [b, c, hh, ww], y_buf)?;
    if !track {
        return Ok(Some(out));
    }

    let (need_h, need_g, need_b) = (h.requires_grad(), step_gamma.requires_grad(), bias.requires_grad());
    let ctx_bwd = ctx.clone();
    Tensor::custom_op("fdr_film_silu_gpu", &[h, step_gamma, bias], out, move |g| {
        let g_work = prep_grad_tensor(&ctx_bwd, g, dev, &[b, c, hh, ww], OP_BWD)?;
        let dy_dt = g_work.dtype();
        let (_dy_dense, dy_buf) = detached_dense_tensor(&ctx_bwd, dev, &g_work, OP_BWD)?;
        let (hb, gb, bb) = (
            require_dense_buf(&h_saved, OP_BWD)?,
            require_dense_buf(&g_saved, OP_BWD)?,
            require_dense_buf(&b_saved, OP_BWD)?,
        );
        let dh_buf = alloc_opt_min4(&ctx_bwd, need_h, h_dt, total)?;
        let dg_buf = alloc_opt_min4(&ctx_bwd, need_g, g_dt, c)?;
        let db_buf = alloc_opt_min4(&ctx_bwd, need_b, b_dt, c)?;
        let _p = profile::scope(|| {
            format!("fdr_film_silu_bwd {b}x{c}x{hh}x{ww} {h_dt:?}<-{dy_dt:?}/{g_dt:?}/{b_dt:?}")
        });
        vision::fdr_film_silu_bwd(
            &ctx_bwd,
            &hb,
            &dy_buf,
            &gb,
            &bb,
            dh_buf.as_ref().map(GpuBuffer::raw),
            dg_buf.as_ref().map(GpuBuffer::raw),
            db_buf.as_ref().map(GpuBuffer::raw),
            [b, c, hh, ww],
            [kdt(h_dt), kdt(dy_dt), kdt(g_dt), kdt(b_dt)],
        )
        .core()?;
        Ok(vec![
            dh_buf.map(|buf| tensor_from_buffer(dev, h_dt, [b, c, hh, ww], buf)).transpose()?,
            dg_buf.map(|buf| tensor_from_buffer(dev, g_dt, [c], buf)).transpose()?,
            db_buf.map(|buf| tensor_from_buffer(dev, b_dt, [c], buf)).transpose()?,
        ])
    })
    .map(Some)
}

/// Single-dispatch candidate-first `1×1` pointwise conv + optional residual add evaluated only at active
/// sites `sites: U32 [B, 1 + cap]`, returning `[B, C_out, cap]`.
///
/// When `base` is `Some((t, false))`, `t` is `[B, C_out, H, W]` indexed at `sites[b, 1 + s]`.
/// When `base` is `Some((t, true))`, `t` is `[B, C_out, cap]` indexed at `s`.
pub fn try_conv1x1_sites_add(
    x: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    base: Option<(&Tensor, bool)>,
    sites: &Tensor,
) -> Result<Option<Tensor>> {
    let (dt, dev) = (x.dtype(), x.device());
    if folo_core::is_grad_enabled()
        || dev.is_cpu()
        || !matches!(dt, CoreDType::F32 | CoreDType::F16)
        || weight.device() != dev
        || weight.dtype() != dt
        || sites.device() != dev
        || sites.dtype() != CoreDType::U32
        || bias.is_some_and(|t| t.device() != dev || t.dtype() != dt)
        || base.is_some_and(|(t, _)| t.device() != dev || t.dtype() != dt)
    {
        return Ok(None);
    }
    let (Ok((b, c_in, h, w)), Ok((c_out, w_ci, kh, kw))) = (x.dims4(), weight.dims4()) else {
        return Ok(None);
    };
    let [sb, s1] = *sites.dims() else { return Ok(None) };
    let cap = s1.saturating_sub(1);
    if w_ci != c_in || kh != 1 || kw != 1 || sb != b || cap == 0 || b == 0 || h == 0 || w == 0 {
        return Ok(None);
    }
    if bias.is_some_and(|bi| bi.dims() != [c_out]) {
        return Ok(None);
    }
    let base_mode = match base {
        None => SitesBaseMode::None,
        Some((t, false)) if t.dims() == [b, c_out, h, w] => SitesBaseMode::Map,
        Some((t, true)) if t.dims() == [b, c_out, cap] => SitesBaseMode::Sites,
        Some(_) => return Ok(None),
    };
    let Some(ctx) = ctx_ready(dev, 6, false) else { return Ok(None) };
    let (Some(hw), Some(out_elems)) =
        (h.checked_mul(w), b.checked_mul(c_out).and_then(|n| n.checked_mul(cap)))
    else {
        return Ok(None);
    };
    let out_bytes = elem(dt).buffer_bytes(out_elems).core()?;
    let mut inputs = [(x, dt), (weight, dt), (sites, CoreDType::U32), (x, dt), (x, dt)];
    let mut n_in = 3usize;
    let bias_idx = bias.map(|t| {
        let i = n_in;
        inputs[i] = (t, dt);
        n_in += 1;
        i
    });
    let base_idx = base.map(|(t, _)| {
        let i = n_in;
        inputs[i] = (t, dt);
        n_in += 1;
        i
    });
    let _p = profile::scope(|| format!("conv1x1_sites_add {b}x{c_in}->{c_out} cap={cap} {dt:?}"));
    with_dense_bufs(&inputs[..n_in], |bufs| {
        let out = ctx.alloc(out_bytes).core()?;
        vision::conv1x1_sites_add(
            &ctx,
            bufs[0],
            bufs[1],
            bias_idx.map(|i| bufs[i]),
            base_idx.map(|i| bufs[i]),
            base_mode,
            bufs[2],
            out.raw(),
            [b, c_in, c_out, hw, cap],
            kdt(dt),
        )
        .core()?;
        tensor_from_buffer(dev, dt, [b, c_out, cap], out).map(Some)
    })
}
