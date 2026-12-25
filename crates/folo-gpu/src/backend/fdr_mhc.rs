//! FOLO v2 Looped-FDR and Birkhoff mHC GPU op wrappers (`try_channel_scale_f32_gate`,
//! differentiable `try_fdr_summary`, differentiable `try_fdr_film_silu`, and `try_conv1x1_sites_add`).

use folo_core::{DType as CoreDType, Device, Error, Result, Shape, Tensor, no_grad};

use super::convert::{Core, elem, kdt, strided_of};
use super::vision::storage_fits;
use super::{BACKEND_NAME, dense_buffer, raw_storage_buf, tensor_from_buffer};
use crate::context::GpuContext;
use crate::kernels::strided;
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
    let ts: Vec<&Tensor> = inputs.iter().map(|&(t, _)| t).collect();
    match Tensor::try_with_views(&ts, |views| {
        let mut bufs = Vec::with_capacity(views.len());
        for (v, &(_, want_dt)) in views.iter().zip(inputs) {
            if !v.layout.is_contiguous()
                || v.layout.offset() != 0
                || v.storage.dtype() != want_dt
                || !v.layout.fits(v.storage.len())
            {
                return Ok(None);
            }
            let Some(buf) = raw_storage_buf(v.storage) else {
                return Ok(None);
            };
            bufs.push(buf);
        }
        f(&bufs)
    }) {
        Some(res) => res,
        None => Ok(None),
    }
}

/// Returns a dense (contiguous, offset-0) detached GPU tensor and its `wgpu::Buffer`, zero-copy when
/// `t` is already dense or gathered via `strided::gather_strided` otherwise.
fn dense_gpu_tensor(
    ctx: &GpuContext,
    dev: Device,
    t: &Tensor,
    op: &'static str,
) -> Result<(Tensor, wgpu::Buffer)> {
    if let Some(buf) = dense_buffer(t) {
        return Ok((t.detach(), buf));
    }
    let dt = t.dtype();
    let buf = t.with_view(|v| -> Result<GpuBuffer> {
        let src = raw_storage_buf(v.storage).ok_or(Error::NotSupported { op, backend: BACKEND_NAME })?;
        if !v.layout.fits(v.storage.len()) {
            return Err(Error::InvalidShape {
                op,
                shape: v.layout.shape().clone(),
                msg: "layout reaches outside its storage".into(),
            });
        }
        let n = v.layout.numel();
        let dense = ctx.alloc(elem(dt).buffer_bytes(n).core()?.max(4)).core()?;
        if n > 0 {
            strided::gather_strided(ctx, elem(dt), src, &strided_of(v.layout), dense.raw()).core()?;
        }
        Ok(dense)
    })?;
    let raw = buf.raw().clone();
    let dense_t = tensor_from_buffer(dev, dt, t.shape().clone(), buf)?;
    Ok((dense_t, raw))
}

fn prep_grad_tensor(
    ctx: &GpuContext,
    g: &Tensor,
    dev: Device,
    expected: &[usize],
    op: &'static str,
) -> Result<Tensor> {
    if g.device() != dev {
        return Err(Error::DeviceMismatch { op, lhs: dev, rhs: g.device() });
    }
    if g.dims() != expected {
        return Err(Error::ShapeMismatch { op, lhs: Shape::new(expected), rhs: g.shape().clone() });
    }
    match g.dtype() {
        CoreDType::F32 => Ok(g.detach()),
        CoreDType::F16 if ctx.caps().shader_f16 => Ok(g.detach()),
        CoreDType::F16 => {
            let _ng = no_grad();
            g.detach().to_dtype(CoreDType::F32)
        }
        other => Err(Error::UnsupportedDType { op, dtype: other }),
    }
}

/// Single-dispatch per-`(batch, channel)` `F32` gate scaling over a contiguous NCHW GPU tensor (`F32` or
/// `F16`, computing `cast(f32(x[b, c, p]) * gate[b, c])`). Returns `Ok(None)` when recording gradients, on
/// CPU, or for unsupported dtypes/layouts.
pub fn try_channel_scale_f32_gate(x: &Tensor, gate: &Tensor) -> Result<Option<Tensor>> {
    let dt = x.dtype();
    let dev = x.device();
    if folo_core::is_grad_enabled()
        || dev.is_cpu()
        || gate.device() != dev
        || !matches!(dt, CoreDType::F32 | CoreDType::F16)
        || gate.dtype() != CoreDType::F32
    {
        return Ok(None);
    }
    let Ok((b, c, h, w)) = x.dims4() else {
        return Ok(None);
    };
    let g_dims = gate.dims();
    if (g_dims != [b, c] && g_dims != [b, c, 1, 1]) || x.numel() == 0 {
        return Ok(None);
    }
    let Some(ctx) = super::context_for(dev) else {
        return Ok(None);
    };
    if ctx.caps().max_storage_buffers < 3 {
        return Ok(None);
    }
    let out_bytes = elem(dt).buffer_bytes(x.numel()).core()?;
    let _p = profile::scope(|| format!("channel_scale_f32_gate {b}x{c}x{h}x{w} {dt:?}"));
    with_dense_bufs(&[(x, dt), (gate, CoreDType::F32)], |bufs| {
        let out = ctx.alloc(out_bytes).core()?;
        vision::channel_scale_f32_gate(&ctx, bufs[0], bufs[1], out.raw(), [b, c, h, w], kdt(dt)).core()?;
        tensor_from_buffer(dev, dt, [b, c, h, w], out).map(Some)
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

    let in_dt = box_logits.dtype();
    let dev = box_logits.device();
    if dev.is_cpu()
        || reg_max < 2
        || !matches!(in_dt, CoreDType::F32 | CoreDType::F16)
        || !matches!(out_dtype, CoreDType::F32 | CoreDType::F16)
    {
        return Ok(None);
    }
    let Ok((b, c, h, w)) = box_logits.dims4() else {
        return Ok(None);
    };
    if reg_max.checked_mul(4) != Some(c) || b == 0 || h == 0 || w == 0 {
        return Ok(None);
    }
    let Some(ctx) = super::context_for(dev) else {
        return Ok(None);
    };
    let track = folo_core::is_grad_enabled() && box_logits.requires_grad();
    if ctx.caps().max_storage_buffers < if track { 3 } else { 2 } {
        return Ok(None);
    }
    let Some(pixels) = b.checked_mul(h).and_then(|n| n.checked_mul(w)) else {
        return Ok(None);
    };
    let (Some(in_elems), Some(out_elems)) = (pixels.checked_mul(c), pixels.checked_mul(8)) else {
        return Ok(None);
    };
    if in_elems.max(out_elems) > u32::MAX as usize {
        return Ok(None);
    }

    let has_f16 = ctx.caps().shader_f16;
    let work_in_dt = if track && !has_f16 { CoreDType::F32 } else { in_dt };
    let kernel_out_dt = if out_dtype == CoreDType::F16 && !has_f16 { CoreDType::F32 } else { out_dtype };
    let (Ok(in_bytes), Ok(out_bytes)) =
        (elem(work_in_dt).buffer_bytes(in_elems), elem(kernel_out_dt).buffer_bytes(out_elems))
    else {
        return Ok(None);
    };
    if !storage_fits(&ctx, in_bytes) || !storage_fits(&ctx, out_bytes) {
        return Ok(None);
    }

    if !track {
        let _p =
            profile::scope(|| format!("fdr_summary {b}x{reg_max}x{h}x{w} {work_in_dt:?}->{kernel_out_dt:?}"));
        let (_x_dense, x_buf) = dense_gpu_tensor(&ctx, dev, box_logits, OP)?;
        let out = ctx.alloc(out_bytes).core()?;
        vision::fdr_summary(&ctx, &x_buf, out.raw(), [b, reg_max, h, w], kdt(work_in_dt), kdt(kernel_out_dt))
            .core()?;
        let t = tensor_from_buffer(dev, kernel_out_dt, [b, 8, h, w], out)?;
        return if kernel_out_dt == out_dtype { Ok(Some(t)) } else { Ok(Some(t.to_dtype(out_dtype)?)) };
    }

    let x_in = if work_in_dt == in_dt { box_logits.clone() } else { box_logits.to_dtype(work_in_dt)? };
    let (x_saved, x_buf) = dense_gpu_tensor(&ctx, dev, &x_in, OP)?;
    let _p =
        profile::scope(|| format!("fdr_summary {b}x{reg_max}x{h}x{w} {work_in_dt:?}->{kernel_out_dt:?}"));
    let out_buf = ctx.alloc(out_bytes).core()?;
    vision::fdr_summary(&ctx, &x_buf, out_buf.raw(), [b, reg_max, h, w], kdt(work_in_dt), kdt(kernel_out_dt))
        .core()?;
    let out = tensor_from_buffer(dev, kernel_out_dt, [b, 8, h, w], out_buf)?;

    let ctx_bwd = ctx.clone();
    let tracked = Tensor::custom_op("fdr_summary_gpu", &[&x_in], out, move |g| {
        let g_work = prep_grad_tensor(&ctx_bwd, g, dev, &[b, 8, h, w], OP_BWD)?;
        let g_dt = g_work.dtype();
        let (_g_dense, g_buf) = dense_gpu_tensor(&ctx_bwd, dev, &g_work, OP_BWD)?;
        let x_b = dense_buffer(&x_saved).ok_or(Error::NotSupported { op: OP_BWD, backend: BACKEND_NAME })?;
        let d_box = ctx_bwd.alloc(elem(work_in_dt).buffer_bytes(in_elems).core()?).core()?;
        let _p = profile::scope(|| format!("fdr_summary_bwd {b}x{reg_max}x{h}x{w} {work_in_dt:?}<-{g_dt:?}"));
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
    if kernel_out_dt == out_dtype { Ok(Some(tracked)) } else { Ok(Some(tracked.to_dtype(out_dtype)?)) }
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
    if step_gamma.device() != dev {
        return Err(Error::DeviceMismatch { op: OP, lhs: dev, rhs: step_gamma.device() });
    }
    if bias.device() != dev {
        return Err(Error::DeviceMismatch { op: OP, lhs: dev, rhs: bias.device() });
    }
    let (h_dt, g_dt, b_dt) = (h.dtype(), step_gamma.dtype(), bias.dtype());
    if !matches!(h_dt, CoreDType::F32 | CoreDType::F16)
        || !matches!(g_dt, CoreDType::F32 | CoreDType::F16)
        || !matches!(b_dt, CoreDType::F32 | CoreDType::F16)
    {
        return Ok(None);
    }
    let Ok((b, c, hh, ww)) = h.dims4() else {
        return Ok(None);
    };
    if step_gamma.dims() != [c] || bias.dims() != [c] {
        return Ok(None);
    }
    let Some(ctx) = super::context_for(dev) else {
        return Ok(None);
    };
    let any_f16 = h_dt == CoreDType::F16 || g_dt == CoreDType::F16 || b_dt == CoreDType::F16;
    if any_f16 && !ctx.caps().shader_f16 {
        return Ok(None);
    }
    let track = folo_core::is_grad_enabled()
        && (h.requires_grad() || step_gamma.requires_grad() || bias.requires_grad());
    if ctx.caps().max_storage_buffers < if track { 6 } else { 4 } {
        return Ok(None);
    }
    let Some(hw) = hh.checked_mul(ww) else {
        return Ok(None);
    };
    let Some(total) = b.checked_mul(c).and_then(|bc| bc.checked_mul(hw)) else {
        return Ok(None);
    };
    if total.max(c) > u32::MAX as usize {
        return Ok(None);
    }
    let (Ok(h_bytes), Ok(g_bytes), Ok(b_bytes)) =
        (elem(h_dt).buffer_bytes(total), elem(g_dt).buffer_bytes(c), elem(b_dt).buffer_bytes(c))
    else {
        return Ok(None);
    };
    if !storage_fits(&ctx, h_bytes) || !storage_fits(&ctx, g_bytes) || !storage_fits(&ctx, b_bytes) {
        return Ok(None);
    }
    if track && total > 0 {
        let plane_u = if hw.is_multiple_of(4) { hw / 4 } else { hw };
        let Some(m_units) = b.checked_mul(plane_u) else {
            return Ok(None);
        };
        let n_tiles = vision::film_bwd_tiles(m_units);
        let Some(total_wgs) = c.checked_mul(n_tiles) else {
            return Ok(None);
        };
        let Some(part_bytes) = (total_wgs as u64).checked_mul(8) else {
            return Ok(None);
        };
        if total_wgs > u32::MAX as usize || !storage_fits(&ctx, part_bytes) {
            return Ok(None);
        }
    }

    let (h_saved, h_buf) = dense_gpu_tensor(&ctx, dev, h, OP)?;
    let (g_saved, g_buf) = dense_gpu_tensor(&ctx, dev, step_gamma, OP)?;
    let (b_saved, b_buf) = dense_gpu_tensor(&ctx, dev, bias, OP)?;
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
        let (_dy_dense, dy_buf) = dense_gpu_tensor(&ctx_bwd, dev, &g_work, OP_BWD)?;
        let hb = dense_buffer(&h_saved).ok_or(Error::NotSupported { op: OP_BWD, backend: BACKEND_NAME })?;
        let gb = dense_buffer(&g_saved).ok_or(Error::NotSupported { op: OP_BWD, backend: BACKEND_NAME })?;
        let bb = dense_buffer(&b_saved).ok_or(Error::NotSupported { op: OP_BWD, backend: BACKEND_NAME })?;

        let dh_buf = if need_h {
            Some(ctx_bwd.alloc(elem(h_dt).buffer_bytes(total).core()?.max(4)).core()?)
        } else {
            None
        };
        let dg_buf = if need_g {
            Some(ctx_bwd.alloc(elem(g_dt).buffer_bytes(c).core()?.max(4)).core()?)
        } else {
            None
        };
        let db_buf = if need_b {
            Some(ctx_bwd.alloc(elem(b_dt).buffer_bytes(c).core()?.max(4)).core()?)
        } else {
            None
        };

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
    let dt = x.dtype();
    let dev = x.device();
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
    let [sb, s1] = *sites.dims() else {
        return Ok(None);
    };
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
    let Some(ctx) = super::context_for(dev) else {
        return Ok(None);
    };
    if ctx.caps().max_storage_buffers < 6 {
        return Ok(None);
    }
    let (Some(hw), Some(out_elems)) =
        (h.checked_mul(w), b.checked_mul(c_out).and_then(|n| n.checked_mul(cap)))
    else {
        return Ok(None);
    };
    let out_bytes = elem(dt).buffer_bytes(out_elems).core()?;
    let mut inputs = Vec::with_capacity(5);
    inputs.push((x, dt));
    inputs.push((weight, dt));
    inputs.push((sites, CoreDType::U32));
    let bias_idx = bias.map(|t| {
        let i = inputs.len();
        inputs.push((t, dt));
        i
    });
    let base_idx = base.map(|(t, _)| {
        let i = inputs.len();
        inputs.push((t, dt));
        i
    });
    let _p = profile::scope(|| format!("conv1x1_sites_add {b}x{c_in}->{c_out} cap={cap} {dt:?}"));
    with_dense_bufs(&inputs, |bufs| {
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
