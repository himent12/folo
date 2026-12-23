//! FOLO v2 Looped-FDR and Birkhoff mHC GPU inference op wrappers (`try_channel_scale_f32_gate`,
//! `try_fdr_summary`, `try_conv1x1_sites_add`).

use folo_core::{DType as CoreDType, Result};

use super::convert::{Core, elem, kdt};
use crate::kernels::vision::{self, SitesBaseMode};
use crate::profile;

/// Acquire deduplicated non-blocking storage read guards across `inputs`, verify each tensor is dense
/// (`contiguous`, `offset == 0`, fits storage, matches expected dtype) with a live `wgpu::Buffer`, and
/// invoke `f` while all input storage read guards remain held across GPU dispatch. Returns `Ok(None)`
/// immediately if any input storage is write-locked or does not match the dense contract.
fn with_dense_bufs<R>(
    inputs: &[(&folo_core::Tensor, CoreDType)],
    f: impl FnOnce(&[&wgpu::Buffer]) -> Result<Option<R>>,
) -> Result<Option<R>> {
    let ts: Vec<&folo_core::Tensor> = inputs.iter().map(|&(t, _)| t).collect();
    match folo_core::Tensor::try_with_views(&ts, |views| {
        let mut bufs = Vec::with_capacity(views.len());
        for (v, &(_, want_dt)) in views.iter().zip(inputs) {
            if !v.layout.is_contiguous()
                || v.layout.offset() != 0
                || v.storage.dtype() != want_dt
                || !v.layout.fits(v.storage.len())
            {
                return Ok(None);
            }
            let Some(buf) = super::raw_storage_buf(v.storage) else {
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

/// Single-dispatch per-`(batch, channel)` `F32` gate scaling over a contiguous NCHW GPU tensor (`F32` or
/// `F16`, computing `cast(f32(x[b, c, p]) * gate[b, c])`). Returns `Ok(None)` when recording gradients, on
/// CPU, or for unsupported dtypes/layouts.
pub fn try_channel_scale_f32_gate(
    x: &folo_core::Tensor,
    gate: &folo_core::Tensor,
) -> Result<Option<folo_core::Tensor>> {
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
        super::tensor_from_buffer(dev, dt, [b, c, h, w], out).map(Some)
    })
}

/// Single-dispatch `[B, 4·reg_max, H, W] -> [B, 8, H, W]` scale-invariant FDR localization summary on GPU
/// (`F32`/`F16` input, `out_dtype` `F32` or native `F16`). Returns `Ok(None)` when recording gradients, on
/// CPU, or when unsupported.
pub fn try_fdr_summary(
    box_logits: &folo_core::Tensor,
    reg_max: usize,
    out_dtype: CoreDType,
) -> Result<Option<folo_core::Tensor>> {
    let in_dt = box_logits.dtype();
    let dev = box_logits.device();
    if folo_core::is_grad_enabled()
        || dev.is_cpu()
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
    if ctx.caps().max_storage_buffers < 2 {
        return Ok(None);
    }
    let Some(out_elems) = b.checked_mul(8).and_then(|n| n.checked_mul(h)).and_then(|n| n.checked_mul(w))
    else {
        return Ok(None);
    };
    let kernel_out_dt =
        if out_dtype == CoreDType::F16 && !ctx.caps().shader_f16 { CoreDType::F32 } else { out_dtype };
    let out_bytes = elem(kernel_out_dt).buffer_bytes(out_elems).core()?;
    let _p = profile::scope(|| format!("fdr_summary {b}x{reg_max}x{h}x{w} {in_dt:?}->{kernel_out_dt:?}"));
    let Some(t) = with_dense_bufs(&[(box_logits, in_dt)], |bufs| {
        let out = ctx.alloc(out_bytes).core()?;
        vision::fdr_summary(&ctx, bufs[0], out.raw(), [b, reg_max, h, w], kdt(in_dt), kdt(kernel_out_dt))
            .core()?;
        super::tensor_from_buffer(dev, kernel_out_dt, [b, 8, h, w], out).map(Some)
    })?
    else {
        return Ok(None);
    };
    if kernel_out_dt == out_dtype { Ok(Some(t)) } else { Ok(Some(t.to_dtype(out_dtype)?)) }
}

/// Single-dispatch candidate-first `1×1` pointwise conv + optional residual add evaluated only at active
/// sites `sites: U32 [B, 1 + cap]`, returning `[B, C_out, cap]`.
///
/// When `base` is `Some((t, false))`, `t` is `[B, C_out, H, W]` indexed at `sites[b, 1 + s]`.
/// When `base` is `Some((t, true))`, `t` is `[B, C_out, cap]` indexed at `s`.
pub fn try_conv1x1_sites_add(
    x: &folo_core::Tensor,
    weight: &folo_core::Tensor,
    bias: Option<&folo_core::Tensor>,
    base: Option<(&folo_core::Tensor, bool)>,
    sites: &folo_core::Tensor,
) -> Result<Option<folo_core::Tensor>> {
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
        super::tensor_from_buffer(dev, dt, [b, c_out, cap], out).map(Some)
    })
}
