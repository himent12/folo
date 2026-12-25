//! Fused GPU autograd entry points for FOLO v2 `WsQARepConv3x3::effective_weight` weight-space folding
//! (`try_ws_repconv_fold`, `ws_repconv_fold`).

use folo_core::{DType as CoreDType, Error, Result, Shape, Tensor, no_grad};

use super::convert::{Core, elem, kdt, strided_of};
use super::vision::storage_fits;
use super::{BACKEND_NAME, context_for, dense_buffer, raw_storage_buf, tensor_from_buffer};
use crate::kernels::{strided, vision};
use crate::pool::GpuBuffer;
use crate::profile;

enum DenseBuf {
    Existing(wgpu::Buffer),
    Gather(GpuBuffer),
}

impl DenseBuf {
    fn raw(&self) -> &wgpu::Buffer {
        match self {
            Self::Existing(b) => b,
            Self::Gather(b) => b.raw(),
        }
    }
}

fn check_shape_eq(op: &'static str, expected: &[usize], actual: &Shape) -> Result<()> {
    if actual.dims() != expected {
        return Err(Error::ShapeMismatch { op, lhs: Shape::new(expected), rhs: actual.clone() });
    }
    Ok(())
}

/// Fused GPU weight-space folding for `WsQARepConv3x3::effective_weight`:
/// computes `w3x3 + pad(w1x3) + pad(w3x1) + pad(w1x1) + diag_3x3(gamma_id)` in a single WGSL
/// dispatch (`ws_repconv_fold_fwd`) with a stateless 1-dispatch backward (`ws_repconv_fold_bwd`,
/// zero saved tensors on the autograd tape, zero-copy `dw3x3`).
///
/// Returns `Ok(None)` when inputs are not on a registered `folo-gpu` device, when `dtype == F16`
/// without `shader-f16`, when `dtype` is not `F32`/`F16`, when the adapter has fewer than 6
/// storage buffers per stage, when `co * ci * 9 > u32::MAX`, or when buffers exceed the adapter's
/// storage binding limit. Returns `Err(...)` on device, dtype, or shape mismatches between inputs.
pub fn try_ws_repconv_fold(
    w3x3: &Tensor,
    w1x3: &Tensor,
    w3x1: &Tensor,
    w1x1: &Tensor,
    gamma_id: Option<&Tensor>,
) -> Result<Option<Tensor>> {
    const OP: &str = "ws_repconv_fold";
    const OP_BWD: &str = "ws_repconv_fold_bwd";

    let dev = w3x3.device();
    if dev.is_cpu() {
        return Ok(None);
    }
    let dt = w3x3.dtype();
    for t in [w1x3, w3x1, w1x1].into_iter().chain(gamma_id) {
        if t.device() != dev {
            return Err(Error::DeviceMismatch { op: OP, lhs: dev, rhs: t.device() });
        }
        if t.dtype() != dt {
            return Err(Error::DTypeMismatch { op: OP, expected: dt, got: t.dtype() });
        }
    }
    let (co, ci, kh, kw) = w3x3.dims4().map_err(|_| Error::InvalidShape {
        op: OP,
        shape: w3x3.shape().clone(),
        msg: "expected w3x3 shape [co, ci, 3, 3]".into(),
    })?;
    if kh != 3 || kw != 3 {
        return Err(Error::InvalidShape {
            op: OP,
            shape: w3x3.shape().clone(),
            msg: format!("expected w3x3 kernel [3, 3], got [{kh}, {kw}]"),
        });
    }
    check_shape_eq(OP, &[co, ci, 1, 3], w1x3.shape())?;
    check_shape_eq(OP, &[co, ci, 3, 1], w3x1.shape())?;
    check_shape_eq(OP, &[co, ci, 1, 1], w1x1.shape())?;
    if let Some(g) = gamma_id {
        if co != ci {
            return Err(Error::InvalidShape {
                op: OP,
                shape: g.shape().clone(),
                msg: format!("gamma_id requires co == ci (got co={co}, ci={ci})"),
            });
        }
        check_shape_eq(OP, &[co], g.shape())?;
    }

    if !matches!(dt, CoreDType::F32 | CoreDType::F16) {
        return Ok(None);
    }
    let Some(ctx) = context_for(dev) else {
        return Ok(None);
    };
    if ctx.caps().max_storage_buffers < 6 || (dt == CoreDType::F16 && !ctx.caps().shader_f16) {
        return Ok(None);
    }
    let Some(pairs) = co.checked_mul(ci) else {
        return Ok(None);
    };
    let Some(elems_3x3) = pairs.checked_mul(9) else {
        return Ok(None);
    };
    if elems_3x3 > u32::MAX as usize {
        return Ok(None);
    }
    let Ok(out_bytes) = elem(dt).buffer_bytes(elems_3x3) else {
        return Ok(None);
    };
    if !storage_fits(&ctx, out_bytes) {
        return Ok(None);
    }

    let has_gamma_id = gamma_id.is_some();
    let k_dtype = kdt(dt);
    let mut inputs: Vec<&Tensor> = Vec::with_capacity(4 + usize::from(has_gamma_id));
    inputs.extend([w3x3, w1x3, w3x1, w1x1]);
    if let Some(g) = gamma_id {
        inputs.push(g);
    }

    let _p = profile::scope(|| format!("ws_repconv_fold_fwd {co}x{ci} gid={} {dt:?}", has_gamma_id as u8));
    let out_buf = Tensor::with_views(&inputs, |views| -> Result<GpuBuffer> {
        let mut bufs = Vec::with_capacity(views.len());
        for v in views {
            let src =
                raw_storage_buf(v.storage).ok_or(Error::NotSupported { op: OP, backend: BACKEND_NAME })?;
            if !v.layout.fits(v.storage.len()) {
                return Err(Error::InvalidShape {
                    op: OP,
                    shape: v.layout.shape().clone(),
                    msg: "layout reaches outside its storage".into(),
                });
            }
            if (v.layout.is_contiguous() && v.layout.offset() == 0) || v.layout.numel() == 0 {
                bufs.push(DenseBuf::Existing(src.clone()));
            } else {
                let gbuf = ctx.alloc(elem(dt).buffer_bytes(v.layout.numel()).core()?.max(4)).core()?;
                strided::gather_strided(&ctx, elem(dt), src, &strided_of(v.layout), gbuf.raw()).core()?;
                bufs.push(DenseBuf::Gather(gbuf));
            }
        }
        let out = ctx.alloc(out_bytes.max(4)).core()?;
        if pairs > 0 {
            vision::ws_repconv_fold_fwd(
                &ctx,
                bufs[0].raw(),
                bufs[1].raw(),
                bufs[2].raw(),
                bufs[3].raw(),
                bufs.get(4).map(DenseBuf::raw),
                out.raw(),
                [co, ci],
                k_dtype,
            )
            .core()?;
        }
        Ok(out)
    })?;
    let out = tensor_from_buffer(dev, dt, [co, ci, 3, 3], out_buf)?;

    let need_w3x3 = w3x3.requires_grad();
    let need_sub = w1x3.requires_grad()
        || w3x1.requires_grad()
        || w1x1.requires_grad()
        || gamma_id.is_some_and(Tensor::requires_grad);

    Tensor::custom_op_no_saved("ws_repconv_fold", &inputs, out, move |g| {
        if g.device() != dev {
            return Err(Error::DeviceMismatch { op: OP_BWD, lhs: dev, rhs: g.device() });
        }
        check_shape_eq(OP_BWD, &[co, ci, 3, 3], g.shape())?;
        let g_dt = if g.dtype() == dt {
            g.detach()
        } else {
            let _ng = no_grad();
            g.detach().to_dtype(dt)?
        };
        if !need_sub {
            let mut grads = Vec::with_capacity(4 + usize::from(has_gamma_id));
            grads.push(need_w3x3.then_some(g_dt));
            grads.resize_with(4 + usize::from(has_gamma_id), || None);
            return Ok(grads);
        }
        let (g_dense, g_buf) = match dense_buffer(&g_dt) {
            Some(buf) => (g_dt, buf),
            None => {
                let buf = g_dt.with_view(|v| -> Result<GpuBuffer> {
                    let src = raw_storage_buf(v.storage)
                        .ok_or(Error::NotSupported { op: OP_BWD, backend: BACKEND_NAME })?;
                    if !v.layout.fits(v.storage.len()) {
                        return Err(Error::InvalidShape {
                            op: OP_BWD,
                            shape: v.layout.shape().clone(),
                            msg: "layout reaches outside its storage".into(),
                        });
                    }
                    let dense = ctx.alloc(elem(dt).buffer_bytes(v.layout.numel()).core()?.max(4)).core()?;
                    if v.layout.numel() > 0 {
                        strided::gather_strided(&ctx, elem(dt), src, &strided_of(v.layout), dense.raw())
                            .core()?;
                    }
                    Ok(dense)
                })?;
                let raw = buf.raw().clone();
                let t = tensor_from_buffer(dev, dt, [co, ci, 3, 3], buf)?;
                (t, raw)
            }
        };
        let elems_3 = pairs * 3;
        let b_1x3 = ctx.alloc(elem(dt).buffer_bytes(elems_3).core()?.max(4)).core()?;
        let b_3x1 = ctx.alloc(elem(dt).buffer_bytes(elems_3).core()?.max(4)).core()?;
        let b_1x1 = ctx.alloc(elem(dt).buffer_bytes(pairs).core()?.max(4)).core()?;
        let b_gid = if has_gamma_id {
            Some(ctx.alloc(elem(dt).buffer_bytes(co).core()?.max(4)).core()?)
        } else {
            None
        };
        let _p =
            profile::scope(|| format!("ws_repconv_fold_bwd {co}x{ci} gid={} {dt:?}", has_gamma_id as u8));
        if pairs > 0 {
            vision::ws_repconv_fold_bwd(
                &ctx,
                &g_buf,
                b_1x3.raw(),
                b_3x1.raw(),
                b_1x1.raw(),
                b_gid.as_ref().map(GpuBuffer::raw),
                [co, ci],
                k_dtype,
            )
            .core()?;
        }
        let mut grads = Vec::with_capacity(4 + usize::from(has_gamma_id));
        grads.extend([
            need_w3x3.then_some(g_dense),
            Some(tensor_from_buffer(dev, dt, [co, ci, 1, 3], b_1x3)?),
            Some(tensor_from_buffer(dev, dt, [co, ci, 3, 1], b_3x1)?),
            Some(tensor_from_buffer(dev, dt, [co, ci, 1, 1], b_1x1)?),
        ]);
        if let Some(bg) = b_gid {
            grads.push(Some(tensor_from_buffer(dev, dt, [co], bg)?));
        }
        Ok(grads)
    })
    .map(Some)
}

/// Like [`try_ws_repconv_fold`], returning `Err(Error::NotSupported)` when the GPU kernel cannot run.
pub fn ws_repconv_fold(
    w3x3: &Tensor,
    w1x3: &Tensor,
    w3x1: &Tensor,
    w1x1: &Tensor,
    gamma_id: Option<&Tensor>,
) -> Result<Tensor> {
    try_ws_repconv_fold(w3x3, w1x3, w3x1, w1x1, gamma_id)?
        .ok_or(Error::NotSupported { op: "ws_repconv_fold", backend: BACKEND_NAME })
}
