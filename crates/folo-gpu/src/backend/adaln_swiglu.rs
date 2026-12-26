//! Fused `LayerNorm + AdaLN` and `SwiGLU` / `SwiGLU-split` backend hooks for [`GpuBackend`].

use folo_core::backend::View;
use folo_core::{DType as CoreDType, Error, Result, Shape, Storage};

use super::GpuBackend;
use super::convert::{Core, kdt};
use super::norm::{
    check_f32_stats, check_matching_grad, check_norm_float, check_norm_param_dtype, check_norm_views,
    dense_param,
};
use super::storage::Dense;
use super::validate::{check_dtype_eq, check_eps, check_min_storage_buffers, check_same_shape};
use crate::kernels::{layer_norm, swiglu};
use crate::profile;

fn is_adaln_shape(p_dims: &[usize], x_dims: &[usize]) -> bool {
    let (b, d) = (x_dims[0], x_dims[x_dims.len() - 1]);
    if p_dims == [b, d] {
        return true;
    }
    p_dims.len() == x_dims.len()
        && p_dims[0] == b
        && p_dims[p_dims.len() - 1] == d
        && p_dims[1..p_dims.len() - 1].iter().all(|&m| m == 1)
}

fn check_adaln_param(
    backend: &GpuBackend,
    p: &View<'_>,
    x_dtype: CoreDType,
    x_dims: &[usize],
    op: &'static str,
) -> Result<()> {
    check_norm_param_dtype(backend, p, x_dtype, op)?;
    if !is_adaln_shape(p.shape().dims(), x_dims) {
        let (b, d) = (x_dims[0], x_dims[x_dims.len() - 1]);
        return Err(Error::ShapeMismatch { op, lhs: Shape::new(&[b, d]), rhs: p.shape().clone() });
    }
    Ok(())
}

fn adaln_buf<'a>(
    prepared: &'a Option<(Dense<'a>, usize, usize)>,
    view: &Option<View<'_>>,
) -> Option<layer_norm::AdalnBuf<'a>> {
    prepared.as_ref().zip(view.as_ref()).map(|((d, offset, row_stride), v)| layer_norm::AdalnBuf {
        buf: d.raw(),
        dtype: kdt(v.storage.dtype()),
        offset: *offset,
        row_stride: *row_stride,
    })
}

fn try_row_strided_2d(v: &View<'_>, outer: usize, h: usize) -> Option<(usize, usize)> {
    let dims = v.layout.dims();
    let strides = v.layout.strides();
    let off = v.layout.offset();
    if dims.is_empty() {
        return Some((off, 0));
    }
    let last = dims.len() - 1;
    if h > 1 && strides[last] != 1 {
        return None;
    }
    let mut row_stride: Option<usize> = None;
    let mut acc = 1usize;
    for (&dim, &st) in dims[..last].iter().zip(&strides[..last]).rev() {
        if dim == 1 {
            continue;
        }
        match row_stride {
            None => {
                row_stride = Some(st);
                acc = dim;
            }
            Some(rs) => {
                if st != acc.checked_mul(rs)? {
                    return None;
                }
                acc = acc.checked_mul(dim)?;
            }
        }
    }
    let rs = if outer <= 1 { 0 } else { row_stride.unwrap_or(0) };
    let span = (outer.saturating_sub(1)).checked_mul(rs)?.checked_add(h)?.checked_add(off)?;
    (span < (1usize << 31)).then_some((off, rs))
}

fn parse_swiglu_split_dims(shape: &Shape, op: &'static str) -> Result<(usize, usize)> {
    let dims = shape.dims();
    let Some(&d2) = dims.last() else {
        return Err(Error::InvalidShape { op, shape: shape.clone(), msg: "needs rank >= 1".into() });
    };
    if !d2.is_multiple_of(2) {
        return Err(Error::InvalidShape {
            op,
            shape: shape.clone(),
            msg: format!("last dimension must be even (got {d2})"),
        });
    }
    Ok((dims[..dims.len() - 1].iter().product(), d2 / 2))
}

impl GpuBackend {
    fn adaln_view<'a>(
        &self,
        v: &'a View<'a>,
        batch: usize,
        d: usize,
        vec4: bool,
    ) -> Result<(Dense<'a>, usize, usize)> {
        self.strided_row_view(v, batch, d, *v.layout.strides().last().unwrap(), vec4)
    }

    fn validate_adaln_common(
        &self,
        x: &View<'_>,
        weight: Option<&View<'_>>,
        bias: Option<&View<'_>>,
        scale: Option<&View<'_>>,
        shift: Option<&View<'_>>,
        op: &'static str,
    ) -> Result<(usize, usize, usize, usize, CoreDType)> {
        if x.shape().rank() < 2 {
            return Err(Error::InvalidShape {
                op,
                shape: x.shape().clone(),
                msg: "needs rank >= 2 ([B, ..., D])".into(),
            });
        }
        let (outer, d, dtype) = check_norm_views(self, x, &[weight, bias], op)?;
        let dims = x.shape().dims();
        let batch = dims[0];
        let s_len: usize = dims[1..dims.len() - 1].iter().product();
        for p in [scale, shift].into_iter().flatten() {
            check_adaln_param(self, p, dtype, dims, op)?;
        }
        Ok((outer, batch, s_len, d, dtype))
    }

    fn validate_swiglu(
        &self,
        gate: &View<'_>,
        others: &[&View<'_>],
        op: &'static str,
    ) -> Result<(usize, usize, CoreDType)> {
        self.buf(gate)?;
        for other in others {
            self.buf(other)?;
        }
        let dtype = check_norm_float(self, gate, op)?;
        for other in others {
            check_dtype_eq(op, dtype, other.storage.dtype())?;
            check_same_shape(op, gate.shape(), other.shape())?;
        }
        self.check_fits(gate, op)?;
        for other in others {
            self.check_fits(other, op)?;
        }
        let dims = gate.shape().dims();
        let (outer, h) = if dims.is_empty() {
            (1, 1)
        } else {
            (dims[..dims.len() - 1].iter().product(), dims[dims.len() - 1])
        };
        Ok((outer, h, dtype))
    }

    fn swiglu_view<'a>(&self, v: &'a View<'a>, outer: usize, h: usize) -> Result<(Dense<'a>, usize, usize)> {
        if outer == 0 || h == 0 || v.layout.contiguous_range() == Some(0..v.layout.numel()) {
            return Ok((Dense::Borrowed(self.buf(v)?), 0, h));
        }
        if let Some((off, rs)) = try_row_strided_2d(v, outer, h) {
            return Ok((Dense::Borrowed(self.buf(v)?), off, rs));
        }
        Ok((self.dense(v)?, 0, h))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_layer_norm_adaln_fwd(
        &self,
        x: View<'_>,
        weight: Option<View<'_>>,
        bias: Option<View<'_>>,
        scale: Option<View<'_>>,
        shift: Option<View<'_>>,
        eps: f32,
    ) -> Result<(Storage, Storage)> {
        let op = "layer_norm_adaln";
        check_eps(eps, op)?;
        let (outer, batch, s_len, d, dtype) = self.validate_adaln_common(
            &x,
            weight.as_ref(),
            bias.as_ref(),
            scale.as_ref(),
            shift.as_ref(),
            op,
        )?;
        check_min_storage_buffers(&self.ctx, 7, op)?;
        let _p = profile::scope(|| format!("ln_adaln_fwd {batch}x{s_len}x{d} {dtype:?}"));
        let len = x.layout.numel();
        let stats_len = outer.checked_mul(2).ok_or_else(|| Error::InvalidShape {
            op,
            shape: x.shape().clone(),
            msg: "stats size overflow".into(),
        })?;
        let (y, stats) = (self.alloc(dtype, len)?, self.alloc(CoreDType::F32, stats_len)?);
        if len > 0 {
            let vec4 = d.is_multiple_of(4);
            let (xd, wd, bd) = (self.dense(&x)?, self.dense_opt(&weight)?, self.dense_opt(&bias)?);
            let scd = scale.as_ref().map(|v| self.adaln_view(v, batch, d, vec4)).transpose()?;
            let shd = shift.as_ref().map(|v| self.adaln_view(v, batch, d, vec4)).transpose()?;
            layer_norm::layer_norm_adaln_forward(
                &self.ctx,
                xd.raw(),
                dense_param(&wd, &weight),
                dense_param(&bd, &bias),
                adaln_buf(&scd, &scale),
                adaln_buf(&shd, &shift),
                y.raw(),
                stats.raw(),
                batch,
                s_len,
                d,
                eps,
                kdt(dtype),
            )
            .core()?;
        }
        Ok((self.wrap(dtype, len, y), self.wrap(CoreDType::F32, stats_len, stats)))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_layer_norm_adaln_bwd(
        &self,
        x: View<'_>,
        grad: View<'_>,
        weight: Option<View<'_>>,
        bias: Option<View<'_>>,
        scale: Option<View<'_>>,
        shift: Option<View<'_>>,
        stats: View<'_>,
        need: [bool; 5],
    ) -> Result<[Option<Storage>; 5]> {
        let op = "layer_norm_adaln_backward";
        let (outer, batch, s_len, d, dtype) = self.validate_adaln_common(
            &x,
            weight.as_ref(),
            bias.as_ref(),
            scale.as_ref(),
            shift.as_ref(),
            op,
        )?;
        check_matching_grad(self, &x, &grad, dtype, op)?;
        let stats_len = outer.checked_mul(2).ok_or_else(|| Error::InvalidShape {
            op,
            shape: stats.shape().clone(),
            msg: "stats size overflow".into(),
        })?;
        check_f32_stats(self, &stats, stats_len, op, "stats length mismatch")?;
        check_min_storage_buffers(&self.ctx, 6, op)?;
        let [need_x, need_w, need_b, need_sc, need_sh] = need;
        let _p = profile::scope(|| format!("ln_adaln_bwd {batch}x{s_len}x{d} {dtype:?}"));
        let len = x.layout.numel();
        let bd = batch.checked_mul(d).ok_or_else(|| Error::InvalidShape {
            op,
            shape: x.shape().clone(),
            msg: "batch * d overflow".into(),
        })?;
        let dx = self.alloc_opt(need_x, dtype, len)?;
        let dw = self.alloc_opt(need_w, CoreDType::F32, d)?;
        let db = self.alloc_opt(need_b, CoreDType::F32, d)?;
        let dsc = self.alloc_opt(need_sc, CoreDType::F32, bd)?;
        let dsh = self.alloc_opt(need_sh, CoreDType::F32, bd)?;
        if need.iter().any(|&v| v) {
            let vec4 = d.is_multiple_of(4);
            let (xd, gd, sd, wd, bd_buf) = (
                self.dense(&x)?,
                self.dense(&grad)?,
                self.dense(&stats)?,
                self.dense_opt(&weight)?,
                self.dense_opt(&bias)?,
            );
            let scd = scale.as_ref().map(|v| self.adaln_view(v, batch, d, vec4)).transpose()?;
            layer_norm::layer_norm_adaln_backward(
                &self.ctx,
                xd.raw(),
                gd.raw(),
                dense_param(&wd, &weight),
                dense_param(&bd_buf, &bias),
                adaln_buf(&scd, &scale),
                sd.raw(),
                dx.as_ref().map(|b| b.raw()),
                dw.as_ref().map(|b| b.raw()),
                db.as_ref().map(|b| b.raw()),
                dsc.as_ref().map(|b| b.raw()),
                dsh.as_ref().map(|b| b.raw()),
                batch,
                s_len,
                d,
                kdt(dtype),
            )
            .core()?;
        }
        Ok([
            dx.map(|b| self.wrap(dtype, len, b)),
            dw.map(|b| self.wrap(CoreDType::F32, d, b)),
            db.map(|b| self.wrap(CoreDType::F32, d, b)),
            dsc.map(|b| self.wrap(CoreDType::F32, bd, b)),
            dsh.map(|b| self.wrap(CoreDType::F32, bd, b)),
        ])
    }

    pub(super) fn run_swiglu_fwd(&self, gate: View<'_>, up: View<'_>) -> Result<Storage> {
        let op = "swiglu";
        let (outer, h, dtype) = self.validate_swiglu(&gate, &[&up], op)?;
        let _p = profile::scope(|| format!("swiglu_fwd {outer}x{h} {dtype:?}"));
        let len = gate.layout.numel();
        self.alloc_wrap_nonempty(dtype, len, |out| {
            let (gd, g_off, g_stride) = self.swiglu_view(&gate, outer, h)?;
            let (ud, u_off, u_stride) = self.swiglu_view(&up, outer, h)?;
            swiglu::swiglu_forward(
                &self.ctx,
                swiglu::SwigluView { buf: gd.raw(), offset: g_off, row_stride: g_stride },
                swiglu::SwigluView { buf: ud.raw(), offset: u_off, row_stride: u_stride },
                out,
                outer,
                h,
                kdt(dtype),
            )
            .core()
        })
    }

    pub(super) fn run_swiglu_bwd(
        &self,
        gate: View<'_>,
        up: View<'_>,
        grad: View<'_>,
        need_gate: bool,
        need_up: bool,
    ) -> Result<(Option<Storage>, Option<Storage>)> {
        let op = "swiglu_backward";
        let (outer, h, dtype) = self.validate_swiglu(&gate, &[&up, &grad], op)?;
        check_min_storage_buffers(&self.ctx, 5, op)?;
        let _p = profile::scope(|| format!("swiglu_bwd {outer}x{h} {dtype:?}"));
        let len = gate.layout.numel();
        let dgate = self.alloc_opt(need_gate, dtype, len)?;
        let dup = self.alloc_opt(need_up, dtype, len)?;
        if len > 0 && (need_gate || need_up) {
            let (gd, g_off, g_stride) = self.swiglu_view(&gate, outer, h)?;
            let (ud, u_off, u_stride) = self.swiglu_view(&up, outer, h)?;
            let dy = self.dense(&grad)?;
            swiglu::swiglu_backward(
                &self.ctx,
                swiglu::SwigluView { buf: gd.raw(), offset: g_off, row_stride: g_stride },
                swiglu::SwigluView { buf: ud.raw(), offset: u_off, row_stride: u_stride },
                dy.raw(),
                dgate.as_ref().map(|b| b.raw()),
                dup.as_ref().map(|b| b.raw()),
                outer,
                h,
                kdt(dtype),
            )
            .core()?;
        }
        Ok((dgate.map(|b| self.wrap(dtype, len, b)), dup.map(|b| self.wrap(dtype, len, b))))
    }

    pub(super) fn run_swiglu_split_fwd(&self, gate_up: View<'_>) -> Result<Storage> {
        let op = "swiglu_split";
        self.buf(&gate_up)?;
        let dtype = check_norm_float(self, &gate_up, op)?;
        self.check_fits(&gate_up, op)?;
        let (outer, h) = parse_swiglu_split_dims(gate_up.shape(), op)?;
        let _p = profile::scope(|| format!("swiglu_split_fwd {outer}x{h} {dtype:?}"));
        self.alloc_wrap_nonempty(dtype, outer * h, |out| {
            let xd = self.dense(&gate_up)?;
            swiglu::swiglu_split_forward(&self.ctx, xd.raw(), out, outer, h, kdt(dtype)).core()
        })
    }

    pub(super) fn run_swiglu_split_bwd(&self, gate_up: View<'_>, grad: View<'_>) -> Result<Storage> {
        let op = "swiglu_split_backward";
        self.buf(&gate_up)?;
        self.buf(&grad)?;
        let dtype = check_norm_float(self, &gate_up, op)?;
        check_dtype_eq(op, dtype, grad.storage.dtype())?;
        self.check_fits(&gate_up, op)?;
        self.check_fits(&grad, op)?;
        let (outer, h) = parse_swiglu_split_dims(gate_up.shape(), op)?;
        let mut g_dims = gate_up.shape().dims().to_vec();
        *g_dims.last_mut().unwrap() = h;
        check_same_shape(op, &Shape::new(&g_dims), grad.shape())?;
        let _p = profile::scope(|| format!("swiglu_split_bwd {outer}x{h} {dtype:?}"));
        let in_len = gate_up.layout.numel();
        self.alloc_wrap_nonempty(dtype, in_len, |out| {
            let (xd, gd) = (self.dense(&gate_up)?, self.dense(&grad)?);
            swiglu::swiglu_split_backward(&self.ctx, xd.raw(), gd.raw(), out, outer, h, kdt(dtype)).core()
        })
    }
}
