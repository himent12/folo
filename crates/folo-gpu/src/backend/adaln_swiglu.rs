//! Fused `LayerNorm + AdaLN` and `SwiGLU` / `SwiGLU-split` backend hooks for [`GpuBackend`].

use folo_core::backend::View;
use folo_core::{DType as CoreDType, Error, Result, Shape, Storage};

use super::GpuBackend;
use super::convert::{Core, kdt};
use super::norm::dense_param;
use super::storage::Dense;
use super::validate::{
    check_dtype_eq, check_eps, check_min_storage_buffers, check_same_shape, checked_mul_shape, inv_shape,
};
use crate::kernels::{layer_norm, swiglu};
use crate::profile;

fn is_adaln_shape(p_dims: &[usize], x_dims: &[usize]) -> bool {
    let (b, d) = (x_dims[0], x_dims[x_dims.len() - 1]);
    p_dims == [b, d]
        || (p_dims.len() == x_dims.len()
            && p_dims[0] == b
            && p_dims[p_dims.len() - 1] == d
            && p_dims[1..p_dims.len() - 1].iter().all(|&m| m == 1))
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
fn as_swiglu<'a>(v: &'a (Dense<'_>, usize, usize)) -> swiglu::SwigluView<'a> {
    swiglu::SwigluView { buf: v.0.raw(), offset: v.1, row_stride: v.2 }
}
fn try_row_strided_2d(v: &View<'_>, outer: usize, h: usize) -> Option<(usize, usize)> {
    let (dims, strides, off) = (v.layout.dims(), v.layout.strides(), v.layout.offset());
    if dims.is_empty() {
        return Some((off, 0));
    }
    let last = dims.len() - 1;
    if h > 1 && strides[last] != 1 {
        return None;
    }
    let (mut row_stride, mut acc) = (None, 1usize);
    for (&dim, &st) in dims[..last].iter().zip(&strides[..last]).rev() {
        if dim == 1 {
            continue;
        }
        match row_stride {
            None => (row_stride, acc) = (Some(st), dim),
            Some(rs) if st == acc.checked_mul(rs)? => acc = acc.checked_mul(dim)?,
            Some(_) => return None,
        }
    }
    let rs = if outer <= 1 { 0 } else { row_stride.unwrap_or(0) };
    let span = outer.saturating_sub(1).checked_mul(rs)?.checked_add(h)?.checked_add(off)?;
    (span < (1usize << 31)).then_some((off, rs))
}
fn parse_swiglu_split_dims(shape: &Shape, op: &'static str) -> Result<(usize, usize)> {
    let dims = shape.dims();
    let Some(&d2) = dims.last() else { return Err(inv_shape(op, shape, "needs rank >= 1")) };
    if !d2.is_multiple_of(2) {
        return Err(inv_shape(op, shape, format!("last dimension must be even (got {d2})")));
    }
    Ok((dims[..dims.len() - 1].iter().product(), d2 / 2))
}

impl GpuBackend {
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
            return Err(inv_shape(op, x.shape(), "needs rank >= 2 ([B, ..., D])"));
        }
        let (outer, d, dtype) = self.check_norm_views(x, &[weight, bias], op)?;
        let dims = x.shape().dims();
        let (batch, s_len) = (dims[0], dims[1..dims.len() - 1].iter().product());
        for p in [scale, shift].into_iter().flatten() {
            self.check_norm_param_dtype(p, dtype, op)?;
            if !is_adaln_shape(p.shape().dims(), dims) {
                return Err(Error::ShapeMismatch {
                    op,
                    lhs: Shape::new(&[batch, d]),
                    rhs: p.shape().clone(),
                });
            }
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
        let dtype = self.check_float(gate, op)?;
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
        const OP: &str = "layer_norm_adaln";
        check_eps(eps, OP)?;
        let (outer, batch, s_len, d, dtype) = self.validate_adaln_common(
            &x,
            weight.as_ref(),
            bias.as_ref(),
            scale.as_ref(),
            shift.as_ref(),
            OP,
        )?;
        check_min_storage_buffers(&self.ctx, 7, OP)?;
        let _p = profile::scope(|| format!("ln_adaln_fwd {batch}x{s_len}x{d} {dtype:?}"));
        let (len, stats_len) =
            (x.layout.numel(), checked_mul_shape(OP, x.shape(), outer, 2, "stats size overflow")?);
        let (y, stats) = (self.alloc(dtype, len)?, self.alloc(CoreDType::F32, stats_len)?);
        if len > 0 {
            let vec4 = d.is_multiple_of(4);
            let (xd, wd, bd) = (self.dense(&x)?, self.dense_opt(&weight)?, self.dense_opt(&bias)?);
            let (scd, shd) = (
                self.strided_row_opt(&scale, batch, d, true, vec4)?,
                self.strided_row_opt(&shift, batch, d, true, vec4)?,
            );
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
        const OP: &str = "layer_norm_adaln_backward";
        let (outer, batch, s_len, d, dtype) = self.validate_adaln_common(
            &x,
            weight.as_ref(),
            bias.as_ref(),
            scale.as_ref(),
            shift.as_ref(),
            OP,
        )?;
        self.check_matching_grad(&x, &grad, dtype, OP)?;
        let stats_len = checked_mul_shape(OP, stats.shape(), outer, 2, "stats size overflow")?;
        self.check_f32_stats(&stats, stats_len, OP, "stats length mismatch")?;
        check_min_storage_buffers(&self.ctx, 6, OP)?;
        let _p = profile::scope(|| format!("ln_adaln_bwd {batch}x{s_len}x{d} {dtype:?}"));
        let (len, bd) = (x.layout.numel(), checked_mul_shape(OP, x.shape(), batch, d, "batch * d overflow")?);
        let outs = self.alloc_outs([
            (need[0], dtype, len),
            (need[1], CoreDType::F32, d),
            (need[2], CoreDType::F32, d),
            (need[3], CoreDType::F32, bd),
            (need[4], CoreDType::F32, bd),
        ])?;
        if need.iter().any(|&v| v) {
            let (xd, gd, sd, wd, bd_buf) = (
                self.dense(&x)?,
                self.dense(&grad)?,
                self.dense(&stats)?,
                self.dense_opt(&weight)?,
                self.dense_opt(&bias)?,
            );
            let scd = self.strided_row_opt(&scale, batch, d, true, d.is_multiple_of(4))?;
            layer_norm::layer_norm_adaln_backward(
                &self.ctx,
                xd.raw(),
                gd.raw(),
                dense_param(&wd, &weight),
                dense_param(&bd_buf, &bias),
                adaln_buf(&scd, &scale),
                sd.raw(),
                outs[0].raw(),
                outs[1].raw(),
                outs[2].raw(),
                outs[3].raw(),
                outs[4].raw(),
                batch,
                s_len,
                d,
                kdt(dtype),
            )
            .core()?;
        }
        Ok(self.wrap_outs(outs))
    }
    pub(super) fn run_swiglu_fwd(&self, gate: View<'_>, up: View<'_>) -> Result<Storage> {
        let (outer, h, dtype) = self.validate_swiglu(&gate, &[&up], "swiglu")?;
        let _p = profile::scope(|| format!("swiglu_fwd {outer}x{h} {dtype:?}"));
        self.alloc_wrap_nonempty(dtype, gate.layout.numel(), |out| {
            let (g, u) = (self.swiglu_view(&gate, outer, h)?, self.swiglu_view(&up, outer, h)?);
            swiglu::swiglu_forward(&self.ctx, as_swiglu(&g), as_swiglu(&u), out, outer, h, kdt(dtype)).core()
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
        const OP: &str = "swiglu_backward";
        let (outer, h, dtype) = self.validate_swiglu(&gate, &[&up, &grad], OP)?;
        check_min_storage_buffers(&self.ctx, 5, OP)?;
        let _p = profile::scope(|| format!("swiglu_bwd {outer}x{h} {dtype:?}"));
        let len = gate.layout.numel();
        let [dg, du] = self.alloc_outs([(need_gate, dtype, len), (need_up, dtype, len)])?;
        if len > 0 && (need_gate || need_up) {
            let (g, u, dy) =
                (self.swiglu_view(&gate, outer, h)?, self.swiglu_view(&up, outer, h)?, self.dense(&grad)?);
            swiglu::swiglu_backward(
                &self.ctx,
                as_swiglu(&g),
                as_swiglu(&u),
                dy.raw(),
                dg.raw(),
                du.raw(),
                outer,
                h,
                kdt(dtype),
            )
            .core()?;
        }
        let [dg, du] = self.wrap_outs([dg, du]);
        Ok((dg, du))
    }
    pub(super) fn run_swiglu_split_fwd(&self, gate_up: View<'_>) -> Result<Storage> {
        const OP: &str = "swiglu_split";
        self.buf(&gate_up)?;
        let dtype = self.check_float(&gate_up, OP)?;
        self.check_fits(&gate_up, OP)?;
        let (outer, h) = parse_swiglu_split_dims(gate_up.shape(), OP)?;
        let _p = profile::scope(|| format!("swiglu_split_fwd {outer}x{h} {dtype:?}"));
        self.alloc_wrap_nonempty(dtype, outer * h, |out| {
            let xd = self.dense(&gate_up)?;
            swiglu::swiglu_split_forward(&self.ctx, xd.raw(), out, outer, h, kdt(dtype)).core()
        })
    }
    pub(super) fn run_swiglu_split_bwd(&self, gate_up: View<'_>, grad: View<'_>) -> Result<Storage> {
        const OP: &str = "swiglu_split_backward";
        self.buf(&gate_up)?;
        self.buf(&grad)?;
        let dtype = self.check_float(&gate_up, OP)?;
        check_dtype_eq(OP, dtype, grad.storage.dtype())?;
        self.check_fits(&gate_up, OP)?;
        self.check_fits(&grad, OP)?;
        let (outer, h) = parse_swiglu_split_dims(gate_up.shape(), OP)?;
        let mut g_dims = gate_up.shape().dims().to_vec();
        *g_dims.last_mut().unwrap() = h;
        check_same_shape(OP, &Shape::new(&g_dims), grad.shape())?;
        let _p = profile::scope(|| format!("swiglu_split_bwd {outer}x{h} {dtype:?}"));
        self.alloc_wrap_nonempty(dtype, gate_up.layout.numel(), |out| {
            let (xd, gd) = (self.dense(&gate_up)?, self.dense(&grad)?);
            swiglu::swiglu_split_backward(&self.ctx, xd.raw(), gd.raw(), out, outer, h, kdt(dtype)).core()
        })
    }
}
