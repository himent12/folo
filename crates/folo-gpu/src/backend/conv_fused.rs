//! Fused convolution backend hooks for [`GpuBackend`]: `conv2d_up2x` (fwd + bwd), `conv2d_add` (residual
//! epilogue), and general (1×1 + 3×3+) `conv2d_act_cat`.

use folo_core::backend::{Backend, Conv2dParams, UnaryOp, View};
use folo_core::{DType as CoreDType, Error, Result, Shape, Storage};

use super::convert::{Core, conv_act, conv_label, elem, kdt, nchw};
use super::encode::conv_input;
use super::storage::Dense;
use super::{BACKEND_NAME, GpuBackend};
use crate::kernels::conv::{self, ConvInput, Up2xDesc};
use crate::kernels::gemm_cat::{CAT_STORAGE_BUFFERS, MAX_CAT_PARTS};
use crate::kernels::strided::{self, Strided};
use crate::profile;

impl GpuBackend {
    pub(super) fn run_conv2d_up2x(
        &self,
        x: View<'_>,
        w: View<'_>,
        bias: Option<View<'_>>,
    ) -> Result<Storage> {
        let dtype = x.storage.dtype();
        let (n, c_in, h, wi) = nchw(x.shape());
        let (c_out, _, _, _) = nchw(w.shape());
        let _p = profile::scope(|| format!("conv_up2x {c_in}->{c_out} {n}x{h}x{wi} {dtype:?}"));
        let (oh, ow) = h
            .checked_mul(2)
            .zip(wi.checked_mul(2))
            .ok_or_else(|| crate::error::shape_err("conv2d_up2x: 2*H or 2*W overflows"))
            .core()?;
        let out_len = crate::kernels::prod(&[n, c_out, oh, ow]).core()?;
        self.alloc_wrap(dtype, out_len, |out| {
            let (wd, bd) = (self.dense(&w)?, self.dense_opt(&bias)?);
            let bias_raw = bd.as_ref().map(Dense::raw);
            let u = Up2xDesc { n, c_in, h, w: wi, c_out, dtype: kdt(dtype) };
            if n <= 16_383
                && let Some(at) = conv_input(&x)
            {
                return conv::conv2d_up2x(&self.ctx, u, (self.buf(&x)?, at), wd.raw(), bias_raw, out).core();
            }
            let xd = self.dense(&x)?;
            let (x_per, y_per) = (c_in * h * wi, c_out * h * wi * 4);
            if n <= 16_383 {
                return conv::conv2d_up2x(
                    &self.ctx,
                    u,
                    (xd.raw(), ConvInput { offset: 0, n_stride: x_per }),
                    wd.raw(),
                    bias_raw,
                    out,
                )
                .core();
            }
            let (el, eb, piece) = (elem(dtype), kdt(dtype).size() as u64, 16_382usize);
            for n0 in (0..n).step_by(piece) {
                let pn = piece.min(n - n0);
                let (tx, to) = (
                    self.ctx.alloc(((pn * x_per) as u64 * eb).next_multiple_of(4)).core()?,
                    self.ctx.alloc(((pn * y_per) as u64 * eb).next_multiple_of(4)).core()?,
                );
                let (xv, ov) = (Strided::dense(&[pn * x_per]), Strided::dense(&[pn * y_per]));
                strided::gather_strided(
                    &self.ctx,
                    el,
                    xd.raw(),
                    &Strided { offset: n0 * x_per, ..xv },
                    tx.raw(),
                )
                .core()?;
                conv::conv2d_up2x(
                    &self.ctx,
                    Up2xDesc { n: pn, ..u },
                    (tx.raw(), ConvInput { offset: 0, n_stride: x_per }),
                    wd.raw(),
                    bias_raw,
                    to.raw(),
                )
                .core()?;
                let dst = Strided { offset: n0 * y_per, ..ov.clone() };
                strided::scatter_strided(&self.ctx, el, to.raw(), &ov, out, &dst).core()?;
            }
            Ok(())
        })
    }

    pub(super) fn run_conv2d_up2x_backward_input(
        &self,
        grad: View<'_>,
        w: View<'_>,
        input_shape: &Shape,
    ) -> Result<Storage> {
        let dtype = grad.storage.dtype();
        let (n, c_in, h, wi) = nchw(input_shape);
        let (c_out, _, _, _) = nchw(w.shape());
        let _p = profile::scope(|| format!("conv_up2x_bwd_in {c_in}->{c_out} {n}x{h}x{wi} {dtype:?}"));
        self.alloc_wrap(dtype, input_shape.numel(), |out| {
            let (gd, wd) = (self.dense(&grad)?, self.dense(&w)?);
            let u = Up2xDesc { n, c_in, h, w: wi, c_out, dtype: kdt(dtype) };
            if n <= 65_535 {
                return conv::conv2d_up2x_backward_input(&self.ctx, u, gd.raw(), wd.raw(), out).core();
            }
            let (el, eb, piece) = (elem(dtype), kdt(dtype).size() as u64, 65_534usize);
            let (g_per, x_per) = (c_out * h * wi * 4, c_in * h * wi);
            for n0 in (0..n).step_by(piece) {
                let pn = piece.min(n - n0);
                let (tg, to) = (
                    self.ctx.alloc(((pn * g_per) as u64 * eb).next_multiple_of(4)).core()?,
                    self.ctx.alloc(((pn * x_per) as u64 * eb).next_multiple_of(4)).core()?,
                );
                let (gv, ov) = (Strided::dense(&[pn * g_per]), Strided::dense(&[pn * x_per]));
                strided::gather_strided(
                    &self.ctx,
                    el,
                    gd.raw(),
                    &Strided { offset: n0 * g_per, ..gv },
                    tg.raw(),
                )
                .core()?;
                conv::conv2d_up2x_backward_input(
                    &self.ctx,
                    Up2xDesc { n: pn, ..u },
                    tg.raw(),
                    wd.raw(),
                    to.raw(),
                )
                .core()?;
                let dst = Strided { offset: n0 * x_per, ..ov.clone() };
                strided::scatter_strided(&self.ctx, el, to.raw(), &ov, out, &dst).core()?;
            }
            Ok(())
        })
    }

    pub(super) fn run_conv2d_up2x_backward_weight_as(
        &self,
        x: View<'_>,
        grad: View<'_>,
        weight_shape: &Shape,
        out_dtype: CoreDType,
    ) -> Result<Storage> {
        let in_dtype = x.storage.dtype();
        let (n, c_in, h, wi) = nchw(x.shape());
        let (c_out, _, _, _) = nchw(weight_shape);
        let _p = profile::scope(|| format!("conv_up2x_bwd_w {c_in}->{c_out} {n}x{h}x{wi} {in_dtype:?}"));
        self.alloc_wrap(out_dtype, weight_shape.numel(), |out| {
            let (xd, gd) = (self.dense(&x)?, self.dense(&grad)?);
            let u = Up2xDesc { n, c_in, h, w: wi, c_out, dtype: kdt(in_dtype) };
            conv::conv2d_up2x_backward_weight_as(&self.ctx, u, xd.raw(), gd.raw(), out, kdt(out_dtype)).core()
        })
    }

    pub(super) fn run_conv2d_add(
        &self,
        x: View<'_>,
        w: View<'_>,
        bias: Option<View<'_>>,
        res: View<'_>,
        p: &Conv2dParams,
    ) -> Result<Storage> {
        let unsupported = Error::NotSupported { op: "conv2d_add", backend: BACKEND_NAME };
        if self.ctx.caps().max_storage_buffers < 5 {
            return Err(unsupported);
        }
        let dtype = x.storage.dtype();
        if res.storage.dtype() != dtype {
            return Err(unsupported);
        }
        let d = self.conv_desc(x.shape(), w.shape(), p, dtype);
        if d.is_depthwise() || d.n.saturating_mul(d.groups) > 65_535 {
            return Err(unsupported);
        }
        let _p = profile::scope(|| format!("conv_add {}", conv_label(&d)));
        let (oh, ow) = d.output().core()?;
        let out_len = crate::kernels::prod(&[d.n, d.c_out, oh, ow]).core()?;
        self.alloc_wrap(dtype, out_len, |out| {
            let (wd, bd, rd) = (self.dense(&w)?, self.dense_opt(&bias)?, self.dense(&res)?);
            let bias_raw = bd.as_ref().map(Dense::raw);
            if let Some(at) = conv_input(&x) {
                return conv::conv2d_input_add(
                    &self.ctx,
                    &d,
                    (self.buf(&x)?, at),
                    wd.raw(),
                    bias_raw,
                    rd.raw(),
                    out,
                )
                .map(drop)
                .core();
            }
            let xd = self.dense(&x)?;
            let at = ConvInput { offset: 0, n_stride: d.c_in * d.h * d.w };
            conv::conv2d_input_add(&self.ctx, &d, (xd.raw(), at), wd.raw(), bias_raw, rd.raw(), out)
                .map(drop)
                .core()
        })
    }

    pub(super) fn run_conv2d_act_cat(
        &self,
        xs: &[View<'_>],
        w: View<'_>,
        bias: Option<View<'_>>,
        p: &Conv2dParams,
        act: Option<UnaryOp>,
    ) -> Result<Storage> {
        let unsupported = Error::NotSupported { op: "conv2d_act_cat", backend: BACKEND_NAME };
        if xs.is_empty()
            || xs.iter().any(|x| x.shape().rank() != 4)
            || self.ctx.caps().max_storage_buffers < CAT_STORAGE_BUFFERS
        {
            return Err(unsupported);
        }
        let (n, _, h, wi) = nchw(xs[0].shape());
        if xs.iter().any(|x| {
            let (pn, _, ph, pw) = nchw(x.shape());
            (pn, ph, pw) != (n, h, wi)
        }) {
            return Err(unsupported);
        }
        let xs: Vec<View<'_>> = xs.iter().copied().filter(|x| nchw(x.shape()).1 > 0).collect();
        match xs.len() {
            1 => return self.conv2d_act(xs[0], w, bias, p, act),
            2..=MAX_CAT_PARTS => {}
            _ => return Err(unsupported),
        }
        let dtype = xs[0].storage.dtype();
        let c: usize = xs.iter().map(|x| nchw(x.shape()).1).sum();
        let mut d = self.conv_desc(&Shape::new(&[n, c, h, wi]), w.shape(), p, dtype);
        d.act = conv_act(act).ok_or(unsupported.clone())?;
        if d.is_depthwise() || d.groups != 1 || n > 65_535 {
            return Err(unsupported);
        }
        let mut parts = Vec::with_capacity(xs.len());
        for x in &xs {
            let Some(at) = conv_input(x) else { return Err(unsupported) };
            parts.push(conv::ConvPart { buf: self.buf(x)?, channels: nchw(x.shape()).1, at });
        }
        let _p = profile::scope(|| format!("conv_cat {} {}", xs.len(), conv_label(&d)));
        let (oh, ow) = d.output().core()?;
        let out_len = crate::kernels::prod(&[d.n, d.c_out, oh, ow]).core()?;
        self.alloc_wrap(dtype, out_len, |out| {
            let (wd, bd) = (self.dense(&w)?, self.dense_opt(&bias)?);
            conv::conv2d_cat(&self.ctx, &d, &parts, wd.raw(), bd.as_ref().map(Dense::raw), out)
                .map(drop)
                .core()
        })
    }
}
