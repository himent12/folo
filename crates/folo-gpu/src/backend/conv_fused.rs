//! Fused convolution backend hooks for [`GpuBackend`]: `conv2d_up2x` (fwd + bwd), `conv2d_add` (residual
//! epilogue), and general (1×1 + 3×3+) `conv2d_act_cat`.

use folo_core::backend::{Backend, Conv2dParams, UnaryOp, View};
use folo_core::{DType as CoreDType, Result, Shape, Storage};

use super::GpuBackend;
use super::convert::{Core, conv_act, conv_label, kdt, nchw};
use super::encode::{conv_input, conv_out_len};
use super::storage::Dense;
use super::validate::not_supported;
use crate::kernels::conv::{self, ConvInput, Up2xDesc};
use crate::kernels::gemm_cat::{CAT_STORAGE_BUFFERS, MAX_CAT_PARTS};
use crate::profile;

fn up2x_desc(x_shape: &Shape, w_shape: &Shape, dtype: CoreDType) -> Up2xDesc {
    let ((n, c_in, h, w), (c_out, _, _, _)) = (nchw(x_shape), nchw(w_shape));
    Up2xDesc { n, c_in, h, w, c_out, dtype: kdt(dtype) }
}

impl GpuBackend {
    pub(super) fn conv_input_or_dense<'a>(
        &self,
        x: &'a View<'a>,
        n_stride: usize,
    ) -> Result<(Dense<'a>, ConvInput)> {
        Ok(match conv_input(x) {
            Some(at) => (Dense::Borrowed(self.buf(x)?), at),
            None => (self.dense(x)?, ConvInput { offset: 0, n_stride }),
        })
    }

    pub(super) fn run_conv2d_up2x(
        &self,
        x: View<'_>,
        w: View<'_>,
        bias: Option<View<'_>>,
    ) -> Result<Storage> {
        let (dtype, u) = (x.storage.dtype(), up2x_desc(x.shape(), w.shape(), x.storage.dtype()));
        let _p =
            profile::scope(|| format!("conv_up2x {}->{} {}x{}x{} {dtype:?}", u.c_in, u.c_out, u.n, u.h, u.w));
        let (oh, ow) =
            u.h.checked_mul(2)
                .zip(u.w.checked_mul(2))
                .ok_or_else(|| crate::error::shape_err("conv2d_up2x: 2*H or 2*W overflows"))
                .core()?;
        let out_len = crate::kernels::prod(&[u.n, u.c_out, oh, ow]).core()?;
        self.alloc_wrap(dtype, out_len, |out| {
            let (wd, bd) = (self.dense(&w)?, self.dense_opt(&bias)?);
            let (bias_raw, x_per) = (bd.as_ref().map(Dense::raw), u.c_in * u.h * u.w);
            if u.n <= 16_383 {
                let (xd, at) = self.conv_input_or_dense(&x, x_per)?;
                return conv::conv2d_up2x(&self.ctx, u, (xd.raw(), at), wd.raw(), bias_raw, out).core();
            }
            let xd = self.dense(&x)?;
            let y_per = u.c_out * u.h * u.w * 4;
            self.run_chunked_batch(u.dtype, u.n, 16_382, (x_per, y_per), xd.raw(), out, |pn, tx, to| {
                let at = ConvInput { offset: 0, n_stride: x_per };
                conv::conv2d_up2x(&self.ctx, Up2xDesc { n: pn, ..u }, (tx, at), wd.raw(), bias_raw, to).core()
            })
        })
    }

    pub(super) fn run_conv2d_up2x_backward_input(
        &self,
        grad: View<'_>,
        w: View<'_>,
        input_shape: &Shape,
    ) -> Result<Storage> {
        let dtype = grad.storage.dtype();
        let u = up2x_desc(input_shape, w.shape(), dtype);
        let _p = profile::scope(|| {
            format!("conv_up2x_bwd_in {}->{} {}x{}x{} {dtype:?}", u.c_in, u.c_out, u.n, u.h, u.w)
        });
        self.alloc_wrap(dtype, input_shape.numel(), |out| {
            let (gd, wd) = (self.dense(&grad)?, self.dense(&w)?);
            if u.n <= 65_535 {
                return conv::conv2d_up2x_backward_input(&self.ctx, u, gd.raw(), wd.raw(), out).core();
            }
            let (g_per, x_per) = (u.c_out * u.h * u.w * 4, u.c_in * u.h * u.w);
            self.run_chunked_batch(u.dtype, u.n, 65_534, (g_per, x_per), gd.raw(), out, |pn, tg, to| {
                conv::conv2d_up2x_backward_input(&self.ctx, Up2xDesc { n: pn, ..u }, tg, wd.raw(), to).core()
            })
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
        let u = up2x_desc(x.shape(), weight_shape, in_dtype);
        let _p = profile::scope(|| {
            format!("conv_up2x_bwd_w {}->{} {}x{}x{} {in_dtype:?}", u.c_in, u.c_out, u.n, u.h, u.w)
        });
        self.alloc_wrap(out_dtype, weight_shape.numel(), |out| {
            let (xd, gd) = (self.dense(&x)?, self.dense(&grad)?);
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
        const OP: &str = "conv2d_add";
        let dtype = x.storage.dtype();
        if self.ctx.caps().max_storage_buffers < 5 || res.storage.dtype() != dtype {
            return Err(not_supported(OP));
        }
        let d = self.conv_desc(x.shape(), w.shape(), p, dtype);
        if d.is_depthwise() || d.n.saturating_mul(d.groups) > 65_535 {
            return Err(not_supported(OP));
        }
        let _p = profile::scope(|| format!("conv_add {}", conv_label(&d)));
        let (_, out_len) = conv_out_len(&d)?;
        self.alloc_wrap(dtype, out_len, |out| {
            let (wd, bd, rd) = (self.dense(&w)?, self.dense_opt(&bias)?, self.dense(&res)?);
            let (xd, at) = self.conv_input_or_dense(&x, d.c_in * d.h * d.w)?;
            conv::conv2d_input_add(
                &self.ctx,
                &d,
                (xd.raw(), at),
                wd.raw(),
                bd.as_ref().map(Dense::raw),
                rd.raw(),
                out,
            )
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
        const OP: &str = "conv2d_act_cat";
        if xs.is_empty()
            || xs.iter().any(|x| x.shape().rank() != 4)
            || self.ctx.caps().max_storage_buffers < CAT_STORAGE_BUFFERS
        {
            return Err(not_supported(OP));
        }
        let (n, _, h, wi) = nchw(xs[0].shape());
        if xs.iter().any(|x| {
            let (pn, _, ph, pw) = nchw(x.shape());
            (pn, ph, pw) != (n, h, wi)
        }) {
            return Err(not_supported(OP));
        }
        let xs: Vec<View<'_>> = xs.iter().copied().filter(|x| nchw(x.shape()).1 > 0).collect();
        match xs.len() {
            1 => return self.conv2d_act(xs[0], w, bias, p, act),
            2..=MAX_CAT_PARTS => {}
            _ => return Err(not_supported(OP)),
        }
        let (dtype, c): (_, usize) = (xs[0].storage.dtype(), xs.iter().map(|x| nchw(x.shape()).1).sum());
        let mut d = self.conv_desc(&Shape::new(&[n, c, h, wi]), w.shape(), p, dtype);
        d.act = conv_act(act).ok_or_else(|| not_supported(OP))?;
        if d.is_depthwise() || d.groups != 1 || n > 65_535 {
            return Err(not_supported(OP));
        }
        let mut parts = Vec::with_capacity(xs.len());
        for x in &xs {
            let at = conv_input(x).ok_or_else(|| not_supported(OP))?;
            parts.push(conv::ConvPart { buf: self.buf(x)?, channels: nchw(x.shape()).1, at });
        }
        let _p = profile::scope(|| format!("conv_cat {} {}", xs.len(), conv_label(&d)));
        let (_, out_len) = conv_out_len(&d)?;
        self.alloc_wrap(dtype, out_len, |out| {
            let (wd, bd) = (self.dense(&w)?, self.dense_opt(&bias)?);
            conv::conv2d_cat(&self.ctx, &d, &parts, wd.raw(), bd.as_ref().map(Dense::raw), out)
                .map(drop)
                .core()
        })
    }
}
