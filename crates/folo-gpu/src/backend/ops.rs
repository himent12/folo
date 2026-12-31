//! folo-core's [`Backend`] trait for [`GpuBackend`]: maps each op onto the kernel layer.

use folo_core::backend::{
    Backend, BinaryOp, ClassSites, Conv2dParams, DetectDecode, FlashAttnParams, LetterboxImage, MuonItem,
    MuonSettings, NormAct, NormReduce, OptimItem, OptimStep, Pool2dParams, QkvNormRopeParams, ReduceOp,
    RunningUpdate, SiteLevel, UnaryOp, View,
};
use folo_core::{CpuStorage, DType as CoreDType, Device, Error, Layout, Result, Shape, Storage};

use super::convert::{
    Core, conv_act, conv_label, elem, f32_only, kdt, nchw, optim_update, pool_window2d, pool2d, reduce_op,
    split3, strided_of,
};
use super::encode::{conv_input, conv_out_len};
use super::storage::Dense;
use super::validate::{check_dtype_eq, check_layout_fits, check_same_shape, inv_shape, not_supported};
use super::{BACKEND_NAME, GpuBackend};
use crate::kernels::ew::EwOp;
use crate::kernels::reduce;
use crate::kernels::strided;
use crate::kernels::{conv, layout, optim, pool_grad, pooling};
use crate::profile;

macro_rules! delegate_backend {
    () => {};
    (fn $name:ident($($a:ident: $t:ty),* $(,)?) -> $r:ty => $m:ident; $($rest:tt)*) => {
        fn $name(&self, $($a: $t),*) -> $r { self.$m($($a),*) }
        delegate_backend!($($rest)*);
    };
    (fn $name:ident($($a:ident: $t:ty),* $(,)?) -> $r:ty => $m:ident($($e:expr),* $(,)?); $($rest:tt)*) => {
        fn $name(&self, $($a: $t),*) -> $r { self.$m($($e),*) }
        delegate_backend!($($rest)*);
    };
}

impl Backend for GpuBackend {
    fn name(&self) -> &'static str {
        BACKEND_NAME
    }
    fn synchronize(&self) -> Result<()> {
        self.ctx.sync().core()
    }
    fn computes_f16(&self) -> bool {
        self.ctx.caps().shader_f16
    }

    fn full(&self, _device: Device, dtype: CoreDType, len: usize, value: f64) -> Result<Storage> {
        let _p = profile::scope(|| format!("full {len}"));
        let dup = |b: u32| (b, b);
        let (p0, p1) = match dtype {
            CoreDType::F32 => dup((value as f32).to_bits()),
            CoreDType::F16 => {
                let b = half::f16::from_f64(value).to_bits() as u32;
                dup(b | (b << 16))
            }
            CoreDType::U8 => dup((value as u8 as u32) * 0x0101_0101),
            CoreDType::U32 => dup(value as u32),
            CoreDType::I64 => {
                let v = value as i64 as u64;
                (v as u32, (v >> 32) as u32)
            }
        };
        let words = (elem(dtype).buffer_bytes(len).core()? / 4) as usize;
        self.alloc_wrap(dtype, len, |out| strided::fill_words(&self.ctx, out, words, p0, p1).core())
    }

    fn alloc_uninit(&self, _device: Device, dtype: CoreDType, len: usize) -> Result<Storage> {
        Ok(self.wrap(dtype, len, self.alloc(dtype, len)?))
    }

    fn upload(&self, _device: Device, data: &CpuStorage) -> Result<Storage> {
        let buf = self.alloc(data.dtype(), data.len())?;
        self.ctx.write(&buf, 0, data.as_bytes()).core()?;
        Ok(self.wrap(data.dtype(), data.len(), buf))
    }

    fn download(&self, src: View<'_>) -> Result<CpuStorage> {
        self.check_fits(&src, "download")?;
        let (dtype, n) = (src.storage.dtype(), src.layout.numel());
        let (eb, off) = (dtype.size_in_bytes(), src.layout.offset() * dtype.size_in_bytes());
        let decode = |bytes: &[u8]| CpuStorage::from_bytes(bytes, dtype);
        if src.layout.is_contiguous() && off.is_multiple_of(4) {
            self.ctx.read_with(self.buf(&src)?, off as u64, (n * eb) as u64, decode).core()?
        } else {
            let d = self.dense(&src)?;
            self.ctx.read_with(d.raw(), 0, (n * eb) as u64, decode).core()?
        }
    }

    fn copy_strided(&self, src: View<'_>) -> Result<Storage> {
        self.check_fits(&src, "copy_strided")?;
        let _p = profile::scope(|| format!("copy_strided {:?}", src.shape().dims()));
        let dtype = src.storage.dtype();
        self.alloc_wrap(dtype, src.layout.numel(), |out| {
            strided::gather_strided(&self.ctx, elem(dtype), self.buf(&src)?, &strided_of(src.layout), out)
                .core()
        })
    }

    fn copy_into(&self, dst: &mut Storage, dst_layout: &Layout, src: View<'_>) -> Result<()> {
        const OP: &str = "copy_into";
        check_same_shape(OP, dst_layout.shape(), src.shape())?;
        check_dtype_eq(OP, dst.dtype(), src.storage.dtype())?;
        check_layout_fits(dst_layout, dst.len(), OP)?;
        check_layout_fits(src.layout, src.storage.len(), OP)?;
        if !dst_layout.is_non_overlapping() {
            return Err(inv_shape(OP, dst_layout.shape(), "destination layout overlaps itself"));
        }
        let _p = profile::scope(|| format!("copy_into {:?}", src.shape().dims()));
        strided::scatter_strided(
            &self.ctx,
            elem(dst.dtype()),
            self.buf(&src)?,
            &strided_of(src.layout),
            self.storage_buf(dst)?,
            &strided_of(dst_layout),
        )
        .core()
    }

    fn cast(&self, src: View<'_>, dtype: CoreDType) -> Result<Storage> {
        self.check_fits(&src, "cast")?;
        let from = src.storage.dtype();
        let _p = profile::scope(|| format!("cast {from}->{dtype} {:?}", src.shape().dims()));
        if from == dtype {
            return self.copy_strided(src);
        }
        let n = src.layout.numel();
        self.alloc_wrap(dtype, n, |out| {
            if !src.layout.is_contiguous() {
                let view = strided_of(src.layout);
                let raw = self.buf(&src)?;
                if strided::try_cast_transposed(&self.ctx, raw, elem(from), &view, out, elem(dtype)).core()? {
                    return Ok(());
                }
            }
            let (buf, offset) = self.contiguous_or_dense(&src)?;
            strided::cast(&self.ctx, buf.raw(), elem(from), offset, out, elem(dtype), n).core()
        })
    }

    fn where_cond(&self, cond: View<'_>, a: View<'_>, b: View<'_>) -> Result<Storage> {
        let cond_u8 = match cond.storage.dtype() {
            CoreDType::F32 => false,
            CoreDType::U8 => true,
            dtype => return Err(Error::UnsupportedDType { op: "where_cond", dtype }),
        };
        self.ew(EwOp::Where { cond_u8 }, a.shape(), [cond, a, b])
    }

    fn reduce(&self, op: ReduceOp, x: View<'_>, dim: usize) -> Result<Storage> {
        let (outer, r, inner) = split3(x.shape().dims(), dim);
        let _p = profile::scope(|| format!("reduce {op:?} {:?} dim {dim}", x.shape().dims()));
        let (xdt, gop) = (x.storage.dtype(), reduce_op(op));
        let dtype = if gop.is_none() { CoreDType::I64 } else { xdt };
        self.alloc_wrap_nonempty(dtype, outer * inner, |out| {
            let wide =
                (gop.is_none() && xdt == CoreDType::F16).then(|| self.cast(x, CoreDType::F32)).transpose()?;
            let wl = Layout::contiguous(x.shape().clone());
            let xd = self.dense(&wide.as_ref().map_or(x, |s| View::new(s, &wl)))?;
            match gop {
                Some(gop) => reduce::reduce_split(&self.ctx, gop, xd.raw(), out, outer, r, inner, kdt(xdt)),
                None => reduce::arg_reduce(&self.ctx, op == ReduceOp::ArgMax, xd.raw(), out, outer, r, inner),
            }
            .core()
        })
    }

    fn softmax(&self, x: View<'_>, dim: usize, log: bool) -> Result<Storage> {
        let _p = profile::scope(|| format!("softmax {:?}", x.shape().dims()));
        let dtype = x.storage.dtype();
        self.alloc_wrap_nonempty(dtype, x.layout.numel(), |out| {
            let xd = self.dense(&x)?;
            reduce::softmax_dim(&self.ctx, xd.raw(), out, split3(x.shape().dims(), dim), log, kdt(dtype))
                .core()
        })
    }

    fn layer_norm(
        &self,
        x: View<'_>,
        w: Option<View<'_>>,
        b: Option<View<'_>>,
        eps: f32,
    ) -> Result<(Storage, Storage, Storage)> {
        let (y, mean, rstd) = self.run_norm_fwd("layer_norm", x, w, b, eps, true)?;
        Ok((y, mean.expect("layer_norm mean"), rstd))
    }

    fn rms_norm(&self, x: View<'_>, w: Option<View<'_>>, eps: f32) -> Result<(Storage, Storage)> {
        let (y, _, rstd) = self.run_norm_fwd("rms_norm", x, w, None, eps, false)?;
        Ok((y, rstd))
    }

    fn rms_norm_backward(
        &self,
        x: View<'_>,
        grad: View<'_>,
        w: Option<View<'_>>,
        rstd: View<'_>,
        need_w: bool,
    ) -> Result<(Storage, Option<Storage>)> {
        let (dx, dw, _) = self.run_norm_bwd("rms_norm_backward", x, grad, w, None, rstd, need_w, false)?;
        Ok((dx, dw))
    }

    fn group_norm_backward(
        &self,
        x: View<'_>,
        grad: View<'_>,
        num_groups: usize,
        w: Option<View<'_>>,
        stats: View<'_>,
        need_x: bool,
        need_w: bool,
        need_b: bool,
    ) -> Result<(Option<Storage>, Option<Storage>, Option<Storage>)> {
        let [dx, dw, db, _, _] = self.run_group_norm_bwd_impl(
            "group_norm_backward",
            x,
            grad,
            num_groups,
            w,
            None,
            None,
            None,
            stats,
            NormAct::None,
            [need_x, need_w, need_b, false, false],
        )?;
        Ok((dx, dw, db))
    }

    fn conv2d_backward_input(
        &self,
        grad: View<'_>,
        w: View<'_>,
        input_shape: &Shape,
        p: &Conv2dParams,
    ) -> Result<Storage> {
        let dtype = grad.storage.dtype();
        let d = self.conv_desc(input_shape, w.shape(), p, dtype);
        let _p = profile::scope(|| format!("conv_bwd_in {}", conv_label(&d)));
        self.alloc_wrap(dtype, input_shape.numel(), |out| {
            let (gd, wd) = (self.dense(&grad)?, self.dense(&w)?);
            let per = (grad.shape().numel().checked_div(d.n).unwrap_or(0), d.c_in * d.h * d.w);
            self.conv_by_batch(&d, (gd.raw(), per.0), (out, per.1), |d, g, gx| {
                conv::conv2d_backward_input(&self.ctx, d, g, wd.raw(), gx)
            })
        })
    }

    fn conv2d_backward_weight_as(
        &self,
        x: View<'_>,
        grad: View<'_>,
        weight_shape: &Shape,
        p: &Conv2dParams,
        out_dtype: CoreDType,
    ) -> Result<Storage> {
        let d = self.conv_desc(x.shape(), weight_shape, p, x.storage.dtype());
        let _p = profile::scope(|| format!("conv_bwd_w {}", conv_label(&d)));
        self.alloc_wrap(out_dtype, weight_shape.numel(), |out| {
            let (xd, gd) = (self.dense(&x)?, self.dense(&grad)?);
            conv::conv2d_backward_weight_as(&self.ctx, &d, xd.raw(), gd.raw(), out, kdt(out_dtype)).core()
        })
    }

    fn conv2d_act(
        &self,
        x: View<'_>,
        w: View<'_>,
        bias: Option<View<'_>>,
        p: &Conv2dParams,
        act: Option<UnaryOp>,
    ) -> Result<Storage> {
        let dtype = x.storage.dtype();
        let mut d = self.conv_desc(x.shape(), w.shape(), p, dtype);
        d.act = conv_act(act).ok_or_else(|| not_supported("conv2d_act"))?;
        let _p = profile::scope(|| format!("conv {}", conv_label(&d)));
        let ((oh, ow), out_len) = conv_out_len(&d)?;
        self.alloc_wrap(dtype, out_len, |out| {
            let (wd, bd) = (self.dense(&w)?, self.dense_opt(&bias)?);
            let bias = bd.as_ref().map(Dense::raw);
            if !d.is_depthwise()
                && d.n * d.groups <= 65535
                && let Some(at) = conv_input(&x)
            {
                return conv::conv2d_input(&self.ctx, &d, (self.buf(&x)?, at), wd.raw(), bias, out, None)
                    .map(drop)
                    .core();
            }
            let xd = self.dense(&x)?;
            let per = (d.c_in * d.h * d.w, d.c_out * oh * ow);
            self.conv_by_batch(&d, (xd.raw(), per.0), (out, per.1), |d, x, y| {
                conv::conv2d(&self.ctx, d, x, wd.raw(), bias, y).map(drop)
            })
        })
    }

    fn max_pool2d(&self, x: View<'_>, p: &Pool2dParams) -> Result<(Storage, Storage)> {
        let _p = profile::scope(|| format!("max_pool {:?}", x.shape().dims()));
        let (planes, win, len) = self.pool_setup(&x, p)?;
        let dtype = x.storage.dtype();
        let (vals, idx) = (self.alloc(dtype, len)?, self.alloc(CoreDType::I64, len)?);
        let xd = self.dense(&x)?;
        pool_grad::max_pool2d_indices(&self.ctx, xd.raw(), vals.raw(), idx.raw(), planes, &win, kdt(dtype))
            .core()?;
        Ok((self.wrap(dtype, len, vals), self.wrap(CoreDType::I64, len, idx)))
    }

    fn max_pool2d_values(&self, x: View<'_>, p: &Pool2dParams) -> Result<Storage> {
        let (n, c, h, w) = nchw(x.shape());
        let _p = profile::scope(|| format!("max_pool_values {:?}", x.shape().dims()));
        let win = pool_window2d(p);
        if win.check_limits().is_err() {
            return Ok(self.max_pool2d(x, p)?.0);
        }
        let (oh, ow) = win.output(h, w).core()?;
        let (len, dtype) = (crate::kernels::prod(&[n, c, oh, ow]).core()?, x.storage.dtype());
        self.alloc_wrap(dtype, len, |vals| {
            let xd = self.dense(&x)?;
            pooling::max_pool2d(&self.ctx, xd.raw(), vals, n * c, h, w, &win, kdt(dtype)).map(drop).core()
        })
    }

    fn max_pool2d_backward(
        &self,
        grad: View<'_>,
        indices: View<'_>,
        input_shape: &Shape,
        p: &Pool2dParams,
    ) -> Result<Storage> {
        check_dtype_eq("max_pool2d_backward", CoreDType::I64, indices.storage.dtype())?;
        let (dtype, (n, c, h, w)) = (grad.storage.dtype(), nchw(input_shape));
        let _p = profile::scope(|| format!("max_pool_bwd {:?}", input_shape.dims()));
        self.alloc_wrap(dtype, input_shape.numel(), |out| {
            let (gd, id) = (self.dense(&grad)?, self.dense(&indices)?);
            pool_grad::max_pool2d_backward(
                &self.ctx,
                gd.raw(),
                id.raw(),
                out,
                (n * c, h, w),
                &pool2d(p),
                kdt(dtype),
            )
            .core()
        })
    }

    fn avg_pool2d(&self, x: View<'_>, p: &Pool2dParams) -> Result<Storage> {
        let dtype = x.storage.dtype();
        if dtype == CoreDType::F16 && !self.ctx.caps().shader_f16 {
            return self.via_f32(x, |x| self.avg_pool2d(x, p));
        }
        let _p = profile::scope(|| format!("avg_pool {:?}", x.shape().dims()));
        let (planes, win, len) = self.pool_setup(&x, p)?;
        self.alloc_wrap(dtype, len, |out| {
            let xd = self.dense(&x)?;
            pool_grad::avg_pool2d(&self.ctx, xd.raw(), out, planes, &win, kdt(dtype)).map(drop).core()
        })
    }

    fn avg_pool2d_backward(&self, grad: View<'_>, input_shape: &Shape, p: &Pool2dParams) -> Result<Storage> {
        let dtype = grad.storage.dtype();
        if dtype == CoreDType::F16 && !self.ctx.caps().shader_f16 {
            f32_only(&grad, "avg_pool2d_backward")?;
        }
        let _p = profile::scope(|| format!("avg_pool_bwd {:?}", input_shape.dims()));
        let (n, c, h, w) = nchw(input_shape);
        self.alloc_wrap(dtype, input_shape.numel(), |out| {
            let gd = self.dense(&grad)?;
            pool_grad::avg_pool2d_backward(&self.ctx, gd.raw(), out, (n * c, h, w), &pool2d(p), kdt(dtype))
                .core()
        })
    }

    fn adaptive_avg_pool2d(&self, x: View<'_>, out_hw: [usize; 2]) -> Result<Storage> {
        self.via_f32(x, |x| {
            let (n, c, h, w) = nchw(x.shape());
            self.alloc_wrap(CoreDType::F32, n * c * out_hw[0] * out_hw[1], |out| {
                let xd = self.dense(&x)?;
                pool_grad::adaptive_avg_pool2d(
                    &self.ctx,
                    xd.raw(),
                    out,
                    (n * c, h, w),
                    (out_hw[0], out_hw[1]),
                )
                .core()
            })
        })
    }

    fn adaptive_avg_pool2d_backward(&self, grad: View<'_>, input_shape: &Shape) -> Result<Storage> {
        f32_only(&grad, "adaptive_avg_pool2d_backward")?;
        let ((n, c, h, w), (_, _, oh, ow)) = (nchw(input_shape), nchw(grad.shape()));
        self.alloc_wrap(CoreDType::F32, input_shape.numel(), |out| {
            let gd = self.dense(&grad)?;
            pool_grad::adaptive_avg_pool2d_backward(&self.ctx, gd.raw(), out, (n * c, h, w), (oh, ow)).core()
        })
    }

    fn upsample_nearest2d(&self, x: View<'_>, scale: [usize; 2]) -> Result<Storage> {
        let _p = profile::scope(|| format!("upsample {:?}", x.shape().dims()));
        let (n, c, h, w) = nchw(x.shape());
        let (oh, ow, dtype) = (h * scale[0], w * scale[1], x.storage.dtype());
        self.alloc_wrap_nonempty(dtype, n * c * oh * ow, |out| {
            let xd = self.dense(&x)?;
            layout::upsample_nearest2d(&self.ctx, xd.raw(), out, n * c, h, w, oh, ow, kdt(dtype)).core()
        })
    }

    fn space_to_depth_2x2(&self, x: View<'_>) -> Result<Storage> {
        let dtype = x.storage.dtype();
        if !matches!(dtype, CoreDType::F32 | CoreDType::F16) {
            return Err(not_supported("space_to_depth_2x2"));
        }
        let _p = profile::scope(|| format!("space_to_depth_2x2 {:?}", x.shape().dims()));
        let (b, c, h, w) = nchw(x.shape());
        self.alloc_wrap_nonempty(dtype, x.layout.numel(), |out| {
            let xd = self.dense(&x)?;
            layout::space_to_depth_2x2(&self.ctx, xd.raw(), out, b, c, h, w, kdt(dtype)).core()
        })
    }

    fn topk(&self, x: View<'_>, k: usize, largest: bool) -> Result<(Storage, Storage)> {
        let d = *x.shape().dims().last().unwrap_or(&1);
        let rows = x.layout.numel().checked_div(d).unwrap_or(0);
        let len = rows * k;
        let (vals, idx) = (self.alloc(CoreDType::F32, len)?, self.alloc(CoreDType::I64, len)?);
        if len > 0 {
            let xd = self.dense(&x)?;
            reduce::topk(&self.ctx, xd.raw(), vals.raw(), idx.raw(), rows, d, k, largest).core()?;
        }
        Ok((self.wrap(CoreDType::F32, len, vals), self.wrap(CoreDType::I64, len, idx)))
    }

    fn optimizer_step(
        &self,
        param: &mut Storage,
        grad: View<'_>,
        state: &mut [&mut Storage],
        step: &OptimStep,
    ) -> Result<()> {
        let _p = profile::scope(|| "optim".to_string());
        let u = optim_update(step).ok_or_else(|| not_supported("optimizer_step"))?;
        let (gd, (s0, s1)) = (self.dense(&grad)?, self.state_pair(state)?);
        optim::optimizer_step(&self.ctx, &u, self.storage_buf(param)?, gd.raw(), s0, s1, grad.layout.numel())
            .core()
    }

    fn optimizer_step_many(&self, items: &mut [OptimItem<'_>], step: &OptimStep) -> Result<()> {
        let _p = profile::scope(|| "optim_many".to_string());
        let u = optim_update(step).ok_or_else(|| not_supported("optimizer_step_many"))?;
        let grads = items.iter().map(|it| self.dense(&it.grad)).collect::<Result<Vec<_>>>()?;
        let many = items
            .iter()
            .zip(&grads)
            .map(|(it, g)| -> Result<_> {
                let (s0, s1) = self.state_pair(&it.state)?;
                Ok(optim::ManyItem {
                    p: self.storage_buf(it.param)?,
                    g: g.raw(),
                    s0,
                    s1,
                    n: it.grad.layout.numel(),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        optim::optimizer_step_many(&self.ctx, &u, &many).core()
    }

    fn optimizer_step_many_hetero(&self, items: &mut [OptimItem<'_>], steps: &[OptimStep]) -> Result<()> {
        let _p = profile::scope(|| "optim_many_hetero".to_string());
        if items.len() != steps.len() {
            return Err(Error::InvalidArgument {
                op: "optimizer_step_many_hetero",
                msg: "items/steps length mismatch".into(),
            });
        }
        let updates = steps
            .iter()
            .map(|s| optim_update(s).ok_or_else(|| not_supported("optimizer_step_many_hetero")))
            .collect::<Result<Vec<_>>>()?;
        let grads = items.iter().map(|it| self.dense(&it.grad)).collect::<Result<Vec<_>>>()?;
        let many = items
            .iter()
            .zip(&grads)
            .zip(updates)
            .map(|((it, g), update)| -> Result<_> {
                let (s0, s1) = self.state_pair(&it.state)?;
                Ok(optim::ManyHeteroItem {
                    p: self.storage_buf(it.param)?,
                    g: g.raw(),
                    s0,
                    s1,
                    n: it.grad.layout.numel(),
                    update,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        optim::optimizer_step_many_hetero(&self.ctx, &many).core()
    }

    fn unscale_check_many(
        &self,
        xs: &mut [&mut Storage],
        ns: &[usize],
        factor: f32,
        flag: &mut Storage,
    ) -> Result<()> {
        let _p = profile::scope(|| "unscale_many".to_string());
        optim::unscale_check_many(&self.ctx, &self.storage_bufs(xs, ns)?, factor, self.storage_buf(flag)?)
            .core()
    }

    fn unscale_norm_clip_prepare(
        &self,
        xs: &mut [&mut Storage],
        ns: &[usize],
        factor: f32,
        max_norm: f32,
    ) -> Result<(Storage, Storage, Storage)> {
        let _p = profile::scope(|| "unscale_norm_clip_prepare".to_string());
        let bufs = self.storage_bufs(xs, ns)?;
        let n_part = optim::norm_partials_len(ns);
        let part = self.alloc(CoreDType::F32, n_part.max(1) * 2)?;
        // Allocate the outputs before encoding: a failure here must not leave the gradients already unscaled.
        let (fin, f1, f2) =
            (self.alloc(CoreDType::F32, 1)?, self.alloc(CoreDType::F32, 1)?, self.alloc(CoreDType::F32, 1)?);
        let write_unscaled = factor != 1.0;
        optim::unscale_check_and_norm_many(&self.ctx, &bufs, factor, write_unscaled, None, part.raw())
            .core()?;
        optim::reduce_scaled_norm_clip(
            &self.ctx,
            part.raw(),
            n_part,
            max_norm,
            fin.raw(),
            f1.raw(),
            f2.raw(),
        )
        .core()?;
        Ok((
            self.wrap(CoreDType::F32, 1, fin),
            self.wrap(CoreDType::F32, 1, f1),
            self.wrap(CoreDType::F32, 1, f2),
        ))
    }

    fn scaled_norm_many(&self, xs: &[View<'_>]) -> Result<Storage> {
        let _p = profile::scope(|| "scaled_norm_many".to_string());
        let dense = xs.iter().map(|v| self.dense(v)).collect::<Result<Vec<_>>>()?;
        let bufs: Vec<_> = dense.iter().zip(xs).map(|(d, v)| (d.raw(), v.layout.numel())).collect();
        let ns: Vec<usize> = bufs.iter().map(|b| b.1).collect();
        let n_part = optim::norm_partials_len(&ns);
        let part = self.alloc(CoreDType::F32, n_part.max(1) * 2)?;
        optim::unscale_check_and_norm_many(&self.ctx, &bufs, 1.0, false, None, part.raw()).core()?;
        let out = self.alloc(CoreDType::F32, 2)?;
        optim::reduce_scaled_norm(&self.ctx, part.raw(), n_part, out.raw()).core()?;
        Ok(self.wrap(CoreDType::F32, 2, out))
    }

    fn norm_partials_many(&self, xs: &[View<'_>], op: NormReduce, h: Option<View<'_>>) -> Result<Storage> {
        let _p = profile::scope(|| "norm_partials_many".to_string());
        let op = match op {
            NormReduce::AbsMax => optim::NormPartial::AbsMax,
            NormReduce::ScaledSquares => optim::NormPartial::ScaledSquares,
            _ => return Err(not_supported("norm_partials_many")),
        };
        let dense = xs.iter().map(|v| self.dense(v)).collect::<Result<Vec<_>>>()?;
        let bufs: Vec<_> = dense.iter().zip(xs).map(|(d, v)| (d.raw(), v.layout.numel())).collect();
        let hd = self.dense_opt(&h)?;
        let ns: Vec<usize> = bufs.iter().map(|b| b.1).collect();
        let n = optim::norm_partials_len(&ns);
        let out = self.alloc(CoreDType::F32, n.max(1))?;
        optim::norm_partials_many(&self.ctx, op, &bufs, hd.as_ref().map(Dense::raw), out.raw()).core()?;
        Ok(self.wrap(CoreDType::F32, n, out))
    }

    fn scale_many(&self, xs: &mut [&mut Storage], ns: &[usize], f1: View<'_>, f2: View<'_>) -> Result<()> {
        let _p = profile::scope(|| "scale_many".to_string());
        let (d1, d2) = (self.dense(&f1)?, self.dense(&f2)?);
        optim::scale_many(&self.ctx, &self.storage_bufs(xs, ns)?, d1.raw(), d2.raw()).core()
    }

    fn unscale_check(&self, x: &mut Storage, n: usize, factor: f32, flag: &mut Storage) -> Result<()> {
        let _p = profile::scope(|| "unscale".to_string());
        optim::unscale_check(&self.ctx, self.storage_buf(x)?, n, factor, self.storage_buf(flag)?).core()
    }

    delegate_backend! {
        fn unary(op: UnaryOp, x: View<'_>) -> Result<Storage> => ew(EwOp::Unary(op), x.shape(), [x]);
        fn unary_backward(op: UnaryOp, x: View<'_>, grad: View<'_>) -> Result<Storage>
            => ew(EwOp::UnaryBackward(op), x.shape(), [x, grad]);
        fn binary(op: BinaryOp, a: View<'_>, b: View<'_>) -> Result<Storage>
            => ew(EwOp::Binary(op), a.shape(), [a, b]);
        fn reduce_as(op: ReduceOp, x: View<'_>, dim: usize, out: CoreDType) -> Result<Storage>
            => run_reduce_as;
        fn reduce_var(x: View<'_>, dim: usize, unbiased: bool) -> Result<Storage> => run_reduce_var;
        fn softmax_backward(y: View<'_>, grad: View<'_>, dim: usize, log: bool) -> Result<Storage>
            => run_softmax_backward;
        fn layer_norm_backward(
            x: View<'_>, grad: View<'_>, w: Option<View<'_>>, mean: View<'_>, rstd: View<'_>, need_w: bool,
            need_b: bool
        ) -> Result<(Storage, Option<Storage>, Option<Storage>)>
            => run_norm_bwd("layer_norm_backward", x, grad, w, Some(mean), rstd, need_w, need_b);
        fn group_norm(
            x: View<'_>, num_groups: usize, w: Option<View<'_>>, b: Option<View<'_>>, eps: f32
        ) -> Result<(Storage, Storage)>
            => run_group_norm_fwd_impl("group_norm", x, num_groups, w, b, None, None, eps, NormAct::None);
        fn group_norm_film_act(
            x: View<'_>, num_groups: usize, w: Option<View<'_>>, b: Option<View<'_>>, fs: Option<View<'_>>,
            fb: Option<View<'_>>, eps: f32, act: NormAct
        ) -> Result<(Storage, Storage)>
            => run_group_norm_fwd_impl("group_norm_film_act", x, num_groups, w, b, fs, fb, eps, act);
        fn group_norm_film_act_backward(
            x: View<'_>, grad: View<'_>, num_groups: usize, w: Option<View<'_>>, b: Option<View<'_>>,
            fs: Option<View<'_>>, fb: Option<View<'_>>, stats: View<'_>, act: NormAct, need: [bool; 5]
        ) -> Result<[Option<Storage>; 5]>
            => run_group_norm_bwd_impl(
                "group_norm_film_act_backward", x, grad, num_groups, w, b, fs, fb, stats, act, need
            );
        fn layer_norm_adaln(
            x: View<'_>, w: Option<View<'_>>, b: Option<View<'_>>, sc: Option<View<'_>>,
            sh: Option<View<'_>>, eps: f32
        ) -> Result<(Storage, Storage)> => run_layer_norm_adaln_fwd;
        fn layer_norm_adaln_backward(
            x: View<'_>, grad: View<'_>, w: Option<View<'_>>, b: Option<View<'_>>, sc: Option<View<'_>>,
            sh: Option<View<'_>>, stats: View<'_>, need: [bool; 5]
        ) -> Result<[Option<Storage>; 5]> => run_layer_norm_adaln_bwd;
        fn swiglu(gate: View<'_>, up: View<'_>) -> Result<Storage> => run_swiglu_fwd;
        fn swiglu_backward(
            gate: View<'_>, up: View<'_>, grad: View<'_>, need_gate: bool, need_up: bool
        ) -> Result<(Option<Storage>, Option<Storage>)> => run_swiglu_bwd;
        fn swiglu_split(gate_up: View<'_>) -> Result<Storage> => run_swiglu_split_fwd;
        fn swiglu_split_backward(gate_up: View<'_>, grad: View<'_>) -> Result<Storage>
            => run_swiglu_split_bwd;
        fn rope2d(
            x: View<'_>, cos_h: View<'_>, sin_h: View<'_>, cos_w: View<'_>, sin_w: View<'_>, inverse: bool
        ) -> Result<Storage> => run_rope2d;
        fn matmul(a: View<'_>, b: View<'_>) -> Result<Storage>
            => encode_matmul("matmul", a, b, 1.0, a.storage.dtype());
        fn matmul_as(a: View<'_>, b: View<'_>, alpha: f32, out: CoreDType) -> Result<Storage>
            => run_matmul_as;
        fn conv2d(x: View<'_>, w: View<'_>, bias: Option<View<'_>>, p: &Conv2dParams) -> Result<Storage>
            => conv2d_act(x, w, bias, p, None);
        fn conv2d_backward_weight(
            x: View<'_>, grad: View<'_>, w_shape: &Shape, p: &Conv2dParams
        ) -> Result<Storage> => conv2d_backward_weight_as(x, grad, w_shape, p, x.storage.dtype());
        fn conv2d_add(
            x: View<'_>, w: View<'_>, bias: Option<View<'_>>, res: View<'_>, p: &Conv2dParams
        ) -> Result<Storage> => run_conv2d_add;
        fn conv2d_up2x(x: View<'_>, w: View<'_>, bias: Option<View<'_>>) -> Result<Storage>
            => run_conv2d_up2x;
        fn conv2d_up2x_backward_input(grad: View<'_>, w: View<'_>, input_shape: &Shape) -> Result<Storage>
            => run_conv2d_up2x_backward_input;
        fn conv2d_up2x_backward_weight_as(
            x: View<'_>, grad: View<'_>, weight_shape: &Shape, out_dtype: CoreDType
        ) -> Result<Storage> => run_conv2d_up2x_backward_weight_as;
        fn conv2d_act_sites(
            x: View<'_>, w: View<'_>, bias: Option<View<'_>>, p: &Conv2dParams, act: Option<UnaryOp>,
            sites: View<'_>, to_map: bool
        ) -> Result<Storage> => sites_conv;
        fn conv2d_act_cat(
            xs: &[View<'_>], w: View<'_>, bias: Option<View<'_>>, p: &Conv2dParams, act: Option<UnaryOp>
        ) -> Result<Storage> => run_conv2d_act_cat;
        fn batch_norm_act(
            x: View<'_>, w: View<'_>, b: View<'_>, eps: f32, act: Option<UnaryOp>,
            running: Option<RunningUpdate<'_>>
        ) -> Result<(Storage, Storage, Storage)> => run_batch_norm_act;
        fn batch_norm_act_backward(
            x: View<'_>, grad: View<'_>, w: View<'_>, b: View<'_>, mean: View<'_>, invstd: View<'_>,
            act: Option<UnaryOp>
        ) -> Result<(Storage, Storage, Storage)> => run_batch_norm_act_backward;
        fn upsample_nearest2d_backward(grad: View<'_>, scale: [usize; 2]) -> Result<Storage>
            => run_upsample_nearest2d_backward;
        fn index_select(x: View<'_>, dim: usize, idx: View<'_>) -> Result<Storage>
            => run_gather("index_select", x, dim, idx, None);
        fn index_add(x: View<'_>, dim: usize, idx: View<'_>, src: View<'_>) -> Result<Storage>
            => run_scatter("index_add", x, dim, idx, src, None);
        fn gather(x: View<'_>, dim: usize, idx: View<'_>) -> Result<Storage>
            => run_gather("gather", x, dim, idx, Some(idx.shape().dims()[dim]));
        fn scatter_add(x: View<'_>, dim: usize, idx: View<'_>, src: View<'_>) -> Result<Storage>
            => run_scatter("scatter_add", x, dim, idx, src, Some(idx.shape().dims()[dim]));
        fn index_select_backward(grad: View<'_>, dim: usize, idx: View<'_>, shape: &Shape) -> Result<Storage>
            => run_index_backward(grad, dim, idx, shape, false);
        fn gather_backward(grad: View<'_>, dim: usize, idx: View<'_>, shape: &Shape) -> Result<Storage>
            => run_index_backward(grad, dim, idx, shape, true);
        fn muon_step_many(items: &mut [MuonItem<'_>], s: &MuonSettings) -> Result<()> => run_muon_step_many;
        fn u8_to_float_scale(input: View<'_>, scale: f32, out_dtype: CoreDType) -> Result<Storage>
            => run_u8_to_float_scale;
        fn letterbox_rgb8(
            images: &[View<'_>], taps: View<'_>, geoms: &[LetterboxImage], out_hw: [usize; 2],
            pad_value: u8, scale: f32, dtype: CoreDType
        ) -> Result<Storage> => run_letterbox_rgb8;
        fn detect_candidates_with_iou(
            box_raw: View<'_>, cls_raw: View<'_>, iou_raw: Option<View<'_>>, anchors: View<'_>,
            p: &DetectDecode, iou_alpha: f32
        ) -> Result<Storage> => run_detect_candidates;
        fn detect_class_sites(cls: View<'_>, p: &ClassSites) -> Result<(Storage, Storage, Storage)>
            => class_sites;
        fn detect_decode_sites(levels: &[SiteLevel<'_>], reg_max: usize) -> Result<Storage> => decode_sites;
        fn rand_uniform_philox(
            _dev: Device, dtype: CoreDType, len: usize, lo: f32, hi: f32, key: u64, offset: u64
        ) -> Result<Storage> => run_rand_uniform_philox(dtype, len, lo, hi, key, offset);
        fn rand_normal_philox(
            _dev: Device, dtype: CoreDType, len: usize, mean: f32, std: f32, key: u64, offset: u64
        ) -> Result<Storage> => run_rand_normal_philox(dtype, len, mean, std, key, offset);
        fn cast_many_f32_to_f16(srcs: &[View<'_>]) -> Result<Vec<Storage>> => run_cast_many_f32_to_f16;
        fn qkv_qk_norm_rope2d(
            qkv: View<'_>, p: &QkvNormRopeParams<'_>
        ) -> Result<(Storage, Storage, Storage, Option<Storage>)> => run_qkv_qk_norm_rope2d;
        fn qkv_qk_norm_rope2d_backward(
            qkv: View<'_>, dq: Option<View<'_>>, dk: Option<View<'_>>, dv: Option<View<'_>>,
            rstd_qk: Option<View<'_>>, p: &QkvNormRopeParams<'_>, need: [bool; 3]
        ) -> Result<(Option<Storage>, Option<Storage>, Option<Storage>)> => run_qkv_qk_norm_rope2d_backward;
        fn flash_attn(
            q: View<'_>, k: View<'_>, v: View<'_>, p: &FlashAttnParams
        ) -> Result<(Storage, Option<Storage>)> => run_flash_attn;
        fn flash_attn_backward(
            q: View<'_>, k: View<'_>, v: View<'_>, o: View<'_>, grad: View<'_>, lse: View<'_>,
            p: &FlashAttnParams, need: [bool; 3]
        ) -> Result<[Option<Storage>; 3]> => run_flash_attn_backward;
        fn peak_suppress(cls: View<'_>, alpha: View<'_>, gate: View<'_>) -> Result<Storage>
            => run_peak_suppress;
        fn peak_suppress_backward(
            cls: View<'_>, alpha: View<'_>, gate: View<'_>, grad: View<'_>, need: [bool; 3]
        ) -> Result<[Option<Storage>; 3]> => run_peak_suppress_backward;
    }
}
