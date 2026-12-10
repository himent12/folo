//! folo-core's [`Backend`] trait for [`GpuBackend`]: maps each op onto the kernel layer.

use folo_core::backend::{
    Backend, BinaryOp, ClassSites, Conv2dParams, DetectDecode, LetterboxImage, MuonItem, MuonSettings,
    NormAct, NormReduce, OptimItem, OptimStep, Pool2dParams, ReduceOp, RunningUpdate, SiteLevel, UnaryOp,
    View,
};
use folo_core::{CpuStorage, DType as CoreDType, Device, Error, Layout, Result, Shape, Storage};

use super::convert::{
    Core, conv_act, conv_label, elem, f32_only, kdt, nchw, optim_update, pool2d, split3, strided_of,
};
use super::encode::conv_input;
use super::storage::Dense;
use super::{BACKEND_NAME, GpuBackend, core_err};
use crate::error::GpuError;
use crate::kernels::ew::EwOp;
use crate::kernels::gemm_cat::{CAT_STORAGE_BUFFERS, MAX_CAT_PARTS};
use crate::kernels::reduce::{self, ReduceOp as GpuReduce};
use crate::kernels::strided::{self, Indices};
use crate::kernels::{conv, layout, muon, optim, pool_grad, pooling, vision};
use crate::profile;

impl GpuBackend {
    fn via_f32(&self, x: View<'_>, f: impl FnOnce(View<'_>) -> Result<Storage>) -> Result<Storage> {
        if x.storage.dtype() != CoreDType::F16 {
            return f(x);
        }
        let tmp = self.cast(x, CoreDType::F32)?;
        let out = f(View::new(&tmp, &Layout::contiguous(x.shape().clone())))?;
        let whole = Layout::contiguous(Shape::new(&[out.len()]));
        self.cast(View::new(&out, &whole), CoreDType::F16)
    }

    fn run_scatter(
        &self,
        op: &'static str,
        x: View<'_>,
        dim: usize,
        idx: View<'_>,
        src: View<'_>,
        di: Option<usize>,
    ) -> Result<Storage> {
        let dims = split3(x.shape().dims(), dim);
        let out = self.copy_strided(x)?;
        let ((id, i64), sd) = (self.indices(&idx, op)?, self.dense(&src)?);
        let (ix, ob) = (Indices { buf: id.raw(), i64, len: idx.layout.numel() }, self.storage_buf(&out)?);
        match di {
            None => strided::index_add(&self.ctx, ob, dims, ix, sd.raw()).core()?,
            Some(di) => strided::scatter_add(&self.ctx, ob, dims, ix, di, sd.raw()).core()?,
        }
        Ok(out)
    }

    fn run_gather(
        &self,
        op: &'static str,
        x: View<'_>,
        dim: usize,
        idx: View<'_>,
        di: Option<usize>,
    ) -> Result<Storage> {
        let (dtype, dims, l) = (x.storage.dtype(), split3(x.shape().dims(), dim), idx.layout.numel());
        let len = if di.is_some() { l } else { dims.0 * l * dims.2 };
        self.alloc_wrap(dtype, len, |out| {
            let ((id, i64), xd) = (self.indices(&idx, op)?, self.dense(&x)?);
            let ix = Indices { buf: id.raw(), i64, len: l };
            match di {
                None => strided::index_select(&self.ctx, elem(dtype), xd.raw(), dims, ix, out).core(),
                Some(di) => strided::gather(&self.ctx, elem(dtype), xd.raw(), dims, ix, di, out).core(),
            }
        })
    }

    fn pool_setup(
        &self,
        x: &View<'_>,
        p: &Pool2dParams,
    ) -> Result<((usize, usize, usize), pool_grad::Pool2d, usize)> {
        let (n, c, h, w) = nchw(x.shape());
        let win = pool2d(p);
        let (oh, ow) = win.output(h, w).core()?;
        let len = crate::kernels::prod(&[n, c, oh, ow]).core()?;
        Ok(((n * c, h, w), win, len))
    }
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
        let (p0, p1) = match dtype {
            CoreDType::F32 => {
                let b = (value as f32).to_bits();
                (b, b)
            }
            CoreDType::F16 => {
                let b = half::f16::from_f64(value).to_bits() as u32;
                (b | b << 16, b | b << 16)
            }
            CoreDType::U8 => {
                let b = (value as u8 as u32) * 0x0101_0101;
                (b, b)
            }
            CoreDType::U32 => (value as u32, value as u32),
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
        let op = "copy_into";
        if dst_layout.shape() != src.shape() {
            return Err(Error::ShapeMismatch {
                op,
                lhs: dst_layout.shape().clone(),
                rhs: src.shape().clone(),
            });
        }
        if dst.dtype() != src.storage.dtype() {
            return Err(Error::DTypeMismatch { op, expected: dst.dtype(), got: src.storage.dtype() });
        }
        if !dst_layout.fits(dst.len()) || !src.layout.fits(src.storage.len()) {
            return Err(Error::InvalidShape {
                op,
                shape: dst_layout.shape().clone(),
                msg: "layout reaches outside its storage".into(),
            });
        }
        if !dst_layout.is_non_overlapping() {
            return Err(Error::InvalidShape {
                op,
                shape: dst_layout.shape().clone(),
                msg: "destination layout overlaps itself".into(),
            });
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
            let (buf, offset) = self.contiguous_or_dense(&src)?;
            strided::cast(&self.ctx, buf.raw(), elem(from), offset, out, elem(dtype), n).core()
        })
    }

    fn unary(&self, op: UnaryOp, x: View<'_>) -> Result<Storage> {
        self.ew(EwOp::Unary(op), x.shape(), &[x])
    }
    fn unary_backward(&self, op: UnaryOp, x: View<'_>, grad: View<'_>) -> Result<Storage> {
        self.ew(EwOp::UnaryBackward(op), x.shape(), &[x, grad])
    }
    fn binary(&self, op: BinaryOp, a: View<'_>, b: View<'_>) -> Result<Storage> {
        self.ew(EwOp::Binary(op), a.shape(), &[a, b])
    }

    fn where_cond(&self, cond: View<'_>, a: View<'_>, b: View<'_>) -> Result<Storage> {
        let cond_u8 = match cond.storage.dtype() {
            CoreDType::F32 => false,
            CoreDType::U8 => true,
            dtype => return Err(Error::UnsupportedDType { op: "where_cond", dtype }),
        };
        self.ew(EwOp::Where { cond_u8 }, a.shape(), &[cond, a, b])
    }

    fn reduce(&self, op: ReduceOp, x: View<'_>, dim: usize) -> Result<Storage> {
        let (outer, r, inner) = split3(x.shape().dims(), dim);
        let _p = profile::scope(|| format!("reduce {op:?} {:?} dim {dim}", x.shape().dims()));
        let (xdt, arg) = (x.storage.dtype(), matches!(op, ReduceOp::ArgMax | ReduceOp::ArgMin));
        let dtype = if arg { CoreDType::I64 } else { xdt };
        self.alloc_wrap_nonempty(dtype, outer * inner, |out| {
            let wide = (arg && xdt == CoreDType::F16).then(|| self.cast(x, CoreDType::F32)).transpose()?;
            let wl = Layout::contiguous(x.shape().clone());
            let xd = self.dense(&wide.as_ref().map_or(x, |s| View::new(s, &wl)))?;
            match op {
                ReduceOp::Sum | ReduceOp::Max | ReduceOp::Min => {
                    let gop = match op {
                        ReduceOp::Sum => GpuReduce::Sum,
                        ReduceOp::Max => GpuReduce::Max,
                        _ => GpuReduce::Min,
                    };
                    reduce::reduce_split(&self.ctx, gop, xd.raw(), out, outer, r, inner, kdt(xdt))
                }
                _ => reduce::arg_reduce(&self.ctx, op == ReduceOp::ArgMax, xd.raw(), out, outer, r, inner),
            }
            .core()
        })
    }

    fn reduce_as(&self, op: ReduceOp, x: View<'_>, dim: usize, out: CoreDType) -> Result<Storage> {
        self.run_reduce_as(op, x, dim, out)
    }

    fn reduce_var(&self, x: View<'_>, dim: usize, unbiased: bool) -> Result<Storage> {
        self.run_reduce_var(x, dim, unbiased)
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

    fn softmax_backward(&self, y: View<'_>, grad: View<'_>, dim: usize, log: bool) -> Result<Storage> {
        self.run_softmax_backward(y, grad, dim, log)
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
    fn layer_norm_backward(
        &self,
        x: View<'_>,
        grad: View<'_>,
        w: Option<View<'_>>,
        mean: View<'_>,
        rstd: View<'_>,
        need_w: bool,
        need_b: bool,
    ) -> Result<(Storage, Option<Storage>, Option<Storage>)> {
        self.run_norm_bwd("layer_norm_backward", x, grad, w, Some(mean), rstd, need_w, need_b)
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
    fn group_norm(
        &self,
        x: View<'_>,
        num_groups: usize,
        w: Option<View<'_>>,
        b: Option<View<'_>>,
        eps: f32,
    ) -> Result<(Storage, Storage)> {
        self.run_group_norm_fwd(x, num_groups, w, b, eps)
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
        self.run_group_norm_bwd(x, grad, num_groups, w, stats, need_x, need_w, need_b)
    }
    fn group_norm_film_act(
        &self,
        x: View<'_>,
        num_groups: usize,
        w: Option<View<'_>>,
        b: Option<View<'_>>,
        fs: Option<View<'_>>,
        fb: Option<View<'_>>,
        eps: f32,
        act: NormAct,
    ) -> Result<(Storage, Storage)> {
        self.run_group_norm_film_act_fwd(x, num_groups, w, b, fs, fb, eps, act)
    }
    fn group_norm_film_act_backward(
        &self,
        x: View<'_>,
        grad: View<'_>,
        num_groups: usize,
        w: Option<View<'_>>,
        b: Option<View<'_>>,
        fs: Option<View<'_>>,
        fb: Option<View<'_>>,
        stats: View<'_>,
        act: NormAct,
        need: [bool; 5],
    ) -> Result<[Option<Storage>; 5]> {
        self.run_group_norm_film_act_bwd(x, grad, num_groups, w, b, fs, fb, stats, act, need)
    }
    fn layer_norm_adaln(
        &self,
        x: View<'_>,
        w: Option<View<'_>>,
        b: Option<View<'_>>,
        sc: Option<View<'_>>,
        sh: Option<View<'_>>,
        eps: f32,
    ) -> Result<(Storage, Storage)> {
        self.run_layer_norm_adaln_fwd(x, w, b, sc, sh, eps)
    }
    fn layer_norm_adaln_backward(
        &self,
        x: View<'_>,
        grad: View<'_>,
        w: Option<View<'_>>,
        b: Option<View<'_>>,
        sc: Option<View<'_>>,
        sh: Option<View<'_>>,
        stats: View<'_>,
        need: [bool; 5],
    ) -> Result<[Option<Storage>; 5]> {
        self.run_layer_norm_adaln_bwd(x, grad, w, b, sc, sh, stats, need)
    }
    fn swiglu(&self, gate: View<'_>, up: View<'_>) -> Result<Storage> {
        self.run_swiglu_fwd(gate, up)
    }
    fn swiglu_backward(
        &self,
        gate: View<'_>,
        up: View<'_>,
        grad: View<'_>,
        need_gate: bool,
        need_up: bool,
    ) -> Result<(Option<Storage>, Option<Storage>)> {
        self.run_swiglu_bwd(gate, up, grad, need_gate, need_up)
    }
    fn swiglu_split(&self, gate_up: View<'_>) -> Result<Storage> {
        self.run_swiglu_split_fwd(gate_up)
    }
    fn swiglu_split_backward(&self, gate_up: View<'_>, grad: View<'_>) -> Result<Storage> {
        self.run_swiglu_split_bwd(gate_up, grad)
    }
    fn rope2d(
        &self,
        x: View<'_>,
        cos_h: View<'_>,
        sin_h: View<'_>,
        cos_w: View<'_>,
        sin_w: View<'_>,
        inverse: bool,
    ) -> Result<Storage> {
        self.run_rope2d(x, cos_h, sin_h, cos_w, sin_w, inverse)
    }

    fn matmul(&self, a: View<'_>, b: View<'_>) -> Result<Storage> {
        let r = a.layout.rank();
        let (m, k, n) = (a.layout.dims()[r - 2], a.layout.dims()[r - 1], b.layout.dims()[r - 1]);
        let batch: usize = a.layout.dims()[..r - 2].iter().product();
        let _p = profile::scope(|| format!("matmul {batch}x{m}x{k}x{n}"));
        let (len, dtype) = (batch * m * n, a.storage.dtype());
        self.alloc_wrap_nonempty(dtype, len, |out| {
            if k == 0 {
                self.ctx.clear(out, elem(dtype).buffer_bytes(len).core()?);
                return Ok(());
            }
            self.check_fits(&a, "matmul")?;
            self.check_fits(&b, "matmul")?;
            if self.try_matmul(&a, &b, out)?.is_none() {
                let (sa, sb) = (self.copy_strided(a)?, self.copy_strided(b)?);
                let (la, lb) = (Layout::contiguous(a.shape().clone()), Layout::contiguous(b.shape().clone()));
                self.try_matmul(&View::new(&sa, &la), &View::new(&sb, &lb), out)?.ok_or_else(|| {
                    core_err(GpuError::Limit("matmul batch does not fit one dispatch".into()))
                })?;
            }
            Ok(())
        })
    }

    fn matmul_as(&self, a: View<'_>, b: View<'_>, alpha: f32, out: CoreDType) -> Result<Storage> {
        self.run_matmul_as(a, b, alpha, out)
    }

    fn conv2d(&self, x: View<'_>, w: View<'_>, bias: Option<View<'_>>, p: &Conv2dParams) -> Result<Storage> {
        self.conv2d_act(x, w, bias, p, None)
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

    fn conv2d_backward_weight(
        &self,
        x: View<'_>,
        grad: View<'_>,
        w_shape: &Shape,
        p: &Conv2dParams,
    ) -> Result<Storage> {
        self.conv2d_backward_weight_as(x, grad, w_shape, p, x.storage.dtype())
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
        let win = pooling::Window2d {
            kernel: (p.kernel[0], p.kernel[1]),
            stride: (p.stride[0], p.stride[1]),
            padding: (p.padding[0], p.padding[1]),
            dilation: (1, 1),
        };
        if win.check_limits().is_err() {
            return Ok(self.max_pool2d(x, p)?.0);
        }
        let (oh, ow) = win.output(h, w).core()?;
        let len = crate::kernels::prod(&[n, c, oh, ow]).core()?;
        let dtype = x.storage.dtype();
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
        if indices.storage.dtype() != CoreDType::I64 {
            return Err(Error::DTypeMismatch {
                op: "max_pool2d_backward",
                expected: CoreDType::I64,
                got: indices.storage.dtype(),
            });
        }
        let dtype = grad.storage.dtype();
        let _p = profile::scope(|| format!("max_pool_bwd {:?}", input_shape.dims()));
        let (n, c, h, w) = nchw(input_shape);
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

    fn upsample_nearest2d_backward(&self, grad: View<'_>, scale: [usize; 2]) -> Result<Storage> {
        self.run_upsample_nearest2d_backward(grad, scale)
    }
    fn index_select(&self, x: View<'_>, dim: usize, idx: View<'_>) -> Result<Storage> {
        self.run_gather("index_select", x, dim, idx, None)
    }
    fn index_add(&self, x: View<'_>, dim: usize, idx: View<'_>, src: View<'_>) -> Result<Storage> {
        self.run_scatter("index_add", x, dim, idx, src, None)
    }
    fn gather(&self, x: View<'_>, dim: usize, idx: View<'_>) -> Result<Storage> {
        self.run_gather("gather", x, dim, idx, Some(idx.shape().dims()[dim]))
    }
    fn scatter_add(&self, x: View<'_>, dim: usize, idx: View<'_>, src: View<'_>) -> Result<Storage> {
        self.run_scatter("scatter_add", x, dim, idx, src, Some(idx.shape().dims()[dim]))
    }
    fn index_select_backward(
        &self,
        grad: View<'_>,
        dim: usize,
        idx: View<'_>,
        shape: &Shape,
    ) -> Result<Storage> {
        self.run_index_backward(grad, dim, idx, shape, false)
    }
    fn gather_backward(&self, grad: View<'_>, dim: usize, idx: View<'_>, shape: &Shape) -> Result<Storage> {
        self.run_index_backward(grad, dim, idx, shape, true)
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
        d.act = conv_act(act).ok_or(Error::NotSupported { op: "conv2d_act", backend: BACKEND_NAME })?;
        let _p = profile::scope(|| format!("conv {}", conv_label(&d)));
        let (oh, ow) = d.output().core()?;
        self.alloc_wrap(dtype, d.n * d.c_out * oh * ow, |out| {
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

    fn conv2d_act_sites(
        &self,
        x: View<'_>,
        w: View<'_>,
        bias: Option<View<'_>>,
        p: &Conv2dParams,
        act: Option<UnaryOp>,
        sites: View<'_>,
        to_map: bool,
    ) -> Result<Storage> {
        self.sites_conv(x, w, bias, p, act, sites, to_map)
    }

    fn conv2d_act_cat(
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
        if !d.is_pointwise() || d.groups != 1 || n > 65535 {
            return Err(unsupported);
        }
        let mut parts = Vec::with_capacity(xs.len());
        for x in &xs {
            let Some(at) = conv_input(x) else { return Err(unsupported) };
            parts.push(conv::ConvPart { buf: self.buf(x)?, channels: nchw(x.shape()).1, at });
        }
        let _p = profile::scope(|| format!("conv_cat {} {}", xs.len(), conv_label(&d)));
        let (oh, ow) = d.output().core()?;
        self.alloc_wrap(dtype, d.n * d.c_out * oh * ow, |out| {
            let (wd, bd) = (self.dense(&w)?, self.dense_opt(&bias)?);
            conv::conv2d_cat(&self.ctx, &d, &parts, wd.raw(), bd.as_ref().map(Dense::raw), out)
                .map(drop)
                .core()
        })
    }

    fn batch_norm_act(
        &self,
        x: View<'_>,
        w: View<'_>,
        b: View<'_>,
        eps: f32,
        act: Option<UnaryOp>,
        running: Option<RunningUpdate<'_>>,
    ) -> Result<(Storage, Storage, Storage)> {
        self.run_batch_norm_act(x, w, b, eps, act, running)
    }

    fn batch_norm_act_backward(
        &self,
        x: View<'_>,
        grad: View<'_>,
        w: View<'_>,
        b: View<'_>,
        mean: View<'_>,
        invstd: View<'_>,
        act: Option<UnaryOp>,
    ) -> Result<(Storage, Storage, Storage)> {
        self.run_batch_norm_act_backward(x, grad, w, b, mean, invstd, act)
    }

    fn optimizer_step(
        &self,
        param: &mut Storage,
        grad: View<'_>,
        state: &mut [&mut Storage],
        step: &OptimStep,
    ) -> Result<()> {
        let _p = profile::scope(|| "optim".to_string());
        let u =
            optim_update(step).ok_or(Error::NotSupported { op: "optimizer_step", backend: BACKEND_NAME })?;
        let (gd, (s0, s1)) = (self.dense(&grad)?, self.state_pair(state)?);
        optim::optimizer_step(&self.ctx, &u, self.storage_buf(param)?, gd.raw(), s0, s1, grad.layout.numel())
            .core()
    }

    fn optimizer_step_many(&self, items: &mut [OptimItem<'_>], step: &OptimStep) -> Result<()> {
        let _p = profile::scope(|| "optim_many".to_string());
        let u = optim_update(step)
            .ok_or(Error::NotSupported { op: "optimizer_step_many", backend: BACKEND_NAME })?;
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

    fn norm_partials_many(&self, xs: &[View<'_>], op: NormReduce, h: Option<View<'_>>) -> Result<Storage> {
        let _p = profile::scope(|| "norm_partials_many".to_string());
        let op = match op {
            NormReduce::AbsMax => optim::NormPartial::AbsMax,
            NormReduce::ScaledSquares => optim::NormPartial::ScaledSquares,
            _ => return Err(Error::NotSupported { op: "norm_partials_many", backend: BACKEND_NAME }),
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

    fn muon_step_many(&self, items: &mut [MuonItem<'_>], s: &MuonSettings) -> Result<()> {
        let _p = profile::scope(|| "muon_many".to_string());
        let dense = items
            .iter()
            .map(|it| Ok((self.dense(&it.momentum)?, self.dense(&it.grad)?)))
            .collect::<Result<Vec<_>>>()?;
        let mats = items
            .iter()
            .zip(&dense)
            .map(|(it, (m, g))| -> Result<_> {
                Ok(muon::MuonMatrix {
                    p: self.storage_buf(it.param)?,
                    m: m.raw(),
                    g: g.raw(),
                    rows: it.rows,
                    cols: it.cols,
                    scale: it.scale,
                    depthwise: it.depthwise,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let settings = muon::MuonSettings {
            momentum: s.momentum,
            nesterov: s.nesterov,
            step_coeffs: s.step_coeffs,
            cs9_coeffs: s.cs9_coeffs,
            cs9: s.cs9,
            steps: s.steps,
            schatten4: s.schatten4,
            eps: s.eps,
            lr: s.lr,
        };
        if muon::muon_step_many(&self.ctx, &mats, &settings).core()? {
            Ok(())
        } else {
            Err(Error::NotSupported { op: "muon_step_many", backend: BACKEND_NAME })
        }
    }

    fn unscale_check(&self, x: &mut Storage, n: usize, factor: f32, flag: &mut Storage) -> Result<()> {
        let _p = profile::scope(|| "unscale".to_string());
        optim::unscale_check(&self.ctx, self.storage_buf(x)?, n, factor, self.storage_buf(flag)?).core()
    }
    fn u8_to_float_scale(&self, input: View<'_>, scale: f32, out_dtype: CoreDType) -> Result<Storage> {
        self.run_u8_to_float_scale(input, scale, out_dtype)
    }
    fn letterbox_rgb8(
        &self,
        images: &[View<'_>],
        taps: View<'_>,
        geoms: &[LetterboxImage],
        out_hw: [usize; 2],
        pad_value: u8,
        scale: f32,
        dtype: CoreDType,
    ) -> Result<Storage> {
        self.run_letterbox_rgb8(images, taps, geoms, out_hw, pad_value, scale, dtype)
    }

    fn detect_candidates(
        &self,
        box_raw: View<'_>,
        cls_raw: View<'_>,
        anchors: View<'_>,
        p: &DetectDecode,
    ) -> Result<Storage> {
        let d = box_raw.shape().dims();
        let (b, a) = (d[0], d[2]);
        self.alloc_wrap(CoreDType::U32, b * (1 + vision::RECORD_WORDS * a), |out| {
            let (bd, cd, ad) = (self.dense(&box_raw)?, self.dense(&cls_raw)?, self.dense(&anchors)?);
            vision::detect_candidates(
                &self.ctx,
                bd.raw(),
                cd.raw(),
                ad.raw(),
                out,
                b,
                a,
                p.num_classes,
                p.reg_max,
                p.conf,
                kdt(box_raw.storage.dtype()),
            )
            .core()
        })
    }

    fn detect_class_sites(&self, cls: View<'_>, p: &ClassSites) -> Result<(Storage, Storage, Storage)> {
        self.class_sites(cls, p)
    }
    fn detect_decode_sites(&self, levels: &[SiteLevel<'_>], reg_max: usize) -> Result<Storage> {
        self.decode_sites(levels, reg_max)
    }

    fn rand_uniform_philox(
        &self,
        _device: Device,
        dtype: CoreDType,
        len: usize,
        lo: f32,
        hi: f32,
        key: u64,
        offset: u64,
    ) -> Result<Storage> {
        self.run_rand_uniform_philox(dtype, len, lo, hi, key, offset)
    }

    fn rand_normal_philox(
        &self,
        _device: Device,
        dtype: CoreDType,
        len: usize,
        mean: f32,
        std: f32,
        key: u64,
        offset: u64,
    ) -> Result<Storage> {
        self.run_rand_normal_philox(dtype, len, mean, std, key, offset)
    }

    fn cast_many_f32_to_f16(&self, srcs: &[View<'_>]) -> Result<Vec<Storage>> {
        self.run_cast_many_f32_to_f16(srcs)
    }
}
