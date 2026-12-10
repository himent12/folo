//! Matrix products, convolution, pooling and upsampling.

use super::{grads, with_views, with_views_of};
use crate::autocast::casts;
use crate::backend::{Backend, Conv2dParams, Pool2dParams, View};
use crate::shape::DimVec;
use crate::{DType, Error, Result, Shape, Storage, Tensor, no_grad};

fn check_matmul(a: &Tensor, b: &Tensor) -> Result<(usize, usize, usize, Shape)> {
    let mismatch = || Error::ShapeMismatch { op: "matmul", lhs: a.shape().clone(), rhs: b.shape().clone() };
    let (ra, rb) = (a.rank(), b.rank());
    if ra < 2 || rb < 2 {
        return Err(mismatch());
    }
    let ((m, k), (k2, n)) = ((a.dims()[ra - 2], a.dims()[ra - 1]), (b.dims()[rb - 2], b.dims()[rb - 1]));
    if k != k2 {
        return Err(mismatch());
    }
    let batch = Shape::new(&a.dims()[..ra - 2])
        .broadcast(&Shape::new(&b.dims()[..rb - 2]), "matmul")
        .map_err(|_| mismatch())?;
    Ok((m, k, n, batch))
}

fn matmul_shape(batch: &Shape, r: usize, c: usize) -> Shape {
    let mut d: DimVec = batch.dims().iter().copied().collect();
    d.extend([r, c]);
    Shape::from(d)
}

fn matmul_dispatch(a: &Tensor, b: &Tensor, batch: &Shape, m: usize, k: usize, n: usize) -> Result<Tensor> {
    let (la, lb) = (
        a.layout().broadcast_to(&matmul_shape(batch, m, k), "matmul")?,
        b.layout().broadcast_to(&matmul_shape(batch, k, n), "matmul")?,
    );
    let be = a.backend()?;
    let s = with_views([a, b], [&la, &lb], |[va, vb]| be.matmul(va, vb))?;
    Tensor::wrap(s, matmul_shape(batch, m, n), "matmul")
}

#[allow(clippy::too_many_arguments)]
fn matmul_dispatch_as(
    a: &Tensor,
    b: &Tensor,
    batch: &Shape,
    m: usize,
    k: usize,
    n: usize,
    alpha: f32,
    out_dtype: DType,
) -> Result<Tensor> {
    if alpha == 1.0 && out_dtype == a.dtype() {
        return matmul_dispatch(a, b, batch, m, k, n);
    }
    let (la, lb) = (
        a.layout().broadcast_to(&matmul_shape(batch, m, k), "matmul")?,
        b.layout().broadcast_to(&matmul_shape(batch, k, n), "matmul")?,
    );
    let be = a.backend()?;
    let s = with_views([a, b], [&la, &lb], |[va, vb]| be.matmul_as(va, vb, alpha, out_dtype))?;
    Tensor::wrap(s, matmul_shape(batch, m, n), "matmul")
}

fn matmul_rhs_grad(
    x: &Tensor,
    g: &Tensor,
    y_shape: &Shape,
    y_rank: usize,
    k: usize,
    n: usize,
) -> Result<Tensor> {
    if y_rank == 2 && x.rank() > 2 {
        let rows: usize = x.dims()[..x.rank() - 1].iter().product();
        x.reshape([rows, k])?.t()?.matmul_raw(&g.reshape([rows, n])?)
    } else {
        x.t()?.matmul_raw(g)?.sum_to(y_shape)
    }
}

#[allow(clippy::too_many_arguments)]
fn matmul_rhs_grad_as(
    x: &Tensor,
    g: &Tensor,
    y_shape: &Shape,
    y_rank: usize,
    k: usize,
    n: usize,
    alpha: f32,
    out_dtype: DType,
) -> Result<Tensor> {
    if y_rank == 2 && x.rank() > 2 {
        let rows: usize = x.dims()[..x.rank() - 1].iter().product();
        x.reshape([rows, k])?.t()?.matmul_scaled_as(&g.reshape([rows, n])?, alpha, out_dtype)
    } else {
        x.t()?.matmul_scaled_as(g, alpha, out_dtype)?.sum_to(y_shape)
    }
}

fn pool_sq(k: usize, s: usize, p: usize) -> Pool2dParams {
    Pool2dParams { kernel: [k; 2], stride: [s; 2], padding: [p; 2] }
}

macro_rules! nn_wrappers {
    ($($doc:literal pub fn $name:ident ($($args:tt)*) -> $ret:ty { $($body:tt)* })*) => {
        $(#[doc = $doc] pub fn $name ($($args)*) -> $ret { $($body)* })*
    };
}

impl Tensor {
    nn_wrappers! {
        "Matrix product `[.., m, k] @ [.., k, n] -> [.., m, n]` with broadcast batch dims (under [`crate::autocast`], forward runs in `F16` while backward preserves `F32` gradients for `F32` operands)."
        pub fn matmul(&self, other: &Tensor) -> Result<Tensor> { if casts(self) || casts(other) { self.matmul_autocast(other) } else { self.matmul_raw(other) } }
        "2-D convolution of NCHW input with OIHW weight and optional `[C_out]` bias (symmetric params)."
        pub fn conv2d(&self, weight: &Tensor, bias: Option<&Tensor>, stride: usize, padding: usize, dilation: usize, groups: usize) -> Result<Tensor> {
            self.conv2d_with(weight, bias, &Conv2dParams { stride: [stride; 2], padding: [padding; 2], dilation: [dilation; 2], groups })
        }
        "Max pooling with square `kernel`, `stride`, and `padding`."
        pub fn max_pool2d(&self, kernel: usize, stride: usize, padding: usize) -> Result<Tensor> { self.max_pool2d_with(&pool_sq(kernel, stride, padding)) }
        "Average pooling with square `kernel`, `stride`, and `padding` (padding counts in divisor)."
        pub fn avg_pool2d(&self, kernel: usize, stride: usize, padding: usize) -> Result<Tensor> { self.avg_pool2d_with(&pool_sq(kernel, stride, padding)) }
        "Nearest-neighbour upsampling of NCHW by an integer factor on both axes."
        pub fn upsample_nearest2d(&self, scale: usize) -> Result<Tensor> { self.upsample_nearest2d_hw([scale, scale]) }
    }

    /// Matrix product `[.., m, k] @ [.., k, n] -> [.., m, n]` storing the result as `out_dtype`
    /// (`F16 x F16 -> F32` accumulates in `F32` directly without casting operands).
    pub fn matmul_as(&self, other: &Tensor, out_dtype: DType) -> Result<Tensor> {
        self.matmul_scaled_as(other, 1.0, out_dtype)
    }

    /// Scaled matrix product `alpha * (self @ other)` storing the result as `out_dtype` (bypasses autocast;
    /// operands must share the same float dtype).
    pub fn matmul_scaled_as(&self, other: &Tensor, alpha: f32, out_dtype: DType) -> Result<Tensor> {
        const OP: &str = "matmul";
        self.check_same_device(other, OP)?;
        let f16_ok = crate::backend::computes_f16(self.device());
        match self.dtype() {
            DType::F32 => {}
            DType::F16 if out_dtype == DType::F32 || f16_ok => {}
            got => return Err(Error::DTypeMismatch { op: OP, expected: DType::F32, got }),
        }
        other.check_float_like(self, OP)?;
        match out_dtype {
            DType::F32 => {}
            DType::F16 if f16_ok => {}
            got => return Err(Error::DTypeMismatch { op: OP, expected: DType::F32, got }),
        }
        if !alpha.is_finite() {
            return Err(Error::invalid_arg(OP, format!("alpha must be finite (got {alpha})")));
        }
        let (m, k, n, batch) = check_matmul(self, other)?;
        let out = matmul_dispatch_as(self, other, &batch, m, k, n, alpha, out_dtype)?;
        if !Tensor::needs_track(&[self, other]) {
            return Ok(out);
        }
        let (x_req, y_req) = (self.requires_grad(), other.requires_grad());
        let mut saved: smallvec::SmallVec<[&Tensor; 2]> = smallvec::SmallVec::new();
        if alpha != 0.0 {
            if x_req {
                saved.push(other);
            }
            if y_req {
                saved.push(self);
            }
        }
        Ok(out.maybe_track_only_saved(OP, &[self, other], &saved, || {
            let (in_dt, dev) = (self.dtype(), self.device());
            let (x_shape, y_shape, y_rank) = (self.shape().clone(), other.shape().clone(), other.rank());
            let sx = (alpha != 0.0 && y_req).then(|| self.detach());
            let sy = (alpha != 0.0 && x_req).then(|| other.detach());
            move |g| {
                if alpha == 0.0 {
                    let ga = x_req.then(|| Tensor::zeros_with(&x_shape, in_dt, dev)).transpose()?;
                    let gb = y_req.then(|| Tensor::zeros_with(&y_shape, in_dt, dev)).transpose()?;
                    return Ok(grads![ga, gb]);
                }
                if in_dt == DType::F16 && !crate::backend::computes_f16(dev) {
                    let g32 = if g.dtype() == DType::F32 { g.clone() } else { g.to_dtype(DType::F32)? };
                    let ga = sy
                        .as_ref()
                        .map(|y| {
                            let y32 = y.to_dtype(DType::F32)?;
                            g32.matmul_scaled_as(&y32.t()?, alpha, DType::F32)?
                                .sum_to(&x_shape)?
                                .to_dtype(DType::F16)
                        })
                        .transpose()?;
                    let gb = sx
                        .as_ref()
                        .map(|x| {
                            let x32 = x.to_dtype(DType::F32)?;
                            matmul_rhs_grad_as(&x32, &g32, &y_shape, y_rank, k, n, alpha, DType::F32)?
                                .to_dtype(DType::F16)
                        })
                        .transpose()?;
                    return Ok(grads![ga, gb]);
                }
                let (g_in, bwd_alpha) = if g.dtype() == in_dt {
                    (g.clone(), alpha)
                } else if g.dtype() == DType::F32 && in_dt == DType::F16 && alpha != 1.0 {
                    (g.mul_scalar(alpha)?.to_dtype(in_dt)?, 1.0)
                } else {
                    (g.to_dtype(in_dt)?, alpha)
                };
                let ga = sy
                    .as_ref()
                    .map(|y| g_in.matmul_scaled_as(&y.t()?, bwd_alpha, in_dt)?.sum_to(&x_shape))
                    .transpose()?;
                let gb = sx
                    .as_ref()
                    .map(|x| matmul_rhs_grad_as(x, &g_in, &y_shape, y_rank, k, n, bwd_alpha, in_dt))
                    .transpose()?;
                Ok(grads![ga, gb])
            }
        }))
    }

    fn matmul_raw(&self, other: &Tensor) -> Result<Tensor> {
        self.check_same_device(other, "matmul")?;
        self.check_float("matmul")?;
        other.check_float_like(self, "matmul")?;
        let (m, k, n, batch) = check_matmul(self, other)?;
        let out = matmul_dispatch(self, other, &batch, m, k, n)?;
        if !Tensor::needs_track(&[self, other]) {
            return Ok(out);
        }
        let (x_req, y_req) = (self.requires_grad(), other.requires_grad());
        let mut saved: smallvec::SmallVec<[&Tensor; 2]> = smallvec::SmallVec::new();
        if x_req {
            saved.push(other);
        }
        if y_req {
            saved.push(self);
        }
        Ok(out.maybe_track_only_saved("matmul", &[self, other], &saved, || {
            let (x_shape, y_shape, y_rank) = (self.shape().clone(), other.shape().clone(), other.rank());
            let sx = y_req.then(|| self.detach());
            let sy = x_req.then(|| other.detach());
            move |g| {
                let ga = sy.as_ref().map(|y| g.matmul_raw(&y.t()?)?.sum_to(&x_shape)).transpose()?;
                let gb = sx.as_ref().map(|x| matmul_rhs_grad(x, g, &y_shape, y_rank, k, n)).transpose()?;
                Ok(grads![ga, gb])
            }
        }))
    }

    fn matmul_autocast(&self, other: &Tensor) -> Result<Tensor> {
        self.check_same_device(other, "matmul")?;
        self.check_float("matmul")?;
        other.check_float("matmul")?;
        let (m, k, n, batch) = check_matmul(self, other)?;
        let (x_req, y_req) = (self.requires_grad(), other.requires_grad());
        let grad_on = crate::is_grad_enabled();
        let cast16 = |t: &Tensor| -> Result<Tensor> {
            let cache = !grad_on
                || t.is_leaf()
                || t.node().is_some_and(|n| n.op == "transpose" && n.inputs[0].is_leaf());
            if cache { t.to_f16_cached() } else { t.to_dtype(DType::F16) }
        };
        let (x16, y16) = crate::with_no_grad(|| Ok::<_, Error>((cast16(self)?, cast16(other)?)))?;
        let out = matmul_dispatch(&x16, &y16, &batch, m, k, n)?;
        if !Tensor::needs_track(&[self, other]) {
            return Ok(out);
        }
        let mut saved = smallvec::SmallVec::new();
        let sx16 = y_req.then(|| {
            saved.push(x16.saved_cell());
            x16.detach()
        });
        let sy16 = x_req.then(|| {
            if !saved.iter().any(|(c, _)| std::sync::Arc::ptr_eq(c, y16.cell())) {
                saved.push(y16.saved_cell());
            }
            y16.detach()
        });
        let ((x_dt, x_shape), (y_dt, y_shape, y_rank)) =
            ((self.dtype(), self.shape().clone()), (other.dtype(), other.shape().clone(), other.rank()));
        Ok(out.track_only_saved("matmul", &[self, other], saved, move |g| {
            if g.dtype() == DType::F16 {
                let ga = x_req
                    .then(|| g.matmul_as(&sy16.as_ref().unwrap().t()?, x_dt)?.sum_to(&x_shape))
                    .transpose()?;
                let gb = y_req
                    .then(|| matmul_rhs_grad_as(sx16.as_ref().unwrap(), g, &y_shape, y_rank, k, n, 1.0, y_dt))
                    .transpose()?;
                return Ok(grads![ga, gb]);
            }
            let g32 = ((x_req && x_dt == DType::F32) || (y_req && y_dt == DType::F32))
                .then(|| g.to_dtype(DType::F32))
                .transpose()?;
            let g_as = |dt| {
                if dt == DType::F32 { Ok(g32.as_ref().unwrap().clone()) } else { g.to_dtype(DType::F16) }
            };
            let op_as =
                |t: &Tensor, dt| if dt == DType::F32 { t.to_dtype(DType::F32) } else { Ok(t.clone()) };
            let ga = x_req
                .then(|| g_as(x_dt)?.matmul_raw(&op_as(sy16.as_ref().unwrap(), x_dt)?.t()?)?.sum_to(&x_shape))
                .transpose()?;
            let gb = y_req
                .then(|| {
                    matmul_rhs_grad(
                        &op_as(sx16.as_ref().unwrap(), y_dt)?,
                        &g_as(y_dt)?,
                        &y_shape,
                        y_rank,
                        k,
                        n,
                    )
                })
                .transpose()?;
            Ok(grads![ga, gb])
        }))
    }

    pub(super) fn check_conv2d(
        &self,
        weight: &Tensor,
        bias: Option<&Tensor>,
        p: &Conv2dParams,
    ) -> Result<Shape> {
        const OP: &str = "conv2d";
        self.check_float(OP)?;
        weight.check_float_like(self, OP)?;
        self.check_same_device(weight, OP)?;
        let (n, c, h, w) = self.check_nchw(OP)?;
        let (o, cg, kh, kw) =
            weight.dims4().map_err(|_| Error::invalid_shape(OP, weight.shape(), "weight must be OIHW"))?;
        if p.groups == 0 || p.stride.contains(&0) || p.dilation.contains(&0) {
            return Err(Error::invalid_arg(
                OP,
                format!("stride, dilation and groups must be positive: {p:?}"),
            ));
        }
        if c % p.groups != 0 || o % p.groups != 0 || cg * p.groups != c || kh == 0 || kw == 0 {
            return Err(Error::ShapeMismatch {
                op: OP,
                lhs: self.shape().clone(),
                rhs: weight.shape().clone(),
            });
        }
        if let Some(b) = bias {
            b.check_float_like(self, OP)?;
            self.check_same_device(b, OP)?;
            if b.dims() != [o] {
                return Err(Error::ShapeMismatch {
                    op: OP,
                    lhs: weight.shape().clone(),
                    rhs: b.shape().clone(),
                });
            }
        }
        let [oh, ow] = p.output_hw(h, w, kh, kw).ok_or_else(|| {
            Error::invalid_arg(OP, format!("kernel {kh}x{kw} with {p:?} does not fit input {}", self.shape()))
        })?;
        if [o, oh, ow].iter().try_fold(n, |a, &b| a.checked_mul(b)).is_none() {
            return Err(Error::invalid_arg(OP, format!("output [{n}, {o}, {oh}, {ow}] is too large")));
        }
        Ok(Shape::new(&[n, o, oh, ow]))
    }

    fn conv2d_kernel(&self, weight: &Tensor, bias: Option<&Tensor>, p: &Conv2dParams) -> Result<Storage> {
        let backend = self.backend()?;
        match bias {
            Some(bt) => with_views_of([self, weight, bt], |[x, wv, bv]| backend.conv2d(x, wv, Some(bv), p)),
            None => with_views_of([self, weight], |[x, wv]| backend.conv2d(x, wv, None, p)),
        }
    }

    fn conv2d_finish(
        out: Tensor,
        x: &Tensor,
        w16: Option<Tensor>,
        weight: &Tensor,
        bias: Option<&Tensor>,
        p: Conv2dParams,
    ) -> Tensor {
        let mut inputs: smallvec::SmallVec<[&Tensor; 3]> = smallvec::smallvec![x, weight];
        inputs.extend(bias);
        if !Tensor::needs_track(&inputs) {
            return out;
        }
        let (x_req, w_req, autocast) = (x.requires_grad(), weight.requires_grad(), w16.is_some());
        let mut saved = smallvec::SmallVec::new();
        let xs = w_req.then(|| {
            let d = x.detach();
            saved.push(d.saved_cell());
            d
        });
        let w_in = x_req.then(|| {
            let d = w16.unwrap_or_else(|| weight.detach());
            if !saved.iter().any(|(c, _)| std::sync::Arc::ptr_eq(c, d.cell())) {
                saved.push(d.saved_cell());
            }
            d
        });
        let (x_shape, w_shape, w_dtype) = (x.shape().clone(), weight.shape().clone(), weight.dtype());
        let bias_info = bias.map(|b| (b.requires_grad(), b.dtype()));
        out.track_only_saved("conv2d", &inputs, saved, move |g| {
            let g = &g.contiguous()?;
            let be = g.backend()?;
            let gx = w_in
                .as_ref()
                .map(|w| {
                    let s = with_views_of([g, w], |[gv, wv]| be.conv2d_backward_input(gv, wv, &x_shape, &p))?;
                    Tensor::wrap(s, x_shape.clone(), "conv2d_backward_input")
                })
                .transpose()?;
            let gw = xs
                .as_ref()
                .map(|x| {
                    let s = with_views_of([x, g], |[xv, gv]| {
                        if autocast {
                            be.conv2d_backward_weight_as(xv, gv, &w_shape, &p, w_dtype)
                        } else {
                            be.conv2d_backward_weight(xv, gv, &w_shape, &p)
                        }
                    })?;
                    Tensor::wrap(s, w_shape.clone(), "conv2d_backward_weight")
                })
                .transpose()?;
            let mut gs = grads![gx, gw];
            if let Some((b_req, bd)) = bias_info {
                let gb = b_req
                    .then(|| {
                        if autocast { g.reduce_sum_as([0, 2, 3], false, bd) } else { g.sum([0, 2, 3], false) }
                    })
                    .transpose()?;
                gs.push(gb);
            }
            Ok(gs)
        })
    }

    /// [`Tensor::conv2d`] with per-axis parameters (runs in `F16` under [`crate::autocast`] on `F16` backends).
    pub fn conv2d_with(&self, weight: &Tensor, bias: Option<&Tensor>, p: &Conv2dParams) -> Result<Tensor> {
        const OP: &str = "conv2d";
        if casts(self) || casts(weight) {
            for t in [self, weight].into_iter().chain(bias) {
                t.check_float(OP)?;
            }
            let x = self.to_dtype(DType::F16)?;
            let (w16, b16) = {
                let _g = no_grad();
                (weight.to_f16_cached()?, bias.map(Tensor::to_f16_cached).transpose()?)
            };
            let shape = x.check_conv2d(&w16, b16.as_ref(), p)?;
            let out = Tensor::wrap(x.conv2d_kernel(&w16, b16.as_ref(), p)?, shape, OP)?;
            return Ok(Self::conv2d_finish(out, &x, Some(w16), weight, bias, *p));
        }
        let shape = self.check_conv2d(weight, bias, p)?;
        let out = Tensor::wrap(self.conv2d_kernel(weight, bias, p)?, shape, OP)?;
        Ok(Self::conv2d_finish(out, self, None, weight, bias, *p))
    }

    fn check_pool(&self, op: &'static str, p: &Pool2dParams) -> Result<[usize; 2]> {
        self.check_float(op)?;
        let (_, _, h, w) = self.check_nchw(op)?;
        if h == 0 || w == 0 {
            return Err(Error::invalid_shape(op, self.shape(), "empty spatial dimensions"));
        }
        if p.kernel.contains(&0) || p.stride.contains(&0) {
            return Err(Error::invalid_arg(op, format!("kernel and stride must be positive: {p:?}")));
        }
        if p.padding[0] > p.kernel[0] / 2 || p.padding[1] > p.kernel[1] / 2 {
            return Err(Error::invalid_arg(op, format!("padding must be at most half the kernel: {p:?}")));
        }
        if p.kernel[0].checked_mul(p.kernel[1]).is_none() {
            return Err(Error::invalid_arg(op, format!("window {p:?} is too large")));
        }
        p.output_hw(h, w).ok_or_else(|| {
            Error::invalid_arg(op, format!("window {p:?} does not fit input {}", self.shape()))
        })
    }

    fn track_1_bwd(
        &self,
        op: &'static str,
        bwd_op: &'static str,
        out: Tensor,
        bw: impl Fn(&dyn Backend, View<'_>, &Shape) -> Result<Storage> + Send + Sync + 'static,
    ) -> Tensor {
        out.maybe_track_none(op, &[self], || {
            let in_shape = self.shape().clone();
            move |g| {
                let b = g.backend()?;
                let s = g.with_view(|gv| bw(&*b, gv, &in_shape))?;
                Ok(grads![Some(Tensor::wrap(s, in_shape.clone(), bwd_op)?)])
            }
        })
    }

    /// [`Tensor::max_pool2d`] with per-axis parameters.
    pub fn max_pool2d_with(&self, p: &Pool2dParams) -> Result<Tensor> {
        let [oh, ow] = self.check_pool("max_pool2d", p)?;
        let (b, out_shape) = (self.backend()?, Shape::new(&[self.dims()[0], self.dims()[1], oh, ow]));
        if !Tensor::needs_track(&[self]) {
            return Tensor::wrap(self.with_view(|v| b.max_pool2d_values(v, p))?, out_shape, "max_pool2d");
        }
        let (vs, is) = self.with_view(|v| b.max_pool2d(v, p))?;
        let out = Tensor::wrap(vs, out_shape.clone(), "max_pool2d")?;
        let idx = Tensor::wrap(is, out_shape, "max_pool2d")?;
        Ok(out.maybe_track_only_saved("max_pool2d", &[self], &[&idx], || {
            let (in_shape, p, idx) = (self.shape().clone(), *p, idx.detach());
            move |g| {
                let b = g.backend()?;
                let s = with_views_of([g, &idx], |[gv, iv]| b.max_pool2d_backward(gv, iv, &in_shape, &p))?;
                Ok(grads![Some(Tensor::wrap(s, in_shape.clone(), "max_pool2d_backward")?)])
            }
        }))
    }

    /// [`Tensor::avg_pool2d`] with per-axis parameters.
    pub fn avg_pool2d_with(&self, p: &Pool2dParams) -> Result<Tensor> {
        let [oh, ow] = self.check_pool("avg_pool2d", p)?;
        let (b, shape) = (self.backend()?, Shape::new(&[self.dims()[0], self.dims()[1], oh, ow]));
        let out = Tensor::wrap(self.with_view(|v| b.avg_pool2d(v, p))?, shape, "avg_pool2d")?;
        let p = *p;
        Ok(self.track_1_bwd("avg_pool2d", "avg_pool2d_backward", out, move |b, gv, s| {
            b.avg_pool2d_backward(gv, s, &p)
        }))
    }

    /// Adaptive average pooling to `[oh, ow]` (`[1, 1]` is global average pooling).
    pub fn adaptive_avg_pool2d(&self, out_hw: [usize; 2]) -> Result<Tensor> {
        const OP: &str = "adaptive_avg_pool2d";
        self.check_float(OP)?;
        let (n, c, h, w) = self.check_nchw(OP)?;
        if out_hw.contains(&0) || h == 0 || w == 0 {
            return Err(Error::invalid_arg(OP, format!("output size {out_hw:?} for input {}", self.shape())));
        }
        let (b, shape) = (self.backend()?, Shape::new(&[n, c, out_hw[0], out_hw[1]]));
        let out = Tensor::wrap(self.with_view(|v| b.adaptive_avg_pool2d(v, out_hw))?, shape, OP)?;
        Ok(self.track_1_bwd(OP, "adaptive_avg_pool2d_backward", out, |b, gv, s| {
            b.adaptive_avg_pool2d_backward(gv, s)
        }))
    }

    /// Nearest-neighbour upsampling by integer factors `[sh, sw]`.
    pub fn upsample_nearest2d_hw(&self, scale: [usize; 2]) -> Result<Tensor> {
        const OP: &str = "upsample_nearest2d";
        self.check_float(OP)?;
        let (n, c, h, w) = self.check_nchw(OP)?;
        if scale.contains(&0) {
            return Err(Error::invalid_arg(OP, "scale must be positive"));
        }
        let Some((oh, ow)) = h
            .checked_mul(scale[0])
            .zip(w.checked_mul(scale[1]))
            .filter(|&(oh, ow)| [c, oh, ow].iter().try_fold(n, |a, &b| a.checked_mul(b)).is_some())
        else {
            return Err(Error::invalid_arg(OP, format!("scale {scale:?} of {} is too large", self.shape())));
        };
        let (b, shape) = (self.backend()?, Shape::new(&[n, c, oh, ow]));
        let out = Tensor::wrap(self.with_view(|v| b.upsample_nearest2d(v, scale))?, shape, OP)?;
        Ok(self.track_1_bwd(OP, "upsample_nearest2d_backward", out, move |b, gv, _| {
            b.upsample_nearest2d_backward(gv, scale)
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;
    use crate::testing::grad_check;

    #[test]
    fn matmul_scaled_as_and_autocast_grad_check() -> Result<()> {
        let mut rng = Rng::seed(403);
        let a = Tensor::randn([2, 3, 4], 0.0, 1.0, &mut rng);
        let b2 = Tensor::randn([4, 5], 0.0, 1.0, &mut rng);
        let b3 = Tensor::randn([2, 4, 5], 0.0, 1.0, &mut rng);
        let scale = 0.25f32;

        // 3D @ 2D and 3D @ 3D scaled matmul_as grad checks.
        grad_check(|xs| xs[0].matmul_scaled_as(&xs[1], scale, DType::F32), &[a.clone(), b2.clone()])?;
        grad_check(|xs| xs[0].matmul_scaled_as(&xs[1], scale, DType::F32), &[a.clone(), b3.clone()])?;
        grad_check(|xs| xs[0].matmul_as(&xs[1], DType::F32), &[a.clone(), b2.clone()])?;

        // 4D attention-shaped Q @ K^T * scale.
        let q = Tensor::randn([2, 2, 4, 8], 0.0, 1.0, &mut rng);
        let k = Tensor::randn([2, 2, 5, 8], 0.0, 1.0, &mut rng);
        let s = (8.0f64).powf(-0.5) as f32;
        grad_check(|xs| xs[0].matmul_scaled_as(&xs[1].transpose(-2, -1)?, s, DType::F32), &[q, k])?;

        // Autocast on CPU stays F32 and passes grad_check.
        {
            let _ac = crate::autocast();
            grad_check(|xs| xs[0].matmul(&xs[1]), &[a.clone(), b2.clone()])?;
        }

        // Validation: reject non-finite alpha and F16 output on CPU.
        assert!(a.matmul_scaled_as(&b2, f32::NAN, DType::F32).is_err());
        assert!(a.matmul_scaled_as(&b2, f32::INFINITY, DType::F32).is_err());
        assert!(matches!(a.matmul_as(&b2, DType::F16), Err(Error::DTypeMismatch { .. })));
        Ok(())
    }

    #[test]
    fn matmul_scaled_as_f16_to_f32_cpu_fwd_bwd_and_extreme_scales() -> Result<()> {
        let mut rng = Rng::seed(404);
        let q16 = |t: &Tensor| t.to_dtype(DType::F16).unwrap().to_dtype(DType::F32).unwrap();

        // 3D @ 2D, 3D @ 3D, and broadcast batch F16 x F16 -> F32 forward & backward on CPU (!computes_f16).
        for &(sa, sb, alpha) in &[
            (&[2usize, 3, 4][..], &[4usize, 5][..], 0.5f32),
            (&[2, 3, 4], &[2, 4, 5], 0.25),
            (&[1, 3, 4], &[2, 4, 5], 1.0),
            (&[2, 3, 4], &[1, 4, 5], 0.125),
        ] {
            let a_ref = q16(&Tensor::randn(sa, 0.0, 1.0, &mut rng)).requires_grad_();
            let b_ref = q16(&Tensor::randn(sb, 0.0, 1.0, &mut rng)).requires_grad_();
            let y_ref = a_ref.matmul_scaled_as(&b_ref, alpha, DType::F32)?;
            let g_up = q16(&Tensor::randn(y_ref.dims(), 0.0, 1.0, &mut rng));
            let gr_ref = y_ref.backward_with(&g_up)?;

            let a16 = a_ref.detach().to_dtype(DType::F16)?.requires_grad_();
            let b16 = b_ref.detach().to_dtype(DType::F16)?.requires_grad_();
            let y16 = a16.matmul_scaled_as(&b16, alpha, DType::F32)?;
            assert_eq!(y16.dtype(), DType::F32);
            for (got, want) in y16.to_vec::<f32>()?.iter().zip(y_ref.to_vec::<f32>()?) {
                assert!((got - want).abs() < 1e-5, "fwd mismatch: {got} vs {want}");
            }
            let gr16 = y16.backward_with(&g_up)?;
            let (ga, gb) = (gr16.get(&a16).unwrap(), gr16.get(&b16).unwrap());
            assert_eq!((ga.dtype(), gb.dtype()), (DType::F16, DType::F16));
            let ga_want = gr_ref.get(&a_ref).unwrap().to_dtype(DType::F16)?.to_dtype(DType::F32)?;
            let gb_want = gr_ref.get(&b_ref).unwrap().to_dtype(DType::F16)?.to_dtype(DType::F32)?;
            assert_eq!(ga.to_dtype(DType::F32)?.to_vec::<f32>()?, ga_want.to_vec::<f32>()?);
            assert_eq!(gb.to_dtype(DType::F32)?.to_vec::<f32>()?, gb_want.to_vec::<f32>()?);
        }

        // Reject F16 x F16 -> F16 on CPU (!computes_f16).
        let x16 = Tensor::ones([2, 4]).to_dtype(DType::F16)?;
        let y16 = Tensor::ones([4, 3]).to_dtype(DType::F16)?;
        assert!(matches!(x16.matmul_scaled_as(&y16, 1.0, DType::F16), Err(Error::DTypeMismatch { .. })));

        // Extreme alpha / upstream F32 gradient scaling:
        // 1. alpha = 0.0 with g = 100_000.0 (> F16::MAX) must produce exact zeros, never NaN.
        let x0 = Tensor::full([2, 3], 0.5).to_dtype(DType::F16)?.requires_grad_();
        let y0 = Tensor::full([3, 2], 0.5).to_dtype(DType::F16)?.requires_grad_();
        let out0 = x0.matmul_scaled_as(&y0, 0.0, DType::F32)?;
        let gr0 = out0.backward_with(&Tensor::full([2, 2], 100_000.0))?;
        assert_eq!(gr0.get(&x0).unwrap().to_dtype(DType::F32)?.to_vec::<f32>()?, vec![0.0; 6]);
        assert_eq!(gr0.get(&y0).unwrap().to_dtype(DType::F32)?.to_vec::<f32>()?, vec![0.0; 6]);

        // 2. alpha = 0.125 with g = 100_000.0 (> F16::MAX) must not overflow F16 prematurely.
        //    g * alpha = 12_500.0; each entry of gx = 2 * (12_500 * 0.25) = 6_250.0 (rounds to 6_248.0 in F16).
        let x_hi = Tensor::full([2, 3], 0.25).to_dtype(DType::F16)?.requires_grad_();
        let y_hi = Tensor::full([3, 2], 0.25).to_dtype(DType::F16)?.requires_grad_();
        let out_hi = x_hi.matmul_scaled_as(&y_hi, 0.125, DType::F32)?;
        let gr_hi = out_hi.backward_with(&Tensor::full([2, 2], 100_000.0))?;
        let want_hi = half::f16::from_f32(6_250.0).to_f32();
        assert_eq!(gr_hi.get(&x_hi).unwrap().to_dtype(DType::F32)?.to_vec::<f32>()?, vec![want_hi; 6]);
        assert_eq!(gr_hi.get(&y_hi).unwrap().to_dtype(DType::F32)?.to_vec::<f32>()?, vec![want_hi; 6]);

        // 3. alpha = 1024.0 with g = 1e-8 (< F16 min subnormal) must not flush to zero prematurely.
        //    g * alpha = 1.024e-5; each entry of gx = 2 * (1.024e-5 * 1.0) = 2.048e-5.
        let x_lo = Tensor::full([2, 3], 1.0).to_dtype(DType::F16)?.requires_grad_();
        let y_lo = Tensor::full([3, 2], 1.0).to_dtype(DType::F16)?.requires_grad_();
        let out_lo = x_lo.matmul_scaled_as(&y_lo, 1024.0, DType::F32)?;
        let gr_lo = out_lo.backward_with(&Tensor::full([2, 2], 1e-8))?;
        for v in gr_lo.get(&x_lo).unwrap().to_dtype(DType::F32)?.to_vec::<f32>()? {
            assert!((v - 2.048e-5).abs() < 2e-7, "underflowed gx: {v}");
        }
        for v in gr_lo.get(&y_lo).unwrap().to_dtype(DType::F32)?.to_vec::<f32>()? {
            assert!((v - 2.048e-5).abs() < 2e-7, "underflowed gy: {v}");
        }
        Ok(())
    }
}
