//! Reductions, softmax family and top-k.

use std::borrow::Cow;

use super::{grads, opt_unsupported, with_views, with_views_of};
use crate::backend::ReduceOp;
use crate::shape::DimVec;
use crate::{AllDims, DType, Dim, Dims, Error, Layout, Result, Shape, Tensor};

/// `src` with every run of dims that are all reduced or all kept merged into one, and which of those are reduced.
fn merge_reduce_dims(src: &[usize], dims: &[usize]) -> (Shape, DimVec) {
    let (mut merged, mut reduced, mut i) = (DimVec::new(), DimVec::new(), 0);
    while i < src.len() {
        let red = dims.contains(&i);
        let mut size = 1;
        while i < src.len() && dims.contains(&i) == red {
            size *= src[i];
            i += 1;
        }
        if red {
            reduced.push(merged.len());
        }
        merged.push(size);
    }
    (Shape::from(merged), reduced)
}

/// `src` with `dims` at size 1 (`keepdim`) or left out.
fn reduced_shape(src: &[usize], dims: &[usize], keepdim: bool) -> Shape {
    let mut out = DimVec::new();
    for (i, &d) in src.iter().enumerate() {
        if !dims.contains(&i) {
            out.push(d);
        } else if keepdim {
            out.push(1);
        }
    }
    Shape::from(out)
}

macro_rules! reduce_fns {
    ($($doc:literal pub fn $name:ident ($($args:tt)*) -> $ret:ty { $($body:tt)* })*) => {
        $(#[doc = $doc] pub fn $name ($($args)*) -> $ret { $($body)* })*
    };
}

impl Tensor {
    /// `self` as a contiguous tensor to read through [`Layout`]s of other shapes: borrowed if it already is one.
    fn contiguous_source(&self) -> Result<Cow<'_, Tensor>> {
        Ok(if self.is_contiguous() { Cow::Borrowed(self) } else { Cow::Owned(self.copy_contiguous()?) })
    }

    /// Reduce over the sorted `dims`, storing the result as `out_dtype` in the shape [`reduced_shape`] gives it.
    fn reduce_dims(
        &self,
        op: ReduceOp,
        dims: &[usize],
        keepdim: bool,
        out_dtype: DType,
        name: &'static str,
    ) -> Result<Tensor> {
        self.check_float(name)?;
        if dims.is_empty() {
            return if self.dtype() == out_dtype {
                Ok(self.detach())
            } else {
                self.detach().to_dtype(out_dtype)
            };
        }
        let (b, (merged, reduced)) = (self.backend()?, merge_reduce_dims(self.dims(), dims));
        let mut cur = self.contiguous_source()?;
        let mut layout = Layout::contiguous_at(merged, cur.layout().offset());
        for (i, &d) in reduced.iter().enumerate().rev() {
            let step_out = if i == 0 {
                out_dtype
            } else if op == ReduceOp::Sum && (cur.dtype() == DType::F16 || out_dtype == DType::F32) {
                DType::F32
            } else {
                cur.dtype()
            };
            let s = with_views([&*cur], [&layout], |[v]| b.reduce_as(op, v, d, step_out))?;
            let shape = layout.shape().with_dim(d, 1);
            if i == 0 {
                return Tensor::wrap(s, reduced_shape(self.dims(), dims, keepdim), name);
            }
            layout = Layout::contiguous(shape.clone());
            cur = Cow::Owned(Tensor::wrap(s, shape, name)?);
        }
        unreachable!("a non-empty list of dims merges into at least one")
    }

    /// The gradient of a sum: `self` with the reduced dims back at size 1 (`kept`), repeated over `shape` (a view).
    fn spread(&self, kept: &Shape, shape: &Shape) -> Result<Tensor> {
        match self.layout().reshape(kept) {
            Some(l) => Ok(self.with_layout(l.broadcast_to(shape, "broadcast_to")?)),
            None => self.reshape(kept)?.broadcast_to(shape),
        }
    }

    fn finish_reduce(t: Tensor, dims: &[usize], keepdim: bool) -> Result<Tensor> {
        if keepdim { Ok(t) } else { t.reshape(reduced_shape(t.dims(), dims, false)) }
    }

    fn sum_impl(
        &self,
        op: &'static str,
        dims: impl Dims,
        keepdim: bool,
        out_dtype: DType,
        cast_grad: bool,
    ) -> Result<Tensor> {
        let dims = dims.to_indices(self.rank(), op)?;
        let out = self.reduce_dims(ReduceOp::Sum, &dims, keepdim, out_dtype, op)?;
        Ok(out.maybe_track_none(op, &[self], || {
            let (in_shape, in_dt) = (self.shape().clone(), self.dtype());
            let kept = reduced_shape(self.dims(), &dims, true);
            move |g| {
                let g_in = if cast_grad && g.dtype() != in_dt { g.to_dtype(in_dt)? } else { g.clone() };
                Ok(grads![Some(g_in.spread(&kept, &in_shape)?)])
            }
        }))
    }

    /// Sum over `dims` (a dim, list of dims, or [`AllDims`]).
    pub fn sum(&self, dims: impl Dims, keepdim: bool) -> Result<Tensor> {
        self.sum_impl("sum", dims, keepdim, self.dtype(), false)
    }

    /// Sum over `dims`, storing the result as `out_dtype` (`F32` or `F16` on `F16` backends).
    ///
    /// When `self` is `F16` and `out_dtype` is `F32`, backends accumulate directly from `F16` into `F32`
    /// without materializing a full `F32` copy of `self`.
    pub fn reduce_sum_as(&self, dims: impl Dims, keepdim: bool, out_dtype: DType) -> Result<Tensor> {
        const OP: &str = "reduce_sum_as";
        self.check_float(OP)?;
        match out_dtype {
            DType::F32 => {}
            DType::F16 if crate::backend::computes_f16(self.device()) => {}
            got => return Err(Error::DTypeMismatch { op: OP, expected: DType::F32, got }),
        }
        self.sum_impl(OP, dims, keepdim, out_dtype, true)
    }

    /// Mean over `dims` (`F16` inputs are averaged in `F32` and rounded back).
    pub fn mean(&self, dims: impl Dims, keepdim: bool) -> Result<Tensor> {
        const OP: &str = "mean";
        let d = dims.to_indices(self.rank(), OP)?;
        let n: usize = d.iter().map(|&i| self.dims()[i]).product();
        let (dt, scale) = (self.dtype(), 1.0 / n.max(1) as f32);
        // One node for the sum, its scale and the casts around them.
        let out = crate::with_no_grad(|| {
            let sum = self.reduce_dims(ReduceOp::Sum, &d, keepdim, DType::F32, OP)?;
            sum.mul_scalar(scale)?.to_dtype(dt)
        })?;
        Ok(out.maybe_track_none(OP, &[self], || {
            let (in_shape, kept) = (self.shape().clone(), reduced_shape(self.dims(), &d, true));
            move |g| {
                let g = if dt == DType::F16 {
                    g.to_dtype(DType::F32)?.mul_scalar(scale)?.to_dtype(dt)?
                } else {
                    g.mul_scalar(scale)?
                };
                Ok(grads![Some(g.spread(&kept, &in_shape)?)])
            }
        }))
    }

    /// Variance over `dims` (`unbiased` divides by `n - 1`; `F16` inputs run in `F32`).
    pub fn var(&self, dims: impl Dims, unbiased: bool, keepdim: bool) -> Result<Tensor> {
        let d = dims.to_indices(self.rank(), "var")?;
        self.check_float("var")?;
        if self.dtype() == DType::F16 {
            return self.to_dtype(DType::F32)?.var(&d, unbiased, keepdim)?.to_dtype(DType::F16);
        }
        let n: usize = d.iter().map(|&i| self.dims()[i]).product();
        let denom = if unbiased { n.saturating_sub(1) } else { n };
        if !d.is_empty() && denom > 0 {
            let (merged, reduced) = merge_reduce_dims(self.dims(), &d);
            if reduced.len() == 1 {
                let (b, cur) = (self.backend()?, self.contiguous_source()?);
                let layout = Layout::contiguous_at(merged, cur.layout().offset());
                let s = with_views([&*cur], [&layout], |[v]| b.reduce_var(v, reduced[0], unbiased));
                if let Some(s) = opt_unsupported(s)? {
                    let out = Tensor::wrap(s, reduced_shape(self.dims(), &d, keepdim), "var")?;
                    return Ok(out.maybe_track_only_saved("var", &[self], &[self], || {
                        let (x_saved, scale) = (self.captured(), 2.0 / denom as f32);
                        let keep_shape = reduced_shape(self.dims(), &d, true);
                        move |g| {
                            let raw = x_saved
                                .sub(&x_saved.mean(&d, true)?)?
                                .mul(&g.reshape(&keep_shape)?.mul_scalar(scale)?)?;
                            Ok(grads![Some(raw.sub(&raw.mean(&d, true)?)?)])
                        }
                    }));
                }
            }
        }
        self.sub(&self.mean(&d, true)?)?.square()?.sum(&d, keepdim)?.mul_scalar(1.0 / denom as f32)
    }

    fn extreme(&self, op: ReduceOp, dims: impl Dims, keepdim: bool, name: &'static str) -> Result<Tensor> {
        let dims = dims.to_indices(self.rank(), name)?;
        if self.numel() == 0 {
            return Err(Error::invalid_shape(name, self.shape(), "cannot reduce an empty tensor"));
        }
        let out = self.reduce_dims(op, &dims, keepdim, self.dtype(), name)?;
        Ok(out.maybe_track_out(name, &[self], |out_copy| {
            let keep_shape = reduced_shape(self.dims(), &dims, true);
            let (x, y) = (self.captured(), out_copy.with_layout(Layout::contiguous(keep_shape)));
            move |g| {
                let mask = x.eq(&y)?;
                Ok(grads![Some(mask.mul(&g.reshape(y.shape())?.div(&mask.sum(&dims, true)?)?)?)])
            }
        }))
    }

    fn arg_extreme(&self, op: ReduceOp, dim: impl Dim, keepdim: bool, name: &'static str) -> Result<Tensor> {
        self.check_float(name)?;
        let d = dim.to_index(self.rank(), name)?;
        if self.dims()[d] == 0 {
            return Err(Error::invalid_shape(name, self.shape(), "cannot reduce an empty dimension"));
        }
        let b = self.backend()?;
        let out = Tensor::wrap(self.with_view(|v| b.reduce(op, v, d))?, self.shape().with_dim(d, 1), name)?;
        Self::finish_reduce(out, &[d], keepdim)
    }

    reduce_fns! {
        "Sum of all elements as a rank-0 tensor." pub fn sum_all(&self) -> Result<Tensor> { self.sum(AllDims, false) }
        "Mean of all elements as a rank-0 tensor." pub fn mean_all(&self) -> Result<Tensor> { self.mean(AllDims, false) }
        "Maximum over `dims`." pub fn max(&self, dims: impl Dims, keepdim: bool) -> Result<Tensor> { self.extreme(ReduceOp::Max, dims, keepdim, "max") }
        "Minimum over `dims`." pub fn min(&self, dims: impl Dims, keepdim: bool) -> Result<Tensor> { self.extreme(ReduceOp::Min, dims, keepdim, "min") }
        "Maximum of all elements as a rank-0 tensor." pub fn max_all(&self) -> Result<Tensor> { self.max(AllDims, false) }
        "Minimum of all elements as a rank-0 tensor." pub fn min_all(&self) -> Result<Tensor> { self.min(AllDims, false) }
        "Index of the first maximum along `dim`, as `I64`." pub fn argmax(&self, dim: impl Dim, keepdim: bool) -> Result<Tensor> { self.arg_extreme(ReduceOp::ArgMax, dim, keepdim, "argmax") }
        "Index of the first minimum along `dim`, as `I64`." pub fn argmin(&self, dim: impl Dim, keepdim: bool) -> Result<Tensor> { self.arg_extreme(ReduceOp::ArgMin, dim, keepdim, "argmin") }
        "Numerically stable softmax along `dim`." pub fn softmax(&self, dim: impl Dim) -> Result<Tensor> { self.softmax_impl(dim, false) }
        "Numerically stable log-softmax along `dim`." pub fn log_softmax(&self, dim: impl Dim) -> Result<Tensor> { self.softmax_impl(dim, true) }
    }

    fn softmax_impl(&self, dim: impl Dim, log: bool) -> Result<Tensor> {
        let name = if log { "log_softmax" } else { "softmax" };
        if self.dtype() == DType::F16 && crate::autocast::autocast_dtype().is_some() {
            return self.to_dtype(DType::F32)?.softmax_impl(dim, log);
        }
        self.check_float(name)?;
        let (d, b) = (dim.to_index(self.rank(), name)?, self.backend()?);
        let out = Tensor::wrap(self.with_view(|v| b.softmax(v, d, log))?, self.shape().clone(), name)?;
        Ok(out.maybe_track_only_out(name, &[self], |y| {
            move |g| {
                y.check_same_device(g, name)?;
                g.check_float_like(&y, name)?;
                let b = y.backend()?;
                let gx = match opt_unsupported(with_views_of([&y, g], |[vy, vg]| {
                    b.softmax_backward(vy, vg, d, log)
                }))? {
                    Some(s) => Tensor::wrap(s, y.shape().clone(), name)?,
                    None if log => g.sub(&y.exp()?.mul(&g.sum(d, true)?)?)?,
                    None => y.mul(&g.sub(&g.mul(&y)?.sum(d, true)?)?)?,
                };
                Ok(grads![Some(gx)])
            }
        }))
    }

    /// Numerically stable `log(sum(exp(x)))` over `dims` (upcasts `F16` to `F32`; rounds back outside autocast).
    pub fn logsumexp(&self, dims: impl Dims, keepdim: bool) -> Result<Tensor> {
        let d = dims.to_indices(self.rank(), "logsumexp")?;
        if self.dtype() == DType::F16 {
            self.check_float("logsumexp")?;
            let y = self.to_dtype(DType::F32)?.logsumexp(&d, keepdim)?;
            return if crate::autocast::autocast_dtype().is_some() { Ok(y) } else { y.to_dtype(DType::F16) };
        }
        let m = self.max(&d, true)?.detach().clamp(f32::MIN, f32::MAX)?;
        Self::finish_reduce(self.sub(&m)?.exp()?.sum(&d, true)?.log()?.add(&m)?, &d, keepdim)
    }

    /// `k` largest (or smallest) sorted entries along the last dim with their `I64` indices.
    pub fn topk(&self, k: usize, largest: bool) -> Result<(Tensor, Tensor)> {
        self.check_f32("topk")?;
        if self.rank() == 0 {
            return Err(Error::invalid_shape("topk", self.shape(), "needs rank >= 1"));
        }
        let d = self.dims()[self.rank() - 1];
        if k > d {
            return Err(Error::invalid_arg("topk", format!("k = {k} exceeds the last dimension ({d})")));
        }
        let b = self.backend()?;
        let (vs, is) = self.with_view(|v| b.topk(v, k, largest))?;
        let shape = self.shape().with_dim(self.rank() - 1, k);
        let (values, indices) = (Tensor::wrap(vs, shape.clone(), "topk")?, Tensor::wrap(is, shape, "topk")?);
        let values = values.maybe_track_only_saved("topk", &[self], &[&indices], || {
            let (idx, in_shape, last) = (indices.detach(), self.shape().clone(), self.rank() - 1);
            move |g| Ok(grads![Some(g.gather_backward(last, &idx, &in_shape)?)])
        });
        Ok((values, indices))
    }
}

#[cfg(test)]
mod tests {
    use crate::{AllDims, DType, Error, Result, Tensor};

    fn v1(t: &Tensor) -> Vec<f32> {
        t.to_vec::<f32>().unwrap()
    }
    fn v2(t: &Tensor) -> Vec<Vec<f32>> {
        t.to_vec2::<f32>().unwrap()
    }

    #[test]
    fn reductions_softmax_topk_and_logsumexp() -> Result<()> {
        let x = Tensor::arange(0.0, 24.0, 1.0)?.reshape([2, 3, 4])?;
        assert_eq!(v1(&x.sum(1, false)?), [12., 15., 18., 21., 48., 51., 54., 57.]);
        assert_eq!(
            (x.sum([0, 2], true)?.dims(), v1(&x.sum([0, 2], false)?)),
            (&[1, 3, 1][..], vec![60., 92., 124.])
        );
        assert_eq!((x.sum_all()?.item::<f32>()?, v1(&x.mean(-1, false)?)[0]), (276.0, 1.5));
        assert_eq!(
            (&v1(&x.max(1, false)?)[..4], x.min(AllDims, false)?.item::<f32>()?),
            (&[8., 9., 10., 11.][..], 0.0)
        );
        assert_eq!(
            (x.argmax(2, false)?.to_vec::<i64>()?, x.argmin(0, true)?.dims()),
            (vec![3; 6], &[1, 3, 4][..])
        );
        assert_eq!(v1(&x.transpose(0, 2)?.sum(2, false)?)[..3], [12., 20., 28.]);
        let v = Tensor::from_slice(&[1.0f32, 2., 3., 4.], [4])?;
        assert!(
            (v.var(0, true, false)?.item::<f32>()? - 5.0 / 3.0).abs() < 1e-6
                && (v.var(0, false, false)?.item::<f32>()? - 1.25).abs() < 1e-6
        );
        assert!(x.sum([1, 1], false).is_err() && x.sum(3, false).is_err());

        let sx = Tensor::from_slice(&[1.0f32, 2., 3., 1000., 1000., 1000.], [2, 3])?;
        let (s, e) = (v2(&sx.softmax(-1)?), [1.0f32, 2., 3.].map(f32::exp));
        let tot: f32 = e.iter().sum();
        assert!((0..3).all(|j| (s[0][j] - e[j] / tot).abs() < 1e-6 && (s[1][j] - 1.0 / 3.0).abs() < 1e-6));
        assert!((v2(&sx.log_softmax(1)?)[1][0] + 3f32.ln()).abs() < 1e-5);
        let lse = v1(&sx.logsumexp(1, false)?);
        assert!((lse[0] - tot.ln()).abs() < 1e-5 && (lse[1] - (1000.0 + 3f32.ln())).abs() < 1e-3);
        assert!(
            v1(&sx.softmax(0)?).iter().zip(v1(&sx.t()?.softmax(1)?.t()?)).all(|(p, q)| (p - q).abs() < 1e-6)
        );

        let tx = Tensor::from_slice(&[1.0f32, 5., 3., 5., 2., 0., -1., 4.], [2, 4])?;
        let ((v, i), (v2t, i2)) = (tx.topk(2, true)?, tx.topk(3, false)?);
        assert_eq!(
            (v2(&v), i.to_vec2::<i64>()?),
            (vec![vec![5., 5.], vec![4., 2.]], vec![vec![1, 3], vec![3, 0]])
        );
        assert_eq!(
            (v2(&v2t)[1].as_slice(), i2.to_vec2::<i64>()?[0].as_slice()),
            (&[-1., 0., 2.][..], &[0, 2, 1][..])
        );
        assert!(tx.topk(5, true).is_err());

        let sz = Tensor::from_slice(&[-0.0f32, 0., 0., -0.], [4])?;
        let (i1, i2, i3, am) = (
            sz.topk(1, true)?.1.to_vec::<i64>()?,
            sz.topk(1, false)?.1.to_vec::<i64>()?,
            sz.topk(4, true)?.1.to_vec::<i64>()?,
            sz.argmax(0, false)?.item::<i64>()?,
        );
        assert_eq!((i1, i2, i3, am), (vec![0], vec![0], vec![0, 1, 2, 3], 0));
        assert_eq!(
            v1(&Tensor::from_slice(&[f32::NEG_INFINITY; 4], [2, 2])?.logsumexp(1, false)?),
            [f32::NEG_INFINITY; 2]
        );
        let large = Tensor::full([2, 16], 60_000.0);
        let want = 60_000.0f32 + 16.0f32.ln();
        assert!(v1(&large.logsumexp(1, false)?).iter().all(|v| (v - want).abs() < 1e-2));
        let h = large.to_dtype(DType::F16)?;
        assert!(matches!(h.logsumexp(1, false), Err(Error::DTypeMismatch { .. })));
        let _a = crate::autocast();
        assert!(matches!(h.logsumexp(1, false), Err(Error::DTypeMismatch { .. })));
        Ok(())
    }

    #[test]
    fn reduce_sum_as_grad_check_and_validation() -> Result<()> {
        use crate::rng::Rng;
        use crate::testing::grad_check;

        let mut rng = Rng::seed(402);
        let x = Tensor::randn([2, 3, 4, 3], 0.0, 1.0, &mut rng);
        for dims in [vec![0usize], vec![2], vec![0, 2, 3], vec![0, 1, 2, 3]] {
            for keepdim in [false, true] {
                let d = dims.clone();
                grad_check(
                    move |xs| xs[0].reduce_sum_as(d.clone(), keepdim, DType::F32),
                    std::slice::from_ref(&x),
                )?;
            }
        }
        // Empty dims list preserves values and passes grad_check.
        let empty: &[usize] = &[];
        grad_check(|xs| xs[0].reduce_sum_as(empty, true, DType::F32), std::slice::from_ref(&x))?;
        // Reject F16 output on CPU (computes_f16 == false) and non-float output.
        assert!(matches!(x.reduce_sum_as([0], false, DType::F16), Err(Error::DTypeMismatch { .. })));
        assert!(matches!(x.reduce_sum_as([0], false, DType::I64), Err(Error::DTypeMismatch { .. })));

        // Default Backend::reduce_as guards ArgMax/ArgMin to require I64 output.
        let b = x.backend()?;
        let ok_arg = x.with_view(|v| b.reduce_as(crate::backend::ReduceOp::ArgMax, v, 2, DType::I64))?;
        assert_eq!(ok_arg.dtype(), DType::I64);
        for op in [crate::backend::ReduceOp::ArgMax, crate::backend::ReduceOp::ArgMin] {
            let err = x.with_view(|v| b.reduce_as(op, v, 2, DType::F32));
            assert!(matches!(
                err,
                Err(Error::DTypeMismatch { op: "reduce_as", expected: DType::I64, got: DType::F32 })
            ));
        }
        Ok(())
    }
}
