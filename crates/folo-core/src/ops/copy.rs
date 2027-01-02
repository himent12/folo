//! Ops that build new storage: concatenation, splitting, indexing, selection, padding, conversion.

use std::borrow::Borrow;

use smallvec::SmallVec;

use super::{check_shape_eq, grads, with_views, with_views_of};
use crate::backend;
use crate::shape::DimVec;
use crate::{DType, Device, Dim, Error, Layout, Result, Shape, Storage, Tensor};

impl Tensor {
    fn check_match_except_dim(&self, other: &Tensor, d: usize, op: &'static str) -> Result<()> {
        if other.rank() != self.rank()
            || !other.dims().iter().zip(self.dims()).enumerate().all(|(i, (a, b))| i == d || a == b)
        {
            return Err(Error::ShapeMismatch { op, lhs: self.shape().clone(), rhs: other.shape().clone() });
        }
        Ok(())
    }
    fn index_common(&self, dim: impl Dim, idx: &Tensor, op: &'static str) -> Result<usize> {
        let d = dim.to_index(self.rank(), op)?;
        idx.check_index_dtype(op)?;
        self.check_same_device(idx, op)?;
        Ok(d)
    }
    /// Split into views of `size` along `dim` (last piece may be smaller).
    pub fn split(&self, size: usize, dim: impl Dim) -> Result<Vec<Tensor>> {
        let d = dim.to_index(self.rank(), "split")?;
        if size == 0 {
            return Err(Error::invalid_arg("split", "size must be positive"));
        }
        let n = self.dims()[d];
        (0..n.div_ceil(size)).map(|i| self.narrow(d, i * size, size.min(n - i * size))).collect()
    }
    /// Split into `chunks` nearly equal views along `dim` (piece size `ceil(n / chunks)`).
    pub fn chunk(&self, chunks: usize, dim: impl Dim) -> Result<Vec<Tensor>> {
        let d = dim.to_index(self.rank(), "chunk")?;
        if chunks == 0 {
            return Err(Error::invalid_arg("chunk", "chunks must be positive"));
        }
        self.split(self.dims()[d].div_ceil(chunks).max(1), d)
    }
    /// Select entries `indices` (1-D, `I64`/`U32`) along `dim` (any dtype).
    pub fn index_select(&self, dim: impl Dim, indices: &Tensor) -> Result<Tensor> {
        self.select_index_op(dim, indices, false)
    }
    /// Copy of `self` with `src` slices added at 1-D `indices` along `dim` (duplicates accumulate).
    pub fn index_add(&self, dim: impl Dim, indices: &Tensor, src: &Tensor) -> Result<Tensor> {
        self.scatter_index_op(dim, indices, src, false)
    }
    /// Gather along `dim` at `index` (output has `index`'s shape).
    pub fn gather(&self, dim: impl Dim, index: &Tensor) -> Result<Tensor> {
        self.select_index_op(dim, index, true)
    }
    /// Copy of `self` with `src` scatter-added along `dim` at `index`.
    pub fn scatter_add(&self, dim: impl Dim, index: &Tensor, src: &Tensor) -> Result<Tensor> {
        self.scatter_index_op(dim, index, src, true)
    }
    pub(crate) fn gather_backward(&self, d: usize, index: &Tensor, in_shape: &Shape) -> Result<Tensor> {
        let b = self.backend()?;
        Tensor::wrap(
            with_views_of([self, index], |[gv, iv]| b.gather_backward(gv, d, iv, in_shape))?,
            in_shape.clone(),
            "gather_backward",
        )
    }
    /// `value` where `mask != 0`, else `self` (`mask` broadcasts to `self`).
    pub fn masked_fill(&self, mask: &Tensor, value: f32) -> Result<Tensor> {
        let out = mask.where_cond(&self.scalar_like(value)?, self)?;
        if out.shape() != self.shape() {
            return Err(Error::ShapeMismatch {
                op: "masked_fill",
                lhs: self.shape().clone(),
                rhs: mask.shape().clone(),
            });
        }
        Ok(out)
    }
    /// Convert to `dtype` (gradients flow between float dtypes).
    pub fn to_dtype(&self, dtype: DType) -> Result<Tensor> {
        if dtype == self.dtype() {
            return Ok(self.clone());
        }
        let b = self.backend()?;
        let out = Tensor::wrap(self.with_view(|v| b.cast(v, dtype))?, self.shape().clone(), "to_dtype")?;
        if !(dtype.is_float() && self.dtype().is_float()) {
            return Ok(out);
        }
        Ok(out.maybe_track_none("to_dtype", &[self], || {
            let src = self.dtype();
            move |g| Ok(grads![Some(g.to_dtype(src)?)])
        }))
    }
    /// Copy to `device` (no-op if already there; gradients flow back to source device).
    pub fn to_device(&self, device: Device) -> Result<Tensor> {
        if device == self.device() {
            return Ok(self.clone());
        }
        let s = backend::backend(device)?.upload(device, &self.to_cpu_storage()?)?;
        let out = Tensor::wrap(s, self.shape().clone(), "to_device")?;
        Ok(out.maybe_track_none("to_device", &[self], || {
            let src = self.device();
            move |g| Ok(grads![Some(g.to_device(src)?)])
        }))
    }
    fn check_leaf(&self, op: &'static str, alt: &'static str) -> Result<()> {
        if !self.is_leaf() {
            return Err(Error::Autograd(format!(
                "{op}: {} is the result of a recorded op; detach it or use {alt}",
                self.grad_fn_name().unwrap_or("?")
            )));
        }
        Ok(())
    }
    fn replace_leaf_storage(&self, make: impl FnOnce(&Storage) -> Result<Storage>) -> Result<()> {
        let cell = self.cell();
        let mut guard = cell.write_unversioned();
        let new = make(&guard)?;
        cell.replace(&mut guard, new);
        cell.mark_modified();
        Ok(())
    }
    /// Convert this leaf tensor's storage to `dtype` in place (keeps identity, `requires_grad`, layout; bumps version).
    pub fn to_dtype_(&self, dtype: DType) -> Result<()> {
        if dtype == self.dtype() {
            return Ok(());
        }
        self.check_leaf("to_dtype_", "to_dtype")?;
        self.replace_leaf_storage(|s| {
            backend::backend(s.device())?
                .cast(backend::View::new(s, &Layout::contiguous(Shape::new(&[s.len()]))), dtype)
        })
    }

    fn select_index_op(&self, dim: impl Dim, idx: &Tensor, is_gather: bool) -> Result<Tensor> {
        let op = if is_gather { "gather" } else { "index_select" };
        let d = self.index_common(dim, idx, op)?;
        let out_shape = if is_gather {
            self.check_match_except_dim(idx, d, op)?;
            idx.shape().clone()
        } else {
            if idx.rank() != 1 {
                return Err(Error::invalid_shape(op, idx.shape(), "indices must be 1-D"));
            }
            self.shape().with_dim(d, idx.numel())
        };
        let b = self.backend()?;
        let s =
            with_views_of(
                [self, idx],
                |[x, i]| if is_gather { b.gather(x, d, i) } else { b.index_select(x, d, i) },
            )?;
        let out = Tensor::wrap(s, out_shape, op)?;
        Ok(out.maybe_track_only_saved(op, &[self], &[idx], || {
            let (idx, in_shape) = (idx.detach(), self.shape().clone());
            move |g| {
                let gx = if is_gather {
                    g.gather_backward(d, &idx, &in_shape)?
                } else {
                    let b = g.backend()?;
                    let s =
                        with_views_of([g, &idx], |[gv, iv]| b.index_select_backward(gv, d, iv, &in_shape))?;
                    Tensor::wrap(s, in_shape.clone(), "index_select_backward")?
                };
                Ok(grads![Some(gx)])
            }
        }))
    }

    fn scatter_index_op(
        &self,
        dim: impl Dim,
        idx: &Tensor,
        src: &Tensor,
        is_scatter: bool,
    ) -> Result<Tensor> {
        let op = if is_scatter { "scatter_add" } else { "index_add" };
        let d = self.index_common(dim, idx, op)?;
        if is_scatter {
            self.check_match_except_dim(idx, d, op)?;
        }
        self.check_f32(op)?;
        src.check_f32(op)?;
        self.check_same_device(src, op)?;
        if is_scatter {
            check_shape_eq(op, idx.shape(), src.shape())?;
        } else if idx.rank() != 1 || src.shape() != &self.shape().with_dim(d, idx.numel()) {
            return Err(Error::ShapeMismatch { op, lhs: self.shape().clone(), rhs: src.shape().clone() });
        }
        let b = self.backend()?;
        let s = with_views_of([self, idx, src], |[x, i, s]| {
            if is_scatter { b.scatter_add(x, d, i, s) } else { b.index_add(x, d, i, s) }
        })?;
        let out = Tensor::wrap(s, self.shape().clone(), op)?;
        if !Tensor::needs_track(&[self, src]) {
            return Ok(out);
        }
        let (need_self, need_src) = (self.requires_grad(), src.requires_grad());
        if need_src {
            Ok(out.maybe_track_only_saved(op, &[self, src], &[idx], || {
                let idx = idx.detach();
                move |g| {
                    Ok(grads![need_self.then(|| g.clone()), Some(g.select_index_op(d, &idx, is_scatter)?)])
                }
            }))
        } else {
            Ok(out.maybe_track_none(op, &[self, src], || move |g| Ok(grads![Some(g.clone()), None])))
        }
    }

    /// Concatenate along `dim`. All tensors need the same rank, dtype, device, and non-`dim` sizes.
    pub fn cat<T: Borrow<Tensor>>(tensors: &[T], dim: impl Dim) -> Result<Tensor> {
        let first = tensors.first().ok_or_else(|| Error::invalid_arg("cat", "no tensors given"))?.borrow();
        let d = dim.to_index(first.rank(), "cat")?;
        let mut total = 0usize;
        for t in tensors {
            let t = t.borrow();
            first.check_same_device(t, "cat")?;
            t.check_dtype(first.dtype(), "cat")?;
            first.check_match_except_dim(t, d, "cat")?;
            total = total
                .checked_add(t.dims()[d])
                .ok_or_else(|| Error::invalid_arg("cat", "concatenated dimension overflows usize"))?;
        }
        if tensors.len() == 1 {
            return Ok(first.clone());
        }
        let shape = first.shape().with_dim(d, total);
        let numel = shape
            .dims()
            .iter()
            .try_fold(1usize, |a, &b| a.checked_mul(b))
            .ok_or_else(|| Error::invalid_arg("cat", format!("output shape {shape} overflows usize")))?;
        let out = Tensor::uninit_with(&shape, first.dtype(), first.device())?;
        let inputs: SmallVec<[&Tensor; 8]> = tensors.iter().map(Borrow::borrow).collect();
        let sizes: SmallVec<[usize; 8]> = inputs.iter().map(|t| t.dims()[d]).collect();
        if numel > 0 {
            let mut os = out.cell().write();
            let used_fast = first.device().is_cpu()
                && inputs.iter().all(|t| t.numel() == 0 || t.is_contiguous())
                && super::try_with_views_dyn(&inputs, |views| crate::cpu::cat_contiguous(&mut os, views, d))
                    == Some(true);
            if !used_fast {
                let (b, full, mut start) = (first.backend()?, Layout::contiguous(shape), 0);
                for (&t, &n) in inputs.iter().zip(&sizes) {
                    t.with_view(|v| b.copy_into(&mut os, &full.slice(d, start, n, 1), v))?;
                    start += n;
                }
            }
        }
        Ok(out.maybe_track_none("cat", &inputs, || {
            let reqs: SmallVec<[bool; 8]> = inputs.iter().map(|t| t.requires_grad()).collect();
            move |g| {
                let (mut start, mut gs) = (0, SmallVec::new());
                for (&n, &req) in sizes.iter().zip(&reqs) {
                    gs.push(if req { Some(g.narrow(d, start, n)?) } else { None });
                    start += n;
                }
                Ok(gs)
            }
        }))
    }

    /// Stack along a new dimension `dim` (`0..=rank`); all tensors must share a shape.
    pub fn stack<T: Borrow<Tensor>>(tensors: &[T], dim: impl Dim) -> Result<Tensor> {
        let first = tensors.first().ok_or_else(|| Error::invalid_arg("stack", "no tensors given"))?.borrow();
        let d = dim.to_index(first.rank() + 1, "stack")?;
        let parts = tensors
            .iter()
            .map(|t| {
                let t = t.borrow();
                check_shape_eq("stack", first.shape(), t.shape())?;
                t.unsqueeze(d)
            })
            .collect::<Result<SmallVec<[Tensor; 8]>>>()?;
        Tensor::cat(&parts, d)
    }

    /// Split into views with explicit `sizes` along `dim`.
    pub fn split_sizes(&self, sizes: &[usize], dim: impl Dim) -> Result<Vec<Tensor>> {
        let d = dim.to_index(self.rank(), "split_sizes")?;
        if sizes.iter().sum::<usize>() != self.dims()[d] {
            return Err(Error::invalid_arg(
                "split_sizes",
                format!("sizes {sizes:?} do not sum to dimension {d} of {}", self.shape()),
            ));
        }
        let mut start = 0;
        sizes
            .iter()
            .map(|&s| {
                let t = self.narrow(d, start, s);
                start += s;
                t
            })
            .collect()
    }

    /// `self != 0 ? on_true : on_false` with broadcasting over all three (`self` is `F32`/`U8`).
    pub fn where_cond(&self, on_true: &Tensor, on_false: &Tensor) -> Result<Tensor> {
        if !matches!(self.dtype(), DType::F32 | DType::U8) {
            return Err(Error::UnsupportedDType { op: "where_cond", dtype: self.dtype() });
        }
        on_true.check_float("where_cond")?;
        on_false.check_float_like(on_true, "where_cond")?;
        self.check_same_device_all(&[on_true, on_false], "where_cond")?;
        let shape = self
            .shape()
            .broadcast(on_true.shape(), "where_cond")?
            .broadcast(on_false.shape(), "where_cond")?;
        let (lc, la, lb) = (
            self.layout().broadcast_to(&shape, "where_cond")?,
            on_true.layout().broadcast_to(&shape, "where_cond")?,
            on_false.layout().broadcast_to(&shape, "where_cond")?,
        );
        let b = self.backend()?;
        let out = Tensor::wrap(
            with_views([self, on_true, on_false], [&lc, &la, &lb], |[c, a, f]| b.where_cond(c, a, f))?,
            shape,
            "where_cond",
        )?;
        Ok(out.maybe_track_only_saved("where_cond", &[on_true, on_false], &[self], || {
            let cond = self.detach();
            let sa = on_true.requires_grad().then(|| on_true.shape().clone());
            let sb = on_false.requires_grad().then(|| on_false.shape().clone());
            move |g| {
                let zero = g.scalar_like(0.0)?;
                let ga = sa.as_ref().map(|s| cond.where_cond(g, &zero)?.sum_to(s)).transpose()?;
                let gb = sb.as_ref().map(|s| cond.where_cond(&zero, g)?.sum_to(s)).transpose()?;
                Ok(grads![ga, gb])
            }
        }))
    }

    /// Pad the last `pads.len()` dims with `value` (`pads[i] = (before, after)`).
    pub fn pad(&self, pads: &[(usize, usize)], value: f32) -> Result<Tensor> {
        if pads.len() > self.rank() {
            return Err(Error::invalid_arg("pad", format!("{} pads for rank {}", pads.len(), self.rank())));
        }
        let off = self.rank() - pads.len();
        let mut dims: DimVec = self.dims().iter().copied().collect();
        for (i, &(a, b)) in pads.iter().enumerate() {
            dims[off + i] += a + b;
        }
        let shape = Shape::from(dims);
        let out = Tensor::full_with(&shape, value as f64, self.dtype(), self.device())?;
        let inner = pads
            .iter()
            .enumerate()
            .fold(Layout::contiguous(shape), |l, (i, &(a, _))| l.slice(off + i, a, self.dims()[off + i], 1));
        let b = self.backend()?;
        {
            let mut os = out.cell().write();
            self.with_view(|v| b.copy_into(&mut os, &inner, v))?;
        }
        Ok(out.maybe_track_none("pad", &[self], || {
            let (pads, in_dims): (SmallVec<[(usize, usize); 4]>, DimVec) =
                (pads.iter().copied().collect(), self.dims().iter().copied().collect());
            move |g| {
                let mut gx = g.clone();
                for (i, &(a, _)) in pads.iter().enumerate() {
                    gx = gx.narrow(off + i, a, in_dims[off + i])?;
                }
                Ok(grads![Some(gx)])
            }
        }))
    }

    /// Tile the tensor (`reps[i]` repeats along dim `i`; `reps` may exceed rank).
    pub fn repeat(&self, reps: &[usize]) -> Result<Tensor> {
        if reps.len() < self.rank() {
            return Err(Error::invalid_arg(
                "repeat",
                format!("{} repeats for rank {}", reps.len(), self.rank()),
            ));
        }
        let dims: SmallVec<[usize; 8]> =
            std::iter::repeat_n(1, reps.len() - self.rank()).chain(self.dims().iter().copied()).collect();
        let (mut inter, mut expanded, mut fin) =
            (SmallVec::<[usize; 8]>::new(), SmallVec::<[usize; 8]>::new(), DimVec::new());
        for (&d, &r) in dims.iter().zip(reps) {
            inter.extend([1, d]);
            expanded.extend([r, d]);
            fin.push(r * d);
        }
        self.reshape(inter.as_slice())?.broadcast_to(expanded.as_slice())?.contiguous()?.reshape(fin)
    }

    /// Move this leaf tensor's storage to `device` in place (keeps identity, `requires_grad`, layout; bumps version).
    pub fn to_device_(&self, device: Device) -> Result<()> {
        if device == self.device() {
            return Ok(());
        }
        self.check_leaf("to_device_", "to_device")?;
        let dst = backend::backend(device)?;
        self.replace_leaf_storage(|s| match s {
            Storage::Cpu(host) => dst.upload(device, host),
            s => {
                let host = backend::backend(s.device())?
                    .download(backend::View::new(s, &Layout::contiguous(Shape::new(&[s.len()]))))?;
                if device.is_cpu() { Ok(Storage::Cpu(host)) } else { dst.upload(device, &host) }
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use crate::{DType, Result, Tensor};

    fn t(v: &[f32], s: &[usize]) -> Tensor {
        Tensor::from_slice(v, s).unwrap()
    }
    fn v1(x: &Tensor) -> Vec<f32> {
        x.to_vec::<f32>().unwrap()
    }
    fn v2(x: &Tensor) -> Vec<Vec<f32>> {
        x.to_vec2::<f32>().unwrap()
    }
    fn ar(a: f32, b: f32, s: &[usize]) -> Tensor {
        Tensor::arange(a, b, 1.0).unwrap().reshape(s).unwrap()
    }

    #[test]
    fn cat_stack_split_and_fast_paths() -> Result<()> {
        let (a, b) = (t(&[1., 2., 3., 4.], &[2, 2]), t(&[5., 6.], &[1, 2]));
        assert_eq!(v2(&Tensor::cat(&[&a, &b], 0)?), [[1., 2.], [3., 4.], [5., 6.]]);
        assert_eq!(v2(&Tensor::cat(&[a.clone(), a.t()?], 1)?), [[1., 2., 1., 3.], [3., 4., 2., 4.]]);
        assert!(Tensor::cat(&[&a, &b], 1).is_err());
        let s = Tensor::stack(&[&a, &a], 1)?;
        assert_eq!((s.dims(), v1(&s)), (&[2, 2, 2][..], vec![1., 2., 1., 2., 3., 4., 3., 4.]));
        let r6 = Tensor::arange(0.0, 6.0, 1.0)?;
        assert_eq!(
            Tensor::arange(0.0, 7.0, 1.0)?.split(3, 0)?.iter().map(Tensor::numel).collect::<Vec<_>>(),
            [3, 3, 1]
        );
        assert_eq!(
            (r6.chunk(4, 0)?.len(), v1(&r6.split_sizes(&[1, 5], 0)?[1])),
            (3, vec![1., 2., 3., 4., 5.])
        );
        assert_eq!(
            Tensor::cat(&[Tensor::arange_i64(0, 2), Tensor::arange_i64(5, 6)], 0)?.to_vec::<i64>()?,
            [0, 1, 5]
        );

        let (a, b, empty) = (
            ar(0., 20_000., &[1, 20, 1000]),
            ar(20_000., 45_000., &[1, 25, 1000]),
            Tensor::zeros([1, 0, 1000]),
        );
        let c = Tensor::cat(&[&empty, &a, &empty, &b, &a], 1)?;
        let cv = v1(&c);
        assert_eq!(
            (c.dims(), cv[0], cv[19_999], cv[20_000], cv[44_999], cv[45_000], cv[64_999]),
            (&[1, 65, 1000][..], 0., 19_999., 20_000., 44_999., 0., 19_999.)
        );

        let (x, y) = (ar(0., 16_384., &[4096, 4]), ar(100_000., 132_768., &[4096, 8]));
        let z = Tensor::cat(&[&x, &y, &x], 1)?;
        assert_eq!(z.dims(), [4096, 16]);
        let zv = v1(&z);
        for r in [0, 1, 1023, 4095] {
            let row = &zv[r * 16..(r + 1) * 16];
            assert!((0..4).all(|k| row[k] == (r * 4 + k) as f32 && row[12 + k] == (r * 4 + k) as f32));
            assert!((0..8).all(|k| row[4 + k] == (100_000 + r * 8 + k) as f32));
        }
        let m = Tensor::cat(&[&ar(0., 20_000., &[2, 10, 1000]), &ar(50_000., 80_000., &[2, 15, 1000])], 1)?;
        let mv = v1(&m);
        assert_eq!(
            (m.dims(), mv[0], mv[10_000], mv[25_000], mv[35_000]),
            (&[2, 25, 1000][..], 0., 50_000., 10_000., 65_000.)
        );

        let (u1, u2) = (Tensor::from_slice(&[1u8, 2, 3, 4], [2, 2])?, Tensor::from_slice(&[9u8, 8], [2, 1])?);
        assert_eq!(Tensor::cat(&[&u1, &u2], 1)?.to_vec::<u8>()?, [1, 2, 9, 3, 4, 8]);
        let (h1, h2) = (
            t(&[1., 2., 3., 4.], &[2, 2]).to_dtype(DType::F16)?,
            t(&[5., 6.], &[2, 1]).to_dtype(DType::F16)?,
        );
        assert_eq!(v1(&Tensor::cat(&[&h1, &h2], 1)?.to_dtype(DType::F32)?), [1., 2., 5., 3., 4., 6.]);
        let (ga, gb) =
            (t(&[1., 2., 3., 4.], &[2, 2]).requires_grad_(), t(&[5., 6.], &[2, 1]).requires_grad_());
        let grads = Tensor::cat(&[&ga, &gb, &ga], 1)?.mul(&ar(1., 11., &[2, 5]))?.sum_all()?.backward()?;
        assert_eq!(
            (v1(grads.get(&ga).unwrap()), v1(grads.get(&gb).unwrap())),
            (vec![5., 7., 15., 17.], vec![3., 8.])
        );
        let huge = Tensor::scalar(1.0f32).broadcast_to([1, 1usize << (usize::BITS - 1)])?;
        assert!(Tensor::cat(&[&huge, &huge], 0).is_err());
        Ok(())
    }

    #[test]
    fn indexing_where_pad_repeat_cast() -> Result<()> {
        let x = ar(0., 12., &[3, 4]);
        let idx = Tensor::from_slice(&[2i64, 0, 2], [3])?;
        assert_eq!(v2(&x.index_select(0, &idx)?)[0], [8., 9., 10., 11.]);
        assert_eq!(
            v2(&x.index_select(1, &Tensor::from_slice(&[3u32, 1], [2])?)?),
            [[3., 1.], [7., 5.], [11., 9.]]
        );
        assert!(x.index_select(0, &Tensor::from_slice(&[3i64], [1])?).is_err());
        let gi = Tensor::from_slice(&[0i64, 3, 1, 1, 2, 0], [3, 2])?;
        assert_eq!(v2(&x.gather(1, &gi)?), [[0., 3.], [5., 5.], [10., 8.]]);
        assert_eq!(
            v2(&Tensor::zeros([3, 4]).scatter_add(1, &gi, &Tensor::ones([3, 2]))?)[1],
            [0., 2., 0., 0.]
        );
        assert_eq!(
            v2(&Tensor::zeros([3, 2]).index_add(0, &idx, &Tensor::ones([3, 2]))?),
            [[1., 1.], [0., 0.], [2., 2.]]
        );
        assert_eq!(
            Tensor::from_slice(&[1u8, 2, 3], [3])?
                .index_select(0, &Tensor::from_slice(&[2i64, 2], [2])?)?
                .to_vec::<u8>()?,
            [3, 3]
        );

        let x = t(&[1., -2., 3., -4.], &[2, 2]);
        let m = x.gt_scalar(0.0)?;
        assert_eq!(v1(&m.where_cond(&x, &t(&[0.0], &[]))?), [1., 0., 3., 0.]);
        assert_eq!(v1(&x.masked_fill(&m.to_dtype(DType::U8)?, 9.0)?), [9., -2., 9., -4.]);
        assert_eq!(
            v2(&x.pad(&[(1, 0), (0, 2)], 7.0)?),
            [[7., 7., 7., 7.], [1., -2., 7., 7.], [3., -4., 7., 7.]]
        );
        assert_eq!(v2(&t(&[1., 2.], &[2]).repeat(&[2, 3])?), [[1., 2., 1., 2., 1., 2.]; 2]);
        assert_eq!(v1(&x.to_dtype(DType::F16)?.to_dtype(DType::F32)?), [1., -2., 3., -4.]);
        assert_eq!(t(&[1.7, -1.7, 300.0], &[3]).to_dtype(DType::U8)?.to_vec::<u8>()?, [1, 0, 255]);
        let big = [(1i64 << 62) + (1 << 38) + 1, -((1i64 << 62) + (1 << 38) + 1), i64::MAX, i64::MIN];
        assert_eq!(v1(&Tensor::from_slice(&big, [4])?.to_dtype(DType::F32)?), big.map(|v| v as f32));
        assert_eq!(
            Tensor::from_bytes(&[1u8, 0, 0, 0, 2, 0, 0, 0], DType::U32, [2])?.to_vec::<u32>()?,
            [1, 2]
        );
        Ok(())
    }
}
