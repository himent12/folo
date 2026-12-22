//! Views (layout-only ops without copying) and `contiguous`.

use super::{grads, with_views, with_views_of};
use crate::backend::View;
use crate::shape::DimVec;
use crate::{Dim, Error, Layout, Result, Shape, ShapeSpec, Tensor};

macro_rules! view_fns {
    ($($($doc:literal)? $vis:vis fn $name:ident ($($args:tt)*) -> $ret:ty { $($body:tt)* })*) => {
        $($(#[doc = $doc])? $vis fn $name ($($args)*) -> $ret { $($body)* })*
    };
}

impl Tensor {
    view_fns! {
        pub(crate) fn copy_contiguous(&self) -> Result<Tensor> { let b = self.backend()?; Tensor::wrap(self.with_view(|v| b.copy_strided(v))?, self.shape().clone(), "contiguous") }
        "`self` if already contiguous, else a contiguous copy." pub fn contiguous(&self) -> Result<Tensor> { if self.is_contiguous() { return Ok(self.clone()); } Ok(self.copy_contiguous()?.maybe_track_none("contiguous", &[self], || |g: &Tensor| Ok(grads![Some(g.clone())]))) }
        "Swap two dimensions (a view)." pub fn transpose(&self, d0: impl Dim, d1: impl Dim) -> Result<Tensor> { let (a, b) = (d0.to_index(self.rank(), "transpose")?, d1.to_index(self.rank(), "transpose")?); if a == b { return Ok(self.clone()); } Ok(self.with_layout(self.layout().transpose(a, b)).maybe_track_none("transpose", &[self], || move |g| Ok(grads![Some(g.transpose(a, b)?)]))) }
        "Swap the last two dimensions (matrix transpose; batched for rank > 2)." pub fn t(&self) -> Result<Tensor> { if self.rank() < 2 { return Err(Error::invalid_shape("t", self.shape(), "needs rank >= 2")); } self.transpose(-2, -1) }
        "Remove dimension `dim` if it has size 1 (otherwise a no-op)." pub fn squeeze(&self, dim: impl Dim) -> Result<Tensor> { let d = dim.to_index(self.rank(), "squeeze")?; if self.dims()[d] != 1 { return Ok(self.clone()); } Ok(self.track_reshape("squeeze", self.with_layout(self.layout().squeeze(d)))) }
        "Insert a dimension of size 1 at `dim` (`0..=rank`; `-1` appends)." pub fn unsqueeze(&self, dim: impl Dim) -> Result<Tensor> { let d = dim.to_index(self.rank() + 1, "unsqueeze")?; Ok(self.track_reshape("unsqueeze", self.with_layout(self.layout().unsqueeze(d)))) }
        "All elements as one dimension." pub fn flatten_all(&self) -> Result<Tensor> { self.reshape([self.numel()]) }
        "Alias of [`Tensor::broadcast_to`] (PyTorch's `expand`)." pub fn expand(&self, shape: impl Into<Shape>) -> Result<Tensor> { self.broadcast_to(shape) }
    }

    fn track_reshape(&self, op: &'static str, out: Tensor) -> Tensor {
        out.maybe_track_none(op, &[self], || {
            let in_shape = self.shape().clone();
            move |g| Ok(grads![Some(g.reshape(&in_shape)?)])
        })
    }

    /// Same elements, new shape (one entry may be `-1`). View when layout allows, else copy.
    pub fn reshape(&self, spec: impl ShapeSpec) -> Result<Tensor> {
        let shape = spec.resolve(self.numel(), "reshape")?;
        if &shape == self.shape() {
            return Ok(self.clone());
        }
        let out = match self.layout().reshape(&shape) {
            Some(l) => self.with_layout(l),
            None => self.copy_contiguous()?.with_layout(Layout::contiguous(shape)),
        };
        Ok(self.track_reshape("reshape", out))
    }

    /// Reorder dimensions: output dim `i` is input dim `dims[i]` (a view).
    pub fn permute<D: Dim>(&self, dims: impl AsRef<[D]>) -> Result<Tensor> {
        let (dims, r) = (dims.as_ref(), self.rank());
        if dims.len() != r {
            return Err(Error::invalid_arg("permute", format!("{} dims given for rank {r}", dims.len())));
        }
        let perm: DimVec = dims.iter().map(|d| d.to_index(r, "permute")).collect::<Result<_>>()?;
        let mut seen: smallvec::SmallVec<[bool; 8]> = smallvec::smallvec![false; r];
        for &p in &perm {
            if std::mem::replace(&mut seen[p], true) {
                return Err(Error::invalid_arg("permute", format!("{perm:?} is not a permutation")));
            }
        }
        Ok(self.with_layout(self.layout().permute(&perm)).maybe_track_none("permute", &[self], || {
            let mut inv = DimVec::from_elem(0, r);
            for (i, &p) in perm.iter().enumerate() {
                inv[p] = i;
            }
            move |g| Ok(grads![Some(g.permute(&inv)?)])
        }))
    }

    /// `len` elements of dimension `dim` starting at `start` (a view).
    pub fn narrow(&self, dim: impl Dim, start: usize, len: usize) -> Result<Tensor> {
        let d = dim.to_index(self.rank(), "narrow")?;
        if start.checked_add(len).is_none_or(|e| e > self.dims()[d]) {
            return Err(Error::invalid_arg(
                "narrow",
                format!("range {start}..{} out of bounds for dimension {d} of {}", start + len, self.shape()),
            ));
        }
        self.slice_impl("narrow", d, start, len, 1)
    }

    /// Elements `start..end` with `step` along `dim` (a view; `end` clamped to dim size).
    pub fn slice(&self, dim: impl Dim, start: usize, end: usize, step: usize) -> Result<Tensor> {
        let d = dim.to_index(self.rank(), "slice")?;
        if step == 0 {
            return Err(Error::invalid_arg("slice", "step must be positive"));
        }
        let size = self.dims()[d];
        let end = end.min(size);
        let len = if start >= end { 0 } else { (end - start).div_ceil(step) };
        self.slice_impl("slice", d, start.min(size), len, step)
    }

    fn slice_impl(
        &self,
        op: &'static str,
        d: usize,
        start: usize,
        len: usize,
        step: usize,
    ) -> Result<Tensor> {
        if start == 0 && step == 1 && len == self.dims()[d] {
            return Ok(self.clone());
        }
        Ok(self.with_layout(self.layout().slice(d, start, len, step)).maybe_track_none(op, &[self], || {
            let in_shape = self.shape().clone();
            move |g| Ok(grads![Some(g.scatter_into_zeros(&in_shape, |l| l.slice(d, start, len, step))?)])
        }))
    }

    pub(crate) fn scatter_into_zeros(
        &self,
        shape: &Shape,
        view: impl Fn(&Layout) -> Layout,
    ) -> Result<Tensor> {
        let z = Tensor::zeros_with(shape, self.dtype(), self.device())?;
        let (dst, b) = (view(&Layout::contiguous(shape.clone())), self.backend()?);
        {
            let mut zs = z.cell().write();
            self.with_view(|v| b.copy_into(&mut zs, &dst, v))?;
        }
        Ok(z)
    }

    /// Merge dimensions `start..=end` into one.
    pub fn flatten(&self, start: impl Dim, end: impl Dim) -> Result<Tensor> {
        if self.rank() == 0 {
            return self.reshape([1usize]);
        }
        let (s, e) = (start.to_index(self.rank(), "flatten")?, end.to_index(self.rank(), "flatten")?);
        if s > e {
            return Err(Error::invalid_arg("flatten", format!("start dim {s} is after end dim {e}")));
        }
        let d = self.dims();
        let mut nd: DimVec = d[..s].iter().copied().collect();
        nd.push(d[s..=e].iter().product());
        nd.extend_from_slice(&d[e + 1..]);
        self.reshape(Shape::from(nd))
    }

    /// Broadcast to `shape` without copying.
    pub fn broadcast_to(&self, shape: impl Into<Shape>) -> Result<Tensor> {
        let shape = shape.into();
        if &shape == self.shape() {
            return Ok(self.clone());
        }
        let out = self.with_layout(self.layout().broadcast_to(&shape, "broadcast_to")?);
        Ok(out.maybe_track_none("broadcast_to", &[self], || {
            let in_shape = self.shape().clone();
            move |g| Ok(grads![Some(g.sum_to(&in_shape)?)])
        }))
    }

    fn pixel_shuffle_impl(&self, factor: usize, unshuffle: bool) -> Result<Tensor> {
        let (op, name) = if unshuffle {
            ("pixel_unshuffle", "downscale_factor")
        } else {
            ("pixel_shuffle", "upscale_factor")
        };
        if self.rank() != 4 {
            return Err(Error::invalid_shape(op, self.shape(), "expected NCHW (rank 4)"));
        }
        if factor == 0 {
            return Err(Error::invalid_arg(op, format!("{name} must be positive")));
        }
        if factor == 1 {
            return Ok(self.clone());
        }
        let [n, c, h, w] = [self.dims()[0], self.dims()[1], self.dims()[2], self.dims()[3]];
        let r2 =
            factor.checked_mul(factor).ok_or_else(|| Error::invalid_arg(op, format!("{name}^2 overflow")))?;
        if unshuffle {
            if !h.is_multiple_of(factor) || !w.is_multiple_of(factor) {
                return Err(Error::invalid_arg(
                    op,
                    format!("spatial size {h}x{w} must be divisible by {name} {factor}"),
                ));
            }
            let oc = c.checked_mul(r2).ok_or_else(|| Error::invalid_arg(op, "output channels overflow"))?;
            let (oh, ow) = (h / factor, w / factor);
            self.reshape([n, c, oh, factor, ow, factor])?
                .permute([0, 1, 3, 5, 2, 4])?
                .reshape([n, oc, oh, ow])
        } else {
            if !c.is_multiple_of(r2) {
                return Err(Error::invalid_arg(
                    op,
                    format!("channels {c} must be divisible by {name}^2 ({r2})"),
                ));
            }
            let oh = h.checked_mul(factor).ok_or_else(|| Error::invalid_arg(op, "output height overflow"))?;
            let ow = w.checked_mul(factor).ok_or_else(|| Error::invalid_arg(op, "output width overflow"))?;
            self.reshape([n, c / r2, factor, factor, h, w])?.permute([0, 1, 4, 2, 5, 3])?.reshape([
                n,
                c / r2,
                oh,
                ow,
            ])
        }
    }

    /// Rearrange elements in an NCHW tensor of shape `[N, C * r * r, H, W]` to `[N, C, H * r, W * r]`.
    pub fn pixel_shuffle(&self, upscale_factor: usize) -> Result<Tensor> {
        self.pixel_shuffle_impl(upscale_factor, false)
    }

    /// Rearrange elements in an NCHW tensor of shape `[N, C, H * r, W * r]` to `[N, C * r * r, H, W]`.
    pub fn pixel_unshuffle(&self, downscale_factor: usize) -> Result<Tensor> {
        self.pixel_shuffle_impl(downscale_factor, true)
    }

    /// Lossless `2×2` space-to-depth transform matching ONNX `SpaceToDepth(blocksize=2)`:
    /// maps NCHW `[B, C, H, W]` (with even `H, W`) to `[B, 4·C, H/2, W/2]` in block-major `[4, C]` order
    /// (`(0,0)` for all `C`, then `(0,1)`, then `(1,0)`, then `(1,1)`).
    pub fn space_to_depth_2x2(&self) -> Result<Tensor> {
        const OP: &str = "space_to_depth_2x2";
        if self.rank() != 4 {
            return Err(Error::invalid_shape(OP, self.shape(), "expected NCHW (rank 4)"));
        }
        let [b, c, h, w] = [self.dims()[0], self.dims()[1], self.dims()[2], self.dims()[3]];
        if !h.is_multiple_of(2) || !w.is_multiple_of(2) {
            return Err(Error::invalid_arg(OP, format!("spatial dims ({h}, {w}) must be even")));
        }
        let oc = c.checked_mul(4).ok_or_else(|| Error::invalid_arg(OP, "output channels overflow"))?;
        let (oh, ow) = (h / 2, w / 2);
        let out_shape = Shape::new(&[b, oc, oh, ow]);
        let backend = self.backend()?;
        let out = match self.with_view(|v| backend.space_to_depth_2x2(v)) {
            Ok(s) => Tensor::wrap(s, out_shape, OP)?,
            Err(Error::NotSupported { .. }) => crate::with_no_grad(|| {
                let tl = self.slice(2, 0, h, 2)?.slice(3, 0, w, 2)?;
                let tr = self.slice(2, 0, h, 2)?.slice(3, 1, w, 2)?;
                let bl = self.slice(2, 1, h, 2)?.slice(3, 0, w, 2)?;
                let br = self.slice(2, 1, h, 2)?.slice(3, 1, w, 2)?;
                Tensor::cat(&[&tl, &tr, &bl, &br], 1)
            })?,
            Err(e) => return Err(e),
        };
        Ok(out.maybe_track_none(OP, &[self], || {
            move |g: &Tensor| {
                let gx =
                    g.reshape([b, 2, 2, c, oh, ow])?.permute([0, 3, 4, 1, 5, 2])?.reshape([b, c, h, w])?;
                Ok(grads![Some(gx)])
            }
        }))
    }

    pub(crate) fn with_broadcast<R>(
        &self,
        other: &Tensor,
        op: &'static str,
        f: impl FnOnce(&Shape, View<'_>, View<'_>) -> Result<R>,
    ) -> Result<R> {
        if self.shape() == other.shape() {
            return with_views_of([self, other], |[a, b]| f(self.shape(), a, b));
        }
        let shape = self.shape().broadcast(other.shape(), op)?;
        let (la, lb) = (self.layout().broadcast_to(&shape, op)?, other.layout().broadcast_to(&shape, op)?);
        with_views([self, other], [&la, &lb], |[a, b]| f(&shape, a, b))
    }
}

#[cfg(test)]
mod tests {
    use crate::{Result, Tensor};

    #[test]
    fn views_and_broadcast() -> Result<()> {
        let x = Tensor::arange(0.0, 24.0, 1.0)?.reshape([2, 3, 4])?;
        assert_eq!(x.reshape([4, -1])?.dims(), &[4, 6]);
        let y = x.transpose(0, 2)?;
        assert!(y.dims() == [4, 3, 2] && !y.is_contiguous() && y.same_storage(&x));
        assert_eq!(y.to_vec::<f32>()?[..4], [0.0, 12.0, 4.0, 16.0]);
        let z = y.reshape([-1])?;
        assert!(z.is_contiguous() && !z.same_storage(&x));
        let p = x.permute([2, 0, 1])?;
        assert_eq!((p.dims(), &p.to_vec::<f32>()?[..3]), (&[4, 2, 3][..], &[0.0, 4.0, 8.0][..]));
        assert!(x.permute([0, 0, 1]).is_err());

        let x = Tensor::arange(0.0, 12.0, 1.0)?.reshape([3, 4])?;
        assert_eq!(x.narrow(1, 1, 2)?.to_vec2::<f32>()?, [[1., 2.], [5., 6.], [9., 10.]]);
        assert!(x.narrow(1, 3, 2).is_err());
        assert_eq!(x.slice(1, 0, 4, 2)?.to_vec::<f32>()?, [0., 2., 4., 6., 8., 10.]);
        assert_eq!(x.slice(0, 1, 100, 1)?.dims(), &[2, 4]);
        let u = x.unsqueeze(0)?.unsqueeze(-1)?;
        assert_eq!((u.dims(), u.squeeze(0)?.squeeze(-1)?.dims()), (&[1, 3, 4, 1][..], &[3, 4][..]));
        assert_eq!((x.squeeze(0)?.dims(), x.flatten(0, 1)?.dims()), (&[3, 4][..], &[12][..]));
        let b = Tensor::from_slice(&[1.0f32, 2.0, 3.0], [3, 1])?.broadcast_to([2, 3, 2])?;
        assert_eq!(b.to_vec::<f32>()?, [1., 1., 2., 2., 3., 3., 1., 1., 2., 2., 3., 3.]);
        assert!(
            Tensor::from_slice(&[1.0f32, 2.0], [2])?.broadcast_to([3]).is_err()
                && b.contiguous()?.is_contiguous()
        );
        Ok(())
    }
}
