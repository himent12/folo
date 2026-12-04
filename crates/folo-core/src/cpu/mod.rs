//! The built-in CPU backend: unpacks [`View`] operands and delegates to the CPU kernel submodules.

use std::borrow::Cow;

use rayon::prelude::*;

use crate::backend::{Backend, BinaryOp, Conv2dParams, Pool2dParams, ReduceOp, UnaryOp, View};
use crate::{CpuStorage, DType, Device, Element, Error, Layout, Result, Shape, Storage, with_cpu_storage};

mod cast;
mod conv;
pub(crate) mod elementwise;
pub mod gemm;
mod index;
mod norm;
mod pool;
mod pool_alloc;
pub mod q8;
pub(crate) mod reduce;
#[cfg(test)]
mod sites_tests;
mod softmax;
#[cfg(test)]
mod winograd_tests;

pub use elementwise::{SILU_MAX_REL_ERR, fast_exp, silu, silu_backward};
pub(crate) use pool_alloc::{alloc_filled, alloc_uninit, alloc_zeroed, recycle};
pub use pool_alloc::{buffer_cache_bytes, clear_buffer_cache, poison_uninit, set_buffer_cache_limit};

/// Run an optional SIMD fast path (`x86_64` or `wasm32 +simd128`) and return elements processed (`0` otherwise).
macro_rules! simd_done {
    (x86: $xc:expr => $xb:expr, wasm: $wc:expr => $wb:expr $(,)?) => {{
        #[cfg(target_arch = "x86_64")]
        {
            if $xc { $xb } else { 0usize }
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            if $wc { $wb } else { 0usize }
        }
        #[cfg(not(any(target_arch = "x86_64", all(target_arch = "wasm32", target_feature = "simd128"))))]
        {
            0usize
        }
    }};
}
pub(crate) use simd_done;

/// Element count above which kernels go parallel.
pub(crate) const PAR_MIN: usize = 1 << 15;
/// Elements per parallel task for streaming kernels.
pub(crate) const CHUNK: usize = 1 << 13;

/// A buffer of `n` floats from the CPU buffer cache (see [`set_buffer_cache_limit`]), with unspecified contents.
pub fn take_buffer(n: usize) -> Vec<f32> {
    alloc_uninit(n)
}

/// Run `f` on a worker of folo-core's dedicated CPU rayon pool, preserving the calling thread's grad mode and
/// autocast state. Runs inline when already on a rayon worker or when the pool has one thread.
pub fn in_pool<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    if rayon::current_thread_index().is_some() {
        return f();
    }
    let Some(pool) = cpu_pool() else { return f() };
    let (grad, cast) = (crate::is_grad_enabled(), crate::autocast_dtype());
    pool.install(move || {
        let _g = crate::autograd::grad_mode(grad);
        let _c = crate::autocast::autocast_as(cast);
        f()
    })
}

fn cpu_pool() -> Option<&'static rayon::ThreadPool> {
    static POOL: std::sync::OnceLock<Option<rayon::ThreadPool>> = std::sync::OnceLock::new();
    POOL.get_or_init(|| {
        let n = rayon::current_num_threads();
        (n > 1)
            .then(|| {
                rayon::ThreadPoolBuilder::new()
                    .num_threads(n)
                    .thread_name(|i| format!("folo-cpu-{i}"))
                    .build()
                    .ok()
            })
            .flatten()
    })
    .as_ref()
}

/// `f(i, piece)` for every `chunk`-long piece `i` of `out` in parallel (monomorphized once per `T`).
pub(crate) fn par_chunks<T: Send>(out: &mut [T], chunk: usize, f: &(dyn Fn(usize, &mut [T]) + Sync)) {
    out.par_chunks_mut(chunk).enumerate().for_each(|(i, piece)| f(i, piece));
}

/// `f(t)` for every `t < n` in parallel (monomorphized once).
pub(crate) fn par_for(n: usize, f: &(dyn Fn(usize) + Sync)) {
    (0..n).into_par_iter().for_each(f);
}

/// The CPU backend. Stateless; obtain it through [`crate::backend::backend`]`(Device::Cpu)`.
#[derive(Debug, Default, Clone, Copy)]
pub struct CpuBackend;

#[inline]
fn cpu<'a>(v: &View<'a>, op: &'static str) -> Result<&'a CpuStorage> {
    v.storage.as_cpu(op)
}

#[inline]
fn f32s<'a>(v: &View<'a>, op: &'static str) -> Result<&'a [f32]> {
    cpu(v, op)?.as_f32(op)
}

#[inline]
fn f32_storage(v: Vec<f32>) -> Storage {
    Storage::Cpu(CpuStorage::F32(v))
}

#[inline]
fn nchw(shape: &Shape) -> (usize, usize, usize, usize) {
    let d = shape.dims();
    (d[0], d[1], d[2], d[3])
}

#[inline]
fn planes(shape: &Shape) -> (usize, usize, usize) {
    let (n, c, h, w) = nchw(shape);
    (n * c, h, w)
}

#[inline]
fn pool_hw(p: &Pool2dParams, pl: (usize, usize, usize), op: &str) -> [usize; 2] {
    p.output_hw(pl.1, pl.2).unwrap_or_else(|| panic!("{op}: output size validated by caller"))
}

/// A contiguous `f32` slice borrowing existing storage or owning a pooled buffer recycled on drop.
pub(crate) enum PooledSlice<'a> {
    Borrowed(&'a [f32]),
    Owned(Vec<f32>),
}

impl std::ops::Deref for PooledSlice<'_> {
    type Target = [f32];
    #[inline]
    fn deref(&self) -> &[f32] {
        match self {
            PooledSlice::Borrowed(s) => s,
            PooledSlice::Owned(v) => v,
        }
    }
}

impl Drop for PooledSlice<'_> {
    fn drop(&mut self) {
        if let PooledSlice::Owned(v) = self {
            recycle(std::mem::take(v));
        }
    }
}

/// The elements of an `F32` view as a contiguous slice (borrowed when contiguous; pooled & recycled when strided).
pub(crate) fn contiguous_f32<'a>(v: &View<'a>, op: &'static str) -> Result<PooledSlice<'a>> {
    let data = f32s(v, op)?;
    if v.layout.numel() == 0 {
        return Ok(PooledSlice::Borrowed(&[]));
    }
    Ok(match v.layout.contiguous_range() {
        Some(r) => PooledSlice::Borrowed(&data[r]),
        None => PooledSlice::Owned(elementwise::copy_strided_f32(data, v.layout)),
    })
}

fn opt_contig<'a>(v: Option<View<'a>>, op: &'static str) -> Result<Option<PooledSlice<'a>>> {
    v.map(|v| contiguous_f32(&v, op)).transpose()
}

/// The elements of a view of any dtype as a contiguous slice (borrowed when already contiguous).
pub(crate) fn contiguous<'a, T: Copy + Send + Sync + Default>(
    data: &'a [T],
    layout: &Layout,
) -> Cow<'a, [T]> {
    if layout.numel() == 0 {
        return Cow::Borrowed(&[]);
    }
    match layout.contiguous_range() {
        Some(r) => Cow::Borrowed(&data[r]),
        None => Cow::Owned(elementwise::copy_strided(data, layout)),
    }
}

fn conv_part<'a>(v: &View<'a>) -> Result<Option<conv::ConvPart<'a>>> {
    let data = f32s(v, "conv2d")?;
    let (l, s, (n, c, h, w)) = (v.layout, v.layout.strides(), nchw(v.shape()));
    let ok = (w <= 1 || s[3] == 1) && (h <= 1 || s[2] == w) && (c <= 1 || s[1] == h * w);
    Ok((ok && n * c * h * w > 0).then(|| conv::ConvPart {
        data,
        offset: l.offset(),
        img_stride: if n <= 1 { c * h * w } else { s[0] },
        c,
    }))
}

fn indices(v: &View<'_>, op: &'static str, size: usize) -> Result<Vec<usize>> {
    match cpu(v, op)? {
        CpuStorage::I64(d) => index::to_usize_i64(op, &contiguous(d, v.layout), size),
        CpuStorage::U32(d) => index::to_usize_u32(op, &contiguous(d, v.layout), size),
        s => Err(Error::DTypeMismatch { op, expected: DType::I64, got: s.dtype() }),
    }
}

fn check_norm_views(
    op: &'static str,
    x: &View<'_>,
    grad: Option<&View<'_>>,
    params: [Option<&View<'_>>; 2],
    stats: [Option<&View<'_>>; 2],
) -> Result<(usize, usize)> {
    let check_fits = |v: &View<'_>| -> Result<()> {
        if !v.layout.fits(f32s(v, op)?.len()) {
            return Err(Error::invalid_shape(op, v.shape(), "layout reaches outside its storage"));
        }
        Ok(())
    };
    check_fits(x)?;
    let Some(&d) = x.shape().dims().last() else {
        return Err(Error::invalid_shape(op, x.shape(), "needs rank >= 1"));
    };
    if d == 0 {
        return Err(Error::invalid_shape(op, x.shape(), "last dimension must be non-zero"));
    }
    let outer = x.layout.numel() / d;
    if let Some(g) = grad {
        check_fits(g)?;
        if g.shape() != x.shape() {
            return Err(Error::ShapeMismatch { op, lhs: x.shape().clone(), rhs: g.shape().clone() });
        }
    }
    for param in params.into_iter().flatten() {
        check_fits(param)?;
        if param.shape().dims() != [d] {
            return Err(Error::ShapeMismatch { op, lhs: Shape::new(&[d]), rhs: param.shape().clone() });
        }
    }
    for stat in stats.into_iter().flatten() {
        check_fits(stat)?;
        if stat.layout.numel() != outer {
            return Err(Error::ShapeMismatch { op, lhs: Shape::new(&[outer]), rhs: stat.shape().clone() });
        }
    }
    Ok((outer, d))
}

fn check_eps(op: &'static str, eps: f32) -> Result<()> {
    if !eps.is_finite() || eps < 0.0 {
        return Err(Error::invalid_arg(op, format!("eps must be finite and >= 0 (got {eps})")));
    }
    Ok(())
}

fn batch_offsets(layout: &Layout) -> smallvec::SmallVec<[usize; 8]> {
    let (dims, strides) = (&layout.dims()[..layout.rank() - 2], &layout.strides()[..layout.rank() - 2]);
    let count: usize = dims.iter().product();
    let mut out = smallvec::SmallVec::with_capacity(count);
    let mut idx = crate::shape::DimVec::from_elem(0, dims.len());
    for _ in 0..count {
        out.push(layout.offset() + idx.iter().zip(strides).map(|(i, s)| i * s).sum::<usize>());
        for d in (0..dims.len()).rev() {
            idx[d] += 1;
            if idx[d] < dims[d] {
                break;
            }
            idx[d] = 0;
        }
    }
    out
}

/// Fast-path concatenation of contiguous CPU views along `dim` into contiguous `dst`.
pub(crate) fn cat_contiguous(dst: &mut Storage, views: &[View<'_>], dim: usize) -> bool {
    let (Ok(dst_cpu), Some(first)) = (dst.as_cpu_mut("cat"), views.first()) else { return false };
    let dims = first.shape().dims();
    if dim >= dims.len() {
        return false;
    }
    let (outer, inner): (usize, usize) = (dims[..dim].iter().product(), dims[dim + 1..].iter().product());
    let mut piece_lens: smallvec::SmallVec<[usize; 8]> = smallvec::SmallVec::with_capacity(views.len());
    for v in views {
        let Some(len) = v.shape().dims()[dim].checked_mul(inner) else { return false };
        piece_lens.push(len);
    }
    macro_rules! go {
        ($($var:ident),*) => {
            match dst_cpu {
                $(CpuStorage::$var(d) => {
                    let mut srcs: smallvec::SmallVec<[&[_]; 8]> = smallvec::SmallVec::with_capacity(views.len());
                    for v in views {
                        let Ok(CpuStorage::$var(s)) = v.storage.as_cpu("cat") else { return false };
                        if !v.layout.fits(s.len()) { return false; }
                        if v.layout.numel() == 0 {
                            srcs.push(&[]);
                        } else if let Some(r) = v.layout.contiguous_range() {
                            srcs.push(&s[r]);
                        } else {
                            return false;
                        }
                    }
                    elementwise::cat_contiguous_slices(d, &srcs, &piece_lens, outer);
                    true
                })*
            }
        };
    }
    go!(F32, F16, U8, U32, I64)
}

fn conv_geom(x: &Shape, w: &Shape, g: &Shape, p: &Conv2dParams) -> conv::ConvGeom {
    let ((n, c, h, wi), (o, _, kh, kw), (_, _, oh, ow)) = (nchw(x), nchw(w), nchw(g));
    conv::ConvGeom { n, c, h, w: wi, o, kh, kw, oh, ow, p: *p }
}

#[allow(clippy::too_many_arguments)]
fn conv2d_act_at_impl(
    op: &'static str,
    x: View<'_>,
    w: View<'_>,
    bias: Option<View<'_>>,
    p: &Conv2dParams,
    act: Option<UnaryOp>,
    at: View<'_>,
    allow_wino4: bool,
) -> Result<Storage> {
    let ((n, _, h, wi), (_, _, kh, kw)) = (nchw(x.shape()), nchw(w.shape()));
    let [oh, ow] = p.output_hw(h, wi, kh, kw).expect("conv2d_act_at: output size validated by caller");
    let at = indices(&at, op, n * oh * ow)?;
    conv_forward(&[x], w, bias, p, act, true, Some(&at), allow_wino4)
}

fn index_acc(
    op: &'static str,
    x: View<'_>,
    dim: usize,
    idx: View<'_>,
    src: View<'_>,
    f: impl FnOnce(&[f32], (usize, usize, usize), &[usize], &[f32]) -> Vec<f32>,
) -> Result<Storage> {
    let s3 = reduce::split3(x.shape().dims(), dim);
    let ix = indices(&idx, op, s3.1)?;
    Ok(f32_storage(f(&contiguous_f32(&x, op)?, s3, &ix, &contiguous_f32(&src, op)?)))
}

fn index_bwd(
    op: &'static str,
    grad: View<'_>,
    dim: usize,
    idx: View<'_>,
    input_shape: &Shape,
    f: impl FnOnce(&mut [f32], (usize, usize, usize), &[usize], &[f32]),
) -> Result<Storage> {
    let s3 = reduce::split3(input_shape.dims(), dim);
    let (ix, gd) = (indices(&idx, op, s3.1)?, contiguous_f32(&grad, op)?);
    let mut out = alloc_zeroed(input_shape.numel());
    f(&mut out, s3, &ix, &gd);
    Ok(f32_storage(out))
}

impl Backend for CpuBackend {
    fn name(&self) -> &'static str {
        "cpu"
    }

    fn full(&self, _device: Device, dtype: DType, len: usize, value: f64) -> Result<Storage> {
        Ok(if dtype == DType::F32 {
            f32_storage(alloc_filled(len, value as f32))
        } else {
            Storage::Cpu(CpuStorage::full(dtype, len, value))
        })
    }

    fn upload(&self, _device: Device, data: &CpuStorage) -> Result<Storage> {
        Ok(Storage::Cpu(data.clone()))
    }

    fn download(&self, src: View<'_>) -> Result<CpuStorage> {
        let s = cpu(&src, "download")?;
        if let CpuStorage::F32(v) = s {
            return Ok(CpuStorage::F32(elementwise::copy_strided_f32_into(
                v,
                src.layout,
                alloc_uninit(src.layout.numel()),
            )));
        }
        Ok(with_cpu_storage!(s, v => Element::into_storage(elementwise::copy_strided(v, src.layout))))
    }

    fn copy_strided(&self, src: View<'_>) -> Result<Storage> {
        Ok(Storage::Cpu(self.download(src)?))
    }

    fn copy_into(&self, dst: &mut Storage, dst_layout: &Layout, src: View<'_>) -> Result<()> {
        let (s, d) = (cpu(&src, "copy_into")?, dst.as_cpu_mut("copy_into")?);
        if dst_layout.shape() != src.shape() {
            return Err(Error::ShapeMismatch {
                op: "copy_into",
                lhs: dst_layout.shape().clone(),
                rhs: src.shape().clone(),
            });
        }
        if !dst_layout.fits(d.len()) || !src.layout.fits(s.len()) {
            return Err(Error::invalid_shape(
                "copy_into",
                dst_layout.shape(),
                "layout reaches outside its storage",
            ));
        }
        if !dst_layout.is_non_overlapping() {
            return Err(Error::invalid_shape(
                "copy_into",
                dst_layout.shape(),
                "destination layout overlaps itself",
            ));
        }
        if let (CpuStorage::F32(d), CpuStorage::F32(s)) = (&mut *d, s)
            && dst_layout.numel() > 0
            && let Some(rd) = dst_layout.contiguous_range()
        {
            elementwise::copy_strided_f32_into_slice(s, src.layout, &mut d[rd]);
            return Ok(());
        }
        macro_rules! go {
            ($($v:ident),*) => {
                match (d, s) {
                    $((CpuStorage::$v(d), CpuStorage::$v(s)) => elementwise::copy_into(d, dst_layout, s, src.layout),)*
                    (d, s) => return Err(Error::DTypeMismatch { op: "copy_into", expected: d.dtype(), got: s.dtype() }),
                }
            };
        }
        go!(F32, F16, U8, U32, I64);
        Ok(())
    }

    fn cast(&self, src: View<'_>, dtype: DType) -> Result<Storage> {
        let s = cpu(&src, "cast")?;
        if s.dtype() == dtype {
            self.copy_strided(src)
        } else {
            Ok(Storage::Cpu(cast::cast(s, src.layout, dtype)))
        }
    }

    fn unary(&self, op: UnaryOp, x: View<'_>) -> Result<Storage> {
        Ok(f32_storage(elementwise::unary(op, f32s(&x, op.name())?, x.layout)))
    }

    fn unary_backward(&self, op: UnaryOp, x: View<'_>, grad: View<'_>) -> Result<Storage> {
        let (xd, gd) = (f32s(&x, op.name())?, f32s(&grad, op.name())?);
        Ok(f32_storage(elementwise::unary_backward(op, xd, x.layout, gd, grad.layout)))
    }

    fn binary(&self, op: BinaryOp, a: View<'_>, b: View<'_>) -> Result<Storage> {
        let (ad, bd) = (f32s(&a, op.name())?, f32s(&b, op.name())?);
        Ok(f32_storage(elementwise::binary(op, ad, a.layout, bd, b.layout)))
    }

    fn where_cond(&self, cond: View<'_>, a: View<'_>, b: View<'_>) -> Result<Storage> {
        let (av, bv) = (f32s(&a, "where_cond")?, f32s(&b, "where_cond")?);
        let out = match cpu(&cond, "where_cond")? {
            CpuStorage::F32(c) => elementwise::where3_f32(c, cond.layout, av, a.layout, bv, b.layout),
            CpuStorage::U8(c) => elementwise::where3_u8(c, cond.layout, av, a.layout, bv, b.layout),
            s => return Err(Error::UnsupportedDType { op: "where_cond", dtype: s.dtype() }),
        };
        Ok(f32_storage(out))
    }

    fn reduce(&self, op: ReduceOp, x: View<'_>, dim: usize) -> Result<Storage> {
        let (d, s3) = (contiguous_f32(&x, "reduce")?, reduce::split3(x.shape().dims(), dim));
        Ok(match op {
            ReduceOp::ArgMax | ReduceOp::ArgMin => {
                Storage::Cpu(CpuStorage::I64(reduce::reduce_arg(op == ReduceOp::ArgMax, &d, s3)))
            }
            _ => f32_storage(reduce::reduce_f32(op, &d, s3)),
        })
    }

    fn reduce_var(&self, x: View<'_>, dim: usize, unbiased: bool) -> Result<Storage> {
        let (d, s3) = (contiguous_f32(&x, "reduce_var")?, reduce::split3(x.shape().dims(), dim));
        Ok(f32_storage(reduce::reduce_var_f32(&d, s3, unbiased)))
    }

    fn softmax(&self, x: View<'_>, dim: usize, log: bool) -> Result<Storage> {
        let (d, s3) = (contiguous_f32(&x, "softmax")?, reduce::split3(x.shape().dims(), dim));
        Ok(f32_storage(softmax::softmax(&d, s3, log)))
    }

    fn softmax_backward(&self, y: View<'_>, grad: View<'_>, dim: usize, log: bool) -> Result<Storage> {
        let (yd, gd) = (contiguous_f32(&y, "softmax_backward")?, contiguous_f32(&grad, "softmax_backward")?);
        Ok(f32_storage(softmax::softmax_backward(&yd, &gd, reduce::split3(y.shape().dims(), dim), log)))
    }

    fn layer_norm(
        &self,
        x: View<'_>,
        weight: Option<View<'_>>,
        bias: Option<View<'_>>,
        eps: f32,
    ) -> Result<(Storage, Storage, Storage)> {
        let op = "layer_norm";
        let (outer, d) = check_norm_views(op, &x, None, [weight.as_ref(), bias.as_ref()], [None, None])?;
        check_eps(op, eps)?;
        let (xd, wd, bd) = (contiguous_f32(&x, op)?, opt_contig(weight, op)?, opt_contig(bias, op)?);
        let (y, m, r) = norm::layer_norm(&xd, wd.as_deref(), bd.as_deref(), outer, d, eps);
        Ok((f32_storage(y), f32_storage(m), f32_storage(r)))
    }

    fn layer_norm_backward(
        &self,
        x: View<'_>,
        grad: View<'_>,
        weight: Option<View<'_>>,
        mean: View<'_>,
        rstd: View<'_>,
        need_weight: bool,
        need_bias: bool,
    ) -> Result<(Storage, Option<Storage>, Option<Storage>)> {
        let op = "layer_norm_backward";
        let (outer, d) =
            check_norm_views(op, &x, Some(&grad), [weight.as_ref(), None], [Some(&mean), Some(&rstd)])?;
        let (xd, gd, md, rd) = (
            contiguous_f32(&x, op)?,
            contiguous_f32(&grad, op)?,
            contiguous_f32(&mean, op)?,
            contiguous_f32(&rstd, op)?,
        );
        let wd = opt_contig(weight, op)?;
        let (dx, dw, db) =
            norm::layer_norm_backward(&xd, &gd, wd.as_deref(), &md, &rd, outer, d, need_weight, need_bias);
        Ok((f32_storage(dx), dw.map(f32_storage), db.map(f32_storage)))
    }

    fn rms_norm(&self, x: View<'_>, weight: Option<View<'_>>, eps: f32) -> Result<(Storage, Storage)> {
        let op = "rms_norm";
        let (outer, d) = check_norm_views(op, &x, None, [weight.as_ref(), None], [None, None])?;
        check_eps(op, eps)?;
        let (xd, wd) = (contiguous_f32(&x, op)?, opt_contig(weight, op)?);
        let (y, r) = norm::rms_norm(&xd, wd.as_deref(), outer, d, eps);
        Ok((f32_storage(y), f32_storage(r)))
    }

    fn rms_norm_backward(
        &self,
        x: View<'_>,
        grad: View<'_>,
        weight: Option<View<'_>>,
        rstd: View<'_>,
        need_weight: bool,
    ) -> Result<(Storage, Option<Storage>)> {
        let op = "rms_norm_backward";
        let (outer, d) = check_norm_views(op, &x, Some(&grad), [weight.as_ref(), None], [None, Some(&rstd)])?;
        let (xd, gd, rd) = (contiguous_f32(&x, op)?, contiguous_f32(&grad, op)?, contiguous_f32(&rstd, op)?);
        let wd = opt_contig(weight, op)?;
        let (dx, dw) = norm::rms_norm_backward(&xd, &gd, wd.as_deref(), &rd, outer, d, need_weight);
        Ok((f32_storage(dx), dw.map(f32_storage)))
    }

    fn matmul(&self, a: View<'_>, b: View<'_>) -> Result<Storage> {
        let ((ad, bd), (la, lb)) = ((f32s(&a, "matmul")?, f32s(&b, "matmul")?), (a.layout, b.layout));
        let r = la.rank();
        let (m, k, n) = (la.dims()[r - 2], la.dims()[r - 1], lb.dims()[r - 1]);
        let batch: usize = la.dims()[..r - 2].iter().product();
        if batch * m * n == 0 || k == 0 {
            return Ok(f32_storage(alloc_zeroed(batch * m * n)));
        }
        let mut out = alloc_uninit(batch * m * n);
        let ((rsa, csa), (rsb, csb)) =
            ((la.strides()[r - 2], la.strides()[r - 1]), (lb.strides()[r - 2], lb.strides()[r - 1]));
        if batch > 1
            && lb.strides()[..r - 2].iter().all(|&s| s == 0)
            && let Some(fl) = la.reshape(&Shape::new(&[batch * m, k]))
        {
            let lhs = gemm::Strided::lhs(ad, fl.offset(), fl.strides()[0], fl.strides()[1]);
            let rhs = gemm::Strided::rhs(bd, lb.offset(), rsb, csb);
            gemm::gemm(batch * m, n, k, &lhs, &rhs, &mut out, n, false, true);
        } else if batch == 1 {
            let lhs = gemm::Strided::lhs(ad, la.offset(), rsa, csa);
            let rhs = gemm::Strided::rhs(bd, lb.offset(), rsb, csb);
            gemm::gemm_ex(m, n, k, &lhs, &rhs, &mut out, n, false, rayon::current_num_threads(), None);
        } else {
            let (oa, ob) = (batch_offsets(la), batch_offsets(lb));
            let share = rayon::current_num_threads().div_ceil(batch).max(1);
            par_chunks(&mut out, m * n, &|i, c| {
                let lhs = gemm::Strided::lhs(ad, oa[i], rsa, csa);
                let rhs = gemm::Strided::rhs(bd, ob[i], rsb, csb);
                gemm::gemm_ex(m, n, k, &lhs, &rhs, c, n, false, share, None);
            });
        }
        Ok(f32_storage(out))
    }

    fn conv2d(&self, x: View<'_>, w: View<'_>, bias: Option<View<'_>>, p: &Conv2dParams) -> Result<Storage> {
        conv_forward(&[x], w, bias, p, None, false, None, false)
    }

    fn conv2d_act(
        &self,
        x: View<'_>,
        w: View<'_>,
        bias: Option<View<'_>>,
        p: &Conv2dParams,
        act: Option<UnaryOp>,
    ) -> Result<Storage> {
        conv_forward(&[x], w, bias, p, act, true, None, true)
    }

    fn conv2d_act_at(
        &self,
        x: View<'_>,
        w: View<'_>,
        bias: Option<View<'_>>,
        p: &Conv2dParams,
        act: Option<UnaryOp>,
        at: View<'_>,
    ) -> Result<Storage> {
        conv2d_act_at_impl("conv2d_act_at", x, w, bias, p, act, at, false)
    }

    fn conv2d_act_at_tiles(
        &self,
        x: View<'_>,
        w: View<'_>,
        bias: Option<View<'_>>,
        p: &Conv2dParams,
        act: Option<UnaryOp>,
        at: View<'_>,
    ) -> Result<Storage> {
        conv2d_act_at_impl("conv2d_act_at_tiles", x, w, bias, p, act, at, true)
    }

    fn conv2d_act_cat(
        &self,
        xs: &[View<'_>],
        w: View<'_>,
        bias: Option<View<'_>>,
        p: &Conv2dParams,
        act: Option<UnaryOp>,
    ) -> Result<Storage> {
        conv_forward(xs, w, bias, p, act, true, None, true)
    }

    fn conv2d_backward_input(
        &self,
        grad: View<'_>,
        w: View<'_>,
        input_shape: &Shape,
        p: &Conv2dParams,
    ) -> Result<Storage> {
        let (gd, wd) = (contiguous_f32(&grad, "conv2d_backward")?, contiguous_f32(&w, "conv2d_backward")?);
        let g = conv_geom(input_shape, w.shape(), grad.shape(), p);
        let uninit = conv::backward_input_overwrites(&g) && !gd.is_empty();
        let mut gx =
            if uninit { alloc_uninit(input_shape.numel()) } else { alloc_zeroed(input_shape.numel()) };
        if !gx.is_empty() && !gd.is_empty() {
            conv::conv2d_backward_input(&gd, &wd, &mut gx, &g);
        }
        Ok(f32_storage(gx))
    }

    fn conv2d_backward_weight(
        &self,
        x: View<'_>,
        grad: View<'_>,
        weight_shape: &Shape,
        p: &Conv2dParams,
    ) -> Result<Storage> {
        let (xd, gd) = (contiguous_f32(&x, "conv2d_backward")?, contiguous_f32(&grad, "conv2d_backward")?);
        let (g, nonempty) =
            (conv_geom(x.shape(), weight_shape, grad.shape(), p), !gd.is_empty() && !xd.is_empty());
        let mut gw =
            if nonempty { alloc_uninit(weight_shape.numel()) } else { alloc_zeroed(weight_shape.numel()) };
        if !gw.is_empty() && nonempty {
            conv::conv2d_backward_weight(&xd, &gd, &mut gw, &g);
        }
        Ok(f32_storage(gw))
    }

    fn max_pool2d(&self, x: View<'_>, p: &Pool2dParams) -> Result<(Storage, Storage)> {
        let (xd, pl) = (contiguous_f32(&x, "max_pool2d")?, planes(x.shape()));
        let (v, i) = pool::max_pool2d(&xd, pl, p, pool_hw(p, pl, "max_pool2d"));
        Ok((f32_storage(v), Storage::Cpu(CpuStorage::I64(i))))
    }

    fn max_pool2d_values(&self, x: View<'_>, p: &Pool2dParams) -> Result<Storage> {
        let (xd, pl) = (contiguous_f32(&x, "max_pool2d")?, planes(x.shape()));
        Ok(f32_storage(pool::max_pool2d_values(&xd, pl, p, pool_hw(p, pl, "max_pool2d"))))
    }

    fn max_pool2d_backward(
        &self,
        grad: View<'_>,
        indices: View<'_>,
        input_shape: &Shape,
        _p: &Pool2dParams,
    ) -> Result<Storage> {
        let op = "max_pool2d_backward";
        let gd = contiguous_f32(&grad, op)?;
        let CpuStorage::I64(v) = cpu(&indices, op)? else {
            return Err(Error::DTypeMismatch { op, expected: DType::I64, got: cpu(&indices, op)?.dtype() });
        };
        let (_, _, oh, ow) = nchw(grad.shape());
        Ok(f32_storage(pool::max_pool2d_backward(
            &gd,
            &contiguous(v, indices.layout),
            planes(input_shape),
            oh * ow,
        )))
    }

    fn avg_pool2d(&self, x: View<'_>, p: &Pool2dParams) -> Result<Storage> {
        let (xd, pl) = (contiguous_f32(&x, "avg_pool2d")?, planes(x.shape()));
        Ok(f32_storage(pool::avg_pool2d(&xd, pl, p, pool_hw(p, pl, "avg_pool2d"))))
    }

    fn avg_pool2d_backward(&self, grad: View<'_>, input_shape: &Shape, p: &Pool2dParams) -> Result<Storage> {
        let (gd, (_, _, oh, ow)) = (contiguous_f32(&grad, "avg_pool2d_backward")?, nchw(grad.shape()));
        Ok(f32_storage(pool::avg_pool2d_backward(&gd, planes(input_shape), p, [oh, ow])))
    }

    fn adaptive_avg_pool2d(&self, x: View<'_>, out_hw: [usize; 2]) -> Result<Storage> {
        let xd = contiguous_f32(&x, "adaptive_avg_pool2d")?;
        Ok(f32_storage(pool::adaptive_avg_pool2d(&xd, planes(x.shape()), out_hw)))
    }

    fn adaptive_avg_pool2d_backward(&self, grad: View<'_>, input_shape: &Shape) -> Result<Storage> {
        let (gd, (_, _, oh, ow)) =
            (contiguous_f32(&grad, "adaptive_avg_pool2d_backward")?, nchw(grad.shape()));
        Ok(f32_storage(pool::adaptive_avg_pool2d_backward(&gd, planes(input_shape), [oh, ow])))
    }

    fn upsample_nearest2d(&self, x: View<'_>, scale: [usize; 2]) -> Result<Storage> {
        let xd = contiguous_f32(&x, "upsample_nearest2d")?;
        Ok(f32_storage(pool::upsample_nearest2d(&xd, planes(x.shape()), scale)))
    }

    fn upsample_nearest2d_backward(&self, grad: View<'_>, scale: [usize; 2]) -> Result<Storage> {
        let (gd, (np, oh, ow)) =
            (contiguous_f32(&grad, "upsample_nearest2d_backward")?, planes(grad.shape()));
        Ok(f32_storage(pool::upsample_nearest2d_backward(&gd, (np, oh / scale[0], ow / scale[1]), scale)))
    }

    fn index_select(&self, x: View<'_>, dim: usize, idx: View<'_>) -> Result<Storage> {
        let s3 = reduce::split3(x.shape().dims(), dim);
        let (ix, s) = (indices(&idx, "index_select", s3.1)?, cpu(&x, "index_select")?);
        if matches!(s, CpuStorage::F32(_)) {
            return Ok(f32_storage(index::index_select_f32(&contiguous_f32(&x, "index_select")?, s3, &ix)));
        }
        Ok(Storage::Cpu(
            with_cpu_storage!(s, v => Element::into_storage(index::index_select(&contiguous(v, x.layout), s3, &ix))),
        ))
    }

    fn index_add(&self, x: View<'_>, dim: usize, idx: View<'_>, src: View<'_>) -> Result<Storage> {
        index_acc("index_add", x, dim, idx, src, index::index_add)
    }

    fn gather(&self, x: View<'_>, dim: usize, idx: View<'_>) -> Result<Storage> {
        let (s3, di) = (reduce::split3(x.shape().dims(), dim), idx.shape().dims()[dim]);
        let (ix, s) = (indices(&idx, "gather", s3.1)?, cpu(&x, "gather")?);
        if matches!(s, CpuStorage::F32(_)) {
            return Ok(f32_storage(index::gather_f32(&contiguous_f32(&x, "gather")?, s3, &ix, di)));
        }
        Ok(Storage::Cpu(
            with_cpu_storage!(s, v => Element::into_storage(index::gather(&contiguous(v, x.layout), s3, &ix, di))),
        ))
    }

    fn scatter_add(&self, x: View<'_>, dim: usize, idx: View<'_>, src: View<'_>) -> Result<Storage> {
        let di = idx.shape().dims()[dim];
        index_acc("scatter_add", x, dim, idx, src, |xd, s3, ix, sd| index::scatter_add(xd, s3, ix, sd, di))
    }

    fn index_select_backward(
        &self,
        grad: View<'_>,
        dim: usize,
        idx: View<'_>,
        input_shape: &Shape,
    ) -> Result<Storage> {
        index_bwd("index_select_backward", grad, dim, idx, input_shape, index::index_add_into)
    }

    fn gather_backward(
        &self,
        grad: View<'_>,
        dim: usize,
        idx: View<'_>,
        input_shape: &Shape,
    ) -> Result<Storage> {
        let di = idx.shape().dims()[dim];
        index_bwd("gather_backward", grad, dim, idx, input_shape, |out, s3, ix, gd| {
            index::scatter_add_into(out, s3, ix, gd, di)
        })
    }

    fn topk(&self, x: View<'_>, k: usize, largest: bool) -> Result<(Storage, Storage)> {
        let (xd, d) = (contiguous_f32(&x, "topk")?, *x.shape().dims().last().unwrap_or(&1));
        let (v, i) = reduce::topk(&xd, x.layout.numel().checked_div(d).unwrap_or(0), d, k, largest);
        Ok((f32_storage(v), Storage::Cpu(CpuStorage::I64(i))))
    }

    fn rand_uniform_philox(
        &self,
        _device: Device,
        dtype: DType,
        len: usize,
        lo: f32,
        hi: f32,
        key: u64,
        offset: u64,
    ) -> Result<Storage> {
        crate::rng::philox::cpu_rand_uniform(dtype, len, lo, hi, key, offset)
    }

    fn rand_normal_philox(
        &self,
        _device: Device,
        dtype: DType,
        len: usize,
        mean: f32,
        std: f32,
        key: u64,
        offset: u64,
    ) -> Result<Storage> {
        crate::rng::philox::cpu_rand_normal(dtype, len, mean, std, key, offset)
    }
}

/// conv2d forward over the channel concatenation of `xs` with optional bias, activation, and per-site dispatch.
#[allow(clippy::too_many_arguments)]
fn conv_forward(
    xs: &[View<'_>],
    w: View<'_>,
    bias: Option<View<'_>>,
    p: &Conv2dParams,
    act: Option<UnaryOp>,
    inference: bool,
    sites: Option<&[usize]>,
    allow_wino4: bool,
) -> Result<Storage> {
    let owned = xs
        .iter()
        .map(|x| match conv_part(x)? {
            Some(_) => Ok(None),
            None => contiguous_f32(x, "conv2d").map(Some),
        })
        .collect::<Result<smallvec::SmallVec<[_; 4]>>>()?;
    let (n, _, h, wi) = nchw(xs[0].shape());
    let mut parts: smallvec::SmallVec<[_; 4]> = smallvec::SmallVec::with_capacity(xs.len());
    for (x, o) in xs.iter().zip(&owned) {
        let c = x.shape().dims()[1];
        parts.push(match o {
            Some(d) => conv::ConvPart::contiguous(d, c, h * wi),
            None => conv_part(x)?.expect("checked above"),
        });
    }
    let (c, wd, (o, _, kh, kw)) =
        (parts.iter().map(|p| p.c).sum(), contiguous_f32(&w, "conv2d")?, nchw(w.shape()));
    let [oh, ow] = p.output_hw(h, wi, kh, kw).expect("conv2d: output size validated by caller");
    let g = conv::ConvGeom { n, c, h, w: wi, o, kh, kw, oh, ow, p: *p };
    let (mut out, bd) = (alloc_uninit(n * o * oh * ow), opt_contig(bias, "conv2d")?);
    if !out.is_empty() {
        let epi = (bd.is_some() || act.is_some()).then_some(gemm::BiasAct { bias: bd.as_deref(), act });
        let input = conv::ConvInput { parts: &parts };
        if inference && allow_wino4 && conv::uses_winograd4(&g) {
            let u = w.derived(derived_key("winograd f(4x4, 3x3)", w.layout), || {
                conv::try_transform_weights4(&wd, o, c)
            });
            if let Some(u) = u.as_deref() {
                match sites {
                    Some(at) => conv::winograd4_forward_at(
                        input,
                        &wd,
                        u,
                        &mut out,
                        &g,
                        epi,
                        &conv::winograd4_tiles_at(&g, at),
                    ),
                    None => conv::winograd4_forward(input, &wd, u, &mut out, &g, epi),
                }
                return Ok(f32_storage(out));
            }
        } else if inference && conv::uses_winograd(&g) {
            let u = w.derived(derived_key("winograd f(2x2, 3x3)", w.layout), || {
                conv::transform_weights(&wd, o, c)
            });
            match sites {
                Some(at) => {
                    conv::winograd_forward_at(input, &u, &mut out, &g, epi, &conv::winograd_tiles_at(&g, at))
                }
                None => conv::winograd_forward(input, &u, &mut out, &g, epi),
            }
            return Ok(f32_storage(out));
        }
        if let Some(at) = sites
            && conv::pointwise_forward_at(input, &wd, &mut out, &g, epi, at)
        {
            return Ok(f32_storage(out));
        }
        conv::conv2d_forward_parts(input, &wd, &mut out, &g, false, epi);
    }
    Ok(f32_storage(out))
}

fn derived_key(what: &str, layout: &Layout) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::hash::DefaultHasher::new();
    (what, layout.offset(), layout.shape().dims(), layout.strides()).hash(&mut h);
    h.finish()
}
