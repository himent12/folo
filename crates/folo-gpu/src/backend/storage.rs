//! Storages and views on wgpu buffers: buffer extraction, allocation, dense copies and index operands.

use std::sync::atomic::{AtomicBool, Ordering};

use folo_core::backend::{Backend, View};
use folo_core::{DType as CoreDType, Device, DeviceStorage, Error, Layout, Result, Shape, Storage, Tensor};

use super::convert::{Core, elem, strided_of};
use super::validate::{check_layout_fits, not_supported};
use super::{GpuBackend, GpuStorage, core_err, dense_buffer, raw_storage_buf, tensor_from_buffer};
use crate::context::GpuContext;
use crate::error::GpuError;
use crate::kernels::strided;
use crate::pool::GpuBuffer;

static POISON: AtomicBool = AtomicBool::new(false);

/// Test aid: fills newly allocated backend result buffers with NaN to catch unwritten elements.
pub fn poison_uninit(on: bool) {
    POISON.store(on, Ordering::Relaxed);
}

pub(super) enum Dense<'a> {
    Borrowed(&'a wgpu::Buffer),
    Owned(GpuBuffer),
}

impl Dense<'_> {
    pub(super) fn raw(&self) -> &wgpu::Buffer {
        match self {
            Dense::Borrowed(b) => b,
            Dense::Owned(b) => b.raw(),
        }
    }
}

pub(super) enum OwnedDense {
    Existing(wgpu::Buffer),
    Owned(GpuBuffer),
}

impl OwnedDense {
    pub(super) fn raw(&self) -> &wgpu::Buffer {
        match self {
            Self::Existing(b) => b,
            Self::Owned(b) => b.raw(),
        }
    }
}

/// Storage for one requested gradient and the metadata needed to wrap it.
pub(super) struct OptBuf {
    pub(super) buf: Option<GpuBuffer>,
    dt: CoreDType,
    len: usize,
}

impl OptBuf {
    const NONE: Self = Self { buf: None, dt: CoreDType::F32, len: 0 };

    pub(super) fn raw(&self) -> Option<&wgpu::Buffer> {
        self.buf.as_ref().map(GpuBuffer::raw)
    }
}

fn fill_poison(ctx: &GpuContext, buf: &wgpu::Buffer, dt: CoreDType, bytes: u64) -> Result<()> {
    if POISON.load(Ordering::Relaxed) && bytes >= 4 {
        let nan = if elem(dt).bytes() == 2 { 0x7e00_7e00 } else { 0x7fc0_0000 };
        strided::fill_words(ctx, buf, bytes as usize / 4, nan, nan).core()?;
    }
    Ok(())
}

pub(super) fn alloc_min4(ctx: &GpuContext, dt: CoreDType, len: usize) -> Result<GpuBuffer> {
    ctx.alloc(elem(dt).buffer_bytes(len).core()?.max(4)).core()
}

pub(super) fn alloc_poison_min4(ctx: &GpuContext, dt: CoreDType, len: usize) -> Result<GpuBuffer> {
    let bytes = elem(dt).buffer_bytes(len).core()?;
    let buf = ctx.alloc(bytes.max(4)).core()?;
    fill_poison(ctx, buf.raw(), dt, bytes)?;
    Ok(buf)
}

pub(super) fn alloc_poison_opt(
    ctx: &GpuContext,
    cond: bool,
    dt: CoreDType,
    len: usize,
) -> Result<Option<GpuBuffer>> {
    cond.then(|| alloc_poison_min4(ctx, dt, len)).transpose()
}

pub(super) fn alloc_opt_min4(
    ctx: &GpuContext,
    cond: bool,
    dt: CoreDType,
    len: usize,
) -> Result<Option<GpuBuffer>> {
    cond.then(|| alloc_min4(ctx, dt, len)).transpose()
}

pub(super) fn wrap_opt(
    dev: Device,
    dt: CoreDType,
    shape: impl Into<Shape>,
    buf: Option<GpuBuffer>,
) -> Result<Option<Tensor>> {
    buf.map(|b| tensor_from_buffer(dev, dt, shape, b)).transpose()
}

pub(super) fn dense_raw_views<'a, const N: usize>(
    ctx: &GpuContext,
    views: &[View<'a>],
    op: &'static str,
) -> Result<[Dense<'a>; N]> {
    let mut out: [Option<Dense<'a>>; N] = std::array::from_fn(|_| None);
    for (dst, v) in out.iter_mut().zip(&views[..N]) {
        *dst = Some(dense_raw_view(ctx, v, op)?);
    }
    Ok(out.map(Option::unwrap))
}

pub(super) fn dense_raw_view<'a>(ctx: &GpuContext, v: &View<'a>, op: &'static str) -> Result<Dense<'a>> {
    let src = raw_storage_buf(v.storage).ok_or_else(|| not_supported(op))?;
    check_layout_fits(v.layout, v.storage.len(), op)?;
    if (v.layout.is_contiguous() && v.layout.offset() == 0) || v.layout.numel() == 0 {
        return Ok(Dense::Borrowed(src));
    }
    let dt = v.storage.dtype();
    let out = alloc_min4(ctx, dt, v.layout.numel())?;
    strided::gather_strided(ctx, elem(dt), src, &strided_of(v.layout), out.raw()).core()?;
    Ok(Dense::Owned(out))
}

/// Like [`dense_raw_view`], preserving zero-copy contiguous views with non-zero element offsets
/// (such as `narrow` slices into a single-upload packed staging buffer) whenever `offset + numel`
/// fits in `u32`.
pub(super) fn contiguous_raw_view<'a>(
    ctx: &GpuContext,
    v: &View<'a>,
    op: &'static str,
) -> Result<(Dense<'a>, usize)> {
    let src = raw_storage_buf(v.storage).ok_or_else(|| not_supported(op))?;
    check_layout_fits(v.layout, v.storage.len(), op)?;
    let n = v.layout.numel();
    if n == 0 {
        return Ok((Dense::Borrowed(src), 0));
    }
    let off = v.layout.offset();
    if v.layout.is_contiguous() && off.checked_add(n).is_some_and(|e| e <= u32::MAX as usize) {
        return Ok((Dense::Borrowed(src), off));
    }
    let dt = v.storage.dtype();
    let out = alloc_min4(ctx, dt, n)?;
    strided::gather_strided(ctx, elem(dt), src, &strided_of(v.layout), out.raw()).core()?;
    Ok((Dense::Owned(out), 0))
}

pub(super) fn require_dense_buf(t: &Tensor, op: &'static str) -> Result<wgpu::Buffer> {
    dense_buffer(t).ok_or_else(|| not_supported(op))
}

pub(super) fn owned_dense_tensor(ctx: &GpuContext, t: &Tensor, op: &'static str) -> Result<OwnedDense> {
    t.with_view(|v| {
        Ok(match dense_raw_view(ctx, &v, op)? {
            Dense::Borrowed(b) => OwnedDense::Existing(b.clone()),
            Dense::Owned(b) => OwnedDense::Owned(b),
        })
    })
}

/// Returns a dense (contiguous, offset-0) detached GPU tensor and its `wgpu::Buffer`, zero-copy when
/// `t` is already dense or gathered via `strided::gather_strided` otherwise.
pub(super) fn detached_dense_tensor(
    ctx: &GpuContext,
    dev: Device,
    t: &Tensor,
    op: &'static str,
) -> Result<(Tensor, wgpu::Buffer)> {
    if let Some(buf) = dense_buffer(t) {
        return Ok((t.detach(), buf));
    }
    let dt = t.dtype();
    let buf = t.with_view(|v| -> Result<GpuBuffer> {
        let src = raw_storage_buf(v.storage).ok_or_else(|| not_supported(op))?;
        check_layout_fits(v.layout, v.storage.len(), op)?;
        let n = v.layout.numel();
        let dense = alloc_min4(ctx, dt, n)?;
        if n > 0 {
            strided::gather_strided(ctx, elem(dt), src, &strided_of(v.layout), dense.raw()).core()?;
        }
        Ok(dense)
    })?;
    let raw = buf.raw().clone();
    Ok((tensor_from_buffer(dev, dt, t.shape().clone(), buf)?, raw))
}

/// Returns `(offset, row_stride)` when `v` can be read zero-copy as `[batch, width]` rows with
/// inner stride `inner_stride` (optionally requiring 4-element alignment for `vec4` kernels).
pub(super) fn strided_row_layout(
    v: &View<'_>,
    batch: usize,
    width: usize,
    inner_stride: usize,
    vec4: bool,
) -> Option<(usize, usize)> {
    if batch == 0 {
        return Some((0, width));
    }
    let off = v.layout.offset();
    let row_stride = if batch > 1 { v.layout.strides()[0] } else { 0 };
    let aligned_ok = !vec4 || (off.is_multiple_of(4) && row_stride.is_multiple_of(4));
    let span = (batch - 1)
        .checked_mul(row_stride)
        .and_then(|s| s.checked_add(width))
        .and_then(|s| s.checked_add(off));
    ((width == 1 || inner_stride == 1) && aligned_ok && span.is_some_and(|s| s < (1usize << 31)))
        .then_some((off, row_stride))
}

impl GpuBackend {
    pub(super) fn buf<'a>(&self, v: &View<'a>) -> Result<&'a wgpu::Buffer> {
        self.storage_buf(v.storage)
    }

    pub(super) fn storage_buf<'a>(&self, s: &'a Storage) -> Result<&'a wgpu::Buffer> {
        match s {
            Storage::Device(ds) if ds.device() == self.device => ds
                .downcast_ref::<GpuStorage>()
                .map(|s| s.buf.raw())
                .ok_or_else(|| core_err(GpuError::Shape("device storage is not a wgpu buffer".into()))),
            s => Err(Error::DeviceMismatch { op: "wgpu", lhs: self.device, rhs: s.device() }),
        }
    }

    pub(super) fn alloc(&self, dtype: CoreDType, len: usize) -> Result<GpuBuffer> {
        let bytes = elem(dtype).buffer_bytes(len).core()?;
        let b = self.ctx.alloc(bytes).core()?;
        fill_poison(&self.ctx, b.raw(), dtype, bytes)?;
        Ok(b)
    }

    pub(super) fn wrap(&self, dtype: CoreDType, len: usize, buf: GpuBuffer) -> Storage {
        Storage::Device(DeviceStorage::new(self.device, dtype, len, GpuStorage { buf }))
    }

    pub(super) fn alloc_wrap(
        &self,
        dtype: CoreDType,
        len: usize,
        f: impl FnOnce(&wgpu::Buffer) -> Result<()>,
    ) -> Result<Storage> {
        let out = self.alloc(dtype, len)?;
        f(out.raw())?;
        Ok(self.wrap(dtype, len, out))
    }

    pub(super) fn alloc_wrap_nonempty(
        &self,
        dtype: CoreDType,
        len: usize,
        f: impl FnOnce(&wgpu::Buffer) -> Result<()>,
    ) -> Result<Storage> {
        self.alloc_wrap(dtype, len, |b| if len > 0 { f(b) } else { Ok(()) })
    }

    pub(super) fn alloc_opt(&self, cond: bool, dtype: CoreDType, len: usize) -> Result<Option<GpuBuffer>> {
        cond.then(|| self.alloc(dtype, len)).transpose()
    }

    pub(super) fn alloc_outs<const N: usize>(
        &self,
        specs: [(bool, CoreDType, usize); N],
    ) -> Result<[OptBuf; N]> {
        let mut out = [const { OptBuf::NONE }; N];
        for (slot, (need, dt, len)) in out.iter_mut().zip(specs) {
            *slot = OptBuf { buf: self.alloc_opt(need, dt, len)?, dt, len };
        }
        Ok(out)
    }

    pub(super) fn wrap_outs<const N: usize>(&self, outs: [OptBuf; N]) -> [Option<Storage>; N] {
        outs.map(|o| o.buf.map(|b| self.wrap(o.dt, o.len, b)))
    }

    pub(super) fn zero_opt_bufs(&self, outs: &[&OptBuf]) -> Result<()> {
        for o in outs {
            if o.len > 0
                && let Some(b) = &o.buf
            {
                self.zero_buf(b.raw(), o.dt, o.len)?;
            }
        }
        Ok(())
    }

    pub(super) fn dense<'a>(&self, v: &View<'a>) -> Result<Dense<'a>> {
        let b = self.buf(v)?;
        if v.layout.is_contiguous() && v.layout.offset() == 0 {
            return Ok(Dense::Borrowed(b));
        }
        let dtype = v.storage.dtype();
        let out = self.alloc(dtype, v.layout.numel())?;
        strided::gather_strided(&self.ctx, elem(dtype), b, &strided_of(v.layout), out.raw()).core()?;
        Ok(Dense::Owned(out))
    }

    pub(super) fn dense_opt<'a>(&self, v: &Option<View<'a>>) -> Result<Option<Dense<'a>>> {
        v.as_ref().map(|v| self.dense(v)).transpose()
    }

    pub(super) fn contiguous_or_dense<'a>(&self, v: &View<'a>) -> Result<(Dense<'a>, usize)> {
        if v.layout.is_contiguous() {
            Ok((Dense::Borrowed(self.buf(v)?), v.layout.offset()))
        } else {
            Ok((self.dense(v)?, 0))
        }
    }

    pub(super) fn storage_bufs<'a>(
        &self,
        xs: &'a [&mut Storage],
        ns: &[usize],
    ) -> Result<Vec<(&'a wgpu::Buffer, usize)>> {
        xs.iter().zip(ns).map(|(x, &n)| Ok((self.storage_buf(x)?, n))).collect()
    }

    pub(super) fn state_pair<'a>(
        &self,
        state: &'a [&mut Storage],
    ) -> Result<(Option<&'a wgpu::Buffer>, Option<&'a wgpu::Buffer>)> {
        Ok((
            state.first().map(|s| self.storage_buf(s)).transpose()?,
            state.get(1).map(|s| self.storage_buf(s)).transpose()?,
        ))
    }

    pub(super) fn zero_buf(&self, buf: &wgpu::Buffer, dtype: CoreDType, elems: usize) -> Result<()> {
        strided::fill_words(&self.ctx, buf, (elems * elem(dtype).bytes()).div_ceil(4), 0, 0).core()
    }

    pub(super) fn cast_whole(&self, s: &Storage, to: CoreDType) -> Result<Storage> {
        let whole = Layout::contiguous(Shape::new(&[s.len()]));
        self.cast(View::new(s, &whole), to)
    }

    pub(super) fn strided_row_view<'a>(
        &self,
        v: &'a View<'a>,
        batch: usize,
        width: usize,
        inner_stride: usize,
        vec4: bool,
    ) -> Result<(Dense<'a>, usize, usize)> {
        if let Some((off, rs)) = strided_row_layout(v, batch, width, inner_stride, vec4) {
            return Ok((Dense::Borrowed(self.buf(v)?), off, rs));
        }
        Ok((self.dense(v)?, 0, width))
    }

    pub(super) fn strided_row_opt<'a>(
        &self,
        v: &'a Option<View<'a>>,
        batch: usize,
        width: usize,
        last_stride: bool,
        vec4: bool,
    ) -> Result<Option<(Dense<'a>, usize, usize)>> {
        v.as_ref()
            .map(|v| {
                let st =
                    if last_stride { *v.layout.strides().last().unwrap() } else { v.layout.strides()[1] };
                self.strided_row_view(v, batch, width, st, vec4)
            })
            .transpose()
    }

    pub(super) fn check_views<'a, 'b: 'a>(
        &self,
        views: impl IntoIterator<Item = &'a View<'b>>,
        op: &'static str,
    ) -> Result<()> {
        for v in views {
            self.buf(v)?;
            self.check_fits(v, op)?;
        }
        Ok(())
    }

    pub(super) fn check_fits(&self, v: &View<'_>, op: &'static str) -> Result<()> {
        check_layout_fits(v.layout, v.storage.len(), op)
    }

    pub(super) fn indices<'a>(&self, v: &View<'a>, op: &'static str) -> Result<(Dense<'a>, bool)> {
        let i64 = match v.storage.dtype() {
            CoreDType::I64 => true,
            CoreDType::U32 => false,
            got => return Err(Error::DTypeMismatch { op, expected: CoreDType::I64, got }),
        };
        Ok((self.dense(v)?, i64))
    }
}
