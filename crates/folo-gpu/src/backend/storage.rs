//! Storages and views on wgpu buffers: buffer extraction, allocation, dense copies and index operands.

use std::sync::atomic::{AtomicBool, Ordering};

use folo_core::backend::View;
use folo_core::{DType as CoreDType, DeviceStorage, Error, Result, Storage};

use super::convert::{Core, elem, strided_of};
use super::{GpuBackend, GpuStorage, core_err};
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
        if POISON.load(Ordering::Relaxed) {
            let nan = if elem(dtype).bytes() == 2 { 0x7e00_7e00 } else { 0x7fc0_0000 };
            strided::fill_words(&self.ctx, b.raw(), bytes as usize / 4, nan, nan).core()?;
        }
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

    pub(super) fn check_fits(&self, v: &View<'_>, op: &'static str) -> Result<()> {
        if !v.layout.fits(v.storage.len()) {
            return Err(Error::InvalidShape {
                op,
                shape: v.layout.shape().clone(),
                msg: "layout reaches outside its storage".into(),
            });
        }
        Ok(())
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
