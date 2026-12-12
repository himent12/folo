//! Quantised activation representations (`QAct`, `QActU8`, `QActF32`) for the int8 executor.

use std::cell::{OnceCell, RefCell};
use std::rc::Rc;

use folo_core::Tensor;
use folo_core::cpu::q8::{self, C4, Grid};
use folo_nn::{Error, Result};

use super::plan::GridOwner;
use crate::model::quant::pool::{ScratchPool, SlotHandle};

/// Shared shape and per-channel grid slice metadata for [`QActU8`] and [`QActF32`].
#[derive(Clone)]
pub(super) struct GridMeta<'a> {
    pub(super) dims: [usize; 4],
    pub(super) bg: GridOwner<'a>,
    pub(super) grid_offset: usize,
    pub(super) grids_hash: u64,
    pub(super) max_scale: f32,
}

impl<'a> GridMeta<'a> {
    pub(super) fn from_bg(dims: [usize; 4], bg: GridOwner<'a>) -> Self {
        let (grids_hash, max_scale) = {
            let r = bg.as_ref();
            (r.hash, r.max_scale)
        };
        GridMeta { dims, bg, grid_offset: 0, grids_hash, max_scale }
    }

    #[inline]
    pub(super) fn grids(&self) -> &[Grid] {
        &self.bg.as_ref().grids[self.grid_offset..self.grid_offset + self.dims[1]]
    }

    #[inline]
    pub(super) fn zeros(&self) -> &[u8] {
        &self.bg.as_ref().zeros[self.grid_offset..self.grid_offset + self.dims[1]]
    }

    pub(super) fn narrow(&self, start: usize, len: usize) -> Self {
        let [n, _, h, w] = self.dims;
        let grid_offset = self.grid_offset + start;
        let (grids_hash, max_scale) = self.bg.as_ref().slice_meta(grid_offset, len);
        GridMeta { dims: [n, len, h, w], bg: self.bg.clone(), grid_offset, grids_hash, max_scale }
    }

    pub(super) fn with_dims(&self, dims: [usize; 4]) -> Self {
        GridMeta { dims, ..self.clone() }
    }
}

/// A materialised u8 C4 activation (or a channel slice of one) backed by a pooled [`SlotHandle`].
#[derive(Clone)]
pub(super) struct QActU8<'a> {
    pub(super) buf: SlotHandle,
    pub(super) offset: usize,
    pub(super) img_stride: usize,
    pub(super) m: GridMeta<'a>,
}

impl<'a> QActU8<'a> {
    #[inline]
    pub(super) fn view<'p>(&self, pool: &'p ScratchPool) -> C4<'p> {
        C4 {
            data: pool.slice(self.buf.slot()),
            offset: self.offset,
            img_stride: self.img_stride,
            c: self.m.dims[1],
            zero: self.m.zeros().first().copied().unwrap_or(0),
        }
    }

    pub(super) fn new(
        pool: &Rc<RefCell<ScratchPool>>,
        buf: Vec<u32>,
        dims: [usize; 4],
        bg: GridOwner<'a>,
    ) -> Self {
        let img_stride = dims[1] / 4 * dims[2] * dims[3];
        QActU8 { buf: SlotHandle::new(pool, buf), offset: 0, img_stride, m: GridMeta::from_bg(dims, bg) }
    }

    pub(super) fn from_f32(pool: &Rc<RefCell<ScratchPool>>, x: &Tensor, m: GridMeta<'a>) -> Result<Self> {
        let (n, c, h, w) = x.dims4()?;
        if !c.is_multiple_of(4) {
            return Err(Error::Invalid(format!("int8: {c} channels is not a multiple of 4")));
        }
        let mut out = pool.borrow_mut().take_buf(n, c, h * w);
        if let Err(e) = x.with_f32_slice(|v| q8::quantize_per_channel(v, n, c, h * w, m.grids(), &mut out)) {
            pool.borrow_mut().return_buf(out);
            return Err(e.into());
        }
        Ok(QActU8 { buf: SlotHandle::new(pool, out), offset: 0, img_stride: c / 4 * h * w, m })
    }

    pub(super) fn to_f32(&self) -> Result<Tensor> {
        let [n, c, h, w] = self.m.dims;
        let mut out = folo_core::cpu::take_buffer(n * c * h * w);
        let pool = self.buf.pool().borrow();
        q8::dequantize_per_channel(self.view(&pool), n, h * w, self.m.grids(), &mut out);
        drop(pool);
        Ok(Tensor::from_vec(out, [n, c, h, w])?)
    }

    pub(super) fn narrow_slice(&self, start: usize, len: usize) -> Result<Self> {
        let [_, c, h, w] = self.m.dims;
        if !start.is_multiple_of(4) || !len.is_multiple_of(4) || start + len > c {
            return Err(Error::Invalid(format!(
                "int8: channels {start}..{} of {c} are not whole C4 groups",
                start + len
            )));
        }
        Ok(QActU8 {
            buf: self.buf.clone(),
            offset: self.offset + start / 4 * h * w,
            img_stride: self.img_stride,
            m: self.m.narrow(start, len),
        })
    }

    pub(super) fn with_handle(
        &self,
        buf: SlotHandle,
        offset: usize,
        img_stride: usize,
        dims: [usize; 4],
    ) -> QAct<'a> {
        QAct { repr: QActRepr::U8(QActU8 { buf, offset, img_stride, m: self.m.with_dims(dims) }) }
    }

    pub(super) fn with_new_buf(
        &self,
        pool: &Rc<RefCell<ScratchPool>>,
        buf: Vec<u32>,
        dims: [usize; 4],
    ) -> QAct<'a> {
        self.with_handle(SlotHandle::new(pool, buf), 0, dims[1] / 4 * dims[2] * dims[3], dims)
    }
}

/// An unquantised `f32` activation with deferred `u8` quantisation (materialised at most once in an inline
/// [`OnceCell`] if an int8 op consumes it, and passed through directly in `f32` to `f32` convs and the `f32` head).
pub(super) struct QActF32<'a> {
    pub(super) tensor: Tensor,
    pub(super) m: GridMeta<'a>,
    pub(super) u8_cache: OnceCell<QActU8<'a>>,
}

impl<'a> QActF32<'a> {
    pub(super) fn with_tensor(&self, tensor: Tensor, dims: [usize; 4]) -> QAct<'a> {
        QAct { repr: QActRepr::F32(QActF32 { tensor, m: self.m.with_dims(dims), u8_cache: OnceCell::new() }) }
    }
}

pub(super) enum QActRepr<'a> {
    U8(QActU8<'a>),
    F32(QActF32<'a>),
}

/// An activation in the int8 executor: either a materialised u8 C4 buffer or a deferred `f32` tensor carrying
/// its boundary's per-channel affine grids.
pub struct QAct<'a> {
    pub(super) repr: QActRepr<'a>,
}

impl<'a> QAct<'a> {
    pub(super) fn new(
        pool: &Rc<RefCell<ScratchPool>>,
        buf: Vec<u32>,
        dims: [usize; 4],
        bg: GridOwner<'a>,
    ) -> Self {
        QAct { repr: QActRepr::U8(QActU8::new(pool, buf, dims, bg)) }
    }

    pub(super) fn from_f32_lazy(tensor: Tensor, bg: GridOwner<'a>) -> Result<Self> {
        let (n, c, h, w) = tensor.dims4()?;
        Ok(QAct {
            repr: QActRepr::F32(QActF32 {
                tensor,
                m: GridMeta::from_bg([n, c, h, w], bg),
                u8_cache: OnceCell::new(),
            }),
        })
    }

    #[inline]
    pub(super) fn dims(&self) -> [usize; 4] {
        match &self.repr {
            QActRepr::U8(u) => u.m.dims,
            QActRepr::F32(f) => f.m.dims,
        }
    }

    pub(super) fn to_f32(&self) -> Result<Tensor> {
        match &self.repr {
            QActRepr::U8(u) => u.to_f32(),
            QActRepr::F32(f) => Ok(f.tensor.clone()),
        }
    }

    #[inline]
    pub(super) fn cached_u8(&self) -> Option<&QActU8<'a>> {
        match &self.repr {
            QActRepr::U8(u) => Some(u),
            QActRepr::F32(f) => f.u8_cache.get(),
        }
    }

    pub(super) fn as_u8(&self, pool: &Rc<RefCell<ScratchPool>>) -> Result<&QActU8<'a>> {
        match &self.repr {
            QActRepr::U8(u) => Ok(u),
            QActRepr::F32(f) => {
                if let Some(u) = f.u8_cache.get() {
                    return Ok(u);
                }
                let u = QActU8::from_f32(pool, &f.tensor, f.m.clone())?;
                Ok(f.u8_cache.get_or_init(|| u))
            }
        }
    }
}
