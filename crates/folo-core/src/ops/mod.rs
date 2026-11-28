//! Tensor ops. Each op validates its arguments, calls the device backend, and records autograd.
//!
//! Every op is a method on [`Tensor`]; the files only group them. An op that takes part in autograd records its
//! backward closure on the result with `Tensor::track` or `Tensor::track_saved` (`tensor.rs`), next to the
//! backend call; the closure builds the input gradients from ordinary ops (often a `*_backward` backend method).
//!
//! - `mod.rs`: shared helpers: read views of several tensors, the `grads!` macro, dtype and device checks.
//! - `elementwise.rs`: unary and broadcasting binary ops, and comparisons.
//! - `reduce.rs`: reductions, the softmax family and top-k.
//! - `norm.rs`: layer normalisation (`layer_norm`) and RMS normalisation (`rms_norm`).
//! - `nn.rs`: matrix products, convolution, pooling and upsampling.
//! - `view.rs`: views that only change the layout, and `contiguous`.
//! - `copy.rs`: ops that build new storage: concatenation, splitting, indexing, selection (`where_cond`),
//!   padding, conversion.
//! - `inplace.rs`: in-place updates for optimizers and buffers.
//! - `overload.rs`: the `+ - * /` and unary `-` operators.
//! - `fused.rs`: fused ops behind optional `Backend` hooks (conv + bias + activation, train-mode BatchNorm,
//!   optimizer steps, the loss scaler's unscale), with composite fallbacks.
//! - `muon.rs`: MuSGD's fused Muon update.
//! - `vision.rs`: detector pre- and post-processing hooks (letterboxing, detection candidates).

mod copy;
mod elementwise;
mod fused;
mod inplace;
pub(crate) mod muon;
mod nn;
mod norm;
mod overload;
mod reduce;
mod view;
mod vision;

use std::sync::Arc;

use smallvec::SmallVec;

pub use fused::BatchNormTrain;

use crate::backend::View;
use crate::storage::StorageCell;
use crate::{DType, Error, Layout, Result, Storage, Tensor};

/// Run `f` with read views of several tensors through the given layouts. Tensors sharing a storage share one
/// read lock (re-locking the same `RwLock` on one thread could deadlock).
pub(crate) fn with_views<R, const N: usize>(
    ts: [&Tensor; N],
    layouts: [&Layout; N],
    f: impl FnOnce([View<'_>; N]) -> R,
) -> R {
    if N == 2
        && let [t0, t1] = ts.as_slice()
        && let [l0, l1] = layouts.as_slice()
    {
        let (c0, c1) = (t0.cell(), t1.cell());
        if Arc::ptr_eq(c0, c1) {
            let g0 = c0.read();
            let views =
                std::array::from_fn(|i| View::of_cell(&g0, if i == 0 { l0 } else { l1 }, c0.derived()));
            return f(views);
        }
        let (g0, g1) = (c0.read(), c1.read());
        let views = std::array::from_fn(|i| {
            if i == 0 { View::of_cell(&g0, l0, c0.derived()) } else { View::of_cell(&g1, l1, c1.derived()) }
        });
        return f(views);
    }
    let mut cells: SmallVec<[&Arc<StorageCell>; 4]> = SmallVec::new();
    let mut idx = [0usize; N];
    for (i, t) in ts.iter().enumerate() {
        idx[i] = match cells.iter().position(|c| Arc::ptr_eq(c, t.cell())) {
            Some(j) => j,
            None => {
                cells.push(t.cell());
                cells.len() - 1
            }
        };
    }
    let guards: SmallVec<[_; 4]> = cells.iter().map(|c| c.read()).collect();
    let views = std::array::from_fn(|i| View::of_cell(&guards[idx[i]], layouts[i], cells[idx[i]].derived()));
    f(views)
}

/// [`with_views`] for a runtime number of tensors, each with its own layout.
pub(crate) fn with_views_dyn<R>(ts: &[&Tensor], f: impl FnOnce(&[View<'_>]) -> R) -> R {
    let mut cells: SmallVec<[&Arc<StorageCell>; 4]> = SmallVec::new();
    let mut idx: SmallVec<[usize; 8]> = SmallVec::new();
    for t in ts {
        idx.push(match cells.iter().position(|c| Arc::ptr_eq(c, t.cell())) {
            Some(j) => j,
            None => {
                cells.push(t.cell());
                cells.len() - 1
            }
        });
    }
    let guards: SmallVec<[_; 4]> = cells.iter().map(|c| c.read()).collect();
    let views: SmallVec<[View<'_>; 8]> = ts
        .iter()
        .zip(&idx)
        .map(|(t, &i)| View::of_cell(&guards[i], t.layout(), cells[i].derived()))
        .collect();
    f(&views)
}

/// Non-blocking [`with_views_dyn`]: returns `None` immediately (releasing any already-acquired read guards) if
/// any input storage is currently write-locked, avoiding multi-lock order inversion against concurrent writers.
pub(crate) fn try_with_views_dyn<R>(ts: &[&Tensor], f: impl FnOnce(&[View<'_>]) -> R) -> Option<R> {
    let mut cells: SmallVec<[&Arc<StorageCell>; 4]> = SmallVec::new();
    let mut idx: SmallVec<[usize; 8]> = SmallVec::new();
    for t in ts {
        idx.push(match cells.iter().position(|c| Arc::ptr_eq(c, t.cell())) {
            Some(j) => j,
            None => {
                cells.push(t.cell());
                cells.len() - 1
            }
        });
    }
    let mut guards: SmallVec<[_; 4]> = SmallVec::with_capacity(cells.len());
    for c in &cells {
        guards.push(c.try_read()?);
    }
    let views: SmallVec<[View<'_>; 8]> = ts
        .iter()
        .zip(&idx)
        .map(|(t, &i)| View::of_cell(&guards[i], t.layout(), cells[i].derived()))
        .collect();
    Some(f(&views))
}

/// Build the gradient list returned by backward closures.
macro_rules! grads {
    ($($g:expr),* $(,)?) => {
        smallvec::smallvec![$($g),*]
    };
}
pub(crate) use grads;

impl Tensor {
    pub(crate) fn check_same_device(&self, other: &Tensor, op: &'static str) -> Result<()> {
        if self.device() != other.device() {
            return Err(Error::DeviceMismatch { op, lhs: self.device(), rhs: other.device() });
        }
        Ok(())
    }

    pub(crate) fn check_f32(&self, op: &'static str) -> Result<()> {
        if self.dtype() != DType::F32 {
            return Err(Error::DTypeMismatch { op, expected: DType::F32, got: self.dtype() });
        }
        Ok(())
    }

    /// The dtype check of compute ops: `F32` on every backend, `F16` on backends that compute in it
    /// ([`crate::backend::Backend::computes_f16`], the GPU with `shader-f16`).
    #[inline]
    pub(crate) fn check_float(&self, op: &'static str) -> Result<()> {
        match self.dtype() {
            DType::F32 => Ok(()),
            DType::F16 if crate::backend::computes_f16(self.device()) => Ok(()),
            got => Err(Error::DTypeMismatch { op, expected: DType::F32, got }),
        }
    }

    /// [`Tensor::check_float`] for a further operand of an op whose first operand is `first`: same dtype.
    pub(crate) fn check_float_like(&self, first: &Tensor, op: &'static str) -> Result<()> {
        if self.dtype() != first.dtype() {
            return Err(Error::DTypeMismatch { op, expected: first.dtype(), got: self.dtype() });
        }
        Ok(())
    }

    pub(crate) fn check_index_dtype(&self, op: &'static str) -> Result<()> {
        match self.dtype() {
            DType::I64 | DType::U32 => Ok(()),
            got => Err(Error::DTypeMismatch { op, expected: DType::I64, got }),
        }
    }

    /// A result tensor of `shape` from a backend storage.
    pub(crate) fn wrap(storage: Storage, shape: crate::Shape, op: &'static str) -> Result<Tensor> {
        if storage.len() != shape.numel() {
            return Err(Error::Backend {
                backend: "?",
                msg: format!("{op}: backend returned {} elements for shape {shape}", storage.len()),
            });
        }
        Ok(Tensor::make(storage, shape))
    }
}
