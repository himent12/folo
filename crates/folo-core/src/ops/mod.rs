//! Tensor ops: argument validation, backend dispatch, and autograd recording.

mod conv_up2x;
mod copy;
mod elementwise;
mod flash_attn;
mod fused;
mod inplace;
pub(crate) mod muon;
mod nn;
mod norm;
mod overload;
mod reduce;
mod rope;
mod swiglu;
mod view;
mod vision;

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, RwLockReadGuard};

use smallvec::SmallVec;

pub use fused::BatchNormTrain;

use crate::autograd::is_grad_enabled;
use crate::backend::View;
use crate::storage::StorageCell;
use crate::{DType, Device, Error, Layout, Result, Shape, Storage, Tensor};

/// Build the gradient list returned by backward closures.
macro_rules! grads {
    ($($g:expr),* $(,)?) => { smallvec::smallvec![$($g),*] };
}
pub(crate) use grads;

fn dedup_cells<'a>(ts: &[&'a Tensor]) -> (SmallVec<[&'a Arc<StorageCell>; 4]>, SmallVec<[usize; 8]>) {
    let (mut cells, mut idx): (SmallVec<[&Arc<StorageCell>; 4]>, SmallVec<[usize; 8]>) =
        (SmallVec::new(), SmallVec::with_capacity(ts.len()));
    for t in ts {
        idx.push(match cells.iter().position(|c| Arc::ptr_eq(c, t.cell())) {
            Some(j) => j,
            None => {
                cells.push(t.cell());
                cells.len() - 1
            }
        });
    }
    (cells, idx)
}

fn build_views<'a>(
    ts: &[&'a Tensor],
    idx: &[usize],
    guards: &'a [RwLockReadGuard<'a, Storage>],
    cells: &[&'a Arc<StorageCell>],
) -> SmallVec<[View<'a>; 8]> {
    ts.iter().zip(idx).map(|(t, &i)| View::of_cell(&guards[i], t.layout(), cells[i].derived())).collect()
}

/// Run `f` with read views of `ts` through `layouts`, sharing one lock per distinct storage cell.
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
            return f(std::array::from_fn(|i| {
                View::of_cell(&g0, if i == 0 { l0 } else { l1 }, c0.derived())
            }));
        }
        let (g0, g1) = (c0.read(), c1.read());
        return f(std::array::from_fn(|i| {
            if i == 0 { View::of_cell(&g0, l0, c0.derived()) } else { View::of_cell(&g1, l1, c1.derived()) }
        }));
    }
    let (cells, idx) = dedup_cells(&ts);
    let guards: SmallVec<[_; 4]> = cells.iter().map(|c| c.read()).collect();
    f(std::array::from_fn(|i| View::of_cell(&guards[idx[i]], layouts[i], cells[idx[i]].derived())))
}

/// [`with_views`] using each tensor's own layout.
#[inline]
pub(crate) fn with_views_of<R, const N: usize>(ts: [&Tensor; N], f: impl FnOnce([View<'_>; N]) -> R) -> R {
    with_views(ts, ts.map(Tensor::layout), f)
}

/// [`with_views`] for a runtime number of tensors, each with its own layout.
pub(crate) fn with_views_dyn<R>(ts: &[&Tensor], f: impl FnOnce(&[View<'_>]) -> R) -> R {
    let (cells, idx) = dedup_cells(ts);
    let guards: SmallVec<[_; 4]> = cells.iter().map(|c| c.read()).collect();
    f(&build_views(ts, &idx, &guards, &cells))
}

/// Non-blocking [`with_views_dyn`]: returns `None` immediately if any input storage is write-locked.
pub(crate) fn try_with_views_dyn<R>(ts: &[&Tensor], f: impl FnOnce(&[View<'_>]) -> R) -> Option<R> {
    let (cells, idx) = dedup_cells(ts);
    let mut guards: SmallVec<[_; 4]> = SmallVec::with_capacity(cells.len());
    for c in &cells {
        guards.push(c.try_read()?);
    }
    Some(f(&build_views(ts, &idx, &guards, &cells)))
}

/// Deduplicate read locks across many tensors (for multi-tensor fused ops with large input lists).
pub(crate) fn dedup_read_guards<'a>(
    ts: impl IntoIterator<Item = &'a Tensor>,
) -> (Vec<RwLockReadGuard<'a, Storage>>, Vec<usize>) {
    let (mut slot, mut guards, mut ids) = (HashMap::new(), Vec::new(), Vec::new());
    for t in ts {
        ids.push(*slot.entry(Arc::as_ptr(t.cell())).or_insert_with(|| {
            guards.push(t.cell().read());
            guards.len() - 1
        }));
    }
    (guards, ids)
}

#[inline]
pub(crate) fn unsupported(e: &Error) -> bool {
    matches!(e, Error::NotSupported { .. })
}

#[inline]
pub(crate) fn opt_unsupported<T>(r: Result<T>) -> Result<Option<T>> {
    match r {
        Ok(v) => Ok(Some(v)),
        Err(e) if unsupported(&e) => Ok(None),
        Err(e) => Err(e),
    }
}

#[inline]
pub(crate) fn bool_unsupported(r: Result<()>) -> Result<bool> {
    Ok(opt_unsupported(r)?.is_some())
}

pub(crate) fn check_shape_eq(op: &'static str, lhs: &Shape, rhs: &Shape) -> Result<()> {
    if lhs != rhs { Err(Error::ShapeMismatch { op, lhs: lhs.clone(), rhs: rhs.clone() }) } else { Ok(()) }
}

pub(crate) fn check_inplace_grad<'a>(
    op: &'static str,
    ts: impl IntoIterator<Item = &'a Tensor>,
) -> Result<()> {
    if is_grad_enabled() && ts.into_iter().any(Tensor::requires_grad) {
        return Err(Error::Autograd(format!(
            "{op}: in-place update of a tensor that requires grad; run it under no_grad()"
        )));
    }
    Ok(())
}

/// Append `t`'s `(cell, version)` snapshot to `saved` if its storage cell is not already present.
pub(super) fn push_unique_cell(saved: &mut SmallVec<[(Arc<StorageCell>, u64); 2]>, t: &Tensor) {
    if !saved.iter().any(|(c, _)| Arc::ptr_eq(c, t.cell())) {
        saved.push(t.saved_cell());
    }
}

pub(crate) fn all_unique_cells<'a>(ts: impl IntoIterator<Item = &'a Tensor>) -> bool {
    let (mut buf, mut len, mut set) = ([std::ptr::null::<StorageCell>(); 8], 0, None);
    for t in ts {
        let p = Arc::as_ptr(t.cell());
        if let Some(s) = set.as_mut() {
            if !HashSet::insert(s, p) {
                return false;
            }
        } else if buf[..len].contains(&p) {
            return false;
        } else if len < buf.len() {
            buf[len] = p;
            len += 1;
        } else {
            let mut s: HashSet<*const StorageCell> = buf.into_iter().collect();
            if !s.insert(p) {
                return false;
            }
            set = Some(s);
        }
    }
    true
}

/// Lock `targets` unversioned, run `f`, mark all targets modified unless `NotSupported`, and return `bool`.
pub(crate) fn with_write_unversioned(
    targets: &[&Tensor],
    f: impl FnOnce(&mut [&mut Storage]) -> Result<()>,
) -> Result<bool> {
    let mut guards: SmallVec<[_; 4]> = targets.iter().map(|t| t.cell().write_unversioned()).collect();
    let r = {
        let mut muts: SmallVec<[&mut Storage; 4]> = guards.iter_mut().map(|g| &mut **g).collect();
        f(&mut muts)
    };
    if !matches!(&r, Err(e) if unsupported(e)) {
        for t in targets {
            t.cell().mark_modified();
        }
    }
    drop(guards);
    bool_unsupported(r)
}

macro_rules! check_fns {
    ($($(#[$m:meta])* pub(crate) fn $name:ident ($($args:tt)*) -> $ret:ty { $($body:tt)* })*) => {
        $($(#[$m])* pub(crate) fn $name ($($args)*) -> $ret { $($body)* })*
    };
}

impl Tensor {
    check_fns! {
        pub(crate) fn check_same_device(&self, other: &Tensor, op: &'static str) -> Result<()> { if self.device() != other.device() { Err(Error::DeviceMismatch { op, lhs: self.device(), rhs: other.device() }) } else { Ok(()) } }
        pub(crate) fn check_same_device_all(&self, others: &[&Tensor], op: &'static str) -> Result<()> { for &o in others { self.check_same_device(o, op)?; } Ok(()) }
        pub(crate) fn check_dtype(&self, expected: DType, op: &'static str) -> Result<()> { if self.dtype() != expected { Err(Error::DTypeMismatch { op, expected, got: self.dtype() }) } else { Ok(()) } }
        pub(crate) fn check_f32(&self, op: &'static str) -> Result<()> { self.check_dtype(DType::F32, op) }
        #[inline] pub(crate) fn check_float(&self, op: &'static str) -> Result<()> { match self.dtype() { DType::F32 => Ok(()), DType::F16 if crate::backend::computes_f16(self.device()) => Ok(()), got => Err(Error::DTypeMismatch { op, expected: DType::F32, got }) } }
        pub(crate) fn check_float_like(&self, first: &Tensor, op: &'static str) -> Result<()> { self.check_dtype(first.dtype(), op) }
        pub(crate) fn check_index_dtype(&self, op: &'static str) -> Result<()> { match self.dtype() { DType::I64 | DType::U32 => Ok(()), got => Err(Error::DTypeMismatch { op, expected: DType::I64, got }) } }
        pub(crate) fn check_nchw(&self, op: &'static str) -> Result<(usize, usize, usize, usize)> { self.dims4().map_err(|_| Error::invalid_shape(op, self.shape(), "input must be NCHW")) }
        #[inline] pub(crate) fn is_dense_f32(&self, dev: Device) -> bool { self.dtype() == DType::F32 && self.device() == dev && self.layout().contiguous_range() == Some(0..self.numel()) }
        pub(crate) fn wrap(storage: Storage, shape: Shape, op: &'static str) -> Result<Tensor> { if storage.len() != shape.numel() { Err(Error::Backend { backend: "?", msg: format!("{op}: backend returned {} elements for shape {shape}", storage.len()) }) } else { Ok(Tensor::make(storage, shape)) } }
    }
}
