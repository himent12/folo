//! Automatic mixed precision for the forward pass (PyTorch's `torch.autocast`).
//!
//! While an [`autocast`] guard is alive on this thread, matrix ops on `F16`-capable backends
//! (`conv2d*`, `matmul`) run in `F16` while keeping `F32` master weight gradients in `F32`, and
//! `softmax` / `log_softmax` / `logsumexp` upcast `F16` inputs to `F32`.

use std::cell::Cell;
use std::marker::PhantomData;

use crate::DType;

thread_local! {
    static AUTOCAST: Cell<Option<DType>> = const { Cell::new(None) };
}

/// RAII guard returned by [`autocast`]; restores the previous state when dropped (per-thread, `!Send`).
#[must_use = "autocast is active only while the guard is alive"]
pub struct AutocastGuard {
    prev: Option<DType>,
    _not_send: PhantomData<*const ()>,
}

/// Run matrix ops on this thread in `F16` until the returned guard is dropped.
pub fn autocast() -> AutocastGuard {
    autocast_as(Some(DType::F16))
}

pub(crate) fn autocast_as(dtype: Option<DType>) -> AutocastGuard {
    AutocastGuard { prev: AUTOCAST.with(|a| a.replace(dtype)), _not_send: PhantomData }
}

/// Active [`autocast`] dtype on this thread, if any.
pub fn autocast_dtype() -> Option<DType> {
    AUTOCAST.with(Cell::get)
}

/// Run `f` with `F16` autocast enabled (`true`) or disabled (`false`) on this thread.
pub fn with_autocast<R>(enabled: bool, f: impl FnOnce() -> R) -> R {
    let _g = autocast_as(enabled.then_some(DType::F16));
    f()
}

impl Drop for AutocastGuard {
    fn drop(&mut self) {
        AUTOCAST.with(|a| a.set(self.prev));
    }
}

#[inline]
pub(crate) fn casts(t: &crate::Tensor) -> bool {
    autocast_dtype() == Some(DType::F16)
        && t.dtype() == DType::F32
        && crate::backend::computes_f16(t.device())
}
