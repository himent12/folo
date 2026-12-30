//! [`BackwardFn`]: the backward closure of a graph node, stored in the node itself.

use std::cell::UnsafeCell;
use std::marker::PhantomData;
use std::mem::{MaybeUninit, align_of, size_of};

use crate::autograd::InputGrads;
use crate::{Result, Tensor};

type Signature = dyn Fn(&Tensor) -> Result<InputGrads> + Send + Sync;

/// Room for the closures of nearly all ops: two shapes and two tensor handles.
const WORDS: usize = 16;
type Buffer = MaybeUninit<[u64; WORDS]>;

/// `Box<dyn Fn(&Tensor) -> Result<InputGrads> + Send + Sync>` that keeps small closures inline.
///
/// Every recorded op makes one. The nodes that hold them reuse their allocations ([`crate::shared`]), so an inline
/// closure costs no call to the allocator.
pub(crate) struct BackwardFn {
    /// A closure of the type that `call` and `drop` were made for. It may own an atomic or a lock, which change through
    /// `&self`.
    data: UnsafeCell<Buffer>,
    call: unsafe fn(*const Buffer, &Tensor) -> Result<InputGrads>,
    drop: unsafe fn(*mut Buffer),
    /// Drops like the closure, whatever the fields above say.
    _closure: PhantomData<Box<Signature>>,
}

// SAFETY: a shared `BackwardFn` gives threads no more than a shared reference to the closure in it (`call`), and
// `new` only takes closures that are `Sync`.
unsafe impl Sync for BackwardFn {}

impl BackwardFn {
    #[inline]
    pub(crate) fn new<F>(f: F) -> Self
    where
        F: Fn(&Tensor) -> Result<InputGrads> + Send + Sync + 'static,
    {
        if const { size_of::<F>() <= size_of::<Buffer>() && align_of::<F>() <= align_of::<Buffer>() } {
            // SAFETY: just checked.
            unsafe { Self::inline(f) }
        } else {
            let f: Box<Signature> = Box::new(f);
            const {
                assert!(size_of::<Box<Signature>>() <= size_of::<Buffer>());
                assert!(align_of::<Box<Signature>>() <= align_of::<Buffer>());
            }
            // SAFETY: just checked.
            unsafe { Self::inline(f) }
        }
    }

    /// # Safety
    /// `F` must fit [`Buffer`] in size and alignment.
    #[inline]
    unsafe fn inline<F>(f: F) -> Self
    where
        F: Fn(&Tensor) -> Result<InputGrads> + Send + Sync + 'static,
    {
        /// # Safety
        /// `data` must hold an `F`.
        unsafe fn call<F: Fn(&Tensor) -> Result<InputGrads>>(
            data: *const Buffer,
            g: &Tensor,
        ) -> Result<InputGrads> {
            // SAFETY: the caller's promise.
            unsafe { (*data.cast::<F>())(g) }
        }
        /// # Safety
        /// `data` must hold an `F`, which is gone afterwards.
        unsafe fn drop<F>(data: *mut Buffer) {
            // SAFETY: the caller's promise.
            unsafe { data.cast::<F>().drop_in_place() }
        }
        let mut data = Buffer::uninit();
        // SAFETY: `F` fits the buffer, the caller promises.
        unsafe { data.as_mut_ptr().cast::<F>().write(f) };
        Self { data: UnsafeCell::new(data), call: call::<F>, drop: drop::<F>, _closure: PhantomData }
    }

    #[inline]
    pub(crate) fn call(&self, g: &Tensor) -> Result<InputGrads> {
        // SAFETY: `data` holds the closure `call` was made for until `self` is dropped.
        unsafe { (self.call)(self.data.get(), g) }
    }
}

impl Drop for BackwardFn {
    fn drop(&mut self) {
        // SAFETY: `data` holds the closure `drop` was made for, and nothing uses it afterwards.
        unsafe { (self.drop)(self.data.get_mut()) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use smallvec::smallvec;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    /// Closures of every size around the limit run, survive moves, and drop what they captured exactly once.
    #[test]
    fn inline_and_boxed_closures_run_and_drop_once() {
        fn check<const N: usize>() {
            let (held, pad) = (Arc::new(2.0f32), [N; N]);
            let f = {
                let held = held.clone();
                move |g: &Tensor| {
                    assert_eq!(pad, [N; N]);
                    Ok(smallvec![Some(g.mul_scalar(*held)?), None])
                }
            };
            assert_eq!(size_of_val(&f), size_of::<usize>() * (N + 1));
            let moved = Some(BackwardFn::new(f));
            let boxed = Box::new(moved);
            for _ in 0..2 {
                let grads = boxed.as_ref().as_ref().unwrap().call(&Tensor::scalar(1.5)).unwrap();
                assert_eq!(grads[0].as_ref().unwrap().item::<f32>().unwrap(), 3.0);
                assert!(grads[1].is_none());
            }
            assert_eq!(Arc::strong_count(&held), 2);
            drop(boxed);
            assert_eq!(Arc::strong_count(&held), 1);
        }
        check::<0>();
        check::<1>();
        check::<{ WORDS - 1 }>();
        check::<WORDS>();
        check::<{ 4 * WORDS }>();
    }

    /// A closure may own state that changes through `&self`, also while several threads run it.
    #[test]
    fn closures_may_own_interior_mutability() {
        let (calls, last) = (AtomicUsize::new(0), Mutex::new(0.0));
        let f = BackwardFn::new(move |g| {
            *last.lock().unwrap() += 1.0;
            let n = calls.fetch_add(1, Ordering::Relaxed) + 1;
            Ok(smallvec![Some(g.mul_scalar(n as f32)?)])
        });
        std::thread::scope(|s| {
            for _ in 0..2 {
                s.spawn(|| f.call(&Tensor::scalar(1.0)).unwrap());
            }
        });
        assert_eq!(f.call(&Tensor::scalar(1.0)).unwrap()[0].as_ref().unwrap().item::<f32>().unwrap(), 3.0);
    }

    #[test]
    fn overaligned_and_empty_closures_run() {
        #[repr(align(64))]
        struct Wide(f32);
        let wide = Wide(3.0);
        let f = BackwardFn::new(move |g| {
            let wide = &wide;
            assert_eq!((&raw const *wide).addr() % 64, 0);
            Ok(smallvec![Some(g.mul_scalar(wide.0)?)])
        });
        let one = Tensor::scalar(1.0);
        assert_eq!(f.call(&one).unwrap()[0].as_ref().unwrap().item::<f32>().unwrap(), 3.0);
        assert!(BackwardFn::new(|_| Ok(smallvec![None])).call(&one).unwrap()[0].is_none());
    }
}
