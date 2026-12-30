//! [`Shared`]: an [`Arc`] that keeps its allocation for the next value.
//!
//! A training step makes and drops thousands of tensors, storage cells and graph nodes, each a few hundred bytes. The
//! last handle to drop empties the allocation and puts it on a free list of its own thread, where the next
//! [`Shared::new`] finds it, still in cache, without a call to the allocator.
//!
//! Lists are per thread and never shrink. If one thread makes the values and another always drops them, the allocations
//! gather on the second one, up to [`MAX_FREE`] per type, and the first one goes to the allocator as without a list.

use std::cell::RefCell;
use std::mem::ManuallyDrop;
use std::ops::Deref;
use std::sync::atomic::{Ordering, fence};
use std::sync::{Arc, Weak};
use std::thread::LocalKey;

/// Allocations a thread keeps per type, enough for the graph of a large training step. A list only grows to the number
/// of values that were alive at once, so most threads stay far below it.
const MAX_FREE: usize = 4096;

/// Emptied allocations of one type on one thread, the last one freed on top.
pub(crate) struct FreeList<T>(RefCell<Vec<Arc<Option<T>>>>);

impl<T> FreeList<T> {
    pub(crate) const fn new() -> Self {
        Self(RefCell::new(Vec::new()))
    }
}

/// A type that [`Shared`] can hold, with the free list of its allocations.
pub(crate) trait Recycle: Sized + 'static {
    /// Whether values may have [`WeakShared`] handles. Without them the strong count alone tells that a handle is the
    /// last one, which saves a locked instruction per drop.
    const WEAK: bool;
    fn free_list() -> &'static LocalKey<FreeList<Self>>;
}

/// Implement [`Recycle`] with a thread-local free list: `recycle!(T)`, or `recycle!(T, weak)` for weak handles.
macro_rules! recycle {
    ($t:ty) => {
        $crate::shared::recycle!(@ $t, false);
    };
    ($t:ty, weak) => {
        $crate::shared::recycle!(@ $t, true);
    };
    (@ $t:ty, $weak:literal) => {
        impl $crate::shared::Recycle for $t {
            const WEAK: bool = $weak;
            fn free_list() -> &'static std::thread::LocalKey<$crate::shared::FreeList<Self>> {
                thread_local! {
                    static FREE: $crate::shared::FreeList<$t> = const { $crate::shared::FreeList::new() };
                }
                &FREE
            }
        }
    };
}
pub(crate) use recycle;

/// A reference-counted handle like [`Arc`], whose allocation is reused (see the [module docs](self)).
///
/// Invariant: the slot is `Some` while any `Shared` handle to it exists. Only [`Shared::into_inner`] and the drop of the
/// last handle empty it, and both need unique access.
pub(crate) struct Shared<T: Recycle>(ManuallyDrop<Arc<Option<T>>>);

impl<T: Recycle> Shared<T> {
    #[inline]
    pub(crate) fn new(value: T) -> Self {
        // Fails only while the thread shuts down.
        let free = T::free_list().try_with(|l| l.0.borrow_mut().pop()).ok().flatten();
        let arc = match free {
            Some(arc) => {
                debug_assert!(arc.is_none() && Arc::strong_count(&arc) == 1 && Arc::weak_count(&arc) == 0);
                // SAFETY: `keep` only takes allocations that `unique_slot` found no other handle to, and they cannot
                // get one on the free list. The slot is `None`, so nothing is overwritten that needs a drop.
                unsafe { Arc::as_ptr(&arc).cast_mut().write(Some(value)) };
                arc
            }
            None => Arc::new(Some(value)),
        };
        Self(ManuallyDrop::new(arc))
    }

    /// The value, if this was the last handle. Of handles dropped at the same time on several threads, exactly one
    /// gets it.
    #[inline]
    pub(crate) fn into_inner(self) -> Option<T> {
        let mut this = ManuallyDrop::new(self);
        // SAFETY: `this` is never dropped and not used again.
        let mut arc = unsafe { ManuallyDrop::take(&mut this.0) };
        match Self::unique_slot(&mut arc) {
            Some(slot) => {
                let value = slot.take();
                Self::keep(arc);
                value
            }
            None => Arc::into_inner(arc).flatten(),
        }
    }

    /// The slot of `arc` if no other handle, strong or weak, can reach it.
    #[inline]
    fn unique_slot(arc: &mut Arc<Option<T>>) -> Option<&mut Option<T>> {
        // Shared handles are the common case and need no more than a load to tell.
        if Arc::strong_count(arc) != 1 {
            return None;
        }
        if T::WEAK {
            return Arc::get_mut(arc);
        }
        // Pairs with the release decrement of a handle dropped on another thread: what that thread did with the value
        // happens before this one changes it.
        fence(Ordering::Acquire);
        // SAFETY: `arc` is the only strong handle and is borrowed mutably. More could only come from a weak handle, and
        // `downgrade`, the one way to make those, does not compile for this type.
        Some(unsafe { &mut *Arc::as_ptr(arc).cast_mut() })
    }

    /// Put an emptied, unshared allocation on this thread's free list, or free it if the list is full.
    #[inline]
    fn keep(arc: Arc<Option<T>>) {
        debug_assert!(arc.is_none());
        let _ = T::free_list().try_with(|l| {
            let mut free = l.0.borrow_mut();
            if free.len() < MAX_FREE {
                free.push(arc);
            }
        });
    }

    /// The value, mutably, if there is no other handle, strong or weak.
    #[inline]
    pub(crate) fn get_mut(this: &mut Self) -> Option<&mut T> {
        Self::unique_slot(&mut this.0)?.as_mut()
    }

    #[inline]
    pub(crate) fn strong_count(this: &Self) -> usize {
        Arc::strong_count(&this.0)
    }

    #[inline]
    pub(crate) fn ptr_eq(a: &Self, b: &Self) -> bool {
        Arc::ptr_eq(&a.0, &b.0)
    }

    /// Address of the value: distinct from that of every other live value of this type.
    #[inline]
    pub(crate) fn as_ptr(this: &Self) -> *const T {
        std::ptr::from_ref(&**this)
    }

    #[inline]
    pub(crate) fn downgrade(this: &Self) -> WeakShared<T> {
        const { assert!(T::WEAK, "declare the type with `recycle!(T, weak)`") };
        WeakShared(Arc::downgrade(&this.0))
    }
}

impl<T: Recycle> Clone for Shared<T> {
    #[inline]
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}

impl<T: Recycle> Deref for Shared<T> {
    type Target = T;
    #[inline]
    fn deref(&self) -> &T {
        debug_assert!(self.0.is_some());
        // SAFETY: the slot is `Some` while a handle exists (see the type's invariant), and `self` is one.
        unsafe { (**self.0).as_ref().unwrap_unchecked() }
    }
}

impl<T: Recycle> AsRef<T> for Shared<T> {
    #[inline]
    fn as_ref(&self) -> &T {
        self
    }
}

impl<T: Recycle> Drop for Shared<T> {
    #[inline]
    fn drop(&mut self) {
        // SAFETY: `self` is being dropped, so the field is not used again.
        let mut arc = unsafe { ManuallyDrop::take(&mut self.0) };
        match Self::unique_slot(&mut arc) {
            Some(slot) => {
                // Runs before the free list is borrowed: dropping a value may drop and make others. If that panics,
                // the assignment still empties the slot, so `arc` does not drop the value again.
                *slot = None;
                Self::keep(arc);
            }
            None => drop(arc),
        }
    }
}

/// A handle that does not keep the value of a [`Shared`] alive.
pub(crate) struct WeakShared<T: Recycle>(Weak<Option<T>>);

impl<T: Recycle> WeakShared<T> {
    /// A handle to nothing.
    pub(crate) const fn new() -> Self {
        Self(Weak::new())
    }

    /// A strong handle, unless the last one is gone. An allocation with weak handles is never reused, so this is the
    /// value the handle was made for.
    #[inline]
    pub(crate) fn upgrade(&self) -> Option<Shared<T>> {
        self.0.upgrade().map(|arc| Shared(ManuallyDrop::new(arc)))
    }

    /// Weak handles to this value, or 0 once it is gone.
    #[inline]
    pub(crate) fn weak_count(&self) -> usize {
        Weak::weak_count(&self.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;
    use std::sync::atomic::AtomicUsize;

    /// Counts drops. `Counted<true>` may have weak handles.
    struct Counted<const WEAK: bool>(&'static AtomicUsize, u64);
    recycle!(Counted<false>);
    recycle!(Counted<true>, weak);
    impl<const WEAK: bool> Drop for Counted<WEAK> {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn free<T: Recycle>() -> usize {
        T::free_list().with(|l| l.0.borrow().len())
    }

    fn check_reuse<const WEAK: bool>(drops: &'static AtomicUsize)
    where
        Counted<WEAK>: Recycle,
    {
        let count = || (drops.load(Ordering::Relaxed), free::<Counted<WEAK>>());
        let a = Shared::new(Counted::<WEAK>(drops, 1));
        let (at, b) = (Shared::as_ptr(&a), a.clone());
        assert!(Shared::ptr_eq(&a, &b) && Shared::strong_count(&a) == 2);
        drop(a);
        assert_eq!((count(), b.1), ((0, 0), 1));
        drop(b);
        assert_eq!(count(), (1, 1));

        let mut c = Shared::new(Counted::<WEAK>(drops, 2));
        assert_eq!((Shared::as_ptr(&c), count(), c.1), (at, (1, 0), 2));
        Shared::get_mut(&mut c).expect("only handle").1 = 3;
        let d = c.clone();
        assert!(Shared::get_mut(&mut c).is_none() && d.into_inner().is_none());
        let value = c.into_inner().expect("last handle");
        assert_eq!((count(), value.1), ((1, 1), 3));
        drop(value);
        assert_eq!(count(), (2, 1));
    }

    #[test]
    fn allocations_are_reused_only_when_nothing_can_reach_them() {
        static DROPS: [AtomicUsize; 3] = [const { AtomicUsize::new(0) }; 3];
        check_reuse::<false>(&DROPS[0]);
        check_reuse::<true>(&DROPS[1]);

        // A weak handle keeps the allocation out of the list, so it can never see another value.
        let count = || (DROPS[2].load(Ordering::Relaxed), free::<Counted<true>>());
        let mut c = Shared::new(Counted::<true>(&DROPS[2], 3));
        let weak = Shared::downgrade(&c);
        assert!(Shared::get_mut(&mut c).is_none() && weak.weak_count() == 1);
        assert_eq!(weak.upgrade().map(|c| c.1), Some(3));
        drop(c);
        assert_eq!(count(), (1, 0));
        let d = Shared::new(Counted::<true>(&DROPS[2], 4));
        assert!(weak.upgrade().is_none() && weak.weak_count() == 0);
        assert!(WeakShared::<Counted<true>>::new().upgrade().is_none());
        drop(d);
        assert_eq!(count(), (2, 1));
    }

    /// Give up handles to one value on several threads at once, and check that exactly one gets it.
    fn check_race<T: Recycle + Send + Sync>(
        rounds: usize,
        value: impl Fn() -> T,
        third: impl Fn(&Shared<T>) -> Box<dyn FnOnce() -> Option<Shared<T>> + Send>,
    ) {
        for _ in 0..rounds {
            let (a, start) = (Shared::new(value()), Barrier::new(3));
            let (b, c) = (a.clone(), third(&a));
            let got: usize = std::thread::scope(|s| {
                let run = |handle: Box<dyn FnOnce() -> Option<Shared<T>> + Send>| {
                    let start = &start;
                    s.spawn(move || {
                        start.wait();
                        usize::from(handle().and_then(Shared::into_inner).is_some())
                    })
                };
                [run(Box::new(|| Some(a))), run(Box::new(|| Some(b))), run(c)]
                    .into_iter()
                    .map(|t| t.join().unwrap())
                    .sum()
            });
            assert_eq!(got, 1);
        }
    }

    #[test]
    fn one_of_several_threads_gets_the_value() {
        static DROPS: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];
        const ROUNDS: usize = if cfg!(miri) { 20 } else { 300 };
        check_race(
            ROUNDS,
            || Counted::<false>(&DROPS[0], 7),
            |a| {
                let c = a.clone();
                Box::new(move || Some(c))
            },
        );
        check_race(
            ROUNDS,
            || Counted::<true>(&DROPS[1], 7),
            |a| {
                let weak = Shared::downgrade(a);
                Box::new(move || weak.upgrade())
            },
        );
        assert!(DROPS.iter().all(|d| d.load(Ordering::Relaxed) == ROUNDS));
    }

    #[test]
    fn a_drop_that_panics_runs_once() {
        struct Bomb(#[expect(dead_code, reason = "a second drop would free it again")] Box<u8>);
        recycle!(Bomb);
        impl Drop for Bomb {
            fn drop(&mut self) {
                DROPS.fetch_add(1, Ordering::Relaxed);
                panic!("bomb");
            }
        }
        static DROPS: AtomicUsize = AtomicUsize::new(0);
        let bomb = Shared::new(Bomb(Box::new(1)));
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(bomb))).is_err());
        assert_eq!((DROPS.load(Ordering::Relaxed), free::<Bomb>()), (1, 0));
    }

    #[test]
    fn dropping_a_value_may_make_and_drop_others() {
        struct Chain {
            _next: Option<Shared<Chain>>,
        }
        recycle!(Chain);
        impl Drop for Chain {
            fn drop(&mut self) {
                drop(Shared::new(Link));
            }
        }
        struct Link;
        recycle!(Link);
        impl Drop for Link {
            fn drop(&mut self) {
                drop(Shared::new(Counted::<false>(&DROPS, 0)));
            }
        }
        static DROPS: AtomicUsize = AtomicUsize::new(0);
        drop((0..10).fold(None, |_next, _| Some(Shared::new(Chain { _next }))));
        assert_eq!((DROPS.load(Ordering::Relaxed), free::<Chain>()), (10, 10));
    }
}
