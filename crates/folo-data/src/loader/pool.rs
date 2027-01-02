//! Bounded batch-buffer recycle pool and disjoint planar-slot allocator for [`super::DataLoader`].

use super::Batch;
use crate::simd::PlanarDst;
use std::mem::ManuallyDrop;
use std::sync::{Arc, Mutex};

/// Maximum number of recycled `u8` batch pixel buffers retained per [`super::DataLoader`] (matches
/// deeper prefetch + GPU staging pipelines without dropping and re-faulting buffers).
const BATCH_POOL_CAP_U8: usize = 8;

/// Maximum number of recycled `f32` batch pixel buffers retained per [`super::DataLoader`] (4× the
/// byte size of `u8`, so kept tighter to bound host RAM).
const BATCH_POOL_CAP_F32: usize = 4;

crate::pub_structs! {
    #[doc = "Bounded recycle pool for `DataLoader` batch pixel buffers (`Vec<u8>` and `Vec<f32>`), avoiding repeated\nmulti-megabyte heap allocations and OS page zero-faults across batches and epochs."]
    #[derive(Default)]
    pub(super) struct BatchBufPool {
        u8s: Mutex<Vec<Vec<u8>>>, f32s: Mutex<Vec<Vec<f32>>>,
        reserve_cap: usize => "Minimum allocation capacity reserved for variable-size multi-scale batches (`0` when fixed size).",
    }
}

impl BatchBufPool {
    crate::short_fns! {
        pub(super) fn new(reserve_cap: usize) -> Self => { BatchBufPool { reserve_cap, ..BatchBufPool::default() } };
        pub(super) fn take_u8(&self, total_elems: usize) -> Vec<u8> => Self::take_vec(&self.u8s, total_elems, self.reserve_cap);
        pub(super) fn take_f32(&self, total_elems: usize) -> Vec<f32> => Self::take_vec(&self.f32s, total_elems, self.reserve_cap);
    }

    fn take_vec<T: Clone + Default>(
        mutex: &Mutex<Vec<Vec<T>>>,
        total_elems: usize,
        reserve_cap: usize,
    ) -> Vec<T> {
        let max_reuse_cap = total_elems.max(reserve_cap).saturating_mul(2);
        let found = {
            let mut pool = mutex.lock().unwrap_or_else(|p| p.into_inner());
            pool.iter()
                .position(|v| v.len() == total_elems)
                .or_else(|| {
                    pool.iter().position(|v| v.capacity() >= total_elems && v.capacity() <= max_reuse_cap)
                })
                .map(|pos| pool.swap_remove(pos))
        };
        match found {
            Some(mut v) => {
                v.truncate(total_elems);
                if v.len() < total_elems {
                    v.resize(total_elems, T::default());
                }
                v
            }
            None => {
                let mut v = Vec::with_capacity(total_elems.max(reserve_cap));
                v.resize(total_elems, T::default());
                v
            }
        }
    }

    crate::short_fns!(fn put_vec<T>(mutex: &Mutex<Vec<Vec<T>>>, v: Vec<T>, cap_limit: usize) => { if v.capacity() == 0 { return; } let mut pool = mutex.lock().unwrap_or_else(|p| p.into_inner()); if pool.len() < cap_limit { pool.push(v); } else if let Some((idx, smallest)) = pool.iter().enumerate().min_by_key(|(_, b)| b.capacity()) && smallest.capacity() < v.capacity() { pool[idx] = v; } };);

    pub(super) fn put_vecs(&self, f32s: Vec<f32>, u8s: Vec<u8>) {
        if !u8s.is_empty() {
            Self::put_vec(&self.u8s, u8s, BATCH_POOL_CAP_U8);
        }
        if !f32s.is_empty() {
            Self::put_vec(&self.f32s, f32s, BATCH_POOL_CAP_F32);
        }
    }
}

crate::pub_structs! {
    #[doc = "Handle for returning consumed [`Batch`] image buffers (`images` / `images_u8`) back to a [`super::DataLoader`]'s\nbounded buffer pool so subsequent batches reuse their backing allocations without OS zero-faulting."]
    #[derive(Clone)]
    pub struct BatchRecycler { pool: Arc<BatchBufPool>, }
}

impl BatchRecycler {
    crate::short_fns! {
        pub(super) fn new(pool: Arc<BatchBufPool>) -> Self => { BatchRecycler { pool } };
        pub fn recycle_u8(&self, v: Vec<u8>) => { if !v.is_empty() { BatchBufPool::put_vec(&self.pool.u8s, v, BATCH_POOL_CAP_U8); } } => "Returns a consumed `u8` batch image buffer to the loader's pool.";
        pub fn recycle_f32(&self, v: Vec<f32>) => { if !v.is_empty() { BatchBufPool::put_vec(&self.pool.f32s, v, BATCH_POOL_CAP_F32); } } => "Returns a consumed `f32` batch image buffer to the loader's pool.";
        pub fn recycle_batch(&self, batch: &mut Batch) => { self.pool.put_vecs(std::mem::take(&mut batch.images), std::mem::take(&mut batch.images_u8)); } => "Releases `batch.images` and `batch.images_u8` into the loader's pool while keeping `shape`, `targets`,\nand `meta`.";
    }
}

crate::pub_structs! {
    struct RawVecParts<T> { ptr: *mut T, len: usize, cap: usize, }
}

impl<T> Clone for RawVecParts<T> {
    crate::short_fns!(fn clone(&self) -> Self => *self;);
}
impl<T> Copy for RawVecParts<T> {}

impl<T> RawVecParts<T> {
    crate::short_fns!(fn from_vec(v: Vec<T>) -> Self => { let mut v = ManuallyDrop::new(v); Self { ptr: v.as_mut_ptr(), len: v.len(), cap: v.capacity() } };);

    /// SAFETY: `self` must come from a live `Vec<T>` and not be used or dropped again.
    unsafe fn into_vec(self) -> Vec<T> {
        unsafe { Vec::from_raw_parts(self.ptr, self.len, self.cap) }
    }

    /// SAFETY: caller guarantees exclusive access to `start..start + len`.
    #[allow(clippy::mut_from_ref)]
    unsafe fn slot_mut(&self, start: usize, len: usize) -> &mut [T] {
        let end = start.checked_add(len).expect("slot end overflow");
        assert!(end <= self.len, "batch slot {start}..{end} exceeds {}", self.len);
        unsafe { std::slice::from_raw_parts_mut(self.ptr.add(start), len) }
    }
}

crate::pub_enums! {
    #[doc = "Owning raw allocation for a batch's planar image buffer (`Vec<u8>` or `Vec<f32>`), split by raw pointer\nprovenance so worker threads write strictly disjoint image slots with zero collator copy."]
    enum RawBatchBuf { U8(RawVecParts<u8>), F32(RawVecParts<f32>), }
}

impl RawBatchBuf {
    crate::short_fns! {
        fn new(total_elems: usize, u8_images: bool, pool: &BatchBufPool) -> Self => { if u8_images { RawBatchBuf::U8(RawVecParts::from_vec(pool.take_u8(total_elems))) } else { RawBatchBuf::F32(RawVecParts::from_vec(pool.take_f32(total_elems))) } };
        fn empty() -> Self => RawBatchBuf::U8(RawVecParts { ptr: std::ptr::NonNull::dangling().as_ptr(), len: 0, cap: 0 });
    }

    fn into_vecs(self) -> (Vec<f32>, Vec<u8>) {
        let this = ManuallyDrop::new(self);
        match *this {
            // SAFETY: `p` came from a live `Vec` of the matching type and `this` will not run `Drop`.
            RawBatchBuf::U8(p) => (Vec::new(), unsafe { p.into_vec() }),
            RawBatchBuf::F32(p) => (unsafe { p.into_vec() }, Vec::new()),
        }
    }
}

impl Drop for RawBatchBuf {
    crate::short_fns!(fn drop(&mut self) => { drop(std::mem::replace(self, Self::empty()).into_vecs()); };);
}

crate::pub_structs! {
    pub(super) struct BatchAlloc { buf: RawBatchBuf, pool: Arc<BatchBufPool>, size: [u32; 2], slot_elems: usize, plane: usize, }
}

impl BatchAlloc {
    pub(super) fn new(len: usize, size: [u32; 2], u8_images: bool, pool: Arc<BatchBufPool>) -> Self {
        let [w, h] = [size[0] as usize, size[1] as usize];
        let plane = w.checked_mul(h).expect("image size overflow");
        let slot_elems = plane.checked_mul(3).expect("slot size overflow");
        let total_elems = len.checked_mul(slot_elems).expect("batch size overflow");
        let elem_bytes = if u8_images { size_of::<u8>() } else { size_of::<f32>() };
        assert!(
            total_elems.checked_mul(elem_bytes).is_some_and(|b| b <= isize::MAX as usize),
            "batch buffer exceeds isize::MAX bytes"
        );
        let buf = RawBatchBuf::new(total_elems, u8_images, &pool);
        BatchAlloc { buf, pool, size, slot_elems, plane }
    }

    crate::short_fns! {
        #[inline] pub(super) fn size(&self) -> [u32; 2] => self.size;
        pub(super) fn into_vecs(mut self) -> (Vec<f32>, Vec<u8>) => std::mem::replace(&mut self.buf, RawBatchBuf::empty()).into_vecs();
    }
}

impl Drop for BatchAlloc {
    crate::short_fns!(fn drop(&mut self) => { let (f32s, u8s) = std::mem::replace(&mut self.buf, RawBatchBuf::empty()).into_vecs(); self.pool.put_vecs(f32s, u8s); };);
}

// SAFETY: `BatchAlloc` never reallocates; every `Slot` receives a unique `slot_idx` from `Gate::claim`
// and creates `&mut [T]` strictly over `[slot_idx * slot_elems .. (slot_idx + 1) * slot_elems)`. `into_vecs` and
// `Drop` run only when the `Arc<BatchAlloc>` refcount drops to 1 / 0 (zero remaining `Slot`s).
unsafe impl Send for BatchAlloc {}
unsafe impl Sync for BatchAlloc {}

crate::pub_structs! {
    /// Exclusive write handle to one image's planar `[3, h, w]` slice inside a shared [`BatchAlloc`].
    pub(super) struct Slot { alloc: Arc<BatchAlloc>, slot_idx: usize, }
}

impl Slot {
    crate::short_fns! {
        pub(super) fn new(alloc: Arc<BatchAlloc>, slot_idx: usize) -> Self => { Slot { alloc, slot_idx } };
        #[inline] pub(super) fn size(&self) -> [u32; 2] => self.alloc.size;
        pub(super) fn into_alloc(self) -> Arc<BatchAlloc> => self.alloc;
    }

    pub(super) fn planar_dst(&mut self) -> PlanarDst<'_> {
        let start = self.slot_idx.checked_mul(self.alloc.slot_elems).expect("slot offset overflow");
        let (len, plane) = (self.alloc.slot_elems, self.alloc.plane);
        match &self.alloc.buf {
            // SAFETY: `slot_idx` is unique to this `Slot` and `&mut self` prevents self-aliasing.
            RawBatchBuf::U8(p) => PlanarDst::from_u8(unsafe { p.slot_mut(start, len) }, plane),
            RawBatchBuf::F32(p) => PlanarDst::from_f32_div255(unsafe { p.slot_mut(start, len) }, plane),
        }
    }
}
