//! Low-contention atomic work gate and sharded batch-allocation ring for [`super::DataLoader`].
//!
//! Workers claim sample positions lock-free via atomic compare-and-swap against the collator's
//! `done + window` watermark, touching the wait mutex/condvar only when stalled at the window limit
//! or shutting down. Batch pixel buffers are published per-batch inside a power-of-two sharded ring
//! (`batch_ring[batch_idx & mask]`) and cleared by the collator right before `finish_batch` takes
//! sole ownership of the `Arc<BatchAlloc>`.

use super::Shared;
use super::canvas::Canvases;
use super::pool::{BatchAlloc, Slot};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

type BatchCell = Arc<OnceLock<Arc<BatchAlloc>>>;
type BatchRingEntry = Mutex<Option<(usize, BatchCell)>>;

/// Cache-line padded atomic counter to avoid false sharing between worker claim cursors and
/// collator completion watermarks on high-core-count CPUs.
#[repr(align(64))]
struct CachePaddedAtomic(AtomicUsize);

impl CachePaddedAtomic {
    const fn new(v: usize) -> Self {
        Self(AtomicUsize::new(v))
    }
}

pub(super) struct Gate {
    next: CachePaddedAtomic,
    done: CachePaddedAtomic,
    waiters: CachePaddedAtomic,
    stop: AtomicBool,
    wait_mu: Mutex<()>,
    wait_cv: Condvar,
    batch_ring: Box<[BatchRingEntry]>,
    batch_mask: usize,
    shared: Arc<Shared>,
    order: Arc<Vec<usize>>,
    total: usize,
    window: usize,
    epoch: u32,
}

impl Gate {
    pub(super) fn new(shared: Arc<Shared>, order: Arc<Vec<usize>>, window: usize, epoch: u32) -> Self {
        let total = order.len();
        let by_image = matches!(shared.canvases, Some(Canvases::ByImage(_)));
        let (batch_ring, batch_mask) = if by_image {
            (Box::from([]), 0)
        } else {
            let bs = shared.cfg.batch_size;
            // At most `ceil(window / bs) + 1` batches can overlap in `[done, done + window)`, plus one
            // spare slot so the batch being cleared never aliases a newly claimed batch.
            let cap = ((window.saturating_sub(1)) / bs + 2).next_power_of_two().max(2);
            let ring: Vec<_> = (0..cap).map(|_| Mutex::new(None)).collect();
            (ring.into_boxed_slice(), cap - 1)
        };
        Gate {
            next: CachePaddedAtomic::new(0),
            done: CachePaddedAtomic::new(0),
            waiters: CachePaddedAtomic::new(0),
            stop: AtomicBool::new(false),
            wait_mu: Mutex::new(()),
            wait_cv: Condvar::new(),
            batch_ring,
            batch_mask,
            shared,
            order,
            total,
            window,
            epoch,
        }
    }

    /// Claims the next sample position `pos` (lock-free while inside `done + window`) and returns its
    /// disjoint planar [`Slot`] (or `None` in image-selected canvas mode where the worker allocates
    /// after decoding).
    pub(super) fn claim(&self) -> Option<(usize, Option<Slot>)> {
        let pos = self.claim_pos()?;
        if self.batch_ring.is_empty() {
            return Some((pos, None));
        }
        let bs = self.shared.cfg.batch_size;
        let b = pos / bs;
        let slot_idx = pos - b * bs;
        let lo = b * bs;
        let batch_len = bs.min(self.total - lo);
        let cell = {
            let mut entry = self.batch_ring[b & self.batch_mask].lock().unwrap_or_else(|p| p.into_inner());
            if let Some((old_b, ref existing)) = *entry {
                debug_assert_eq!(old_b, b, "batch ring slot collision: {old_b} vs {b}");
                existing.clone()
            } else {
                let c = Arc::new(OnceLock::new());
                *entry = Some((b, c.clone()));
                c
            }
        };
        if self.stop.load(Ordering::Acquire) {
            return None;
        }
        let alloc = cell
            .get_or_init(|| {
                let wh = self.shared.batch_wh(self.epoch, b, &self.order[lo..lo + batch_len]);
                Arc::new(BatchAlloc::new(
                    batch_len,
                    wh,
                    self.shared.cfg.u8_images,
                    self.shared.batch_pool.clone(),
                ))
            })
            .clone();
        drop(cell);
        Some((pos, Some(Slot::new(alloc, slot_idx))))
    }

    fn claim_pos(&self) -> Option<usize> {
        loop {
            if self.stop.load(Ordering::Acquire) {
                return None;
            }
            let cur = self.next.0.load(Ordering::Relaxed);
            if cur >= self.total {
                return None;
            }
            let done = self.done.0.load(Ordering::Acquire);
            if cur < done.saturating_add(self.window) {
                if self
                    .next
                    .0
                    .compare_exchange_weak(cur, cur + 1, Ordering::AcqRel, Ordering::Relaxed)
                    .is_ok()
                {
                    return Some(cur);
                }
                std::hint::spin_loop();
                continue;
            }
            // Slow path: window is full; park until the collator advances `done` or shuts down.
            let mut guard = self.wait_mu.lock().unwrap_or_else(|p| p.into_inner());
            self.waiters.0.fetch_add(1, Ordering::SeqCst);
            let done_now = self.done.0.load(Ordering::SeqCst);
            let next_now = self.next.0.load(Ordering::Acquire);
            if self.stop.load(Ordering::Acquire) || next_now >= self.total {
                self.waiters.0.fetch_sub(1, Ordering::SeqCst);
                return None;
            }
            if next_now < done_now.saturating_add(self.window) {
                self.waiters.0.fetch_sub(1, Ordering::SeqCst);
                drop(guard);
                continue;
            }
            guard = self.wait_cv.wait(guard).unwrap_or_else(|p| p.into_inner());
            self.waiters.0.fetch_sub(1, Ordering::SeqCst);
            drop(guard);
        }
    }

    /// Drops the ring's reference to batch `b`'s allocation cell once all its samples have arrived at
    /// the collator, so `finish_batch` can reclaim sole ownership via `Arc::into_inner`.
    pub(super) fn clear_batch(&self, b: usize) {
        if self.batch_ring.is_empty() {
            return;
        }
        let mut entry = self.batch_ring[b & self.batch_mask].lock().unwrap_or_else(|p| p.into_inner());
        if matches!(*entry, Some((old_b, _)) if old_b == b) {
            *entry = None;
        }
    }

    /// Drops all remaining batch cells after every worker and the collator have exited the epoch.
    pub(super) fn clear_all(&self) {
        for slot in &self.batch_ring {
            *slot.lock().unwrap_or_else(|p| p.into_inner()) = None;
        }
    }

    /// Advances the collator's completed-sample watermark, waking parked workers only if any are sleeping.
    pub(super) fn advance(&self, done: usize) {
        self.done.0.store(done, Ordering::SeqCst);
        if self.waiters.0.load(Ordering::SeqCst) > 0 {
            let _guard = self.wait_mu.lock().unwrap_or_else(|p| p.into_inner());
            self.wait_cv.notify_all();
        }
    }

    /// Signals all workers to stop claiming new positions and wakes any parked waiters.
    pub(super) fn shutdown(&self) {
        self.stop.store(true, Ordering::SeqCst);
        let _guard = self.wait_mu.lock().unwrap_or_else(|p| p.into_inner());
        self.wait_cv.notify_all();
    }
}
