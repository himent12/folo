//! A two-level cache of large `f32` buffers: per-thread batched-credit [`Slot`] magazines in front of a
//! shared [`Pool`].
//!
//! Storages of at least [`MIN_POOLED`] floats are recycled on drop and reused for exact-length requests. The shared
//! pool keeps no more free buffers of a length than were once asked for and missing, so that weights and pictures
//! that did not come from the cache don't pile up in it.
//! Each thread's [`Slot`] acquires byte-budget credit in batches ([`CREDIT_CHUNK`]) from the global
//! `tls_credit` / `total_credit` counters so hot TLS `take` and `recycle` hits within the thread's credit
//! window execute with **zero** global atomic RMWs (only read-only shared loads of `epoch` and `limit`, plus
//! a thread-private `live_bytes` store on its own cache line). When the shared pool is full, lengths unused
//! for `max(STALE_LIMITS * limit, 2 * max_idle)` bytes of returned traffic are evicted; empty records unused
//! for `FORGET_LIMITS * limit` are forgotten, or for `LENT_LIMITS * limit` while buffers of them are still lent.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, Weak};

use rayon::prelude::*;

/// Buffers shorter than this (in floats, 16 KiB) bypass the pool.
pub(crate) const MIN_POOLED: usize = 1 << 12;

const TLS_MAX_BUFS: usize = 8;
const TLS_MAX_BUF_BYTES: usize = 4 << 20;
const TLS_MAX_BYTES: usize = 16 << 20;
/// Batch size for per-thread global budget credit reservations (1 MiB).
const CREDIT_CHUNK: usize = 1 << 20;
const STALE_LIMITS: u64 = 2;
const FORGET_LIMITS: u64 = 16;
/// Ends the records of buffers that never come back. A buffer that does come back later is missing once more.
const LENT_LIMITS: u64 = 1024;

#[inline]
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

#[inline]
fn limits(k: u64, limit: usize) -> u64 {
    k.saturating_mul(limit as u64)
}

fn try_reserve_atomic(counter: &AtomicUsize, add: usize, cap: usize) -> bool {
    let mut cur = counter.load(Ordering::Relaxed);
    loop {
        let Some(next) = cur.checked_add(add) else { return false };
        if next > cap {
            return false;
        }
        match counter.compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Relaxed) {
            Ok(_) => return true,
            Err(actual) => cur = actual,
        }
    }
}

struct Class {
    bufs: Vec<Vec<f32>>,
    used: u64,
    /// The longest time without use. `None` until the first buffer comes back: the time that it was in use is not idle.
    idle: Option<u64>,
    /// Requests that found no free buffer, minus the buffers that the cache dropped since. A buffer that never comes
    /// back stays counted: one moved out as a `Vec`, or lost with the magazine of a thread that ended.
    lacked: usize,
}

impl Class {
    fn new(traffic: u64) -> Self {
        Class { bufs: Vec::new(), used: traffic, idle: None, lacked: 0 }
    }

    fn touch(&mut self, traffic: u64) {
        self.idle = self.idle.map(|idle| idle.max(traffic - self.used));
        self.used = traffic;
    }

    fn stale_at(&self, age: u64) -> u64 {
        self.used.saturating_add(age.max(self.idle.unwrap_or(0).saturating_mul(2)))
    }

    /// Whether the pool has to keep a buffer that comes back now.
    fn wants(&self) -> bool {
        self.bufs.len() < self.lacked
    }
}

#[derive(Default)]
struct Pool {
    free: HashMap<usize, Class>,
    bytes: usize,
    traffic: u64,
    next_stale: u64,
    next_forget: u64,
    #[cfg(test)]
    scans: usize,
}

impl Pool {
    fn take(&mut self, n: usize) -> Option<Vec<f32>> {
        let c = self.free.entry(n).or_insert_with(|| Class::new(self.traffic));
        c.touch(self.traffic);
        let Some(v) = c.bufs.pop() else {
            c.lacked += 1;
            return None;
        };
        self.bytes -= n * 4;
        Some(v)
    }

    #[cfg(test)]
    fn put(&mut self, v: Vec<f32>, limit: usize) -> Vec<Vec<f32>> {
        self.put_with_budget(v, limit, None)
    }

    fn accepts(&self, n: usize, limit: usize) -> bool {
        n * 4 <= limit && self.free.get(&n).is_some_and(Class::wants)
    }

    /// Count buffers that the magazines lost. They don't come back. One from outside looks the same here. Then a buffer
    /// of its length that is still lent can be turned away when it comes back, and is missing once more.
    fn lost(&mut self, bufs: &[Vec<f32>]) {
        for v in bufs {
            if let Some(c) = self.free.get_mut(&v.len()).filter(|c| c.wants()) {
                c.lacked -= 1;
            }
        }
    }

    /// Keep `v` if its length was missing and it fits under `limit` bytes (optionally reserving against shared
    /// `total_credit`), evicting stale lengths if needed; returns buffers leaving the cache for the caller to drop
    /// outside the lock.
    fn put_with_budget(
        &mut self,
        v: Vec<f32>,
        limit: usize,
        total_credit: Option<&AtomicUsize>,
    ) -> Vec<Vec<f32>> {
        let (n, bytes) = (v.len(), v.len() * 4);
        let Some(c) = self.free.get_mut(&n).filter(|c| bytes <= limit && c.wants()) else {
            return vec![v];
        };
        self.traffic += bytes as u64;
        let traffic = self.traffic;
        c.touch(traffic);
        c.idle.get_or_insert(0);
        if traffic >= self.next_forget {
            self.forget(limit);
        }
        let mut out = Vec::new();
        let reserved = match total_credit {
            Some(tb) => {
                try_reserve_atomic(tb, bytes, limit) || {
                    let before = self.bytes;
                    self.evict_stale(limit, &mut out);
                    let evicted = before - self.bytes;
                    if evicted > 0 {
                        tb.fetch_sub(evicted, Ordering::AcqRel);
                    }
                    try_reserve_atomic(tb, bytes, limit)
                }
            }
            None => {
                if self.bytes + bytes > limit {
                    self.evict_stale(limit, &mut out);
                }
                self.bytes + bytes <= limit
            }
        };
        let c = self.free.get_mut(&n).expect("touched above");
        if !reserved {
            c.lacked -= 1;
            out.push(v);
            return out;
        }
        self.bytes += bytes;
        c.bufs.push(v);
        out
    }

    fn evict_stale(&mut self, limit: usize, out: &mut Vec<Vec<f32>>) {
        if self.traffic < self.next_stale {
            return;
        }
        #[cfg(test)]
        {
            self.scans += 1;
        }
        let age = limits(STALE_LIMITS, limit);
        let (traffic, mut soonest, mut freed) = (self.traffic, self.traffic.saturating_add(age), 0usize);
        for (&n, c) in self.free.iter_mut().filter(|(_, c)| !c.bufs.is_empty()) {
            let at = c.stale_at(age);
            if at <= traffic {
                freed += n * 4 * c.bufs.len();
                c.lacked -= c.bufs.len();
                out.append(&mut c.bufs);
            } else {
                soonest = soonest.min(at);
            }
        }
        (self.bytes, self.next_stale) = (self.bytes - freed, soonest);
    }

    fn forget(&mut self, limit: usize) {
        let (traffic, age) = (self.traffic, limits(STALE_LIMITS, limit));
        let unused = |c: &Class, k| c.used.saturating_add(limits(k, limit)) <= traffic;
        self.free.retain(|_, c| {
            if !c.bufs.is_empty() || !unused(c, FORGET_LIMITS) || c.stale_at(age) > traffic {
                return true;
            }
            c.idle = None;
            c.lacked > 0 && !unused(c, LENT_LIMITS)
        });
        self.next_forget = traffic.saturating_add(limit as u64);
    }

    #[cfg(test)]
    fn set_limit(&mut self, bytes: usize) {
        drop(self.set_limit_evict(bytes, self.bytes));
    }

    fn set_limit_evict(&mut self, bytes: usize, total_credit: usize) -> HashMap<usize, Class> {
        let evicted = if self.bytes > bytes || total_credit > bytes {
            self.bytes = 0;
            std::mem::take(&mut self.free)
        } else {
            // A lent buffer that is too large now is turned away when it comes back, so its count ends here.
            self.free.retain(|n, _| n * 4 <= bytes);
            HashMap::new()
        };
        (self.next_stale, self.next_forget) = (0, 0);
        evicted
    }
}

/// One thread's L1 magazine of recently recycled buffers (oldest at front, newest at back), backed by a
/// batched byte-budget `credit` (`0 <= bytes <= credit <= per_thread_cap`).
struct Slot {
    bufs: Vec<Vec<f32>>,
    bytes: usize,
    credit: usize,
    epoch: u64,
    last_limit: usize,
    tls_credit: &'static AtomicUsize,
    total_credit: &'static AtomicUsize,
}

/// Cache-line-isolated per-thread magazine handle: `live_bytes` sits on the thread's own cache line so hot
/// TLS `take`/`recycle` hits never touch global atomic counters.
#[repr(align(64))]
struct SlotEntry {
    live_bytes: AtomicUsize,
    slot: Mutex<Slot>,
}

impl Slot {
    fn new(tls_credit: &'static AtomicUsize, total_credit: &'static AtomicUsize) -> Self {
        Slot { bufs: Vec::new(), bytes: 0, credit: 0, epoch: 0, last_limit: 0, tls_credit, total_credit }
    }

    fn release_credit(&mut self, amount: usize) {
        if amount > 0 {
            self.credit -= amount;
            self.tls_credit.fetch_sub(amount, Ordering::AcqRel);
            self.total_credit.fetch_sub(amount, Ordering::AcqRel);
        }
    }

    fn ensure_credit(
        &mut self,
        add_bytes: usize,
        per_thread_cap: usize,
        tls_global_cap: usize,
        limit: usize,
    ) -> bool {
        if self.bytes + add_bytes <= self.credit {
            return true;
        }
        let need = (self.bytes + add_bytes) - self.credit;
        let max_add = per_thread_cap.saturating_sub(self.credit);
        if need > max_add {
            return false;
        }
        let batch_chunk = (per_thread_cap / 4).min(CREDIT_CHUNK);
        let want = need.max(batch_chunk).min(max_add);
        let try_grant = |g: usize| -> bool {
            if !try_reserve_atomic(self.tls_credit, g, tls_global_cap) {
                return false;
            }
            if !try_reserve_atomic(self.total_credit, g, limit) {
                self.tls_credit.fetch_sub(g, Ordering::AcqRel);
                return false;
            }
            true
        };
        if try_grant(want) {
            self.credit += want;
            return true;
        }
        if want > need && try_grant(need) {
            self.credit += need;
            return true;
        }
        false
    }

    fn sync_epoch(&mut self, cur_epoch: u64, out: &mut Vec<Vec<f32>>, live: &AtomicUsize) {
        if self.epoch < cur_epoch {
            self.drain_into(out, live);
            self.epoch = cur_epoch;
        }
    }

    fn take(&mut self, n: usize, live: &AtomicUsize) -> Option<Vec<f32>> {
        let idx = self.bufs.iter().rposition(|b| b.len() == n)?;
        let (v, bytes) = (self.bufs.remove(idx), n * 4);
        self.bytes -= bytes;
        live.store(self.bytes, Ordering::Release);
        Some(v)
    }

    fn drain_into(&mut self, out: &mut Vec<Vec<f32>>, live: &AtomicUsize) {
        self.bytes = 0;
        live.store(0, Ordering::Release);
        let credit = self.credit;
        self.release_credit(credit);
        out.append(&mut self.bufs);
    }

    fn reclaim_idle(&mut self) {
        let idle = self.credit.saturating_sub(self.bytes);
        self.release_credit(idle);
    }

    fn put(
        &mut self,
        v: Vec<f32>,
        limit: usize,
        spill: &mut Vec<Vec<f32>>,
        live: &AtomicUsize,
    ) -> Option<Vec<f32>> {
        let (bytes, tls_global_cap) = (v.len() * 4, limit / 2);
        let per_thread_cap = TLS_MAX_BYTES.min(tls_global_cap);
        if bytes > TLS_MAX_BUF_BYTES || bytes > per_thread_cap {
            return Some(v);
        }
        while !self.bufs.is_empty()
            && (self.bufs.len() >= TLS_MAX_BUFS || self.bytes + bytes > per_thread_cap)
        {
            let old = self.bufs.remove(0);
            self.bytes -= old.len() * 4;
            spill.push(old);
        }
        let cap_floor = per_thread_cap.max(self.bytes);
        if self.credit > cap_floor {
            let excess = self.credit - cap_floor;
            self.release_credit(excess);
        }
        if !self.ensure_credit(bytes, per_thread_cap, tls_global_cap, limit) {
            live.store(self.bytes, Ordering::Release);
            return Some(v);
        }
        self.bytes += bytes;
        self.last_limit = self.last_limit.max(limit);
        if self.bufs.capacity() == 0 {
            self.bufs.reserve_exact(TLS_MAX_BUFS);
        }
        self.bufs.push(v);
        live.store(self.bytes, Ordering::Release);
        None
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        let credit = self.credit;
        self.bytes = 0;
        self.release_credit(credit);
    }
}

struct PoolState {
    pool: Option<Pool>,
    epoch: u64,
}

impl PoolState {
    fn sync_epoch(
        &mut self,
        cur_epoch: u64,
        pool_bytes: &AtomicUsize,
        total_credit: &AtomicUsize,
    ) -> Option<Pool> {
        if self.epoch < cur_epoch {
            self.epoch = cur_epoch;
            if let Some(p) = self.pool.take() {
                if p.bytes > 0 {
                    pool_bytes.fetch_sub(p.bytes, Ordering::AcqRel);
                    total_credit.fetch_sub(p.bytes, Ordering::AcqRel);
                }
                return Some(p);
            }
        }
        None
    }
}

#[repr(align(64))]
struct CachePadded<T>(T);

impl<T> std::ops::Deref for CachePadded<T> {
    type Target = T;
    #[inline]
    fn deref(&self) -> &T {
        &self.0
    }
}

/// Two-level buffer cache: per-thread batched-credit [`Slot`] magazines in front of a shared [`Pool`],
/// synchronized by `total_credit`, `epoch`, and `set_limit_lock` (locks are never nested; freed buffers always
/// drop unlocked).
struct Cache {
    limit: CachePadded<AtomicUsize>,
    epoch: CachePadded<AtomicU64>,
    set_limit_lock: Mutex<()>,
    slots: Mutex<Vec<Weak<SlotEntry>>>,
    pool: CachePadded<Mutex<PoolState>>,
    pool_bytes: CachePadded<AtomicUsize>,
    tls_credit: CachePadded<AtomicUsize>,
    total_credit: CachePadded<AtomicUsize>,
}

impl Cache {
    const fn new(limit: usize) -> Self {
        Cache {
            limit: CachePadded(AtomicUsize::new(limit)),
            epoch: CachePadded(AtomicU64::new(1)),
            set_limit_lock: Mutex::new(()),
            slots: Mutex::new(Vec::new()),
            pool: CachePadded(Mutex::new(PoolState { pool: None, epoch: 0 })),
            pool_bytes: CachePadded(AtomicUsize::new(0)),
            tls_credit: CachePadded(AtomicUsize::new(0)),
            total_credit: CachePadded(AtomicUsize::new(0)),
        }
    }

    fn register_slot(&'static self) -> Arc<SlotEntry> {
        let entry = Arc::new(SlotEntry {
            live_bytes: AtomicUsize::new(0),
            slot: Mutex::new(Slot::new(&self.tls_credit, &self.total_credit)),
        });
        let mut g = lock(&self.slots);
        g.retain(|w| w.strong_count() > 0);
        g.push(Arc::downgrade(&entry));
        entry
    }

    fn live_slots(&self) -> Vec<Arc<SlotEntry>> {
        let mut g = lock(&self.slots);
        let mut out = Vec::with_capacity(g.len());
        g.retain(|w| {
            w.upgrade().is_some_and(|arc| {
                out.push(arc);
                true
            })
        });
        out
    }

    fn reclaim_idle_credit(&self) {
        for entry in self.live_slots() {
            lock(&entry.slot).reclaim_idle();
        }
    }

    fn drain_all_slots_if_epoch(&self, expected_epoch: u64) -> Vec<Vec<f32>> {
        let mut gone = Vec::new();
        for entry in self.live_slots() {
            if self.epoch.load(Ordering::Acquire) != expected_epoch {
                break;
            }
            let mut s = lock(&entry.slot);
            if s.epoch <= expected_epoch && self.epoch.load(Ordering::Acquire) == expected_epoch {
                s.drain_into(&mut gone, &entry.live_bytes);
            }
        }
        gone
    }

    fn set_limit(&self, bytes: usize) {
        let dropped = {
            let _limit_guard = lock(&self.set_limit_lock);
            self.limit.store(bytes, Ordering::Release);
            let clear_epoch = (bytes == 0).then(|| self.epoch.fetch_add(1, Ordering::AcqRel) + 1);
            let mut gone = Vec::new();
            for entry in self.live_slots() {
                let mut s = lock(&entry.slot);
                if let Some(ne) = clear_epoch {
                    s.sync_epoch(ne, &mut gone, &entry.live_bytes);
                } else if s.credit > 0
                    && (bytes < s.last_limit
                        || self.total_credit.load(Ordering::Acquire) > bytes
                        || self.tls_credit.load(Ordering::Acquire) > bytes / 2)
                {
                    s.drain_into(&mut gone, &entry.live_bytes);
                    s.last_limit = bytes;
                }
            }
            let (stale, evicted) = {
                let mut g = lock(&self.pool);
                let stale =
                    g.sync_epoch(self.epoch.load(Ordering::Acquire), &self.pool_bytes, &self.total_credit);
                let evicted = g.pool.as_mut().map_or_else(HashMap::new, |p| {
                    let before = p.bytes;
                    let map = p.set_limit_evict(bytes, self.total_credit.load(Ordering::Acquire));
                    let freed = before - p.bytes;
                    if freed > 0 {
                        self.pool_bytes.fetch_sub(freed, Ordering::AcqRel);
                        self.total_credit.fetch_sub(freed, Ordering::AcqRel);
                    }
                    p.lost(&gone);
                    map
                });
                (stale, evicted)
            };
            (gone, stale, evicted)
        };
        drop(dropped);
    }

    fn clear(&self) {
        let new_epoch = self.epoch.fetch_add(1, Ordering::AcqRel) + 1;
        let mut gone = Vec::new();
        self.live_slots()
            .into_iter()
            .for_each(|entry| lock(&entry.slot).sync_epoch(new_epoch, &mut gone, &entry.live_bytes));
        let old_pool = lock(&self.pool).sync_epoch(new_epoch, &self.pool_bytes, &self.total_credit);
        drop((gone, old_pool));
    }

    #[cfg(test)]
    fn tls_bytes(&self) -> usize {
        let mut sum = 0usize;
        for entry in self.live_slots() {
            sum = sum.saturating_add(entry.live_bytes.load(Ordering::Acquire));
        }
        sum.min(self.tls_credit.load(Ordering::Acquire))
    }

    fn bytes(&self) -> usize {
        let mut tls = 0usize;
        for entry in self.live_slots() {
            tls = tls.saturating_add(entry.live_bytes.load(Ordering::Acquire));
        }
        let total = self.pool_bytes.load(Ordering::Acquire).saturating_add(tls);
        total.min(self.total_credit.load(Ordering::Acquire))
    }

    fn take_from_pool(&self, n: usize) -> Option<Vec<f32>> {
        let (found, stale_pool) = {
            let mut g = lock(&self.pool);
            let stale =
                g.sync_epoch(self.epoch.load(Ordering::Acquire), &self.pool_bytes, &self.total_credit);
            // A length above the limit never comes back, so it gets no record either.
            let fits = n <= self.limit.load(Ordering::Acquire) / 4;
            let found = fits.then(|| g.pool.get_or_insert_with(Pool::default).take(n)).flatten();
            if found.is_some() {
                self.pool_bytes.fetch_sub(n * 4, Ordering::AcqRel);
                self.total_credit.fetch_sub(n * 4, Ordering::AcqRel);
            }
            (found, stale)
        };
        drop(stale_pool);
        found
    }

    fn take_with_slot(&self, entry: Option<&SlotEntry>, n: usize) -> Option<Vec<f32>> {
        if n < MIN_POOLED {
            return None;
        }
        if n.checked_mul(4).is_some_and(|b| b <= TLS_MAX_BUF_BYTES)
            && let Some(entry) = entry
        {
            let mut stale = Vec::new();
            let found = {
                let mut s = lock(&entry.slot);
                s.sync_epoch(self.epoch.load(Ordering::Acquire), &mut stale, &entry.live_bytes);
                s.take(n, &entry.live_bytes)
            };
            drop(stale);
            if found.is_some() {
                return found;
            }
        }
        self.take_from_pool(n)
    }

    fn put_global(&self, bufs: impl IntoIterator<Item = Vec<f32>>, expected_epoch: u64) {
        let mut pending: Vec<Vec<f32>> = bufs.into_iter().collect();
        let limit = self.limit.load(Ordering::Acquire);
        if pending.is_empty() || limit == 0 || self.epoch.load(Ordering::Acquire) != expected_epoch {
            return;
        }
        let tight = |used: &AtomicUsize, pending: &[Vec<f32>]| {
            let max_bytes = pending.iter().map(|v| v.len() * 4).max().unwrap_or(0);
            used.load(Ordering::Acquire) > limit.saturating_sub(max_bytes)
        };
        let (mut refused, mut drained) = (Vec::new(), Vec::new());
        if self.tls_credit.load(Ordering::Acquire) > 0 && tight(&self.total_credit, &pending) {
            // The magazines make no room for a buffer whose length nobody misses.
            let g = lock(&self.pool);
            let accepts = |v: &Vec<f32>| g.pool.as_ref().is_some_and(|p| p.accepts(v.len(), limit));
            (pending, refused) = pending.into_iter().partition(accepts);
            drop(g);
            if pending.is_empty() {
                return;
            }
            if tight(&self.total_credit, &pending) {
                self.reclaim_idle_credit();
            }
            if tight(&self.tls_credit, &pending) {
                drained = self.drain_all_slots_if_epoch(expected_epoch);
            }
        }
        let (stale_pool, gone) = {
            let mut g = lock(&self.pool);
            let cur_epoch = self.epoch.load(Ordering::Acquire);
            let stale = g.sync_epoch(cur_epoch, &self.pool_bytes, &self.total_credit);
            let cur_limit = self.limit.load(Ordering::Acquire);
            if cur_limit == 0 || expected_epoch != cur_epoch {
                (stale, pending)
            } else {
                let p = g.pool.get_or_insert_with(Pool::default);
                let before = p.bytes;
                let evicted: Vec<Vec<f32>> = pending
                    .drain(..)
                    .flat_map(|v| p.put_with_budget(v, cur_limit, Some(&self.total_credit)))
                    .collect();
                p.lost(&drained);
                let after = p.bytes;
                if after >= before {
                    self.pool_bytes.fetch_add(after - before, Ordering::AcqRel);
                } else {
                    self.pool_bytes.fetch_sub(before - after, Ordering::AcqRel);
                }
                (stale, evicted)
            }
        };
        drop((refused, drained, stale_pool, gone));
    }

    fn recycle_with_slot(&self, entry: Option<&SlotEntry>, v: Vec<f32>) {
        if v.len() < MIN_POOLED || v.capacity() != v.len() || self.limit.load(Ordering::Acquire) == 0 {
            return;
        }
        let try_put = |entry: &SlotEntry, buf: Vec<f32>, spill: &mut Vec<Vec<f32>>| {
            let mut stale = Vec::new();
            let res = {
                let mut s = lock(&entry.slot);
                let cur_epoch = self.epoch.load(Ordering::Acquire);
                s.sync_epoch(cur_epoch, &mut stale, &entry.live_bytes);
                let cur_limit = self.limit.load(Ordering::Acquire);
                let leftover =
                    if cur_limit == 0 { None } else { s.put(buf, cur_limit, spill, &entry.live_bytes) };
                (leftover, cur_epoch)
            };
            drop(stale);
            res
        };
        let mut spill = Vec::new();
        let (mut leftover, mut expected_epoch) = match entry {
            Some(entry) => try_put(entry, v, &mut spill),
            None => (Some(v), self.epoch.load(Ordering::Acquire)),
        };
        if let Some(entry) = entry
            && let Some(buf) = leftover.take()
        {
            let (bytes, limit) = (buf.len() * 4, self.limit.load(Ordering::Acquire));
            if bytes <= TLS_MAX_BUF_BYTES
                && bytes <= TLS_MAX_BYTES.min(limit / 2)
                && self.tls_credit.load(Ordering::Acquire) > 0
            {
                // Reclaim idle reservations from other threads outside our own slot lock, then retry once.
                self.reclaim_idle_credit();
                let mut retry_spill = Vec::new();
                let (retry_leftover, retry_epoch) = try_put(entry, buf, &mut retry_spill);
                if retry_epoch != expected_epoch {
                    drop(std::mem::take(&mut spill));
                    expected_epoch = retry_epoch;
                }
                spill.extend(retry_spill);
                leftover = retry_leftover;
            } else {
                leftover = Some(buf);
            }
        }
        spill.extend(leftover);
        if !spill.is_empty() {
            self.put_global(spill, expected_epoch);
        }
    }
}

/// The cache limit of a process without a memory limit.
const DEFAULT_LIMIT: usize = 1 << 30;

static CACHE: Cache = Cache::new(DEFAULT_LIMIT);
static POISON: AtomicBool = AtomicBool::new(false);

thread_local! {
    static TLS_SLOT: Arc<SlotEntry> = CACHE.register_slot();
}

fn with_slot<R>(f: impl FnOnce(Option<&SlotEntry>) -> R) -> R {
    let mut f = Some(f);
    TLS_SLOT.try_with(|slot| (f.take().unwrap())(Some(slot))).unwrap_or_else(|_| (f.take().unwrap())(None))
}

/// Testing aid: while on, `alloc_uninit` fills returned buffers with NaN to catch uninitialized reads.
pub fn poison_uninit(on: bool) {
    POISON.store(on, Ordering::Relaxed);
}
/// Whether [`poison_uninit`] is currently active.
#[inline]
pub(crate) fn is_poison_uninit() -> bool {
    POISON.load(Ordering::Relaxed)
}
/// Cap the bytes held by the CPU buffer cache (default 1 GiB; 0 disables caching). Shrinks immediately.
pub fn set_buffer_cache_limit(bytes: usize) {
    CACHE.set_limit(bytes);
}
/// Caps the CPU buffer cache for a process that may use `memory` bytes: at a quarter of them, but at least 64 MiB and
/// at most the default of 1 GiB. `folo` calls it at its start and the C library at the first model it loads, with the
/// memory limit of their container (`folo_data::memory_limit`). Without a limit they leave the cache as it is.
pub fn fit_buffer_cache(memory: u64) {
    set_buffer_cache_limit(limit_for(memory));
}
fn limit_for(memory: u64) -> usize {
    (memory / 4).clamp(64 << 20, DEFAULT_LIMIT as u64) as usize
}
/// Release every cached buffer.
pub fn clear_buffer_cache() {
    CACHE.clear();
}
/// Bytes currently held by the cache: exact when quiescent, and an upper-bounded concurrent estimate
/// when buffers migrate between per-thread magazines mid-read.
pub fn buffer_cache_bytes() -> usize {
    CACHE.bytes()
}

fn take(n: usize) -> Option<Vec<f32>> {
    (n >= MIN_POOLED).then(|| with_slot(|slot| CACHE.take_with_slot(slot, n))).flatten()
}

/// A buffer of `n` floats with unspecified contents (for kernels that overwrite every element).
pub(crate) fn alloc_uninit(n: usize) -> Vec<f32> {
    if is_poison_uninit() { alloc_filled(n, f32::NAN) } else { take(n).unwrap_or_else(|| vec![0.0; n]) }
}
/// A zeroed buffer of `n` floats.
pub(crate) fn alloc_zeroed(n: usize) -> Vec<f32> {
    alloc_filled(n, 0.0)
}
/// A buffer of `n` copies of `v`.
pub(crate) fn alloc_filled(n: usize, v: f32) -> Vec<f32> {
    let Some(mut b) = take(n) else { return vec![v; n] };
    if b.len() <= (1 << 16) {
        b.fill(v)
    } else {
        b.par_chunks_mut(1 << 16).for_each(|c| c.fill(v))
    }
    b
}
/// Return a buffer to the cache. It is dropped if it is small, if there are already as many free ones of its length as
/// were ever missing, or if the cache is full and nothing in it is stale.
pub(crate) fn recycle(v: Vec<f32>) {
    if v.len() >= MIN_POOLED && v.capacity() == v.len() {
        with_slot(|slot| CACHE.recycle_with_slot(slot, v));
    }
}

#[cfg(test)]
mod tests;
