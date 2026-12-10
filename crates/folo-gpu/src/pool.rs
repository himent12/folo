//! Size-class buffer pool: quarter-step rounding between powers of two, oldest-first reuse for bind-group
//! stability, windowed working-set need tracking, and retirement notifications for the bind-group cache.

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use crate::context::binds::{FxHashMap, FxMap, FxSet};
use crate::lock_unpoison;

/// Smallest size class in bytes.
pub const MIN_CLASS: u64 = 256;
const MAX_RETIRED: usize = 4096;
pub(crate) const NEED_WINDOW: u64 = 4096;

/// Rounds `bytes` up to its pool size class (quarter steps between powers of two, 256 B floor).
pub fn size_class(bytes: u64) -> u64 {
    let bytes = bytes.max(1);
    if bytes <= MIN_CLASS {
        return MIN_CLASS;
    }
    if bytes > 1 << 62 {
        return bytes;
    }
    let p = bytes.next_power_of_two();
    let half = p / 2;
    let step = (half / 4).max(MIN_CLASS);
    (half + bytes.saturating_sub(half).div_ceil(step) * step).min(p).next_multiple_of(MIN_CLASS)
}

/// Next quarter-step size class strictly above `class` within at most 25% slack, or `None`
/// below 1 KiB (where the 256 B floor exceeds 25% slack) or above the quarter-step range.
pub(crate) fn next_size_class(class: u64) -> Option<u64> {
    if class >= (1 << 62) {
        return None;
    }
    let next = size_class(class.saturating_add(1));
    (next > class && next <= class.saturating_add(class / 4)).then_some(next)
}

/// Buffer pool counters for `folo doctor` and benchmarks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PoolStats {
    /// Requests served from a free list.
    pub hits: u64,
    /// Requests that created a new buffer.
    pub misses: u64,
    /// Bytes currently held in free lists.
    pub cached_bytes: u64,
    /// Bytes currently lent out.
    pub live_bytes: u64,
    /// Total bytes ever allocated from the driver.
    pub allocated_bytes: u64,
    /// Largest `live_bytes` observed since creation or [`BufferPool::reset_peak`].
    pub peak_live_bytes: u64,
    /// Largest `live_bytes + cached_bytes` observed since creation or [`BufferPool::reset_peak`].
    pub peak_held_bytes: u64,
    /// Working-set need estimate across the current and previous request windows.
    pub need_bytes: u64,
}

impl PoolStats {
    /// Total bytes currently held by the pool (`live_bytes + cached_bytes`).
    pub const fn held_bytes(&self) -> u64 {
        self.live_bytes.saturating_add(self.cached_bytes)
    }
}

/// Lock-free atomic VRAM counters mirrored from [`BufferPool`] for zero-lock [`crate::GpuContext::vram_stats`].
#[derive(Default)]
pub(crate) struct VramCounters {
    pub(crate) live_bytes: AtomicU64,
    pub(crate) pooled_bytes: AtomicU64,
    pub(crate) peak_live_bytes: AtomicU64,
    pub(crate) soft_limit_bytes: AtomicU64,
    pub(crate) pressure_trims: AtomicU64,
}

type Key = (u64, wgpu::BufferUsages);

/// Free lists of buffers keyed by `(size class, usage)`.
pub struct BufferPool {
    free: FxHashMap<Key, BTreeMap<(u64, u64), wgpu::Buffer>>,
    order: VecDeque<(u64, Key, u64)>,
    stamp: u64,
    created: u64,
    cached_buffers: usize,
    high_water: u64,
    window_peak_live: u64,
    prev_window_peak_live: u64,
    stats: PoolStats,
    /// Floor for total held bytes (`live + cached`); may also grow up to `high_water` or `1.5×` high-water need.
    pub max_cached_bytes: u64,
    vram: Arc<VramCounters>,
    retired: Retired,
    retired_flag: Arc<AtomicBool>,
    owned: FxMap<u64>,
    lent: FxHashMap<Key, Lent>,
    window_takes: u64,
}

#[derive(Clone, Copy, Debug, Default)]
struct Lent {
    now: u32,
    cur: u32,
    prev: u32,
}

#[derive(Debug, Default)]
pub(crate) enum Retired {
    #[default]
    None,
    Some(FxSet),
    All,
}

impl Default for BufferPool {
    fn default() -> Self {
        Self::new(2 << 30)
    }
}

impl BufferPool {
    /// Creates an empty pool caching at least `max_cached_bytes`.
    pub fn new(max_cached_bytes: u64) -> Self {
        Self::with_vram(max_cached_bytes, Arc::default())
    }

    pub(crate) fn with_vram(max_cached_bytes: u64, vram: Arc<VramCounters>) -> Self {
        Self {
            free: FxHashMap::default(),
            order: VecDeque::new(),
            stamp: 0,
            created: 0,
            cached_buffers: 0,
            high_water: 0,
            window_peak_live: 0,
            prev_window_peak_live: 0,
            stats: PoolStats::default(),
            max_cached_bytes,
            vram,
            retired: Retired::None,
            retired_flag: Arc::default(),
            owned: FxMap::default(),
            lent: FxHashMap::default(),
            window_takes: 0,
        }
    }

    #[inline]
    fn sync_vram(&self) {
        self.vram.peak_live_bytes.store(self.stats.peak_live_bytes, Ordering::Release);
        self.vram.live_bytes.store(self.stats.live_bytes, Ordering::Release);
        self.vram.pooled_bytes.store(self.stats.cached_bytes, Ordering::Relaxed);
    }

    pub(crate) fn retired_flag(&self) -> Arc<AtomicBool> {
        self.retired_flag.clone()
    }

    pub(crate) fn take_retired(&mut self) -> Retired {
        self.retired_flag.store(false, Ordering::Relaxed);
        std::mem::take(&mut self.retired)
    }

    pub(crate) fn owns(&self, id: u64) -> bool {
        self.owned.contains_key(&id)
    }

    fn retire(&mut self, buf: &wgpu::Buffer) {
        let id = crate::context::buffer_id(buf);
        self.owned.remove(&id);
        match &mut self.retired {
            Retired::All => {}
            Retired::Some(ids) if ids.len() >= MAX_RETIRED => self.retired = Retired::All,
            Retired::Some(ids) => {
                ids.insert(id);
            }
            Retired::None => {
                let mut set = FxSet::default();
                set.insert(id);
                self.retired = Retired::Some(set);
            }
        }
        self.retired_flag.store(true, Ordering::Relaxed);
    }

    pub(crate) fn adopt(&mut self, buf: &wgpu::Buffer) -> bool {
        let key = (buf.size(), buf.usage());
        let Some(list) = self.free.get_mut(&key) else { return false };
        let Some(k) = list.iter().find(|(_, b)| *b == buf).map(|(k, _)| *k) else { return false };
        let buf = list.remove(&k).expect("found above");
        self.stats.cached_bytes -= key.0;
        self.cached_buffers -= 1;
        self.retire(&buf);
        self.sync_vram();
        true
    }

    /// Current counters.
    pub fn stats(&self) -> PoolStats {
        self.stats
    }

    /// Resets peak watermarks to current live and held bytes.
    pub fn reset_peak(&mut self) {
        self.stats.peak_live_bytes = self.stats.live_bytes;
        self.stats.peak_held_bytes = self.stats.held_bytes();
        self.sync_vram();
    }

    /// Snapshots current and peak memory counters without resetting them.
    pub fn peak_memory(&self) -> crate::memory_budget::PeakMemory {
        crate::memory_budget::PeakMemory::from_pool_stats(self.stats)
    }

    /// Atomically snapshots [`crate::memory_budget::PeakMemory`] and resets peak watermarks.
    pub fn take_peak(&mut self) -> crate::memory_budget::PeakMemory {
        let peak = self.peak_memory();
        self.reset_peak();
        peak
    }

    fn roll_window(&mut self, forget: bool) {
        self.window_takes = 0;
        self.lent.retain(|_, l| {
            l.prev = if forget { l.now } else { l.cur };
            l.cur = l.now;
            l.prev > 0 || l.now > 0
        });
        self.stats.need_bytes = self.lent.iter().map(|(k, l)| k.0 * l.cur.max(l.prev) as u64).sum();
        if forget {
            self.prev_window_peak_live = self.stats.live_bytes;
            self.window_peak_live = self.stats.live_bytes;
            self.high_water = self.stats.live_bytes;
        } else {
            let recent_peak =
                self.stats.live_bytes.max(self.window_peak_live).max(self.prev_window_peak_live);
            self.prev_window_peak_live = self.window_peak_live;
            self.window_peak_live = self.stats.live_bytes;
            self.high_water = if self.high_water > recent_peak {
                recent_peak + (self.high_water - recent_peak) / 2
            } else {
                recent_peak
            };
        }
    }

    fn cache_cap_for(&self, live: u64, high_water: u64, need_bytes: u64) -> u64 {
        let target_held = self
            .max_cached_bytes
            .max(high_water)
            .max(need_bytes.min(high_water.saturating_add(high_water / 2)));
        let base = target_held.saturating_sub(live);
        let soft = self.vram.soft_limit_bytes.load(Ordering::Relaxed);
        if soft > 0 { base.min(soft.saturating_sub(live)) } else { base }
    }

    fn cache_cap(&self) -> u64 {
        self.cache_cap_for(self.stats.live_bytes, self.high_water, self.stats.need_bytes)
    }

    pub(crate) fn evict_to(&mut self, limit: u64) -> u64 {
        let before = self.stats.cached_bytes;
        while self.stats.cached_bytes > limit {
            let Some((stamp, key, n)) = self.order.pop_front() else { break };
            if let Some(gone) = self.free.get_mut(&key).and_then(|l| l.remove(&(n, stamp))) {
                self.retire(&gone);
                self.stats.cached_bytes -= key.0;
                self.cached_buffers -= 1;
            }
        }
        let evicted = before.saturating_sub(self.stats.cached_bytes);
        if evicted > 0 {
            self.sync_vram();
        }
        evicted
    }

    /// Drops every cached buffer.
    pub fn clear(&mut self) {
        for (_, buf) in std::mem::take(&mut self.free).values().flatten() {
            self.retire(buf);
        }
        self.order.clear();
        self.cached_buffers = 0;
        self.stats.cached_bytes = 0;
        self.high_water = self.stats.live_bytes;
        self.roll_window(true);
        self.sync_vram();
    }

    fn record_lent(&mut self, class: u64, usage: wgpu::BufferUsages) {
        self.stats.live_bytes += class;
        self.high_water = self.high_water.max(self.stats.live_bytes);
        self.window_peak_live = self.window_peak_live.max(self.stats.live_bytes);
        self.stats.peak_live_bytes = self.stats.peak_live_bytes.max(self.stats.live_bytes);
        let lent = self.lent.entry((class, usage)).or_default();
        lent.now += 1;
        if lent.now > lent.cur {
            if lent.now > lent.prev.max(lent.cur) {
                self.stats.need_bytes += class;
            }
            lent.cur = lent.now;
        }
    }

    /// Fast path: reuses the oldest idle buffer for `(class, usage)` if present, falling back to
    /// the next quarter-octave bucket (`<= 25%` slack) without allocating.
    pub(crate) fn take_hit(&mut self, class: u64, usage: wgpu::BufferUsages) -> Option<wgpu::Buffer> {
        let (actual_class, buf) =
            if let Some((_, buf)) = self.free.get_mut(&(class, usage)).and_then(BTreeMap::pop_first) {
                (class, buf)
            } else {
                let next = next_size_class(class)?;
                let (_, buf) = self.free.get_mut(&(next, usage)).and_then(BTreeMap::pop_first)?;
                (next, buf)
            };
        debug_assert_eq!(buf.size(), actual_class);
        self.record_lent(actual_class, usage);
        self.stats.hits += 1;
        self.stats.cached_bytes -= actual_class;
        self.cached_buffers -= 1;
        self.window_takes += 1;
        if self.window_takes >= NEED_WINDOW {
            self.roll_window(false);
            self.evict_to(self.cache_cap());
        }
        self.sync_vram();
        Some(buf)
    }

    /// Evicts idle cached buffers ahead of a driver allocation for `(class, usage)`.
    pub(crate) fn prepare_miss(&mut self, class: u64, usage: wgpu::BufferUsages) -> u64 {
        let next_live = self.stats.live_bytes.saturating_add(class);
        let next_hw = self.high_water.max(next_live);
        let next_need = match self.lent.get(&(class, usage)) {
            Some(l) if l.now + 1 > l.prev.max(l.cur) => self.stats.need_bytes.saturating_add(class),
            None => self.stats.need_bytes.saturating_add(class),
            Some(_) => self.stats.need_bytes,
        };
        let cap = self.cache_cap_for(next_live, next_hw, next_need);
        self.evict_to(cap)
    }

    /// Registers a freshly created driver buffer after a miss succeeded.
    pub(crate) fn commit_miss(&mut self, buf: &wgpu::Buffer, class: u64, usage: wgpu::BufferUsages) {
        debug_assert_eq!(buf.size(), class);
        self.record_lent(class, usage);
        self.window_takes += 1;
        if self.window_takes >= NEED_WINDOW {
            self.roll_window(false);
        }
        self.evict_to(self.cache_cap());
        self.stats.misses += 1;
        self.stats.allocated_bytes += class;
        self.stats.peak_held_bytes = self.stats.peak_held_bytes.max(self.stats.held_bytes());
        self.owned.insert(crate::context::buffer_id(buf), self.created);
        self.created += 1;
        self.sync_vram();
    }

    #[cfg(test)]
    pub(crate) fn take(
        &mut self,
        device: &wgpu::Device,
        class: u64,
        usage: wgpu::BufferUsages,
    ) -> wgpu::Buffer {
        if let Some(buf) = self.take_hit(class, usage) {
            return buf;
        }
        self.prepare_miss(class, usage);
        let buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("folo-gpu pooled"),
            size: class,
            usage,
            mapped_at_creation: false,
        });
        self.commit_miss(&buf, class, usage);
        buf
    }

    fn release_live(&mut self, class: u64, usage: wgpu::BufferUsages) {
        self.stats.live_bytes = self.stats.live_bytes.saturating_sub(class);
        if let Some(lent) = self.lent.get_mut(&(class, usage)) {
            lent.now = lent.now.saturating_sub(1);
        }
    }

    pub(crate) fn give(&mut self, buf: wgpu::Buffer, _class: u64) {
        let class = buf.size();
        let key = (class, buf.usage());
        self.release_live(class, key.1);
        let cap = self.cache_cap();
        if class > cap {
            self.retire(&buf);
            self.evict_to(cap);
            self.sync_vram();
            return;
        }
        self.evict_to(cap - class);
        let n = self.owned.get(&crate::context::buffer_id(&buf)).copied().unwrap_or(u64::MAX);
        self.stamp += 1;
        self.free.entry(key).or_default().insert((n, self.stamp), buf);
        self.order.push_back((self.stamp, key, n));
        self.stats.cached_bytes += class;
        self.cached_buffers += 1;
        if self.order.len() > 2 * self.cached_buffers + 1024 {
            let mut live: Vec<_> =
                self.free.iter().flat_map(|(k, l)| l.keys().map(move |&(n, s)| (s, *k, n))).collect();
            live.sort_unstable_by_key(|e| e.0);
            self.order = live.into();
        }
        self.sync_vram();
    }

    pub(crate) fn discard(&mut self, buf: wgpu::Buffer, _class: u64) {
        let class = buf.size();
        self.release_live(class, buf.usage());
        self.retire(&buf);
        self.sync_vram();
        drop(buf);
    }
}

/// A buffer on loan from a [`BufferPool`], returned to the pool on drop.
pub struct GpuBuffer {
    buf: Option<wgpu::Buffer>,
    class: u64,
    pool: Arc<Mutex<BufferPool>>,
}

impl GpuBuffer {
    pub(crate) fn new(buf: wgpu::Buffer, class: u64, pool: Arc<Mutex<BufferPool>>) -> Self {
        let actual_class = buf.size();
        debug_assert!(
            actual_class >= class,
            "pooled buffer ({actual_class} B) smaller than requested class ({class} B)"
        );
        Self { buf: Some(buf), class: actual_class, pool }
    }

    /// Underlying wgpu buffer (sized to the pool's size class).
    pub fn raw(&self) -> &wgpu::Buffer {
        self.buf.as_ref().expect("buffer present until drop")
    }

    /// Allocated size in bytes (the size class).
    pub fn size(&self) -> u64 {
        self.class
    }

    pub(crate) fn discard(&mut self) {
        if let Some(buf) = self.buf.take() {
            lock_unpoison(&self.pool).discard(buf, self.class);
        }
    }
}

impl std::fmt::Debug for GpuBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuBuffer").field("size", &self.class).finish()
    }
}

impl Drop for GpuBuffer {
    fn drop(&mut self) {
        if let Some(buf) = self.buf.take() {
            lock_unpoison(&self.pool).give(buf, self.class);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn size_classes_bound_slack() {
        assert_eq!(size_class(0), 256);
        assert_eq!(size_class(256), 256);
        assert_eq!(size_class(257), 512);
        assert_eq!(size_class(1 << 20), 1 << 20);
        assert_eq!(size_class((1 << 20) + 1), (1 << 20) + (1 << 18));
        assert_eq!(size_class(3 << 20), 3 << 20);
        assert_eq!(size_class(u64::MAX), u64::MAX);
        assert_eq!(size_class((1 << 62) + 1), (1 << 62) + 1);
        let mut prev = 0;
        for b in (1..5_000_000u64).step_by(9973) {
            let c = size_class(b);
            assert!(c >= b, "{b} -> {c}");
            assert!(c.is_multiple_of(256));
            assert!(c as f64 <= (b as f64 * 1.25).max(256.0) + 256.0, "{b} -> {c}");
            assert!(c >= prev);
            prev = c;
        }
    }

    #[test]
    fn next_size_class_steps_at_most_25_percent() {
        assert_eq!(next_size_class(256), None);
        assert_eq!(next_size_class(512), None);
        assert_eq!(next_size_class(768), None);
        assert_eq!(next_size_class(1024), Some(1280));
        assert_eq!(next_size_class(1280), Some(1536));
        assert_eq!(next_size_class(1536), Some(1792));
        assert_eq!(next_size_class(1792), Some(2048));
        assert_eq!(next_size_class(1 << 20), Some((1 << 20) + (1 << 18)));
        assert_eq!(next_size_class(4 << 20), Some(5 << 20));
        assert_eq!(next_size_class(1 << 62), None);
        assert_eq!(next_size_class(u64::MAX), None);
        for b in (1024..8_000_000u64).step_by(17_389) {
            let c = size_class(b);
            let next = next_size_class(c).expect("quarter-step class >= 1024 has next");
            assert!(next > c, "{c} -> {next}");
            assert!(next <= c + c / 4, "slack > 25%: {c} -> {next}");
            assert_eq!(size_class(next), next);
        }
    }

    #[test]
    fn cache_cap_for_bounds_total_held_and_saturates_under_soft_limit() {
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;
        let vram = Arc::new(VramCounters::default());
        let pool = BufferPool::with_vram(2 * GIB, vram.clone());

        // Total held (`live + cap`) is bounded by `max(max_cached_bytes, hw, min(need, 1.5*hw))`.
        assert_eq!(pool.cache_cap_for(512 * MIB, 512 * MIB, 1024 * MIB), 1536 * MIB);
        assert_eq!(pool.cache_cap_for(4 * GIB, 4 * GIB, 4 * GIB), 0);
        assert_eq!(pool.cache_cap_for(4 * GIB, 4 * GIB, 5 * GIB), GIB);
        assert_eq!(pool.cache_cap_for(4 * GIB, 4 * GIB, 6 * GIB), 2 * GIB);
        assert_eq!(pool.cache_cap_for(4 * GIB, 4 * GIB, 12 * GIB), 2 * GIB);

        // Forward/backward wave cycle around 6 GiB live: live + cap stays pinned at target_held.
        let peak = 6 * GIB;
        let need = 7 * GIB;
        for live in [GIB, 2 * GIB, 4 * GIB, 5 * GIB, 6 * GIB] {
            let cap = pool.cache_cap_for(live, peak, need);
            assert_eq!(live + cap, need, "live={live}");
        }

        // Soft limit above live bytes: capped to min(base, soft - live).
        vram.soft_limit_bytes.store(3 * GIB, Ordering::Relaxed);
        assert_eq!(pool.cache_cap_for(GIB, GIB, 2 * GIB), GIB);
        assert_eq!(pool.cache_cap_for(2560 * MIB, 2560 * MIB, 3 * GIB), 512 * MIB);

        // Soft limit equal to or below live bytes: saturates cleanly to 0 with no underflow.
        assert_eq!(pool.cache_cap_for(3 * GIB, 3 * GIB, 4 * GIB), 0);
        assert_eq!(pool.cache_cap_for(4 * GIB, 4 * GIB, 8 * GIB), 0);
        vram.soft_limit_bytes.store(1, Ordering::Relaxed);
        assert_eq!(pool.cache_cap_for(10 * GIB, 10 * GIB, 20 * GIB), 0);
        assert_eq!(pool.cache_cap_for(u64::MAX, u64::MAX, u64::MAX), 0);
    }

    #[test]
    fn high_water_decays_after_spike_without_thrashing_steady_cycles() {
        const MIB: u64 = 1 << 20;
        let usage = wgpu::BufferUsages::STORAGE;
        let mut pool = BufferPool::new(1024);

        // Spike to 80 MiB during window 0, then drop live back to 16 MiB.
        pool.record_lent(80 * MIB, usage);
        assert_eq!(pool.high_water, 80 * MIB);
        pool.release_live(80 * MIB, usage);
        pool.record_lent(16 * MIB, usage);
        assert_eq!(pool.high_water, 80 * MIB);

        // Two-window horizon (matching `need_bytes`): spike stays in `cur`/`prev` for 2 rollovers.
        pool.roll_window(false);
        assert_eq!(pool.high_water, 80 * MIB);
        pool.roll_window(false);
        assert_eq!(pool.high_water, 80 * MIB);

        // Subsequent quiet windows at 16 MiB live: high_water smoothly halves toward 16 MiB.
        pool.roll_window(false);
        assert_eq!(pool.high_water, 48 * MIB);
        pool.roll_window(false);
        assert_eq!(pool.high_water, 32 * MIB);
        pool.roll_window(false);
        assert_eq!(pool.high_water, 24 * MIB);
        for _ in 0..30 {
            pool.roll_window(false);
        }
        assert_eq!(pool.high_water, 16 * MIB);

        // Steady-state cycle peaking at 40 MiB inside every window never decays below 40 MiB.
        for _ in 0..6 {
            pool.record_lent(24 * MIB, usage); // live = 40 MiB
            pool.release_live(24 * MIB, usage); // live = 16 MiB
            pool.roll_window(false);
            assert_eq!(pool.high_water, 40 * MIB);
        }

        // `clear()` forgets the decayed high_water and snaps to current live_bytes.
        pool.clear();
        assert_eq!(pool.high_water, 16 * MIB);
        assert_eq!(pool.window_peak_live, 16 * MIB);
        assert_eq!(pool.prev_window_peak_live, 16 * MIB);
    }
}
