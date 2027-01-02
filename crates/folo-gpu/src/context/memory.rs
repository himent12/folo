//! Device memory: buffer-pool allocation, uploads (direct, staged, reused staging), static caches, and reclamation.

use std::hash::Hasher as _;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use super::binds::Fx;
use super::wait::{DeviceLoss, lost};
use super::{
    AnchorCache, AnchorEntry, GpuContext, MAX_ANCHOR_CACHE, STAGING_KEEP, Staged, StagingFree,
    StaticCacheEntry,
};
use crate::error::{GpuError, Result};
use crate::lock_unpoison;
use crate::memory_budget::{
    AllocationKind, HeadroomEstimate, MemoryBudget, MemoryLimits, MemoryUsage, PeakMemory,
    aligned_within_limit,
};
use crate::pool::{GpuBuffer, PoolStats, Retired};

impl AnchorCache {
    fn touch(&mut self, key: u64, matches: impl Fn(&[u32]) -> bool) -> Option<wgpu::Buffer> {
        let pos = self.entries.iter().position(|e| e.key == key && matches(&e.words))?;
        self.tick += 1;
        self.entries[pos].used = self.tick;
        Some(self.entries[pos].buf.clone())
    }
}

fn touch_static<T: std::any::Any + Send + Sync>(
    entries: &mut Vec<StaticCacheEntry>,
    namespace: u8,
    key: &[u64],
) -> Option<Arc<T>> {
    let pos = entries
        .iter()
        .position(|e| e.namespace == namespace && e.key.as_slice() == key && e.value.is::<T>())?;
    let val = entries[pos].value.clone().downcast::<T>().ok()?;
    let entry = entries.remove(pos);
    entries.push(entry);
    Some(val)
}

/// Unused bytes at the end of each staging buffer up to [`STAGING_GAP_MAX`], so that the sizes of the kept ones don't
/// add up to a whole memory block.
///
/// wgpu copies each `write_buffer` through a new upload buffer, and its allocator frees every empty memory block but
/// the last. With the other blocks full, the first batch after each wait got a new one for its parameters, and the GPU
/// started it about 2 ms late (seen with Vulkan). Blocks are powers of two, and size classes from 1 MiB up are
/// multiples of 256 KiB. So with these bytes, up to four such buffers request at least 255 KiB less than a block that
/// only they share. Not covered: other buffers in that block, and sizes that the driver or DirectX 12 rounds up.
const STAGING_GAP: u64 = 256;

/// The largest size class that gets [`STAGING_GAP`]. wgpu's shared blocks start with 4 MiB and only grow while others
/// are in use, so a larger buffer often gets a block of its own. There the bytes make room for nothing, they only give
/// the block an odd size. The gain was measured with buffers up to this size only. Larger ones alone can still fill a
/// shared block, for example 24 and 40 MiB one of 64.
const STAGING_GAP_MAX: u64 = 16 << 20;

/// The size of a staging buffer for `bytes`, on a device whose buffers can have `max` bytes: the pool's size class and,
/// for classes up to 16 MiB, 256 unused bytes where the limit has room for them. If `bytes` are above `max`, it returns
/// them unchanged: the limit is for the caller to check.
pub fn staging_size(bytes: u64, max: u64) -> u64 {
    let class = aligned_within_limit(bytes, max).unwrap_or(bytes);
    let gap = class <= STAGING_GAP_MAX && class + STAGING_GAP <= max;
    if gap { class + STAGING_GAP } else { class }
}

fn alloc_kind(usage: wgpu::BufferUsages) -> AllocationKind {
    if usage.contains(wgpu::BufferUsages::STORAGE) { AllocationKind::Storage } else { AllocationKind::Buffer }
}

/// Maps `buf` again once the GPU is done with it and returns it to the staging free list.
pub(super) fn recycle_staging(
    free: &Arc<Mutex<StagingFree>>,
    loss: &Mutex<DeviceLoss>,
    buf: wgpu::Buffer,
    generation: u64,
) {
    if lost(loss) {
        return;
    }
    let free = free.clone();
    {
        let mut st = free.lock().expect("staging lock");
        if st.generation != generation {
            return;
        }
        st.in_flight += 1;
    }
    let again = buf.clone();
    buf.slice(..).map_async(wgpu::MapMode::Write, move |mapped| {
        let mut free = free.lock().expect("staging lock");
        free.in_flight = free.in_flight.saturating_sub(1);
        if mapped.is_ok() && free.generation == generation {
            if free.bufs.len() == STAGING_KEEP {
                free.bufs.remove(0);
            }
            free.bufs.push(again);
        }
    });
}

/// Generates documented [`GpuContext`] memory inspection and delegation methods.
macro_rules! mem_fns {
    ($( $(#[$m:meta])* $vis:vis fn $name:ident ($($args:tt)*) $(-> $ret:ty)? { $($body:tt)* } )*) => {
        $( $(#[$m])* $vis fn $name ($($args)*) $(-> $ret)? { $($body)* } )*
    };
}

impl GpuContext {
    mem_fns! {
        /// Buffer pool counters.
        pub fn pool_stats(&self) -> PoolStats { self.pool().stats() }
        /// Snapshot of live, cached, and peak pooled buffer bytes.
        pub fn peak_memory(&self) -> PeakMemory { self.pool().peak_memory() }
        /// Atomically reads [`PeakMemory`] and resets the pool's peak watermarks to current live/held bytes.
        pub fn take_peak_memory(&self) -> PeakMemory { self.pool().take_peak() }
        /// Device memory `(allocated, reserved)` reported by wgpu's allocator, or `None` where unavailable.
        pub fn device_memory(&self) -> Option<(u64, u64)> { self.inner.device.generate_allocator_report().map(|r| (r.total_allocated_bytes, r.total_reserved_bytes)) }
        /// Resets the pool's peak-memory watermarks to current live/held bytes.
        pub fn reset_peak_memory(&self) { self.pool().reset_peak(); }
        /// Hardware per-buffer limits and dedicated VRAM total for this context.
        pub fn memory_limits(&self) -> MemoryLimits { MemoryLimits::from_capabilities(&self.inner.caps, self.inner.summary.memory_bytes) }
        /// Per-buffer limit diagnostic using only immutable limits and pool counters (safe against re-entrancy).
        pub(super) fn limit_diagnostic(&self, requested_bytes: u64, kind: AllocationKind) -> String { MemoryBudget::new(self.memory_limits(), MemoryUsage::from_pool(self.pool_stats())).format_limit_diagnostic(requested_bytes, kind) }
        /// Live [`MemoryBudget`] for this context.
        pub fn memory_budget(&self) -> MemoryBudget { MemoryBudget::new(self.memory_limits(), self.memory_usage()) }
        /// Estimates headroom for a single allocation of `bytes` against this context's live [`MemoryBudget`].
        pub fn estimate_headroom(&self, bytes: u64, kind: AllocationKind) -> HeadroomEstimate { self.memory_budget().estimate_headroom(bytes, kind) }
        /// Number of entries currently held in this context's static value cache (for tests).
        pub fn static_cache_len(&self) -> usize { lock_unpoison(&self.inner.static_cache).entries.len() }
        #[cfg(test)]
        pub(crate) fn anchor_cache_len(&self) -> usize { lock_unpoison(&self.inner.anchors).entries.len() }
        #[cfg(test)]
        pub(crate) fn set_pool_cap(&self, bytes: u64) { self.pool().max_cached_bytes = bytes; }
        #[cfg(test)]
        pub(crate) fn idle_staging(&self) -> usize { self.staging().bufs.len() }
        /// Allocates a pooled storage buffer of at least `bytes` bytes (contents unspecified).
        pub fn alloc(&self, bytes: u64) -> Result<GpuBuffer> { self.alloc_usage(bytes, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST) }
        /// Uploads `data` into a new pooled storage buffer.
        pub fn upload(&self, data: &[u8]) -> Result<GpuBuffer> { let buf = self.alloc(data.len() as u64)?; self.write(&buf, 0, data)?; Ok(buf) }
        pub(super) fn recycle_staging(&self, buf: wgpu::Buffer, generation: u64) { recycle_staging(&self.inner.staging, &self.inner.lost, buf, generation); }
        fn wrap_pooled(&self, buf: wgpu::Buffer, class: u64) -> GpuBuffer { let gpu_buf = GpuBuffer::new(buf, class, self.inner.pool.clone()); self.record_taken(gpu_buf.raw()); gpu_buf }
    }

    /// Current GPU memory usage snapshot across pool, plans, anchors, staging, uniform chunks, and wgpu allocator.
    pub fn memory_usage(&self) -> MemoryUsage {
        let sample = || {
            let pool = self.pool_stats();
            let plan_bytes = self.plans().bytes();
            let anchor_bytes: u64 =
                lock_unpoison(&self.inner.anchors).entries.iter().map(|e| e.buf.size()).sum();
            let staging_bytes: u64 = self.staging().bufs.iter().map(|b| b.size()).sum();
            (pool, plan_bytes, anchor_bytes, staging_bytes)
        };
        let (mut cur, mut device) = (sample(), None);
        for _ in 0..4 {
            let (dev, after) = (self.device_memory(), sample());
            let unchanged = cur.0.live_bytes == after.0.live_bytes
                && cur.0.cached_bytes == after.0.cached_bytes
                && (cur.1, cur.2, cur.3) == (after.1, after.2, after.3);
            cur = after;
            if unchanged || dev.is_none() {
                device = dev;
                break;
            }
        }
        let uniform_bytes: u64 = self.batch().chunks.iter().map(|c| c.buf.size()).sum();
        MemoryUsage {
            pool: cur.0,
            plan_bytes: cur.1,
            anchor_bytes: cur.2,
            staging_bytes: cur.3,
            uniform_bytes,
            device_allocated_bytes: device.map(|(a, _)| a),
            device_reserved_bytes: device.map(|(_, r)| r),
        }
    }

    /// Drops every cached free buffer in the pool and sweeps cached bind groups holding them.
    pub fn trim_pool(&self) {
        {
            // Lock order: batch -> pool (same as encode/alloc).
            let mut b = self.batch();
            self.pool().clear();
            let _ = self.sweep_binds(&mut b);
        }
        // Retire plan dynamic binds AFTER pool().clear() and dropping `b` so evicted buffers
        // cannot be re-pinned in a concurrent window and `plans` is never locked under `batch`.
        self.retire_plan_dynamic_binds(&Retired::All);
    }

    /// Evicts the least-recently-returned idle buffers from the pool until cached bytes are at most
    /// `max_idle_bytes`, sweeping only retired buffer IDs from the bind-group and forward-plan caches.
    ///
    /// Returns the number of idle bytes evicted (`0` when already within budget, without locking).
    pub fn trim_pool_to_budget(&self, max_idle_bytes: u64) -> u64 {
        if self.inner.vram.pooled_bytes.load(Ordering::Relaxed) <= max_idle_bytes {
            return 0;
        }
        let (evicted, retired) = {
            // Lock order: batch -> pool (same as encode/alloc/trim_pool).
            let mut b = self.batch();
            let evicted = self.pool().evict_to(max_idle_bytes);
            let retired = if evicted > 0 || self.inner.retired.load(Ordering::Acquire) {
                self.sweep_binds(&mut b)
            } else {
                Retired::None
            };
            (evicted, retired)
        };
        // Retire plan dynamic binds AFTER dropping `b` so `plans` is never locked under `batch`.
        self.retire_plan_dynamic_binds(&retired);
        evicted
    }

    /// Computes a safe idle-pool byte budget for dynamic-shape workloads (such as multi-scale training),
    /// keeping hot size-class buffers warm in VRAM while preserving headroom for incoming shapes.
    ///
    /// Uses `75%` of remaining headroom below [`super::VramStats::soft_limit_bytes`] (after live allocations
    /// and pinned forward plans) when a soft limit is active, or falls back to
    /// `max(max_cached_bytes, peak_live_bytes)` when dedicated VRAM is unknown.
    pub fn dynamic_shape_pool_budget(&self) -> u64 {
        let vram = self.vram_stats();
        if vram.soft_limit_bytes > 0 {
            let plan_bytes = self.plans().bytes();
            let used = vram.live_bytes.saturating_add(plan_bytes);
            let headroom = vram.soft_limit_bytes.saturating_sub(used);
            headroom.saturating_sub(headroom / 4)
        } else {
            let max_cached = self.pool().max_cached_bytes;
            max_cached.max(vram.peak_live_bytes)
        }
    }

    /// Reclaims cached pool buffers, plans, anchors, static caches, staging buffers, uniform chunks, and finished
    /// precompiles, submitting and waiting for the GPU to free them. Returns bytes released.
    pub fn release_memory(&self) -> Result<u64> {
        self.drop_finished_precompiles();
        self.bump_plan_epoch();
        let planned = self.clear_plans();
        let anchors: u64 = lock_unpoison(&self.inner.anchors).entries.drain(..).map(|e| e.buf.size()).sum();
        let old_static = {
            let mut cache = lock_unpoison(&self.inner.static_cache);
            cache.generation = cache.generation.wrapping_add(1);
            std::mem::take(&mut cache.entries)
        };
        drop(old_static);
        let released = {
            let mut b = self.lock_for_submit();
            let cached = {
                let mut pool = self.pool();
                let c = pool.stats().cached_bytes;
                pool.clear();
                c
            };
            self.submit(&mut b);
            let staged: u64 = {
                let mut free = self.staging();
                free.generation += 1;
                free.bufs.drain(..).map(|b| b.size()).sum()
            };
            b.chunks.clear();
            b.binds.clear();
            self.pool().take_retired();
            cached + staged + planned + anchors
        };
        self.wait_idle()?;
        Ok(released)
    }

    /// Look up or build a static GPU-backed value scoped to this context (reclaimed on [`Self::release_memory`]).
    pub fn cached_static_value<T, E>(
        &self,
        namespace: u8,
        key: &[u64],
        cap: usize,
        make: impl FnOnce() -> std::result::Result<T, E>,
    ) -> std::result::Result<Arc<T>, E>
    where
        T: std::any::Any + Send + Sync,
    {
        let generation = {
            let mut cache = lock_unpoison(&self.inner.static_cache);
            if let Some(val) = touch_static::<T>(&mut cache.entries, namespace, key) {
                return Ok(val);
            }
            cache.generation
        };
        let val = Arc::new(make()?);
        if cap > 0 {
            let mut evicted = None;
            {
                let mut cache = lock_unpoison(&self.inner.static_cache);
                if cache.generation != generation {
                    return Ok(val);
                }
                if let Some(existing) = touch_static::<T>(&mut cache.entries, namespace, key) {
                    return Ok(existing);
                }
                if cache.entries.iter().filter(|e| e.namespace == namespace).count() >= cap
                    && let Some(evict) = cache.entries.iter().position(|e| e.namespace == namespace)
                {
                    evicted = Some(cache.entries.remove(evict));
                }
                cache.entries.push(StaticCacheEntry { namespace, key: key.to_vec(), value: val.clone() });
            }
            drop(evicted);
        }
        Ok(val)
    }

    /// Returns a cached device buffer holding packed `(x, y, stride)` anchor words.
    pub(crate) fn cached_anchors(&self, points: &[[f32; 2]], strides: &[f32]) -> Result<wgpu::Buffer> {
        if points.len() != strides.len() {
            return Err(GpuError::Shape(format!(
                "cached_anchors: {} points vs {} strides",
                points.len(),
                strides.len()
            )));
        }
        let n_words = points
            .len()
            .checked_mul(3)
            .ok_or_else(|| GpuError::Limit("cached_anchors: anchor table size overflow".into()))?;
        let bytes = (n_words as u64)
            .checked_mul(4)
            .ok_or_else(|| GpuError::Limit("cached_anchors: anchor table byte overflow".into()))?
            .max(wgpu::COPY_BUFFER_ALIGNMENT);
        limit_error_if!(
            bytes > self.inner.caps.max_buffer_size,
            format!("cached_anchors: {}", self.limit_diagnostic(bytes, AllocationKind::Buffer))
        );
        let mut hasher = Fx::default();
        hasher.write_usize(points.len());
        for (p, s) in points.iter().zip(strides) {
            hasher.write_u32(p[0].to_bits());
            hasher.write_u32(p[1].to_bits());
            hasher.write_u32(s.to_bits());
        }
        let key = hasher.finish();
        let matches = |words: &[u32]| {
            words.len() == n_words
                && points.iter().zip(strides).enumerate().all(|(i, (p, s))| {
                    words[3 * i] == p[0].to_bits()
                        && words[3 * i + 1] == p[1].to_bits()
                        && words[3 * i + 2] == s.to_bits()
                })
        };
        if let Some(buf) = lock_unpoison(&self.inner.anchors).touch(key, matches) {
            return Ok(buf);
        }
        let mut words = Vec::with_capacity(n_words);
        for (p, s) in points.iter().zip(strides) {
            words.extend([p[0].to_bits(), p[1].to_bits(), s.to_bits()]);
        }
        let buf = self.create_buf_oom_guarded(
            "folo-gpu cached anchors",
            bytes,
            wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            false,
        )?;
        if !words.is_empty() {
            let _write = self.device_use()?;
            // No drain: no queued batch can use a buffer made just above.
            self.inner.queue.write_buffer(&buf, 0, bytemuck::cast_slice(&words));
        }
        let mut cache = lock_unpoison(&self.inner.anchors);
        if let Some(existing) = cache.touch(key, matches) {
            return Ok(existing);
        }
        if cache.entries.len() >= MAX_ANCHOR_CACHE {
            let lru = (0..cache.entries.len()).min_by_key(|&i| cache.entries[i].used).expect("not empty");
            cache.entries.swap_remove(lru);
        }
        cache.tick += 1;
        let tick = cache.tick;
        cache.entries.push(AnchorEntry { key, words, buf: buf.clone(), used: tick });
        Ok(buf)
    }

    fn oom_diagnostic(&self, requested_bytes: u64, reason: &str) -> String {
        let v = self.vram_stats();
        let dedicated = if v.dedicated_bytes > 0 {
            format!(", dedicated {:.2} GiB", v.dedicated_bytes as f64 / (1u64 << 30) as f64)
        } else {
            String::new()
        };
        format!(
            "failed to allocate {requested_bytes} bytes ({:.1} MiB): {reason} \
             [live {:.1} MiB, pooled {:.1} MiB, peak live {:.1} MiB{dedicated}]",
            requested_bytes as f64 / (1u64 << 20) as f64,
            v.live_bytes as f64 / (1u64 << 20) as f64,
            v.pooled_bytes as f64 / (1u64 << 20) as f64,
            v.peak_live_bytes as f64 / (1u64 << 20) as f64,
        )
    }

    pub(super) fn try_create_buf_oom(
        &self,
        label: &'static str,
        size: u64,
        usage: wgpu::BufferUsages,
        mapped: bool,
    ) -> Result<wgpu::Buffer> {
        self.check_lost()?;
        limit_error_if!(
            size > self.inner.caps.max_buffer_size,
            self.limit_diagnostic(size, alloc_kind(usage))
        );
        #[cfg(not(target_arch = "wasm32"))]
        {
            let _guard = lock_unpoison(&self.inner.oom_alloc_lock);
            let scope = self.inner.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
            let buf = super::device_buf(&self.inner.device, label, size, usage, mapped);
            let oom = pollster::block_on(scope.pop());
            drop(_guard);
            if let Some(err) = oom {
                drop(buf);
                return Err(GpuError::OutOfMemory(self.oom_diagnostic(size, &err.to_string())));
            }
            Ok(buf)
        }
        #[cfg(target_arch = "wasm32")]
        {
            let buf = super::device_buf(&self.inner.device, label, size, usage, mapped);
            if let Some(msg) = self.take_oom_error() {
                drop(buf);
                return Err(GpuError::OutOfMemory(self.oom_diagnostic(size, &msg)));
            }
            Ok(buf)
        }
    }

    /// Creates a driver buffer inside an `OutOfMemory` error scope, reclaiming all idle caches via
    /// [`Self::release_memory`] and retrying once on `OutOfMemory`.
    pub(super) fn create_buf_oom_guarded(
        &self,
        label: &'static str,
        size: u64,
        usage: wgpu::BufferUsages,
        mapped: bool,
    ) -> Result<wgpu::Buffer> {
        match self.try_create_buf_oom(label, size, usage, mapped) {
            Ok(buf) => Ok(buf),
            Err(GpuError::OutOfMemory(_)) => {
                let _ = self.release_memory();
                self.inner.vram.pressure_trims.fetch_add(1, Ordering::Relaxed);
                self.try_create_buf_oom(label, size, usage, mapped)
            }
            Err(e) => Err(e),
        }
    }

    /// Proactively trims idle pooled buffers under VRAM pressure without touching live tensors or
    /// cached forward plans, sweeping retired bind groups and polling so the driver can reclaim blocks.
    fn trim_pool_for_pressure(&self, requested: u64, soft_limit: u64) -> Result<()> {
        let (evicted, over_soft_live) = {
            // Lock order: batch -> pool (same as trim_pool / release_memory).
            let mut b = self.lock_for_submit();
            let (evicted, over_soft_live) = {
                let mut pool = self.pool();
                let live = pool.stats().live_bytes;
                let target = soft_limit.saturating_sub(live.saturating_add(requested));
                (pool.evict_to(target), live.saturating_add(requested) > soft_limit)
            };
            if evicted > 0 {
                self.inner.vram.pressure_trims.fetch_add(1, Ordering::Relaxed);
                self.sweep_binds_locked(&mut b);
                self.submit(&mut b);
            }
            (evicted, over_soft_live)
        };
        // `b` dropped above: `batch` is released and any swept buffers have already been retired
        // from plan dynamic bind caches before we wait/poll so the driver can reclaim their VRAM.
        if evicted > 0 {
            if over_soft_live {
                self.wait_idle()?;
            } else {
                #[cfg(not(target_arch = "wasm32"))]
                let _ = self.poll_checked(wgpu::PollType::Poll);
            }
        }
        Ok(())
    }

    pub(super) fn alloc_usage(&self, bytes: u64, usage: wgpu::BufferUsages) -> Result<GpuBuffer> {
        let kind = alloc_kind(usage);
        let limit = self.memory_limits().single_buffer_limit(kind);
        let Some(class) = aligned_within_limit(bytes, limit) else {
            return Err(GpuError::Limit(self.limit_diagnostic(bytes, kind)));
        };
        // Fast path: reuse an idle pooled buffer with zero pressure checks or error scopes.
        if let Some(buf) = self.pool().take_hit(class, usage) {
            return Ok(self.wrap_pooled(buf, class));
        }
        // Slow path: fresh driver allocation with VRAM pressure trimming and OOM guard.
        self.check_lost()?;
        if let Some(msg) = self.take_oom_error() {
            return Err(GpuError::OutOfMemory(self.oom_diagnostic(class, &msg)));
        }
        let vram = self.vram_stats();
        if vram.soft_limit_bytes > 0
            && vram.pooled_bytes > 0
            && vram.live_bytes.saturating_add(vram.pooled_bytes).saturating_add(class) > vram.soft_limit_bytes
        {
            self.trim_pool_for_pressure(class, vram.soft_limit_bytes)?;
        }
        let evicted = self.pool().prepare_miss(class, usage);
        // Always sweep pending retirements (including buffers discarded on `give()` while leaving the
        // pool empty so `prepare_miss()` returns 0) before requesting a fresh driver allocation.
        let retired = if evicted > 0 || self.inner.retired.load(Ordering::Acquire) {
            let mut b = self.batch();
            self.sweep_binds(&mut b)
        } else {
            Retired::None
        };
        self.retire_plan_dynamic_binds(&retired);
        let buf = self.create_buf_oom_guarded("folo-gpu pooled", class, usage, false)?;
        self.pool().commit_miss(&buf, class, usage);
        Ok(self.wrap_pooled(buf, class))
    }

    /// Start pending native queue writes without waiting or submitting the open
    /// compute batch. Use once after a group of uploads that may have no later dispatch.
    /// Batches already handed to the submission threads go first.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn submit_uploads(&self) -> Result<()> {
        self.drain_submits();
        let _access = self.device_use()?;
        self.inner.queue.submit([]);
        self.inner.stats.submissions.fetch_add(1, Ordering::Relaxed);
        self.check_lost()
    }

    fn take_staging(&self, class: u64, label: &'static str) -> Result<(wgpu::Buffer, u64)> {
        self.check_lost()?;
        let pop = |free: &mut StagingFree| {
            free.bufs.iter().position(|b| b.size() == class).map(|i| free.bufs.swap_remove(i))
        };
        let (reused, try_poll, generation) = {
            let mut free = self.staging();
            let reused = pop(&mut free);
            let try_poll = reused.is_none() && free.in_flight > 0;
            (reused, try_poll, free.generation)
        };
        #[cfg(not(target_arch = "wasm32"))]
        let (reused, generation) = match reused {
            Some(b) => (Some(b), generation),
            None if try_poll => {
                self.poll_checked(wgpu::PollType::Poll)?;
                let mut free = self.staging();
                (pop(&mut free), free.generation)
            }
            None => (None, generation),
        };
        #[cfg(target_arch = "wasm32")]
        let _ = try_poll;
        Ok(match reused {
            Some(b) => (b, generation),
            None => {
                #[cfg(not(target_arch = "wasm32"))]
                let b = self.new_staging(label, class)?;
                #[cfg(target_arch = "wasm32")]
                let b = self.create_buf_oom_guarded(
                    label,
                    class,
                    wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_SRC,
                    true,
                )?;
                (b, self.staging().generation)
            }
        })
    }

    fn stage_aligned<R>(
        &self,
        len: u64,
        kind: AllocationKind,
        label: &'static str,
        taint: bool,
        fill: impl FnOnce(wgpu::BufferViewMut, u64) -> R,
    ) -> Result<(wgpu::Buffer, u64, u64, R)> {
        let limit = self.memory_limits().single_buffer_limit(kind);
        let size = len
            .checked_next_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT)
            .map(|s| s.max(wgpu::COPY_BUFFER_ALIGNMENT))
            .filter(|&s| aligned_within_limit(s, limit).is_some())
            .ok_or_else(|| GpuError::Limit(self.limit_diagnostic(len, kind)))?;
        let class = staging_size(size, self.inner.caps.max_buffer_size);
        if taint {
            self.record_taint("an upload");
        }
        let (buf, generation) = self.take_staging(class, label)?;
        let access = self.device_use()?;
        let written = buf
            .slice(..size)
            .get_mapped_range_mut()
            .map(|view| fill(view, size))
            .map_err(|e| self.or_lost(GpuError::Map(e.to_string())));
        buf.unmap();
        drop(access);
        self.check_lost()?;
        Ok((buf, size, generation, written?))
    }

    /// Copies `data` into a pooled host-visible staging buffer for [`GpuContext::upload_staged`].
    pub fn stage(&self, data: &[u8]) -> Result<Staged> {
        let len = data.len() as u64;
        let (buf, _, generation, ()) =
            self.stage_aligned(len, AllocationKind::Buffer, "folo-gpu staging", false, |mut view, size| {
                view.slice(..data.len()).copy_from_slice(data);
                if (size as usize) > data.len() {
                    view.slice(data.len()..size as usize).fill(0);
                }
            })?;
        Ok(Staged {
            buf: Some(buf),
            len,
            ctx: Arc::downgrade(&self.inner),
            generation,
            uploaded: AtomicBool::new(false),
            traced: AtomicBool::new(false),
        })
    }

    /// Uploads `len` bytes written directly by `fill` into a reused mapped staging buffer, flushing the copy.
    pub fn upload_with<R>(
        &self,
        len: u64,
        fill: impl FnOnce(wgpu::WriteOnly<'_, [u8]>) -> R,
    ) -> Result<(GpuBuffer, R)> {
        let Ok(len_usize) = usize::try_from(len) else {
            return Err(GpuError::Limit(format!(
                "upload_with: buffer of {len} bytes exceeds host address space (usize::MAX = {})",
                usize::MAX
            )));
        };
        let (buf, len4, generation, r) = self.stage_aligned(
            len,
            AllocationKind::Storage,
            "folo-gpu upload staging",
            true,
            |mut view, _| fill(view.slice(..len_usize)),
        )?;
        let out = self.alloc(len4)?;
        let captured = self.copy_recorded(&buf, 0, out.raw(), 0, len4);
        self.flush();
        self.check_lost()?;
        if !captured {
            self.recycle_staging(buf, generation);
        }
        Ok((out, r))
    }

    /// Copies `staged` into a new pooled storage buffer in stream order (no submission, no wait).
    pub fn upload_staged(&self, staged: &Staged) -> Result<GpuBuffer> {
        self.record_taint("an upload");
        self.check_lost()?;
        let out = self.alloc(staged.len.max(1))?;
        let len = staged.len.next_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT);
        let buf = staged.buf.as_ref().expect("live Staged holds its buffer");
        if self.copy_recorded(buf, 0, out.raw(), 0, len.min(buf.size())) {
            staged.traced.store(true, Ordering::Release);
        }
        staged.uploaded.store(true, Ordering::Release);
        Ok(out)
    }

    /// Writes `data` at 4-byte-aligned `offset` of `buf`, ordered after all previously encoded work.
    pub fn write(&self, buf: &GpuBuffer, offset: u64, data: &[u8]) -> Result<()> {
        if !offset.is_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT) {
            return Err(GpuError::Shape(format!("write offset {offset} is not 4-byte aligned")));
        }
        if offset + data.len() as u64 > buf.size() {
            return Err(GpuError::Shape(format!(
                "write of {} bytes at {offset} overruns a {}-byte buffer",
                data.len(),
                buf.size()
            )));
        }
        if data.is_empty() {
            return Ok(());
        }
        self.record_taint("an upload");
        // Flush first so `write_buffer` cannot overtake unsubmitted commands reading `buf`.
        self.flush();
        // A flush can run a callback which requests destruction. Check
        // after it returns and before queuing any bytes on the device.
        let _write = self.device_use()?;
        if data.len().is_multiple_of(4) {
            self.inner.queue.write_buffer(buf.raw(), offset, data);
        } else {
            let mut padded = data.to_vec();
            padded.resize(data.len().next_multiple_of(4), 0);
            self.inner.queue.write_buffer(buf.raw(), offset, &padded);
        }
        Ok(())
    }
}
