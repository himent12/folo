//! Device memory: allocation from the buffer pool, uploads (direct, staged on another thread, or written into
//! reused staging buffers) and giving cached memory back to the driver.

use std::hash::Hasher as _;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use super::binds::Fx;
use super::{AnchorEntry, GpuContext, MAX_ANCHOR_CACHE, STAGING_KEEP, Staged};
use crate::error::{GpuError, Result};
use crate::memory_budget::{
    AllocationKind, HeadroomEstimate, MemoryBudget, MemoryLimits, MemoryUsage, PeakMemory,
    aligned_within_limit,
};
use crate::pool::{GpuBuffer, PoolStats};

impl GpuContext {
    /// Buffer pool counters.
    pub fn pool_stats(&self) -> PoolStats {
        self.inner.pool.lock().expect("pool lock").stats()
    }

    /// Snapshot of live, cached, and peak pooled buffer bytes.
    pub fn peak_memory(&self) -> PeakMemory {
        self.inner.pool.lock().expect("pool lock").peak_memory()
    }

    /// Atomically reads [`PeakMemory`] and resets the pool's peak watermarks to the current live and held bytes.
    pub fn take_peak_memory(&self) -> PeakMemory {
        self.inner.pool.lock().expect("pool lock").take_peak()
    }

    /// Device memory wgpu's allocator holds for this context, `(allocated, reserved)` bytes: the sum of the live
    /// allocations and of the memory blocks they are carved from, which is what the driver has given the process.
    /// `None` where wgpu cannot report it (the browser, Metal, GL).
    pub fn device_memory(&self) -> Option<(u64, u64)> {
        self.inner
            .device
            .generate_allocator_report()
            .map(|r| (r.total_allocated_bytes, r.total_reserved_bytes))
    }

    /// Restart the pool's peak-memory counters ([`PoolStats::peak_live_bytes`] from the current live bytes,
    /// [`PoolStats::peak_held_bytes`] from the live plus cached bytes).
    pub fn reset_peak_memory(&self) {
        self.inner.pool.lock().expect("pool lock").reset_peak();
    }

    /// Hardware per-buffer limits and dedicated VRAM total for this context.
    pub fn memory_limits(&self) -> MemoryLimits {
        MemoryLimits::from_capabilities(&self.inner.caps, self.inner.summary.memory_bytes)
    }

    /// Current GPU memory usage snapshot across the buffer pool, plan-exclusive allocations, anchor cache, upload
    /// staging, uniform arena chunks, and wgpu's allocator report (when available).
    ///
    /// Samples the tracked caches before and after querying wgpu's allocator report so cache subtraction never mixes
    /// observations from two different points in time; if concurrent threads mutate the caches across retries, the
    /// driver allocator fields are omitted so [`MemoryUsage::effective_live_bytes`] falls back conservatively to the
    /// tracked live counters.
    pub fn memory_usage(&self) -> MemoryUsage {
        const MAX_ATTEMPTS: usize = 4;
        let sample_caches = || {
            let pool = self.pool_stats();
            let plan_bytes = self.plans().exclusive_bytes();
            let anchor_bytes: u64 = self
                .inner
                .anchors
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .entries
                .iter()
                .map(|e| e.buf.size())
                .sum();
            let staging_bytes: u64 =
                self.inner.staging.lock().expect("staging lock").bufs.iter().map(|b| b.size()).sum();
            (pool, plan_bytes, anchor_bytes, staging_bytes)
        };

        let mut last = sample_caches();
        for _ in 0..MAX_ATTEMPTS {
            let (pool, plan_bytes, anchor_bytes, staging_bytes) = last;
            let device = self.device_memory();
            let after = sample_caches();
            let unchanged = pool.live_bytes == after.0.live_bytes
                && pool.cached_bytes == after.0.cached_bytes
                && plan_bytes == after.1
                && anchor_bytes == after.2
                && staging_bytes == after.3;
            if unchanged || device.is_none() {
                let uniform_bytes: u64 =
                    self.inner.batch.lock().expect("batch lock").chunks.iter().map(|c| c.buf.size()).sum();
                let (device_allocated_bytes, device_reserved_bytes) = match device {
                    Some((a, r)) => (Some(a), Some(r)),
                    None => (None, None),
                };
                return MemoryUsage {
                    pool: after.0,
                    plan_bytes: after.1,
                    anchor_bytes: after.2,
                    staging_bytes: after.3,
                    uniform_bytes,
                    device_allocated_bytes,
                    device_reserved_bytes,
                };
            }
            last = after;
        }

        let (pool, plan_bytes, anchor_bytes, staging_bytes) = last;
        let uniform_bytes: u64 =
            self.inner.batch.lock().expect("batch lock").chunks.iter().map(|c| c.buf.size()).sum();
        MemoryUsage {
            pool,
            plan_bytes,
            anchor_bytes,
            staging_bytes,
            uniform_bytes,
            device_allocated_bytes: None,
            device_reserved_bytes: None,
        }
    }

    /// Lightweight per-buffer limit diagnostic using only immutable device limits and pool counters.
    ///
    /// Deliberately avoids acquiring the command-batch lock or querying the driver allocator so oversized
    /// allocation errors cannot deadlock if invoked re-entrantly (for example from a wgpu completion callback).
    fn limit_diagnostic(&self, requested_bytes: u64, kind: AllocationKind) -> String {
        MemoryBudget::new(self.memory_limits(), MemoryUsage::from_pool(self.pool_stats()))
            .format_limit_diagnostic(requested_bytes, kind)
    }

    /// Live [`MemoryBudget`] backed by this device's `wgpu::Limits`, dedicated VRAM, and current pool/allocator
    /// usage.
    pub fn memory_budget(&self) -> MemoryBudget {
        MemoryBudget::new(self.memory_limits(), self.memory_usage())
    }

    /// Estimates headroom for a single allocation of `bytes` against this context's live [`MemoryBudget`].
    pub fn estimate_headroom(&self, bytes: u64, kind: AllocationKind) -> HeadroomEstimate {
        self.memory_budget().estimate_headroom(bytes, kind)
    }

    /// Drops every cached (free) buffer in the pool and lowers its cap back to the live bytes (wgpu frees the memory
    /// at its next submission or poll; [`GpuContext::release_memory`] also makes it happen now). Cached bind groups
    /// that hold those buffers are dropped too.
    pub fn trim_pool(&self) {
        // The batch lock first, the order `alloc` inside an encode takes them in.
        let mut b = self.inner.batch.lock().expect("batch lock");
        self.inner.pool.lock().expect("pool lock").clear();
        self.sweep_binds(&mut b);
    }

    /// Gives the pool's cached buffers back to the driver now: [`GpuContext::trim_pool`], then submits the open
    /// batch and waits for the GPU, so wgpu frees the dropped buffers instead of holding them until the next
    /// submission, and drops the idle staging buffers of [`GpuContext::upload_with`]. Returns the bytes released.
    ///
    /// For a long-lived process between jobs (`folo serve` after a training run, or once inference has been idle):
    /// the pool otherwise keeps up to the job's high-water mark of buffers, gigabytes after a training run, which
    /// other processes on the same GPU then have to page around. Buffers still in use stay; a dropped buffer still
    /// read by encoded work is freed only once that work is done (wgpu keeps it alive until then). Pipelines
    /// precompile workers finished that no thread has taken ([`GpuContext::precompile`]: a list of another shape
    /// names kernels this process never used) are dropped too; ones still queued or compiling stay.
    pub fn release_memory(&self) -> Result<u64> {
        self.drop_finished_precompiles();
        self.bump_plan_epoch();
        let planned = self.plans().clear();
        let anchors = self.clear_anchors();
        // Drop cached static tensors before `pool.clear()` so any pooled GPU buffers they hold return to the pool
        // and are reclaimed immediately below.
        self.clear_static_cache();
        let released = {
            // The batch lock first (the order `alloc` inside an encode takes them in), so nothing encodes between
            // the trim and the submission below.
            let mut b = self.inner.batch.lock().expect("batch lock");
            let released = {
                let mut pool = self.inner.pool.lock().expect("pool lock");
                let cached = pool.stats().cached_bytes;
                pool.clear();
                cached
            };
            self.submit(&mut b);
            // The idle upload staging buffers (host memory the driver pins); those still being mapped again are
            // dropped when their map completes.
            let staged: u64 = {
                let mut free = self.inner.staging.lock().expect("staging lock");
                free.generation += 1;
                free.bufs.drain(..).map(|b| b.size()).sum()
            };
            // The uniform arena too (recreated on the next dispatch): its 64 KiB chunks are allocated mid-job, and a
            // live one keeps the driver allocator's whole memory block (up to 256 MiB) from being freed. Cached bind
            // groups hold chunks and pool buffers alive, so they go as well.
            b.chunks.clear();
            b.binds.clear();
            self.inner.pool.lock().expect("pool lock").take_retired();
            released + staged + planned + anchors
        };
        self.wait_idle()?;
        Ok(released)
    }

    /// Drops every cached anchor table and returns the device bytes freed.
    fn clear_anchors(&self) -> u64 {
        let mut cache = self.inner.anchors.lock().unwrap_or_else(|p| p.into_inner());
        cache.entries.drain(..).map(|e| e.buf.size()).sum()
    }

    /// Drops every cached downstream static value tied to this context.
    fn clear_static_cache(&self) {
        let old = {
            let mut cache = self.inner.static_cache.lock().unwrap_or_else(|p| p.into_inner());
            cache.generation = cache.generation.wrapping_add(1);
            std::mem::take(&mut cache.entries)
        };
        drop(old);
    }

    /// Number of entries currently held in this context's static value cache (for tests).
    pub fn static_cache_len(&self) -> usize {
        self.inner.static_cache.lock().unwrap_or_else(|p| p.into_inner()).entries.len()
    }

    /// Look up or build a static GPU-backed value scoped to this context (and reclaimed on
    /// [`GpuContext::release_memory`]), with a per-`namespace` LRU cap of `cap`.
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
            let mut cache = self.inner.static_cache.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(pos) = cache
                .entries
                .iter()
                .position(|e| e.namespace == namespace && e.key.as_slice() == key && e.value.is::<T>())
                && let Ok(val) = cache.entries[pos].value.clone().downcast::<T>()
            {
                let entry = cache.entries.remove(pos);
                cache.entries.push(entry);
                return Ok(val);
            }
            cache.generation
        };
        let val = Arc::new(make()?);
        if cap > 0 {
            let mut evicted = None;
            {
                let mut cache = self.inner.static_cache.lock().unwrap_or_else(|p| p.into_inner());
                // Skip inserting if `release_memory()` cleared the cache while `make()` was in flight.
                if cache.generation != generation {
                    return Ok(val);
                }
                if let Some(pos) = cache
                    .entries
                    .iter()
                    .position(|e| e.namespace == namespace && e.key.as_slice() == key && e.value.is::<T>())
                    && let Ok(existing) = cache.entries[pos].value.clone().downcast::<T>()
                {
                    let entry = cache.entries.remove(pos);
                    cache.entries.push(entry);
                    return Ok(existing);
                }
                let ns_count = cache.entries.iter().filter(|e| e.namespace == namespace).count();
                if ns_count >= cap
                    && let Some(evict) = cache.entries.iter().position(|e| e.namespace == namespace)
                {
                    evicted = Some(cache.entries.remove(evict));
                }
                cache.entries.push(super::StaticCacheEntry {
                    namespace,
                    key: key.to_vec(),
                    value: val.clone(),
                });
            }
            drop(evicted);
        }
        Ok(val)
    }

    /// Cached device-resident anchor tables currently held (for tests).
    #[cfg(test)]
    pub(crate) fn anchor_cache_len(&self) -> usize {
        self.inner.anchors.lock().unwrap_or_else(|p| p.into_inner()).entries.len()
    }

    /// Returns a device buffer holding the packed `(x, y, stride)` anchor words (`3 * points.len()` `u32`s),
    /// reusing a cached copy across training steps so static anchor tables are uploaded once per image size.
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
        if bytes > self.inner.caps.max_buffer_size {
            return Err(GpuError::Limit(format!(
                "cached_anchors: {}",
                self.limit_diagnostic(bytes, AllocationKind::Buffer)
            )));
        }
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
        {
            let mut cache = self.inner.anchors.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(pos) = cache.entries.iter().position(|e| e.key == key && matches(&e.words)) {
                cache.tick += 1;
                let tick = cache.tick;
                cache.entries[pos].used = tick;
                return Ok(cache.entries[pos].buf.clone());
            }
        }
        let mut words = Vec::with_capacity(n_words);
        for (p, s) in points.iter().zip(strides) {
            words.push(p[0].to_bits());
            words.push(p[1].to_bits());
            words.push(s.to_bits());
        }
        let buf = self.inner.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("folo-gpu cached anchors"),
            size: bytes,
            usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        if !words.is_empty() {
            self.inner.queue.write_buffer(&buf, 0, bytemuck::cast_slice(&words));
        }
        let mut cache = self.inner.anchors.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(pos) = cache.entries.iter().position(|e| e.key == key && matches(&e.words)) {
            cache.tick += 1;
            let tick = cache.tick;
            cache.entries[pos].used = tick;
            return Ok(cache.entries[pos].buf.clone());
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

    /// Sets the pool's [`crate::pool::BufferPool::max_cached_bytes`] (for tests).
    #[cfg(test)]
    pub(crate) fn set_pool_cap(&self, bytes: u64) {
        self.inner.pool.lock().expect("pool lock").max_cached_bytes = bytes;
    }

    /// Idle staging buffers of [`GpuContext::upload_with`] (for tests).
    #[cfg(test)]
    pub(crate) fn idle_staging(&self) -> usize {
        self.inner.staging.lock().expect("staging lock").bufs.len()
    }

    /// Allocates a storage buffer of at least `bytes` bytes from the pool. Its contents are unspecified.
    pub fn alloc(&self, bytes: u64) -> Result<GpuBuffer> {
        let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
        self.alloc_usage(bytes, usage)
    }

    pub(super) fn alloc_usage(&self, bytes: u64, usage: wgpu::BufferUsages) -> Result<GpuBuffer> {
        let storage = usage.contains(wgpu::BufferUsages::STORAGE);
        let kind = if storage { AllocationKind::Storage } else { AllocationKind::Buffer };
        let limit = self.memory_limits().single_buffer_limit(kind);
        let Some(class) = aligned_within_limit(bytes, limit) else {
            return Err(GpuError::Limit(self.limit_diagnostic(bytes, kind)));
        };
        let buf = self.inner.pool.lock().expect("pool lock").take(&self.inner.device, class, usage);
        self.record_taken(&buf);
        Ok(GpuBuffer::new(buf, class, self.inner.pool.clone()))
    }

    /// Uploads `data` into a new pooled storage buffer.
    pub fn upload(&self, data: &[u8]) -> Result<GpuBuffer> {
        let buf = self.alloc(data.len() as u64)?;
        self.write(&buf, 0, data)?;
        Ok(buf)
    }

    /// Takes a mapped staging buffer of size `class` from the idle pool (pumping completed `map_async` callbacks
    /// once on native targets when remaps are in flight), or allocates a new `MAP_WRITE | COPY_SRC` buffer mapped
    /// at creation. Returns `(buffer, generation)`.
    fn take_staging(&self, class: u64, label: &'static str) -> Result<(wgpu::Buffer, u64)> {
        if let Some(why) = self.lost_reason() {
            return Err(GpuError::DeviceLost(why));
        }
        let (reused, try_poll, generation) = {
            let mut free = self.inner.staging.lock().expect("staging lock");
            let reused = free.bufs.iter().position(|b| b.size() == class).map(|i| free.bufs.swap_remove(i));
            let try_poll = reused.is_none() && free.in_flight > 0;
            (reused, try_poll, free.generation)
        };
        #[cfg(not(target_arch = "wasm32"))]
        let (reused, generation) = match reused {
            Some(b) => (Some(b), generation),
            None if try_poll => {
                self.poll_checked(wgpu::PollType::Poll)?;
                let mut free = self.inner.staging.lock().expect("staging lock");
                let next_gen = free.generation;
                let buf = free.bufs.iter().position(|b| b.size() == class).map(|i| free.bufs.swap_remove(i));
                (buf, next_gen)
            }
            None => (None, generation),
        };
        #[cfg(target_arch = "wasm32")]
        let _ = try_poll;
        let buf = reused.unwrap_or_else(|| {
            self.inner.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: class,
                usage: wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: true,
            })
        });
        Ok((buf, generation))
    }

    /// Re-maps an unmapped staging buffer whose GPU copies have all been submitted, returning it to the idle
    /// staging pool once the map completes if `generation` is still current.
    pub(super) fn recycle_staging(&self, buf: wgpu::Buffer, generation: u64) {
        if self.is_lost() {
            return;
        }
        let free = self.inner.staging.clone();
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
                // The most recently used sizes stay.
                if free.bufs.len() == STAGING_KEEP {
                    free.bufs.remove(0);
                }
                free.bufs.push(again);
            }
        });
    }

    /// Copies `data` into a pooled host-visible staging buffer (already mapped), ready for
    /// [`GpuContext::upload_staged`]. This touches neither the command batch nor the queue, so another thread can
    /// stage the next batch of inputs while this one encodes and the GPU runs: the host-side copy leaves the
    /// critical path, and the device copy is one transfer command in stream order. Dropping the returned
    /// [`Staged`] returns the buffer to the staging pool once its copy has been submitted.
    pub fn stage(&self, data: &[u8]) -> Result<Staged> {
        let len = data.len() as u64;
        let Some(size) = len
            .checked_next_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT)
            .map(|s| s.max(wgpu::COPY_BUFFER_ALIGNMENT))
        else {
            return Err(GpuError::Limit(self.limit_diagnostic(len, AllocationKind::Buffer)));
        };
        if size > self.inner.caps.max_buffer_size {
            return Err(GpuError::Limit(self.limit_diagnostic(len, AllocationKind::Buffer)));
        }
        let class = aligned_within_limit(size, self.inner.caps.max_buffer_size).unwrap_or(size);
        let (buf, generation) = self.take_staging(class, "folo-gpu staging")?;
        let copied = buf
            .slice(..size)
            .get_mapped_range_mut()
            .map(|mut view| {
                view.slice(..data.len()).copy_from_slice(data);
                if (size as usize) > data.len() {
                    view.slice(data.len()..size as usize).fill(0);
                }
            })
            .map_err(|e| self.or_lost(GpuError::Map(e.to_string())));
        buf.unmap();
        copied?;
        Ok(Staged {
            buf: Some(buf),
            len,
            ctx: Arc::downgrade(&self.inner),
            generation,
            uploaded: AtomicBool::new(false),
            traced: AtomicBool::new(false),
        })
    }

    /// Uploads `len` bytes that `fill` writes straight into host-visible staging memory, into a new pooled storage
    /// buffer. `fill` gets the mapped bytes as a [`wgpu::WriteOnly`] slice (it can be split and written from
    /// several threads; bytes it leaves unwritten are unspecified). The copy is encoded after all work so far
    /// and the open batch is submitted (no wait).
    ///
    /// Unlike [`GpuContext::upload`] (`Queue::write_buffer`, which copies into a fresh staging allocation of
    /// wgpu's), the staging buffers are reused: once the GPU has copied out of one it is mapped again and kept
    /// for the next upload of the same size class (the last few are kept), so a stream of predictions writes its
    /// pixels once, into memory that is already mapped and paged in.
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
        let Some(len4) = len
            .checked_next_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT)
            .map(|s| s.max(wgpu::COPY_BUFFER_ALIGNMENT))
        else {
            return Err(GpuError::Limit(self.limit_diagnostic(len, AllocationKind::Storage)));
        };
        let storage_limit = self.memory_limits().single_buffer_limit(AllocationKind::Storage);
        if aligned_within_limit(len4, storage_limit).is_none() {
            return Err(GpuError::Limit(self.limit_diagnostic(len, AllocationKind::Storage)));
        }
        let class = aligned_within_limit(len4, self.inner.caps.max_buffer_size).unwrap_or(len4);
        self.record_taint("an upload");
        let (buf, generation) = self.take_staging(class, "folo-gpu upload staging")?;
        let written = buf
            .slice(..len4)
            .get_mapped_range_mut()
            .map(|mut view| fill(view.slice(..len_usize)))
            .map_err(|e| self.or_lost(GpuError::Map(e.to_string())));
        buf.unmap();
        let r = written?;
        let out = self.alloc(len4)?;
        let captured = self.copy_recorded(&buf, 0, out.raw(), 0, len4);
        // A buffer may only be mapped again once the work that reads it is submitted; if this exact copy was
        // captured by a trace or plan recording, skip recycling so replay never reads a remapped staging buffer.
        self.flush();
        if !captured {
            self.recycle_staging(buf, generation);
        }
        Ok((out, r))
    }

    /// A pooled storage buffer holding the bytes of `staged`, filled by a copy encoded after all work so far
    /// (no submission, no wait).
    pub fn upload_staged(&self, staged: &Staged) -> Result<GpuBuffer> {
        self.record_taint("an upload");
        let out = self.alloc(staged.len.max(1))?;
        let len = staged.len.next_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT);
        let buf = staged.buf.as_ref().expect("live Staged holds its buffer");
        let captured = self.copy_recorded(buf, 0, out.raw(), 0, len.min(buf.size()));
        if captured {
            staged.traced.store(true, Ordering::Release);
        }
        staged.uploaded.store(true, Ordering::Release);
        Ok(out)
    }

    /// Writes `data` at byte `offset` of `buf`, ordered after all work encoded so far.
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
        // `Queue::write_buffer` runs before the next submission's commands, so submit what is open first:
        // otherwise a pooled buffer still read by unsubmitted work would be overwritten early.
        self.flush();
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
