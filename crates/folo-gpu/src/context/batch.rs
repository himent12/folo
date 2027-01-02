//! Open command batch, pipeline lookup, uniform arena, and compute dispatch encoding.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use super::{Batch, GpuContext, TracedKind, TracedOp, UNIFORM_CHUNK, UniformChunk};
use crate::error::{GpuError, Result};
use crate::pipeline::{Kernel, KernelDef, KernelKey, Params, Spec, UNIFORM_SLOT};
use crate::pool::Retired;

struct RetireOnDrop<'a> {
    ctx: &'a GpuContext,
    retired: Retired,
}

impl Drop for RetireOnDrop<'_> {
    fn drop(&mut self) {
        let retired = std::mem::take(&mut self.retired);
        self.ctx.retire_plan_dynamic_binds(&retired);
    }
}

/// Field order matters:
/// 1. `batch` drops first (releasing the batch mutex).
/// 2. `plan_retired` drops second (acquiring `plans` / `plan.last` only after `batch` is released).
/// 3. `device_use` drops last (a last use can drain callbacks that re-enter the context).
pub(super) struct LockedBatch<'a> {
    batch: std::sync::MutexGuard<'a, Batch>,
    plan_retired: RetireOnDrop<'a>,
    device_use: Option<super::wait::DeviceUse<'a>>,
}

impl std::ops::Deref for LockedBatch<'_> {
    type Target = Batch;

    fn deref(&self) -> &Batch {
        &self.batch
    }
}

impl std::ops::DerefMut for LockedBatch<'_> {
    fn deref_mut(&mut self) -> &mut Batch {
        &mut self.batch
    }
}

/// A batch that takes no more work, and how much of the parameter arena it filled.
pub(super) struct ClosedBatch {
    pub encoder: wgpu::CommandEncoder,
    pub chunk: usize,
    pub cursor: u64,
}

impl Batch {
    /// The parameter bytes of a closed batch per arena chunk: `chunk` full ones, then `cursor` bytes.
    pub(super) fn written_params(
        &self,
        chunk: usize,
        cursor: u64,
    ) -> impl Iterator<Item = (&wgpu::Buffer, &[u8])> {
        self.chunks
            .iter()
            .take(chunk + 1)
            .enumerate()
            .map(move |(i, c)| (&c.buf, &c.cpu[..if i == chunk { cursor } else { UNIFORM_CHUNK } as usize]))
            .filter(|(_, bytes)| !bytes.is_empty())
    }
}

/// Wraps an encoded GPU operation in optional timestamp profiler queries.
macro_rules! timed {
    ($self:expr, $label:expr, $target:expr, $body:expr) => {{
        let mut prof = $self.profiler();
        let q = prof.as_mut().map(|p| p.begin($label));
        if let (Some(p), Some(q)) = (&prof, q) {
            $target.write_timestamp(&p.set, q);
        }
        $body;
        if let (Some(p), Some(q)) = (&prof, q) {
            $target.write_timestamp(&p.set, q + 1);
        }
    }};
}

impl GpuContext {
    pub(super) fn lock_for_submit(&self) -> LockedBatch<'_> {
        LockedBatch {
            batch: self.batch(),
            plan_retired: RetireOnDrop { ctx: self, retired: Retired::None },
            device_use: None,
        }
    }
    pub(super) fn sweep_binds_locked(&self, guard: &mut LockedBatch<'_>) {
        let retired = self.sweep_binds(&mut guard.batch);
        guard.plan_retired.retired.merge(retired);
    }
    /// Number of compiled pipelines in the cache.
    pub fn pipeline_count(&self) -> usize {
        self.inner.kernels.read().expect("kernel lock").len()
    }
    /// Copies `len` bytes between buffers in stream order.
    pub fn copy(&self, src: &wgpu::Buffer, src_off: u64, dst: &wgpu::Buffer, dst_off: u64, len: u64) {
        let _ = self.copy_recorded(src, src_off, dst, dst_off, len);
    }
    fn encode_bytes_op(
        &self,
        name: &'static str,
        bytes: u64,
        kind: impl FnOnce() -> TracedKind,
        f: impl FnOnce(&mut wgpu::CommandEncoder),
    ) -> bool {
        let captured = self.record(|| TracedOp {
            name,
            spec: String::new(),
            groups: [(bytes / 4).min(u32::MAX as u64) as u32, 1, 1],
            kind: kind(),
        });
        let mut b = self.lock_for_submit();
        let enc = self.encoder(&mut b);
        timed!(self, name, enc, f(enc));
        self.bump(&mut b);
        captured
    }
    /// Like [`GpuContext::copy`], returning whether an active trace or plan recording captured it.
    pub(super) fn copy_recorded(
        &self,
        src: &wgpu::Buffer,
        src_off: u64,
        dst: &wgpu::Buffer,
        dst_off: u64,
        len: u64,
    ) -> bool {
        len != 0
            && self.encode_bytes_op(
                "copy",
                len,
                || TracedKind::Copy { src: src.clone(), src_off, dst: dst.clone(), dst_off, len },
                |enc| enc.copy_buffer_to_buffer(src, src_off, dst, dst_off, len),
            )
    }
    /// Zeroes the first `bytes` bytes of `buf` (rounded up to 4) in stream order.
    pub fn clear(&self, buf: &wgpu::Buffer, bytes: u64) {
        let bytes = bytes.next_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT).min(buf.size());
        if bytes > 0 {
            self.encode_bytes_op(
                "clear",
                bytes,
                || TracedKind::Clear { buf: buf.clone(), bytes },
                |enc| enc.clear_buffer(buf, 0, Some(bytes)),
            );
        }
    }
    /// Submits the open batch without waiting.
    pub fn flush(&self) {
        let mut b = self.lock_for_submit();
        self.submit(&mut b);
    }
    pub(super) fn encoder<'b>(&self, b: &'b mut Batch) -> &'b mut wgpu::CommandEncoder {
        b.pass = None;
        b.last_pipeline = None;
        b.encoder.get_or_insert_with(|| {
            self.inner
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("folo-gpu batch") })
        })
    }
    fn bump<'a>(&'a self, b: &mut LockedBatch<'a>) {
        b.dispatches += 1;
        let every = self.inner.flush_every.load(Ordering::Relaxed);
        if b.dispatches >= b.limit.min(every) {
            self.submit_behind(b);
            b.limit = (b.limit * 2).min(every);
        }
    }
    #[cfg(target_arch = "wasm32")]
    pub(super) fn submit_behind<'a>(&'a self, guard: &mut LockedBatch<'a>) -> bool {
        self.submit(guard).is_some()
    }
    /// Compiles or fetches from the cache the pipeline for `def` specialised with `spec`.
    pub(crate) fn kernel(&self, def: &'static KernelDef, spec: Spec) -> Result<Arc<Kernel>> {
        let key = KernelKey { name: def.name, spec };
        if let Some(k) = self.inner.kernels.read().expect("kernel lock").get(&key).cloned() {
            if !self.recorded(&k) {
                self.record_use(&key, &k);
            }
            return Ok(k);
        }
        self.first_use(def, key)
    }
    pub(super) fn sweep_binds(&self, b: &mut Batch) -> Retired {
        let retired = self.pool().take_retired();
        match &retired {
            Retired::None => {}
            Retired::Some(ids) => b.binds.retire(ids),
            Retired::All => b.binds.clear(),
        }
        retired
    }
    /// Toggles the bind-group cache on or off (turning it off clears existing entries).
    pub fn set_bind_cache(&self, on: bool) {
        let mut b = self.batch();
        b.binds.off = !on;
        if !on {
            b.binds.clear();
        }
    }
    crate::short_fns! {
        pub fn bind_cache_len(&self) -> usize => self.batch().binds.len() => "Number of cached bind groups.";
        #[cfg(test)] pub(crate) fn bind_index_size(&self) -> (usize, usize) => self.batch().binds.index_size();
    }
    /// 1-D launch grid folded into x/y when exceeding `max_workgroups_per_dim`.
    pub(crate) fn grid_1d(&self, threads: u64, wg: u32) -> Result<[u32; 3]> {
        let (groups, max) = (threads.div_ceil(wg as u64), self.inner.caps.max_workgroups_per_dim as u64);
        if groups <= max {
            return Ok([groups as u32, 1, 1]);
        }
        let y = groups.div_ceil(max);
        limit_error_if!(y > max, format!("{threads} threads do not fit one dispatch"));
        Ok([max as u32, y as u32, 1])
    }

    pub(super) fn prepare_pass(&self, b: &mut Batch, pipeline_id: u64, pipeline: &wgpu::ComputePipeline) {
        if b.pass.is_none() {
            let pass = self
                .encoder(b)
                .begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: None })
                .forget_lifetime();
            b.pass = Some(pass);
        }
        if b.last_pipeline != Some(pipeline_id) {
            b.pass.as_mut().expect("pass").set_pipeline(pipeline);
            b.last_pipeline = Some(pipeline_id);
            #[cfg(test)]
            self.inner.pipeline_sets.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Ends the open batch: sweeps retired bind groups, closes the pass and frees the parameter arena for the next
    /// batch. `None` when nothing is encoded.
    pub(super) fn close_batch<'a>(&'a self, guard: &mut LockedBatch<'a>) -> Option<ClosedBatch> {
        if self.inner.retired.load(Ordering::Relaxed) {
            self.sweep_binds_locked(guard);
        }
        let b = &mut *guard.batch;
        b.pass = None;
        b.last_pipeline = None;
        let encoder = b.encoder.take()?;
        b.dispatches = 0;
        Some(ClosedBatch {
            encoder,
            chunk: std::mem::take(&mut b.chunk),
            cursor: std::mem::take(&mut b.cursor),
        })
    }

    /// Submits the open batch on this thread, after every batch handed to the submission threads.
    pub(super) fn submit<'a>(&'a self, guard: &mut LockedBatch<'a>) -> Option<wgpu::SubmissionIndex> {
        let Some(mut closed) = self.close_batch(guard) else {
            self.drain_submits();
            return None;
        };
        // Both queue submission and the profiling wait can run user callbacks.
        // A plan can submit repeatedly while it holds one batch lock. Its first
        // guard keeps mapped bytes alive but cannot authorize work after loss.
        let available = if guard.device_use.is_some() {
            !self.is_lost()
        } else {
            guard.device_use = self.device_use().ok();
            guard.device_use.is_some()
        };
        let mut prof = self.profiler();
        let timed = prof.as_ref().filter(|_| available).and_then(|p| p.resolve(&mut closed.encoder));
        // Encoding needs no order, so do it while the submission threads finish the batches before this one.
        let commands = available.then(|| closed.encoder.finish());
        self.drain_submits();
        // A callback of one of those batches can have asked for destruction.
        let Some(commands) = commands.filter(|_| !self.is_lost()) else {
            guard.pending_staging_remap.clear();
            if let Some(p) = prof.as_mut() {
                p.discard_pending();
            }
            return None;
        };
        for (buf, bytes) in guard.written_params(closed.chunk, closed.cursor) {
            self.inner.queue.write_buffer(buf, 0, bytes);
        }
        let idx = self.inner.queue.submit([commands]);
        self.inner.stats.submissions.fetch_add(1, Ordering::Relaxed);
        for (buf, generation) in std::mem::take(&mut guard.pending_staging_remap) {
            self.recycle_staging(buf, generation);
        }
        if let (Some(p), Some(bytes)) = (prof.as_mut(), timed) {
            if !self.is_lost() {
                p.collect(bytes, || self.poll_checked(wgpu::PollType::wait_indefinitely()).is_ok());
            } else {
                p.discard_pending();
            }
        }
        Some(idx)
    }

    /// Encodes one dispatch of `kernel` with `buffers` at `@binding(1..)` and `params` at `@binding(0)`.
    pub(crate) fn dispatch(
        &self,
        kernel: &Kernel,
        buffers: &[&wgpu::Buffer],
        params: &Params,
        groups: [u32; 3],
    ) -> Result<()> {
        if groups.contains(&0) {
            return Ok(());
        }
        let max = self.inner.caps.max_workgroups_per_dim;
        if groups.iter().any(|&g| g > max) {
            return Err(GpuError::Limit(format!(
                "dispatch {groups:?} exceeds {max} workgroups per dimension"
            )));
        }
        if buffers.len() != kernel.storage.len() {
            return Err(GpuError::Shape(format!(
                "kernel {} takes {} buffers, got {}",
                kernel.name,
                kernel.storage.len(),
                buffers.len()
            )));
        }
        self.record(|| TracedOp {
            name: kernel.name,
            spec: kernel.spec.clone(),
            groups,
            kind: TracedKind::Dispatch {
                kernel: kernel.clone(),
                buffers: buffers.iter().map(|&b| b.clone()).collect(),
                params: Box::new(params.clone()),
            },
        });
        let mut guard = self.lock_for_submit();
        if self.inner.retired.load(Ordering::Relaxed) {
            self.sweep_binds_locked(&mut guard);
        }
        let b = &mut *guard;
        if b.cursor + UNIFORM_SLOT > UNIFORM_CHUNK {
            b.chunk += 1;
            b.cursor = 0;
        }
        if b.chunk == b.chunks.len() {
            b.chunks.push(UniformChunk {
                buf: self.create_buf(
                    "folo-gpu params",
                    UNIFORM_CHUNK,
                    wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    false,
                ),
                cpu: vec![0; UNIFORM_CHUNK as usize],
            });
        }
        let slot = b.cursor;
        b.chunks[b.chunk].cpu[slot as usize..(slot + UNIFORM_SLOT) as usize].copy_from_slice(params.bytes());
        b.cursor += UNIFORM_SLOT.max(self.inner.caps.uniform_align as u64);
        self.prepare_pass(b, kernel.pipeline_id, &kernel.pipeline);
        let pass = b.pass.as_mut().expect("pass");
        let mut created = false;
        let cacheable = |bufs: &[&wgpu::Buffer], ids: &[u64]| {
            let pool = self.pool();
            bufs.iter().zip(ids).all(|(&buf, &id)| pool.owns(id) || *buf == self.inner.dummy)
        };
        let uniform = &b.chunks[b.chunk].buf;
        b.binds.with_get(
            &self.inner.device,
            &kernel.layout,
            uniform,
            buffers,
            cacheable,
            &mut created,
            |bind| {
                pass.set_bind_group(0, bind, &[slot as u32]);
            },
        );
        if created {
            self.inner.stats.bind_groups.fetch_add(1, Ordering::Relaxed);
        }
        timed!(self, kernel.name, pass, pass.dispatch_workgroups(groups[0], groups[1], groups[2]));
        self.inner.stats.dispatches.fetch_add(1, Ordering::Relaxed);
        self.bump(&mut guard);
        Ok(())
    }
}
