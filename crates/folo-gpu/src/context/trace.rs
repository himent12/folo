//! Operation tracing ([`TracedOp`]), pipeline-cache queries, and per-kernel profiling ([`crate::profile`]).

use std::sync::atomic::Ordering;

use super::{GpuContext, TracedKind, TracedOp};
use crate::error::Result;
#[cfg(test)]
use crate::pipeline::Access;
use crate::profile::{ProfileRow, Profiler};

#[cfg(test)]
impl TracedOp {
    pub(crate) fn touches(&self, buf: &wgpu::Buffer) -> bool {
        match &self.kind {
            TracedKind::Dispatch { buffers, .. } => buffers.contains(buf),
            TracedKind::Copy { src, dst, .. } => src == buf || dst == buf,
            TracedKind::Clear { buf: b, .. } => b == buf,
        }
    }

    /// Whether a dispatch binds one buffer twice with a writable binding among them, which WebGPU rejects.
    pub(crate) fn aliases_a_write(&self) -> bool {
        let TracedKind::Dispatch { kernel, buffers, .. } = &self.kind else { return false };
        let bound: Vec<_> = buffers.iter().zip(kernel.storage).collect();
        bound.iter().enumerate().any(|(i, (a, wa))| {
            bound[..i].iter().any(|(b, wb)| a == b && [wa, wb].contains(&&&Access::ReadWrite))
        })
    }
}

impl GpuContext {
    /// Starts recording every dispatch, copy, and clear encoded from now on.
    pub fn trace_begin(&self) {
        self.inner.trace.lock().expect("trace lock").clear();
        self.inner.tracing.store(true, Ordering::Relaxed);
    }

    /// Stops recording and returns the operations since [`GpuContext::trace_begin`].
    pub fn trace_end(&self) -> Vec<TracedOp> {
        self.inner.tracing.store(false, Ordering::Relaxed);
        std::mem::take(&mut *self.inner.trace.lock().expect("trace lock"))
    }

    /// Re-encodes a recorded operation on the buffers it ran on.
    pub fn replay(&self, op: &TracedOp) -> Result<()> {
        match &op.kind {
            TracedKind::Dispatch { kernel, buffers, params } => {
                let refs: Vec<&wgpu::Buffer> = buffers.iter().collect();
                self.dispatch(kernel, &refs, params, op.groups)
            }
            TracedKind::Copy { src, src_off, dst, dst_off, len } => {
                self.copy(src, *src_off, dst, *dst_off, *len);
                Ok(())
            }
            TracedKind::Clear { buf, bytes } => {
                self.clear(buf, *bytes);
                Ok(())
            }
        }
    }

    pub(crate) fn tracing(&self) -> bool {
        self.inner.tracing.load(Ordering::Relaxed)
    }

    pub(super) fn record(&self, op: impl FnOnce() -> TracedOp) -> bool {
        let (tracing, recording) = (self.inner.tracing.load(Ordering::Relaxed), self.recording());
        if !tracing && !recording {
            return false;
        }
        let op = op();
        if recording {
            self.record_op(op.clone());
        }
        if tracing {
            self.inner.trace.lock().expect("trace lock").push(op);
        }
        true
    }

    pub(super) fn profiler(&self) -> Option<std::sync::MutexGuard<'_, Profiler>> {
        self.inner.profiler.as_ref().map(|p| p.lock().expect("profiler lock"))
    }

    /// Whether timestamp profiling (`FOLO_GPU_PROFILE=1`) is active on this context.
    pub fn profiling(&self) -> bool {
        self.inner.profiler.is_some()
    }

    /// File backing this context's persistent pipeline cache, if enabled.
    pub fn pipeline_cache_file(&self) -> Option<&std::path::Path> {
        self.inner.pipeline_cache.as_deref().map(|d| d.path())
    }

    /// Whether this context's pipeline cache loaded a valid file on startup.
    pub fn pipeline_cache_loaded(&self) -> bool {
        self.inner.pipeline_cache.as_deref().is_some_and(|d| d.loaded)
    }

    #[cfg(test)]
    pub(crate) fn pipeline_cache_data_len(&self) -> Option<usize> {
        self.inner.pipeline_cache.as_deref().and_then(|d| d.cache.get_data()).map(|d| d.len())
    }

    #[cfg(test)]
    pub(crate) fn profile_idle(&self) -> bool {
        self.inner.batch.try_lock().is_ok()
            && self.inner.profiler.as_ref().is_none_or(|p| p.try_lock().is_ok_and(|prof| prof.pending() == 0))
    }

    /// Flushes and returns per-label GPU timings (largest first), resetting totals.
    pub fn profile_take(&self) -> Vec<ProfileRow> {
        if !self.profiling() {
            return Vec::new();
        }
        self.flush();
        self.profiler().map(|mut p| p.take()).unwrap_or_default()
    }
}
