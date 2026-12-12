//! Buffer readbacks: single, deferred (non-blocking), and single-submission batched copies into pooled staging.

use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Condvar, Mutex};
use std::task::{Context, Poll, Waker};

use super::GpuContext;
#[cfg(target_arch = "wasm32")]
use super::NO_BLOCKING;
use crate::error::{GpuError, Result};
use crate::pool::GpuBuffer;

impl GpuContext {
    /// Reads `len` bytes at `offset` of `buf` back to the host (blocking; native only).
    pub fn read(&self, buf: &wgpu::Buffer, offset: u64, len: u64) -> Result<Vec<u8>> {
        self.read_with(buf, offset, len, <[u8]>::to_vec)
    }

    /// Blocking [`GpuContext::read`] passing mapped bytes directly to `f` (native only).
    pub fn read_with<R>(
        &self,
        buf: &wgpu::Buffer,
        offset: u64,
        len: u64,
        f: impl FnOnce(&[u8]) -> R,
    ) -> Result<R> {
        self.read_deferred(buf, offset, len)?.finish(f)
    }

    /// Non-blocking [`GpuContext::read`] (works in browser WebGPU and native).
    pub async fn read_async(&self, buf: &wgpu::Buffer, offset: u64, len: u64) -> Result<Vec<u8>> {
        self.read_with_async(buf, offset, len, <[u8]>::to_vec).await
    }

    /// Non-blocking [`GpuContext::read_with`].
    pub async fn read_with_async<R>(
        &self,
        buf: &wgpu::Buffer,
        offset: u64,
        len: u64,
        f: impl FnOnce(&[u8]) -> R,
    ) -> Result<R> {
        self.read_deferred(buf, offset, len)?.finish_async(f).await
    }

    /// Starts a non-blocking readback of `len` bytes at `offset` of `buf`.
    pub fn read_deferred(&self, buf: &wgpu::Buffer, offset: u64, len: u64) -> Result<Readback> {
        Ok(self.read_batch_deferred(&[(buf, offset, len)])?.pop().expect("single readback"))
    }

    /// Starts a batch of readbacks in a single command buffer and queue submission.
    pub fn read_batch_deferred(&self, reads: &[(&wgpu::Buffer, u64, u64)]) -> Result<Vec<Readback>> {
        if reads.is_empty() {
            return Ok(Vec::new());
        }
        let mut prepared: Vec<Option<(usize, GpuBuffer, u64, u64)>> = Vec::with_capacity(reads.len());
        let mut any_non_empty = false;
        for (idx, &(buf, offset, len)) in reads.iter().enumerate() {
            if len == 0 {
                prepared.push(None);
                continue;
            }
            if !buf.usage().contains(wgpu::BufferUsages::COPY_SRC) {
                return Err(GpuError::Shape("buffer cannot be read back (missing COPY_SRC usage)".into()));
            }
            if !offset.is_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT) {
                return Err(GpuError::Shape(format!("read offset {offset} is not 4-byte aligned")));
            }
            let Some(len4) = len
                .checked_next_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT)
                .filter(|&l| offset.checked_add(l).is_some_and(|end| end <= buf.size()))
            else {
                return Err(GpuError::Shape(format!(
                    "read of {len} bytes at {offset} overruns a {}-byte buffer",
                    buf.size()
                )));
            };
            let staging =
                self.alloc_usage(len4, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST)?;
            prepared.push(Some((idx, staging, len, len4)));
            any_non_empty = true;
        }
        if !any_non_empty {
            return Ok((0..reads.len()).map(|_| Readback { inner: None }).collect());
        }
        self.record_taint("a readback");
        // Hold `batch` across `submit` and `take_error_locked` so concurrent threads cannot drain our error.
        let (submission, submit_err) = {
            let mut b = self.lock_for_submit();
            let enc = self.encoder(&mut b);
            for (idx, staging, _, len4) in prepared.iter().flatten() {
                let (buf, offset, _) = reads[*idx];
                enc.copy_buffer_to_buffer(buf, offset, staging.raw(), 0, *len4);
            }
            let submission = self.submit(&mut b);
            let status = if submission.is_none() {
                // The encoder above always has work. Loss discarded that work
                // before submission, so never map the unfilled staging buffers.
                Err(GpuError::DeviceLost(self.lost_reason().expect("discarded on loss")))
            } else {
                self.take_error_locked()
            };
            (submission, status)
        };
        if let Err(e) = submit_err {
            for (_, mut staging, _, _) in prepared.into_iter().flatten() {
                staging.discard();
            }
            return Err(self.or_lost(e));
        }
        Ok(prepared
            .into_iter()
            .map(|item| match item {
                None => Readback { inner: None },
                Some((_, staging, len, len4)) => {
                    let state: Arc<MapSignal> = Arc::default();
                    let sink = state.clone();
                    staging.raw().slice(..len4).map_async(wgpu::MapMode::Read, move |r| {
                        let mut s = sink.state.lock().expect("map state lock");
                        s.result = Some(r.map_err(|e| e.to_string()));
                        if let Some(w) = s.waker.take() {
                            w.wake();
                        }
                        sink.ready.notify_all();
                    });
                    Readback {
                        inner: Some(PendingRead {
                            ctx: self.clone(),
                            staging,
                            len,
                            len4,
                            submission: submission.clone(),
                            state,
                            retired: false,
                        }),
                    }
                }
            })
            .collect())
    }

    /// Reads several buffer ranges back to the host in one submission and wait (blocking; native only).
    pub fn read_batch(&self, reads: &[(&wgpu::Buffer, u64, u64)]) -> Result<Vec<Vec<u8>>> {
        self.read_batch_deferred(reads)?.into_iter().map(Readback::into_vec).collect()
    }

    /// Reads several buffer ranges back to the host in one submission without blocking.
    pub async fn read_batch_async(&self, reads: &[(&wgpu::Buffer, u64, u64)]) -> Result<Vec<Vec<u8>>> {
        let pending = self.read_batch_deferred(reads)?;
        let mut out = Vec::with_capacity(pending.len());
        for r in pending {
            out.push(r.into_vec_async().await?);
        }
        Ok(out)
    }
}

/// Handle to an in-flight host readback ([`GpuContext::read_deferred`], [`GpuContext::read_batch_deferred`]).
pub struct Readback {
    inner: Option<PendingRead>,
}

impl Readback {
    /// Bytes this readback will yield.
    pub fn len(&self) -> u64 {
        self.inner.as_ref().map_or(0, |p| p.len)
    }

    /// Whether this readback is empty (`0` bytes).
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Polls non-blockingly and reports whether the mapped bytes are ready to collect.
    pub fn poll_ready(&self) -> Result<bool> {
        let Some(p) = &self.inner else { return Ok(true) };
        if p.is_signaled_ok() {
            if let Some(why) = p.ctx.lost_reason() {
                return Err(GpuError::DeviceLost(why));
            }
            return Ok(true);
        }
        #[cfg(not(target_arch = "wasm32"))]
        p.ctx.poll_checked(wgpu::PollType::Poll)?;
        #[cfg(target_arch = "wasm32")]
        if let Some(why) = p.ctx.lost_reason() {
            return Err(GpuError::DeviceLost(why));
        }
        Ok(p.is_signaled())
    }

    /// Waits for this readback's submission (blocking; native only), passes mapped bytes to `f`, and unmaps.
    pub fn finish<R>(self, f: impl FnOnce(&[u8]) -> R) -> Result<R> {
        let Some(mut p) = self.inner else { return Ok(f(&[])) };
        p.wait_blocking()?;
        p.finish(f)
    }

    /// [`Readback::finish`] returning the bytes in a `Vec<u8>`.
    pub fn into_vec(self) -> Result<Vec<u8>> {
        self.finish(<[u8]>::to_vec)
    }

    /// Awaits this readback without blocking, passes mapped bytes to `f`, and unmaps.
    pub async fn finish_async<R>(self, f: impl FnOnce(&[u8]) -> R) -> Result<R> {
        let Some(mut p) = self.inner else { return Ok(f(&[])) };
        p.wait().await?;
        p.finish(f)
    }

    /// [`Readback::finish_async`] returning the bytes in a `Vec<u8>`.
    pub async fn into_vec_async(self) -> Result<Vec<u8>> {
        self.finish_async(<[u8]>::to_vec).await
    }
}

#[derive(Default)]
struct MapState {
    result: Option<std::result::Result<(), String>>,
    waker: Option<Waker>,
}

#[derive(Default)]
struct MapSignal {
    state: Mutex<MapState>,
    ready: Condvar,
}

pub(crate) struct PendingRead {
    ctx: GpuContext,
    staging: GpuBuffer,
    len: u64,
    len4: u64,
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    submission: Option<wgpu::SubmissionIndex>,
    state: Arc<MapSignal>,
    retired: bool,
}

impl PendingRead {
    #[inline]
    fn is_signaled(&self) -> bool {
        self.state.state.lock().expect("map state lock").result.is_some()
    }

    #[inline]
    fn is_signaled_ok(&self) -> bool {
        matches!(self.state.state.lock().expect("map state lock").result, Some(Ok(())))
    }

    fn complete_map(&mut self, r: std::result::Result<(), String>) -> Result<()> {
        self.ctx.map_outcome(r)?;
        self.retired = true;
        Ok(())
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn wait_blocking(&mut self) -> Result<()> {
        let ready = self.state.state.lock().expect("map state lock").result.take();
        if let Some(r) = ready {
            return self.complete_map(r);
        }
        self.ctx.wait_submission(self.submission.as_ref(), || self.is_signaled())?;
        let mut s = self.state.state.lock().expect("map state lock");
        loop {
            if let Some(r) = s.result.take() {
                drop(s);
                return self.complete_map(r);
            }
            let (guard, timeout) = self
                .state
                .ready
                .wait_timeout(s, std::time::Duration::from_millis(10))
                .expect("map state lock");
            s = guard;
            if timeout.timed_out() && s.result.is_none() {
                drop(s);
                self.ctx.wait_submission(self.submission.as_ref(), || self.is_signaled())?;
                s = self.state.state.lock().expect("map state lock");
            }
        }
    }

    #[cfg(target_arch = "wasm32")]
    fn wait_blocking(&mut self) -> Result<()> {
        let ready = self.state.state.lock().expect("map state lock").result.take();
        match ready {
            Some(r) => self.complete_map(r),
            None => Err(GpuError::Unsupported(NO_BLOCKING)),
        }
    }

    pub(crate) async fn wait(&mut self) -> Result<()> {
        #[cfg(not(target_arch = "wasm32"))]
        if !self.is_signaled() {
            self.ctx.wait_submission(self.submission.as_ref(), || self.is_signaled())?;
        }
        let r = MapWait { state: &self.state.state }.await;
        self.complete_map(r)
    }

    pub(crate) fn finish<R>(self, f: impl FnOnce(&[u8]) -> R) -> Result<R> {
        let ctx = self.ctx.clone();
        let access = ctx.device_use()?;
        // Also unmap before releasing the guard if the callback unwinds.
        let read = self;
        let out = read
            .staging
            .raw()
            .slice(..read.len4)
            .get_mapped_range()
            .map(|view| f(&view[..read.len as usize]))
            .map_err(|e| GpuError::Map(e.to_string()));
        drop(read);
        drop(access);
        if let Some(why) = ctx.lost_reason() {
            return Err(GpuError::DeviceLost(why));
        }
        ctx.take_error()?;
        out
    }
}

impl Drop for PendingRead {
    fn drop(&mut self) {
        self.staging.raw().unmap();
        if !self.retired {
            self.staging.discard();
        }
    }
}

struct MapWait<'a> {
    state: &'a Mutex<MapState>,
}

impl Future for MapWait<'_> {
    type Output = std::result::Result<(), String>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let mut s = self.state.lock().expect("map state lock");
        match s.result.take() {
            Some(r) => Poll::Ready(r),
            None => {
                s.waker = Some(cx.waker().clone());
                Poll::Pending
            }
        }
    }
}
