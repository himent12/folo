//! Device synchronization ([`GpuContext::sync`]), loss-aware polling, and wgpu error draining.

use std::sync::Mutex;
use std::sync::atomic::Ordering;

use super::{FIRST_DISPATCHES_PER_BATCH, GpuContext};
use crate::error::{GpuError, Result};
use crate::lock_unpoison;

/// Coordinates explicit destruction with queue writes, submissions, polls and mapped buffers.
/// Keep the counter and the loss check under the same lock, never the callback.
#[derive(Default)]
pub(super) struct DeviceLoss {
    pub(super) reason: Option<String>,
    active: usize,
    destroy_requested: bool,
    #[cfg(not(target_arch = "wasm32"))]
    drain_pending: bool,
}

pub(super) struct DeviceUse<'a> {
    device: &'a wgpu::Device,
    lost: &'a Mutex<DeviceLoss>,
}

impl Drop for DeviceUse<'_> {
    fn drop(&mut self) {
        let mut loss = lock_unpoison(self.lost);
        loss.active -= 1;
        if loss.active == 0 && loss.destroy_requested {
            drop(loss);
            finish_destroy(self.device, self.lost);
        }
    }
}

/// [`GpuContext::device_use`] for code that must not hold a context (the submission threads).
pub(super) fn device_use<'a>(device: &'a wgpu::Device, lost: &'a Mutex<DeviceLoss>) -> Result<DeviceUse<'a>> {
    let mut loss = lock_unpoison(lost);
    if let Some(why) = &loss.reason {
        return Err(GpuError::DeviceLost(why.clone()));
    }
    loss.active += 1;
    Ok(DeviceUse { device, lost })
}

fn finish_destroy(device: &wgpu::Device, lost: &Mutex<DeviceLoss>) {
    device.destroy();
    #[cfg(not(target_arch = "wasm32"))]
    {
        lock_unpoison(lost).drain_pending = true;
    }
    #[cfg(target_arch = "wasm32")]
    let _ = lost;
}

/// The message of a caught panic, or `fallback` when it carries none.
pub(super) fn panic_message(panic: Box<dyn std::any::Any + Send>, fallback: &str) -> String {
    match panic.downcast::<String>() {
        Ok(msg) => *msg,
        Err(other) => other.downcast_ref::<&str>().map_or_else(|| fallback.to_string(), |s| s.to_string()),
    }
}

/// Whether a loss was recorded (or its lock is poisoned).
pub(super) fn lost(loss: &Mutex<DeviceLoss>) -> bool {
    loss.lock().map_or(true, |l| l.reason.is_some())
}

impl GpuContext {
    /// Submits the open batch, waits until the GPU is idle (no-op wait in browser), and reports captured errors.
    pub fn sync(&self) -> Result<()> {
        self.flush();
        let idle = self.wait_idle();
        // Like a normal sync, drive submitted-work callbacks even if the
        // device was explicitly destroyed. Never start this poll from
        // destroy_device or a guard's destructor: callers can be inside
        // a raw wgpu callback and hold locks that the next callback needs.
        #[cfg(not(target_arch = "wasm32"))]
        if matches!(idle, Err(GpuError::DeviceLost(_))) {
            let drain = std::mem::take(&mut lock_unpoison(&self.inner.lost).drain_pending);
            if drain {
                let _ = self.poll_driver(wgpu::PollType::wait_indefinitely());
            }
        }
        idle?;
        self.take_error()
    }

    /// Destroys the device (for testing [`GpuError::DeviceLost`] handling).
    /// Clones see the loss immediately. Teardown waits for active queue work,
    /// polls and mapped FOLO callbacks to return. Destruction does not poll.
    /// On native targets, call [`Self::sync`] afterwards to drain submitted-work callbacks.
    pub fn destroy_device(&self) {
        let mut loss = lock_unpoison(&self.inner.lost);
        if loss.destroy_requested {
            return;
        }
        loss.destroy_requested = true;
        loss.reason.get_or_insert_with(|| "Destroyed: explicit device destruction".into());
        if loss.active == 0 {
            drop(loss);
            finish_destroy(&self.inner.device, &self.inner.lost);
        }
    }

    /// Delay teardown while using the queue, running callbacks or borrowing a mapped byte slice.
    pub(super) fn device_use(&self) -> Result<DeviceUse<'_>> {
        device_use(&self.inner.device, &self.inner.lost)
    }

    fn record_wait(&self, spun: bool) {
        let counter = if spun { &self.inner.stats.spin_waits } else { &self.inner.stats.blocked_waits };
        counter.fetch_add(1, Ordering::Relaxed);
    }

    pub(super) fn wait_idle(&self) -> Result<()> {
        self.drain_submits();
        let polled = self.spin().and_then(|done| {
            self.record_wait(done);
            if done { Ok(()) } else { self.poll_checked(wgpu::PollType::wait_indefinitely()) }
        });
        self.batch().limit = FIRST_DISPATCHES_PER_BATCH;
        polled
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn wait_submission(
        &self,
        submission: Option<&wgpu::SubmissionIndex>,
        is_ready: impl Fn() -> bool,
    ) -> Result<()> {
        if is_ready() {
            return self.check_lost();
        }
        let (done, queue_empty) = self.spin_until(&is_ready)?;
        self.record_wait(done);
        let queue_empty = if done {
            queue_empty
        } else {
            let status = match self
                .poll_status(wgpu::PollType::Wait { submission_index: submission.cloned(), timeout: None })
            {
                Ok(s) => s,
                Err(GpuError::Poll(msg)) => {
                    self.take_error()?;
                    return Err(GpuError::Poll(msg));
                }
                Err(e) => return Err(e),
            };
            status.is_queue_empty()
        };
        if queue_empty {
            self.batch().limit = FIRST_DISPATCHES_PER_BATCH;
        }
        Ok(())
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn spin_until(&self, is_ready: &impl Fn() -> bool) -> Result<(bool, bool)> {
        let budget = self.wait_spin();
        if budget.is_zero() {
            return Ok((false, false));
        }
        let start = std::time::Instant::now();
        loop {
            let empty = self.poll_status(wgpu::PollType::Poll)?.is_queue_empty();
            if is_ready() || empty {
                return Ok((true, empty));
            }
            if start.elapsed() >= budget {
                return Ok((false, false));
            }
            std::hint::spin_loop();
        }
    }

    fn spin(&self) -> Result<bool> {
        #[cfg(target_arch = "wasm32")]
        return Ok(false);
        #[cfg(not(target_arch = "wasm32"))]
        self.spin_until(&|| false).map(|(done, _)| done)
    }

    pub(super) fn poll_checked(&self, how: wgpu::PollType) -> Result<()> {
        self.poll_status(how).map(|_| ())
    }

    fn poll_status(&self, how: wgpu::PollType) -> Result<wgpu::PollStatus> {
        // An ordinary poll can drive callbacks that request destruction.
        // Let those callbacks unwind before telling wgpu to destroy the device.
        let _poll = self.device_use()?;
        self.poll_driver(how)
    }

    fn poll_driver(&self, how: wgpu::PollType) -> Result<wgpu::PollStatus> {
        let res = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.inner.device.poll(how)))
        {
            Ok(r) => r.map_err(|e| GpuError::Poll(e.to_string())),
            Err(panic) => {
                let msg = panic_message(panic, "Device::poll panicked");
                let mut lost = lock_unpoison(&self.inner.lost);
                return Err(GpuError::DeviceLost(lost.reason.get_or_insert(msg).clone()));
            }
        };
        match self.lost_reason() {
            Some(why) => Err(GpuError::DeviceLost(why)),
            None => res,
        }
    }

    pub(crate) fn is_lost(&self) -> bool {
        lost(&self.inner.lost)
    }

    /// Why the device was lost, if it was.
    pub fn lost_reason(&self) -> Option<String> {
        lock_unpoison(&self.inner.lost).reason.clone()
    }

    pub(super) fn or_lost(&self, e: GpuError) -> GpuError {
        match self.poll_checked(wgpu::PollType::Poll) {
            Err(lost @ GpuError::DeviceLost(_)) => lost,
            _ => e,
        }
    }

    pub(crate) fn map_outcome(&self, r: std::result::Result<(), String>) -> Result<()> {
        self.check_lost()?;
        match r {
            Ok(()) => Ok(()),
            Err(map_err) => {
                #[cfg(not(target_arch = "wasm32"))]
                if let Err(lost @ GpuError::DeviceLost(_)) = self.poll_checked(wgpu::PollType::Poll) {
                    return Err(lost);
                }
                self.take_error()?;
                Err(GpuError::Map(map_err))
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn record_error_for_test(&self, msg: &str) {
        self.inner.errors.lock().expect("error lock").push(msg.into());
    }

    #[cfg(test)]
    pub(crate) fn record_oom_for_test(&self, msg: &str) {
        *lock_unpoison(&self.inner.oom_error) = Some(msg.into());
        self.inner.oom.store(true, Ordering::Release);
    }

    #[cfg(test)]
    pub(crate) fn take_oom_for_test(&self) -> Option<String> {
        self.take_oom_error()
    }

    #[cfg(test)]
    pub(crate) fn take_error_for_test(&self) -> Result<()> {
        self.take_error()
    }

    /// Drains any pending uncaptured out-of-memory error without locking `batch`, clearing any
    /// follow-on queued validation errors so a recovery step starts clean.
    pub(super) fn take_oom_error(&self) -> Option<String> {
        if !self.inner.oom.swap(false, Ordering::AcqRel) {
            return None;
        }
        let mut msg =
            lock_unpoison(&self.inner.oom_error).take().unwrap_or_else(|| "device out of memory".into());
        let mut errs = lock_unpoison(&self.inner.errors);
        let follow_on = errs.len();
        errs.clear();
        if follow_on > 0 {
            let suffix = if follow_on == 1 { "error" } else { "errors" };
            msg.push_str(&format!("\n({follow_on} follow-on wgpu {suffix} cleared)"));
        }
        Some(msg)
    }

    /// Drains queued wgpu errors under `batch -> errors` lock order.
    pub(super) fn take_error(&self) -> Result<()> {
        let _b = self.batch();
        self.take_error_locked()
    }

    pub(super) fn take_error_locked(&self) -> Result<()> {
        if let Some(msg) = self.take_oom_error() {
            return Err(GpuError::OutOfMemory(msg));
        }
        let mut errs = lock_unpoison(&self.inner.errors);
        if errs.is_empty() {
            return Ok(());
        }
        let mut msg = errs[0].clone();
        if errs.len() > 1 {
            msg.push_str(&format!("\n({} more wgpu errors followed)", errs.len() - 1));
        }
        errs.clear();
        Err(GpuError::Wgpu(msg))
    }
}
