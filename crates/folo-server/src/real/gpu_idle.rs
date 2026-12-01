//! Idle sweeper that releases cached GPU buffers and predictors after inference inactivity.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};

use folo_core::Device;

use crate::engine::{self, Predictors};
use crate::runs::Runs;

use super::{GPU_IDLE_RELEASE, PREDICTOR_IDLE};

pub(super) struct GpuIdle {
    started: Instant,
    last_ms: AtomicU64,
    active: AtomicUsize,
    gpu_used: AtomicBool,
    gpu: AtomicUsize,
    pub(super) release_after_ms: AtomicU64,
    pub(super) predictors_after_ms: AtomicU64,
}

impl GpuIdle {
    pub(super) fn new() -> GpuIdle {
        GpuIdle {
            started: Instant::now(),
            last_ms: AtomicU64::new(0),
            active: AtomicUsize::new(0),
            gpu_used: AtomicBool::new(false),
            gpu: AtomicUsize::new(0),
            release_after_ms: AtomicU64::new(GPU_IDLE_RELEASE.as_millis() as u64),
            predictors_after_ms: AtomicU64::new(PREDICTOR_IDLE.as_millis() as u64),
        }
    }

    fn now_ms(&self) -> u64 {
        self.started.elapsed().as_millis() as u64
    }

    fn release_device(&self) -> Device {
        Device::Gpu(self.gpu.load(Ordering::SeqCst))
    }

    pub(super) fn using(self: &Arc<Self>) -> GpuUse {
        self.active.fetch_add(1, Ordering::SeqCst);
        GpuUse { idle: self.clone(), gpu: AtomicBool::new(false) }
    }
}

pub(super) struct GpuUse {
    idle: Arc<GpuIdle>,
    gpu: AtomicBool,
}

impl GpuUse {
    pub(super) fn on(&self, device: Device) {
        if let Device::Gpu(n) = device {
            self.idle.gpu.store(n, Ordering::SeqCst);
            self.gpu.store(true, Ordering::SeqCst);
            self.idle.gpu_used.store(true, Ordering::SeqCst);
        }
    }
}

impl Drop for GpuUse {
    fn drop(&mut self) {
        if self.gpu.load(Ordering::SeqCst) {
            self.idle.gpu_used.store(true, Ordering::SeqCst);
        }
        self.idle.last_ms.store(self.idle.now_ms(), Ordering::SeqCst);
        self.idle.active.fetch_sub(1, Ordering::SeqCst);
    }
}

pub(super) fn spawn_idle_sweeper(idle: Weak<GpuIdle>, predictors: Weak<Predictors>, runs: Weak<Runs>) {
    let spawned = std::thread::Builder::new().name("folo-gpu-idle".into()).spawn(move || {
        let mut dropped = None;
        loop {
            let Some(tick) =
                idle.upgrade().map(|g| g.release_after_ms.load(Ordering::Relaxed).clamp(50, 10_000) / 2)
            else {
                return;
            };
            std::thread::sleep(Duration::from_millis(tick));
            let (Some(g), Some(predictors), Some(runs)) =
                (idle.upgrade(), predictors.upgrade(), runs.upgrade())
            else {
                return;
            };
            if g.active.load(Ordering::SeqCst) > 0 || runs.busy() {
                continue;
            }
            let last = g.last_ms.load(Ordering::SeqCst);
            let since = g.now_ms().saturating_sub(last);
            if since >= g.predictors_after_ms.load(Ordering::Relaxed) && dropped != Some(last) {
                dropped = Some(last);
                if predictors.clear() {
                    g.gpu_used.store(true, Ordering::SeqCst);
                }
            }
            if since >= g.release_after_ms.load(Ordering::Relaxed) && g.gpu_used.swap(false, Ordering::SeqCst)
            {
                engine::release_gpu_memory(g.release_device());
            }
        }
    });
    if let Err(e) = spawned {
        tracing::warn!("could not start the GPU idle sweeper: {e}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn idle_release_targets_the_gpu_inference_used() {
        for n in [0, 1, 3] {
            let idle = Arc::new(GpuIdle::new());
            idle.using().on(Device::Gpu(n));
            assert!(idle.gpu_used.load(Ordering::SeqCst));
            assert_eq!(idle.release_device(), Device::Gpu(n));
            idle.using().on(Device::Cpu);
            assert_eq!(idle.release_device(), Device::Gpu(n));
        }
    }
}
