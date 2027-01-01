//! Idle sweeper that releases cached GPU and CPU buffers, predictors and image memory after inference inactivity.
//!
//! Predictions, evaluations, profiles, benchmarks and training runs count as activity. Reinforcement learning and world
//! runs do not: a release can fall into one of them. It frees only buffers that are not in use, so no result changes.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};

use folo_core::Device;
use folo_data::ImageDecoder;

use crate::engine::{self, Predictors};
use crate::runs::Runs;

use super::{GPU_IDLE_RELEASE, PREDICTOR_IDLE};

pub(super) struct GpuIdle {
    started: Instant,
    last_ms: AtomicU64,
    active: AtomicUsize,
    gpu_used: AtomicBool,
    gpu: AtomicUsize,
    /// Whether requests, runs or dropped models may have left CPU buffers in the engine's cache since it was emptied.
    cpu_used: AtomicBool,
    /// When a training run was last seen. Runs do not go through [`GpuIdle::using`].
    run_ms: AtomicU64,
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
            cpu_used: AtomicBool::new(false),
            run_ms: AtomicU64::new(0),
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

    /// Whether no request has run for `ms` milliseconds.
    fn unused(&self, ms: &AtomicU64) -> bool {
        // `active` first: a request that ends writes the time before it leaves `active`.
        self.active.load(Ordering::SeqCst) == 0
            && self.now_ms().saturating_sub(self.last_ms.load(Ordering::SeqCst)) >= ms.load(Ordering::Relaxed)
    }

    /// Frees the memory kept for the next images when no request has needed it for the release time. Returns whether it
    /// did.
    fn release_images(&self, images: &ImageDecoder) -> bool {
        let unused = self.unused(&self.release_after_ms);
        if unused {
            images.clear();
        }
        unused
    }

    /// Notes that a training run is queued or active, or has just ended.
    fn run_seen(&self) {
        self.run_ms.store(self.now_ms(), Ordering::SeqCst);
        self.cpu_used.store(true, Ordering::SeqCst);
    }

    /// Gives the system back the CPU buffers that the engine keeps for reuse (up to 1 GiB), once after each use and only
    /// when no request or run has needed them for as long as cached predictors are kept. Before that, the next picture
    /// would have to get them from the system again. Afterwards it has to load its model anyway. Returns whether it did.
    fn release_cpu_buffers(&self) -> bool {
        let release = self.unused(&self.predictors_after_ms)
            && self.now_ms().saturating_sub(self.run_ms.load(Ordering::SeqCst))
                >= self.predictors_after_ms.load(Ordering::Relaxed)
            && self.cpu_used.swap(false, Ordering::SeqCst);
        if release {
            folo_core::cpu::clear_buffer_cache();
            trim_heap();
        }
        release
    }

    pub(super) fn using(self: &Arc<Self>) -> GpuUse {
        self.active.fetch_add(1, Ordering::SeqCst);
        GpuUse { idle: self.clone(), gpu: AtomicBool::new(false) }
    }
}

/// Gives freed memory back to the system. glibc keeps freed blocks of up to 32 MiB for itself, and most buffers of a
/// model are smaller: without this, more than half of an emptied buffer cache stays with the process. The C libraries of
/// other systems have no such call.
fn trim_heap() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    // SAFETY: `malloc_trim` takes no pointers, locks the heap itself and may be called from any thread.
    unsafe {
        libc::malloc_trim(0);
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

    /// Most threads for decoding this request's image. Only one while a training run is active, which decodes its own
    /// images, or while a model on the CPU, which uses every core, may run for another request.
    pub(super) fn decode_threads(&self, device: Device, training: bool) -> usize {
        let on_gpu = matches!(device, Device::Gpu(_));
        if training || !on_gpu && self.idle.active.load(Ordering::SeqCst) > 1 { 1 } else { usize::MAX }
    }
}

impl Drop for GpuUse {
    fn drop(&mut self) {
        if self.gpu.load(Ordering::SeqCst) {
            self.idle.gpu_used.store(true, Ordering::SeqCst);
        }
        self.idle.cpu_used.store(true, Ordering::SeqCst);
        self.idle.last_ms.store(self.idle.now_ms(), Ordering::SeqCst);
        self.idle.active.fetch_sub(1, Ordering::SeqCst);
    }
}

pub(super) fn spawn_idle_sweeper(
    idle: Weak<GpuIdle>,
    predictors: Weak<Predictors>,
    images: Weak<ImageDecoder>,
    runs: Weak<Runs>,
) {
    let spawned = std::thread::Builder::new().name("folo-gpu-idle".into()).spawn(move || {
        let (mut dropped, mut runs_seen) = (None, 0);
        loop {
            let Some(tick) =
                idle.upgrade().map(|g| g.release_after_ms.load(Ordering::Relaxed).clamp(50, 10_000) / 2)
            else {
                return;
            };
            std::thread::sleep(Duration::from_millis(tick));
            let (Some(g), Some(predictors), Some(images), Some(runs)) =
                (idle.upgrade(), predictors.upgrade(), images.upgrade(), runs.upgrade())
            else {
                return;
            };
            g.release_images(&images);
            // The counter also shows a run that started and ended since the last look.
            let (busy, count) = (runs.busy(), runs.activity());
            if busy || count != runs_seen {
                runs_seen = count;
                g.run_seen();
            }
            if busy || g.active.load(Ordering::SeqCst) > 0 {
                continue;
            }
            let last = g.last_ms.load(Ordering::SeqCst);
            let since = g.now_ms().saturating_sub(last);
            if since >= g.predictors_after_ms.load(Ordering::Relaxed) && dropped != Some(last) {
                dropped = Some(last);
                if predictors.clear() {
                    g.gpu_used.store(true, Ordering::SeqCst);
                }
                // The weights of a dropped model on the CPU go into the buffer cache.
                g.cpu_used.store(true, Ordering::SeqCst);
            }
            g.release_cpu_buffers();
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

    #[test]
    fn images_are_decoded_on_one_thread_while_others_need_the_cpu() {
        let idle = Arc::new(GpuIdle::new());
        let request = idle.using();
        let threads = |training| [Device::Cpu, Device::Gpu(0)].map(|d| request.decode_threads(d, training));
        assert_eq!((threads(false), threads(true)), ([usize::MAX; 2], [1; 2]));
        let other = idle.using();
        assert_eq!(threads(false), [1, usize::MAX]);
        drop(other);
        assert_eq!(threads(false), [usize::MAX; 2]);
    }

    #[test]
    fn image_memory_is_freed_once_no_request_needs_it() {
        let image = folo_data::Image::new(700, 600, [9; 3]);
        let jpeg = folo_data::encode(&image, folo_data::ImageFormat::Jpeg(90)).unwrap();
        let images = ImageDecoder::new(super::super::IMAGE_MEMORY);
        drop(images.decode(&jpeg, 1).unwrap());
        // Nothing on CPUs without `folo-data`'s own JPEG decoder.
        let kept = images.kept();
        let idle = Arc::new(GpuIdle::new());
        assert!(!idle.release_images(&images), "before the release time");
        assert_eq!(images.kept(), kept);
        idle.release_after_ms.store(0, Ordering::Relaxed);
        let request = idle.using();
        assert!(!idle.release_images(&images), "while a request runs");
        assert_eq!(images.kept(), kept);
        drop(request);
        assert!(idle.release_images(&images));
        assert_eq!(images.kept(), 0);
    }

    #[test]
    fn cpu_buffers_are_freed_once_after_the_last_request_or_run() {
        let idle = Arc::new(GpuIdle::new());
        drop(idle.using());
        idle.release_after_ms.store(0, Ordering::Relaxed);
        assert!(!idle.release_cpu_buffers(), "while the models are kept");
        idle.predictors_after_ms.store(0, Ordering::Relaxed);
        let request = idle.using();
        assert!(!idle.release_cpu_buffers(), "while a request runs");
        drop(request);
        assert!(idle.release_cpu_buffers());
        assert!(!idle.release_cpu_buffers(), "nothing has used the CPU since");
        drop(idle.using());
        assert!(idle.release_cpu_buffers());

        idle.run_seen();
        idle.predictors_after_ms.store(60_000, Ordering::Relaxed);
        assert!(!idle.release_cpu_buffers(), "right after a run");
        idle.predictors_after_ms.store(0, Ordering::Relaxed);
        assert!(idle.release_cpu_buffers(), "no request has to follow");
    }
}
