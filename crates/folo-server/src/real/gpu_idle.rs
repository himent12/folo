//! Idle sweeper that releases cached GPU and CPU buffers, predictors and image memory after inactivity.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};

use folo_core::Device;
use folo_core::cpu::{buffer_cache_bytes, clear_buffer_cache};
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

    /// Frees the memory kept for the next images when no request has needed it for the release time. Returns whether it
    /// did.
    fn release_images(&self, images: &ImageDecoder) -> bool {
        // `active` first: a request that ends writes the time before it leaves `active`.
        let unused = self.active.load(Ordering::SeqCst) == 0
            && self.now_ms().saturating_sub(self.last_ms.load(Ordering::SeqCst))
                >= self.release_after_ms.load(Ordering::Relaxed);
        if unused {
            images.clear();
        }
        unused
    }

    pub(super) fn using(self: &Arc<Self>) -> GpuUse {
        self.active.fetch_add(1, Ordering::SeqCst);
        GpuUse { idle: self.clone(), gpu: AtomicBool::new(false) }
    }
}

/// What the sweeper knows about the CPU buffers that the engine keeps for reuse (up to 1 GiB). Everything that
/// calculates on the CPU changes how many bytes that are, also exports and training runs, which do not go through
/// [`GpuIdle::using`]. So a size that stays the same means that nobody needs them. If it stays the same by chance,
/// freeing them costs a little time but changes no result: buffers in use are not in the cache.
#[derive(Default)]
struct CpuCache {
    bytes: usize,
    /// When `bytes` last changed, or when the cache was last emptied.
    since_ms: u64,
}

impl CpuCache {
    /// Notes the size at `now_ms`. Returns whether the cache holds something and has not changed for `quiet_ms`.
    fn unused(&mut self, bytes: usize, now_ms: u64, quiet_ms: u64) -> bool {
        if bytes != self.bytes {
            *self = CpuCache { bytes, since_ms: now_ms };
        }
        bytes > 0 && now_ms.saturating_sub(self.since_ms) >= quiet_ms
    }
}

/// Gives freed memory back to the system, as far as the C library can. glibc keeps freed blocks of up to 32 MiB for
/// itself, and most buffers of a model are smaller: without this, more than half of an emptied buffer cache stays with
/// the process. The C libraries of other systems have no such call and may keep some of it.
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
        let (mut dropped, mut cpu) = (None, CpuCache::default());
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
            if g.active.load(Ordering::SeqCst) > 0 || runs.busy() {
                continue;
            }
            let last = g.last_ms.load(Ordering::SeqCst);
            let now = g.now_ms();
            let since = now.saturating_sub(last);
            let keep = g.predictors_after_ms.load(Ordering::Relaxed);
            let cpu_unused = cpu.unused(buffer_cache_bytes(), now, keep);
            if since >= keep {
                if dropped != Some(last) {
                    dropped = Some(last);
                    if predictors.clear() {
                        g.gpu_used.store(true, Ordering::SeqCst);
                    }
                    // The weights of a model on the CPU go into the cache. That does not count as use.
                    cpu.bytes = buffer_cache_bytes();
                }
                // Not earlier: the next picture would have to get its buffers from the system again. Now it has to load
                // its model anyway.
                if cpu_unused {
                    clear_buffer_cache();
                    trim_heap();
                    cpu = CpuCache { bytes: buffer_cache_bytes(), since_ms: now };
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
    fn cpu_buffers_are_unused_once_their_size_stays_the_same() {
        let mut cpu = CpuCache::default();
        assert!(!cpu.unused(0, 1_000, 300), "nothing to free");
        assert!(!cpu.unused(70, 2_000, 300), "just used");
        assert!(!cpu.unused(70, 2_299, 300));
        assert!(cpu.unused(70, 2_300, 300));
        assert!(!cpu.unused(50, 2_301, 300), "used again");
        assert!(!cpu.unused(70, 2_600, 300), "and again");
        assert!(cpu.unused(70, 2_900, 300));
        assert!(!cpu.unused(0, 2_901, 300), "emptied");
        assert!(!cpu.unused(0, 9_000, 300));
    }
}
