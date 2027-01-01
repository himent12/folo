//! Feeding batches to a GPU: a thread takes the loader's `u8` batches and stages each one's pixels in a mapped
//! staging buffer ([`folo_gpu::GpuContext::stage`]) while the current step runs, so the training thread only
//! encodes a buffer copy and a `u8 → f32 / 255` conversion per batch. Training stages VFM targets the same way.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, sync_channel};
use std::thread::JoinHandle;

use folo_core::{DType, Device, Tensor};
use folo_data::{Batch, EpochIter};
use folo_gpu::{GpuContext, Staged};

use super::distill_step::{StagedVfm, stage_vfm};
use crate::error::{Error, Result};

/// A training epoch's batches, each with its staged pixels and VFM targets when the device is a GPU.
pub(super) type TrainSource = Box<dyn Iterator<Item = Result<(Batch, Option<Staged>, StagedVfm)>> + Send>;

/// Maximum total host staging bytes across queued, blocked-producer, and in-flight consumer buffers in [`Feeder`],
/// counted in size classes. The 256 unused bytes of a buffer up to 16 MiB ([`folo_gpu::context::staging_size`]) come on
/// top.
const FEED_STAGE_MAX_BYTES: usize = 256 << 20;

/// One batch's share of [`FEED_STAGE_MAX_BYTES`] when none is queued: the consumer holds one staged batch while the
/// producer waits with the next. Counted in the same way.
pub(super) const STAGE_BATCH_MAX_BYTES: u64 = FEED_STAGE_MAX_BYTES as u64 / 2;

/// Maximum queued staged batches buffered in `Feeder`'s channel (`2` queued + `1` blocked in `tx.send`
/// + `1` in consumer / async remap = `4`, matching `folo-gpu`'s `STAGING_KEEP = 4` without pool churn).
const FEED_STAGE_MAX_DEPTH: usize = 2;

/// The size class of `folo-gpu`'s staging buffer for `bytes` bytes, without the unused bytes at its end.
fn staging_class(bytes: usize) -> u64 {
    let aligned = (bytes as u64).checked_next_multiple_of(4).map_or(u64::MAX, |n| n.max(4));
    folo_gpu::pool::size_class(aligned)
}

/// Which `targets` (sizes in bytes, `None` for an absent one) fit in `budget` beside a batch's `pixels`, taken in
/// order. One that does not fit leaves its room to the next.
pub(super) fn targets_within<const N: usize>(
    pixels: usize,
    targets: [Option<usize>; N],
    budget: u64,
) -> [bool; N] {
    let mut left = budget.saturating_sub(staging_class(pixels));
    targets.map(|t| {
        let rest = t.and_then(|bytes| left.checked_sub(staging_class(bytes)));
        left = rest.unwrap_or(left);
        rest.is_some()
    })
}

/// Computes a bounded staging channel depth in `0..=FEED_STAGE_MAX_DEPTH` from the per-batch byte size,
/// accounting for `folo-gpu`'s pool size-class rounding and the 2 live buffers outside the channel
/// (1 blocked producer + 1 consumer/remap). Returns `0` (rendezvous) for oversized batches.
pub(crate) fn stage_depth_for_bytes(batch_bytes: usize) -> usize {
    if batch_bytes == 0 {
        return FEED_STAGE_MAX_DEPTH;
    }
    let total_slots = (FEED_STAGE_MAX_BYTES as u64 / staging_class(batch_bytes)) as usize;
    total_slots.saturating_sub(2).min(FEED_STAGE_MAX_DEPTH)
}

/// One epoch's batches, staged ahead on a thread, each with what `prepare` returned for it. Dropping it stops the
/// thread (and the loader).
pub(crate) struct Feeder<X> {
    rx: Option<Receiver<Result<(Batch, Staged, X)>>>,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl<X: Send + 'static> Feeder<X> {
    /// Stage `iter`'s batches for `ctx`, keeping up to `depth` batches (see [`stage_depth_for_bytes`]) queued
    /// ahead of the consumer, with immediate buffer recycling and clean cancellation.
    fn new(
        iter: EpochIter,
        ctx: GpuContext,
        depth: usize,
        keep_pixels: bool,
        prepare: impl Fn(&mut Batch) -> Result<X> + Send + 'static,
    ) -> Result<Self> {
        let (tx, rx) = sync_channel(depth);
        let recycler = iter.recycler();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = stop.clone();
        let thread = std::thread::Builder::new()
            .name("folo-feed".into())
            .spawn(move || {
                for b in iter {
                    if stop_bg.load(Ordering::Acquire) {
                        if let Ok(mut b) = b {
                            recycler.recycle_batch(&mut b);
                        }
                        return;
                    }
                    let item = b.map_err(Error::from).and_then(|mut b| {
                        let extra = prepare(&mut b)?;
                        if stop_bg.load(Ordering::Acquire) {
                            recycler.recycle_batch(&mut b);
                            return Err(Error::Failed("batch feeder stopped".into()));
                        }
                        let staged = ctx.stage(&b.images_u8).map_err(|e| Error::Core(e.into()))?;
                        if !keep_pixels {
                            recycler.recycle_batch(&mut b);
                        }
                        Ok((b, staged, extra))
                    });
                    if stop_bg.load(Ordering::Acquire) {
                        return;
                    }
                    let failed = item.is_err();
                    if tx.send(item).is_err() || failed {
                        return;
                    }
                }
            })
            .map_err(|e| Error::Failed(format!("failed to spawn the batch feeder: {e}")))?;
        Ok(Feeder { rx: Some(rx), stop, thread: Some(thread) })
    }
}

impl<X> Iterator for Feeder<X> {
    type Item = Result<(Batch, Staged, X)>;

    fn next(&mut self) -> Option<Self::Item> {
        match self.rx.as_ref()?.recv() {
            Ok(item) => Some(item),
            Err(_) => {
                self.rx = None;
                match self.thread.take()?.join() {
                    Ok(()) => None,
                    Err(_) => Some(Err(Error::Failed("batch feeder thread panicked".into()))),
                }
            }
        }
    }
}

impl<X> Drop for Feeder<X> {
    fn drop(&mut self) {
        // Mark stopped before dropping the receiver so the feeder thread skips any pending staging work,
        // recycles its current batch buffer, drops `EpochIter` (parking loader workers), and exits cleanly.
        self.stop.store(true, Ordering::Release);
        self.rx = None;
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// The `[n, 3, h, w]` `dtype` (`F32` or `F16`) input in `0..1` of a staged `u8` batch: one copy to the device,
/// then a single fused `u8 → dtype * (1/255)` pass on the device.
pub(crate) fn staged_tensor_as(
    ctx: &GpuContext,
    device: Device,
    staged: &Staged,
    shape: [usize; 4],
    dtype: DType,
) -> Result<Tensor> {
    let n: usize = shape.iter().product();
    if staged.len() != n as u64 {
        return Err(Error::Failed(format!("staged batch holds {} bytes, expected {n}", staged.len())));
    }
    let buf = ctx.upload_staged(staged).map_err(|e| Error::Core(e.into()))?;
    let x = folo_gpu::tensor_from_buffer(device, DType::U8, shape, buf)?;
    Ok(x.u8_to_float_scale(1.0 / 255.0, dtype)?)
}

/// Stream `iter` directly or through a background [`Feeder`] when `device` has a `folo-gpu` context.
pub(crate) fn batch_source(iter: EpochIter, device: Device) -> Result<super::BatchSource> {
    prepared_batches(iter, device, false, |_| {})
}

/// [`batch_source`] for a training epoch, also staging the VFM targets of the `scales` (P5, P4, P3) its losses
/// use. They are several times the size of the pixels, so at most one such batch waits ahead of the consumer, and
/// targets above [`STAGE_BATCH_MAX_BYTES`] stay on the host for the consumer to upload.
pub(super) fn train_source(iter: EpochIter, device: Device, scales: [bool; 3]) -> Result<TrainSource> {
    Ok(match folo_gpu::context_for(device) {
        Some(c) if scales.contains(&true) => {
            let ctx = c.clone();
            let feeder =
                Feeder::new(iter, c, 0, false, move |b| stage_vfm(&ctx, b, scales, STAGE_BATCH_MAX_BYTES))?;
            Box::new(feeder.map(|r| r.map(|(b, s, v)| (b, Some(s), v))))
        }
        _ => Box::new(batch_source(iter, device)?.map(|r| r.map(|(b, s)| (b, s, StagedVfm::default())))),
    })
}

/// Apply any canvas change before staging. The optional RGB edge adjustment also needs
/// the same pixels again after NMS.
pub(crate) fn prepared_batches(
    iter: EpochIter,
    device: Device,
    keep_pixels: bool,
    prepare: impl Fn(&mut Batch) + Send + 'static,
) -> Result<super::BatchSource> {
    Ok(match folo_gpu::context_for(device) {
        Some(c) => {
            let depth = stage_depth_for_bytes(iter.estimated_batch_bytes());
            let feeder = Feeder::new(iter, c, depth, keep_pixels, move |b| {
                prepare(b);
                Ok(())
            })?;
            Box::new(feeder.map(|r| r.map(|(b, s, ())| (b, Some(s)))))
        }
        None => Box::new(iter.map(move |r| {
            let mut batch = r?;
            prepare(&mut batch);
            Ok((batch, None))
        })),
    })
}

/// Upload a batch (from a pre-staged GPU buffer if present, else via `batch_tensor`) as `dtype`.
pub(crate) fn load_batch_tensor(
    ctx: Option<&GpuContext>,
    device: Device,
    batch: &mut Batch,
    staged: Option<Staged>,
    dtype: DType,
) -> Result<Tensor> {
    match (ctx, staged) {
        (Some(c), Some(st)) => staged_tensor_as(c, device, &st, batch.shape, dtype),
        _ => crate::val::batch_tensor(batch, device, dtype),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use folo_data::synthetic::{SyntheticConfig, SyntheticDataset};
    use folo_data::{DataLoader, LoaderConfig, Split};

    /// A batch staged on a lost device comes out of the feeder as a folo-core error that folo-gpu recognises as
    /// device loss (so the trainer names the checkpoint to resume from), not as a generic failure.
    #[test]
    fn feeder_reports_a_lost_device() {
        let Ok(ctx) = GpuContext::new() else {
            eprintln!("note: skipping GPU test, no adapter");
            return;
        };
        if ctx.summary().device_type == "Cpu" && std::env::var("FOLO_GPU_TEST_SOFTWARE").is_err() {
            eprintln!("note: skipping GPU test on a software adapter");
            return;
        }
        let cfg = SyntheticConfig { images: 4, imgsz: 64, ..SyntheticConfig::default() };
        let ds = std::sync::Arc::new(SyntheticDataset::new(cfg, Split::Train).unwrap());
        let lc =
            LoaderConfig { batch_size: 2, imgsz: 64, workers: 1, u8_images: true, ..LoaderConfig::default() };
        let loader = DataLoader::new(ds, lc).unwrap();
        ctx.destroy_device();
        let mut feed = Feeder::new(loader.epoch(0), ctx, 2, false, |_| Ok(())).unwrap();
        match feed.next() {
            Some(Err(Error::Core(e))) => assert!(folo_gpu::is_device_lost(&e), "{e}"),
            other => panic!("expected a device-lost error, got {:?}", other.map(|r| r.map(|_| ()))),
        }
        assert!(feed.next().is_none(), "the feeder stops after the error");
    }

    /// The bytes a staging buffer really takes.
    fn padded(bytes: usize) -> u64 {
        folo_gpu::context::staging_size(bytes as u64, u64::MAX)
    }

    #[test]
    fn stage_depth_scales_with_memory_budget() {
        assert_eq!(stage_depth_for_bytes(0), FEED_STAGE_MAX_DEPTH);
        // 640px bs=24 (~28.1 MiB -> 32 MiB class): 256/32 - 2 = 6 -> capped at 2 (4 live = STAGING_KEEP).
        assert_eq!(stage_depth_for_bytes(24 * 3 * 640 * 640), 2);
        // 800px bs=24 (~43.9 MiB -> 48 MiB class): 256/48 - 2 = 3 -> capped at 2.
        assert_eq!(stage_depth_for_bytes(24 * 3 * 800 * 800), 2);
        // Exact 64 MiB class boundary: 4 * 64 MiB = 256 MiB -> depth 2.
        assert_eq!(stage_depth_for_bytes(64 << 20), 2);
        // Buffers of that size have no unused bytes, so four of them take exactly the budget.
        assert_eq!(4 * padded(64 << 20), FEED_STAGE_MAX_BYTES as u64);
        // Just over 64 MiB rounds to 80 MiB class: 256/80 = 3 -> 3 - 2 = 1.
        assert_eq!(stage_depth_for_bytes((64 << 20) + 1), 1);
        assert_eq!(stage_depth_for_bytes(80 << 20), 1);
        // Just over 80 MiB rounds to 96 MiB class: 256/96 = 2 -> 2 - 2 = 0 (rendezvous).
        assert_eq!(stage_depth_for_bytes((80 << 20) + 1), 0);
        // Oversized batches use rendezvous (`sync_channel(0)`) instead of exceeding the budget.
        assert_eq!(stage_depth_for_bytes(100 << 20), 0);
        assert_eq!(stage_depth_for_bytes(200 << 20), 0);
        assert_eq!(stage_depth_for_bytes(512 << 20), 0);
    }

    #[test]
    fn targets_above_a_batchs_staging_share_stay_on_the_host() {
        // 384 channels at 640 px: P5 is 20x20, P4 40x40 and P3 80x80 `f32` cells per image.
        let pixels = |b: usize| b * 3 * 640 * 640;
        let vfm = |b: usize, c: usize| [20usize, 40, 80].map(|g| Some(4 * b * c * g * g));
        let fits = |b, c| targets_within(pixels(b), vfm(b, c), STAGE_BATCH_MAX_BYTES);
        assert_eq!(fits(4, 384), [true, true, true]);
        assert_eq!(fits(16, 384), [true, true, false]);
        assert_eq!(fits(16, 768), [true, true, false]);
        assert_eq!(fits(32, 768), [true, false, false]);
        assert_eq!(fits(128, 384), [false; 3], "the pixels alone take the share");
        // An absent or oversized target leaves its room to the next, and the limit itself still fits.
        let mib = |n: usize| Some(n << 20);
        assert_eq!(targets_within(16 << 20, [None, mib(128), mib(112)], 128 << 20), [false, false, true]);
        assert_eq!(targets_within(16 << 20, [mib(112), mib(1), None], 128 << 20), [true, false, false]);
        // Two overlapping batches never exceed the budget of the whole feeder by more than the unused bytes of their
        // buffers up to 16 MiB.
        for (b, c) in (1..=64).flat_map(|b| [384, 768, 1024].map(|c| (b, c))) {
            let staged = vfm(b, c).into_iter().zip(fits(b, c)).filter(|t| t.1).filter_map(|t| t.0);
            let buffers: Vec<usize> = staged.chain([pixels(b)]).collect();
            let batch: u64 = buffers.iter().map(|&bytes| padded(bytes)).sum();
            let small = buffers.iter().filter(|&&bytes| staging_class(bytes) <= 16 << 20).count() as u64;
            let most = FEED_STAGE_MAX_BYTES as u64 + 2 * small * 256;
            assert!(2 * batch <= most, "batch {b}, {c} channels: {batch} B");
        }
    }

    #[test]
    fn feeder_preserves_order_recycles_and_stops_cleanly_on_early_drop() {
        let Ok(ctx) = GpuContext::new() else {
            eprintln!("note: skipping GPU test, no adapter");
            return;
        };
        if ctx.summary().device_type == "Cpu" && std::env::var("FOLO_GPU_TEST_SOFTWARE").is_err() {
            eprintln!("note: skipping GPU test on a software adapter");
            return;
        }
        let cfg = SyntheticConfig { images: 12, imgsz: 64, val_fraction: 0.0, ..SyntheticConfig::default() };
        let ds = std::sync::Arc::new(SyntheticDataset::new(cfg, Split::Train).unwrap());
        let lc = LoaderConfig {
            batch_size: 2,
            imgsz: 64,
            workers: 2,
            shuffle: false,
            u8_images: true,
            augment: None,
            ..LoaderConfig::default()
        };
        let loader = DataLoader::new(ds, lc).unwrap();
        let feed = Feeder::new(loader.epoch(0), ctx.clone(), 2, false, |_| Ok(())).unwrap();
        let mut seen = Vec::new();
        for item in feed {
            let (batch, staged, ()) = item.unwrap();
            assert!(batch.images_u8.is_empty(), "keep_pixels=false recycles batch pixels");
            assert_eq!(staged.len(), (2 * 3 * 64 * 64) as u64);
            seen.extend(batch.meta.iter().map(|m| m.index));
        }
        assert_eq!(seen, (0..12).collect::<Vec<_>>());

        // Early drop after 1 batch must exit cleanly and allow subsequent epochs on the same loader.
        let mut early = Feeder::new(loader.epoch(1), ctx.clone(), 2, false, |_| Ok(())).unwrap();
        assert!(early.next().unwrap().is_ok());
        drop(early);
        let after: Vec<_> = Feeder::new(loader.epoch(2), ctx, 2, false, |_| Ok(()))
            .unwrap()
            .map(|r| r.unwrap().0.meta.len())
            .collect();
        assert_eq!(after, vec![2; 6]);
    }
}
