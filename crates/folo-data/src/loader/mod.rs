//! Multi-threaded, deterministic batching data loader.
//!
//! Each epoch has a fixed sample order (a seeded shuffle of `(seed, epoch)`) and every sample position has its own
//! RNG stream `(seed, epoch, position)`. A persistent pool of worker threads claims positions lock-free from an
//! atomic gate, decodes and augments straight into disjoint planar batch slots, and sends results to a persistent
//! collator thread that restores order in O(1) and builds [`Batch`]es. The output is therefore identical for any
//! number of workers. In-flight work is bounded by a window of positions plus a bounded batch channel; dropping an
//! epoch iterator cancels remaining work and parks the workers until the next epoch, and dropping the [`DataLoader`]
//! shuts down and joins every thread.

mod canvas;
mod config;
mod gate;
mod pool;
mod rect;
mod rfs;
#[cfg(test)]
mod tests;
mod workers;

use canvas::Canvases;
pub use config::{
    Batch, ImageMeta, LoaderConfig, Throughput, multi_scale_bounds, multi_scale_imgsz, multi_scale_imgsz_at,
};
use gate::Gate;
pub use pool::BatchRecycler;
use rfs::RepeatFactorSampler;
use workers::WorkerPool;

use crate::augment::{FetchedSample, ProducedMeta, TrainTransform};
use crate::dataset::{Dataset, Issue, IssueKind};
use crate::disk_cache::{DiskCacheNeed, DiskImageCache, LoaderCache};
use crate::error::{DataError, Result, bail_cfg};
use crate::jpeg::RowStarts;
use crate::ram_cache::{CacheMode, RamCache};
use crate::rng::Rng;
use crate::simd::PlanarDst;
use crate::vfm::{VfmContext, VfmLoc, VfmSamples, check_vfm_output_size, collate_vfm};
use crossbeam_channel::{Receiver, Sender};
use pool::{BatchAlloc, BatchBufPool, Slot};
use rect::Rect;
use std::collections::BTreeMap;
use std::path::PathBuf;
#[cfg(test)]
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

pub(super) struct Shared {
    ds: Arc<dyn Dataset>,
    cfg: LoaderConfig,
    /// Nominal output `[width, height]` in pixels (`[cfg.imgsz, cfg.imgsz]` for square loaders).
    output_size: [u32; 2],
    /// Maximum pixel count per batch image buffer (used for buffer reservation and staging budgets).
    estimated_batch_bytes: usize,
    canvases: Option<Canvases>,
    /// With [`LoaderConfig::rect`].
    rect: Option<Rect>,
    failures: Mutex<BTreeMap<usize, String>>,
    /// With [`CacheMode::Ram`].
    ram: Option<Arc<RamCache>>,
    /// With [`CacheMode::Disk`].
    disk: Option<Arc<LoaderCache>>,
    /// Where the rows of the JPEGs start, when they are decoded in every epoch and only in part.
    notes: Option<Arc<RowStarts>>,
    /// Reusable batch pixel buffers shared across batches and epochs of this loader.
    batch_pool: Arc<BatchBufPool>,
    /// Persistent worker + collator thread pool reused across epochs (checked out by `EpochIter`).
    worker_pool: Mutex<Option<WorkerPool>>,
    /// Pre-resolved `dataset_index -> Option<VfmLoc>` lookup table when `cfg.vfm` is `Some`.
    vfm_slots: Option<Box<[Option<VfmLoc>]>>,
    /// Precomputed Repeat-Factor Sampling schedule when `cfg.repeat_factor_t > 0.0`.
    rfs: Option<RepeatFactorSampler>,
    /// Test-only fault-injection position (`usize::MAX` = disabled), scoped strictly to this loader.
    #[cfg(test)]
    inject_worker_panic_pos: AtomicUsize,
}

/// Maximum consecutive substitutes tried for an unreadable image.
pub(crate) const MAX_SUBSTITUTES: usize = 64;

impl Shared {
    /// The `[width, height]` of batch `batch_idx`, which has these `images`.
    fn batch_wh(&self, epoch: u32, batch_idx: usize, images: &[usize]) -> [u32; 2] {
        if let Some(Canvases::ByIndex(sizes)) = &self.canvases {
            let first = sizes[images[0]];
            if images.iter().all(|&i| sizes[i] == first) {
                return first;
            }
        }
        let square = self.square_wh(epoch, batch_idx);
        self.rect.as_ref().map_or(square, |rect| rect.batch_wh(images, square[0]))
    }

    fn square_wh(&self, epoch: u32, batch_idx: usize) -> [u32; 2] {
        if self.cfg.multi_scale > 0.0 {
            let s = multi_scale_imgsz_at(
                self.output_size[0],
                self.cfg.multi_scale,
                self.cfg.multi_scale_interval,
                self.cfg.seed,
                epoch,
                batch_idx,
            );
            [s, s]
        } else {
            self.output_size
        }
    }

    /// Loads sample `i` for an output of `size`; if it cannot be read, records the failure and deterministically tries
    /// `i + 1`, `i + 2`, ...
    fn fetch(&self, i: usize, size: [u32; 2]) -> Result<FetchedSample> {
        let n = self.ds.len();
        let mut last = None;
        for k in 0..MAX_SUBSTITUTES.min(n) {
            let j = (i + k) % n;
            let got = match (&self.ram, &self.disk) {
                (Some(c), _) => {
                    c.get(j, || self.ds.get(j)).map(|entry| FetchedSample::Shared { index: j, entry })
                }
                (None, Some(c)) => c.fetch(&*self.ds, j, size, self.notes.as_ref()),
                (None, None) => FetchedSample::load(&*self.ds, j, self.notes.as_ref()),
            };
            match got {
                Ok(f) => return Ok(f),
                // Another picture in its place would hide that the dataset is not the recorded one.
                Err(e @ DataError::Changed { .. }) => return Err(e),
                Err(e) => {
                    self.failures
                        .lock()
                        .unwrap_or_else(|p| p.into_inner())
                        .entry(j)
                        .or_insert_with(|| e.to_string());
                    last = Some(e);
                }
            }
        }
        Err(last.unwrap_or(DataError::OutOfRange { index: i, len: n }))
    }

    /// Transforms the sample at epoch position `pos` straight into `dst`. A panic (a bug in a dataset or transform)
    /// becomes an error for that batch instead of silently ending the epoch.
    fn produce_into(
        &self,
        transform: &TrainTransform,
        size: [u32; 2],
        epoch: u32,
        pos: usize,
        index: usize,
        dst: &mut PlanarDst<'_>,
    ) -> Result<ProducedMeta> {
        let mut rng = Rng::derive(&[self.cfg.seed, epoch as u64, pos as u64]);
        let lookup = |i: usize| self.vfm_slots.as_deref().and_then(|s| s.get(i).copied().flatten());
        let vfm_ctx = self.cfg.vfm.as_deref().map(|store| VfmContext {
            store,
            lookup: &lookup,
            want_p4: self.cfg.vfm_p4,
            want_p3: self.cfg.vfm_p3,
        });
        let fetch = |i: usize| self.fetch(self.rect.as_ref().map_or(i, |rect| rect.partner(index, i)), size);
        let run = || {
            transform.apply_into_planar(size, index, self.ds.len(), &fetch, &mut rng, dst, vfm_ctx.as_ref())
        };
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(run)).unwrap_or_else(|p| {
            let msg = p
                .downcast_ref::<&str>()
                .map(|s| s.to_string())
                .or_else(|| p.downcast_ref::<String>().cloned());
            Err(DataError::Format(format!("panic while loading sample {index}: {}", msg.unwrap_or_default())))
        })
    }
}

/// Batches a [`Dataset`] with worker threads. See the module docs for the determinism guarantees.
pub struct DataLoader {
    shared: Arc<Shared>,
}

impl DataLoader {
    /// Creates a loader. Fails on an empty dataset or invalid settings.
    pub fn new(ds: Arc<dyn Dataset>, cfg: LoaderConfig) -> Result<Self> {
        let imgsz = cfg.imgsz;
        Self::new_inner(ds, cfg, [imgsz, imgsz], None, 0.0, None)
    }

    /// Like [`Self::new`], but exclude scores strictly below `ignore_below` from repeat-factor
    /// sampling only. Reads [`Dataset::weights`] without decoding images. Unscored boxes count as
    /// positives and all boxes and scores still reach the training pipeline.
    pub fn new_with_rfs_ignore_below(
        ds: Arc<dyn Dataset>,
        cfg: LoaderConfig,
        ignore_below: f32,
    ) -> Result<Self> {
        if !(0.0..1.0).contains(&ignore_below) {
            bail_cfg!("RFS ignore threshold must be finite and in [0, 1), got {ignore_below}");
        }
        let imgsz = cfg.imgsz;
        Self::new_inner(ds, cfg, [imgsz, imgsz], None, ignore_below, None)
    }

    /// Like [`Self::new_with_rfs_ignore_below`], sharing an existing [`RamCache`] across loaders
    /// (for example, ranks of a local multi-GPU swarm) without multiplying memory reservations.
    pub fn new_with_shared_ram(
        ds: Arc<dyn Dataset>,
        cfg: LoaderConfig,
        ignore_below: f32,
        ram: Arc<RamCache>,
    ) -> Result<Self> {
        if !(0.0..1.0).contains(&ignore_below) {
            bail_cfg!("RFS ignore threshold must be finite and in [0, 1), got {ignore_below}");
        }
        if ram.len() != ds.len() || !ram.matches(&cfg) {
            bail_cfg!("shared RAM cache does not match dataset size or loader resolution");
        }
        let imgsz = cfg.imgsz;
        Self::new_inner(ds, cfg, [imgsz, imgsz], None, ignore_below, Some(ram))
    }

    /// Letterbox validation samples to preferred `[width, height]` canvases in dataset order.
    /// Each must fit the pixel count of the nominal square. A batch with different requests
    /// uses that square. Shards choose sizes for their own batches, including partial ones.
    /// Unreadable samples retain the slot's size even when replaced by a different image.
    pub fn new_val_canvases(
        ds: Arc<dyn Dataset>,
        cfg: LoaderConfig,
        canvases: Vec<[u32; 2]>,
    ) -> Result<Self> {
        canvas::check_config(&cfg)?;
        let side = cfg.imgsz;
        if canvases.len() != ds.len() || canvases.iter().any(|&size| !canvas::fits(size, side)) {
            bail_cfg!(
                "expected one canvas per image with sides of at least 8 and at most {side}×{side} pixels in total"
            );
        }
        Self::new_inner(
            ds,
            cfg,
            [side, side],
            Some(Canvases::ByIndex(canvases.into_boxed_slice())),
            0.0,
            None,
        )
    }

    /// Creates a deterministic loader producing fixed rectangular `[B, 3, height, width]` batches for
    /// `size = [width, height]` (each side `>= 8`).
    ///
    /// When `width == height`, sets `cfg.imgsz = width` and uses the same path as [`Self::new`] so the square output
    /// and `multi_scale` behaviour remain identical. When `width != height`, `cfg.multi_scale` must be `0.0`, and
    /// `cfg.imgsz` is normalised to `width.max(height)`.
    pub fn new_rect(ds: Arc<dyn Dataset>, mut cfg: LoaderConfig, size: [u32; 2]) -> Result<Self> {
        cfg.imgsz = size[0].max(size[1]);
        Self::new_inner(ds, cfg, size, None, 0.0, None)
    }

    fn new_inner(
        ds: Arc<dyn Dataset>,
        cfg: LoaderConfig,
        output_size: [u32; 2],
        canvases: Option<Canvases>,
        rfs_ignore_below: f32,
        shared_ram: Option<Arc<RamCache>>,
    ) -> Result<Self> {
        if cfg.batch_size == 0 {
            bail_cfg!("batch_size must be at least 1");
        }
        let [ow, oh] = output_size;
        if ow.min(oh) < 8 {
            if ow == oh {
                bail_cfg!("imgsz must be at least 8, got {ow}");
            }
            bail_cfg!("output size sides must be at least 8, got {ow}x{oh}");
        }
        if !(cfg.multi_scale.is_finite() && (0.0..=0.5).contains(&cfg.multi_scale)) {
            bail_cfg!("multi_scale must be finite and in [0, 0.5], got {}", cfg.multi_scale);
        }
        if cfg.multi_scale_interval == 0 {
            bail_cfg!("multi_scale_interval must be at least 1");
        }
        if !(cfg.repeat_factor_t.is_finite() && (0.0..=1.0).contains(&cfg.repeat_factor_t)) {
            bail_cfg!("repeat_factor_t must be finite and in [0, 1], got {}", cfg.repeat_factor_t);
        }
        if ow != oh && cfg.multi_scale > 0.0 {
            bail_cfg!("multi_scale requires a square output, got {ow}x{oh}");
        }
        if ow != oh && ow.max(oh) > u32::MAX / 2 {
            bail_cfg!("output {ow}x{oh} exceeds the mosaic size limit");
        }
        if let Some(a) = &cfg.augment {
            a.validate().map_err(DataError::Config)?;
        }
        if ds.is_empty() {
            bail_cfg!("dataset is empty");
        }
        if cfg.vfm_p3 && cfg.vfm.is_none() {
            bail_cfg!("LoaderConfig::vfm_p3 requires LoaderConfig::vfm to be set");
        }
        if cfg.vfm_p4 && cfg.vfm.is_none() {
            bail_cfg!("LoaderConfig::vfm_p4 requires LoaderConfig::vfm to be set");
        }
        if cfg.vfm.is_some() {
            check_vfm_output_size(output_size)?;
        }
        let vfm_slots = cfg.vfm.as_deref().map(|store| {
            (0..ds.len())
                .map(|i| ds.image_path(i).and_then(|p| store.lookup_path(p)))
                .collect::<Vec<_>>()
                .into_boxed_slice()
        });
        let [max_w, max_h] = if ow == oh && cfg.multi_scale > 0.0 {
            let s = multi_scale_bounds(cfg.imgsz, cfg.multi_scale).1.max(cfg.imgsz);
            [s, s]
        } else {
            output_size
        };
        let elem_bytes = if cfg.u8_images { size_of::<u8>() } else { size_of::<f32>() };
        if (max_w as usize)
            .checked_mul(max_h as usize)
            .and_then(|p| p.checked_mul(3))
            .and_then(|slot| slot.checked_mul(cfg.batch_size))
            .and_then(|elems| elems.checked_mul(elem_bytes))
            .is_none_or(|b| b > isize::MAX as usize)
        {
            if ow == oh {
                bail_cfg!("batch_size {} at imgsz {} overflows batch buffer size", cfg.batch_size, max_w);
            }
            bail_cfg!(
                "batch_size {} at size {}x{} overflows batch buffer size",
                cfg.batch_size,
                max_w,
                max_h
            );
        }
        let rfs = (cfg.repeat_factor_t > 0.0)
            .then(|| RepeatFactorSampler::new(&*ds, cfg.repeat_factor_t, rfs_ignore_below))
            .transpose()?;
        let raw_epoch_len = rfs.as_ref().map_or(ds.len(), RepeatFactorSampler::epoch_len);
        let rect = rect::of(&*ds, &cfg, output_size)?;
        let reserve_cap = if cfg.multi_scale > 0.0 || cfg.rect {
            cfg.batch_size.min(raw_epoch_len) * 3 * (max_w as usize) * (max_h as usize)
        } else {
            0
        };
        let estimated_batch_bytes = cfg
            .batch_size
            .min(raw_epoch_len.max(1))
            .saturating_mul(3)
            .saturating_mul(max_w as usize)
            .saturating_mul(max_h as usize)
            .saturating_mul(elem_bytes);
        let ram = match (shared_ram, cfg.cache) {
            (Some(shared), _) => Some(shared),
            (None, CacheMode::Ram) if cfg.multi_scale > 0.0 || cfg.rect => {
                Some(Arc::new(RamCache::new_raw(&*ds, max_w)?))
            }
            (None, CacheMode::Ram) if ow == oh => Some(Arc::new(RamCache::new(&*ds, cfg.imgsz)?)),
            (None, CacheMode::Ram) => Some(Arc::new(RamCache::new_rect(&*ds, output_size)?)),
            (None, CacheMode::None | CacheMode::Disk) => None,
        };
        let disk = (ram.is_none() && cfg.cache == CacheMode::Disk)
            .then(|| LoaderCache::open(&cfg, output_size, max_w.max(max_h), &*ds))
            .transpose()?;
        // Without augmentation every sample shows its whole image.
        let notes = (ram.is_none() && cfg.augment.is_some() && crate::jpeg::supported())
            .then(|| Arc::new(RowStarts::new(ds.len())));
        Ok(DataLoader {
            shared: Arc::new(Shared {
                ds,
                cfg,
                output_size,
                estimated_batch_bytes,
                canvases,
                rect,
                failures: Mutex::new(BTreeMap::new()),
                ram,
                disk,
                notes,
                batch_pool: Arc::new(BatchBufPool::new(reserve_cap)),
                worker_pool: Mutex::new(None),
                vfm_slots,
                rfs,
                #[cfg(test)]
                inject_worker_panic_pos: AtomicUsize::new(usize::MAX),
            }),
        })
    }

    /// The configuration.
    pub fn config(&self) -> &LoaderConfig {
        &self.shared.cfg
    }

    /// The record in [`LoaderConfig::vfm`] of each image of the dataset, `None` for an image without one.
    pub fn vfm_slots(&self) -> Option<&[Option<VfmLoc>]> {
        self.shared.vfm_slots.as_deref()
    }

    /// Nominal output `[width, height]` in pixels (`[cfg.imgsz, cfg.imgsz]` for square loaders).
    pub fn output_size(&self) -> [u32; 2] {
        self.shared.output_size
    }

    /// The dataset.
    pub fn dataset(&self) -> &Arc<dyn Dataset> {
        &self.shared.ds
    }

    /// The cache of [`CacheMode::Disk`], for what it holds and what it did. Loaders of one process with the same folder
    /// and sizes share it, whatever their datasets are: it counts what all of them did, and keeps the images of each until
    /// the last of them is gone.
    pub fn disk_cache(&self) -> Option<&Arc<DiskImageCache>> {
        self.shared.disk.as_deref().map(LoaderCache::cache)
    }

    /// How much of the dataset the cache of [`CacheMode::Disk`] holds, and what the rest needs.
    pub fn disk_cache_need(&self) -> Option<DiskCacheNeed> {
        self.shared.disk.as_ref().map(|disk| disk.need(&*self.shared.ds))
    }

    /// Waits until the cache of [`CacheMode::Disk`] has written the images that were loaded so far. Dropping the loader
    /// does so too.
    pub fn flush_disk_cache(&self) {
        if let Some(disk) = &self.shared.disk {
            disk.flush();
        }
    }

    fn raw_epoch_len(&self) -> usize {
        self.shared.rfs.as_ref().map_or(self.shared.ds.len(), RepeatFactorSampler::epoch_len)
    }

    /// Exact number of samples delivered per epoch (constant across all epochs).
    ///
    /// Equals `dataset().len()` when `repeat_factor_t == 0.0` (or the constant Repeat-Factor Sampling
    /// epoch size when `repeat_factor_t > 0.0`), rounded down to a multiple of `batch_size` when
    /// `drop_last` is enabled.
    pub fn epoch_len(&self) -> usize {
        let n = self.raw_epoch_len();
        if self.shared.cfg.drop_last {
            (n / self.shared.cfg.batch_size) * self.shared.cfg.batch_size
        } else {
            n
        }
    }

    /// Batches per epoch.
    pub fn batches_per_epoch(&self) -> usize {
        let (n, b) = (self.raw_epoch_len(), self.shared.cfg.batch_size);
        if self.shared.cfg.drop_last { n / b } else { n.div_ceil(b) }
    }

    /// Images that could not be read so far (each was replaced by the next readable one).
    pub fn failures(&self) -> Vec<Issue> {
        let f = self.shared.failures.lock().unwrap_or_else(|p| p.into_inner());
        f.iter()
            .map(|(&i, msg)| Issue {
                kind: IssueKind::CorruptImage,
                path: self
                    .shared
                    .ds
                    .image_path(i)
                    .map(PathBuf::from)
                    .unwrap_or_else(|| PathBuf::from(format!("#{i}"))),
                message: msg.clone(),
            })
            .collect()
    }

    /// The sample order of `epoch`.
    pub fn order(&self, epoch: u32) -> Vec<usize> {
        self.group(self.shuffled(epoch), epoch)
    }

    fn group(&self, mut order: Vec<usize>, epoch: u32) -> Vec<usize> {
        if let Some(rect) = &self.shared.rect {
            rect.group(&mut order, &self.shared.cfg, epoch);
        }
        order
    }

    /// The order before [`LoaderConfig::rect`] groups it.
    fn shuffled(&self, epoch: u32) -> Vec<usize> {
        let mut order: Vec<usize> = match &self.shared.rfs {
            Some(rfs) => rfs.sample_epoch_indices(self.shared.cfg.seed, epoch),
            None => (0..self.shared.ds.len()).collect(),
        };
        if self.shared.cfg.shuffle {
            Rng::derive(&[self.shared.cfg.seed, epoch as u64, u64::MAX]).shuffle(&mut order);
        }
        let keep = self.batches_per_epoch() * self.shared.cfg.batch_size;
        let len = order.len();
        order.truncate(keep.min(len));
        order
    }

    /// Returns a [`BatchRecycler`] that returns consumed batch image buffers to this loader's buffer pool.
    pub fn recycler(&self) -> BatchRecycler {
        BatchRecycler::new(self.shared.batch_pool.clone())
    }

    #[cfg(test)]
    fn inject_worker_panic_at(&self, pos: usize) {
        self.shared.inject_worker_panic_pos.store(pos, Ordering::Release);
    }

    /// Starts `epoch` (0-based) and returns an iterator over its batches.
    pub fn epoch(&self, epoch: u32) -> EpochIter {
        self.start(epoch, self.order(epoch), 0)
    }

    /// One contiguous slice of the same shuffled epoch, preserving global augmentation positions.
    /// The first `len % size` ranks get one extra image. No padding or repeated samples.
    pub fn epoch_shard(&self, epoch: u32, rank: usize, size: usize) -> Result<EpochIter> {
        let mut order = self.shuffled(epoch);
        if rank >= size || size > order.len() || self.shared.cfg.drop_last {
            bail_cfg!("an epoch shard needs rank < size <= images and drop_last = false");
        }
        let (base, extra) = (order.len() / size, order.len() % size);
        let offset = rank * base + rank.min(extra);
        let len = base + usize::from(rank < extra);
        order.copy_within(offset..offset + len, 0);
        order.truncate(len);
        Ok(self.start(epoch, self.group(order, epoch), offset))
    }

    fn start(&self, epoch: u32, order: Vec<usize>, offset: usize) -> EpochIter {
        let cfg = &self.shared.cfg;
        let transform = match cfg.augment {
            Some(a) => TrainTransform::train(cfg.imgsz, a, epoch, cfg.epochs),
            None => TrainTransform::val(cfg.imgsz),
        };
        let order = Arc::new(order);
        let num_batches = order.len().div_ceil(cfg.batch_size);
        let mut it = EpochIter {
            started: Instant::now(),
            images: 0,
            batches: 0,
            num_batches,
            estimated_batch_bytes: self.shared.estimated_batch_bytes,
            pool: self.shared.batch_pool.clone(),
            inner: Inner::Sync {
                shared: self.shared.clone(),
                transform,
                order: order.clone(),
                epoch,
                offset,
            },
        };
        if cfg.workers > 0 && num_batches > 0 {
            let mut worker_pool = {
                let mut slot = self.shared.worker_pool.lock().unwrap_or_else(|p| p.into_inner());
                slot.take().filter(WorkerPool::is_healthy)
            }
            .unwrap_or_else(|| WorkerPool::new(cfg.workers));
            let (rx, gate) =
                worker_pool.start_epoch(self.shared.clone(), transform, order, epoch, num_batches, offset);
            it.inner = Inner::Threads {
                shared: self.shared.clone(),
                rx: Some(rx),
                gate,
                worker_pool: Some(worker_pool),
            };
        }
        it
    }
}

pub(super) struct DoneSample {
    meta: ProducedMeta,
    slot: Slot,
}

enum Inner {
    Sync {
        shared: Arc<Shared>,
        transform: TrainTransform,
        order: Arc<Vec<usize>>,
        epoch: u32,
        offset: usize,
    },
    Threads {
        shared: Arc<Shared>,
        rx: Option<Receiver<Result<Batch>>>,
        gate: Arc<Gate>,
        worker_pool: Option<WorkerPool>,
    },
}

/// Collates out-of-order `(pos, Result<T>)` worker outputs into ordered batches using an O(1) power-of-two ring buffer.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_ring_collator<T, B>(
    num_batches: usize,
    bs: usize,
    total: usize,
    window: usize,
    sample_rx: Receiver<(usize, Result<T>)>,
    batch_tx: Sender<Result<B>>,
    advance: impl FnMut(usize),
    finish: impl FnMut(&mut Vec<T>) -> B,
) {
    run_ring_collator_with_hook(num_batches, bs, total, window, sample_rx, batch_tx, |_| {}, advance, finish);
}

/// Like [`run_ring_collator`], invoking `on_batch_ready(b)` once every sample of batch `b` has
/// arrived and before `finish` (or error cleanup) and `advance` run.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_ring_collator_with_hook<T, B>(
    num_batches: usize,
    bs: usize,
    total: usize,
    window: usize,
    sample_rx: Receiver<(usize, Result<T>)>,
    batch_tx: Sender<Result<B>>,
    mut on_batch_ready: impl FnMut(usize),
    mut advance: impl FnMut(usize),
    mut finish: impl FnMut(&mut Vec<T>) -> B,
) {
    debug_assert!(window >= 1);
    let ring_cap = window.next_power_of_two();
    debug_assert!(ring_cap.is_power_of_two() && ring_cap >= window);
    let ring_mask = ring_cap - 1;
    let mut pending: Vec<Option<Result<T>>> =
        if num_batches == 0 { Vec::new() } else { (0..ring_cap).map(|_| None).collect() };
    let mut batch_buf: Vec<T> = Vec::with_capacity(bs.min(total));
    for b in 0..num_batches {
        let (lo, hi) = (b * bs, ((b + 1) * bs).min(total));
        let need = hi - lo;
        let mut ready = (lo..hi).filter(|&p| pending[p & ring_mask].is_some()).count();
        while ready < need {
            let Ok((p, item)) = sample_rx.recv() else { return };
            debug_assert!(p >= lo && p < lo.saturating_add(window));
            let slot = &mut pending[p & ring_mask];
            debug_assert!(slot.is_none(), "duplicate item position {p}");
            *slot = Some(item);
            if p >= lo && p < hi {
                ready += 1;
            }
        }
        batch_buf.clear();
        let mut first_err = None;
        for p in lo..hi {
            match pending[p & ring_mask].take().expect("batch slot ready") {
                Ok(item) => batch_buf.push(item),
                Err(e) => {
                    first_err.get_or_insert(e);
                }
            }
        }
        on_batch_ready(b);
        let batch = match first_err {
            Some(e) => {
                batch_buf.clear();
                Err(e)
            }
            None => Ok(finish(&mut batch_buf)),
        };
        advance(hi);
        if batch_tx.send(batch).is_err() {
            return;
        }
    }
}

fn push_sample_meta(
    targets: &mut Vec<[f32; 6]>,
    target_weights: &mut Option<Vec<f32>>,
    meta: &mut Vec<ImageMeta>,
    batch_idx: usize,
    m: &ProducedMeta,
) {
    if let Some(sw) = m.weights.as_deref() {
        assert_eq!(sw.len(), m.boxes.len(), "sample weights length must match boxes length");
        if !sw.is_empty() {
            target_weights.get_or_insert_with(|| vec![1.0; targets.len()]).extend_from_slice(sw);
        }
    } else if let Some(dw) = target_weights.as_mut() {
        dw.extend(std::iter::repeat_n(1.0, m.boxes.len()));
    }
    for b in &m.boxes {
        targets.push([batch_idx as f32, b.class as f32, b.cx, b.cy, b.w, b.h]);
    }
    meta.push(ImageMeta {
        index: m.index,
        orig_size: m.orig_size,
        ratio: m.letterbox.ratio,
        pad: m.letterbox.pad,
    });
}

fn assemble_batch(
    images: Vec<f32>,
    images_u8: Vec<u8>,
    shape: [usize; 4],
    targets: Vec<[f32; 6]>,
    target_weights: Option<Vec<f32>>,
    meta: Vec<ImageMeta>,
    vfm_samples: &[Option<VfmSamples>],
) -> Batch {
    let [
        (vfm_target, vfm_mask, vfm_shape),
        (vfm_p4_target, vfm_p4_mask, vfm_p4_shape),
        (vfm_p3_target, vfm_p3_mask, vfm_p3_shape),
    ] = collate_vfm(vfm_samples);
    Batch {
        images,
        images_u8,
        shape,
        targets,
        target_weights,
        meta,
        vfm_target,
        vfm_mask,
        vfm_shape,
        vfm_p4_target,
        vfm_p4_mask,
        vfm_p4_shape,
        vfm_p3_target,
        vfm_p3_mask,
        vfm_p3_shape,
    }
}

/// Assembles a [`Batch`] from completed [`DoneSample`]s without copying pixel data.
pub(super) fn finish_batch(items: &mut Vec<DoneSample>) -> Batch {
    let n = items.len();
    let total_boxes: usize = items.iter().map(|item| item.meta.boxes.len()).sum();
    let (mut targets, mut target_weights, mut meta, mut vfm_samples) =
        (Vec::with_capacity(total_boxes), None, Vec::with_capacity(n), Vec::with_capacity(n));
    let mut last_alloc: Option<Arc<BatchAlloc>> = None;
    for (k, mut item) in items.drain(..).enumerate() {
        push_sample_meta(&mut targets, &mut target_weights, &mut meta, k, &item.meta);
        vfm_samples.push(item.meta.vfm.take());
        last_alloc = Some(item.slot.into_alloc());
    }
    let alloc = Arc::into_inner(last_alloc.expect("non-empty batch"))
        .expect("all batch slots finished before finish_batch");
    let [w_u32, h_u32] = alloc.size();
    let (w, h) = (w_u32 as usize, h_u32 as usize);
    let (images, images_u8) = alloc.into_vecs();
    debug_assert_eq!(images.len().max(images_u8.len()), n * 3 * h * w);
    assemble_batch(images, images_u8, [n, 3, h, w], targets, target_weights, meta, &vfm_samples)
}

/// Iterator over one epoch's batches. Dropping it cancels any remaining work and parks the loader's
/// persistent worker pool until the next epoch (or joins it if another pool is already parked).
pub struct EpochIter {
    started: Instant,
    images: usize,
    batches: usize,
    num_batches: usize,
    estimated_batch_bytes: usize,
    pool: Arc<BatchBufPool>,
    inner: Inner,
}

impl EpochIter {
    /// Returns a [`BatchRecycler`] that returns consumed batch image buffers to the producing loader's pool.
    pub fn recycler(&self) -> BatchRecycler {
        BatchRecycler::new(self.pool.clone())
    }

    /// Upper-bound pixel payload size in bytes for one full batch produced by this iterator (accounting
    /// for `multi_scale` maximum resolution and `u8` vs `f32` element size).
    pub fn estimated_batch_bytes(&self) -> usize {
        self.estimated_batch_bytes
    }
    /// Images per second delivered so far.
    pub fn throughput(&self) -> Throughput {
        let seconds = self.started.elapsed().as_secs_f64();
        Throughput {
            images: self.images,
            batches: self.batches,
            seconds,
            images_per_s: if seconds > 0.0 { self.images as f64 / seconds } else { 0.0 },
        }
    }

    /// Batches in this epoch.
    pub fn num_batches(&self) -> usize {
        self.num_batches
    }
}

impl Iterator for EpochIter {
    type Item = Result<Batch>;

    fn next(&mut self) -> Option<Result<Batch>> {
        if self.batches >= self.num_batches {
            return None;
        }
        let batch = match &mut self.inner {
            Inner::Sync { shared, order, .. } if matches!(shared.canvases, Some(Canvases::ByImage(_))) => {
                shared.produce_by_image(order[self.batches]).map(|item| finish_batch(&mut vec![item]))
            }
            Inner::Sync { shared, transform, order, epoch, offset } => {
                let bs = shared.cfg.batch_size;
                let (lo, hi) = (self.batches * bs, ((self.batches + 1) * bs).min(order.len()));
                let n = hi - lo;
                let size = shared.batch_wh(*epoch, self.batches, &order[lo..hi]);
                let (w, h) = (size[0] as usize, size[1] as usize);
                let plane = w * h;
                let (mut images, mut images_u8) = if shared.cfg.u8_images {
                    (Vec::new(), shared.batch_pool.take_u8(n * 3 * plane))
                } else {
                    (shared.batch_pool.take_f32(n * 3 * plane), Vec::new())
                };
                let (mut targets, mut target_weights, mut meta, mut vfm_samples, mut err) =
                    (Vec::new(), None, Vec::with_capacity(n), Vec::with_capacity(n), None);
                for (k, p) in (lo..hi).enumerate() {
                    let mut dst = if shared.cfg.u8_images {
                        PlanarDst::from_u8(&mut images_u8[k * 3 * plane..(k + 1) * 3 * plane], plane)
                    } else {
                        PlanarDst::from_f32_div255(&mut images[k * 3 * plane..(k + 1) * 3 * plane], plane)
                    };
                    match shared.produce_into(transform, size, *epoch, *offset + p, order[p], &mut dst) {
                        Ok(mut m) => {
                            push_sample_meta(&mut targets, &mut target_weights, &mut meta, k, &m);
                            vfm_samples.push(m.vfm.take());
                        }
                        Err(e) if err.is_none() => err = Some(e),
                        Err(_) => {}
                    }
                }
                match err {
                    Some(e) => {
                        shared.batch_pool.put_vecs(images, images_u8);
                        Err(e)
                    }
                    None => Ok(assemble_batch(
                        images,
                        images_u8,
                        [n, 3, h, w],
                        targets,
                        target_weights,
                        meta,
                        &vfm_samples,
                    )),
                }
            }
            Inner::Threads { rx, .. } => match rx.as_ref()?.recv() {
                Ok(b) => b,
                Err(_) => {
                    // The pipeline ended early; report it once instead of silently truncating the epoch.
                    self.batches = self.num_batches;
                    return Some(Err(DataError::Config("data loader threads stopped unexpectedly".into())));
                }
            },
        };
        self.batches += 1;
        if let Ok(b) = &batch {
            self.images += b.len();
        }
        Some(batch)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let left = self.num_batches - self.batches;
        (left, Some(left))
    }
}

impl Drop for EpochIter {
    fn drop(&mut self) {
        if let Inner::Threads { shared, rx, gate, worker_pool } = &mut self.inner {
            gate.shutdown();
            drop(rx.take()); // unblocks the collator's send
            if let Some(mut pool) = worker_pool.take() {
                pool.finish_epoch(gate);
                if pool.is_healthy() {
                    let mut slot = shared.worker_pool.lock().unwrap_or_else(|p| p.into_inner());
                    if slot.is_none() {
                        *slot = Some(pool);
                    }
                    // Otherwise drop `pool` outside the lock so any auxiliary pool shuts down cleanly.
                }
            }
        }
    }
}
