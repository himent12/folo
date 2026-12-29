//! Multi-threaded, deterministic batching data loader.
//!
//! Each epoch has a fixed sample order (a seeded shuffle of `(seed, epoch)`) and every sample position has its own
//! RNG stream `(seed, epoch, position)`. Worker threads claim positions from a shared counter, decode and augment,
//! and send results to a collator thread that restores the order and builds [`Batch`]es. The output is therefore
//! identical for any number of workers. In-flight work is bounded by a window of positions plus a bounded batch
//! channel; dropping the epoch iterator stops and joins all threads.

mod canvas;
mod config;
mod pool;
mod rfs;
#[cfg(test)]
mod tests;

use canvas::Canvases;
pub use config::{
    Batch, ImageMeta, LoaderConfig, Throughput, multi_scale_bounds, multi_scale_imgsz, multi_scale_imgsz_at,
};
pub use pool::BatchRecycler;
use rfs::RepeatFactorSampler;

use crate::augment::{FetchedSample, ProducedMeta, TrainTransform};
use crate::buffers;
use crate::dataset::{Dataset, Issue, IssueKind};
use crate::error::{DataError, Result, bail_cfg};
use crate::par;
use crate::ram_cache::{CacheMode, RamCache};
use crate::rng::Rng;
use crate::simd::PlanarDst;
use crate::vfm::{VfmContext, VfmLoc, VfmSamples, check_vfm_output_size, collate_vfm};
use crossbeam_channel::{Receiver, Sender, bounded, unbounded};
use pool::{BatchAlloc, BatchBufPool, Slot};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::JoinHandle;
use std::time::Instant;

struct Shared {
    ds: Arc<dyn Dataset>,
    cfg: LoaderConfig,
    /// Nominal output `[width, height]` in pixels (`[cfg.imgsz, cfg.imgsz]` for square loaders).
    output_size: [u32; 2],
    canvases: Option<Canvases>,
    failures: Mutex<BTreeMap<usize, String>>,
    /// With [`CacheMode::Ram`].
    ram: Option<RamCache>,
    /// Reusable batch pixel buffers shared across batches and epochs of this loader.
    batch_pool: Arc<BatchBufPool>,
    /// Pre-resolved `dataset_index -> Option<VfmLoc>` lookup table when `cfg.vfm` is `Some`.
    vfm_slots: Option<Box<[Option<VfmLoc>]>>,
    /// Precomputed Repeat-Factor Sampling schedule when `cfg.repeat_factor_t > 0.0`.
    rfs: Option<RepeatFactorSampler>,
}

/// Maximum consecutive substitutes tried for an unreadable image.
const MAX_SUBSTITUTES: usize = 64;

impl Shared {
    fn batch_wh(&self, epoch: u32, batch_idx: usize, start: usize, len: usize) -> [u32; 2] {
        if let Some(Canvases::ByIndex(sizes)) = &self.canvases {
            let batch = &sizes[start..start + len];
            if batch.iter().all(|s| *s == batch[0]) {
                return batch[0];
            }
        }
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

    /// Loads sample `i`; if it cannot be read, records the failure and deterministically tries `i + 1`, `i + 2`, ...
    fn fetch(&self, i: usize) -> Result<FetchedSample> {
        let n = self.ds.len();
        let mut last = None;
        for k in 0..MAX_SUBSTITUTES.min(n) {
            let j = (i + k) % n;
            let got = match &self.ram {
                Some(c) => c.get(j, || self.ds.get(j)).map(|entry| FetchedSample::Shared { index: j, entry }),
                None => self.ds.get(j).map(|s| FetchedSample::decoded(j, s)),
            };
            match got {
                Ok(f) => return Ok(f),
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
        let run = || {
            transform.apply_into_planar(
                size,
                index,
                self.ds.len(),
                &|i| self.fetch(i),
                &mut rng,
                dst,
                vfm_ctx.as_ref(),
            )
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
        Self::new_inner(ds, cfg, [imgsz, imgsz], None, 0.0)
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
        Self::new_inner(ds, cfg, [imgsz, imgsz], None, ignore_below)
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
        Self::new_inner(ds, cfg, [side, side], Some(Canvases::ByIndex(canvases.into_boxed_slice())), 0.0)
    }

    /// Creates a deterministic loader producing fixed rectangular `[B, 3, height, width]` batches for
    /// `size = [width, height]` (each side `>= 8`).
    ///
    /// When `width == height`, sets `cfg.imgsz = width` and uses the same path as [`Self::new`] so the square output
    /// and `multi_scale` behaviour remain identical. When `width != height`, `cfg.multi_scale` must be `0.0`, and
    /// `cfg.imgsz` is normalised to `width.max(height)`.
    pub fn new_rect(ds: Arc<dyn Dataset>, mut cfg: LoaderConfig, size: [u32; 2]) -> Result<Self> {
        cfg.imgsz = size[0].max(size[1]);
        Self::new_inner(ds, cfg, size, None, 0.0)
    }

    fn new_inner(
        ds: Arc<dyn Dataset>,
        cfg: LoaderConfig,
        output_size: [u32; 2],
        canvases: Option<Canvases>,
        rfs_ignore_below: f32,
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
        let reserve_cap = if cfg.multi_scale > 0.0 {
            cfg.batch_size.min(raw_epoch_len) * 3 * (max_w as usize) * (max_h as usize)
        } else {
            0
        };
        let ram = match cfg.cache {
            CacheMode::Ram if cfg.multi_scale > 0.0 => Some(RamCache::new_raw(&*ds, max_w)?),
            CacheMode::Ram if ow == oh => Some(RamCache::new(&*ds, cfg.imgsz)?),
            CacheMode::Ram => Some(RamCache::new_rect(&*ds, output_size)?),
            CacheMode::None => None,
        };
        Ok(DataLoader {
            shared: Arc::new(Shared {
                ds,
                cfg,
                output_size,
                canvases,
                failures: Mutex::new(BTreeMap::new()),
                ram,
                batch_pool: Arc::new(BatchBufPool::new(reserve_cap)),
                vfm_slots,
                rfs,
            }),
        })
    }

    /// The configuration.
    pub fn config(&self) -> &LoaderConfig {
        &self.shared.cfg
    }

    /// Nominal output `[width, height]` in pixels (`[cfg.imgsz, cfg.imgsz]` for square loaders).
    pub fn output_size(&self) -> [u32; 2] {
        self.shared.output_size
    }

    /// The dataset.
    pub fn dataset(&self) -> &Arc<dyn Dataset> {
        &self.shared.ds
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

    /// Starts `epoch` (0-based) and returns an iterator over its batches.
    pub fn epoch(&self, epoch: u32) -> EpochIter {
        self.start(epoch, self.order(epoch), 0)
    }

    /// One contiguous slice of the same shuffled epoch, preserving global augmentation positions.
    /// The first `len % size` ranks get one extra image. No padding or repeated samples.
    pub fn epoch_shard(&self, epoch: u32, rank: usize, size: usize) -> Result<EpochIter> {
        let mut order = self.order(epoch);
        if rank >= size || size > order.len() || self.shared.cfg.drop_last {
            bail_cfg!("an epoch shard needs rank < size <= images and drop_last = false");
        }
        let (base, extra) = (order.len() / size, order.len() % size);
        let offset = rank * base + rank.min(extra);
        let len = base + usize::from(rank < extra);
        order.copy_within(offset..offset + len, 0);
        order.truncate(len);
        Ok(self.start(epoch, order, offset))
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
            pool: self.shared.batch_pool.clone(),
            inner: Inner::Sync {
                shared: self.shared.clone(),
                transform,
                order: order.clone(),
                epoch,
                offset,
            },
        };
        if cfg.workers > 0 {
            it.inner = spawn(self.shared.clone(), transform, order, epoch, num_batches, offset);
        }
        it
    }
}

struct BatchEntry {
    alloc: Arc<OnceLock<Arc<BatchAlloc>>>,
    next_slot: usize,
    len: usize,
    size: [u32; 2],
}

impl BatchEntry {
    fn new(len: usize, size: [u32; 2]) -> Self {
        BatchEntry { alloc: Arc::new(OnceLock::new()), next_slot: 0, len, size }
    }

    fn take_slot(&mut self) -> (Arc<OnceLock<Arc<BatchAlloc>>>, usize, bool) {
        let idx = self.next_slot;
        assert!(idx < self.len, "batch slot issued past batch length");
        self.next_slot += 1;
        (self.alloc.clone(), idx, self.next_slot == self.len)
    }
}

struct Gate {
    state: Mutex<GateState>,
    cv: Condvar,
    stop: AtomicBool,
    shared: Arc<Shared>,
    offset: usize,
    epoch: u32,
}

struct GateState {
    next: usize,
    done: usize,
    current_batch: Option<BatchEntry>,
}

impl Gate {
    fn claim(&self, total: usize, window: usize) -> Option<(usize, Option<Slot>)> {
        let (pos, batch_len, batch_size_wh, cell, slot_idx) = {
            let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            loop {
                if self.stop.load(Ordering::Acquire) || st.next >= total {
                    return None;
                }
                if st.next < st.done.saturating_add(window) {
                    let pos = st.next;
                    st.next += 1;
                    // An image-dependent canvas has one sample per batch. Its worker
                    // allocates the slot after decoding, outside the gate lock.
                    if matches!(self.shared.canvases, Some(Canvases::ByImage(_))) {
                        return Some((pos, None));
                    }
                    let bs = self.shared.cfg.batch_size;
                    let b = pos / bs;
                    let lo = b * bs;
                    let batch_len = bs.min(total - lo);
                    let entry = st.current_batch.get_or_insert_with(|| {
                        BatchEntry::new(
                            batch_len,
                            self.shared.batch_wh(self.epoch, b, self.offset + lo, batch_len),
                        )
                    });
                    let batch_size_wh = entry.size;
                    let (cell, slot_idx, last) = entry.take_slot();
                    if last {
                        st.current_batch = None;
                    }
                    break (pos, batch_len, batch_size_wh, cell, slot_idx);
                }
                st = self.cv.wait(st).unwrap_or_else(|p| p.into_inner());
            }
        };
        if self.stop.load(Ordering::Acquire) {
            return None;
        }
        let alloc = cell
            .get_or_init(|| {
                Arc::new(BatchAlloc::new(
                    batch_len,
                    batch_size_wh,
                    self.shared.cfg.u8_images,
                    self.shared.batch_pool.clone(),
                ))
            })
            .clone();
        drop(cell);
        Some((pos, Some(Slot::new(alloc, slot_idx))))
    }

    fn advance(&self, done: usize) {
        self.state.lock().unwrap_or_else(|p| p.into_inner()).done = done;
        self.cv.notify_all();
    }

    fn shutdown(&self) {
        self.stop.store(true, Ordering::Release);
        self.state.lock().unwrap_or_else(|p| p.into_inner()).current_batch = None;
        self.cv.notify_all();
    }
}

struct DoneSample {
    meta: ProducedMeta,
    slot: Slot,
}

enum Inner {
    Sync { shared: Arc<Shared>, transform: TrainTransform, order: Arc<Vec<usize>>, epoch: u32, offset: usize },
    Threads { rx: Option<Receiver<Result<Batch>>>, gate: Arc<Gate>, threads: Vec<JoinHandle<()>> },
}

fn spawn(
    shared: Arc<Shared>,
    transform: TrainTransform,
    order: Arc<Vec<usize>>,
    epoch: u32,
    num_batches: usize,
    offset: usize,
) -> Inner {
    let cfg = &shared.cfg;
    let total = order.len();
    let window = cfg
        .batch_size
        .saturating_mul(cfg.prefetch_batches.saturating_add(1))
        .saturating_add(cfg.workers)
        .min(total.max(1))
        .max(1);
    let gate = Arc::new(Gate {
        state: Mutex::new(GateState { next: 0, done: 0, current_batch: None }),
        cv: Condvar::new(),
        stop: false.into(),
        shared: shared.clone(),
        offset,
        epoch,
    });
    let (sample_tx, sample_rx) = unbounded::<(usize, Result<DoneSample>)>();
    let (batch_tx, batch_rx) = bounded::<Result<Batch>>(cfg.prefetch_batches.max(1));
    let mut threads = Vec::with_capacity(cfg.workers + 1);
    for w in 0..cfg.workers {
        let (shared, order, gate, tx) = (shared.clone(), order.clone(), gate.clone(), sample_tx.clone());
        let handle = std::thread::Builder::new()
            .name(format!("folo-data-{w}"))
            .spawn(move || {
                buffers::pooled(|| {
                    par::serial(|| {
                        while let Some((pos, slot)) = gate.claim(total, window) {
                            let out = if let Some(mut slot) = slot {
                                shared
                                    .produce_into(
                                        &transform,
                                        slot.size(),
                                        epoch,
                                        offset + pos,
                                        order[pos],
                                        &mut slot.planar_dst(),
                                    )
                                    .map(|meta| DoneSample { meta, slot })
                            } else {
                                shared.produce_by_image(order[pos])
                            };
                            if tx.send((pos, out)).is_err() {
                                break;
                            }
                        }
                    })
                })
            })
            .expect("failed to spawn a data loader thread");
        threads.push(handle);
    }
    drop(sample_tx);
    let collator = {
        let (shared, gate) = (shared.clone(), gate.clone());
        std::thread::Builder::new()
            .name("folo-data-collate".into())
            .spawn(move || {
                buffers::pooled(|| {
                    run_ring_collator(
                        num_batches,
                        shared.cfg.batch_size,
                        total,
                        window,
                        sample_rx,
                        batch_tx,
                        |hi| gate.advance(hi),
                        finish_batch,
                    );
                })
            })
            .expect("failed to spawn the data loader collator")
    };
    threads.push(collator);
    Inner::Threads { rx: Some(batch_rx), gate, threads }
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
fn finish_batch(items: &mut Vec<DoneSample>) -> Batch {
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

/// Iterator over one epoch's batches. Dropping it stops the workers and joins them.
pub struct EpochIter {
    started: Instant,
    images: usize,
    batches: usize,
    num_batches: usize,
    pool: Arc<BatchBufPool>,
    inner: Inner,
}

impl EpochIter {
    /// Returns a [`BatchRecycler`] that returns consumed batch image buffers to the producing loader's pool.
    pub fn recycler(&self) -> BatchRecycler {
        BatchRecycler::new(self.pool.clone())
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
                let size = shared.batch_wh(*epoch, self.batches, *offset + lo, n);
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
        if let Inner::Threads { rx, gate, threads } = &mut self.inner {
            gate.shutdown();
            drop(rx.take()); // unblocks the collator's send
            for t in threads.drain(..) {
                let _ = t.join();
            }
        }
    }
}
