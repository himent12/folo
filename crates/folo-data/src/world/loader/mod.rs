//! Deterministic multi-threaded sequence loader ([`SequenceLoader`]) for world-model training and evaluation.
//!
//! Guarantees:
//! - Never crosses episode boundaries.
//! - Output is **bit-identical across all worker counts** (`workers = 0, 1, 2, 4, 8, ...`) using `(seed, epoch, pos)`
//!   RNG derivation and an O(1) power-of-two ring-buffer collator.
//! - Zero-copy fast path when uncompressed `RawRgb24` frames match `cfg.size`, converting directly to planar via
//!   `crate::simd::planar` and `crate::simd::hsv`.
//! - Dropping [`SequenceEpochIter`] cleanly stops and joins all worker and collator threads.

mod collate;
mod index;
mod window;

use crate::error::{DataError, Result};
use crate::ram_cache::CacheMode;
use crate::world::augment::{ResizeMode, SequenceAugmentConfig};
use crate::world::boxes::FrameBox;
use crate::world::dataset::WorldDataset;
use crate::world::ram_cache::WorldRamCache;
use crate::world::types::WindowMeta;
use collate::{SeqInner, collate_batch, spawn_seq};
use index::{EpisodeWindowRange, WindowSpec, build_window_index, epoch_specs, validate_config};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::sync::Arc;

/// How context frames before frame `0` of an episode are handled.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StartPadding {
    /// Repeat frame `0` for padded prefix slots (mask `0`, pixels from frame `0`).
    #[default]
    RepeatFirst,
    /// Zero-fill padded prefix slots (`0u8` or `0.0f32`, mask `0`).
    Zero,
    /// Emit only unpadded windows where every context and rollout frame exists in the episode.
    None,
}

/// How windows are sampled from episodes each epoch.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WindowSampling {
    /// Enumerate every valid window across all episodes.
    #[default]
    AllWindows,
    /// Sample one uniformly chosen valid window per valid episode each epoch (equal weight per episode).
    UniformEpisodes,
}

/// Float normalisation applied when `u8_frames` is `false`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FrameNormalize {
    /// Scale `u8` pixels to `[0.0, 1.0]` (`v as f32 / 255.0`).
    #[default]
    ZeroToOne,
    /// Scale `u8` pixels to `[-1.0, 1.0]` (`v as f32 * (2.0 / 255.0) - 1.0`).
    NegOneToOne,
}

/// Configuration for [`SequenceLoader`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SequenceLoaderConfig {
    /// Sequences per batch (`B >= 1`).
    pub batch_size: usize,
    /// Number of context frames (`C >= 1`).
    pub context_len: usize,
    /// Number of future rollout frames (`K >= 1`; total frames `T = C + K`).
    pub rollout_len: usize,
    /// Temporal stride between consecutive frames in a window (`>= 1`).
    pub frame_stride: usize,
    /// Output `[width, height]` in pixels.
    pub size: [u32; 2],
    /// How source frames are fitted to `size`.
    pub resize_mode: ResizeMode,
    /// Start-of-episode context padding policy.
    pub start_padding: StartPadding,
    /// Window sampling policy across episodes.
    pub sampling: WindowSampling,
    /// Optional temporally consistent per-window augmentation.
    pub augment: Option<SequenceAugmentConfig>,
    /// Deliver pixels as `u8` ([`SequenceBatch::frames_u8`]) instead of `f32` ([`SequenceBatch::frames`]).
    pub u8_frames: bool,
    /// Float normalisation when `u8_frames` is `false`.
    pub normalize: FrameNormalize,
    /// Worker threads (`0` runs inline on the consumer thread; output is identical for all worker counts).
    pub workers: usize,
    /// Shuffle window order each epoch.
    pub shuffle: bool,
    /// Drop the final incomplete batch if fewer than `batch_size` windows remain.
    pub drop_last: bool,
    /// Master deterministic seed.
    pub seed: u64,
    /// Maximum finished batches buffered ahead of the consumer.
    pub prefetch_batches: usize,
    /// Repeat factor (`>= 1`, default `1`) applied to windows whose target step terminates
    /// (`DoneFlag::Terminated`, `done == 1`) under [`WindowSampling::AllWindows`].
    pub terminal_oversample: usize,
    /// Maximum repeat factor (`1..=16`, default `1` = disabled) applied to windows containing
    /// minority-class entity boxes under [`WindowSampling::AllWindows`] on [`crate::Split::Train`]
    /// splits when `load_boxes` is `true` and box sidecars are present (always `1` on validation
    /// and test splits).
    pub rare_class_oversample: usize,
    /// Opt-in loading of additive per-frame entity bounding boxes (`<split>_boxes.json`) into
    /// [`SequenceBatch::frame_boxes`]. Default `false`.
    pub load_boxes: bool,
    /// RAM caching mode ([`CacheMode::Ram`] caches resized episodes under the shared 80% budget).
    #[serde(skip)]
    pub cache: CacheMode,
}

impl Default for SequenceLoaderConfig {
    fn default() -> Self {
        SequenceLoaderConfig {
            batch_size: 8,
            context_len: 4,
            rollout_len: 4,
            frame_stride: 1,
            size: [128, 128],
            resize_mode: ResizeMode::Stretch,
            start_padding: StartPadding::RepeatFirst,
            sampling: WindowSampling::AllWindows,
            augment: None,
            u8_frames: false,
            normalize: FrameNormalize::ZeroToOne,
            workers: if cfg!(target_arch = "wasm32") {
                0
            } else {
                std::thread::available_parallelism().map_or(4, |n| n.get().min(8))
            },
            shuffle: true,
            drop_last: false,
            seed: 0,
            prefetch_batches: 2,
            terminal_oversample: 1,
            rare_class_oversample: 1,
            load_boxes: false,
            cache: CacheMode::None,
        }
    }
}

/// One collated batch of temporal sequence windows.
#[derive(Clone, Debug, PartialEq)]
pub struct SequenceBatch {
    /// Contiguous `[B, T, 3, H, W]` float frames (empty when `u8_frames` is `true`).
    pub frames: Vec<f32>,
    /// Contiguous `[B, T, 3, H, W]` byte frames (empty when `u8_frames` is `false`).
    pub frames_u8: Vec<u8>,
    /// `[B, T, 3, H, W]`.
    pub shape: [usize; 5],
    /// Contiguous `[B, T - 1]` discrete actions (empty for continuous action spaces).
    pub actions_discrete: Vec<u32>,
    /// Contiguous `[B, T - 1, A]` continuous actions (empty for discrete action spaces).
    pub actions_continuous: Vec<f32>,
    /// Continuous action dimension `A` (`0` for discrete action spaces).
    pub action_dim: usize,
    /// Contiguous `[B, T - 1]` scalar rewards (`0.0` when absent or padded).
    pub rewards: Vec<f32>,
    /// Contiguous `[B, T - 1]` done flags (`0=running, 1=terminated, 2=truncated`; `0` when absent or padded).
    pub dones: Vec<u8>,
    /// Contiguous `[B, T]` mask (`1` = real frame, `0` = start-padded).
    pub frame_mask: Vec<u8>,
    /// Contiguous `[B, T - 1]` mask (`1` = valid transition, `0` = padded transition).
    pub step_mask: Vec<u8>,
    /// Per-window metadata (`len == B`).
    pub meta: Vec<WindowMeta>,
    /// Optional per-frame entity bounding boxes indexed `[batch][slot]`, populated when
    /// [`SequenceLoaderConfig::load_boxes`] is `true` and box sidecars exist.
    pub frame_boxes: Option<Vec<Vec<Vec<FrameBox>>>>,
}

impl SequenceBatch {
    /// Number of sequences `B` in this batch.
    pub fn len(&self) -> usize {
        self.shape[0]
    }

    /// True if this batch has zero sequences.
    pub fn is_empty(&self) -> bool {
        self.shape[0] == 0
    }
}

struct Shared {
    ds: Arc<dyn WorldDataset>,
    cfg: SequenceLoaderConfig,
    ram: Option<WorldRamCache>,
    episode_boxes: Option<Vec<Vec<Vec<FrameBox>>>>,
    box_classes: Option<Vec<String>>,
    all_windows: Vec<WindowSpec>,
    ep_ranges: Vec<EpisodeWindowRange>,
    continuous: bool,
    action_dim: usize,
}

impl Shared {
    fn total_t(&self) -> usize {
        self.cfg.context_len + self.cfg.rollout_len
    }
}

/// Deterministic multi-threaded temporal sequence loader.
pub struct SequenceLoader {
    shared: Arc<Shared>,
}

impl SequenceLoader {
    /// Creates a new [`SequenceLoader`], validating settings, pre-indexing valid windows, and reserving RAM cache
    /// when `cfg.cache == CacheMode::Ram`.
    pub fn new(ds: Arc<dyn WorldDataset>, cfg: SequenceLoaderConfig) -> Result<Self> {
        let layout = validate_config(ds.as_ref(), &cfg)?;
        let (episode_boxes, box_classes) = if cfg.load_boxes {
            if let Some(sidecar) = ds.load_boxes()? {
                sidecar.validate()?;
                let mut by_ep = Vec::with_capacity(ds.len());
                let mut seen_ids = HashSet::with_capacity(ds.len());
                for ep in 0..ds.len() {
                    let ep_id = ds.episode_id(ep);
                    if !seen_ids.insert(ep_id) {
                        return Err(DataError::Format(format!(
                            "world dataset contains duplicate episode id {ep_id:?}"
                        )));
                    }
                    let ep_len = ds.episode_len(ep);
                    let frames = sidecar.episodes.get(ep_id).ok_or_else(|| {
                        DataError::Format(format!("world box sidecar is missing episode {ep_id:?}"))
                    })?;
                    if frames.len() != ep_len {
                        return Err(DataError::Format(format!(
                            "world box sidecar for episode {ep_id:?} has {} frames, expected {ep_len}",
                            frames.len()
                        )));
                    }
                    by_ep.push(frames.clone());
                }
                (Some(by_ep), Some(sidecar.classes))
            } else {
                (None, None)
            }
        } else {
            (None, None)
        };
        let num_box_classes = box_classes.as_deref().map_or(0, <[String]>::len);
        let idx = build_window_index(ds.as_ref(), &cfg, layout, episode_boxes.as_deref(), num_box_classes)?;
        let ram = match cfg.cache {
            CacheMode::Ram => Some(WorldRamCache::new(ds.clone(), cfg.size, cfg.resize_mode)?),
            CacheMode::None => None,
        };
        Ok(SequenceLoader {
            shared: Arc::new(Shared {
                ds,
                cfg,
                ram,
                episode_boxes,
                box_classes,
                all_windows: idx.all_windows,
                ep_ranges: idx.ep_ranges,
                continuous: idx.continuous,
                action_dim: idx.action_dim,
            }),
        })
    }

    /// Semantic class names loaded from the dataset's box sidecar when `cfg.load_boxes == true` and present.
    pub fn box_classes(&self) -> Option<&[String]> {
        self.shared.box_classes.as_deref()
    }

    /// Loader configuration.
    pub fn config(&self) -> &SequenceLoaderConfig {
        &self.shared.cfg
    }

    /// Underlying dataset.
    pub fn dataset(&self) -> &Arc<dyn WorldDataset> {
        &self.shared.ds
    }

    /// Total windows sampled in one epoch (before `drop_last`).
    pub fn windows_per_epoch(&self) -> usize {
        match self.shared.cfg.sampling {
            WindowSampling::AllWindows => self.shared.all_windows.len(),
            WindowSampling::UniformEpisodes => self.shared.ep_ranges.len(),
        }
    }

    /// Number of batches yielded per epoch.
    pub fn batches_per_epoch(&self) -> usize {
        let (n, b) = (self.windows_per_epoch(), self.shared.cfg.batch_size);
        if self.shared.cfg.drop_last { n / b } else { n.div_ceil(b) }
    }

    /// Starts `epoch` (0-based) and returns a deterministic iterator over [`SequenceBatch`]es.
    ///
    /// On `wasm32-unknown-unknown`, where threads are unavailable, this always executes inline
    /// regardless of `cfg.workers` (browser callers should supply datasets through the in-memory APIs).
    pub fn epoch(&self, epoch: u32) -> SequenceEpochIter {
        let keep = self.batches_per_epoch() * self.shared.cfg.batch_size;
        let specs = Arc::new(epoch_specs(
            &self.shared.cfg,
            &self.shared.all_windows,
            &self.shared.ep_ranges,
            epoch,
            keep,
        ));
        let num_batches = specs.len().div_ceil(self.shared.cfg.batch_size);
        if cfg!(target_arch = "wasm32") || self.shared.cfg.workers == 0 || num_batches == 0 {
            SequenceEpochIter {
                inner: SeqInner::Sync {
                    shared: self.shared.clone(),
                    specs,
                    epoch,
                    next_batch: 0,
                    num_batches,
                },
            }
        } else {
            SequenceEpochIter { inner: spawn_seq(self.shared.clone(), specs, epoch, num_batches) }
        }
    }
}

/// Iterator over one epoch of [`SequenceBatch`]es. Dropping it cleanly stops and joins all worker threads.
pub struct SequenceEpochIter {
    inner: SeqInner,
}

impl Iterator for SequenceEpochIter {
    type Item = Result<SequenceBatch>;

    fn next(&mut self) -> Option<Self::Item> {
        match &mut self.inner {
            SeqInner::Sync { shared, specs, epoch, next_batch, num_batches } => {
                if *next_batch >= *num_batches {
                    return None;
                }
                let bs = shared.cfg.batch_size;
                let lo = *next_batch * bs;
                let hi = (lo + bs).min(specs.len());
                *next_batch += 1;
                let mut items = Vec::with_capacity(hi - lo);
                for pos in lo..hi {
                    match shared.build_window(specs[pos], *epoch, pos) {
                        Ok(w) => items.push(w),
                        Err(e) => return Some(Err(e)),
                    }
                }
                Some(Ok(collate_batch(shared, &mut items)))
            }
            SeqInner::Threads { rx, .. } => rx.as_ref()?.recv().ok(),
        }
    }
}

impl Drop for SequenceEpochIter {
    fn drop(&mut self) {
        if let SeqInner::Threads { rx, gate, threads } = &mut self.inner {
            gate.shutdown();
            drop(rx.take());
            for h in threads.drain(..) {
                let _ = h.join();
            }
        }
    }
}
