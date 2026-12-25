//! Loader configuration, multi-scale resolution helpers, batch output types, and throughput stats.

use crate::augment::AugmentConfig;
use crate::ram_cache::CacheMode;
use crate::rng::Rng;
use crate::vfm::VfmStore;
use std::sync::Arc;

/// Loader settings.
#[derive(Clone, Debug, PartialEq)]
pub struct LoaderConfig {
    /// Images per batch.
    pub batch_size: usize,
    /// Square output size; a multiple of 32 is typical.
    pub imgsz: u32,
    /// Worker threads. `0` decodes on the consumer thread (useful for debugging); results do not depend on it.
    pub workers: usize,
    /// Shuffle the order each epoch.
    pub shuffle: bool,
    /// Drop the last incomplete batch.
    pub drop_last: bool,
    /// Seed for shuffling and augmentation.
    pub seed: u64,
    /// Augmentation; `None` for validation (letterbox only).
    pub augment: Option<AugmentConfig>,
    /// Total epochs of the run, used for `close_mosaic` (0 = unknown, mosaic always on).
    pub epochs: u32,
    /// Finished batches buffered ahead of the consumer.
    pub prefetch_batches: usize,
    /// Deliver the pixels as `u8` ([`Batch::images_u8`], a quarter of the bytes, for uploading to a GPU that
    /// converts them) instead of `f32` in `0..1` ([`Batch::images`]).
    pub u8_images: bool,
    /// Keep images between epochs ([`CacheMode::Ram`]: decoded and resized, `--cache ram`). Batches are the same
    /// either way.
    pub cache: CacheMode,
    /// Multi-scale training jitter in `[0.0, 0.5]` (default `0.0`, disabled). When `> 0.0`, each batch
    /// deterministically samples a square multiple-of-32 resolution in
    /// `[round_to_32(imgsz * (1 - multi_scale)), round_to_32(imgsz * (1 + multi_scale))]` (clamped `>= 64`).
    pub multi_scale: f32,
    /// Number of consecutive batches to hold each sampled multi-scale resolution (default `1`, resample
    /// every batch; must be `>= 1`). Ignored when `multi_scale == 0.0`.
    pub multi_scale_interval: usize,
    /// Opt-in class-balanced Repeat-Factor Sampling threshold `t` in `[0.0, 1.0]` (Gupta et al. 2019;
    /// default `0.0`, disabled with zero overhead). When `> 0.0`, rare-class images are oversampled
    /// deterministically with constant [`DataLoader::epoch_len`](crate::DataLoader::epoch_len) across epochs.
    pub repeat_factor_t: f32,
    /// Optional precomputed VFM feature bank for exact augmentation-aligned stride-32 (`P5`) feature targets.
    /// `None` (default) incurs zero overhead and leaves [`Batch::vfm_target`] / [`Batch::vfm_mask`] `None`.
    pub vfm: Option<Arc<VfmStore>>,
    /// Also sample exact augmentation-aligned stride-16 (`P4`) VFM targets from the already-read `.fvfm`
    /// donor record buffer (default `false`; requires [`Self::vfm`] to be `Some`). When `false`, incurs
    /// zero overhead and leaves [`Batch::vfm_p4_target`] / [`Batch::vfm_p4_mask`] / [`Batch::vfm_p4_shape`] `None`.
    pub vfm_p4: bool,
}

impl Default for LoaderConfig {
    fn default() -> Self {
        LoaderConfig {
            batch_size: 16,
            imgsz: 640,
            workers: std::thread::available_parallelism().map_or(4, |n| n.get().min(16)),
            shuffle: true,
            drop_last: false,
            seed: 0,
            augment: Some(AugmentConfig::default()),
            epochs: 0,
            prefetch_batches: 2,
            u8_images: false,
            cache: CacheMode::None,
            multi_scale: 0.0,
            multi_scale_interval: 1,
            repeat_factor_t: 0.0,
            vfm: None,
            vfm_p4: false,
        }
    }
}

impl LoaderConfig {
    /// A validation loader config: no shuffle, no augmentation, keep the last batch.
    pub fn val(batch_size: usize, imgsz: u32) -> Self {
        LoaderConfig { batch_size, imgsz, shuffle: false, augment: None, ..LoaderConfig::default() }
    }
}

#[inline]
fn round_to_32(v: f64) -> u32 {
    let steps = (v / 32.0).round().clamp(2.0, (u32::MAX / 32) as f64) as u32;
    steps * 32
}

/// Inclusive `[lo, hi]` multiple-of-32 resolution bounds (each `>= 64`) for `imgsz` and `multi_scale`.
/// Returns `(imgsz, imgsz)` when `multi_scale <= 0.0`.
pub fn multi_scale_bounds(imgsz: u32, multi_scale: f32) -> (u32, u32) {
    if multi_scale <= 0.0 {
        return (imgsz, imgsz);
    }
    let (s, ms) = (imgsz as f64, multi_scale as f64);
    let lo = round_to_32(s * (1.0 - ms));
    let hi = round_to_32(s * (1.0 + ms)).max(lo);
    (lo, hi)
}

/// Deterministic square multiple-of-32 resolution sampled for `(seed, epoch, batch_idx)` when `multi_scale > 0.0`.
/// Returns `imgsz` unchanged when `multi_scale <= 0.0`.
pub fn multi_scale_imgsz(imgsz: u32, multi_scale: f32, seed: u64, epoch: u32, batch_idx: usize) -> u32 {
    if multi_scale <= 0.0 {
        return imgsz;
    }
    let (lo, hi) = multi_scale_bounds(imgsz, multi_scale);
    if lo == hi {
        return lo;
    }
    const MULTI_SCALE_TAG: u64 = 0x4D53_4341_4C45_0001;
    let steps = ((hi - lo) / 32) as usize + 1;
    let mut rng = Rng::derive(&[seed, epoch as u64, batch_idx as u64, MULTI_SCALE_TAG]);
    lo + (rng.below(steps) as u32) * 32
}

/// Deterministic square multiple-of-32 resolution held constant for `interval` consecutive batches (`>= 1`).
/// Equal to [`multi_scale_imgsz`] when `interval == 1`.
pub fn multi_scale_imgsz_at(
    imgsz: u32,
    multi_scale: f32,
    interval: usize,
    seed: u64,
    epoch: u32,
    batch_idx: usize,
) -> u32 {
    multi_scale_imgsz(imgsz, multi_scale, seed, epoch, batch_idx / interval.max(1))
}

/// Where an image in a batch came from and how it was letterboxed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImageMeta {
    /// Index in the dataset of the image actually used (an unreadable image is replaced by the next readable one).
    pub index: usize,
    /// Original `[width, height]` as decoded (after EXIF orientation).
    pub orig_size: [u32; 2],
    /// Letterbox scale `[x, y]` from original to network pixels (validation only; see [`crate::Transformed`]).
    pub ratio: [f32; 2],
    /// Letterbox padding `[left, top]` in network pixels.
    pub pad: [f32; 2],
}

impl ImageMeta {
    /// Maps network-pixel corners `[x1, y1, x2, y2]` back to original pixels (clipped).
    pub fn unmap_xyxy(&self, [x1, y1, x2, y2]: [f32; 4]) -> [f32; 4] {
        let ([rx, ry], [px, py]) = (self.ratio, self.pad);
        let (w, h) = (self.orig_size[0] as f32, self.orig_size[1] as f32);
        [
            ((x1 - px) / rx).clamp(0.0, w),
            ((y1 - py) / ry).clamp(0.0, h),
            ((x2 - px) / rx).clamp(0.0, w),
            ((y2 - py) / ry).clamp(0.0, h),
        ]
    }
}

/// A batch ready for the network.
#[derive(Clone, Debug, PartialEq)]
pub struct Batch {
    /// `n * 3 * h * w` floats in `0..1`, `NCHW`, contiguous, channels `R G B`; empty with
    /// [`LoaderConfig::u8_images`].
    pub images: Vec<f32>,
    /// With [`LoaderConfig::u8_images`]: the same pixels as `u8` (`NCHW`, `R G B`, `value / 255` is the float);
    /// empty otherwise.
    pub images_u8: Vec<u8>,
    /// `[n, 3, h, w]`.
    pub shape: [usize; 4],
    /// One row per box: `[batch_idx, class, cx, cy, w, h]`, coordinates normalised to the network input.
    pub targets: Vec<[f32; 6]>,
    /// Optional per-box soft confidence scores in `(0.0, 1.0]` aligned 1:1 with [`Batch::targets`].
    /// `None` when no sample in the batch carries soft weights (zero overhead on unweighted datasets).
    pub target_weights: Option<Vec<f32>>,
    /// Per image: dataset index, original size, letterbox ratio and pad.
    pub meta: Vec<ImageMeta>,
    /// Optional aligned stride-32 P5 VFM target features (`[B, C_vfm, H/32, W/32]` contiguous `f32`, NCHW)
    /// when [`LoaderConfig::vfm`] is set; `None` otherwise.
    pub vfm_target: Option<Vec<f32>>,
    /// Optional aligned stride-32 P5 VFM valid mask (`[B, 1, H/32, W/32]` contiguous `f32`, `1.0` valid / `0.0` pad
    /// or missing image) when [`LoaderConfig::vfm`] is set; `None` otherwise.
    pub vfm_mask: Option<Vec<f32>>,
    /// Shape `[B, C_vfm, H/32, W/32]` of [`Batch::vfm_target`] (and `[B, 1, H/32, W/32]` of [`Batch::vfm_mask`]),
    /// `None` when [`LoaderConfig::vfm`] is unset.
    pub vfm_shape: Option<[usize; 4]>,
    /// Optional aligned stride-16 P4 VFM target features (`[B, C_vfm, H/16, W/16]` contiguous `f32`, NCHW)
    /// when [`LoaderConfig::vfm`] and [`LoaderConfig::vfm_p4`] are set; `None` otherwise.
    pub vfm_p4_target: Option<Vec<f32>>,
    /// Optional aligned stride-16 P4 VFM valid mask (`[B, 1, H/16, W/16]` contiguous `f32`, `1.0` valid / `0.0` pad
    /// or missing image) when [`LoaderConfig::vfm`] and [`LoaderConfig::vfm_p4`] are set; `None` otherwise.
    pub vfm_p4_mask: Option<Vec<f32>>,
    /// Shape `[B, C_vfm, H/16, W/16]` of [`Batch::vfm_p4_target`] (and `[B, 1, H/16, W/16]` of [`Batch::vfm_p4_mask`]),
    /// `None` when [`LoaderConfig::vfm_p4`] is false.
    pub vfm_p4_shape: Option<[usize; 4]>,
}

impl Batch {
    /// Number of images.
    pub fn len(&self) -> usize {
        self.shape[0]
    }

    /// Whether the batch has no images.
    pub fn is_empty(&self) -> bool {
        self.shape[0] == 0
    }
}

/// Throughput of an epoch so far.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Throughput {
    /// Images delivered to the consumer.
    pub images: usize,
    /// Batches delivered.
    pub batches: usize,
    /// Seconds since the epoch started.
    pub seconds: f64,
    /// `images / seconds`.
    pub images_per_s: f64,
}
