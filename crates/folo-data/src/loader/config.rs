//! Loader configuration, multi-scale resolution helpers, batch output types, and throughput stats.

use crate::augment::AugmentConfig;
use crate::ram_cache::CacheMode;
use crate::rng::Rng;
use crate::vfm::VfmStore;
use std::path::PathBuf;
use std::sync::Arc;

crate::data_structs! {
    /// Loader settings.
    @default @plain Clone, Debug, PartialEq LoaderConfig {
        pub batch_size: usize = 16 => "Images per batch.",
        pub imgsz: u32 = 640 => "Square output size; a multiple of 32 is typical.",
        pub workers: usize = std::thread::available_parallelism().map_or(4, |n| n.get().min(16)) => "Worker threads. `0` decodes on the consumer thread (useful for debugging); results do not depend on it.",
        pub shuffle: bool = true => "Shuffle the order each epoch.",
        pub drop_last: bool => "Drop the last incomplete batch.",
        pub seed: u64 => "Seed for shuffling and augmentation.",
        pub augment: Option<AugmentConfig> = Some(AugmentConfig::default()) => "Augmentation; `None` for validation (letterbox only).",
        pub epochs: u32 => "Total epochs for `decay_epochs` and `close_mosaic` (0 = unknown, no taper or closure).",
        pub prefetch_batches: usize = 3 => "Finished batches buffered ahead of the consumer.",
        pub u8_images: bool => "Deliver the pixels as `u8` ([`Batch::images_u8`], a quarter of the bytes, for uploading to a GPU that converts them) instead of `f32` in `0..1` ([`Batch::images`]).",
        pub cache: CacheMode => "Keep images between epochs ([`CacheMode::Ram`]: decoded and resized, `--cache ram`; [`CacheMode::Disk`]: the same in files, `--cache disk`). Batches are the same either way.",
        pub cache_dir: Option<PathBuf> => "The folder of [`CacheMode::Disk`], which needs it. It is created if it does not exist. Datasets, image sizes and other processes can share it, and what it holds serves later runs.",
        pub multi_scale: f32 => "Multi-scale training jitter in `[0.0, 0.5]` (default `0.0`, disabled). When `> 0.0`, each batch deterministically samples a square multiple-of-32 resolution in `[round_to_32(imgsz * (1 - multi_scale)), round_to_32(imgsz * (1 + multi_scale))]` (clamped `>= 64`).",
        pub multi_scale_interval: usize = 1 => "Number of consecutive batches to hold each sampled multi-scale resolution (default `1`, resample every batch; must be `>= 1`). Ignored when `multi_scale == 0.0`.",
        pub rect: bool => "Rectangular training batches: images of a similar shape share a batch, in a random order each epoch, and the batch is the smallest multiple-of-32 rectangle (long side `imgsz`, or the batch's `multi_scale` size) that holds them at the scale they have in a square. Images whose size is not known without decoding count as square. Default `false`.",
        pub repeat_factor_t: f32 => "Opt-in class-balanced Repeat-Factor Sampling threshold `t` in `[0.0, 1.0]` (Gupta et al. 2019; default `0.0`, disabled with zero overhead). When `> 0.0`, rare-class images are oversampled deterministically with constant [`DataLoader::epoch_len`](crate::DataLoader::epoch_len) across epochs.",
        pub vfm: Option<Arc<VfmStore>> => "Optional precomputed VFM feature bank for exact augmentation-aligned stride-32 (`P5`) feature targets. `None` (default) incurs zero overhead and leaves [`Batch::vfm_target`] / [`Batch::vfm_mask`] `None`.",
        pub vfm_p3: bool => "Also warp each donor record to the batch's stride-8 P3 grid (default `false`, requires [`Self::vfm`]).",
        pub vfm_p4: bool => "Also sample exact augmentation-aligned stride-16 (`P4`) VFM targets from the already-read `.fvfm` donor record buffer (default `false`; requires [`Self::vfm`] to be `Some`). When `false`, incurs zero overhead and leaves [`Batch::vfm_p4_target`] / [`Batch::vfm_p4_mask`] / [`Batch::vfm_p4_shape`] `None`.",
    }
}

impl LoaderConfig {
    crate::short_fns!(pub fn val(batch_size: usize, imgsz: u32) -> Self => { LoaderConfig { batch_size, imgsz, shuffle: false, augment: None, ..LoaderConfig::default() } } => "A validation loader config: no shuffle, no augmentation, keep the last batch.";);
}

crate::short_fns! {
    #[inline] fn round_to_32(v: f64) -> u32 => { let steps = (v / 32.0).round().clamp(2.0, (u32::MAX / 32) as f64) as u32; steps * 32 };
    pub fn multi_scale_bounds(imgsz: u32, multi_scale: f32) -> (u32, u32) => { if multi_scale <= 0.0 { return (imgsz, imgsz); } let (s, ms) = (imgsz as f64, multi_scale as f64); let lo = round_to_32(s * (1.0 - ms)); let hi = round_to_32(s * (1.0 + ms)).max(lo); (lo, hi) } => "Inclusive `[lo, hi]` multiple-of-32 resolution bounds (each `>= 64`) for `imgsz` and `multi_scale`.\nReturns `(imgsz, imgsz)` when `multi_scale <= 0.0`.";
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

crate::short_fns!(pub fn multi_scale_imgsz_at( imgsz: u32, multi_scale: f32, interval: usize, seed: u64, epoch: u32, batch_idx: usize, ) -> u32 => multi_scale_imgsz(imgsz, multi_scale, seed, epoch, batch_idx / interval.max(1)) => "Deterministic square multiple-of-32 resolution held constant for `interval` consecutive batches (`>= 1`).\nEqual to [`multi_scale_imgsz`] when `interval == 1`.";);

crate::data_structs! {
    /// Where an image in a batch came from and how it was letterboxed.
    @plain Clone, Copy, Debug, PartialEq ImageMeta {
        pub index: usize => "Index in the dataset of the image actually used (an unreadable image is replaced by the next readable one).",
        pub orig_size: [u32; 2] => "Original `[width, height]` as decoded (after EXIF orientation).",
        pub ratio: [f32; 2] => "Letterbox scale `[x, y]` from original to network pixels (validation only; see [`crate::Transformed`]).",
        pub pad: [f32; 2] => "Letterbox padding `[left, top]` in network pixels.",
    }
    /// A batch ready for the network.
    @plain Clone, Debug, PartialEq Batch {
        pub images: Vec<f32> => "`n * 3 * h * w` floats in `0..1`, `NCHW`, contiguous, channels `R G B`; empty with [`LoaderConfig::u8_images`].",
        pub images_u8: Vec<u8> => "With [`LoaderConfig::u8_images`]: the same pixels as `u8` (`NCHW`, `R G B`, `value / 255` is the float); empty otherwise.",
        pub shape: [usize; 4] => "`[n, 3, h, w]`.",
        pub targets: Vec<[f32; 6]> => "One row per box: `[batch_idx, class, cx, cy, w, h]`, coordinates normalised to the network input.",
        pub target_weights: Option<Vec<f32>> => "Optional per-box soft confidence scores in `(0.0, 1.0]` aligned 1:1 with [`Batch::targets`]. `None` when no sample in the batch carries soft weights (zero overhead on unweighted datasets).",
        pub meta: Vec<ImageMeta> => "Per image: dataset index, original size, letterbox ratio and pad.",
        pub vfm_target: Option<Vec<f32>> => "Optional aligned stride-32 P5 VFM target features (`[B, C_vfm, H/32, W/32]` contiguous `f32`, NCHW) when [`LoaderConfig::vfm`] is set; `None` otherwise.",
        pub vfm_mask: Option<Vec<f32>> => "Optional aligned stride-32 P5 VFM valid mask (`[B, 1, H/32, W/32]` contiguous `f32`, `1.0` valid / `0.0` pad or missing image) when [`LoaderConfig::vfm`] is set; `None` otherwise.",
        pub vfm_shape: Option<[usize; 4]> => "Shape `[B, C_vfm, H/32, W/32]` of [`Batch::vfm_target`] (and `[B, 1, H/32, W/32]` of [`Batch::vfm_mask`]), `None` when [`LoaderConfig::vfm`] is unset.",
        pub vfm_p4_target: Option<Vec<f32>> => "Optional aligned stride-16 P4 VFM target features (`[B, C_vfm, H/16, W/16]` contiguous `f32`, NCHW) when [`LoaderConfig::vfm`] and [`LoaderConfig::vfm_p4`] are set; `None` otherwise.",
        pub vfm_p4_mask: Option<Vec<f32>> => "Optional aligned stride-16 P4 VFM valid mask (`[B, 1, H/16, W/16]` contiguous `f32`, `1.0` valid / `0.0` pad or missing image) when [`LoaderConfig::vfm`] and [`LoaderConfig::vfm_p4`] are set; `None` otherwise.",
        pub vfm_p4_shape: Option<[usize; 4]> => "Shape `[B, C_vfm, H/16, W/16]` of [`Batch::vfm_p4_target`] (and `[B, 1, H/16, W/16]` of [`Batch::vfm_p4_mask`]), `None` when [`LoaderConfig::vfm_p4`] is false.",
        pub vfm_p3_target: Option<Vec<f32>> => "Optional aligned stride-8 P3 VFM target features (`[B, C_vfm, H/8, W/8]` contiguous `f32`, NCHW) when [`LoaderConfig::vfm`] and [`LoaderConfig::vfm_p3`] are set; `None` otherwise.",
        pub vfm_p3_mask: Option<Vec<f32>> => "Optional aligned stride-8 P3 VFM valid mask (`[B, 1, H/8, W/8]` contiguous `f32`, `1.0` valid / `0.0` pad or missing image) when [`LoaderConfig::vfm`] and [`LoaderConfig::vfm_p3`] are set; `None` otherwise.",
        pub vfm_p3_shape: Option<[usize; 4]> => "Shape `[B, C_vfm, H/8, W/8]` of [`Batch::vfm_p3_target`] (and `[B, 1, H/8, W/8]` of [`Batch::vfm_p3_mask`]), `None` when [`LoaderConfig::vfm_p3`] is false.",
    }
    /// Throughput of an epoch so far.
    @plain Clone, Copy, Debug, PartialEq Throughput {
        pub images: usize => "Images delivered to the consumer.",
        pub batches: usize => "Batches delivered.",
        pub seconds: f64 => "Seconds since the epoch started.",
        pub images_per_s: f64 => "`images / seconds`.",
    }
}

impl ImageMeta {
    crate::short_fns!(pub fn unmap_xyxy(&self, xyxy: [f32; 4]) -> [f32; 4] => crate::letterbox::unmap_xyxy(self.orig_size, self.ratio, self.pad, xyxy) => "Maps network-pixel corners `[x1, y1, x2, y2]` back to original pixels (clipped).";);
}

impl Batch {
    crate::short_fns! {
        pub fn len(&self) -> usize => self.shape[0] => "Number of images.";
        pub fn is_empty(&self) -> bool => self.shape[0] == 0 => "Whether the batch has no images.";
    }
}
