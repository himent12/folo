//! Box-aware augmentations driven by an explicit, seeded [`Rng`](crate::Rng).
//!
//! Every function here keeps boxes consistent with pixels: geometric ops transform boxes by their corners, clip
//! them to the output and drop the ones that became too small or too thin ([`BoxFilter`]). [`TrainTransform`]
//! chains them the way YOLO training does: mosaic → random affine and perspective → copy-paste → mixup → CutMix →
//! HSV → flips → photometric jitter (blur, grayscale, random erasing, red and blue swapped).
//!
//! - `copy_paste.rs`: box-level [`copy_paste`] / [`copy_paste_with_min_weight`] with [`box_ioa`] occlusion guard.
//! - `cutmix.rs`: [`cutmix`], a rectangle of another sample with the boxes in it.
//! - `geometry.rs`: random affine, flips, [`resize_long_side`] and the box transform ([`transform_boxes`],
//!   [`BoxFilter`]).
//! - `hsv.rs`: HSV colour jitter ([`random_hsv`], [`apply_hsv`]).
//! - `mosaic.rs`: [`mosaic4`], [`mosaic_affine`], and [`mixup`].
//! - `perspective.rs`: random perspective ([`random_projective_matrix`]) and boxes seen through it
//!   ([`projective_sample`]).
//! - `photometric.rs`: separable 3×3 [`box_blur_3x3`], luminance [`to_grayscale`], mild [`random_erasing`], and
//!   [`swap_red_blue`].
//! - `randaugment/`: [`randaugment`], random operations of one strength for classification and other tasks. It is not a
//!   step of [`TrainTransform`].
//! - `source.rs`: [`Fetched`], internal `FetchedSample`, viewport-cropped `LetterboxTile`, and `ProducedMeta`.
//! - `pipeline.rs`: [`TrainTransform`], the training transform.
//! - This file: [`AugmentConfig`], the parameters (`TrainConfig.augment` in docs/API.md).

mod copy_paste;
mod cutmix;
mod geometry;
mod hsv;
mod mosaic;
mod perspective;
mod photometric;
mod pipeline;
pub mod randaugment;
mod source;

pub use copy_paste::{MAX_IOA, box_ioa, copy_paste, copy_paste_with_min_weight};
pub use cutmix::cutmix;
pub use geometry::{
    BoxFilter, affine_sample, flip_lr, flip_ud, random_affine, random_affine_matrix, resize_long_side,
    transform_boxes,
};
pub(crate) use geometry::{
    compact_boxes_and_weights, fit_rect_dims, flip_lr_image, flip_ud_image, resize_fit_rect,
};
pub use hsv::{apply_hsv, random_hsv};
pub use mosaic::{mixup, mosaic_affine, mosaic4};
pub use perspective::{projective_sample, random_projective_matrix};
pub(crate) use photometric::grayscale_rgb_slice;
pub use photometric::{MIN_VISIBLE_AREA_RATIO, box_blur_3x3, random_erasing, swap_red_blue, to_grayscale};
pub use pipeline::{TrainTransform, Transformed};
pub use source::Fetched;
pub(crate) use source::{FetchedSample, ProducedMeta};

use serde::{Deserialize, Serialize};

fn is_zero_f32(v: &f32) -> bool {
    *v == 0.0
}

fn is_zero_u32(v: &u32) -> bool {
    *v == 0
}

/// The largest [`AugmentConfig::perspective`]: ten times what YOLO documents for 640 pixels, for images a tenth as wide.
pub const MAX_PERSPECTIVE: f32 = 0.01;

/// Augmentation parameters. The JSON shape matches `TrainConfig.augment` in `docs/API.md`; fields missing from the
/// JSON take the defaults below (the YOLO defaults).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, remote = "Self")]
pub struct AugmentConfig {
    /// Probability of building a 4-image mosaic (default 1.0).
    pub mosaic: f32,
    /// Probability of mixing in a second (augmented) sample (default 0.0).
    pub mixup: f32,
    /// Probability of replacing a random rectangle, with the boxes in it, by that of a second (augmented) sample
    /// (default 0.0; off during `close_mosaic` epochs).
    pub cutmix: f32,
    /// Probability of pasting box crops from a donor sample (default 0.0; disabled during `close_mosaic` epochs).
    pub copy_paste: f32,
    /// Minimum per-box soft confidence weight required for a donor box to be pasted by `copy_paste` (default `0.0`,
    /// allowing all boxes). Boxes from unweighted samples (`weights: None`) have implicit weight `1.0` and always
    /// qualify.
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub copy_paste_min_weight: f32,
    /// Probability of applying a separable 3×3 box blur (default 0.0).
    pub blur_prob: f32,
    /// Probability of converting the image to luminance grayscale (default 0.0).
    pub gray_prob: f32,
    /// Probability of applying mild random erasing / cutout (default 0.0).
    pub erasing_prob: f32,
    /// Probability of swapping the red and the blue channel (default 0.0).
    pub bgr_prob: f32,
    /// HSV gains `[hue, saturation, value]` (default `[0.015, 0.7, 0.4]`). Hue is a fraction of a full turn.
    pub hsv: [f32; 3],
    /// Probability of a horizontal flip (default 0.5).
    pub fliplr: f32,
    /// Probability of a vertical flip (default 0.0).
    pub flipud: f32,
    /// Random scale range `1 ± scale` (default 0.5).
    pub scale: f32,
    /// Lower affine scale bound for large-scale jitter. Set both bounds to override `1 ± scale`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scale_min: Option<f32>,
    /// Upper affine scale bound. The uniform range must satisfy `0.05 <= scale_min <= scale_max <= 4`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scale_max: Option<f32>,
    /// Random translation as a fraction of the output size, `± translate` (default 0.1).
    pub translate: f32,
    /// Random rotation range in degrees, `± degrees` (default 0.0).
    pub degrees: f32,
    /// Random shear range in degrees, `± shear` (default 0.0).
    pub shear: f32,
    /// Random perspective, `± perspective` per pixel from the centre in each axis (default 0.0, at most
    /// [`MAX_PERSPECTIVE`]). As in YOLO it is not relative to the image size: 0.0005 to 0.001 suit 640 pixels.
    pub perspective: f32,
    /// Turn mosaic (and mixup / CutMix / copy-paste) off for the last `close_mosaic` epochs (default 10), at most
    /// half of the run ([`AugmentConfig::close_mosaic_epochs`]).
    pub close_mosaic: u32,
    /// Epochs before mosaic closes over which to taper mixing probabilities and scale jitter (0 disables).
    #[serde(skip_serializing_if = "is_zero_u32")]
    pub decay_epochs: u32,
    /// Drop boxes narrower or shorter than this many output pixels (default 2.0).
    pub min_box_px: f32,
    /// Drop boxes that kept less than this fraction of their area after clipping (default 0.1).
    pub min_area_ratio: f32,
    /// Drop boxes with a larger aspect ratio than this (default 100).
    pub max_aspect: f32,
    /// The closing epochs to use instead of the capped `close_mosaic` (never serialised). The trainer sets it when
    /// it resumes a run, so the run keeps the closing epochs it started with: a checkpoint from before the cap
    /// closes mosaic for `min(close_mosaic, epochs)`.
    #[serde(skip)]
    pub close_mosaic_fixed: Option<u32>,
}

// Serde's remote derive keeps the field defaults and omissions in one place while
// allowing us to normalize a copy of the recipe before writing it.
impl Serialize for AugmentConfig {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        Self::serialize(&self.canonical_scale(), serializer)
    }
}

impl<'de> Deserialize<'de> for AugmentConfig {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Self::deserialize(deserializer)
    }
}

impl Default for AugmentConfig {
    fn default() -> Self {
        AugmentConfig {
            mosaic: 1.0,
            mixup: 0.0,
            cutmix: 0.0,
            copy_paste: 0.0,
            copy_paste_min_weight: 0.0,
            blur_prob: 0.0,
            gray_prob: 0.0,
            erasing_prob: 0.0,
            bgr_prob: 0.0,
            hsv: [0.015, 0.7, 0.4],
            fliplr: 0.5,
            flipud: 0.0,
            scale: 0.5,
            scale_min: None,
            scale_max: None,
            translate: 0.1,
            degrees: 0.0,
            shear: 0.0,
            perspective: 0.0,
            close_mosaic: 10,
            decay_epochs: 0,
            min_box_px: 2.0,
            min_area_ratio: 0.1,
            max_aspect: 100.0,
            close_mosaic_fixed: None,
        }
    }
}

impl AugmentConfig {
    /// No augmentation at all (images are only letterboxed).
    pub fn none() -> Self {
        AugmentConfig {
            mosaic: 0.0,
            mixup: 0.0,
            hsv: [0.0; 3],
            fliplr: 0.0,
            flipud: 0.0,
            scale: 0.0,
            translate: 0.0,
            degrees: 0.0,
            shear: 0.0,
            close_mosaic: 0,
            ..AugmentConfig::default()
        }
    }

    /// The epochs at the end of a run of `epochs` with mosaic off: `min(close_mosaic, floor(epochs / 2))`, so at
    /// least half of a short run keeps mosaic (docs/MODEL.md §8.6). Runs of `2 · close_mosaic` epochs or more
    /// close it for exactly `close_mosaic` epochs.
    pub fn close_mosaic_epochs(&self, epochs: u32) -> u32 {
        self.close_mosaic_fixed.unwrap_or(self.close_mosaic.min(epochs / 2)).min(epochs)
    }

    /// Whether mosaic is still on in `epoch` (0-based) of a run of `epochs` epochs
    /// ([`AugmentConfig::close_mosaic_epochs`]). With `epochs == 0` (unknown length) it is always on.
    pub fn mosaic_active(&self, epoch: u32, epochs: u32) -> bool {
        epochs == 0 || epoch.saturating_add(self.close_mosaic_epochs(epochs)) < epochs
    }

    // Interpolating rounded endpoints can differ by one ULP from scaling the radius.
    // Keep an invalid low bound visible to validation even when it matches 1 - scale.
    fn canonical_scale(mut self) -> Self {
        if self.scale_min == Some(1.0 - self.scale)
            && self.scale_max == Some(1.0 + self.scale)
            && 1.0 - self.scale >= 0.05
        {
            self.scale_min = None;
            self.scale_max = None;
        }
        self
    }

    /// Derive the transform from the original recipe each epoch, including after a resume.
    /// For close start C and window D = min(decay_epochs, C), strength is (C - epoch) / D
    /// clamped to [0, 1]. A run closed from the start has zero strength throughout.
    pub(crate) fn for_epoch(mut self, epoch: u32, epochs: u32) -> Self {
        self = self.canonical_scale();
        if self.decay_epochs == 0 || epochs == 0 {
            return self;
        }
        let close_start = epochs - self.close_mosaic_epochs(epochs);
        // With no open epochs the numerator is always zero.
        let window = self.decay_epochs.min(close_start).max(1);
        let remaining = close_start.saturating_sub(epoch);
        if remaining >= window {
            return self;
        }
        let strength = remaining as f32 / window as f32;
        self.mosaic *= strength;
        self.mixup *= strength;
        self.cutmix *= strength;
        self.copy_paste *= strength;
        self.scale *= strength;
        let taper = |bound: f32| 1.0 + (bound - 1.0) * strength;
        self.scale_min = self.scale_min.map(taper);
        self.scale_max = self.scale_max.map(taper);
        self
    }

    /// The box filter these parameters describe.
    pub fn box_filter(&self) -> BoxFilter {
        BoxFilter {
            min_px: self.min_box_px,
            min_area_ratio: self.min_area_ratio,
            max_aspect: self.max_aspect,
        }
    }

    /// Checks ranges; returns a message for the first bad value.
    pub fn validate(&self) -> Result<(), String> {
        for (name, p) in [
            ("mosaic", self.mosaic),
            ("mixup", self.mixup),
            ("cutmix", self.cutmix),
            ("copy_paste", self.copy_paste),
            ("blur_prob", self.blur_prob),
            ("gray_prob", self.gray_prob),
            ("erasing_prob", self.erasing_prob),
            ("bgr_prob", self.bgr_prob),
            ("fliplr", self.fliplr),
            ("flipud", self.flipud),
        ] {
            if !(0.0..=1.0).contains(&p) {
                return Err(format!("augment.{name} must be a probability in [0, 1], got {p}"));
            }
        }
        for (name, v) in [
            ("hsv[0]", self.hsv[0]),
            ("hsv[1]", self.hsv[1]),
            ("hsv[2]", self.hsv[2]),
            ("translate", self.translate),
            ("degrees", self.degrees),
            ("shear", self.shear),
            ("min_box_px", self.min_box_px),
            ("min_area_ratio", self.min_area_ratio),
        ] {
            if !(v.is_finite() && v >= 0.0) {
                return Err(format!("augment.{name} must be finite and >= 0, got {v}"));
            }
        }
        if !(0.0..=MAX_PERSPECTIVE).contains(&self.perspective) {
            return Err(format!(
                "augment.perspective must be in [0, {MAX_PERSPECTIVE}], got {}",
                self.perspective
            ));
        }
        if !(0.0..=1.0).contains(&self.copy_paste_min_weight) {
            return Err(format!(
                "augment.copy_paste_min_weight must be in [0, 1], got {}",
                self.copy_paste_min_weight
            ));
        }
        if !(self.scale.is_finite() && (0.0..1.0).contains(&self.scale)) {
            return Err(format!("augment.scale must be in [0, 1), got {}", self.scale));
        }
        match (self.scale_min, self.scale_max) {
            (None, None) => {}
            (Some(lo), Some(hi)) if 0.05 <= lo && lo <= hi && hi <= 4.0 => {}
            (Some(lo), Some(hi)) => {
                return Err(format!(
                    "expected 0.05 <= augment.scale_min <= augment.scale_max <= 4.0, got {lo} and {hi}"
                ));
            }
            _ => return Err("augment.scale_min and augment.scale_max must be set together".into()),
        }
        if self.max_aspect.is_nan() || self.max_aspect <= 1.0 {
            return Err(format!("augment.max_aspect must be > 1, got {}", self.max_aspect));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scale_bounds_are_a_finite_ordered_pair() {
        let cfg = |scale_min, scale_max| AugmentConfig { scale_min, scale_max, ..Default::default() };
        for (lo, hi) in [(0.05, 4.0), (0.15, 0.15), (0.2, 2.0)] {
            cfg(Some(lo), Some(hi)).validate().unwrap();
        }
        for (lo, hi) in [
            (None, Some(1.0)),
            (Some(1.0), None),
            (Some(2.0), Some(1.0)),
            (Some(0.049), Some(1.0)),
            (Some(0.5), Some(4.01)),
            (Some(f32::NAN), Some(1.0)),
            (Some(0.5), Some(f32::NAN)),
            (Some(0.5), Some(f32::INFINITY)),
        ] {
            assert!(cfg(lo, hi).validate().is_err(), "{lo:?}, {hi:?}");
        }
        let scale = 0.96;
        let invalid = AugmentConfig {
            scale,
            scale_min: Some(1.0 - scale),
            scale_max: Some(1.0 + scale),
            ..Default::default()
        };
        let restored: AugmentConfig = serde_json::from_value(serde_json::to_value(invalid).unwrap()).unwrap();
        assert!(restored.validate().is_err());
    }

    #[test]
    fn linear_decay_uses_the_saved_close_boundary() {
        let cfg = AugmentConfig {
            mixup: 0.5,
            copy_paste: 0.25,
            scale_min: Some(0.25),
            scale_max: Some(2.0),
            close_mosaic: 4,
            decay_epochs: 6,
            ..Default::default()
        };
        let restored: AugmentConfig = serde_json::from_value(serde_json::to_value(cfg).unwrap()).unwrap();
        let resumed = AugmentConfig { close_mosaic_fixed: Some(4), ..restored };
        let symmetric = AugmentConfig { scale_min: None, scale_max: None, ..cfg };
        for (epoch, numerator) in
            [6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 5, 4, 3, 2, 1, 0, 0, 0, 0].into_iter().enumerate()
        {
            let epoch = epoch as u32;
            let f = numerator as f32 / 6.0;
            let tf = TrainTransform::train(64, cfg, epoch, 20);
            assert_eq!(tf.mosaic, epoch < 16);
            let a = tf.augment.unwrap();
            assert_eq!((a.mosaic, a.mixup, a.copy_paste), (f, 0.5 * f, 0.25 * f));
            assert_eq!((a.scale_min, a.scale_max), (Some(1.0 - 0.75 * f), Some(1.0 + f)));
            assert_eq!(symmetric.for_epoch(epoch, 20).scale, 0.5 * f);
            assert_eq!(a.translate, cfg.translate);
            assert_eq!(resumed.for_epoch(epoch, 20), AugmentConfig { close_mosaic_fixed: Some(4), ..a });
        }
        assert_eq!(cfg.for_epoch(99, 0), cfg);
        assert_eq!(cfg.for_epoch(0, 1), cfg);
        // Capped close = 2, so only two epochs are available for decay.
        assert_eq!(cfg.for_epoch(0, 4), cfg);
        assert_eq!(cfg.for_epoch(1, 4).mosaic, 0.5);
        assert_eq!(cfg.for_epoch(2, 4).mosaic, 0.0);
        assert_eq!(resumed.for_epoch(0, 4).mosaic, 0.0);
        let no_close = AugmentConfig { close_mosaic: 0, ..cfg };
        assert_eq!(no_close.for_epoch(19, 20).mosaic, 1.0 / 6.0);
    }

    #[test]
    fn api_json_shape() {
        let json = r#"{ "mosaic": 1.0, "mixup": 0.0, "hsv": [0.015, 0.7, 0.4], "fliplr": 0.5, "scale": 0.5,
                        "translate": 0.1, "close_mosaic": 10 }"#;
        let cfg: AugmentConfig = serde_json::from_str(json).unwrap();
        assert_eq!(cfg, AugmentConfig::default());
        assert!(cfg.validate().is_ok());
        assert!(cfg.mosaic_active(89, 100) && !cfg.mosaic_active(90, 100) && cfg.mosaic_active(1000, 0));
        assert_eq!((cfg.close_mosaic_epochs(30), cfg.close_mosaic_epochs(20)), (10, 10));
        assert_eq!(
            (cfg.close_mosaic_epochs(12), cfg.close_mosaic_epochs(8), cfg.close_mosaic_epochs(1)),
            (6, 4, 0)
        );
        assert!(cfg.mosaic_active(3, 8) && !cfg.mosaic_active(4, 8));
        assert!(!AugmentConfig { close_mosaic_fixed: Some(8), ..cfg }.mosaic_active(0, 8));
        assert_eq!(AugmentConfig { close_mosaic_fixed: Some(99), ..cfg }.close_mosaic_epochs(8), 8);
        assert!(AugmentConfig { mosaic: 2.0, ..cfg }.validate().is_err());
        for bad in [
            AugmentConfig { copy_paste: -0.1, ..cfg },
            AugmentConfig { copy_paste: 1.1, ..cfg },
            AugmentConfig { copy_paste_min_weight: -0.01, ..cfg },
            AugmentConfig { copy_paste_min_weight: 1.01, ..cfg },
            AugmentConfig { copy_paste_min_weight: f32::NAN, ..cfg },
            AugmentConfig { copy_paste_min_weight: f32::INFINITY, ..cfg },
            AugmentConfig { blur_prob: f32::NAN, ..cfg },
            AugmentConfig { gray_prob: 1.5, ..cfg },
            AugmentConfig { erasing_prob: -0.01, ..cfg },
        ] {
            assert!(bad.validate().is_err(), "{bad:?}");
        }
        assert!(
            AugmentConfig {
                copy_paste: 0.5,
                copy_paste_min_weight: 0.7,
                blur_prob: 0.2,
                gray_prob: 0.1,
                erasing_prob: 0.3,
                ..cfg
            }
            .validate()
            .is_ok()
        );
        assert!(AugmentConfig { copy_paste_min_weight: 1.0, ..cfg }.validate().is_ok());
        assert!(!serde_json::to_string(&cfg).unwrap().contains("copy_paste_min_weight"));
        let weighted = AugmentConfig { copy_paste_min_weight: 0.7, ..cfg };
        let roundtrip: AugmentConfig =
            serde_json::from_str(&serde_json::to_string(&weighted).unwrap()).unwrap();
        assert_eq!(roundtrip, weighted);
    }
}
