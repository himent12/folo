//! RandAugment (Cubuk et al. 2019): a few operations picked at random, all with one strength.
//!
//! [`RandAugment::apply`] draws `num_ops` operations from the list, each with equal probability and a random direction,
//! and applies them one after the other with the strength `magnitude` (0 to 30). The strengths are torchvision's
//! `RandAugment`, so its settings carry over. Two things differ: [`Cutout`](RandAugmentOp::Cutout) is in the list (leave
//! it out of [`RandAugmentConfig::ops`] for torchvision's 14 operations), and rotated or sheared pixels are
//! interpolated, where torchvision takes the nearest one by default. The operations that change colours give the bytes
//! that Pillow gives.
//!
//! [`RandAugment::apply_sample`] does the same to an image with boxes and keeps the boxes on their objects.
//!
//! ```
//! use folo_data::augment::randaugment::{RandAugment, RandAugmentConfig};
//! use folo_data::{Image, Rng};
//!
//! # fn main() -> folo_data::Result<()> {
//! let augment = RandAugment::new(RandAugmentConfig { num_ops: 2, magnitude: 9, ..Default::default() })?;
//! let mut image = Image::new(224, 224, [90, 120, 60]);
//! augment.apply(&mut image, &mut Rng::derive(&[7, 0, 42])); // seed, epoch, index of the image
//! # Ok(())
//! # }
//! ```

mod ops;

use super::geometry::{compact_boxes_and_weights, transform_boxes_in_place};
use super::{BoxFilter, MIN_VISIBLE_AREA_RATIO};
use crate::error::{Result, bail_cfg};
use crate::image::{Image, Sample};
use crate::letterbox::PAD_VALUE;
use crate::rng::Rng;
use crate::warp::{Affine, warp_affine};

/// The largest [`RandAugmentConfig::magnitude`].
pub const MAX_MAGNITUDE: u32 = 30;
/// The largest [`RandAugmentConfig::num_ops`].
pub const MAX_NUM_OPS: u32 = 16;

crate::data_enums! {
    /// An operation of [`RandAugment`]. `m` is the magnitude divided by [`MAX_MAGNITUDE`], so from 0 to 1. At 0, every
    /// operation but `AutoContrast` and `Equalize`, which have no strength, leaves the image as it is.
    #[serde(rename_all = "snake_case")]
    [Hash] RandAugmentOp {
        Identity => "Leaves the image as it is.",
        AutoContrast => "Stretches each channel so that its darkest value becomes 0 and its brightest 255.",
        Equalize => "Spreads the values of each channel evenly (histogram equalisation).",
        Rotate => "Turns the image about its centre by `30 m` degrees, counter-clockwise or clockwise.",
        Solarize => "Inverts the values from `255 (1 - m)` up.",
        Color => "Changes the saturation by a factor of `1 ± 0.9 m`.",
        Posterize => "Keeps the upper `8 - round(4 m)` bits of each value.",
        Contrast => "Changes the contrast around the mean brightness by a factor of `1 ± 0.9 m`.",
        Brightness => "Changes the brightness by a factor of `1 ± 0.9 m`.",
        Sharpness => "Blurs or sharpens: the distance from a smoothed copy changes by a factor of `1 ± 0.9 m`.",
        ShearX => "Shifts each row by `± 0.3 m` times its distance from the top.",
        ShearY => "Shifts each column by `± 0.3 m` times its distance from the left.",
        TranslateX => "Moves the image left or right by `150/331 m` of its width, in whole pixels.",
        TranslateY => "Moves the image up or down by `150/331 m` of its height, in whole pixels.",
        Cutout => "Fills a square at a random place, `0.2 m` times the shorter side wide, less what is outside the image.",
    }
}

impl RandAugmentOp {
    /// Every operation.
    pub const ALL: [RandAugmentOp; 15] = [
        Self::Identity,
        Self::AutoContrast,
        Self::Equalize,
        Self::Rotate,
        Self::Solarize,
        Self::Color,
        Self::Posterize,
        Self::Contrast,
        Self::Brightness,
        Self::Sharpness,
        Self::ShearX,
        Self::ShearY,
        Self::TranslateX,
        Self::TranslateY,
        Self::Cutout,
    ];
}

crate::data_structs! {
    /// Settings of [`RandAugment`].
    #[serde(default)]
    @default [Eq] RandAugmentConfig {
        pub num_ops: u32 = 2 => "Operations applied to each image, at most [`MAX_NUM_OPS`].",
        pub magnitude: u32 = 9 => "Strength of every operation, at most [`MAX_MAGNITUDE`].",
        pub fill: [u8; 3] = [PAD_VALUE; 3] => "Colour of the pixels that a moved image leaves uncovered, and of `Cutout` (the default is the grey of a letterbox).",
        pub ops: Vec<RandAugmentOp> = RandAugmentOp::ALL.to_vec() => "The operations to draw from. One that is listed twice is drawn twice as often.",
    }
    /// One operation as [`RandAugment::draw`] picks it, with everything random about it.
    @plain Clone, Copy, Debug, PartialEq RandAugmentStep {
        pub op: RandAugmentOp => "The operation.",
        pub magnitude: u32 => "Its strength. More than [`MAX_MAGNITUDE`] counts as that.",
        pub negative: bool => "The direction, for operations that have one: clockwise, left, up, or less of a colour property.",
        pub center: [f32; 2] => "Centre `[x, y]` of `Cutout`, as a fraction of the image size.",
    }
}

impl RandAugmentConfig {
    /// Checks the settings. The error names the first bad one.
    pub fn validate(&self) -> Result<()> {
        if self.num_ops > MAX_NUM_OPS {
            bail_cfg!("randaugment num_ops must be at most {MAX_NUM_OPS}, got {}", self.num_ops);
        }
        if self.magnitude > MAX_MAGNITUDE {
            bail_cfg!("randaugment magnitude must be at most {MAX_MAGNITUDE}, got {}", self.magnitude);
        }
        if self.ops.is_empty() {
            bail_cfg!("randaugment ops must list at least one operation");
        }
        Ok(())
    }
}

/// The augmentation, with checked settings. See the [module documentation](self).
#[derive(Clone, Debug, PartialEq)]
pub struct RandAugment(RandAugmentConfig);

impl RandAugment {
    /// Checks `config` ([`RandAugmentConfig::validate`]).
    pub fn new(config: RandAugmentConfig) -> Result<Self> {
        config.validate()?;
        Ok(RandAugment(config))
    }

    /// The settings.
    pub fn config(&self) -> &RandAugmentConfig {
        &self.0
    }

    /// Picks one operation. This takes four numbers from `rng` whatever it picks, so what follows for an image depends
    /// neither on its size nor on the operations before.
    pub fn draw(&self, rng: &mut Rng) -> RandAugmentStep {
        RandAugmentStep {
            op: self.0.ops[rng.below(self.0.ops.len())],
            magnitude: self.0.magnitude,
            negative: rng.below(2) == 1,
            center: [rng.f32(), rng.f32()],
        }
    }

    /// Applies `num_ops` random operations to `image`, whose size stays the same.
    pub fn apply(&self, image: &mut Image, rng: &mut Rng) {
        for _ in 0..self.0.num_ops {
            self.draw(rng).apply(image, self.0.fill);
        }
    }

    /// [`RandAugment::apply`] to an image with boxes: the same pixels, and boxes that follow their objects
    /// ([`RandAugmentStep::apply_sample`]).
    pub fn apply_sample(&self, sample: &mut Sample, filter: &BoxFilter, rng: &mut Rng) {
        for _ in 0..self.0.num_ops {
            self.draw(rng).apply_sample(sample, self.0.fill, filter);
        }
    }
}

impl RandAugmentStep {
    /// Applies the operation to `image`. Uncovered pixels get the colour `fill`.
    pub fn apply(&self, image: &mut Image, fill: [u8; 3]) {
        crate::simd::assert_image_data(image);
        let (w, h) = (image.width, image.height);
        if w == 0 || h == 0 {
            return;
        }
        let m = self.magnitude.min(MAX_MAGNITUDE);
        if let Some(matrix) = self.motion(w, h) {
            let moved = warp_affine(image, &matrix, w, h, fill);
            crate::buffers::recycle(std::mem::replace(image, moved).data);
            return;
        }
        if let Some([x0, y0, x1, y1]) = self.cutout(w, h) {
            image.fill_rect(x0, y0, x1, y1, fill);
            return;
        }
        let factor = 1.0 + self.signed(0.9);
        match self.op {
            RandAugmentOp::AutoContrast => ops::auto_contrast(image),
            RandAugmentOp::Equalize => ops::equalize(image),
            _ if m == 0 => {}
            RandAugmentOp::Solarize => ops::solarize(image, m),
            RandAugmentOp::Posterize => ops::posterize(image, (4 * m + 15) / MAX_MAGNITUDE),
            RandAugmentOp::Brightness => ops::brightness(image, factor),
            RandAugmentOp::Contrast => ops::contrast(image, factor),
            RandAugmentOp::Color => ops::color(image, factor),
            RandAugmentOp::Sharpness => ops::sharpness(image, factor),
            _ => {}
        }
    }

    /// Applies the operation to `sample`. Boxes move with the image and are clipped to it, and those that fail `filter`
    /// are dropped. So are boxes of which `Cutout` leaves less than [`MIN_VISIBLE_AREA_RATIO`].
    pub fn apply_sample(&self, sample: &mut Sample, fill: [u8; 3], filter: &BoxFilter) {
        let Sample { image, boxes, weights } = sample;
        self.apply(image, fill);
        let (w, h) = (image.width, image.height);
        if w == 0 || h == 0 {
            return;
        }
        if let Some(matrix) = self.motion(w, h) {
            transform_boxes_in_place(boxes, weights.as_mut(), None, w, h, &matrix.into(), w, h, filter);
        } else if let Some(hole) = self.cutout(w, h) {
            let [hx0, hy0, hx1, hy1] = hole.map(|v| v as f32);
            compact_boxes_and_weights(boxes, weights.as_mut(), |_, b| {
                let [x0, y0, x1, y1] = b.pixel_xyxy(w, h);
                let hidden = (x1.min(hx1) - x0.max(hx0)).max(0.0) * (y1.min(hy1) - y0.max(hy0)).max(0.0);
                let area = (x1 - x0) * (y1 - y0);
                (area > 0.0 && area - hidden >= MIN_VISIBLE_AREA_RATIO * area).then_some(b)
            });
        }
    }

    /// The strength of an operation that reaches `most`, with its direction.
    fn signed(&self, most: f64) -> f64 {
        let strength = most * f64::from(self.magnitude.min(MAX_MAGNITUDE)) / f64::from(MAX_MAGNITUDE);
        if self.negative { -strength } else { strength }
    }

    /// Where the operation moves the pixels of a `w x h` image, unless it leaves them in place.
    fn motion(&self, w: u32, h: u32) -> Option<Affine> {
        let shift = |side: u32| {
            let pixels = (u64::from(side) * 5 * u64::from(self.magnitude.min(MAX_MAGNITUDE)) / 331) as f64;
            if self.negative { -pixels } else { pixels }
        };
        let matrix = match self.op {
            RandAugmentOp::Rotate => {
                let (cx, cy) = (f64::from(w) / 2.0, f64::from(h) / 2.0);
                Affine::translate(-cx, -cy)
                    .then(&Affine::rotate(self.signed(30.0)))
                    .then(&Affine::translate(cx, cy))
            }
            // As in AutoAugment, a positive shear moves the lower rows to the left and the right columns up.
            RandAugmentOp::ShearX => Affine([1.0, -self.signed(0.3), 0.0, 0.0, 1.0, 0.0]),
            RandAugmentOp::ShearY => Affine([1.0, 0.0, 0.0, -self.signed(0.3), 1.0, 0.0]),
            RandAugmentOp::TranslateX => Affine::translate(shift(w), 0.0),
            RandAugmentOp::TranslateY => Affine::translate(0.0, shift(h)),
            _ => return None,
        };
        (!matrix.is_identity()).then_some(matrix)
    }

    /// The rectangle `[x0, y0, x1, y1]` that `Cutout` covers, within a `w x h` image.
    fn cutout(&self, w: u32, h: u32) -> Option<[i64; 4]> {
        let side = (self.signed(0.2).abs() * f64::from(w.min(h))).round() as i64;
        if self.op != RandAugmentOp::Cutout || side == 0 {
            return None;
        }
        let from =
            |center: f32, size: u32| (f64::from(center.clamp(0.0, 1.0)) * f64::from(size)) as i64 - side / 2;
        let (x, y) = (from(self.center[0], w), from(self.center[1], h));
        let (w, h) = (i64::from(w), i64::from(h));
        Some([x.clamp(0, w), y.clamp(0, h), (x + side).clamp(0, w), (y + side).clamp(0, h)])
    }
}
