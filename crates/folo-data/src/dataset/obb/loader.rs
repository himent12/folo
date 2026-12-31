//! Augmentation and batching of rotated-box samples.

use super::super::batching::{batch_count, check_batching, epoch_order, render_batch, sample_rng};
use super::{ObbBox, ObbSource, ObbTarget};
use crate::augment::{AugmentConfig, flip_lr_image, flip_ud_image, random_affine_matrix, random_hsv};
use crate::error::{DataError, Result};
use crate::image::Image;
use crate::letterbox::{Letterbox, LetterboxOptions, PAD_VALUE};
use crate::rng::Rng;
use crate::warp::{Affine, warp_affine};
use std::sync::Arc;

crate::data_structs! {
    /// An image with rotated boxes in pixels.
    @plain Clone, Debug, PartialEq ObbSample {
        pub image: Image => "The image.",
        pub boxes: Vec<ObbTarget> => "Its boxes, in pixels of `image`.",
    }
    /// [`ObbLoader`] settings.
    @default @plain Clone, Copy, Debug, PartialEq ObbLoaderConfig {
        pub batch_size: usize = 16 => "Images per batch.",
        pub imgsz: u32 = 640 => "Square output size; the detector needs a multiple of 32.",
        pub shuffle: bool = true => "Shuffle the order each epoch.",
        pub drop_last: bool => "Drop the last incomplete batch.",
        pub seed: u64 => "Seed for shuffling and augmentation.",
        pub augment: Option<AugmentConfig> = Some(AugmentConfig::default()) => "Augmentation, or `None` for validation (letterbox only). Uses `mosaic`, `degrees`, `translate`, `scale` (or its bounds), `shear`, `fliplr`, `flipud`, `hsv`, `min_box_px` and `min_area_ratio`; mosaic follows `close_mosaic` and `decay_epochs` when `epochs` is set. Another augmentation that is turned on is an error.",
        pub epochs: u32 => "Total epochs, for `close_mosaic` (0 = unknown: mosaic never closes).",
    }
    /// One batch of images with their rotated boxes.
    @plain Clone, Debug, PartialEq ObbBatch {
        pub images: Vec<f32> => "Pixels in `0..1`, `NCHW`, `R G B`.",
        pub shape: [usize; 4] => "`[batch, 3, imgsz, imgsz]`.",
        pub targets: Vec<Vec<ObbTarget>> => "The boxes of each image, in pixels of the `imgsz x imgsz` input.",
        pub indices: Vec<usize> => "The dataset index of each image.",
        pub letterboxes: Vec<Letterbox> => "How each image was fitted into the input (before any augmentation), to map predictions back in validation.",
    }
}

impl ObbLoaderConfig {
    /// A validation config: in order, letterbox only, every image.
    pub fn val(batch_size: usize, imgsz: u32) -> Self {
        ObbLoaderConfig { batch_size, imgsz, shuffle: false, augment: None, ..Self::default() }
    }
}

/// Augmentation for overhead images, which have no "up": any rotation and both flips, on top of the YOLO defaults.
pub fn aerial_augment() -> AugmentConfig {
    AugmentConfig { degrees: 180.0, flipud: 0.5, ..AugmentConfig::default() }
}

impl ObbSample {
    /// Resizes and pads into `size x size`, keeping the aspect ratio.
    pub fn letterbox(&self, size: u32) -> (ObbSample, Letterbox) {
        let opts = LetterboxOptions::default();
        let lb = Letterbox::compute(self.image.width, self.image.height, size, size, &opts);
        let m = letterbox_affine(&lb);
        let boxes = map_boxes(&self.boxes, |b| b.transform(&m));
        (ObbSample { image: lb.apply(&self.image, opts.pad_value), boxes }, lb)
    }

    /// Mirrors left to right.
    pub fn flip_lr(&mut self) {
        let w = self.image.width as f32;
        flip_lr_image(&mut self.image);
        self.boxes.iter_mut().for_each(|t| t.bbox = t.bbox.flip_lr(w));
    }

    /// Mirrors top to bottom.
    pub fn flip_ud(&mut self) {
        let h = self.image.height as f32;
        flip_ud_image(&mut self.image);
        self.boxes.iter_mut().for_each(|t| t.bbox = t.bbox.flip_ud(h));
    }

    /// Warps the image and its boxes by `m` into `width x height`.
    ///
    /// A box stays when its sides exceed `min_side` pixels and at least `min_visible` of its area shows pixels of this
    /// image: inside the output, and not on the padding around the image. It is not cut at the border: the visible part
    /// of a rotated box is not a rotated box.
    pub fn warp(&self, m: &Affine, width: u32, height: u32, min_side: f32, min_visible: f32) -> ObbSample {
        let source = [self.image.width as f32, self.image.height as f32];
        let boxes = map_boxes(&self.boxes, |b| {
            let b = b.transform(m)?;
            let visible = b.visible_after_warp(m, source, width as f32, height as f32);
            (b.w.min(b.h) > min_side && visible > 0.0 && visible >= min_visible).then_some(b)
        });
        ObbSample { image: warp_affine(&self.image, m, width, height, [PAD_VALUE; 3]), boxes }
    }
}

fn letterbox_affine(lb: &Letterbox) -> Affine {
    Affine::scale(lb.ratio[0].into(), lb.ratio[1].into())
        .then(&Affine::translate(lb.pad[0].into(), lb.pad[1].into()))
}

/// A box in letterboxed pixels, mapped back to the pixels of the original image. `None` for a degenerate box.
pub fn unletterbox(b: &ObbBox, lb: &Letterbox) -> Option<ObbBox> {
    b.transform(&letterbox_affine(lb).inverse()?)
}

fn map_boxes(boxes: &[ObbTarget], f: impl Fn(&ObbBox) -> Option<ObbBox>) -> Vec<ObbTarget> {
    boxes.iter().filter_map(|t| Some(ObbTarget { class: t.class, bbox: f(&t.bbox)? })).collect()
}

/// Four letterboxed samples around a random centre of a `2 size x 2 size` canvas. Tiles are cut at the edge of the
/// canvas, but their boxes are all kept: [`ObbSample::warp`] drops those that are not on it.
fn mosaic(samples: [ObbSample; 4], size: u32, rng: &mut Rng) -> ObbSample {
    let side = 2 * size;
    let mut image = Image::new(side, side, [PAD_VALUE; 3]);
    let mut boxes = Vec::with_capacity(samples.iter().map(|s| s.boxes.len()).sum());
    let centre = [0, 1].map(|_| rng.uniform(0.5 * size as f32, 1.5 * size as f32) as i64);
    let (tile, stride) = (i64::from(size), image.stride());
    for (i, s) in samples.iter().enumerate() {
        let x0 = if i % 2 == 0 { centre[0] - tile } else { centre[0] };
        let y0 = if i < 2 { centre[1] - tile } else { centre[1] };
        // The part of the tile on the canvas, in tile coordinates.
        let clip = |o: i64| ((-o).clamp(0, tile), (i64::from(side) - o).clamp(0, tile));
        let ((sx0, sx1), (sy0, sy1)) = (clip(x0), clip(y0));
        let bytes = 3 * (sx1 - sx0) as usize;
        for sy in sy0..sy1 {
            let from = sy as usize * s.image.stride() + 3 * sx0 as usize;
            let to = (y0 + sy) as usize * stride + 3 * (x0 + sx0) as usize;
            image.data[to..to + bytes].copy_from_slice(&s.image.data[from..from + bytes]);
        }
        boxes.extend(s.boxes.iter().map(|t| {
            let bbox = ObbBox { cx: t.bbox.cx + x0 as f32, cy: t.bbox.cy + y0 as f32, ..t.bbox };
            ObbTarget { bbox, ..*t }
        }));
    }
    ObbSample { image, boxes }
}

/// Batches of an [`ObbSource`]. A batch depends only on the config, the epoch and its number, not on threads.
pub struct ObbLoader {
    source: Arc<dyn ObbSource>,
    cfg: ObbLoaderConfig,
}

impl ObbLoader {
    /// Checks `cfg` and builds the loader. An augmentation that does not support rotated boxes is an error.
    pub fn new(source: Arc<dyn ObbSource>, cfg: ObbLoaderConfig) -> Result<Self> {
        check_batching(cfg.batch_size, cfg.imgsz)?;
        if let Some(a) = &cfg.augment {
            a.validate().map_err(DataError::Config)?;
            let unsupported = [
                ("mixup", a.mixup),
                ("cutmix", a.cutmix),
                ("copy_paste", a.copy_paste),
                ("blur_prob", a.blur_prob),
                ("gray_prob", a.gray_prob),
                ("erasing_prob", a.erasing_prob),
                ("bgr_prob", a.bgr_prob),
                ("perspective", a.perspective),
            ];
            if let Some((name, _)) = unsupported.iter().find(|(_, v)| *v != 0.0) {
                return Err(DataError::Config(format!("augment.{name} is not supported for rotated boxes")));
            }
        }
        Ok(ObbLoader { source, cfg })
    }

    /// The configuration.
    pub fn config(&self) -> &ObbLoaderConfig {
        &self.cfg
    }

    /// The dataset.
    pub fn source(&self) -> &Arc<dyn ObbSource> {
        &self.source
    }

    /// Batches per epoch.
    pub fn num_batches(&self) -> usize {
        batch_count(self.source.len(), self.cfg.batch_size, self.cfg.drop_last)
    }

    /// The batches of epoch `epoch`, each one built (in parallel over its images) when asked for.
    pub fn epoch(&self, epoch: u32) -> ObbEpoch<'_> {
        let order = epoch_order(self.source.len(), self.cfg.shuffle, self.cfg.seed, epoch.into());
        ObbEpoch { loader: self, epoch, order, next: 0 }
    }

    fn fitted(&self, index: usize) -> Result<(ObbSample, Letterbox)> {
        Ok(self.source.get(index)?.letterbox(self.cfg.imgsz))
    }

    fn sample(&self, epoch: u32, index: usize) -> Result<(ObbSample, Letterbox)> {
        let (fitted, lb) = self.fitted(index)?;
        let Some(aug) = self.cfg.augment else { return Ok((fitted, lb)) };
        let (size, epochs) = (self.cfg.imgsz, self.cfg.epochs);
        let aug = aug.for_epoch(epoch, epochs);
        let mut rng = sample_rng(self.cfg.seed, epoch.into(), index);
        let base = if aug.mosaic_active(epoch, epochs) && rng.chance(aug.mosaic) {
            let [a, b, c] = [0; 3].map(|_| rng.below(self.source.len()));
            let tiles = [fitted, self.fitted(a)?.0, self.fitted(b)?.0, self.fitted(c)?.0];
            mosaic(tiles, size, &mut rng)
        } else {
            fitted
        };
        let m = random_affine_matrix(base.image.width, base.image.height, size, size, &aug, &mut rng);
        let mut s = base.warp(&m, size, size, aug.min_box_px, aug.min_area_ratio);
        if rng.chance(aug.fliplr) {
            s.flip_lr();
        }
        if rng.chance(aug.flipud) {
            s.flip_ud();
        }
        random_hsv(&mut s.image, aug.hsv, &mut rng);
        Ok((s, lb))
    }

    fn batch(&self, epoch: u32, indices: &[usize]) -> Result<ObbBatch> {
        let size = self.cfg.imgsz;
        let (images, labels) = render_batch(indices, size, |i| {
            let (s, lb) = self.sample(epoch, i)?;
            Ok((s.image, (s.boxes, lb)))
        })?;
        let (targets, letterboxes) = labels.into_iter().unzip();
        let shape = [indices.len(), 3, size as usize, size as usize];
        Ok(ObbBatch { images, shape, targets, indices: indices.to_vec(), letterboxes })
    }
}

/// The batches of one epoch ([`ObbLoader::epoch`]).
pub struct ObbEpoch<'a> {
    loader: &'a ObbLoader,
    epoch: u32,
    order: Vec<usize>,
    next: usize,
}

impl Iterator for ObbEpoch<'_> {
    type Item = Result<ObbBatch>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.next >= self.loader.num_batches() {
            return None;
        }
        let start = self.next * self.loader.cfg.batch_size;
        let end = (start + self.loader.cfg.batch_size).min(self.order.len());
        self.next += 1;
        Some(self.loader.batch(self.epoch, &self.order[start..end]))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let left = self.loader.num_batches() - self.next;
        (left, Some(left))
    }
}

impl ExactSizeIterator for ObbEpoch<'_> {}
