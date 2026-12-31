//! Augmentation and batching of classification images.

use super::super::batching::{batch_count, check_batching, epoch_order, render_batch, sample_rng};
use super::ClassifySource;
use crate::augment::{flip_lr_image, flip_ud_image, random_hsv};
use crate::error::{Result, bail_cfg};
use crate::image::Image;
use crate::letterbox::PAD_VALUE;
use crate::resize::resize;
use crate::rng::Rng;
use std::sync::Arc;

crate::data_structs! {
    /// Classification augmentation. The defaults follow YOLO classification training.
    #[serde(default)]
    @default [Copy] ClassifyAugment {
        pub min_area: f32 = 0.5 => "Smallest part of the image a random crop keeps, in `(0, 1]`; the largest is all of it.",
        pub max_stretch: f32 = 4.0 / 3.0 => "Most a random crop changes the aspect ratio, `>= 1`.",
        pub fliplr: f32 = 0.5 => "Probability of a horizontal flip.",
        pub flipud: f32 => "Probability of a vertical flip.",
        pub hsv: [f32; 3] = [0.015, 0.4, 0.4] => "HSV gains `[hue, saturation, value]`. Hue is a fraction of a full turn.",
        pub erasing: f32 = 0.4 => "Probability of covering a random rectangle (2% to 33% of the image) with grey.",
    }
    /// [`ClassifyLoader`] settings.
    @default @plain Clone, Copy, Debug, PartialEq ClassifyLoaderConfig {
        pub batch_size: usize = 16 => "Images per batch.",
        pub imgsz: u32 = 224 => "Square output size; the backbone needs a multiple of 32.",
        pub shuffle: bool = true => "Shuffle the order each epoch.",
        pub drop_last: bool => "Drop the last incomplete batch.",
        pub seed: u64 => "Seed for shuffling and augmentation.",
        pub augment: Option<ClassifyAugment> = Some(ClassifyAugment::default()) => "Augmentation, or `None` for validation ([`center_crop`]).",
    }
    /// One batch of images with their classes.
    @plain Clone, Debug, PartialEq ClassifyBatch {
        pub images: Vec<f32> => "Pixels in `0..1`, `NCHW`, `R G B`.",
        pub shape: [usize; 4] => "`[batch, 3, imgsz, imgsz]`.",
        pub labels: Vec<u32> => "The class of each image.",
        pub indices: Vec<usize> => "The dataset index of each image.",
    }
}

impl ClassifyAugment {
    fn check(&self) -> Result<()> {
        if !(self.min_area > 0.0 && self.min_area <= 1.0) {
            bail_cfg!("min_area must be in (0, 1], got {}", self.min_area);
        }
        if !(1.0..=10.0).contains(&self.max_stretch) {
            bail_cfg!("max_stretch must be in [1, 10], got {}", self.max_stretch);
        }
        for (name, p) in [("fliplr", self.fliplr), ("flipud", self.flipud), ("erasing", self.erasing)] {
            if !(0.0..=1.0).contains(&p) {
                bail_cfg!("{name} must be in [0, 1], got {p}");
            }
        }
        if self.hsv.iter().any(|g| !(0.0..=1.0).contains(g)) {
            bail_cfg!("hsv gains must be in [0, 1], got {:?}", self.hsv);
        }
        Ok(())
    }

    pub(super) fn apply(&self, src: &Image, size: u32, rng: &mut Rng) -> Image {
        let [x, y, w, h] = self.crop_window(src.width, src.height, rng);
        let mut img = resize(&crop(src, x, y, w, h), size, size);
        if rng.chance(self.fliplr) {
            flip_lr_image(&mut img);
        }
        if rng.chance(self.flipud) {
            flip_ud_image(&mut img);
        }
        random_hsv(&mut img, self.hsv, rng);
        if rng.chance(self.erasing) {
            let side = size as f32;
            let (area, ratio) = (rng.uniform(0.02, 0.33), 2f32.powf(rng.uniform(-1.0, 1.0)));
            let (w, h) = ((area * ratio).sqrt().min(1.0) * side, (area / ratio).sqrt().min(1.0) * side);
            let (x, y) = (rng.uniform(0.0, side - w), rng.uniform(0.0, side - h));
            let [x0, y0, x1, y1] = [x, y, x + w, y + h].map(|v| v.round() as i64);
            img.fill_rect(x0, y0, x1, y1, [PAD_VALUE; 3]);
        }
        img
    }

    /// A random window `[x, y, w, h]` with `min_area..=1` of the area, stretched by at most `max_stretch`.
    fn crop_window(&self, width: u32, height: u32, rng: &mut Rng) -> [u32; 4] {
        let (fw, fh) = (width as f32, height as f32);
        let stretch = self.max_stretch.ln();
        for _ in 0..10 {
            let area = fw * fh * rng.uniform(self.min_area, 1.0);
            // The output is square, so a square window keeps the proportions.
            let ratio = rng.uniform(-stretch, stretch).exp();
            let (w, h) = ((area * ratio).sqrt().round() as u32, (area / ratio).sqrt().round() as u32);
            if (1..=width).contains(&w) && (1..=height).contains(&h) {
                let x = rng.below((width - w + 1) as usize) as u32;
                let y = rng.below((height - h + 1) as usize) as u32;
                return [x, y, w, h];
            }
        }
        // A long image has no such window: use its central square.
        central_square(width, height)
    }
}

fn central_square(width: u32, height: u32) -> [u32; 4] {
    let side = width.min(height);
    [(width - side) / 2, (height - side) / 2, side, side]
}

fn crop(src: &Image, x: u32, y: u32, w: u32, h: u32) -> Image {
    if (x, y, w, h) == (0, 0, src.width, src.height) {
        return src.clone();
    }
    let (stride, x0, bytes) = (src.stride(), 3 * x as usize, 3 * w as usize);
    let rows = src.data.chunks_exact(stride).skip(y as usize).take(h as usize);
    Image { width: w, height: h, data: rows.flat_map(|r| &r[x0..x0 + bytes]).copied().collect() }
}

/// The central square of `src`, resized to `size x size`: the view a classifier validates and predicts on.
pub fn center_crop(src: &Image, size: u32) -> Image {
    let [x, y, w, h] = central_square(src.width, src.height);
    resize(&crop(src, x, y, w, h), size, size)
}

/// Batches of a [`ClassifySource`]. A batch depends only on the config, the epoch and its number, not on threads.
pub struct ClassifyLoader {
    source: Arc<dyn ClassifySource>,
    cfg: ClassifyLoaderConfig,
}

impl ClassifyLoaderConfig {
    /// A validation config: in order, centre crop only, every image.
    pub fn val(batch_size: usize, imgsz: u32) -> Self {
        ClassifyLoaderConfig { batch_size, imgsz, shuffle: false, augment: None, ..Self::default() }
    }
}

impl ClassifyLoader {
    /// Checks `cfg` and builds the loader.
    pub fn new(source: Arc<dyn ClassifySource>, cfg: ClassifyLoaderConfig) -> Result<Self> {
        check_batching(cfg.batch_size, cfg.imgsz)?;
        cfg.augment.as_ref().map_or(Ok(()), ClassifyAugment::check)?;
        Ok(ClassifyLoader { source, cfg })
    }

    /// The configuration.
    pub fn config(&self) -> &ClassifyLoaderConfig {
        &self.cfg
    }

    /// The dataset.
    pub fn source(&self) -> &Arc<dyn ClassifySource> {
        &self.source
    }

    /// Batches per epoch.
    pub fn num_batches(&self) -> usize {
        batch_count(self.source.len(), self.cfg.batch_size, self.cfg.drop_last)
    }

    /// The batches of epoch `epoch`, each one built (in parallel over its images) when asked for.
    pub fn epoch(&self, epoch: u32) -> ClassifyEpoch<'_> {
        let order = epoch_order(self.source.len(), self.cfg.shuffle, self.cfg.seed, epoch.into());
        ClassifyEpoch { loader: self, epoch, order, next: 0 }
    }

    fn batch(&self, epoch: u32, indices: &[usize]) -> Result<ClassifyBatch> {
        let ClassifyLoaderConfig { imgsz, augment, seed, .. } = self.cfg;
        let (images, labels) = render_batch(indices, imgsz, |i| {
            let src = self.source.image(i)?;
            let img = match &augment {
                Some(a) => a.apply(&src, imgsz, &mut sample_rng(seed, epoch.into(), i)),
                None => center_crop(&src, imgsz),
            };
            Ok((img, self.source.label(i)))
        })?;
        let shape = [indices.len(), 3, imgsz as usize, imgsz as usize];
        Ok(ClassifyBatch { images, shape, labels, indices: indices.to_vec() })
    }
}

/// The batches of one epoch ([`ClassifyLoader::epoch`]).
pub struct ClassifyEpoch<'a> {
    loader: &'a ClassifyLoader,
    epoch: u32,
    order: Vec<usize>,
    next: usize,
}

impl Iterator for ClassifyEpoch<'_> {
    type Item = Result<ClassifyBatch>;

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

impl ExactSizeIterator for ClassifyEpoch<'_> {}
