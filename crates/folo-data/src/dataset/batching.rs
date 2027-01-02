//! What the image-classification and rotated-box datasets share: image checks, epoch order and `NCHW` batches.

use super::{Candidate, ImageEntry, LabelSource, LoadReport, OpenOptions, build_entries};
use crate::error::{Result, ensure_cfg};
use crate::image::Image;
use crate::rng::Rng;
use rayon::prelude::*;
use std::path::PathBuf;

/// Stream tag of [`epoch_order`], so shuffling never shares random numbers with the augmentation.
const ORDER_TAG: u64 = 0x0E70_C40D;
/// Stream tag of [`sample_rng`].
const SAMPLE_TAG: u64 = 0x5A3B_1E00;

/// Reads the header of every image (through the scan cache). Unreadable ones are reported and left out; the order of
/// the rest is kept.
pub(super) fn probe_images(images: Vec<PathBuf>, report: &mut LoadReport) -> Result<Vec<ImageEntry>> {
    let candidates = images
        .into_iter()
        .map(|image| Candidate {
            image,
            labels: LabelSource::PixelBoxes {
                boxes: Vec::new(),
                weights: None,
                declared: None,
                broken: None,
                label: None,
                source_kind: "folder",
            },
        })
        .collect();
    build_entries(candidates, None, &OpenOptions::default(), None, report)
}

/// The order in which epoch `epoch` visits `len` samples.
pub(super) fn epoch_order(len: usize, shuffle: bool, seed: u64, epoch: u64) -> Vec<usize> {
    let mut order: Vec<usize> = (0..len).collect();
    if shuffle {
        Rng::derive(&[seed, epoch, ORDER_TAG]).shuffle(&mut order);
    }
    order
}

/// The augmentation stream of one sample. It depends on the sample, not on its place in the batch or on threads.
pub(super) fn sample_rng(seed: u64, epoch: u64, index: usize) -> Rng {
    Rng::derive(&[seed, epoch, index as u64, SAMPLE_TAG])
}

/// Batches in an epoch of `len` samples.
pub(super) fn batch_count(len: usize, batch_size: usize, drop_last: bool) -> usize {
    if drop_last { len / batch_size } else { len.div_ceil(batch_size) }
}

/// Shared cursor stepping through the batches of one epoch.
pub(super) struct EpochCursor {
    order: Vec<usize>,
    batch_size: usize,
    batches: usize,
    next: usize,
}

impl EpochCursor {
    /// Creates a cursor over one epoch's deterministic sample order, partitioned into batches of `batch_size`.
    pub(super) fn new(
        len: usize,
        batch_size: usize,
        drop_last: bool,
        shuffle: bool,
        seed: u64,
        epoch: u64,
    ) -> Self {
        EpochCursor {
            order: epoch_order(len, shuffle, seed, epoch),
            batch_size,
            batches: batch_count(len, batch_size, drop_last),
            next: 0,
        }
    }

    /// Returns the next batch's sample indices, or `None` once all batches of the epoch have been yielded.
    pub(super) fn next_batch(&mut self) -> Option<&[usize]> {
        if self.next >= self.batches {
            return None;
        }
        let start = self.next * self.batch_size;
        let end = (start + self.batch_size).min(self.order.len());
        self.next += 1;
        Some(&self.order[start..end])
    }

    /// Exact remaining batch count for [`Iterator::size_hint`].
    pub(super) fn size_hint(&self) -> (usize, Option<usize>) {
        let left = self.batches - self.next;
        (left, Some(left))
    }
}

/// Validates shared `batch_size` (`>= 1`) and `imgsz` (`1..=16384`) loader settings.
pub(super) fn check_batching(batch_size: usize, imgsz: u32) -> Result<()> {
    ensure_cfg!(batch_size > 0, "batch_size must be at least 1");
    ensure_cfg!(imgsz > 0 && imgsz <= 16_384, "imgsz must be in 1..=16384, got {imgsz}");
    Ok(())
}

/// Writes an image as `R G B` planes in `0..1`.
fn write_chw(img: &Image, dst: &mut [f32]) {
    let plane = img.width as usize * img.height as usize;
    let (r, gb) = dst.split_at_mut(plane);
    let (g, b) = gb.split_at_mut(plane);
    crate::simd::planar::rgb_to_planar_f32_div255(&img.data[..3 * plane], r, g, b, false);
}

/// An image as the `[3, height, width]` input of a model: `R G B` planes in `0..1`.
pub fn image_to_chw(img: &Image) -> Vec<f32> {
    let mut out = vec![0f32; 3 * img.width as usize * img.height as usize];
    write_chw(img, &mut out);
    out
}

/// Implements shared loader accessors, `epoch()`, and the `ExactSizeIterator` epoch cursor type.
macro_rules! impl_epoch_loader {
    ($loader:ident, $epoch:ident, $cfg:ty, $source:path, $batch:ty) => {
        impl $loader {
            $crate::pub_accessors! {
                ref config => cfg: $cfg = "The configuration.";
                ref source => source: std::sync::Arc<dyn $source> = "The dataset.";
                fn num_batches(&self) -> usize =>
                    $crate::dataset::batching::batch_count(self.source.len(), self.cfg.batch_size, self.cfg.drop_last)
                    => "Batches per epoch.";
            }

            /// The batches of epoch `epoch`, each one built (in parallel over its images) when asked for.
            pub fn epoch(&self, epoch: u32) -> $epoch<'_> {
                let c = self.cfg;
                let cursor = $crate::dataset::batching::EpochCursor::new(
                    self.source.len(),
                    c.batch_size,
                    c.drop_last,
                    c.shuffle,
                    c.seed,
                    epoch.into(),
                );
                $epoch { loader: self, epoch, cursor }
            }
        }

        #[doc = concat!("The batches of one epoch ([`", stringify!($loader), "::epoch`]).")]
        pub struct $epoch<'a> {
            loader: &'a $loader,
            epoch: u32,
            cursor: $crate::dataset::batching::EpochCursor,
        }

        impl Iterator for $epoch<'_> {
            type Item = $crate::error::Result<$batch>;

            fn next(&mut self) -> Option<Self::Item> {
                Some(self.loader.batch(self.epoch, self.cursor.next_batch()?))
            }

            fn size_hint(&self) -> (usize, Option<usize>) {
                self.cursor.size_hint()
            }
        }

        impl ExactSizeIterator for $epoch<'_> {}
    };
}
pub(super) use impl_epoch_loader;

/// Renders `indices` in parallel with `render` (which returns a `size x size` image and its label) into one planar
/// `0..1` buffer.
pub(super) fn render_batch<L: Send>(
    indices: &[usize],
    size: u32,
    render: impl Fn(usize) -> Result<(Image, L)> + Sync,
) -> Result<(Vec<f32>, Vec<L>)> {
    let plane = size as usize * size as usize;
    let mut images = vec![0f32; indices.len() * 3 * plane];
    let labels = images
        .par_chunks_mut(3 * plane)
        .zip(indices)
        .map(|(dst, &i)| {
            let (img, label) = render(i)?;
            debug_assert_eq!((img.width, img.height), (size, size));
            write_chw(&img, dst);
            Ok(label)
        })
        .collect::<Result<Vec<L>>>()?;
    Ok((images, labels))
}
