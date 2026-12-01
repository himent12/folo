//! Reading benchmark images/truth and self-improvement loop pools from a dataset split or labeling job via [`Store`].

use std::path::PathBuf;

use axum::http::StatusCode;
use folo_api::{BBox, BenchSource, Split};

use crate::error::{Error, Result};
use crate::store::{ImageQuery, Store};
use crate::util::Rng;

/// An image gathered from a dataset split or labeling job.
#[derive(Clone, Debug)]
pub struct SourceImage {
    pub file: String,
    pub path: PathBuf,
    pub sha256: Option<String>,
    pub width: u32,
    pub height: u32,
    pub boxes: Vec<BBox>,
}

/// Images and metadata gathered from a [`BenchSource`].
pub struct Gathered {
    pub name: String,
    pub classes: Vec<String>,
    pub images: Vec<SourceImage>,
    pub split: Option<Split>,
}

/// Gathers images of `source` (defaulting dataset splits to `default_split`). When `truth` is false (e.g. a loop's
/// unlabeled pool), boxes are omitted and never read into the returned images.
pub fn gather(
    store: &dyn Store,
    source: &BenchSource,
    default_split: Split,
    truth: bool,
) -> Result<Gathered> {
    match source {
        BenchSource::Dataset { dataset_id, split } => {
            let split = split.unwrap_or(default_split);
            let ds = store.get_dataset(dataset_id)?;
            let page = store.list_images(
                dataset_id,
                &ImageQuery { split: Some(split), offset: 0, limit: u64::MAX, class: None },
            )?;
            let images = page
                .images
                .into_iter()
                .map(|im| {
                    let path = store.dataset_image_path(dataset_id, &im.id)?;
                    let file = im.file.rsplit(['/', '\\']).next().unwrap_or(&im.file).to_string();
                    let boxes = if truth { im.boxes } else { Vec::new() };
                    Ok(SourceImage { file, path, sha256: None, width: im.width, height: im.height, boxes })
                })
                .collect::<Result<Vec<_>>>()?;
            Ok(Gathered { name: ds.name, classes: ds.classes, images, split: Some(split) })
        }
        BenchSource::LabelJob { job_id } => {
            let job = store.labeler()?.job_images(job_id, truth)?;
            let images = job
                .images
                .into_iter()
                .map(|im| SourceImage {
                    file: im.file,
                    path: im.path,
                    sha256: im.sha256,
                    width: im.width,
                    height: im.height,
                    boxes: if truth { im.boxes } else { Vec::new() },
                })
                .collect();
            Ok(Gathered { name: job.name, classes: job.classes, images, split: None })
        }
    }
}

/// `400 invalid_dataset`: a source with nothing usable.
pub fn empty(message: impl Into<String>, hint: &str) -> Error {
    Error::new(StatusCode::BAD_REQUEST, "invalid_dataset", message).hint(hint)
}

/// Seeded Fisher-Yates shuffle of `0..n`, truncated to `max` (every prefix is a fair sample).
pub fn sample_order(n: usize, max: usize, seed: u64) -> Vec<usize> {
    let mut order: Vec<usize> = (0..n).collect();
    let mut rng = Rng::new(seed ^ 0xB3_4C_5A_3B);
    for i in (1..order.len()).rev() {
        order.swap(i, rng.below(i as u64 + 1) as usize);
    }
    order.truncate(max);
    order
}

/// Clips true boxes to `(width, height)`, normalizing corners and dropping non-finite, out-of-range, or <1px boxes.
pub fn clip_truth(boxes: &[BBox], classes: usize, (width, height): (u32, u32)) -> Vec<BBox> {
    let (w, h) = (width as f32, height as f32);
    boxes
        .iter()
        .filter(|b| (b.class as usize) < classes && [b.x1, b.y1, b.x2, b.y2].iter().all(|v| v.is_finite()))
        .filter_map(|b| {
            let (x1, x2) = (b.x1.min(b.x2).clamp(0.0, w), b.x1.max(b.x2).clamp(0.0, w));
            let (y1, y2) = (b.y1.min(b.y2).clamp(0.0, h), b.y1.max(b.y2).clamp(0.0, h));
            (x2 - x1 >= 1.0 && y2 - y1 >= 1.0).then_some(BBox { class: b.class, x1, y1, x2, y2 })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn samples_are_seeded_shuffles_and_prefixes() {
        let a = sample_order(100, 100, 7);
        let mut sorted = a.clone();
        sorted.sort();
        assert_eq!(sorted, (0..100).collect::<Vec<_>>());
        assert_ne!(a, (0..100).collect::<Vec<_>>(), "shuffled");
        assert_eq!(sample_order(100, 100, 7), a, "seeded");
        assert_ne!(sample_order(100, 100, 8), a);
        assert_eq!(sample_order(100, 10, 7), a[..10]);
        assert_eq!(sample_order(3, 10, 7).len(), 3);
        assert!(sample_order(0, 10, 7).is_empty());
    }

    #[test]
    fn truth_is_clipped_and_degenerate_boxes_dropped() {
        let b = |class, x1, y1, x2, y2| BBox { class, x1, y1, x2, y2 };
        let kept = clip_truth(
            &[
                b(0, -5.0, 2.0, 50.0, 30.0),
                b(1, 90.0, 40.0, 60.0, 10.0),
                b(2, 0.0, 0.0, 10.0, 10.0),
                b(0, f32::NAN, 0.0, 10.0, 10.0),
                b(0, 99.5, 0.0, 120.0, 10.0),
                b(1, 10.0, 10.0, 10.5, 20.0),
            ],
            2,
            (100, 50),
        );
        assert_eq!(kept, [b(0, 0.0, 2.0, 50.0, 30.0), b(1, 60.0, 10.0, 90.0, 40.0)]);
    }
}
