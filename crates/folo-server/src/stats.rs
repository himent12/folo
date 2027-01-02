//! Dataset statistics shared by mock and on-disk datasets.

use folo_api::{DatasetStats, Histogram};

/// Edges of the relative box size histogram (`sqrt(box_area / image_area)`).
pub const BOX_SIZE_EDGES: [f64; 8] = [0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0];
/// Edges of the boxes-per-image histogram.
pub const BOXES_PER_IMAGE_EDGES: [f64; 7] = [0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0];

/// Accumulates [`DatasetStats`] one image at a time.
pub struct StatsBuilder {
    stats: DatasetStats,
}

impl StatsBuilder {
    crate::util::delegate_methods! {
        /// Counts broken label files.
        pub fn add_broken(&mut self, n: u64) => self.stats.broken_labels += n;
        /// Returns the accumulated statistics.
        pub fn finish(self) -> DatasetStats => self.stats;
    }

    /// Empty stats for `classes` classes.
    pub fn new(classes: usize) -> StatsBuilder {
        let hist = |edges: &[f64]| Histogram { edges: edges.to_vec(), counts: vec![0; edges.len() - 1] };
        StatsBuilder {
            stats: DatasetStats {
                boxes: 0,
                empty_images: 0,
                broken_labels: 0,
                class_counts: vec![0; classes],
                box_size_hist: hist(&BOX_SIZE_EDGES),
                boxes_per_image_hist: hist(&BOXES_PER_IMAGE_EDGES),
            },
        }
    }

    /// Adds an image given its boxes as `(class, relative width, relative height)`.
    pub fn add_image(&mut self, boxes: impl IntoIterator<Item = (u32, f32, f32)>) {
        let (s, mut n) = (&mut self.stats, 0u64);
        for (class, w, h) in boxes {
            n += 1;
            if let Some(c) = s.class_counts.get_mut(class as usize) {
                *c += 1;
            }
            s.box_size_hist.counts[bin(&BOX_SIZE_EDGES, (w.max(0.0) as f64 * h.max(0.0) as f64).sqrt())] += 1;
        }
        s.boxes += n;
        s.empty_images += u64::from(n == 0);
        s.boxes_per_image_hist.counts[bin(&BOXES_PER_IMAGE_EDGES, n as f64)] += 1;
    }
}

fn bin(edges: &[f64], v: f64) -> usize {
    let bins = edges.len() - 1;
    (0..bins).find(|&i| v < edges[i + 1]).unwrap_or(bins - 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn histograms() {
        let mut b = StatsBuilder::new(2);
        b.add_image([]);
        b.add_image([(0, 0.1, 0.1), (1, 0.5, 0.5), (7, 1.0, 1.0)]);
        b.add_broken(2);
        let s = b.finish();
        assert_eq!((s.boxes, s.empty_images, s.broken_labels), (3, 1, 2));
        assert_eq!(s.class_counts, [1, 1]);
        assert_eq!(s.box_size_hist.counts, [0, 0, 0, 0, 1, 0, 2]);
        assert_eq!(s.boxes_per_image_hist.counts, [1, 0, 1, 0, 0, 0]);
    }
}
