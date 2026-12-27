//! Shared detection fixtures for the integration tests and benchmarks.

use folo_vision::{Detection, ImageTargets, Xyxy};

pub use folo_test_support::FixtureRng as Rng;

/// Sample a box by drawing its width and height before its origin.
pub fn bbox(rng: &mut Rng, size: f32, min_side: f32, max_side: f32) -> Xyxy {
    let (w, h) = (rng.range(min_side, max_side), rng.range(min_side, max_side));
    let (x, y) = (rng.range(0.0, size - w), rng.range(0.0, size - h));
    Xyxy::new(x, y, x + w, y + h)
}

/// Perturb the four edges as fractions of the original width and height.
pub fn jitter(rng: &mut Rng, b: &Xyxy, frac: f32) -> Xyxy {
    let (w, h) = (b.width(), b.height());
    Xyxy::new(
        b.x1 + rng.range(-frac, frac) * w,
        b.y1 + rng.range(-frac, frac) * h,
        b.x2 + rng.range(-frac, frac) * w,
        b.y2 + rng.range(-frac, frac) * h,
    )
}

/// Draw boxes before labels for each image in the requested batch.
pub fn targets(
    rng: &mut Rng,
    counts: impl IntoIterator<Item = usize>,
    nc: usize,
    size: f32,
    min_side: f32,
    max_side: f32,
) -> Vec<ImageTargets> {
    counts
        .into_iter()
        .map(|gts| ImageTargets {
            boxes: (0..gts).map(|_| bbox(rng, size, min_side, max_side)).collect(),
            labels: (0..gts).map(|_| rng.below(nc) as u32).collect(),
            weights: None,
        })
        .collect()
}

/// Compare class, score and coordinates without rounding or losing signed zero.
pub fn det_bits(d: &[Detection]) -> Vec<[u32; 6]> {
    d.iter()
        .map(|d| {
            let [x1, y1, x2, y2] = d.bbox.to_array().map(f32::to_bits);
            [d.class, d.score.to_bits(), x1, y1, x2, y2]
        })
        .collect()
}
