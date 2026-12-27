//! Shared detection fixtures for the integration tests and benchmarks.

use folo_vision::{Detection, ImageTargets, Xyxy};

/// Seeded SplitMix64 stream for synthetic detection inputs.
pub struct Rng(u64);

impl Rng {
    /// Start the stream at the supplied seed.
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    /// Advance by one SplitMix64 draw.
    pub fn next_u64(&mut self) -> u64 {
        folo_data::splitmix64(&mut self.0)
    }

    /// Return the high 24 bits as a uniform value in `[0, 1)`.
    pub fn f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }

    /// Scale a uniform draw to the given interval.
    pub fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.f32()
    }

    /// Reduce a draw modulo the nonzero upper bound.
    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }

    /// Sample a box by drawing its width and height before its origin.
    pub fn bbox(&mut self, size: f32, min_side: f32, max_side: f32) -> Xyxy {
        let (w, h) = (self.range(min_side, max_side), self.range(min_side, max_side));
        let (x, y) = (self.range(0.0, size - w), self.range(0.0, size - h));
        Xyxy::new(x, y, x + w, y + h)
    }

    /// Perturb the four edges as fractions of the original width and height.
    pub fn jitter(&mut self, b: &Xyxy, frac: f32) -> Xyxy {
        let (w, h) = (b.width(), b.height());
        Xyxy::new(
            b.x1 + self.range(-frac, frac) * w,
            b.y1 + self.range(-frac, frac) * h,
            b.x2 + self.range(-frac, frac) * w,
            b.y2 + self.range(-frac, frac) * h,
        )
    }

    /// Draw boxes before labels for each image in the requested batch.
    pub fn targets(
        &mut self,
        counts: impl IntoIterator<Item = usize>,
        nc: usize,
        size: f32,
        min_side: f32,
        max_side: f32,
    ) -> Vec<ImageTargets> {
        counts
            .into_iter()
            .map(|gts| ImageTargets {
                boxes: (0..gts).map(|_| self.bbox(size, min_side, max_side)).collect(),
                labels: (0..gts).map(|_| self.below(nc) as u32).collect(),
                weights: None,
            })
            .collect()
    }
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
