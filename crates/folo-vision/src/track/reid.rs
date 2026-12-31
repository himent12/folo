//! Appearance of tracked objects: the built-in color descriptor ([`describe`]), the embeddings of a frame's detections
//! ([`Embeddings`]), and the average a track keeps of its own ([`Appearance`]).

use crate::boxes::Xyxy;

use super::frame::Pixels;
use super::kalman::BoxFilter;
use super::store::Memory;

/// Horizontal bands of a crop, top to bottom, so a red shirt over blue jeans differs from the reverse.
const BANDS: usize = 4;
const HUES: usize = 12;
const GRAYS: usize = 5;
const BINS: usize = HUES + GRAYS;
/// Values in a built-in descriptor.
pub const APPEARANCE_DIM: usize = BANDS * BINS;
/// Samples across a crop, and down each band.
const COLUMNS: usize = 16;
const ROWS_PER_BAND: usize = 8;

/// Unit-length color descriptor of the object in `bbox`, or none if less than 4 pixels of a side are in the picture.
///
/// Each of four horizontal bands has a soft histogram of hue for colorful pixels and of brightness for gray ones. The
/// values are square roots of the shares, so the dot product of two descriptors is the mean Bhattacharyya
/// coefficient of their bands: `1` for the same colors in the same places, `0` for none in common. It tells apart
/// objects of different colors, not two people in the same uniform.
pub fn describe(width: u32, height: u32, rgb: &[u8], bbox: &Xyxy) -> crate::Result<Option<Vec<f32>>> {
    let frame = super::FrameContext::new().with_rgb(width, height, rgb)?;
    let mut out = vec![0.0; APPEARANCE_DIM];
    let seen = frame.pixels.is_some_and(|p| describe_into(p, bbox, &mut out));
    Ok(seen.then_some(out))
}

/// [`describe`] into `out`, which holds [`APPEARANCE_DIM`] zeros. False if there is no descriptor.
pub(super) fn describe_into(frame: Pixels<'_>, bbox: &Xyxy, out: &mut [f32]) -> bool {
    if !bbox.is_finite() {
        return false;
    }
    let b = bbox.clip(frame.width as f32, frame.height as f32);
    if b.width() < 4.0 || b.height() < 4.0 {
        return false;
    }
    // The outer tenth on the left and right is mostly background.
    let (left, across) = (b.x1 + 0.1 * b.width(), 0.8 * b.width() / COLUMNS as f32);
    let down = b.height() / (BANDS * ROWS_PER_BAND) as f32;
    for (band, bins) in out.as_chunks_mut::<BINS>().0.iter_mut().enumerate() {
        for row in 0..ROWS_PER_BAND {
            let y = b.y1 + ((band * ROWS_PER_BAND + row) as f32 + 0.5) * down;
            let line = (y as usize).min(frame.height - 1) * frame.width;
            for column in 0..COLUMNS {
                let x = left + (column as f32 + 0.5) * across;
                let i = (line + (x as usize).min(frame.width - 1)) * 3;
                add_pixel(bins, [frame.data[i], frame.data[i + 1], frame.data[i + 2]]);
            }
        }
        let share = 1.0 / (BANDS * ROWS_PER_BAND * COLUMNS) as f32;
        for v in bins {
            *v = (*v * share).sqrt();
        }
    }
    true
}

/// [`describe_into`] for a rotated box `[cx, cy, w, h, angle]`. Its bands are nested frames of equal area, from the
/// middle to the edge, because a rotated box has no top: turned by a half or a quarter, it is the same box. None if
/// less than half of the box is in the picture.
pub(super) fn describe_turned_into(
    frame: Pixels<'_>,
    [cx, cy, w, h, angle]: [f64; 5],
    out: &mut [f32],
) -> bool {
    /// Samples along each side.
    const SIDE: usize = 24;
    if w < 4.0 || h < 4.0 {
        return false;
    }
    let (s, c) = angle.sin_cos();
    // From -1 to 1 between the edges, of which the outer tenth is mostly background.
    let at = |i: usize| 0.9 * ((2 * i + 1) as f64 / SIDE as f64 - 1.0);
    let mut seen = [0usize; BANDS];
    for (u, v) in (0..SIDE * SIDE).map(|i| (at(i % SIDE), at(i / SIDE))) {
        let (along, across) = (0.5 * w * u, 0.5 * h * v);
        let (x, y) = (cx + along * c - across * s, cy + along * s + across * c);
        if x >= 0.0 && y >= 0.0 && x < frame.width as f64 && y < frame.height as f64 {
            let edge = u.abs().max(v.abs()) / 0.9;
            let band = ((edge * edge * BANDS as f64) as usize).min(BANDS - 1);
            let i = (y as usize * frame.width + x as usize) * 3;
            add_pixel(&mut out[band * BINS..][..BINS], [frame.data[i], frame.data[i + 1], frame.data[i + 2]]);
            seen[band] += 1;
        }
    }
    if 2 * seen.iter().sum::<usize>() < SIDE * SIDE {
        return false;
    }
    let bands = seen.iter().filter(|&&n| n > 0).count();
    for (bins, n) in out.as_chunks_mut::<BINS>().0.iter_mut().zip(seen) {
        for v in bins {
            *v = (*v / (bands * n.max(1)) as f32).sqrt();
        }
    }
    true
}

/// Adds a total weight of one, split between neighboring bins so a small change of color moves little of it.
fn add_pixel(bins: &mut [f32], rgb: [u8; 3]) {
    let [r, g, b] = rgb.map(|v| v as f32);
    let (max, min) = (r.max(g).max(b), r.min(g).min(b));
    let chroma = max - min;
    // Dark and pale pixels have a hue made of noise. From a chroma of 16 to 64 the hue takes over.
    let colorful = ((chroma - 16.0) / 48.0).clamp(0.0, 1.0);
    if colorful > 0.0 {
        let sector = if max == r {
            (g - b) / chroma
        } else if max == g {
            2.0 + (b - r) / chroma
        } else {
            4.0 + (r - g) / chroma
        };
        let at = sector.rem_euclid(6.0) * (HUES as f32 / 6.0);
        let (low, part) = (at as usize % HUES, at.fract());
        bins[low] += colorful * (1.0 - part);
        bins[(low + 1) % HUES] += colorful * part;
    }
    let at = max / 255.0 * (GRAYS - 1) as f32;
    let (low, part) = ((at as usize).min(GRAYS - 2), at - (at as usize).min(GRAYS - 2) as f32);
    bins[HUES + low] += (1.0 - colorful) * (1.0 - part);
    bins[HUES + low + 1] += (1.0 - colorful) * part;
}

/// Writes `v` at unit length to `out`. False for zeros and non-finite values.
pub(super) fn normalize_into(v: &[f32], out: &mut [f32]) -> bool {
    let norm = v.iter().map(|&x| x as f64 * x as f64).sum::<f64>().sqrt();
    let usable = norm > 0.0 && norm.is_finite();
    if usable {
        for (o, &x) in out.iter_mut().zip(v) {
            *o = (x as f64 / norm) as f32;
        }
    }
    usable
}

/// `1 - cosine` of two unit vectors, from 0 to 2. None if their lengths differ.
pub(super) fn cosine_distance(a: &[f32], b: &[f32]) -> Option<f32> {
    if a.len() != b.len() {
        return None;
    }
    // Eight running sums vectorize. A single one may not.
    let mut sums = [0.0f32; 8];
    let ((ac, a_rest), (bc, b_rest)) = (a.as_chunks::<8>(), b.as_chunks::<8>());
    let rest: f32 = a_rest.iter().zip(b_rest).map(|(x, y)| x * y).sum();
    for (x, y) in ac.iter().zip(bc) {
        for i in 0..8 {
            sums[i] += x[i] * y[i];
        }
    }
    Some((1.0 - sums.iter().sum::<f32>() - rest).clamp(0.0, 2.0))
}

/// One frame's embeddings at unit length, by detection. The buffers are kept from frame to frame.
#[derive(Clone, Debug, Default)]
pub(super) struct Embeddings {
    dim: usize,
    values: Vec<f32>,
    known: Vec<bool>,
}

impl Embeddings {
    /// Forgets the last frame. The next embeddings have `dim` values each.
    pub(super) fn clear(&mut self, dim: usize) {
        self.dim = dim;
        self.values.clear();
        self.known.clear();
    }

    /// Adds the next detection. `fill` gets zeros to write to, and returns whether there is an embedding.
    pub(super) fn push(&mut self, fill: impl FnOnce(&mut [f32]) -> bool) {
        let from = self.values.len();
        self.values.resize(from + self.dim, 0.0);
        self.known.push(fill(&mut self.values[from..]));
    }

    pub(super) fn is_empty(&self) -> bool {
        self.known.is_empty()
    }

    pub(super) fn get(&self, detection: usize) -> Option<&[f32]> {
        let known = *self.known.get(detection)?;
        known.then(|| &self.values[detection * self.dim..][..self.dim])
    }
}

/// The moving average of a track's embeddings, at unit length. Empty until the first one.
#[derive(Clone, Debug, Default)]
pub(crate) struct Appearance {
    pub(super) mean: Vec<f32>,
}

impl<F: BoxFilter> Memory<F> for Appearance {}

impl Appearance {
    /// Mixes in the unit vector `new`, keeping `momentum` of the average. One of another length replaces it.
    pub(super) fn add(&mut self, new: &[f32], momentum: f32) {
        if self.mean.len() != new.len() {
            self.mean.clear();
            self.mean.extend_from_slice(new);
            return;
        }
        let mix = |old: f32, new: f32| (momentum * old + (1.0 - momentum) * new) as f64;
        let norm = self.mean.iter().zip(new).map(|(&o, &n)| mix(o, n).powi(2)).sum::<f64>().sqrt();
        // Opposite vectors can cancel out. Then the average stays.
        if norm > 0.0 && norm.is_finite() {
            for (o, &n) in self.mean.iter_mut().zip(new) {
                *o = (mix(*o, n) / norm) as f32;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::f64::consts::FRAC_PI_2;

    use super::*;

    #[test]
    fn a_rotated_box_looks_the_same_in_every_description() {
        // Red in the middle, blue around it, and a different color outside.
        let (at, (width, height)) = ([70.0, 60.0, 60.0, 30.0, 0.6], (140usize, 120usize));
        let [cx, cy, w, h, angle] = at;
        let (s, c) = f64::sin_cos(angle);
        let paint = |middle: [u8; 3], edge: [u8; 3]| -> Vec<u8> {
            let color = |i: usize| {
                let (x, y) = ((i % width) as f64 + 0.5 - cx, (i / width) as f64 + 0.5 - cy);
                let side = ((x * c + y * s).abs() / (0.5 * w)).max((y * c - x * s).abs() / (0.5 * h));
                if side > 1.0 {
                    [40, 200, 40]
                } else if side > 0.7 {
                    edge
                } else {
                    middle
                }
            };
            (0..width * height).flat_map(color).collect()
        };
        let look = |data: &[u8], at: [f64; 5]| {
            let mut out = vec![0.0; APPEARANCE_DIM];
            describe_turned_into(Pixels { data, width, height }, at, &mut out).then_some(out)
        };
        let (red, blue) = ([210, 30, 30], [30, 50, 210]);
        let (picture, reverse) = (paint(red, blue), paint(blue, red));
        let first = look(&picture, at).unwrap();
        assert!((first.iter().map(|v| v * v).sum::<f32>() - 1.0).abs() < 1e-5);
        for quarters in [-2, -1, 1, 2, 3] {
            let (w, h) = if quarters % 2 == 0 { (w, h) } else { (h, w) };
            let other = look(&picture, [cx, cy, w, h, angle + quarters as f64 * FRAC_PI_2]).unwrap();
            assert!(cosine_distance(&first, &other).unwrap() < 0.02);
        }
        assert!(cosine_distance(&first, &look(&reverse, at).unwrap()).unwrap() > 0.5);

        // Partly outside, mostly outside, and too small.
        let part = look(&picture, [cx, 112.0, w, h, 0.0]).unwrap();
        assert!((part.iter().map(|v| v * v).sum::<f32>() - 1.0).abs() < 1e-5);
        assert!(
            look(&picture, [cx, 125.0, w, h, 0.0]).is_none()
                && look(&picture, [cx, cy, w, 3.0, 0.0]).is_none()
        );
    }
}
