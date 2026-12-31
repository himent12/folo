//! Appearance of tracked objects: the built-in color descriptor ([`describe`]) and the average a track keeps of its
//! embeddings ([`Appearance`]).

use crate::boxes::Xyxy;

use super::frame::Pixels;
use super::gmc::AffineWarp;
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
    Ok(frame.pixels.and_then(|p| describe_crop(p, bbox)))
}

pub(super) fn describe_crop(frame: Pixels<'_>, bbox: &Xyxy) -> Option<Vec<f32>> {
    if !bbox.is_finite() {
        return None;
    }
    let b = bbox.clip(frame.width as f32, frame.height as f32);
    if b.width() < 4.0 || b.height() < 4.0 {
        return None;
    }
    // The outer tenth on the left and right is mostly background.
    let (left, across) = (b.x1 + 0.1 * b.width(), 0.8 * b.width() / COLUMNS as f32);
    let down = b.height() / (BANDS * ROWS_PER_BAND) as f32;
    let mut out = vec![0.0f32; APPEARANCE_DIM];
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
    Some(out)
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

/// `v` at unit length, or none for zeros and non-finite values.
pub(super) fn normalized(v: &[f32]) -> Option<Vec<f32>> {
    let norm = v.iter().map(|&x| x as f64 * x as f64).sum::<f64>().sqrt();
    (norm > 0.0 && norm.is_finite()).then(|| v.iter().map(|&x| (x as f64 / norm) as f32).collect())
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

/// The moving average of a track's embeddings, at unit length. Empty until the first one.
#[derive(Clone, Debug, Default)]
pub(crate) struct Appearance {
    pub(super) mean: Option<Vec<f32>>,
}

impl Memory for Appearance {
    fn warp(&mut self, _warp: &AffineWarp) {}
}

impl Appearance {
    /// Mixes in the unit vector `new`, keeping `momentum` of the average.
    pub(super) fn add(&mut self, new: &[f32], momentum: f32) {
        self.mean = match self.mean.take() {
            Some(old) if old.len() == new.len() => {
                let mixed: Vec<f32> =
                    old.iter().zip(new).map(|(&o, &n)| momentum * o + (1.0 - momentum) * n).collect();
                normalized(&mixed).or(Some(old))
            }
            _ => Some(new.to_vec()),
        };
    }
}
