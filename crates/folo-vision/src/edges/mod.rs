//! Optional single-pass box localization from RGB strips around each edge.
//! Fitting and the frozen settings are described in docs/notes/box-edges.md.
use folo_data::{Image, ImageMeta, Letterbox};
use rayon::prelude::*;

use crate::{Detection, Prediction, Predictor, Result, Xyxy};

mod weights;
use weights::*;

#[cfg(all(test, not(target_arch = "wasm32")))]
mod fit;
#[cfg(test)]
mod tests;

const STEPS: usize = 20;
const ALONG: usize = 16;
const COLS: usize = 16 + 6 * STEPS;
const LIMIT: usize = 32;
const FLOOR: f32 = 0.02;

impl Predictor {
    /// Run one prediction and use local RGB contrast to refine up to 32 boxes.
    /// This keeps the detector's scores, classes and ordering. The adjustment
    /// runs on the host and is included in postprocessing time. It was fitted
    /// on COCO with 640-pixel Nano detections, SEBF and DFL-Rank.
    pub fn predict_refined_edges(&self, img: &Image) -> Result<Prediction> {
        Ok(self.predict_batch_refined_edges(std::slice::from_ref(img))?.pop().expect("one image"))
    }

    /// Like [`Self::predict_refined_edges`] for a batch, in input order.
    /// Uses the same canvas selection and memory limits as [`Self::predict_batch`].
    pub fn predict_batch_refined_edges(&self, imgs: &[Image]) -> Result<Vec<Prediction>> {
        self.predict_images(imgs, true)
    }
}

pub(super) fn refine_batch(imgs: &[&Image], boxes: &[Letterbox], dets: &mut [Vec<Detection>]) {
    if let [img] = imgs {
        refine_image(img, &boxes[0], &mut dets[0]);
    } else {
        dets.par_iter_mut().zip_eq(imgs).zip_eq(boxes).for_each(|((ds, img), lb)| refine_image(img, lb, ds));
    }
}

fn refine_image(img: &Image, lb: &Letterbox, dets: &mut [Detection]) {
    if !dets.iter().take(LIMIT).any(|d| d.score >= FLOOR) {
        return;
    }
    // Recreate only the visible pixels. Keep the original canvas coordinates
    // through the two-pixel cutoff, exactly as in validation.
    let resized;
    let rgb = if lb.orig == lb.resized {
        img
    } else {
        resized = Letterbox { out: lb.resized, pad: [0.; 2], ..*lb }.apply(img, 114);
        &resized
    };
    refine(&Canvas::rgb(rgb, lb.pad), dets);
}

/// Validation still has the exact planar input. Keep its boxes in network
/// coordinates so scoring, samples and COCO export use the same corners.
pub(super) fn refine_planar(pixels: &[u8], width: usize, meta: &ImageMeta, dets: &mut [Detection]) {
    refine(&Canvas::planar(pixels, width, meta), dets);
}

fn refine(canvas: &Canvas<'_>, dets: &mut [Detection]) {
    for (i, d) in dets.iter_mut().take(LIMIT).enumerate() {
        if let Some(b) = canvas.adjust(d, i) {
            d.bbox = b;
        }
    }
}

// A strip uses each normal position on all 16 scans, and each tangential
// position for all 21 samples. Split the bilinear address calculation by axis.
#[derive(Clone, Copy)]
struct Tap {
    index: usize,
    delta: usize,
    fraction: f32,
}

// A planar or interleaved grid with the real image inside integer bounds.
struct Canvas<'a> {
    pixels: &'a [u8],
    row: usize,
    pixel: usize,
    channel: usize,
    origin: usize,
    bounds: [f32; 4],
}

impl<'a> Canvas<'a> {
    fn planar(pixels: &'a [u8], width: usize, meta: &ImageMeta) -> Self {
        let [x, y] = meta.pad;
        let [w, h] = std::array::from_fn(|i| (meta.orig_size[i] as f32 * meta.ratio[i]).round());
        Self {
            pixels,
            row: width,
            pixel: 1,
            channel: pixels.len() / 3,
            origin: 0,
            bounds: [x, y, x + w, y + h],
        }
    }

    fn rgb(img: &'a Image, [x, y]: [f32; 2]) -> Self {
        Self {
            pixels: &img.data,
            row: img.width as usize * 3,
            pixel: 3,
            channel: 1,
            origin: (y as usize * img.width as usize + x as usize) * 3,
            bounds: [x, y, x + img.width as f32, y + img.height as f32],
        }
    }

    fn tap(&self, at: f32, axis: usize) -> Tap {
        // Clamp to the real image, even in a padded canvas. At the
        // final pixel the second tap has zero weight and can alias it.
        let v = (at - 0.5).clamp(self.bounds[axis], self.bounds[axis + 2] - 1.);
        let pos = v as usize;
        let fraction = v - pos as f32;
        let stride = if axis == 0 { self.pixel } else { self.row };
        Tap { index: pos * stride, delta: if fraction == 0. { 0 } else { stride }, fraction }
    }

    fn sample(&self, x: Tap, y: Tap) -> [f32; 3] {
        let index = y.index + x.index - self.origin;
        let (dx, dy) = (x.delta, y.delta);
        let (u, v) = (x.fraction, y.fraction);
        std::array::from_fn(|k| {
            let p = index + k * self.channel;
            let lerp = |n: usize| (1. - u) * f32::from(self.pixels[n]) + u * f32::from(self.pixels[n + dx]);
            (1. - v) * lerp(p) + v * lerp(p + dy)
        })
    }

    fn adjust(&self, d: &Detection, rank: usize) -> Option<Xyxy> {
        if !(FLOOR..=1.).contains(&d.score) || !good(d.bbox) {
            return None;
        }
        let b = d.bbox.to_array();
        let x = std::array::from_fn(|i| b[i].clamp(self.bounds[i % 2], self.bounds[i % 2 + 2]));
        let bbox = Xyxy::from_array(x);
        if !good(bbox) {
            return None;
        }
        let delta = shifts(self, &Detection { bbox, ..*d }, rank);
        let next = Xyxy::from_array(std::array::from_fn(|i| {
            let axis = i % 2;
            let len = x[axis + 2] - x[axis];
            let shift = (delta[i] * normal(len)).clamp(-0.15 * len, 0.15 * len);
            (x[i] + if i < 2 { -shift } else { shift }).clamp(self.bounds[axis], self.bounds[axis + 2])
        }));
        (next.area() > 0.).then_some(next)
    }
}

fn offset(t: i32) -> f32 {
    let x = t as f32;
    x * (0.008 + 0.00095 * x.abs())
}
fn normal(width: f32) -> f32 {
    width.clamp(32., 200.)
}

// Orient every strip from inside to outside. Each of 16 parallel scans
// straddles the edge at the midpoint of a different tangential interval.
fn features(img: &Canvas<'_>, d: &Detection, side: usize, rank: usize) -> [f32; COLS] {
    let bound = img.bounds;
    let b = d.bbox.to_array();
    let axis = side % 2;
    let perp = 1 - axis;
    let width = b[axis + 2] - b[axis];
    let span = b[perp + 2] - b[perp];
    let sign = if side < 2 { -1. } else { 1. };
    let scale = normal(width);
    let near = (bound[side] - b[side]) * sign;
    let other = ((bound[axis] + bound[axis + 2] - b[axis] - b[axis + 2]) * 0.5).abs();
    let mut out = [0f32; COLS];
    let s = d.score.clamp(0.0001, 0.9999);
    out[..12].copy_from_slice(&[
        s,
        (s / (1. - s)).ln(),
        axis as f32,
        if axis == 1 { sign } else { 0. },
        width.ln(),
        span.ln(),
        (width / span).ln(),
        (near / scale).clamp(0., 0.25),
        near.max(0.).ln_1p(),
        other / 320.,
        (rank as f32).ln_1p(),
        scale / width,
    ]);
    let taps: [_; STEPS + 1] =
        std::array::from_fn(|j| img.tap(b[side] + scale * sign * offset(j as i32 - 10), axis));
    let dx: [f32; STEPS] = std::array::from_fn(|j| {
        let dist = (offset(j as i32 - 9) - offset(j as i32 - 10)) * scale;
        (1. / dist.max(0.5)).sqrt()
    });
    // Per interval, accumulate contrast, relative contrast, its square,
    // luminance slope, adjacent-scan agreement and peak-normalized contrast.
    let [mut contrast, mut relative, mut squared, mut slope_sum, mut agreement, mut peak] =
        [[0f32; STEPS]; 6];
    let mut raw = 0.;
    let mut front = 0.;
    let mut den = 0.;
    let mut den2 = 0.;
    let mut last_along = [0f32; STEPS];
    for r in 0..ALONG {
        let at = b[perp] + span * (r as f32 + 0.5) / ALONG as f32;
        let along = img.tap(at, perp);
        // Interpolate along x first on both orientations.
        let row =
            if axis == 0 { taps.map(|x| img.sample(x, along)) } else { taps.map(|y| img.sample(along, y)) };
        let mut diff = [0f32; STEPS];
        let mut color = [0f32; STEPS];
        let mut total = 0.;
        let mut best = 0.;
        for j in 0..STEPS {
            let p = row[j];
            let q = row[j + 1];
            let factor = dx[j];
            let strength = ((p[0] - q[0]).abs() + (p[1] - q[1]).abs() + (p[2] - q[2]).abs()) * (1. / 3.);
            diff[j] = strength * factor;
            color[j] = ((p[0] - q[0]) + (p[1] - q[1]) * 2. + (p[2] - q[2])) * 0.25 * factor;
        }
        // Preserve left-to-right sums. Keeping the reductions separate
        // lets the compiler vectorize arithmetic across positions.
        for &v in &diff {
            total += v;
            best = v.max(best);
        }
        let mut direction = 0.;
        for j in 0..STEPS {
            let v = diff[j];
            let norm = v / (total + 36.);
            let slope = color[j] / (v + 8.);
            contrast[j] += v;
            relative[j] += norm;
            squared[j] += norm * norm;
            slope_sum[j] += slope;
            if r > 0 {
                agreement[j] += slope * last_along[j];
            }
            peak[j] += v / (best + 9.);
            last_along[j] = slope;
        }
        for j in 0..STEPS {
            let v = diff[j];
            raw += v;
            front += if j < STEPS / 2 { v } else { -v };
            direction += color[j];
        }
        den += total;
        den2 += direction.abs();
    }
    out[12] = (raw / ALONG as f32).ln_1p();
    out[13] = front / (raw + 128.);
    out[14] = den2 / (den + 128.);
    let mass = relative.iter().sum::<f32>();
    out[15] = mass;
    for j in 0..STEPS {
        out[16 + 6 * j..22 + 6 * j].copy_from_slice(&[
            contrast[j].ln_1p(),
            relative[j],
            squared[j] * 10.,
            slope_sum[j].abs(),
            agreement[j],
            peak[j],
        ]);
    }
    out
}
fn good(b: Xyxy) -> bool {
    b.width() >= 2. && b.height() >= 2. && b.to_array().iter().all(|x| x.is_finite())
}

// One read and conversion per coefficient for all four sides.
fn project<const WIDTH: usize, const OUTPUT: usize>(
    x: &[[f32; WIDTH]; 4],
    matrix: &[[i8; OUTPUT]; WIDTH],
    scale: &[f32; OUTPUT],
    bias: &[f32; OUTPUT],
) -> [[f32; OUTPUT]; 4] {
    let mut y = [[0f32; OUTPUT]; 4];
    for (k, row) in matrix.iter().enumerate() {
        for (j, &q) in row.iter().enumerate() {
            let w = f32::from(q);
            for i in 0..4 {
                y[i][j] += x[i][k] * w;
            }
        }
    }
    y.map(|row| {
        std::array::from_fn(|j| {
            let a = row[j] * scale[j] + bias[j];
            a / (1.0 + (-a).exp())
        })
    })
}

// The second layer sees this side, its opposite and the mean of the two
// perpendicular sides. All four predictions see the same initial box.
fn shifts(img: &Canvas<'_>, d: &Detection, i: usize) -> [f32; 4] {
    let x = std::array::from_fn(|side| {
        let mut x = features(img, d, side, i);
        for j in 0..COLS {
            x[j] = ((x[j] - CENTER[j]) * GAIN[j]).clamp(-4., 4.);
        }
        x
    });
    let first = project(&x, &SIDE, &SIDE_SCALE, &SIDE_BIAS);
    let linked = std::array::from_fn(|side| {
        let mut row = [0.; 144];
        row[..48].copy_from_slice(&first[side]);
        row[48..96].copy_from_slice(&first[side ^ 2]);
        for (j, val) in row[96..].iter_mut().enumerate() {
            *val = (first[side ^ 1][j] + first[side ^ 3][j]) * 0.5;
        }
        row
    });
    project(&linked, &BOX, &BOX_SCALE, &BOX_BIAS).map(|h| {
        let pred = h.iter().zip(&OUT).fold(OFFSET[0], |sum, (v, w)| sum + v * w);
        pred.clamp(-2., 2.) * (0.75 / 20.)
    })
}
