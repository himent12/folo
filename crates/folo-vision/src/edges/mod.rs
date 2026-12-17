//! Optional single-pass box localization from RGB strips around each edge.
//! Fitting and the frozen settings are described in docs/notes/box-edges.md.
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;

use folo_data::{Image, ImageMeta, Letterbox};
use rayon::prelude::*;
#[cfg(target_arch = "wasm32")]
use web_time::Instant;

use crate::{Detection, Prediction, Predictor, Result, Timing, Xyxy};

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
        let mut predictions = self.predict_batch(imgs)?;
        if !imgs.is_empty() {
            refine_batch(imgs, self.config().imgsz, &mut predictions);
        }
        Ok(predictions)
    }
}

fn refine_batch(imgs: &[Image], size: u32, predictions: &mut [Prediction]) {
    let start = Instant::now();
    if let [img] = imgs {
        refine_image(img, size, &mut predictions[0].detections);
    } else {
        predictions
            .par_iter_mut()
            .zip_eq(imgs.par_iter())
            .for_each(|(p, img)| refine_image(img, size, &mut p.detections));
    }
    let extra = crate::predict::ms(start) / imgs.len() as f64;
    for pred in predictions {
        let t = pred.timing;
        pred.timing = Timing::new(t.preprocess_ms, t.inference_ms, t.postprocess_ms + extra);
    }
}

fn refine_image(img: &Image, size: u32, dets: &mut [Detection]) {
    if !dets.iter().take(LIMIT).any(|d| d.score >= FLOOR) {
        return;
    }
    // Coordinates have already been unpadded. Omit the border here too.
    // Integer padding on a rectangular canvas does not change the resize.
    let lb = Letterbox::compute(img.width, img.height, size, size, &Default::default());
    let lb = Letterbox { out: lb.resized, pad: [0.; 2], ..lb };
    let resized;
    let rgb = if lb.orig == lb.resized {
        img
    } else {
        resized = lb.apply(img, 114);
        &resized
    };
    let canvas = Canvas::rgb(rgb);
    for (i, d) in dets.iter_mut().take(LIMIT).enumerate() {
        let bbox = Xyxy::from_array(lb.map_xyxy(d.bbox.to_array()));
        if let Some(b) = canvas.adjust(&Detection { bbox, ..*d }, i) {
            d.bbox = Xyxy::from_array(lb.unmap_xyxy(b.to_array()));
        }
    }
}

/// Validation still has the exact planar input. Keep its boxes in network
/// coordinates so scoring, samples and COCO export use the same corners.
pub(super) fn refine_planar(pixels: &[u8], size: usize, meta: &ImageMeta, dets: &mut [Detection]) {
    let canvas = Canvas::planar(pixels, size, meta);
    for (i, d) in dets.iter_mut().take(LIMIT).enumerate() {
        if let Some(b) = canvas.adjust(d, i) {
            d.bbox = b;
        }
    }
}

// A planar or interleaved grid with the real image inside integer bounds.
struct Canvas<'a> {
    pixels: &'a [u8],
    row: usize,
    pixel: usize,
    channel: usize,
    bounds: [f32; 4],
}

impl<'a> Canvas<'a> {
    fn planar(pixels: &'a [u8], size: usize, meta: &ImageMeta) -> Self {
        let [x, y] = meta.pad;
        let [w, h] = std::array::from_fn(|i| (meta.orig_size[i] as f32 * meta.ratio[i]).round());
        Self { pixels, row: size, pixel: 1, channel: size * size, bounds: [x, y, x + w, y + h] }
    }

    fn rgb(img: &'a Image) -> Self {
        Self {
            pixels: &img.data,
            row: img.width as usize * 3,
            pixel: 3,
            channel: 1,
            bounds: [0., 0., img.width as f32, img.height as f32],
        }
    }

    fn sample(&self, x: f32, y: f32) -> [f32; 3] {
        // Clamp to actual pixel centers. At the last center either fraction
        // is exactly zero, so the second tap can reuse the first address.
        let [left, top, right, bottom] = self.bounds;
        let x = (x - 0.5).clamp(left, right - 1.);
        let y = (y - 0.5).clamp(top, bottom - 1.);
        let (i, j) = (x as usize, y as usize);
        let (u, v) = (x - i as f32, y - j as f32);
        let index = j * self.row + i * self.pixel;
        let dx = if u == 0. { 0 } else { self.pixel };
        let dy = if v == 0. { 0 } else { self.row };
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
    let sample = |normal: f32, along: f32| {
        let (x, y) = if axis == 0 { (normal, along) } else { (along, normal) };
        img.sample(x, y)
    };
    let dx: [f32; STEPS] = std::array::from_fn(|j| {
        let dist = (offset(j as i32 - 9) - offset(j as i32 - 10)) * scale;
        (1. / dist.max(0.5)).sqrt()
    });
    // Per interval, accumulate contrast, relative contrast, its square,
    // luminance slope, adjacent-scan agreement and peak-normalized contrast.
    let mut strip = [[0f32; 6]; STEPS];
    let mut raw = 0.;
    let mut front = 0.;
    let mut den = 0.;
    let mut den2 = 0.;
    let mut last_along = [0f32; STEPS];
    for r in 0..ALONG {
        let at = b[perp] + span * (r as f32 + 0.5) / ALONG as f32;
        let row: [_; STEPS + 1] =
            std::array::from_fn(|j| sample(b[side] + scale * sign * offset(j as i32 - 10), at));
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
            total += diff[j];
            best = diff[j].max(best);
        }
        let mut direction = 0.;
        for (j, record) in strip.iter_mut().enumerate() {
            let v = diff[j];
            let norm = v / (total + 36.);
            let slope = color[j] / (v + 8.);
            record[0] += v;
            record[1] += norm;
            record[2] += norm * norm;
            record[3] += slope;
            if r > 0 {
                record[4] += slope * last_along[j];
            }
            record[5] += v / (best + 9.);
            last_along[j] = slope;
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
    let mass = strip.iter().map(|z| z[1]).sum::<f32>();
    out[15] = mass;
    for (j, v) in strip.into_iter().enumerate() {
        out[16 + 6 * j..22 + 6 * j].copy_from_slice(&[
            v[0].ln_1p(),
            v[1],
            v[2] * 10.,
            v[3].abs(),
            v[4],
            v[5],
        ]);
    }
    out
}
fn good(b: Xyxy) -> bool {
    b.width() >= 2. && b.height() >= 2. && b.to_array().iter().all(|x| x.is_finite())
}

fn project<const WIDTH: usize, const OUTPUT: usize>(
    x: &[f32; WIDTH],
    matrix: &[[i8; OUTPUT]; WIDTH],
    scale: &[f32; OUTPUT],
    bias: &[f32; OUTPUT],
) -> [f32; OUTPUT] {
    let mut y = [0f32; OUTPUT];
    for (value, row) in x.iter().zip(matrix) {
        for (out, q) in y.iter_mut().zip(row) {
            *out += value * f32::from(*q);
        }
    }
    std::array::from_fn(|j| {
        let a = y[j] * scale[j] + bias[j];
        a / (1.0 + (-a).exp())
    })
}

// The second layer sees this side, its opposite and the mean of the two
// perpendicular sides. All four predictions see the same initial box.
fn shifts(img: &Canvas<'_>, d: &Detection, i: usize) -> [f32; 4] {
    let first: [_; 4] = std::array::from_fn(|side| {
        let mut x = features(img, d, side, i);
        for j in 0..COLS {
            x[j] = ((x[j] - CENTER[j]) * GAIN[j]).clamp(-4., 4.);
        }
        project(&x, &SIDE, &SIDE_SCALE, &SIDE_BIAS)
    });
    std::array::from_fn(|side| {
        let mut linked = [0.; 144];
        linked[..48].copy_from_slice(&first[side]);
        linked[48..96].copy_from_slice(&first[side ^ 2]);
        for (j, val) in linked[96..].iter_mut().enumerate() {
            *val = (first[side ^ 1][j] + first[side ^ 3][j]) * 0.5;
        }
        let h = project(&linked, &BOX, &BOX_SCALE, &BOX_BIAS);
        let pred = h.iter().zip(&OUT).fold(OFFSET[0], |sum, (v, w)| sum + v * w);
        pred.clamp(-2., 2.) * (0.75 / 20.)
    })
}
