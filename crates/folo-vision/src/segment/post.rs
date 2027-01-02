//! From network outputs to masks in the original image.

use folo_core::{Tensor, no_grad};
use folo_data::Letterbox;
use folo_data::dataset::seg::BitMask;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::SegOutput;
use super::outline::mask_polygons;
use crate::error::{Error, Result};
use crate::nms::{Detection, NmsConfig};
use crate::task_head::{gather_anchors, host_f32, select, to_image};

pub_structs! {
    /// Post-processing settings.
    #[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
    #[serde(default)]
    pub struct SegPredictConfig {
        pub nms: NmsConfig => "Thresholds and NMS. Box fusion, score rules and soft NMS are not supported.",
        pub mask_threshold: f32 => "A pixel belongs to the object when its probability is above this.",
        pub probs: bool => "Also return the probabilities ([`SegDetection::probs`]).",
        pub polygons: bool => "Also return outlines ([`SegDetection::polygons`]).",
    }

    /// A detected object with its mask, in pixels of the original image.
    #[derive(Clone, Debug, PartialEq)]
    pub struct SegDetection {
        pub detection: Detection => "Box, score and class.",
        pub mask: BitMask => "The object's pixels. The mask has the size of the image and is empty outside the box.",
        pub probs: Option<Vec<f32>> => "Row-major mask probabilities of the whole image, 0 outside the box.",
        pub polygons: Option<Vec<Vec<[f32; 2]>>> => "The mask's outlines, largest first ([`mask_polygons`]).",
    }
}

impl_default!(SegPredictConfig {
    nms: NmsConfig::default(),
    mask_threshold: 0.5,
    probs: false,
    polygons: false
});

/// Where a pixel samples the prototypes along one axis: two neighbours and the weight of the second.
struct Sample {
    lo: usize,
    hi: usize,
    t: f32,
}

/// The pixels with centres in `lo..hi`, and their samples in a prototype axis of `size` cells that covers `out` input
/// pixels.
fn samples(
    [lo, hi]: [f32; 2],
    limit: u32,
    [ratio, pad, out]: [f32; 3],
    size: usize,
) -> (std::ops::Range<usize>, Vec<Sample>) {
    let first = |v: f32| (v - 0.5).ceil().clamp(0.0, limit as f32) as usize;
    let range = first(lo)..first(hi).max(first(lo));
    let of = |i: usize| {
        let input = (i as f32 + 0.5) * ratio + pad;
        let u = (input * size as f32 / out - 0.5).clamp(0.0, (size - 1) as f32);
        let lo = u as usize;
        Sample { lo, hi: (lo + 1).min(size - 1), t: u - lo as f32 }
    };
    (range.clone(), range.map(of).collect())
}

/// The mask of one detection. `protos` is `[M, H, W]`.
pub(super) fn mask_of(
    d: &Detection,
    coef: &[f32],
    protos: &[f32],
    [ph, pw]: [usize; 2],
    lb: &Letterbox,
    cfg: &SegPredictConfig,
) -> SegDetection {
    let [w, h] = lb.orig;
    let (width, height) = (w as usize, h as usize);
    let detection = to_image(d, lb);
    let b = &detection.bbox;
    let axis = |i: usize| [lb.ratio[i], lb.pad[i], lb.out[i] as f32];
    let (cols, xs) = samples([b.x1, b.x2], w, axis(0), pw);
    let (rows, ys) = samples([b.y1, b.y2], h, axis(1), ph);
    let mut mask = BitMask::new(width, height);
    let mut probs = cfg.probs.then(|| vec![0.0f32; width * height]);
    if let (Some(x0), Some(x1), Some(y0), Some(y1)) = (xs.first(), xs.last(), ys.first(), ys.last()) {
        // The prototype cells the box needs.
        let (u0, u1, v0, v1) = (x0.lo, x1.hi + 1, y0.lo, y1.hi + 1);
        let cells = u1 - u0;
        let mut patch = vec![0.0f32; cells * (v1 - v0)];
        for (&c, proto) in coef.iter().zip(protos.chunks_exact(ph * pw)) {
            for (v, row) in (v0..v1).zip(patch.chunks_exact_mut(cells)) {
                for (z, &p) in row.iter_mut().zip(&proto[v * pw + u0..v * pw + u1]) {
                    *z += c * p;
                }
            }
        }
        patch.iter_mut().for_each(|z| *z = 1.0 / (1.0 + (-*z).exp()));
        let mut line = vec![0.0f32; cells];
        for (y, s) in rows.zip(&ys) {
            let row = |v: usize| &patch[(v - v0) * cells..][..cells];
            for (out, (a, b)) in line.iter_mut().zip(row(s.lo).iter().zip(row(s.hi))) {
                *out = a + (b - a) * s.t;
            }
            let mut start = None;
            for (x, s) in cols.clone().zip(&xs) {
                let (a, b) = (line[s.lo - u0], line[s.hi - u0]);
                let p = a + (b - a) * s.t;
                if let Some(probs) = &mut probs {
                    probs[y * width + x] = p;
                }
                match (p > cfg.mask_threshold, start) {
                    (true, None) => start = Some(x),
                    (false, Some(from)) => {
                        mask.fill_span(y, from, x);
                        start = None;
                    }
                    _ => {}
                }
            }
            if let Some(from) = start {
                mask.fill_span(y, from, cols.end);
            }
        }
    }
    let polygons = cfg.polygons.then(|| mask_polygons(&mask));
    SegDetection { detection, mask, probs, polygons }
}

/// The objects in each image of a batch, best first. `letterboxes` tells how each image was fitted into the input.
///
/// A mask is the sigmoid of coefficients times prototypes. Every image pixel whose centre lies in the detected box
/// takes the bilinear interpolation of that at its place in the prototypes, in one step from prototype to image
/// resolution.
pub fn postprocess(
    out: &SegOutput,
    letterboxes: &[Letterbox],
    cfg: &SegPredictConfig,
) -> Result<Vec<Vec<SegDetection>>> {
    let mut found = Vec::with_capacity(letterboxes.len());
    postprocess_each(out, letterboxes, cfg, |_, objects| found.push(objects))?;
    Ok(found)
}

/// Gives `f` the objects of one image after the other, as in [`postprocess`]. Masks have the size of the image, so 300
/// of them can take half a gigabyte. This way, those of one image are gone before the next one's are made.
pub(super) fn postprocess_each(
    out: &SegOutput,
    letterboxes: &[Letterbox],
    cfg: &SegPredictConfig,
    mut f: impl FnMut(usize, Vec<SegDetection>),
) -> Result<()> {
    let _g = no_grad();
    let batch = out.detect.head.batch();
    config_error_if!(letterboxes.len() != batch, "{} letterboxes for {batch} images", letterboxes.len());
    config_error_if!(
        !(0.0..=1.0).contains(&cfg.mask_threshold),
        "mask_threshold must be in [0, 1], got {}",
        cfg.mask_threshold
    );
    let &[b, m, ph, pw] = out.protos.dims() else {
        return Err(Error::Config(format!("prototypes have shape {}", out.protos.shape())));
    };
    config_error_if!(
        b != batch || m * ph * pw == 0 || out.coef_raw.dims() != [b, m, out.detect.head.num_anchors()],
        "prototypes {} and coefficients {} do not fit {batch} images",
        out.protos.shape(),
        out.coef_raw.shape()
    );
    let selected = select(&out.detect, &cfg.nms)?;
    let (image, anchor): (Vec<u32>, Vec<u32>) =
        selected.iter().enumerate().flat_map(|(i, s)| s.iter().map(move |s| (i as u32, s.anchor))).unzip();
    if image.is_empty() {
        (0..batch).for_each(|i| f(i, Vec::new()));
        return Ok(());
    }
    let coefs: Tensor = gather_anchors(&out.coef_raw, &image, &anchor, out.detect.head.num_anchors())?;
    let (coefs, protos) = (host_f32(&coefs)?, host_f32(&out.protos)?);
    let mut coefs = &coefs[..];
    for (i, selected) in selected.iter().enumerate() {
        let (own, rest) = coefs.split_at(selected.len() * m);
        let protos = &protos[i * m * ph * pw..][..m * ph * pw];
        let objects = selected
            .par_iter()
            .zip(own.par_chunks_exact(m))
            .map(|(s, coef)| mask_of(&s.detection, coef, protos, [ph, pw], &letterboxes[i], cfg))
            .collect();
        f(i, objects);
        coefs = rest;
    }
    Ok(())
}
