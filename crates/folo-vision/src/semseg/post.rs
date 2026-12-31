//! From class logits to a class per pixel of the original image.

use folo_core::Tensor;
use folo_data::Letterbox;
use folo_data::dataset::semseg::ClassMask;
use rayon::prelude::*;

use crate::error::{Error, Result};
use crate::task_head::host_f32;

/// Between which two of `n` logits each of `size` image pixels lies on one axis, and how far towards the second.
/// `to_logits` maps an image coordinate to a logit coordinate.
fn neighbors(size: usize, n: usize, to_logits: impl Fn(f32) -> f32) -> Vec<(usize, usize, f32)> {
    let last = n - 1;
    let place = |i: usize| {
        let at = (to_logits(i as f32 + 0.5) - 0.5).clamp(0.0, last as f32);
        let first = at as usize;
        (first, (first + 1).min(last), at - first as f32)
    };
    (0..size).map(place).collect()
}

/// The most likely class of every pixel of the original images, given the logits `[B, C, h, w]` of their letterboxed
/// versions. Logits between two centers are interpolated. The first of equal classes wins.
pub fn class_masks(logits: &Tensor, letterboxes: &[Letterbox]) -> Result<Vec<ClassMask>> {
    let [b, nc, h, w] = logits.dims()[..] else {
        return Err(Error::Config(format!(
            "class_masks: logits must be [B, C, h, w], got {}",
            logits.shape()
        )));
    };
    config_error_if!(
        b != letterboxes.len() || nc == 0 || nc > 256 || h * w == 0,
        "class_masks: logits {} for {} images",
        logits.shape(),
        letterboxes.len()
    );
    let usable = |lb: &Letterbox| {
        lb.out.iter().all(|v| *v > 0)
            && lb.ratio.iter().all(|v| v.is_finite() && *v > 0.0)
            && lb.pad.iter().all(|v| v.is_finite())
            && (lb.orig[0] as usize).checked_mul(lb.orig[1] as usize).is_some()
    };
    if let Some(lb) = letterboxes.iter().find(|lb| !usable(lb)) {
        return Err(Error::Config(format!("class_masks: {lb:?} places no image in the input")));
    }
    let host = host_f32(logits)?;
    let plane = nc * h * w;
    let mask = |(image, lb): (usize, &Letterbox)| {
        let logits = &host[image * plane..][..plane];
        let [iw, ih] = lb.orig.map(|v| v as usize);
        let axis = |axis: usize, size, n: usize| {
            let scale = n as f32 / lb.out[axis] as f32;
            neighbors(size, n, |v| (v * lb.ratio[axis] + lb.pad[axis]) * scale)
        };
        let (columns, rows) = (axis(0, iw, w), axis(1, ih, h));
        let mut out = vec![0u8; iw * ih];
        let init = || (vec![0.0f32; w], vec![0.0f32; iw]);
        out.par_chunks_mut(iw.max(1)).zip(&rows).for_each_init(init, |(coarse, best), (out, row)| {
            let &(top, bottom, ty) = row;
            best.fill(f32::NEG_INFINITY);
            for (c, logits) in logits.chunks_exact(h * w).enumerate() {
                for ((o, a), b) in coarse.iter_mut().zip(&logits[top * w..]).zip(&logits[bottom * w..]) {
                    *o = a + (b - a) * ty;
                }
                for ((&(left, right, tx), best), out) in columns.iter().zip(&mut *best).zip(&mut *out) {
                    let v = coarse[left] + (coarse[right] - coarse[left]) * tx;
                    if v > *best {
                        *best = v;
                        *out = c as u8;
                    }
                }
            }
        });
        Ok(ClassMask::from_raw(iw, ih, out)?)
    };
    letterboxes.iter().enumerate().map(mask).collect()
}
