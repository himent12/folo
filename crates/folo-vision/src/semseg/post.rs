//! From class logits to a class per pixel of the original image.
//!
//! A pixel takes the class with the largest interpolated logit. Four logits around a cell of many pixels decide all of
//! them, and an interpolated value lies between its corners. So most of the work can be left out without changing a
//! single pixel:
//!
//! - One class that leads at all four corners has the whole cell. That settles nearly everything inside objects.
//! - Elsewhere, the best class of a pixel is at least as good as the mean of the classes that win at the corners. A class
//!   below that mean at every corner cannot win, which leaves two or three of them in most cells.
//!
//! Both comparisons keep a [`margin`] for the rounding of the interpolation. An image with fewer pixels than logits has
//! too few pixels per cell for this to pay off, and gets every class at every pixel.
//!
//! The size of a mask is up to the caller. So everything with a length in pixels is allocated with a check: without one,
//! a mask that memory cannot hold would end the program, and in a browser the module. The size of everything else depends
//! only on the logits, which are in memory already.

use std::ops::Range;

use bytemuck::Zeroable;
use folo_core::{DType, Device, Tensor};
use folo_data::Letterbox;
use folo_data::dataset::semseg::ClassMask;
use rayon::prelude::*;

use crate::error::{Error, Result};
use crate::loss::assignment::all_finite;

/// `len` zeros, or `None` when memory cannot hold them.
fn zeros<T: Zeroable>(len: usize) -> Option<Vec<T>> {
    bytemuck::try_zeroed_slice_box(len).ok().map(Vec::from)
}

/// Pixels that are interpolated together, for the compiler to use vector instructions.
const LANES: usize = 8;

/// The pixels on one axis between the same two logits.
struct Span {
    /// The logits before and after the pixels. Both are the same at the end of the axis.
    logits: [usize; 2],
    pixels: Range<usize>,
    /// How far each pixel lies towards the second logit, in `0..1`, filled up with zeros.
    toward: Vec<[f32; LANES]>,
}

impl Span {
    /// The logits before and after each pixel of `spans`, and how far it lies towards the second. `None` when memory
    /// cannot hold them.
    fn places(spans: &[Span]) -> Option<Vec<([usize; 2], f32)>> {
        let mut places = Vec::new();
        places.try_reserve_exact(spans.last().map_or(0, |s| s.pixels.end)).ok()?;
        for s in spans {
            places.extend(s.toward.as_flattened()[..s.pixels.len()].iter().map(|t| (s.logits, *t)));
        }
        Some(places)
    }
}

/// Places `size` image pixels between `n` logits. `to_logits` maps an image coordinate to a logit coordinate, and larger
/// ones to larger ones. `None` when memory cannot hold the places.
fn spans(size: usize, n: usize, to_logits: impl Fn(f32) -> f32) -> Option<Vec<Span>> {
    let last = n - 1;
    let place = |i: usize| {
        let at = (to_logits(i as f32 + 0.5) - 0.5).clamp(0.0, last as f32);
        // More than 2^24 logits can round `last` up.
        let first = (at as usize).min(last);
        (first, at - first as f32)
    };
    let mut places: Vec<(usize, f32)> = Vec::new();
    places.try_reserve_exact(size).ok()?;
    places.extend((0..size).map(place));
    let runs = || places.chunk_by(|a, b| a.0 == b.0);
    let mut spans = Vec::new();
    spans.try_reserve_exact(runs().count()).ok()?;
    let mut end = 0;
    for run in runs() {
        let start = end;
        end += run.len();
        let mut toward: Vec<[f32; LANES]> = zeros(run.len().div_ceil(LANES))?;
        toward.as_flattened_mut().iter_mut().zip(run).for_each(|(t, p)| *t = p.1);
        spans.push(Span { logits: [run[0].0, (run[0].0 + 1).min(last)], pixels: start..end, toward });
    }
    Some(spans)
}

/// The best class at the place of a logit, and by how much it beats the second one.
#[derive(Clone, Copy)]
struct Peak {
    class: u8,
    lead: f32,
}

/// The peaks of one row of logits, given that row of every class, and the largest size of a logit in it. That is NaN or
/// infinite when a logit is.
fn row_peaks<'a>(classes: impl Iterator<Item = &'a [f32]>, width: usize) -> (Vec<Peak>, f32) {
    let mut best = vec![f32::NEG_INFINITY; width];
    let (mut second, mut class, mut largest) = (best.clone(), vec![0u32; width], 0);
    for (row, c) in classes.zip(0u32..) {
        // The bits of sizes have the order of their values, with NaN after infinity.
        largest = row.iter().fold(largest, |m, v| m.max((v.to_bits() & 0x7fff_ffff) as i32));
        for (((&v, best), second), class) in row.iter().zip(&mut best).zip(&mut second).zip(&mut class) {
            let better = v > *best;
            let loser = if better { *best } else { v };
            *second = if loser > *second { loser } else { *second };
            *class = if better { c } else { *class };
            *best = if better { v } else { *best };
        }
    }
    let peak =
        |((best, second), &class): ((&f32, &f32), &u32)| Peak { class: class as u8, lead: best - second };
    (best.iter().zip(&second).zip(&class).map(peak).collect(), f32::from_bits(largest as u32))
}

/// How far apart logits must be for their interpolated values to have the same order, if none is larger than `largest`.
///
/// `a + (b - a) * t` is off by at most `5 u largest` with the unit roundoff `u = 2^-24`, and one such step on the results
/// of two others by `11 u largest`. Twice that for two values, and `4 u largest` for a mean, is below the `64 u largest`
/// here. The second term covers products that are too small for `f32`. Without a usable bound the margin is infinite, and
/// every class counts everywhere.
fn margin(largest: f32) -> f32 {
    if largest < 1e37 { largest * (1.0 / (1 << 18) as f32) + f32::MIN_POSITIVE } else { f32::INFINITY }
}

/// The classes that can win in a cell, in order, with their logits at its corners.
#[derive(Default)]
struct Rivals {
    class: Vec<u32>,
    corners: [Vec<f32>; 4],
    /// The logit in the current row of pixels at the left end of the cell, and what the right end adds.
    line: [Vec<f32>; 2],
}

impl Rivals {
    /// Picks the classes of `planes` that reach `floor` at one of the four corners `at`.
    fn pick<'a>(&mut self, planes: impl Iterator<Item = &'a [f32]>, at: [usize; 4], floor: [f32; 4]) {
        self.class.clear();
        self.corners.iter_mut().for_each(Vec::clear);
        for (plane, c) in planes.zip(0..) {
            let v = at.map(|i| plane[i]);
            if v.iter().zip(&floor).any(|(v, floor)| v >= floor) {
                self.class.push(c);
                self.corners.iter_mut().zip(v).for_each(|(to, v)| to.push(v));
            }
        }
        self.line.iter_mut().for_each(|l| l.resize(self.class.len(), 0.0));
    }

    /// Interpolates between the upper and the lower corners.
    fn move_to(&mut self, ty: f32) {
        let ([tl, bl, tr, br], [start, slope]) = (&self.corners, &mut self.line);
        for ((((start, slope), (tl, bl)), tr), br) in
            start.iter_mut().zip(slope).zip(tl.iter().zip(bl)).zip(tr).zip(br)
        {
            let (left, right) = (tl + (bl - tl) * ty, tr + (br - tr) * ty);
            (*start, *slope) = (left, right - left);
        }
    }

    /// The best classes in the current row of pixels.
    fn best(&self, toward: &[f32; LANES]) -> [u32; LANES] {
        let (mut best, mut class) = ([f32::NEG_INFINITY; LANES], [0; LANES]);
        for ((start, slope), &c) in self.line[0].iter().zip(&self.line[1]).zip(&self.class) {
            for ((best, class), t) in best.iter_mut().zip(&mut class).zip(toward) {
                let v = start + slope * t;
                let better = v > *best;
                *best = if better { v } else { *best };
                *class = if better { c } else { *class };
            }
        }
        class
    }
}

/// Does the same as [`fill`] without shortcuts.
fn fill_directly(
    logits: &[f32],
    plane: usize,
    w: usize,
    [rows, columns]: [&[Span]; 2],
    out: &mut [u8],
) -> Option<()> {
    let (rows, columns) = (Span::places(rows)?, Span::places(columns)?);
    let init = || (vec![0.0; w], zeros(columns.len()));
    out.par_chunks_mut(columns.len()).zip(rows).try_for_each_init(
        init,
        |(row, best), (out, ([top, bottom], ty))| {
            let best: &mut Vec<f32> = best.as_mut()?;
            best.fill(f32::NEG_INFINITY);
            for (plane, c) in logits.chunks_exact(plane).zip(0u32..) {
                for ((v, a), b) in row.iter_mut().zip(&plane[top * w..]).zip(&plane[bottom * w..]) {
                    *v = a + (b - a) * ty;
                }
                for ((&([left, right], tx), best), out) in columns.iter().zip(&mut *best).zip(&mut *out) {
                    let v = row[left] + (row[right] - row[left]) * tx;
                    if v > *best {
                        (*best, *out) = (v, c as u8);
                    }
                }
            }
            Some(())
        },
    )
}

/// Writes the best class of every pixel into `out`, which is all 0. `logits` are the classes' planes, `w` wide. `None`
/// when memory runs out.
fn fill(logits: &[f32], plane: usize, w: usize, [rows, columns]: [&[Span]; 2], out: &mut [u8]) -> Option<()> {
    let ([Some(top), Some(bottom)], [Some(left), Some(right)]) =
        ([rows.first(), rows.last()], [columns.first(), columns.last()])
    else {
        return Some(());
    };
    let (y0, x0) = (top.logits[0], left.logits[0]);
    let (height, width) = (bottom.logits[1] + 1 - y0, right.logits[1] + 1 - x0);
    if out.len() < height * width {
        return fill_directly(logits, plane, w, [rows, columns], out);
    }
    let peaks_of = |y| row_peaks(logits.chunks_exact(plane).map(|p| &p[(y0 + y) * w + x0..][..width]), width);
    let (peaks, largest): (Vec<_>, Vec<_>) = (0..height).into_par_iter().map(peaks_of).unzip();
    let margin = largest.into_iter().map(margin).fold(0.0, f32::max);

    let image_width = right.pixels.end;
    let mut rest = out;
    let mut bands = Vec::with_capacity(rows.len());
    for row in rows {
        let (band, below) = std::mem::take(&mut rest).split_at_mut(row.pixels.len() * image_width);
        bands.push((row, band));
        rest = below;
    }
    bands.into_par_iter().for_each_init(Rivals::default, |rivals, (row, band)| {
        let [above, below] = row.logits.map(|y| &peaks[y - y0]);
        let corners = |cell: &Span| {
            let [l, r] = cell.logits.map(|x| x - x0);
            [above[l], below[l], above[r], below[r]]
        };
        let settled = |cell: &Span| {
            let corners = corners(cell);
            let class = corners[0].class;
            corners.iter().all(|p| p.class == class && p.lead > margin).then_some(class)
        };
        for cells in columns.chunk_by(|a, b| settled(a).is_some_and(|c| settled(b) == Some(c))) {
            let cell = &cells[0];
            if let Some(class) = settled(cell) {
                let pixels = cell.pixels.start..cells[cells.len() - 1].pixels.end;
                band.chunks_exact_mut(image_width).for_each(|line| line[pixels.clone()].fill(class));
                continue;
            }
            let [l, r] = cell.logits;
            let at = [l, r].map(|x| row.logits.map(|y| y * w + x));
            let at = [at[0][0], at[0][1], at[1][0], at[1][1]];
            let mut floor = [f32::NEG_INFINITY; 4];
            if margin.is_finite() {
                let mut winners = corners(cell).map(|p| usize::from(p.class));
                winners.sort_unstable();
                let distinct = winners.chunk_by(|a, b| a == b).map(|c| c[0]);
                let n = distinct.clone().count() as f32;
                floor = at.map(|i| distinct.clone().map(|c| logits[c * plane + i]).sum::<f32>() / n - margin);
            }
            rivals.pick(logits.chunks_exact(plane), at, floor);
            for (line, &ty) in band.chunks_exact_mut(image_width).zip(row.toward.as_flattened()) {
                rivals.move_to(ty);
                for (pixels, toward) in line[cell.pixels.clone()].chunks_mut(LANES).zip(&cell.toward) {
                    pixels.iter_mut().zip(rivals.best(toward)).for_each(|(p, c)| *p = c as u8);
                }
            }
        }
    });
    Some(())
}

/// The most likely class of every pixel of the original images, given the logits `[B, C, h, w]` of their letterboxed
/// versions. Logits between two centers are interpolated. The first of equal classes wins.
///
/// `Letterbox::orig` is the size of a mask. Fails when memory cannot hold it, and when a logit is NaN or infinite, as
/// from damaged weights.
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
    };
    if let Some(lb) = letterboxes.iter().find(|lb| !usable(lb)) {
        return Err(Error::Config(format!("class_masks: {lb:?} places no image in the input")));
    }
    let mask = |(logits, lb): (&[f32], &Letterbox)| {
        let [iw, ih] = lb.orig.map(|v| v as usize);
        let too_large =
            || Error::Config(format!("class_masks: not enough memory for a mask of {iw} x {ih} pixels"));
        // Before the places of the pixels, so that a size far too large fails at once.
        let mut out = iw.checked_mul(ih).and_then(zeros).ok_or_else(too_large)?;
        // A mask without pixels can still have a very long side.
        if !out.is_empty() {
            let axis = |axis: usize, size, n: usize| {
                let scale = n as f32 / lb.out[axis] as f32;
                spans(size, n, |v| (v * lb.ratio[axis] + lb.pad[axis]) * scale).ok_or_else(too_large)
            };
            fill(logits, h * w, w, [&axis(1, ih, h)?, &axis(0, iw, w)?], &mut out).ok_or_else(too_large)?;
        }
        Ok(ClassMask::from_raw(iw, ih, out)?)
    };
    let host = logits.detach().to_dtype(DType::F32)?.to_device(Device::Cpu)?;
    host.with_f32_slice(|v| {
        // No comparison with NaN is true, so its pixels would silently get class 0.
        if !v.par_chunks(1 << 16).all(all_finite) {
            let msg = format!(
                "the scores of the model are not finite numbers: its weights are damaged, or too large for {}",
                logits.dtype()
            );
            return Err(folo_core::Error::InvalidArgument { op: "class_masks", msg }.into());
        }
        v.chunks_exact(nc * h * w).zip(letterboxes).map(mask).collect()
    })?
}

#[cfg(test)]
#[path = "post_tests.rs"]
mod tests;
