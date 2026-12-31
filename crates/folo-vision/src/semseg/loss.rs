//! The segmentation loss: cross-entropy per pixel and soft Dice per class, with analytic gradients.

use std::ops::Range;

use folo_core::{DType, Tensor, is_grad_enabled};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};
use crate::loss::zero_connected;
use crate::task_head::host_f32;

/// Cells between two rows of logits that one task handles.
const BAND: usize = 8;
/// Added to both sides of the Dice fraction.
const DICE_SMOOTH: f64 = 1.0;

/// Gains of the two terms.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SemSegLossConfig {
    /// Gain of the cross-entropy, the mean over the pixels that have a class.
    pub ce_gain: f32,
    /// Gain of the Dice term, the mean over the classes in the batch. It gives rare classes the weight of common ones.
    pub dice_gain: f32,
}

impl Default for SemSegLossConfig {
    fn default() -> Self {
        SemSegLossConfig { ce_gain: 1.0, dice_gain: 1.0 }
    }
}

impl SemSegLossConfig {
    pub(super) fn check(&self) -> Result<()> {
        for (name, gain) in [("ce_gain", self.ce_gain), ("dice_gain", self.dice_gain)] {
            config_error_if!(!(gain.is_finite() && gain >= 0.0), "{name} must be 0 or more, got {gain}");
        }
        Ok(())
    }
}

/// The terms after their gains.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub struct SemSegLossItems {
    /// Cross-entropy.
    pub ce: f32,
    /// `1 - Dice`.
    pub dice: f32,
}

impl SemSegLossItems {
    /// The sum of both terms.
    pub fn total(&self) -> f32 {
        self.ce + self.dice
    }
}

/// Bilinear upsampling by a whole factor along one axis, with half-pixel centers and repeated borders.
///
/// Outputs come in cells of `factor`, each between two neighboring inputs. The first and the last cell reach over the
/// border by `lead` outputs together, so cell `i` lies between the inputs `i - 1` and `i`.
struct Upsample {
    factor: usize,
    /// Outputs of the first cell that are outside.
    lead: usize,
    /// Weight of a cell's second input, per output.
    weights: Vec<f32>,
}

impl Upsample {
    fn new(factor: usize) -> Self {
        let shift = if factor.is_multiple_of(2) { 0.5 } else { 0.0 };
        let weights = (0..factor).map(|k| (k as f32 + shift) / factor as f32).collect();
        Upsample { factor, lead: factor.div_ceil(2), weights }
    }

    /// The two inputs of `cell` among `n`.
    fn inputs(&self, cell: usize, n: usize) -> [usize; 2] {
        [cell.saturating_sub(1), cell.min(n - 1)]
    }

    /// All cells of a row, those outside included.
    #[inline(always)]
    fn row(&self, x: &[f32], out: &mut [f32]) {
        for (cell, out) in out.chunks_exact_mut(self.factor).enumerate() {
            let [a, b] = self.inputs(cell, x.len()).map(|i| x[i]);
            for (o, w) in out.iter_mut().zip(&self.weights) {
                *o = a + (b - a) * w;
            }
        }
    }

    /// Adds the transpose of [`Upsample::row`].
    #[inline(always)]
    fn row_transposed(&self, y: &[f32], out: &mut [f32]) {
        for (cell, y) in y.chunks_exact(self.factor).enumerate() {
            let (mut all, mut to_b) = (0.0f32, 0.0f32);
            for (v, w) in y.iter().zip(&self.weights) {
                all += v;
                to_b += v * w;
            }
            let [a, b] = self.inputs(cell, out.len());
            out[a] += all - to_b;
            out[b] += to_b;
        }
    }
}

/// Sums over the pixels with a class: what both terms and their gradients need.
#[derive(Clone, Debug, PartialEq)]
struct Sums {
    /// `-ln p` of the right class.
    ce: f64,
    pixels: u64,
    /// Per class, `Σ p` over all pixels, `Σ p` over the class's own pixels, and the number of those.
    classes: Vec<[f64; 3]>,
}

impl Sums {
    fn new(classes: usize) -> Self {
        Sums { ce: 0.0, pixels: 0, classes: vec![[0.0; 3]; classes] }
    }

    fn merge(mut self, other: Self) -> Self {
        self.ce += other.ce;
        self.pixels += other.pixels;
        for (a, b) in self.classes.iter_mut().zip(other.classes) {
            *a = std::array::from_fn(|i| a[i] + b[i]);
        }
        self
    }
}

/// The derivative of the loss for a pixel's class probabilities, apart from the pixel itself.
struct Slopes {
    /// Of the cross-entropy, per pixel.
    ce: f32,
    /// Of the Dice term for each class's probability, `[anywhere, more on its own pixels]`.
    dice: Vec<[f32; 2]>,
}

/// Room for one row of the masks with all classes, reused from row to row.
struct Scratch {
    /// `[2, classes, width]`: the rows of logits around a cell, upsampled to the width of the masks.
    wide: Vec<f32>,
    /// The gradient of `wide`.
    grads: Vec<f32>,
    /// `[classes, width]` logits, then probabilities.
    values: Vec<f32>,
    /// The class of each pixel, with the pixels outside the mask ignored.
    truth: Vec<u8>,
    /// 1 where a pixel has a class, else 0.
    valid: Vec<f32>,
    max: Vec<f32>,
    /// How far the logit of a pixel's class is below the largest one. Not set for pixels without a class.
    gap: Vec<f32>,
    /// One over the sum of `e^(logit - max)`.
    scale: Vec<f32>,
    mean: Vec<f32>,
}

/// One image's logits and masks.
struct View<'a> {
    logits: &'a [f32],
    mask: &'a [u8],
    /// Classes, height and width of the logits.
    dims: [usize; 3],
    ignore: u8,
    up: &'a Upsample,
}

impl View<'_> {
    fn scratch(&self) -> Scratch {
        let [nc, _, w] = self.dims;
        let row = (w + 1) * self.up.factor;
        Scratch {
            wide: vec![0.0; 2 * nc * row],
            grads: vec![0.0; 2 * nc * row],
            values: vec![0.0; nc * row],
            truth: vec![self.ignore; row],
            valid: vec![0.0; row],
            max: vec![0.0; row],
            gap: vec![0.0; row],
            scale: vec![0.0; row],
            mean: vec![0.0; row],
        }
    }

    /// Calls `f` for every mask row in a cell between two rows of logits, with the weight of the second one and the
    /// class probabilities in `scratch.values`. `scratch.gap` and `scratch.scale` belong to that row too. Rows without
    /// any class are left out.
    #[inline(always)]
    fn rows(&self, cell: usize, s: &mut Scratch, mut f: impl FnMut(f32, &mut Scratch)) {
        let ([nc, h, w], up) = (self.dims, self.up);
        let (width, row) = (w * up.factor, s.truth.len());
        for (y, wide) in up.inputs(cell, h).into_iter().zip(s.wide.chunks_exact_mut(nc * row)) {
            for (c, wide) in wide.chunks_exact_mut(row).enumerate() {
                up.row(&self.logits[(c * h + y) * w..][..w], wide);
            }
        }
        for (k, &weight) in up.weights.iter().enumerate() {
            let Some(y) = (cell * up.factor + k).checked_sub(up.lead).filter(|y| *y < h * up.factor) else {
                continue;
            };
            s.truth[up.lead..][..width].copy_from_slice(&self.mask[y * width..][..width]);
            for (v, &t) in s.valid.iter_mut().zip(&s.truth) {
                *v = f32::from(u8::from(t != self.ignore));
            }
            if s.valid.iter().all(|v| *v == 0.0) {
                continue;
            }
            s.max.fill(f32::NEG_INFINITY);
            s.scale.fill(0.0);
            let (above, below) = s.wide.split_at(nc * row);
            let pairs = above.chunks_exact(row).zip(below.chunks_exact(row));
            for (values, (above, below)) in s.values.chunks_exact_mut(row).zip(pairs) {
                for (((v, m), a), b) in values.iter_mut().zip(&mut s.max).zip(above).zip(below) {
                    *v = a + (b - a) * weight;
                    *m = if *v > *m { *v } else { *m };
                }
            }
            for (x, &t) in s.truth.iter().enumerate().filter(|(_, t)| **t != self.ignore) {
                s.gap[x] = s.max[x] - s.values[usize::from(t) * row + x];
            }
            for values in s.values.chunks_exact_mut(row) {
                for ((v, m), sum) in values.iter_mut().zip(&s.max).zip(&mut s.scale) {
                    *v = exp_negative(*v - m);
                    *sum += *v;
                }
            }
            s.scale.iter_mut().for_each(|v| *v = 1.0 / *v);
            for values in s.values.chunks_exact_mut(row) {
                for (v, scale) in values.iter_mut().zip(&s.scale) {
                    *v *= scale;
                }
            }
            f(weight, s);
        }
    }

    #[inline(always)]
    fn sums_of(&self, cells: Range<usize>, scratch: &mut Scratch) -> Sums {
        let mut out = Sums::new(self.dims[0]);
        for cell in cells {
            self.rows(cell, scratch, |_, s| {
                let row = s.truth.len();
                for (class, p) in out.classes.iter_mut().zip(s.values.chunks_exact(row)) {
                    class[0] += f64::from(dot(p, &s.valid));
                }
                for (x, &t) in s.truth.iter().enumerate().filter(|(_, t)| **t != self.ignore) {
                    let p = s.values[usize::from(t) * row + x];
                    // Not `-ln p`: a class far below the best one has a p that is too small for its logarithm.
                    out.ce += f64::from(s.gap[x]) - f64::from(s.scale[x].ln());
                    out.pixels += 1;
                    let class = &mut out.classes[usize::from(t)];
                    class[1] += f64::from(p);
                    class[2] += 1.0;
                }
            });
        }
        out
    }

    /// The gradient of the logits from some cells, as rows `[classes, width]` from the first row that they touch.
    #[inline(always)]
    fn gradient_of(&self, cells: Range<usize>, slopes: &Slopes, scratch: &mut Scratch) -> Vec<f32> {
        let ([nc, h, w], row) = (self.dims, scratch.truth.len());
        let first = self.up.inputs(cells.start, h)[0];
        let last = self.up.inputs(cells.end - 1, h)[1];
        let mut out = vec![0.0; (last + 1 - first) * nc * w];
        for cell in cells {
            scratch.grads.fill(0.0);
            self.rows(cell, scratch, |weight, s| {
                // With g the derivative for the probabilities p, the one for logit c is p_c (g_c - Σ p g). The part of g
                // that only the pixel's own class has is added apart, and `own` keeps its product with p.
                s.mean.fill(slopes.ce);
                for (p, [slope, _]) in s.values.chunks_exact(row).zip(&slopes.dice) {
                    for (m, p) in s.mean.iter_mut().zip(p) {
                        *m -= p * slope;
                    }
                }
                // The gradient has no other use for this row.
                let own = &mut s.gap;
                for (x, &t) in s.truth.iter().enumerate().filter(|(_, t)| **t != self.ignore) {
                    own[x] = s.values[usize::from(t) * row + x] * slopes.dice[usize::from(t)][1];
                    s.mean[x] -= own[x];
                }
                let (top, bottom) = s.grads.split_at_mut(nc * row);
                let grads = top.chunks_exact_mut(row).zip(bottom.chunks_exact_mut(row));
                for ((p, [slope, _]), (top, bottom)) in
                    s.values.chunks_exact(row).zip(&slopes.dice).zip(grads)
                {
                    for ((((p, m), v), top), bottom) in
                        p.iter().zip(&s.mean).zip(&s.valid).zip(top).zip(bottom)
                    {
                        let g = p * v * (slope + m);
                        *top += g * (1.0 - weight);
                        *bottom += g * weight;
                    }
                }
                for (x, &t) in s.truth.iter().enumerate().filter(|(_, t)| **t != self.ignore) {
                    let (g, class) = (own[x] - slopes.ce, usize::from(t));
                    s.grads[class * row + x] += g * (1.0 - weight);
                    s.grads[(nc + class) * row + x] += g * weight;
                }
            });
            for (y, grads) in self.up.inputs(cell, h).into_iter().zip(scratch.grads.chunks_exact(nc * row)) {
                let out = out[(y - first) * nc * w..].chunks_exact_mut(w);
                grads.chunks_exact(row).zip(out).for_each(|(g, out)| self.up.row_transposed(g, out));
            }
        }
        out
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    fn sums_avx2(&self, cells: Range<usize>, scratch: &mut Scratch) -> Sums {
        self.sums_of(cells, scratch)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    fn gradient_avx2(&self, cells: Range<usize>, slopes: &Slopes, scratch: &mut Scratch) -> Vec<f32> {
        self.gradient_of(cells, slopes, scratch)
    }

    fn sums(&self, cells: Range<usize>, scratch: &mut Scratch) -> Sums {
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: the CPU has AVX2.
            return unsafe { self.sums_avx2(cells, scratch) };
        }
        self.sums_of(cells, scratch)
    }

    fn gradient(&self, cells: Range<usize>, slopes: &Slopes, scratch: &mut Scratch) -> Vec<f32> {
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: the CPU has AVX2.
            return unsafe { self.gradient_avx2(cells, slopes, scratch) };
        }
        self.gradient_of(cells, slopes, scratch)
    }
}

/// `e^x` for `x <= 0` to about 1 ulp, and `e^-86` below that. Unlike [`folo_core::cpu::fast_exp`], which covers all
/// numbers, it takes few enough steps for compilers to vectorise it everywhere.
#[inline(always)]
fn exp_negative(x: f32) -> f32 {
    let x = if x > -86.0 { x } else { -86.0 };
    // Adding this number leaves the nearest integer in the lowest bits.
    let magic = 12_582_912.0f32;
    let shifted = x * std::f32::consts::LOG2_E + magic;
    let n = shifted - magic;
    let r = x - n * 0.693_359_4 - n * -2.121_944_4e-4;
    let mut p = 1.987_569_1e-4f32;
    for c in [1.398_199_9e-3, 8.333_452e-3, 4.166_579_6e-2, 1.666_666_5e-1, 0.5] {
        p = p * r + c;
    }
    // Times 2^n: n goes into the exponent, and the bits above it are shifted out.
    f32::from_bits((p * r * r + r + 1.0).to_bits().wrapping_add(shifted.to_bits() << 23))
}

/// Sums in eight lanes, which the compiler can vectorise.
#[inline(always)]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let ((a, a_rest), (b, b_rest)) = (a.as_chunks::<8>(), b.as_chunks::<8>());
    let mut lanes = [0.0f32; 8];
    for (a, b) in a.iter().zip(b) {
        for i in 0..8 {
            lanes[i] += a[i] * b[i];
        }
    }
    lanes.iter().sum::<f32>() + a_rest.iter().zip(b_rest).map(|(a, b)| a * b).sum::<f32>()
}

/// The loss of logits `[B, C, h, w]` against masks `[B, H, W]` whose sides are a whole multiple of the logits'. Masks
/// hold a class per pixel, row by row and image after image, or `ignore_index`.
///
/// The logits are upsampled to the masks (bilinear, half-pixel centers), so that thin objects count with every pixel.
/// The loss is
///
/// - `ce_gain` times the mean of `-ln p` of the right class, over the pixels with a class, plus
/// - `dice_gain` times the mean of `1 - (2 Σpt + 1) / (Σp + Σt + 1)` over the classes that the masks have, with the
///   sums over the whole batch.
///
/// Pixels with `ignore_index` count for nothing. Without any other pixel, the loss is 0 with zero gradients.
///
/// It is computed on the CPU for tensors of any device and needs memory for the logits only, not for the upsampled
/// ones. On a GPU this reads the logits back and uploads their gradient. A logit that is not finite, or so large that
/// the difference of two could overflow, makes both terms and the whole gradient NaN.
pub fn semseg_loss(
    logits: &Tensor,
    masks: &[u8],
    ignore_index: u8,
    cfg: &SemSegLossConfig,
) -> Result<(Tensor, SemSegLossItems)> {
    cfg.check()?;
    let [b, nc, h, w] = logits.dims()[..] else {
        return Err(Error::Config(format!(
            "semseg_loss: logits must be [B, C, h, w], got {}",
            logits.shape()
        )));
    };
    config_error_if!(logits.dtype() != DType::F32, "semseg_loss needs F32 logits, got {}", logits.dtype());
    let cells = b * h * w;
    config_error_if!(cells * nc == 0, "semseg_loss: logits {} are empty", logits.shape());
    let factor = (masks.len() / cells).isqrt();
    config_error_if!(
        factor == 0 || factor * factor * cells != masks.len(),
        "semseg_loss: {} mask pixels are not a whole multiple of the logits {}",
        masks.len(),
        logits.shape()
    );
    let classless = |t: &&u8| usize::from(**t) >= nc && **t != ignore_index;
    if let Some(t) = masks.par_iter().find_any(classless) {
        return Err(Error::Dataset(format!("a mask has the value {t}, but the model has {nc} classes")));
    }
    let host = host_f32(logits)?;
    if !host.par_iter().all(|v| v.abs() <= f32::MAX / 2.0) {
        let items = SemSegLossItems { ce: f32::NAN, dice: f32::NAN };
        return Ok((with_gradient(logits, f32::NAN, || vec![f32::NAN; host.len()])?, items));
    }
    let up = Upsample::new(factor);
    let (plane, pixels) = (nc * h * w, h * w * factor * factor);
    let view = |image: usize| View {
        logits: &host[image * plane..][..plane],
        mask: &masks[image * pixels..][..pixels],
        dims: [nc, h, w],
        ignore: ignore_index,
        up: &up,
    };
    // Bands of cells of all images are the tasks. Collected in order, so that the sums do not depend on the threads.
    let scratch = || view(0).scratch();
    let bands = (h + 1).div_ceil(BAND);
    let band = |i: usize| {
        let first = i % bands * BAND;
        (view(i / bands), first..(first + BAND).min(h + 1))
    };
    let tasks = (0..b * bands).into_par_iter();
    let parts: Vec<_> = tasks
        .clone()
        .map_init(scratch, |s, i| {
            let (view, cells) = band(i);
            view.sums(cells, s)
        })
        .collect();
    let sums = parts.into_iter().fold(Sums::new(nc), Sums::merge);
    if sums.pixels == 0 {
        return Ok((zero_connected("semseg_loss", &[logits])?, SemSegLossItems::default()));
    }
    let present = sums.classes.iter().filter(|c| c[2] > 0.0).count() as f64;
    let (mut dice, mut slopes) = (0.0, Slopes { ce: 0.0, dice: vec![[0.0; 2]; nc] });
    slopes.ce = (f64::from(cfg.ce_gain) / sums.pixels as f64) as f32;
    for (&[all, own, count], slope) in sums.classes.iter().zip(&mut slopes.dice).filter(|(c, _)| c[2] > 0.0) {
        let (top, bottom) = (2.0 * own + DICE_SMOOTH, all + count + DICE_SMOOTH);
        dice += (1.0 - top / bottom) / present;
        let gain = f64::from(cfg.dice_gain) / present;
        *slope = [(gain * top / (bottom * bottom)) as f32, (gain * -2.0 / bottom) as f32];
    }
    let items = SemSegLossItems {
        ce: (f64::from(cfg.ce_gain) * sums.ce / sums.pixels as f64) as f32,
        dice: (f64::from(cfg.dice_gain) * dice) as f32,
    };
    let gradient = || {
        // Neighboring bands share a row of logits, which takes the sum of both.
        let parts: Vec<_> = tasks
            .map_init(scratch, |s, i| {
                let (view, cells) = band(i);
                (up.inputs(cells.start, h)[0], view.gradient(cells, &slopes, s))
            })
            .collect();
        let mut grad = vec![0.0f32; b * plane];
        grad.par_chunks_mut(h * w).enumerate().for_each(|(i, grad)| {
            let (image, class) = (i / nc, i % nc);
            for (first, rows) in &parts[image * bands..][..bands] {
                for (to, from) in grad[first * w..].chunks_exact_mut(w).zip(rows.chunks_exact(nc * w)) {
                    to.iter_mut().zip(&from[class * w..]).for_each(|(g, v)| *g += v);
                }
            }
        });
        grad
    };
    Ok((with_gradient(logits, items.total(), gradient)?, items))
}

/// The scalar `value` on the device of `logits`, whose gradient by the logits is `gradient`. That is only computed when
/// something needs it.
fn with_gradient(logits: &Tensor, value: f32, gradient: impl FnOnce() -> Vec<f32>) -> Result<Tensor> {
    let device = logits.device();
    let value = Tensor::from_vec(vec![value], [])?.to_device(device)?;
    if !is_grad_enabled() || !logits.requires_grad() {
        return Ok(value);
    }
    let grad = Tensor::from_vec(gradient(), logits.dims())?.to_device(device)?;
    Ok(Tensor::custom_op_only_saved("semseg_loss", &[logits], &[], value, move |g| {
        Ok(vec![Some(grad.mul(g)?)])
    })?)
}

#[cfg(test)]
#[path = "loss_tests.rs"]
pub(super) mod tests;
