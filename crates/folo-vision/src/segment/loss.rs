//! The mask loss: BCE and soft Dice inside each object's box, with analytic gradients.

use folo_core::{DType, Tensor, is_grad_enabled};
use folo_data::dataset::seg::BitMask;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::boxes::Xyxy;
use crate::error::Result;
use crate::loss::zero_connected;
use crate::task_head::host_f32;

/// Added to both sides of the Dice fraction, so that an empty overlap still has a gradient.
const DICE_SMOOTH: f32 = 1.0;

/// Gains of the two mask terms.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MaskLossConfig {
    /// Gain of the pixel-wise binary cross-entropy. The default is YOLO's, which uses the box gain.
    pub bce_gain: f32,
    /// Gain of the soft Dice term.
    pub dice_gain: f32,
}

impl Default for MaskLossConfig {
    fn default() -> Self {
        MaskLossConfig { bce_gain: 7.5, dice_gain: 1.0 }
    }
}

/// One predicted mask to compare with one object's mask.
#[derive(Clone, Copy, Debug)]
pub struct MaskTarget<'a> {
    /// Index of the image in the batch.
    pub image: usize,
    /// The object's box in prototype pixels. The loss covers the pixels it touches.
    pub crop: Xyxy,
    /// The object's mask at prototype resolution. [`SegLabel::mask`](folo_data::dataset::seg::SegLabel::mask) has
    /// pixels even for objects too small for this resolution.
    pub mask: &'a BitMask,
}

/// The mask terms after their gains.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub struct MaskLossItems {
    /// Binary cross-entropy.
    pub bce: f32,
    /// `1 - Dice`.
    pub dice: f32,
}

impl MaskLossItems {
    /// The sum of both terms.
    pub fn total(&self) -> f32 {
        self.bce + self.dice
    }
}

/// The pixels a box touches in a `width x height` grid, at least one: `[x0, y0, x1, y1]`, ends excluded.
fn crop_pixels(b: &Xyxy, width: usize, height: usize) -> [usize; 4] {
    let span = |lo: f32, hi: f32, n: usize| {
        let start = (lo.floor().max(0.0) as usize).min(n - 1);
        [start, (hi.ceil().max(0.0) as usize).clamp(start + 1, n)]
    };
    let ([x0, x1], [y0, y1]) = (span(b.x1, b.x2, width), span(b.y1, b.y2, height));
    [x0, y0, x1, y1]
}

/// Room for one mask's pixels, reused from one mask to the next.
#[derive(Default)]
struct Scratch {
    /// Logits, then probabilities, then the gradient of the logits.
    values: Vec<f32>,
    truth: Vec<f32>,
}

/// The loss of one mask, `[bce, dice]` before the gains, and its gradient after them: `scale` times the derivative
/// for every coefficient goes to `d_coef`, and for every prototype pixel is added to `d_proto`.
fn mask_terms(
    [h, w]: [usize; 2],
    (coef, protos): (&[f32], &[f32]),
    target: &MaskTarget,
    cfg: &MaskLossConfig,
    Scratch { values, truth }: &mut Scratch,
    grads: Option<(f32, &mut [f32], &mut [f32])>,
) -> [f64; 2] {
    let [x0, y0, x1, y1] = crop_pixels(&target.crop, w, h);
    let (cw, area) = (x1 - x0, (x1 - x0) * (y1 - y0));
    let row_of = |i: usize, y: usize| (i * h + y) * w + x0..(i * h + y) * w + x1;
    values.clear();
    values.resize(area, 0.0);
    for (i, &c) in coef.iter().enumerate() {
        for (y, row) in (y0..y1).zip(values.chunks_exact_mut(cw)) {
            for (z, &p) in row.iter_mut().zip(&protos[row_of(i, y)]) {
                *z += c * p;
            }
        }
    }
    truth.clear();
    (y0..y1).for_each(|y| truth.extend((x0..x1).map(|x| f32::from(target.mask.get(x, y)))));
    let (mut bce, mut overlap, mut sum) = (0.0f64, 0.0f64, 0.0f64);
    for (v, &t) in values.iter_mut().zip(&*truth) {
        // max(z, 0) - z t + ln(1 + e^-|z|), which stays finite for any logit.
        let (z, e) = (*v, (-v.abs()).exp());
        bce += f64::from(z.max(0.0) - z * t + e.ln_1p());
        let p = if z > 0.0 { 1.0 } else { e } / (1.0 + e);
        overlap += f64::from(p * t);
        sum += f64::from(p + t);
        *v = p;
    }
    let smooth = f64::from(DICE_SMOOTH);
    let (top, bottom) = (2.0 * overlap + smooth, sum + smooth);
    if let Some((scale, d_coef, d_proto)) = grads {
        let bce_scale = scale * cfg.bce_gain / area as f32;
        let dice_scale = scale * cfg.dice_gain;
        let (on, off) = (((top - 2.0 * bottom) / (bottom * bottom)) as f32, (top / (bottom * bottom)) as f32);
        for (v, &t) in values.iter_mut().zip(&*truth) {
            let slope = if t > 0.0 { on } else { off };
            *v = bce_scale * (*v - t) + dice_scale * slope * *v * (1.0 - *v);
        }
        for (i, (&c, dc)) in coef.iter().zip(d_coef).enumerate() {
            *dc = 0.0;
            for (y, row) in (y0..y1).zip(values.chunks_exact(cw)) {
                let range = row_of(i, y);
                *dc += dot(row, &protos[range.clone()]);
                for (dp, g) in d_proto[range].iter_mut().zip(row) {
                    *dp += g * c;
                }
            }
        }
    }
    [bce / area as f64, 1.0 - top / bottom]
}

/// Sums in eight lanes, which the compiler can vectorise.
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

/// The mean mask loss of `targets`, each with its row of `coefs` `[P, M]`, given the prototypes `[B, M, H, W]`.
///
/// Each mask's logits are its coefficients times its image's prototypes. Inside the object's crop, the loss is
/// `bce_gain` times the mean binary cross-entropy plus `dice_gain * (1 - (2 Σpt + 1) / (Σp + Σt + 1))`. Pixels
/// outside the crop count for nothing. The mean runs over the targets; without any, the loss is 0 with zero
/// gradients.
///
/// It is computed on the CPU for tensors of any device: only the crops matter, a small part of what a full-size
/// matrix product would touch. On a GPU this reads the prototypes back and uploads their gradient once per call.
pub fn mask_loss(
    coefs: &Tensor,
    protos: &Tensor,
    targets: &[MaskTarget],
    cfg: &MaskLossConfig,
) -> Result<(Tensor, MaskLossItems)> {
    let ([p, m], [b, pm, h, w]) = (dims(coefs, "coefs")?, dims(protos, "protos")?);
    config_error_if!(
        p != targets.len() || m != pm,
        "mask_loss: coefs {} and protos {} for {} masks",
        coefs.shape(),
        protos.shape(),
        targets.len()
    );
    config_error_if!(
        coefs.dtype() != DType::F32 || protos.dtype() != DType::F32,
        "mask_loss needs F32 tensors, got {} and {}",
        coefs.dtype(),
        protos.dtype()
    );
    config_error_if!(
        targets.iter().any(|t| t.image >= b || (t.mask.width(), t.mask.height()) != (w, h)),
        "mask_loss: a mask is not {w}x{h} or its image is not in the batch of {b}"
    );
    if targets.is_empty() {
        return Ok((zero_connected("mask_loss", &[coefs, protos])?, MaskLossItems::default()));
    }
    config_error_if!(m * h * w == 0, "mask_loss: protos {} have no pixels", protos.shape());
    let plane = m * h * w;
    let (coef_host, proto_host) = (host_f32(coefs)?, host_f32(protos)?);
    let mut of_image = vec![Vec::new(); b];
    for (i, t) in targets.iter().enumerate() {
        of_image[t.image].push(i);
    }
    let scale = 1.0 / p as f32;
    let with_grad = is_grad_enabled() && (coefs.requires_grad() || protos.requires_grad());
    let mut d_proto = vec![0.0f32; if with_grad { b * plane } else { 0 }];
    // One task per image, because its masks add to the same prototype gradient. It returns the terms of the image's
    // masks and their rows of the coefficients' gradient.
    let run = |image: usize, mut d_proto: Option<&mut [f32]>| {
        let protos = &proto_host[image * plane..][..plane];
        let masks = &of_image[image];
        let mut d_coef = vec![0.0f32; if with_grad { masks.len() * m } else { 0 }];
        let mut scratch = Scratch::default();
        let mut terms = [0.0f64; 2];
        for (k, &i) in masks.iter().enumerate() {
            let grads = d_proto.as_deref_mut().map(|dp| (scale, &mut d_coef[k * m..][..m], dp));
            let coef = &coef_host[i * m..][..m];
            let [bce, dice] = mask_terms([h, w], (coef, protos), &targets[i], cfg, &mut scratch, grads);
            terms = [terms[0] + bce, terms[1] + dice];
        }
        (terms, d_coef)
    };
    let parts: Vec<_> = if with_grad {
        d_proto.par_chunks_mut(plane).enumerate().map(|(i, dp)| run(i, Some(dp))).collect()
    } else {
        (0..b).into_par_iter().map(|i| run(i, None)).collect()
    };
    let (mut sum, mut d_coef) = ([0.0f64; 2], vec![0.0f32; if with_grad { p * m } else { 0 }]);
    for (masks, (terms, rows)) in of_image.iter().zip(parts) {
        sum = [sum[0] + terms[0], sum[1] + terms[1]];
        for (&i, row) in masks.iter().zip(rows.chunks_exact(m)) {
            d_coef[i * m..][..m].copy_from_slice(row);
        }
    }
    let mean = |v: f64, gain: f32| (v / p as f64 * f64::from(gain)) as f32;
    let items = MaskLossItems { bce: mean(sum[0], cfg.bce_gain), dice: mean(sum[1], cfg.dice_gain) };
    let device = coefs.device();
    let value = Tensor::from_vec(vec![items.total()], [])?.to_device(device)?;
    if !with_grad {
        return Ok((value, items));
    }
    let d_coef = Tensor::from_vec(d_coef, [p, m])?.to_device(device)?;
    let d_proto = Tensor::from_vec(d_proto, [b, m, h, w])?.to_device(device)?;
    let loss = Tensor::custom_op_only_saved("mask_loss", &[coefs, protos], &[], value, move |g| {
        Ok(vec![Some(d_coef.mul(g)?), Some(d_proto.mul(g)?)])
    })?;
    Ok((loss, items))
}

fn dims<const N: usize>(t: &Tensor, what: &str) -> Result<[usize; N]> {
    <[usize; N]>::try_from(t.dims())
        .map_err(|_| crate::Error::Config(format!("mask_loss: {what} has shape {}", t.shape())))
}
