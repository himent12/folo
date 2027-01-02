//! The training loss of the OBB head: classification, ProbIoU, DFL and angle terms.

use folo_core::{DType, Device, Tensor};
use folo_data::dataset::obb::ObbTarget;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

use super::assign::{assign_image, nearest_description};
use super::head::{HostBranch, ObbBranch, check_anchors};
use super::probiou::probiou_grad;
use super::{ObbBox, ObbOutput};
use crate::assign::{TalConfig, dfl_bins, validate_grid};
use crate::decode::Anchors;
use crate::error::{Error, Result};
use crate::loss::{ClsLossKind, LossConfig, cls_loss_sum, o2m_weight};

/// How fast the angle term fades as a box gets longer: its weight is `exp(-ln²(w / h) / ANGLE_LAMBDA²)`.
const ANGLE_LAMBDA: f64 = 3.0;

crate::pub_structs! {
    /// OBB loss weights and assigner settings.
    #[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
    #[serde(default)]
    pub struct ObbLossConfig {
        pub box_gain: f32 => "Weight of the ProbIoU term.",
        pub cls_gain: f32 => "Weight of the classification term.",
        pub dfl_gain: f32 => "Weight of the distribution focal loss of the four distances.",
        pub angle_gain: f32 => "Weight of the angle term, which tells apart the orientations of nearly square boxes. ProbIoU cannot.",
        pub cls_loss: ClsLossKind => "Classification loss: BCE, varifocal or quality focal.",
        pub vfl_alpha: f32 => "Weight of the negatives in the varifocal loss.",
        pub vfl_gamma: f32 => "Focal exponent of the negatives in the varifocal loss.",
        pub qfl_beta: f32 => "Focal exponent of the quality focal loss.",
        pub tal: TalConfig => "Task-aligned assigner settings. The scale-dependent options for small upright boxes (`nwd_weight`, `stal_min_px`) do not apply to rotated boxes and must be 0.",
    }
    /// The weighted loss terms of one batch. Not multiplied by the batch size.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
    pub struct ObbLossItems {
        #[serde(rename = "box")] pub box_: f32 => "ProbIoU term.",
        pub cls: f32 => "Classification term.",
        pub dfl: f32 => "Distribution focal loss.",
        pub angle: f32 => "Angle term.",
    }
    /// The result of [`obb_loss`].
    #[derive(Clone, Debug)]
    pub struct ObbLossOutput {
        pub total: Tensor => "`batch · (box + cls + dfl + angle)`, a scalar on the outputs' device.",
        pub items: ObbLossItems => "The terms.",
        pub num_fg: usize => "Anchors assigned to an object.",
    }
    /// One anchor matched to an object.
    #[derive(Clone, Debug)]
    pub(super) struct Positive {
        pub(super) image: usize, pub(super) anchor: usize,
        pub(super) score: f64 => "Alignment score: the class target, and the weight of the regression terms.",
        pub(super) gt: ObbBox, pub(super) class: usize,
    }
}

impl Default for ObbLossConfig {
    fn default() -> Self {
        let d = LossConfig::default();
        ObbLossConfig {
            box_gain: d.box_gain,
            cls_gain: d.cls_gain,
            dfl_gain: d.dfl_gain,
            angle_gain: 1.0,
            cls_loss: d.cls_loss,
            vfl_alpha: d.vfl_alpha,
            vfl_gamma: d.vfl_gamma,
            qfl_beta: d.qfl_beta,
            tal: d.tal,
        }
    }
}

impl ObbLossConfig {
    /// These settings with the one-to-one assignment, for the NMS-free branch.
    pub fn one_to_one(self) -> Self {
        ObbLossConfig { tal: self.tal.one_to_one(), ..self }
    }

    fn cls_config(&self) -> LossConfig {
        LossConfig {
            cls_loss: self.cls_loss,
            vfl_alpha: self.vfl_alpha,
            vfl_gamma: self.vfl_gamma,
            qfl_beta: self.qfl_beta,
            tal: self.tal,
            ..LossConfig::default()
        }
    }

    /// Rejects negative or non-finite weights, and assigner options that do not apply to rotated boxes.
    pub fn validate(&self) -> Result<()> {
        for (name, v) in [
            ("box_gain", self.box_gain),
            ("cls_gain", self.cls_gain),
            ("dfl_gain", self.dfl_gain),
            ("angle_gain", self.angle_gain),
        ] {
            config_error_if!(!(v.is_finite() && v >= 0.0), "OBB loss {name} must not be negative, got {v}");
        }
        config_error_if!(
            self.tal.nwd_weight != 0.0 || self.tal.stal_min_px != 0.0,
            "OBB loss: tal.nwd_weight and tal.stal_min_px apply to upright boxes only"
        );
        self.cls_config().validate_params().map_err(Error::Config)
    }
}

impl ObbLossItems {
    /// Sum of the terms.
    pub fn total(&self) -> f32 {
        self.box_ + self.cls + self.dfl + self.angle
    }

    /// Each term combined with `other`'s.
    pub(super) fn zip(self, o: Self, f: impl Fn(f32, f32) -> f32) -> Self {
        ObbLossItems {
            box_: f(self.box_, o.box_),
            cls: f(self.cls, o.cls),
            dfl: f(self.dfl, o.dfl),
            angle: f(self.angle, o.angle),
        }
    }
}

/// The loss of one branch of an OBB model.
///
/// Positives come from the task-aligned assigner with an inside-the-rotated-box test and ProbIoU. The terms are BCE (or
/// varifocal / quality focal) on the classes, `1 - ProbIoU` on the decoded box, DFL on the distances to the object's own
/// sides, and `sin²` of the angle error. Each is divided by the sum of the alignment scores, as in the detection loss.
///
/// The outputs are read to the host once. The regression terms and their gradients are computed there in `f64`, for the
/// positives only; the classification term runs on the outputs' device.
pub fn obb_loss(
    out: &ObbBranch,
    anchors: &Anchors,
    reg_max: usize,
    targets: &[Vec<ObbTarget>],
    cfg: &ObbLossConfig,
) -> Result<ObbLossOutput> {
    cfg.validate()?;
    let h = HostBranch::read(out, reg_max)?;
    let (batch, nc, n_a) = out.cls_raw.dims3()?;
    check_anchors(anchors, n_a)?;
    config_error_if!(
        targets.len() != batch,
        "OBB loss: {batch} images in the outputs, {} in the targets",
        targets.len()
    );
    if let Some(t) = targets.iter().flatten().find(|t| t.class as usize >= nc || !t.bbox.is_valid()) {
        return Err(Error::Dataset(format!("OBB target {t:?} is not usable by a model with {nc} classes")));
    }
    let positives = match_targets(&h, anchors, reg_max, targets, &cfg.tal);
    loss_of_matches(out, &h, anchors, reg_max, &positives, cfg)
}

/// The anchors the task-aligned assigner picks for each image's objects, in image and anchor order.
pub(super) fn match_targets(
    h: &HostBranch,
    anchors: &Anchors,
    reg_max: usize,
    targets: &[Vec<ObbTarget>],
    tal: &TalConfig,
) -> Vec<Positive> {
    let grid = validate_grid(anchors);
    (0..targets.len())
        .into_par_iter()
        .flat_map_iter(|image| {
            let gts = &targets[image];
            assign_image(h, image, anchors, grid.as_deref(), gts, reg_max, tal).into_iter().map(move |p| {
                Positive {
                    image,
                    anchor: p.anchor as usize,
                    score: p.score as f64,
                    gt: gts[p.gt].bbox,
                    class: gts[p.gt].class as usize,
                }
            })
        })
        .collect()
}

/// The loss with the matches held fixed: they are constants for the gradient, as in the detection loss.
pub(super) fn loss_of_matches(
    out: &ObbBranch,
    h: &HostBranch,
    anchors: &Anchors,
    reg_max: usize,
    positives: &[Positive],
    cfg: &ObbLossConfig,
) -> Result<ObbLossOutput> {
    let (batch, nc, n_a) = out.cls_raw.dims3()?;
    let norm = positives.iter().map(|p| p.score).sum::<f64>().max(1.0);

    let cls_idx = positives.iter().map(|p| (p.image * nc + p.class) * n_a + p.anchor).collect();
    let scores: Vec<f32> = positives.iter().map(|p| p.score as f32).collect();
    let cls_raw = if out.cls_raw.dtype() == DType::F32 {
        out.cls_raw.clone()
    } else {
        out.cls_raw.to_dtype(DType::F32)?
    };
    let on_cpu = cls_raw.device().is_cpu();
    let cls = cls_loss_sum(&cls_raw, cls_idx, &scores, Vec::new(), &cfg.cls_config(), None, on_cpu)?
        .mul_scalar((cfg.cls_gain as f64 / norm) as f32)?;
    let mut items = ObbLossItems { cls: cls.to_device(Device::Cpu)?.item::<f32>()?, ..Default::default() };
    let mut total = cls;
    if !positives.is_empty() {
        let (reg, [box_, dfl, angle]) = regression(out, h, anchors, reg_max, positives, cfg, norm)?;
        total = total.add(&reg)?;
        (items.box_, items.dfl, items.angle) = (box_, dfl, angle);
    }
    Ok(ObbLossOutput { total: total.mul_scalar(batch as f32)?, items, num_fg: positives.len() })
}

/// The weighted regression terms, as one differentiable sum and as numbers.
fn regression(
    out: &ObbBranch,
    h: &HostBranch,
    anchors: &Anchors,
    reg_max: usize,
    positives: &[Positive],
    cfg: &ObbLossConfig,
    norm: f64,
) -> Result<(Tensor, [f32; 3])> {
    let (n, n_a, bins) = (positives.len(), h.n_a, 4 * reg_max);
    let rows: Vec<([f64; 3], Vec<f32>, f32)> = positives
        .par_iter()
        .with_min_len(16)
        .map(|p| {
            let mut logits = vec![0.0; bins];
            h.box_logits(p.image, p.anchor, &mut logits);
            let (terms, grad, d_angle) = regress_one(
                &logits,
                h.angle_logit(p.image, p.anchor),
                anchors.points[p.anchor],
                anchors.strides[p.anchor],
                &p.gt,
                cfg,
            );
            let k = p.score / norm;
            (terms.map(|t| t * k), grad.iter().map(|g| (g * k) as f32).collect(), (d_angle * k) as f32)
        })
        .collect();
    let mut sums = [0.0f64; 3];
    let (mut d_box, mut d_angle) = (Vec::with_capacity(n * bins), Vec::with_capacity(n));
    for (terms, grad, angle) in &rows {
        sums.iter_mut().zip(terms).for_each(|(s, t)| *s += t);
        d_box.extend_from_slice(grad);
        d_angle.push(*angle);
    }

    let box_idx: Vec<i64> = positives
        .iter()
        .flat_map(|p| (0..bins).map(move |k| (((p.image * bins) + k) * n_a + p.anchor) as i64))
        .collect();
    let angle_idx: Vec<i64> = positives.iter().map(|p| (p.image * n_a + p.anchor) as i64).collect();
    let dev = out.box_raw.device();
    // Half-precision outputs are widened first, so the gradients below meet them as `F32`.
    let pick = |t: &Tensor, idx: Vec<i64>| {
        let len = idx.len();
        let t = if t.dtype() == DType::F32 { t.clone() } else { t.to_dtype(DType::F32)? };
        t.flatten_all()?.index_select(0, &Tensor::from_vec(idx, [len])?.to_device(dev)?)
    };
    let (fg_box, fg_angle) = (pick(&out.box_raw, box_idx)?, pick(&out.angle_raw, angle_idx)?);
    let value = Tensor::scalar(sums.iter().sum::<f64>() as f32).to_device(dev)?;
    let total = Tensor::custom_op("obb_regression_loss", &[&fg_box, &fg_angle], value, move |g| {
        let g = g.to_device(Device::Cpu)?.to_dtype(DType::F32)?.item::<f32>()?;
        let scaled = |v: &[f32]| -> folo_core::Result<Option<Tensor>> {
            let v: Vec<f32> = v.iter().map(|d| d * g).collect();
            let len = v.len();
            Ok(Some(Tensor::from_vec(v, [len])?.to_device(dev)?))
        };
        Ok(vec![scaled(&d_box)?, scaled(&d_angle)?])
    })?;
    Ok((total, sums.map(|s| s as f32)))
}

/// The weighted `[box, dfl, angle]` terms of one positive, with the gradient by its `4 · reg_max` box logits and by its
/// angle logit.
pub(super) fn regress_one(
    logits: &[f32],
    angle_logit: f32,
    anchor: [f32; 2],
    stride: f32,
    gt: &ObbBox,
    cfg: &ObbLossConfig,
) -> ([f64; 3], Vec<f64>, f64) {
    let reg_max = logits.len() / 4;
    let stride = stride as f64;
    let (box_gain, dfl_gain, angle_gain) = (cfg.box_gain as f64, cfg.dfl_gain as f64, cfg.angle_gain as f64);

    // Decode: softmax expectation of each side, then the turned box around the anchor, in pixels.
    let mut probs = Vec::with_capacity(logits.len());
    let mut dist = [0.0f64; 4];
    for (d, side) in dist.iter_mut().zip(logits.chunks_exact(reg_max)) {
        let top = side.iter().fold(f32::NEG_INFINITY, |m, &x| m.max(x)) as f64;
        let start = probs.len();
        probs.extend(side.iter().map(|&x| (x as f64 - top).exp()));
        let sum: f64 = probs[start..].iter().sum();
        for (k, p) in probs[start..].iter_mut().enumerate() {
            *p /= sum;
            *d += k as f64 * *p;
        }
    }
    let sig = 1.0 / (1.0 + (-angle_logit as f64).exp());
    let theta = (sig - 0.25) * PI;
    let (s, c) = theta.sin_cos();
    let [l, t, r, b] = dist;
    let (x, y) = (0.5 * (r - l), 0.5 * (b - t));
    let [ax, ay] = anchor.map(f64::from);
    let pred = [
        (ax + x * c - y * s) * stride,
        (ay + x * s + y * c) * stride,
        (l + r) * stride,
        (t + b) * stride,
        theta,
    ];

    // Box term, and its gradient through the decode.
    let target = nearest_description(gt, theta);
    let (iou, d) = probiou_grad(pred, target);
    let [d_cx, d_cy, d_w, d_h, d_t] = d.map(|v| -box_gain * v);
    let along = 0.5 * (d_cx * c + d_cy * s);
    let across = 0.5 * (d_cy * c - d_cx * s);
    let d_dist = [d_w - along, d_h - across, d_w + along, d_h + across].map(|v| v * stride);
    let mut d_theta = d_t + stride * (d_cx * (-x * s - y * c) + d_cy * (x * c - y * s));

    // DFL: each side's distribution against the distance to the same side of the object, in the object's frame.
    let [gx, gy, gw, gh, gt_angle] = target;
    let (gs, gc) = gt_angle.sin_cos();
    let (dx, dy) = (ax * stride - gx, ay * stride - gy);
    let (u, v) = (dx * gc + dy * gs, dy * gc - dx * gs);
    let want = [0.5 * gw + u, 0.5 * gh + v, 0.5 * gw - u, 0.5 * gh - v]
        .map(|d| (d / stride).clamp(0.0, reg_max as f64 - 1.01));
    let mut grad = vec![0.0; logits.len()];
    let mut dfl = 0.0;
    for k in 0..4 {
        let (p, g) = (&probs[k * reg_max..][..reg_max], &mut grad[k * reg_max..][..reg_max]);
        let (lo, w_lo, w_hi) = dfl_bins(want[k] as f32);
        let (w_lo, w_hi) = (0.25 * w_lo as f64, 0.25 * w_hi as f64);
        let nll = |q: f64| -q.max(1e-300).ln();
        dfl += w_lo * nll(p[lo]) + w_hi * nll(p[lo + 1]);
        for (bin, (g, &q)) in g.iter_mut().zip(p).enumerate() {
            let hit = if bin == lo {
                w_lo
            } else if bin == lo + 1 {
                w_hi
            } else {
                0.0
            };
            *g = dfl_gain * (0.25 * q - hit) + d_dist[k] * q * (bin as f64 - dist[k]);
        }
    }

    // Angle: 4·sin²Δ equals YOLO26's sin²(2Δ) for small errors, but pulls towards the one description chosen above
    // from anywhere in the range. Weighted down for long boxes, where ProbIoU already fixes the angle.
    let weight = angle_gain * (-((gw / gh).ln() / ANGLE_LAMBDA).powi(2)).exp();
    let delta = theta - gt_angle;
    let angle = weight * 4.0 * delta.sin().powi(2);
    d_theta += weight * 4.0 * (2.0 * delta).sin();

    ([box_gain * (1.0 - iou), dfl_gain * dfl, angle], grad, d_theta * PI * sig * (1.0 - sig))
}

/// The loss of a whole training output: [`obb_loss`] of the one-to-many branch and, for an NMS-free model, of the
/// one-to-one branch too, weighted by how far the run is (`completed` of `epochs`) as in docs/MODEL.md §6.6.
pub fn obb_training_loss(
    out: &ObbOutput,
    targets: &[Vec<ObbTarget>],
    cfg: &ObbLossConfig,
    completed: u32,
    epochs: u32,
) -> Result<ObbLossOutput> {
    let main = obb_loss(&out.main, &out.anchors, out.reg_max, targets, cfg)?;
    let Some(o2o) = &out.o2o else { return Ok(main) };
    let o2o = obb_loss(o2o, &out.anchors, out.reg_max, targets, &cfg.one_to_one())?;
    let w = o2m_weight(completed, epochs);
    Ok(ObbLossOutput {
        total: main.total.mul_scalar(w)?.add(&o2o.total.mul_scalar(1.0 - w)?)?,
        items: main.items.zip(o2o.items, |a, b| w * a + (1.0 - w) * b),
        num_fg: main.num_fg,
    })
}
