//! The depth loss: scale-invariant log error, and gradient matching at several scales.

use folo_core::{DType, Device, Tensor};
use folo_data::dataset::depth::DepthMap;
use serde::{Deserialize, Serialize};

use super::DepthRange;
use crate::error::Result;
use crate::loss::zero_connected;
use crate::task_head::host_f32;

/// Keeps the slope of the square root finite when a prediction is perfect.
const SILOG_EPS: f32 = 1e-6;

/// Settings of [`depth_loss`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct DepthLossConfig {
    /// λ of the scale-invariant log loss, in `0..=1`. At 1 the overall scale of the prediction does not matter, at 0
    /// the term is the RMS log error. The original paper uses 0.5, and later work 0.85.
    pub variance_focus: f32,
    /// Gain of the scale-invariant log loss.
    pub silog_gain: f32,
    /// Gain of the gradient-matching loss.
    pub grad_gain: f32,
    /// Scales of the gradient-matching loss. Scale `k` compares every `2^k`-th pixel.
    pub grad_scales: usize,
}

impl Default for DepthLossConfig {
    fn default() -> Self {
        DepthLossConfig { variance_focus: 0.85, silog_gain: 1.0, grad_gain: 0.5, grad_scales: 4 }
    }
}

impl DepthLossConfig {
    /// Fails when a setting is out of range.
    pub fn check(&self) -> Result<()> {
        config_error_if!(
            !(0.0..=1.0).contains(&self.variance_focus),
            "variance_focus must be in [0, 1], got {}",
            self.variance_focus
        );
        for (name, gain) in [("silog_gain", self.silog_gain), ("grad_gain", self.grad_gain)] {
            config_error_if!(!(gain.is_finite() && gain >= 0.0), "{name} must be 0 or more, got {gain}");
        }
        config_error_if!(self.grad_scales > 16, "grad_scales must be at most 16, got {}", self.grad_scales);
        Ok(())
    }
}

/// The loss terms after their gains, averaged over the images with measured depth.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub struct DepthLossItems {
    /// The scale-invariant log loss.
    pub silog: f32,
    /// The gradient-matching loss.
    pub grad: f32,
}

impl DepthLossItems {
    /// The sum of both terms.
    pub fn total(&self) -> f32 {
        self.silog + self.grad
    }
}

/// The loss of one batch.
#[derive(Clone, Debug)]
pub struct DepthLoss {
    /// The mean over the images with measured depth, as a rank-0 tensor to call `backward` on.
    pub total: Tensor,
    /// The terms. Not finite when a prediction is not finite and above 0.
    pub items: DepthLossItems,
    /// Images with at least one usable depth. The others do not count.
    pub images: usize,
    /// Usable depths in the batch.
    pub pixels: usize,
}

/// Compares predicted depths `[B, 1, H, W]` with measured ones of the same shape. A prediction must be above 0 where a
/// depth counts.
///
/// Per image, with `d = ln(prediction) - ln(truth)` over its `n` usable pixels:
///
/// - scale-invariant log loss (Eigen et al. 2014, with the square root of later work):
///   `sqrt(mean(d^2) - variance_focus * mean(d)^2)`,
/// - gradient matching (MegaDepth, MiDaS): the sum over the scales of `sum(|dx d| + |dy d|) / n`, where a difference
///   counts when both of its pixels are usable. It keeps edges sharp and surfaces smooth.
///
/// Depths in `truth` that are not measured or outside `range` are ignored, and so is the prediction there. `truth` can
/// be on any device. It is read on the host.
pub fn depth_loss(
    pred: &Tensor,
    truth: &Tensor,
    range: &DepthRange,
    cfg: &DepthLossConfig,
) -> Result<DepthLoss> {
    cfg.check()?;
    range.check()?;
    let [b, 1, h, w] = pred.dims()[..] else {
        return Err(crate::Error::Config(format!("depths must be [B, 1, H, W], got {}", pred.shape())));
    };
    config_error_if!(
        truth.dims() != pred.dims(),
        "predicted depths are {}, but measured ones {}",
        pred.shape(),
        truth.shape()
    );
    config_error_if!(h == 0 || w == 0, "depths must not be empty, got {}", pred.shape());
    let truth = Usable::new(host_f32(truth)?, [b, h, w], range);
    if truth.images() == 0 {
        let total = zero_connected("depth_loss", &[pred])?;
        return Ok(DepthLoss { total, items: DepthLossItems::default(), images: 0, pixels: 0 });
    }
    let device = pred.device();
    let mask = Tensor::from_vec(truth.mask.clone(), pred.shape())?.to_device(device)?;
    let log_truth = Tensor::from_vec(truth.log.clone(), pred.shape())?.to_device(device)?;
    // `ln(1) = 0` where nothing counts: multiplying by the mask afterwards would keep the NaN of `ln(0) * 0`.
    let pred = pred.to_dtype(DType::F32)?;
    let diff = mask.where_cond(&pred, &pred.ones_like()?)?.log()?.sub(&log_truth)?;

    // The variance form of the loss: subtracting two large means would lose digits.
    let weight = truth.weights(1, device)?;
    let mean_of = |x: &Tensor| -> Result<Tensor> { Ok(x.sum([1, 2, 3], true)?.mul(&weight)?) };
    let mean = mean_of(&diff)?;
    let variance = mean_of(&diff.sub(&mean)?.mul(&mask)?.square()?)?;
    let bias = mean.square()?.mul_scalar(1.0 - cfg.variance_focus)?;
    let root = variance.add(&bias)?.add_scalar(SILOG_EPS)?.sqrt()?;
    let share = 1.0 / truth.images() as f32;
    let silog = root.mul(&truth.measured(device)?)?.sum_all()?.mul_scalar(cfg.silog_gain * share)?;

    let mut grad = Tensor::zeros_with([], DType::F32, device)?;
    for step in (0..cfg.grad_scales).map(|k| 1usize << k) {
        if cfg.grad_gain == 0.0 || (h <= step && w <= step) {
            break;
        }
        let coarse = |x: &Tensor| -> Result<Tensor> { Ok(x.slice(2, 0, h, step)?.slice(3, 0, w, step)?) };
        let (diff, mask, weight) = (coarse(&diff)?, coarse(&mask)?, truth.weights(step, device)?);
        for dim in [2, 3] {
            let n = diff.dims()[dim];
            if n < 2 {
                continue;
            }
            let both = mask.narrow(dim, 1, n - 1)?.mul(&mask.narrow(dim, 0, n - 1)?)?;
            let change = diff.narrow(dim, 1, n - 1)?.sub(&diff.narrow(dim, 0, n - 1)?)?.abs()?.mul(&both)?;
            grad = grad.add(&change.sum([1, 2, 3], true)?.mul(&weight)?.sum_all()?)?;
        }
    }
    let grad = grad.mul_scalar(cfg.grad_gain * share)?;
    // Both values in one read from the device.
    let terms = Tensor::cat(&[&silog.detach().reshape([1])?, &grad.detach().reshape([1])?], 0)?;
    let values = host_f32(&terms)?;
    Ok(DepthLoss {
        total: silog.add(&grad)?,
        items: DepthLossItems { silog: values[0], grad: values[1] },
        images: truth.images(),
        pixels: truth.counts(1).iter().sum(),
    })
}

/// The measured depths that count.
struct Usable {
    size: [usize; 3],
    /// 1 for a usable depth, else 0.
    mask: Vec<f32>,
    /// The logarithm of a usable depth, else 0.
    log: Vec<f32>,
}

impl Usable {
    fn new(truth: Vec<f32>, size: [usize; 3], range: &DepthRange) -> Self {
        let usable = |d: f32| DepthMap::is_valid(d) && range.contains(d);
        let mask = truth.iter().map(|&d| f32::from(u8::from(usable(d)))).collect();
        let log = truth.iter().map(|&d| if usable(d) { d.ln() } else { 0.0 }).collect();
        Usable { size, mask, log }
    }

    /// Usable depths per image on every `step`-th row and column.
    fn counts(&self, step: usize) -> Vec<usize> {
        let [b, h, w] = self.size;
        let image = |i: usize| &self.mask[i * h * w..(i + 1) * h * w];
        let row = |r: &[f32]| r.iter().step_by(step).filter(|&&m| m > 0.0).count();
        (0..b).map(|i| image(i).chunks_exact(w).step_by(step).map(row).sum()).collect()
    }

    fn images(&self) -> usize {
        self.counts(1).iter().filter(|&&n| n > 0).count()
    }

    fn per_image(&self, values: Vec<f32>, device: Device) -> Result<Tensor> {
        Ok(Tensor::from_vec(values, [self.size[0], 1, 1, 1])?.to_device(device)?)
    }

    /// `1 / counts(step)`, or 0 for an image without any.
    fn weights(&self, step: usize, device: Device) -> Result<Tensor> {
        let inverse = |n: usize| if n == 0 { 0.0 } else { 1.0 / n as f32 };
        self.per_image(self.counts(step).into_iter().map(inverse).collect(), device)
    }

    /// 1 for an image with usable depths, else 0.
    fn measured(&self, device: Device) -> Result<Tensor> {
        self.per_image(self.counts(1).into_iter().map(|n| f32::from(u8::from(n > 0))).collect(), device)
    }
}
