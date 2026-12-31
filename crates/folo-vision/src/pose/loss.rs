//! The keypoint loss: `1 - OKS` per keypoint and BCE on visibility, with analytic gradients.

use folo_core::{DType, Tensor, is_grad_enabled};
use serde::{Deserialize, Serialize};

use super::decode_point;
use crate::error::Result;
use crate::loss::zero_connected;
use crate::task_head::host_f32;

/// Added to an object's area, as in YOLO-pose.
const AREA_EPS: f32 = 1e-9;

/// Gains of the two keypoint terms. The defaults are YOLO-pose's.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct KeypointLossConfig {
    /// Gain of the position term.
    pub keypoint_gain: f32,
    /// Gain of the visibility term. It does not apply to layouts without visibility.
    pub visibility_gain: f32,
}

impl Default for KeypointLossConfig {
    fn default() -> Self {
        KeypointLossConfig { keypoint_gain: 12.0, visibility_gain: 1.0 }
    }
}

/// The keypoints one anchor should predict.
#[derive(Clone, Copy, Debug)]
pub struct KeypointTarget<'a> {
    /// Centre of the anchor's cell in input pixels.
    pub anchor: [f32; 2],
    /// Stride of the anchor's level.
    pub stride: f32,
    /// Area of the object's box in square input pixels.
    pub area: f32,
    /// Each keypoint in input pixels, `None` when it is not labelled.
    pub keypoints: &'a [Option<[f32; 2]>],
}

/// The keypoint terms after their gains.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub struct KeypointLossItems {
    /// `1 - OKS`.
    pub keypoint: f32,
    /// Visibility BCE.
    pub visibility: f32,
}

impl KeypointLossItems {
    /// The sum of both terms.
    pub fn total(&self) -> f32 {
        self.keypoint + self.visibility
    }
}

/// YOLO-pose's keypoint loss of `raw` `[P, K * D]`, one row per target.
///
/// A labelled keypoint at distance `d` from its place costs `1 - exp(-d² / (2 (2σ)² area))`, one minus its part of
/// OKS. An object's keypoints are weighted by `K / labelled`, and the sum is divided by `P * K`. With three values
/// per keypoint, the third is trained by binary cross-entropy to tell labelled keypoints from the others. Without
/// targets, the loss is 0 with zero gradients.
pub fn keypoint_loss(
    raw: &Tensor,
    targets: &[KeypointTarget],
    sigmas: &[f32],
    cfg: &KeypointLossConfig,
) -> Result<(Tensor, KeypointLossItems)> {
    let k = sigmas.len();
    let d = match raw.dims() {
        &[p, n] if p == targets.len() && k > 0 && (n == 2 * k || n == 3 * k) => n / k,
        _ => {
            return Err(crate::Error::Config(format!(
                "keypoint_loss: predictions {} for {} objects with {k} keypoints",
                raw.shape(),
                targets.len()
            )));
        }
    };
    config_error_if!(raw.dtype() != DType::F32, "keypoint_loss needs F32 predictions, got {}", raw.dtype());
    config_error_if!(
        targets.iter().any(|t| t.keypoints.len() != k),
        "keypoint_loss: an object does not have {k} keypoints"
    );
    config_error_if!(
        !sigmas.iter().all(|s| s.is_finite() && *s > 0.0),
        "keypoint sigmas must be positive, got {sigmas:?}"
    );
    config_error_if!(
        !targets.iter().all(|t| t.area.is_finite() && t.area >= 0.0),
        "keypoint_loss: the area of an object must be finite and not negative"
    );
    if targets.is_empty() {
        return Ok((zero_connected("keypoint_loss", &[raw])?, KeypointLossItems::default()));
    }
    let values = host_f32(raw)?;
    let mut grad = vec![0.0f32; values.len()];
    let share = 1.0 / (targets.len() * k) as f32;
    let (mut position, mut visibility) = (0.0f64, 0.0f64);
    for ((t, row), grad) in targets.iter().zip(values.chunks_exact(k * d)).zip(grad.chunks_exact_mut(k * d)) {
        let labelled = t.keypoints.iter().flatten().count();
        let weight = share * k as f32 / labelled.max(1) as f32;
        for (((point, sigma), v), g) in
            t.keypoints.iter().zip(sigmas).zip(row.chunks_exact(d)).zip(grad.chunks_exact_mut(d))
        {
            if let Some(want) = point {
                let at = decode_point([v[0], v[1]], t.anchor, t.stride);
                let [dx, dy] = [at[0] - want[0], at[1] - want[1]];
                let spread = 2.0 * (2.0 * sigma).powi(2) * (t.area + AREA_EPS);
                let e = (dx * dx + dy * dy) / spread;
                position += f64::from(weight * -(-e).exp_m1());
                // d(1 - exp(-e)) / d raw, where a raw unit moves the point by two strides.
                let slope = cfg.keypoint_gain * weight * (-e).exp() * 2.0 / spread * 2.0 * t.stride;
                (g[0], g[1]) = (slope * dx, slope * dy);
            }
            if d == 3 {
                let (z, seen) = (v[2], f32::from(point.is_some()));
                visibility += f64::from(share * (z.max(0.0) - z * seen + (-z.abs()).exp().ln_1p()));
                g[2] = cfg.visibility_gain * share * (1.0 / (1.0 + (-z).exp()) - seen);
            }
        }
    }
    let items = KeypointLossItems {
        keypoint: position as f32 * cfg.keypoint_gain,
        visibility: visibility as f32 * cfg.visibility_gain,
    };
    let value = Tensor::from_vec(vec![items.total()], [])?.to_device(raw.device())?;
    if !(is_grad_enabled() && raw.requires_grad()) {
        return Ok((value, items));
    }
    let grad = Tensor::from_vec(grad, raw.shape())?.to_device(raw.device())?;
    let loss = Tensor::custom_op_only_saved("keypoint_loss", &[raw], &[], value, move |g| {
        Ok(vec![Some(grad.mul(g)?)])
    })?;
    Ok((loss, items))
}
