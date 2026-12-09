//! Scalar and on-device loss breakdown types emitted by [`super::OmniObjective`].

use folo_core::{DType, Device, Tensor, with_autocast};
use serde::{Deserialize, Serialize};

use crate::error::Result;
use crate::model::FuturePyramid;

/// Pure scalar breakdown of every loss component emitted by [`super::OmniObjective`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct OmniLossValues {
    /// Total weighted loss value.
    pub total: f32,
    /// Object- and motion-weighted Rectified Flow loss (`x1`-MSE + Charbonnier L1 + edge MSE).
    pub flow: f32,
    /// Multi-scale (`P3 + P4 + P5`) EMA teacher-encoder self-perceptual feature loss (`0.0` when disabled).
    #[serde(default)]
    pub perceptual: f32,
    /// Current-frame detection loss (`box + cls + dfl + iou`).
    pub det: f32,
    /// Calibrated JEPA future feature pyramid loss.
    pub future_feat: f32,
    /// Calibrated anticipatory future detection loss.
    pub future_det: f32,
    /// Temporal occlusion/corruption recovery detection loss through `PredictiveFusionGate`.
    pub temporal_det: f32,
    /// Rectified-Flow self-consistency / shortcut distillation velocity MSE.
    pub shortcut: f32,
    /// Auxiliary symlog reward MSE.
    pub reward: f32,
    /// Auxiliary 2-class done cross-entropy.
    pub done: f32,
}

impl OmniLossValues {
    /// True if all scalar loss values are finite.
    pub fn is_finite(&self) -> bool {
        self.total.is_finite()
            && self.flow.is_finite()
            && self.perceptual.is_finite()
            && self.det.is_finite()
            && self.future_feat.is_finite()
            && self.future_det.is_finite()
            && self.temporal_det.is_finite()
            && self.shortcut.is_finite()
            && self.reward.is_finite()
            && self.done.is_finite()
    }
}

/// Differentiable total loss plus scalar breakdowns returned by [`super::OmniObjective`].
#[derive(Debug, Clone)]
pub struct OmniLoss {
    /// Scalar differentiable total loss tensor on the model's device.
    pub total: Tensor,
    /// Scalar value of `total`.
    pub total_value: f32,
    /// Object- and motion-weighted Rectified Flow loss.
    pub flow: f32,
    /// Multi-scale (`P3 + P4 + P5`) EMA teacher-encoder self-perceptual feature loss (`0.0` when disabled).
    pub perceptual: f32,
    /// Current-frame detection loss.
    pub det: f32,
    /// Calibrated JEPA future feature pyramid loss.
    pub future_feat: f32,
    /// Calibrated anticipatory future detection loss.
    pub future_det: f32,
    /// Temporal occlusion/corruption recovery detection loss.
    pub temporal_det: f32,
    /// Shortcut self-consistency velocity MSE (`0.0` when disabled).
    pub shortcut: f32,
    /// Auxiliary symlog reward MSE (`0.0` when disabled or absent).
    pub reward: f32,
    /// Auxiliary 2-class done cross-entropy (`0.0` when disabled or absent).
    pub done: f32,
    /// Detached causal `t = 0` future pyramid fed into `PredictiveFusionGate` during
    /// `TemporalOcclusionTraining` (`None` when temporal occlusion training is inactive).
    pub temporal_prior: Option<FuturePyramid>,
}

impl OmniLoss {
    /// Extract the pure copyable [`OmniLossValues`] scalar summary.
    pub fn values(&self) -> OmniLossValues {
        OmniLossValues {
            total: self.total_value,
            flow: self.flow,
            perceptual: self.perceptual,
            det: self.det,
            future_feat: self.future_feat,
            future_det: self.future_det,
            temporal_det: self.temporal_det,
            shortcut: self.shortcut,
            reward: self.reward,
            done: self.done,
        }
    }

    /// True if every reported loss component is finite.
    pub fn is_finite(&self) -> bool {
        self.values().is_finite()
    }
}

/// On-device scalar loss tensors produced before host readback so multi-step BPTT unrolls can
/// accumulate across all steps and pay only ONE packed GPU→CPU transfer at the end.
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
#[derive(Debug, Clone)]
pub(crate) struct OmniLossTensors {
    pub(crate) total: Tensor,
    pub(crate) flow: Option<Tensor>,
    pub(crate) perceptual: Option<Tensor>,
    pub(crate) det: Option<Tensor>,
    pub(crate) future_feat: Option<Tensor>,
    pub(crate) future_det: Option<Tensor>,
    pub(crate) temporal_det: Option<Tensor>,
    pub(crate) shortcut: Option<Tensor>,
    pub(crate) reward: Option<Tensor>,
    pub(crate) done: Option<Tensor>,
    pub(crate) temporal_prior: Option<FuturePyramid>,
}

#[cfg(target_arch = "wasm32")]
pub(super) fn guard_wasm32_gpu_readback(device: Device, fn_name: &str) -> Result<()> {
    if !device.is_cpu() {
        return Err(crate::error::OmniError::Invalid(format!(
            "OmniObjective::{fn_name}: synchronous GPU scalar readback is unsupported on wasm32 WebGPU"
        )));
    }
    Ok(())
}

impl OmniLossTensors {
    /// Pack and download `[total, flow, perceptual, det, future_feat, future_det, temporal_det, shortcut, reward, done]`
    /// in a single GPU→CPU transfer.
    pub(crate) fn download_values(&self, device: Device) -> Result<OmniLossValues> {
        #[cfg(target_arch = "wasm32")]
        guard_wasm32_gpu_readback(device, "download_values")?;
        let vals = with_autocast(false, || -> Result<Vec<f32>> {
            let zero = || Tensor::zeros_with([1], DType::F32, device);
            let opt = |t: &Option<Tensor>| -> Result<Tensor> {
                match t {
                    Some(v) => Ok(v.detach().reshape([1])?),
                    None => Ok(zero()?),
                }
            };
            let packed = Tensor::cat(
                &[
                    self.total.detach().reshape([1])?,
                    opt(&self.flow)?,
                    opt(&self.perceptual)?,
                    opt(&self.det)?,
                    opt(&self.future_feat)?,
                    opt(&self.future_det)?,
                    opt(&self.temporal_det)?,
                    opt(&self.shortcut)?,
                    opt(&self.reward)?,
                    opt(&self.done)?,
                ],
                0,
            )?;
            Ok(packed.to_device(Device::Cpu)?.to_vec::<f32>()?)
        })?;
        Ok(OmniLossValues {
            total: vals[0],
            flow: vals[1],
            perceptual: vals[2],
            det: vals[3],
            future_feat: vals[4],
            future_det: vals[5],
            temporal_det: vals[6],
            shortcut: vals[7],
            reward: vals[8],
            done: vals[9],
        })
    }

    pub(crate) fn into_omni_loss(self, device: Device) -> Result<OmniLoss> {
        let v = self.download_values(device)?;
        Ok(OmniLoss {
            total: self.total,
            total_value: v.total,
            flow: v.flow,
            perceptual: v.perceptual,
            det: v.det,
            future_feat: v.future_feat,
            future_det: v.future_det,
            temporal_det: v.temporal_det,
            shortcut: v.shortcut,
            reward: v.reward,
            done: v.done,
            temporal_prior: self.temporal_prior,
        })
    }
}
