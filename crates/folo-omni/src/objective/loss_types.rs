//! Output loss types ([`OmniLossValues`], [`OmniLoss`]) and internal on-device packed loss /
//! perception-reuse helpers for [`super::OmniObjective`].

use folo_core::{DType, Device, Tensor, with_autocast};
use serde::{Deserialize, Serialize};

#[cfg(target_arch = "wasm32")]
use crate::error::OmniError;
use crate::error::Result;
use crate::model::{FuturePyramid, OmniPerceptionContext};

/// Number of packed scalar loss components in [`OmniLossValues`] / [`OmniLossTensors::pack_12`].
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
pub(crate) const NUM_LOSS_SLOTS: usize = 12;

/// Pure scalar breakdown of every loss component emitted by [`super::OmniObjective`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct OmniLossValues {
    /// Total weighted loss value.
    pub total: f32,
    /// Object- and motion-weighted Rectified Flow loss.
    pub flow: f32,
    /// Multi-scale (`P3 + P4 + P5`) EMA teacher-encoder self-perceptual feature loss (`0.0` when disabled).
    #[serde(default)]
    pub perceptual: f32,
    /// Two-point Straight-Flow trajectory rectification MSE (`0.0` when disabled).
    #[serde(default)]
    pub straightness: f32,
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
    /// Causal [`crate::ActionPriorHead`] supervision loss (`0.0` when disabled).
    #[serde(default)]
    pub action_prior: f32,
}

impl OmniLossValues {
    pub(crate) fn vision_only(loss: &Tensor) -> Result<Self> {
        let det = with_autocast(false, || loss.detach().to_device(Device::Cpu)?.item::<f32>())?;
        Ok(Self { total: det, det, ..Self::default() })
    }

    pub(crate) fn as_array(&self) -> [f32; NUM_LOSS_SLOTS] {
        [
            self.total,
            self.flow,
            self.perceptual,
            self.straightness,
            self.det,
            self.future_feat,
            self.future_det,
            self.temporal_det,
            self.shortcut,
            self.reward,
            self.done,
            self.action_prior,
        ]
    }

    /// True if all scalar loss values are finite.
    pub fn is_finite(&self) -> bool {
        self.as_array().iter().all(|v| v.is_finite())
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
    /// Two-point Straight-Flow trajectory rectification MSE (`0.0` when disabled).
    pub straightness: f32,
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
    /// Causal [`crate::ActionPriorHead`] supervision loss (`0.0` when disabled or absent).
    pub action_prior: f32,
    /// Detached causal `t = 0` future pyramid fed into `PredictiveFusionGate` during
    /// `TemporalOcclusionTraining` (`None` when temporal occlusion training is inactive).
    pub temporal_prior: Option<FuturePyramid>,
}

impl OmniLoss {
    pub(super) fn vision_only(total: Tensor) -> Result<Self> {
        let values = OmniLossValues::vision_only(&total)?;
        Ok(Self::from_values(total, values, None))
    }

    pub(super) fn from_values(
        total: Tensor,
        v: OmniLossValues,
        temporal_prior: Option<FuturePyramid>,
    ) -> Self {
        Self {
            total,
            total_value: v.total,
            flow: v.flow,
            perceptual: v.perceptual,
            straightness: v.straightness,
            det: v.det,
            future_feat: v.future_feat,
            future_det: v.future_det,
            temporal_det: v.temporal_det,
            shortcut: v.shortcut,
            reward: v.reward,
            done: v.done,
            action_prior: v.action_prior,
            temporal_prior,
        }
    }

    /// Extract the pure copyable [`OmniLossValues`] scalar summary.
    pub fn values(&self) -> OmniLossValues {
        OmniLossValues {
            total: self.total_value,
            flow: self.flow,
            perceptual: self.perceptual,
            straightness: self.straightness,
            det: self.det,
            future_feat: self.future_feat,
            future_det: self.future_det,
            temporal_det: self.temporal_det,
            shortcut: self.shortcut,
            reward: self.reward,
            done: self.done,
            action_prior: self.action_prior,
        }
    }

    /// True if every reported loss component is finite.
    pub fn is_finite(&self) -> bool {
        self.values().is_finite()
    }
}

#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
pub(crate) struct StepPerceptionReuse {
    pub(crate) ctx: Option<OmniPerceptionContext>,
    pub(crate) live_n3: Tensor,
    pub(crate) clean_lanes: Vec<bool>,
}

#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
#[derive(Debug, Clone)]
pub(crate) struct OmniLossTensors {
    pub(crate) total: Tensor,
    pub(crate) known_finite: bool,
    pub(crate) flow: Option<Tensor>,
    pub(crate) perceptual: Option<Tensor>,
    pub(crate) straightness: Option<Tensor>,
    pub(crate) det: Option<Tensor>,
    pub(crate) future_feat: Option<Tensor>,
    pub(crate) future_det: Option<Tensor>,
    pub(crate) temporal_det: Option<Tensor>,
    pub(crate) shortcut: Option<Tensor>,
    pub(crate) reward: Option<Tensor>,
    pub(crate) done: Option<Tensor>,
    pub(crate) action_prior: Option<Tensor>,
    pub(crate) temporal_prior: Option<FuturePyramid>,
}

#[cfg(target_arch = "wasm32")]
pub(super) fn guard_wasm32_gpu_readback(device: Device, fn_name: &str) -> Result<()> {
    if !device.is_cpu() {
        return Err(OmniError::Invalid(format!(
            "OmniObjective::{fn_name}: synchronous GPU scalar readback is unsupported on wasm32 WebGPU"
        )));
    }
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
impl OmniLossTensors {
    fn components(&mut self) -> [&mut Option<Tensor>; NUM_LOSS_SLOTS - 1] {
        [
            &mut self.flow,
            &mut self.perceptual,
            &mut self.straightness,
            &mut self.det,
            &mut self.future_feat,
            &mut self.future_det,
            &mut self.temporal_det,
            &mut self.shortcut,
            &mut self.reward,
            &mut self.done,
            &mut self.action_prior,
        ]
    }

    /// Accumulate detached metrics in step order while preserving the total's BPTT graph.
    pub(crate) fn accumulate(sum: &mut Option<Self>, mut step: Self) -> Result<()> {
        if let Some(acc) = sum {
            acc.known_finite &= step.known_finite;
            for (dst, src) in acc.components().into_iter().zip(step.components()) {
                if let Some(t) = src.take() {
                    let value = t.detach();
                    *dst = Some(match dst.take() {
                        Some(prev) => prev.add(&value)?,
                        None => value,
                    });
                }
            }
            acc.total = acc.total.add(&step.total)?;
        } else {
            for metric in step.components() {
                *metric = metric.as_ref().map(Tensor::detach);
            }
            step.temporal_prior = None;
            *sum = Some(step);
        }
        Ok(())
    }

    pub(crate) fn average(mut self, steps: usize) -> Result<Self> {
        if steps > 1 {
            let scale = 1.0f32 / steps as f32;
            with_autocast(false, || -> Result<()> {
                self.total = self.total.mul_scalar(scale)?;
                for t in self.components().into_iter().flatten() {
                    *t = t.mul_scalar(scale)?;
                }
                Ok(())
            })?;
        }
        Ok(self)
    }
}

impl OmniLossTensors {
    pub(crate) fn pack_12(&self, device: Device) -> Result<Tensor> {
        with_autocast(false, || -> Result<Tensor> {
            let opt = |t: &Option<Tensor>| -> Result<Tensor> {
                match t {
                    Some(v) => Ok(v.detach().reshape([1])?),
                    None => Ok(Tensor::zeros_with([1], DType::F32, device)?),
                }
            };
            Ok(Tensor::cat(
                &[
                    self.total.detach().reshape([1])?,
                    opt(&self.flow)?,
                    opt(&self.perceptual)?,
                    opt(&self.straightness)?,
                    opt(&self.det)?,
                    opt(&self.future_feat)?,
                    opt(&self.future_det)?,
                    opt(&self.temporal_det)?,
                    opt(&self.shortcut)?,
                    opt(&self.reward)?,
                    opt(&self.done)?,
                    opt(&self.action_prior)?,
                ],
                0,
            )?)
        })
    }

    pub(crate) fn values_from_array(vals: &[f32; NUM_LOSS_SLOTS]) -> OmniLossValues {
        OmniLossValues {
            total: vals[0],
            flow: vals[1],
            perceptual: vals[2],
            straightness: vals[3],
            det: vals[4],
            future_feat: vals[5],
            future_det: vals[6],
            temporal_det: vals[7],
            shortcut: vals[8],
            reward: vals[9],
            done: vals[10],
            action_prior: vals[11],
        }
    }

    pub(crate) fn download_values(&self, device: Device) -> Result<OmniLossValues> {
        #[cfg(target_arch = "wasm32")]
        guard_wasm32_gpu_readback(device, "download_values")?;
        let vals = with_autocast(false, || -> Result<Vec<f32>> {
            Ok(self.pack_12(device)?.to_device(Device::Cpu)?.to_vec::<f32>()?)
        })?;
        Ok(Self::values_from_array(&vals.as_chunks::<NUM_LOSS_SLOTS>().0[0]))
    }

    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub(crate) fn download_packed_many(packed: &[Tensor]) -> Result<Vec<OmniLossValues>> {
        if packed.is_empty() {
            return Ok(Vec::new());
        }
        #[cfg(target_arch = "wasm32")]
        guard_wasm32_gpu_readback(packed[0].device(), "download_packed_many")?;
        let vals = with_autocast(false, || -> Result<Vec<f32>> {
            let joined = if packed.len() == 1 { packed[0].clone() } else { Tensor::cat(packed, 0)? };
            Ok(joined.to_device(Device::Cpu)?.to_vec::<f32>()?)
        })?;
        Ok(vals.as_chunks::<NUM_LOSS_SLOTS>().0.iter().map(Self::values_from_array).collect())
    }

    pub(crate) fn into_omni_loss(self, device: Device) -> Result<OmniLoss> {
        let v = self.download_values(device)?;
        Ok(OmniLoss::from_values(self.total, v, self.temporal_prior))
    }
}
