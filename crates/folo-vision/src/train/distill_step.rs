//! Per-step distillation helpers for [`super::Trainer`]: dual-scale VFM (`P5` + `P4`) target uploads,
//! adapter projections, cosine loss evaluation, and batched distillation epoch reporting.

use folo_core::{Device, Tensor};
use folo_data::Batch;

use crate::error::{Error, Result};
use crate::loss::distill::{DistillAdapters, DistillConfig, vfm_cosine_loss};

/// Per-batch reported distillation terms (normalized by batch size `B`, matching `LossItems`).
#[derive(Clone, Copy, Debug)]
pub(super) struct KdReport {
    pub(super) detector: Option<(f32, f32)>,
    pub(super) cwd: Option<f32>,
    pub(super) vfm: Option<f32>,
    pub(super) vfm_p4: Option<f32>,
    pub(super) iou: Option<f32>,
}

impl KdReport {
    pub(super) fn is_finite(self) -> bool {
        self.detector.is_none_or(|(c, d)| c.is_finite() && d.is_finite())
            && self.cwd.is_none_or(f32::is_finite)
            && self.vfm.is_none_or(f32::is_finite)
            && self.vfm_p4.is_none_or(f32::is_finite)
            && self.iou.is_none_or(f32::is_finite)
    }

    pub(super) fn note(self) -> String {
        let mut p = Vec::with_capacity(6);
        if let Some((c, d)) = self.detector {
            p.push(format!("cls {c}"));
            p.push(format!("dfl {d}"));
        }
        if let Some(w) = self.cwd {
            p.push(format!("cwd {w}"));
        }
        if let Some(v) = self.vfm {
            p.push(format!("vfm {v}"));
        }
        if let Some(v4) = self.vfm_p4 {
            p.push(format!("vfm_p4 {v4}"));
        }
        if let Some(i) = self.iou {
            p.push(format!("iou {i}"));
        }
        format!(" (distillation {})", p.join(", "))
    }
}

/// Device-resident detached VFM target/mask pairs for one training batch.
pub(super) struct VfmBatchTargets {
    pub(super) p5: Option<(Tensor, Tensor)>,
    pub(super) p4: Option<(Tensor, Tensor)>,
}

/// Projected student VFM predictions produced inside the detector forward pass.
pub(super) struct VfmStepPreds {
    pub(super) p5: Option<Tensor>,
    pub(super) p4: Option<Tensor>,
}

impl VfmStepPreds {
    pub(super) fn none() -> Self {
        Self { p5: None, p4: None }
    }

    pub(super) fn has_any(&self) -> bool {
        self.p5.is_some() || self.p4.is_some()
    }
}

/// Paired projected student features and detached VFM `(target, mask)` tensors for P5 and/or P4.
pub(super) struct VfmStepInputs {
    pub(super) p5: Option<(Tensor, (Tensor, Tensor))>,
    pub(super) p4: Option<(Tensor, (Tensor, Tensor))>,
}

impl VfmStepInputs {
    pub(super) fn zip(preds: VfmStepPreds, targets: VfmBatchTargets) -> Self {
        Self { p5: preds.p5.zip(targets.p5), p4: preds.p4.zip(targets.p4) }
    }

    pub(super) fn eval_losses(
        &self,
        distill: Option<&DistillConfig>,
        loss_finite: bool,
    ) -> Result<(Option<Tensor>, Option<Tensor>)> {
        let Some(d) = distill.filter(|_| loss_finite) else {
            return Ok((None, None));
        };
        let p5 = match &self.p5 {
            Some((pred, (vt, vm))) if d.vfm_gain > 0.0 => Some(vfm_cosine_loss(pred, vt, vm, d.vfm_gain)?),
            _ => None,
        };
        let p4 = match &self.p4 {
            Some((pred, (vt, vm))) if d.vfm_p4_gain > 0.0 => {
                Some(vfm_cosine_loss(pred, vt, vm, d.vfm_p4_gain)?)
            }
            _ => None,
        };
        Ok((p5, p4))
    }
}

fn upload_vfm_pair(
    target: Option<Vec<f32>>,
    mask: Option<Vec<f32>>,
    shape: Option<[usize; 4]>,
    device: Device,
    tag: &str,
) -> Result<(Tensor, Tensor)> {
    let vt = target.ok_or_else(|| Error::Failed(format!("missing {tag}_target in batch")))?;
    let vm = mask.ok_or_else(|| Error::Failed(format!("missing {tag}_mask in batch")))?;
    let [vb, vc, vh, vw] = shape.ok_or_else(|| Error::Failed(format!("missing {tag}_shape in batch")))?;
    Ok((
        Tensor::from_vec(vt, [vb, vc, vh, vw])?.to_device(device)?,
        Tensor::from_vec(vm, [vb, 1, vh, vw])?.to_device(device)?,
    ))
}

/// Upload active P5 and/or P4 VFM target/mask buffers from `batch` to `device` under `no_grad`.
pub(super) fn load_vfm_batch_targets(
    batch: &mut Batch,
    distill: Option<&DistillConfig>,
    device: Device,
) -> Result<VfmBatchTargets> {
    let want_p5 = distill.is_some_and(DistillConfig::has_vfm_p5);
    let want_p4 = distill.is_some_and(DistillConfig::has_vfm_p4);
    if !want_p5 && !want_p4 {
        return Ok(VfmBatchTargets { p5: None, p4: None });
    }
    let _g = folo_core::no_grad();
    let p5 = want_p5
        .then(|| {
            upload_vfm_pair(batch.vfm_target.take(), batch.vfm_mask.take(), batch.vfm_shape, device, "vfm")
        })
        .transpose()?;
    let p4 = want_p4
        .then(|| {
            upload_vfm_pair(
                batch.vfm_p4_target.take(),
                batch.vfm_p4_mask.take(),
                batch.vfm_p4_shape,
                device,
                "vfm_p4",
            )
        })
        .transpose()?;
    Ok(VfmBatchTargets { p5, p4 })
}

/// Project active student neck features (`pyr[2]` for P5, `pyr[1]` for P4) through training-only VFM adapters.
pub(super) fn project_vfm_scales(
    adapters: Option<&DistillAdapters>,
    pyr: &[Tensor; 3],
    want_p5: bool,
    want_p4: bool,
) -> Result<VfmStepPreds> {
    if !want_p5 && !want_p4 {
        return Ok(VfmStepPreds::none());
    }
    let ad = adapters.expect("vfm distill adapters");
    let p5 = want_p5.then(|| ad.project_vfm_p5(&pyr[2])).transpose()?;
    let p4 = want_p4.then(|| ad.project_vfm_p4(&pyr[1])).transpose()?;
    Ok(VfmStepPreds { p5, p4 })
}

/// Format the end-of-epoch distillation summary log line (means across the epoch and its first/last quarters).
pub(super) fn distill_line(e: u32, items: &[KdReport]) -> String {
    let has_det = items.iter().any(|r| r.detector.is_some());
    let has_cwd = items.iter().any(|r| r.cwd.is_some());
    let has_vfm = items.iter().any(|r| r.vfm.is_some());
    let has_vfm_p4 = items.iter().any(|r| r.vfm_p4.is_some());
    let has_iou = items.iter().any(|r| r.iou.is_some());
    let mean = |s: &[KdReport]| {
        let n = s.len().max(1) as f64;
        let sum = s.iter().fold([0f64; 6], |a, r| {
            let (c, d) = r.detector.unwrap_or((0.0, 0.0));
            [
                a[0] + c as f64,
                a[1] + d as f64,
                a[2] + r.cwd.unwrap_or(0.0) as f64,
                a[3] + r.vfm.unwrap_or(0.0) as f64,
                a[4] + r.vfm_p4.unwrap_or(0.0) as f64,
                a[5] + r.iou.unwrap_or(0.0) as f64,
            ]
        });
        let mut parts = Vec::with_capacity(5);
        if has_det {
            parts.push(format!("cls {:.5} dfl {:.5}", sum[0] / n, sum[1] / n));
        }
        if has_cwd {
            parts.push(format!("cwd {:.5}", sum[2] / n));
        }
        if has_vfm {
            parts.push(format!("vfm {:.5}", sum[3] / n));
        }
        if has_vfm_p4 {
            parts.push(format!("vfm_p4 {:.5}", sum[4] / n));
        }
        if has_iou {
            parts.push(format!("iou {:.5}", sum[5] / n));
        }
        parts.join(" ")
    };
    let q = items.len().div_ceil(4);
    format!(
        "epoch {}: distillation {} over {} batches (first quarter {}, last quarter {})",
        e + 1,
        mean(items),
        items.len(),
        mean(&items[..q]),
        mean(&items[items.len() - q..])
    )
}
