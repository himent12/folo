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
    fn scalars(self) -> [(&'static str, Option<f32>); 4] {
        [("cwd", self.cwd), ("vfm", self.vfm), ("vfm_p4", self.vfm_p4), ("iou", self.iou)]
    }

    pub(super) fn is_finite(self) -> bool {
        self.detector.is_none_or(|(c, d)| c.is_finite() && d.is_finite())
            && self.scalars().into_iter().all(|(_, v)| v.is_none_or(f32::is_finite))
    }

    pub(super) fn note(self) -> String {
        let mut p = Vec::with_capacity(6);
        if let Some((c, d)) = self.detector {
            p.push(format!("cls {c}"));
            p.push(format!("dfl {d}"));
        }
        for (k, v) in self.scalars() {
            if let Some(v) = v {
                p.push(format!("{k} {v}"));
            }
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
        let eval = |slot: &Option<(Tensor, (Tensor, Tensor))>, gain: f32| match slot {
            Some((pred, (vt, vm))) if gain > 0.0 => Some(vfm_cosine_loss(pred, vt, vm, gain)).transpose(),
            _ => Ok(None),
        };
        Ok((eval(&self.p5, d.vfm_gain)?, eval(&self.p4, d.vfm_p4_gain)?))
    }
}

fn upload_vfm_pair(
    want: bool,
    target: Option<Vec<f32>>,
    mask: Option<Vec<f32>>,
    shape: Option<[usize; 4]>,
    device: Device,
    tag: &str,
) -> Result<Option<(Tensor, Tensor)>> {
    if !want {
        return Ok(None);
    }
    let vt = target.ok_or_else(|| Error::Failed(format!("missing {tag}_target in batch")))?;
    let vm = mask.ok_or_else(|| Error::Failed(format!("missing {tag}_mask in batch")))?;
    let [vb, vc, vh, vw] = shape.ok_or_else(|| Error::Failed(format!("missing {tag}_shape in batch")))?;
    Ok(Some((
        Tensor::from_vec(vt, [vb, vc, vh, vw])?.to_device(device)?,
        Tensor::from_vec(vm, [vb, 1, vh, vw])?.to_device(device)?,
    )))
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
    Ok(VfmBatchTargets {
        p5: upload_vfm_pair(
            want_p5,
            batch.vfm_target.take(),
            batch.vfm_mask.take(),
            batch.vfm_shape,
            device,
            "vfm",
        )?,
        p4: upload_vfm_pair(
            want_p4,
            batch.vfm_p4_target.take(),
            batch.vfm_p4_mask.take(),
            batch.vfm_p4_shape,
            device,
            "vfm_p4",
        )?,
    })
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
    let has_s = std::array::from_fn::<_, 4, _>(|i| items.iter().any(|r| r.scalars()[i].1.is_some()));
    let mean = |s: &[KdReport]| {
        let n = s.len().max(1) as f64;
        let sum = s.iter().fold([0f64; 6], |mut a, r| {
            let (c, d) = r.detector.unwrap_or((0.0, 0.0));
            (a[0], a[1]) = (a[0] + c as f64, a[1] + d as f64);
            for (i, (_, v)) in r.scalars().into_iter().enumerate() {
                a[i + 2] += v.unwrap_or(0.0) as f64;
            }
            a
        });
        let mut parts = Vec::with_capacity(5);
        if has_det {
            parts.push(format!("cls {:.5} dfl {:.5}", sum[0] / n, sum[1] / n));
        }
        for (i, k) in ["cwd", "vfm", "vfm_p4", "iou"].into_iter().enumerate() {
            if has_s[i] {
                parts.push(format!("{k} {:.5}", sum[i + 2] / n));
            }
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
