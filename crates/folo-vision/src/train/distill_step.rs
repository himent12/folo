//! Per-step VFM target uploads, pyramid projections, patch affinity and epoch reporting.

use folo_core::{Device, Tensor};
use folo_data::Batch;

use crate::error::{Error, Result};
use crate::loss::distill::{DistillAdapters, DistillConfig, vfm_cosine_loss, vfm_relation_loss};

/// Per-batch reported distillation terms (normalized by batch size `B`, matching `LossItems`).
#[derive(Clone, Copy, Debug)]
pub(super) struct KdReport {
    pub(super) detector: Option<(f32, f32)>,
    pub(super) cwd: Option<f32>,
    pub(super) vfm: Option<f32>,
    pub(super) vfm_p4: Option<f32>,
    pub(super) vfm_p3: Option<f32>,
    pub(super) vfm_rel: Option<f32>,
    pub(super) iou: Option<f32>,
}

impl KdReport {
    const KEYS: [&'static str; 6] = ["cwd", "vfm", "vfm_p4", "vfm_p3", "vfm_rel", "iou"];

    fn scalars(self) -> [Option<f32>; 6] {
        [self.cwd, self.vfm, self.vfm_p4, self.vfm_p3, self.vfm_rel, self.iou]
    }

    pub(super) fn is_finite(self) -> bool {
        self.detector.is_none_or(|(c, d)| c.is_finite() && d.is_finite())
            && self.scalars().into_iter().all(|v| v.is_none_or(f32::is_finite))
    }

    pub(super) fn note(self) -> String {
        let mut p = Vec::with_capacity(8);
        if let Some((c, d)) = self.detector {
            p.push(format!("cls {c}"));
            p.push(format!("dfl {d}"));
        }
        for (k, v) in Self::KEYS.into_iter().zip(self.scalars()) {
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
    pub(super) p3: Option<(Tensor, Tensor)>,
}

/// Projected cosine predictions and the raw neck P5 tap used only for patch affinity.
#[derive(Default)]
pub(super) struct VfmStepPreds {
    p5: Option<Tensor>,
    p4: Option<Tensor>,
    p3: Option<Tensor>,
    raw_p5: Option<Tensor>,
}

pub(super) struct VfmStepInputs {
    pub(super) preds: VfmStepPreds,
    pub(super) targets: VfmBatchTargets,
}

impl VfmStepInputs {
    /// P5, P4, P3 cosine losses and P5 patch affinity, sharing the uploaded P5 target.
    pub(super) fn eval_losses(
        &self,
        distill: Option<&DistillConfig>,
        loss_finite: bool,
    ) -> Result<[Option<Tensor>; 4]> {
        let Some(d) = distill.filter(|_| loss_finite) else {
            return Ok(Default::default());
        };
        let (p, t) = (&self.preds, &self.targets);
        let cosine = |pred: &Option<Tensor>, pair: &Option<(Tensor, Tensor)>, gain| {
            pred.as_ref().zip(pair.as_ref()).map(|(x, (vt, vm))| vfm_cosine_loss(x, vt, vm, gain)).transpose()
        };
        Ok([
            cosine(&p.p5, &t.p5, d.vfm_gain)?,
            cosine(&p.p4, &t.p4, d.vfm_p4_gain)?,
            cosine(&p.p3, &t.p3, d.vfm_p3_gain)?,
            p.raw_p5
                .as_ref()
                .zip(t.p5.as_ref())
                .map(|(x, (vt, vm))| vfm_relation_loss(x, vt, vm, d.vfm_rel_gain))
                .transpose()?,
        ])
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

/// Upload active VFM target/mask buffers from `batch` to `device` under `no_grad`.
pub(super) fn load_vfm_batch_targets(
    batch: &mut Batch,
    distill: Option<&DistillConfig>,
    device: Device,
) -> Result<VfmBatchTargets> {
    let want_p5 = distill.is_some_and(|d| d.has_vfm_p5() || d.has_vfm_rel());
    let want_p4 = distill.is_some_and(DistillConfig::has_vfm_p4);
    let want_p3 = distill.is_some_and(DistillConfig::has_vfm_p3);
    if !want_p5 && !want_p4 && !want_p3 {
        return Ok(VfmBatchTargets { p5: None, p4: None, p3: None });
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
        p3: upload_vfm_pair(
            want_p3,
            batch.vfm_p3_target.take(),
            batch.vfm_p3_mask.take(),
            batch.vfm_p3_shape,
            device,
            "vfm_p3",
        )?,
    })
}

/// Only cosine losses need projections. A relation-only run has no adapters.
pub(super) fn project_vfm_scales(
    adapters: Option<&DistillAdapters>,
    pyr: &[Tensor; 3],
    distill: Option<&DistillConfig>,
) -> Result<VfmStepPreds> {
    let Some(d) = distill else { return Ok(VfmStepPreds::default()) };
    let ad = || adapters.expect("active cosine loss requires VFM adapters");
    Ok(VfmStepPreds {
        p5: d.has_vfm_p5().then(|| ad().project_vfm_p5(&pyr[2])).transpose()?,
        p4: d.has_vfm_p4().then(|| ad().project_vfm_p4(&pyr[1])).transpose()?,
        p3: d.has_vfm_p3().then(|| ad().project_vfm_p3(&pyr[0])).transpose()?,
        raw_p5: d.has_vfm_rel().then(|| pyr[2].clone()),
    })
}

/// Format the end-of-epoch distillation summary log line (means across the epoch and its first/last quarters).
pub(super) fn distill_line(e: u32, items: &[KdReport]) -> String {
    let has_det = items.iter().any(|r| r.detector.is_some());
    let has_s = std::array::from_fn::<_, 6, _>(|i| items.iter().any(|r| r.scalars()[i].is_some()));
    let mean = |s: &[KdReport]| {
        let n = s.len().max(1) as f64;
        let sum = s.iter().fold([0f64; 8], |mut a, r| {
            let (c, d) = r.detector.unwrap_or((0.0, 0.0));
            (a[0], a[1]) = (a[0] + c as f64, a[1] + d as f64);
            for (i, v) in r.scalars().into_iter().enumerate() {
                a[i + 2] += v.unwrap_or(0.0) as f64;
            }
            a
        });
        let mut parts = Vec::with_capacity(7);
        if has_det {
            parts.push(format!("cls {:.5} dfl {:.5}", sum[0] / n, sum[1] / n));
        }
        for (i, k) in KdReport::KEYS.into_iter().enumerate() {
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
