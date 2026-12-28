//! Multi-label O2m GPU readback shared by prediction and validation. Compact the already
//! decoded F32 scores so confidence boundaries and DFL arithmetic stay identical to dense decode.

use folo_core::{DType, Error as CoreError, Tensor};
use folo_nn::Error as ModelError;
use rayon::prelude::*;

use super::{DflAux, DflAuxOutputs, HeadMode, HeadOutput};
use crate::boxes::Xyxy;
use crate::model::v2::{fuse_cls_iou_scores, fuse_one_cls_iou};
use crate::nms::{Detection, NmsConfig};

pub(crate) const MIN_PAIRS: usize = 16 * 1024;

pub(crate) fn pairs_apply(nms: &NmsConfig) -> bool {
    nms.multi_label && nms.candidate_conf() >= f32::MIN_POSITIVE
}

pub(crate) fn pair_capacity(most: usize, a: usize, nc: usize) -> Option<usize> {
    let half = nc.saturating_add(4).saturating_mul(a) / 2;
    let (want, limit) = (most.saturating_add(most / 4), half.saturating_sub(1) / 3);
    if want.saturating_mul(3) > half || limit == 0 {
        return None;
    }
    Some(want.max(MIN_PAIRS).next_multiple_of(1024).min(limit))
}

// Both paths read the boxes. Require the extra dispatch to save at least one
// class plane. At 640 square with four classes the nominal saving is only 8 bytes.
fn prediction_capacity(a: usize, nc: usize) -> Option<usize> {
    let cap = pair_capacity(0, a, nc)?;
    let budget = a.checked_mul(nc.checked_sub(1)?)?;
    (folo_gpu::detect::candidate_region_words(cap) <= budget).then_some(cap)
}

impl HeadOutput {
    /// Class-only screening. Optional IoU logits are indexed by original anchor for rescoring.
    pub(in crate::model) fn multi_label_on_device(
        &self,
        nms: &NmsConfig,
        rank_iou: Option<&Tensor>,
    ) -> folo_nn::Result<Option<Vec<Vec<Detection>>>> {
        let dev = self.box_raw.device();
        if dev.is_cpu()
            || self.mode != HeadMode::O2m
            || !pairs_apply(nms)
            || !nms.conf.is_finite()
            || nms.per_class_conf.as_ref().is_some_and(|m| m.values().any(|v| !v.is_finite()))
            || !folo_gpu::detect::supported(dev)
        {
            return Ok(None);
        }
        let (b, a, nc) = (self.batch(), self.num_anchors(), self.num_classes);
        let supported = |t: &Tensor| t.device() == dev && matches!(t.dtype(), DType::F32 | DType::F16);
        if b == 0
            || a == 0
            || nc == 0
            || !supported(&self.box_raw)
            || !supported(&self.cls_raw)
            || !rank_iou.is_none_or(supported)
            || b.saturating_mul(a).saturating_mul(nc.saturating_add(4)) > u32::MAX as usize
        {
            return Ok(None);
        }
        let Some(cap) = prediction_capacity(a, nc) else { return Ok(None) };
        let aux = self.dfl_aux_outputs(nms)?;
        let decoded = self.decoded_on_device()?.transpose(1, 2)?;
        // Match HeadOutputV2::download_decoded_with_iou, including the device-side cast.
        let iou = rank_iou.map(|t| t.to_dtype(DType::F32)).transpose()?.map(|t| (t, 0.0));
        let pairs = PairBatch::extract(decoded, nms.candidate_conf(), cap, iou)?;
        pairs.finish(nms, aux, |_, _| {}).map(Some)
    }
}

/// Download `primary` tensors alongside any device DFL stats in `aux` in one GPU round-trip when possible.
/// Convert at the call site so validation keeps core readback errors distinct from model errors.
pub(crate) fn download_with_aux<E: From<CoreError> + From<ModelError>>(
    primary: &[&Tensor],
    aux: DflAuxOutputs,
) -> Result<(Vec<Tensor>, DflAux), E> {
    let dev = primary[0].device();
    if let Some(ctx) = folo_gpu::context_for(dev)
        && primary.iter().all(|t| t.device() == dev)
    {
        let stats_t = aux.device_stats_tensor().filter(|s| s.device() == dev);
        let mut dl: Vec<&Tensor> = primary.to_vec();
        if let Some(s) = stats_t {
            dl.push(s);
        }
        let mut host = folo_gpu::download_many(&ctx, &dl)?;
        let stats_raw = stats_t.map(|_| host.pop().expect("aux stats").to_vec::<f32>()).transpose()?;
        return Ok((host, aux.finish_with_stats(stats_raw)?));
    }
    let aux = aux.download()?;
    let host = primary
        .iter()
        .map(|t| {
            if t.device().is_cpu() {
                Ok((*t).clone())
            } else {
                Tensor::from_storage(folo_core::Storage::Cpu(t.to_cpu_storage()?), t.shape().clone())
            }
        })
        .collect::<folo_core::Result<_>>()?;
    Ok((host, aux))
}

pub(crate) fn host_f32_vec(t: &Tensor) -> folo_core::Result<Vec<f32>> {
    if t.dtype() == DType::F32 { t.to_vec::<f32>() } else { t.to_dtype(DType::F32)?.to_vec::<f32>() }
}

/// Keep the channel-major decode alive for the rare images whose counts exceed the record capacity.
pub(crate) struct PairBatch {
    records: Tensor,
    decoded: Tensor,
    iou: Option<(Tensor, f32)>,
    cap: usize,
}

struct HostPairs {
    words: Vec<u32>,
    boxes: Vec<f32>,
    iou: Option<(Vec<f32>, f32)>,
    aux: DflAux,
}

impl PairBatch {
    /// Screen decoded [B, 4 + nc, A] by class alone, or by validation's conservative
    /// fused-score guard when a positive IoU exponent is supplied.
    pub(crate) fn extract(
        decoded: Tensor,
        conf: f32,
        cap: usize,
        iou: Option<(Tensor, f32)>,
    ) -> folo_core::Result<Self> {
        let records = match &iou {
            Some((raw, alpha)) if *alpha > 0.0 => {
                folo_gpu::detect::multi_label_candidates_iou(&decoded, raw, conf, cap)?
            }
            _ => folo_gpu::detect::multi_label_candidates(&decoded, conf, cap)?,
        };
        Ok(Self { records, decoded, iou, cap })
    }

    // Per-image slices avoid gathering the strided [B, 4, A] view for B > 1.
    fn download<E: From<CoreError> + From<ModelError>>(&self, aux: DflAuxOutputs) -> Result<HostPairs, E> {
        let b = self.decoded.dims()[0];
        let boxes = self.decoded.narrow(1, 0, 4)?;
        let iou_ref = self.iou.as_ref().map(|(raw, alpha)| (raw, *alpha));
        let views: Vec<Tensor> = if b > 1 && !boxes.is_contiguous() {
            (0..b).map(|i| boxes.narrow(0, i, 1)).collect::<folo_core::Result<_>>()?
        } else {
            Vec::new()
        };
        let n_box = views.len().max(1);
        let mut primary: Vec<&Tensor> = Vec::with_capacity(1 + n_box + usize::from(iou_ref.is_some()));
        primary.push(&self.records);
        if views.is_empty() {
            primary.push(&boxes);
        } else {
            primary.extend(views.iter());
        }
        if let Some((iou_raw, _)) = iou_ref {
            primary.push(iou_raw);
        }
        let (host, aux) = download_with_aux::<E>(&primary, aux)?;
        let boxes_host = if n_box == 1 {
            host[1].to_vec::<f32>()?
        } else {
            let mut out = Vec::with_capacity(boxes.numel());
            for t in &host[1..=n_box] {
                t.with_f32_slice(|s| out.extend_from_slice(s))?;
            }
            out
        };
        let iou = iou_ref.map(|(_, al)| host_f32_vec(&host[1 + n_box]).map(|v| (v, al))).transpose()?;

        Ok(HostPairs { words: host[0].to_vec::<u32>()?, boxes: boxes_host, iou, aux })
    }

    /// One submission for the records, per-image contiguous box slices, optional IoU logits
    /// and DFL stats. Report counts before NMS so validation can size subsequent batches.
    pub(crate) fn finish<E: From<CoreError> + From<ModelError> + Send>(
        &self,
        nms: &NmsConfig,
        aux: DflAuxOutputs,
        observe: impl FnOnce(&[usize], usize),
    ) -> Result<Vec<Vec<Detection>>, E> {
        let (b, rows, a) = self.decoded.dims3()?;
        let nc = rows - 4;
        let cap = self.cap;
        let HostPairs { words, boxes, iou, aux } = self.download::<E>(aux)?;
        let iou_host = iou.as_ref().map(|(v, al)| (v.as_slice(), *al));
        let region = folo_gpu::detect::candidate_region_words(cap);
        let counts: Vec<usize> = (0..b).map(|i| words[i * region] as usize).collect();
        observe(&counts, cap);
        let mut overflow_idx = Vec::new();
        for (i, &n) in counts.iter().enumerate() {
            if n > a * nc {
                return Err(ModelError::Invalid(format!(
                    "candidates: {n} pairs for {a} anchors x {nc} classes"
                ))
                .into());
            }
            if n > cap {
                overflow_idx.push(i);
            }
        }
        let mut full: Vec<Option<Vec<f32>>> = vec![None; b];
        if !overflow_idx.is_empty() {
            let views: Vec<Tensor> = overflow_idx
                .iter()
                .map(|&i| self.decoded.narrow(0, i, 1)?.transpose(1, 2))
                .collect::<folo_core::Result<_>>()?;
            let refs: Vec<&Tensor> = views.iter().collect();
            let (host_ov, _) = download_with_aux::<E>(&refs, DflAuxOutputs::Host(DflAux::default()))?;
            for (&i, t) in overflow_idx.iter().zip(host_ov) {
                full[i] = Some(t.to_vec::<f32>()?);
            }
        }
        let cand_conf = nms.candidate_conf();
        let want_iou_logits = nms.wants_iou_logits();
        (0..b)
            .into_par_iter()
            .map(|i| {
                let mut dfl = aux.inputs(i);
                if want_iou_logits && let Some((iou_vals, _)) = iou_host {
                    dfl.iou_logits = Some(&iou_vals[i * a..(i + 1) * a]);
                }
                if let Some(rows) = &full[i] {
                    return Ok(match iou_host {
                        Some((iou_vals, iou_alpha)) if iou_alpha > 0.0 => {
                            let mut imgs = HeadOutput::split_decoded(rows, a, nc);
                            let (boxes, scores) = &mut imgs[0];
                            fuse_cls_iou_scores(scores, &iou_vals[i * a..(i + 1) * a], nc, iou_alpha);
                            crate::nms::postprocess_with_inputs(boxes, scores, dfl, nc, nms, HeadMode::O2m)
                        }
                        _ => crate::nms::non_max_suppression_rows_with_inputs(rows, dfl, nc, nms),
                    });
                }
                let n = counts[i];
                let recs = &words[i * region + 1..][..folo_gpu::detect::CANDIDATE_RECORD_WORDS * n];
                let mut list = Vec::with_capacity(n);
                let iou_img = iou_host
                    .filter(|&(_, al)| al > 0.0)
                    .map(|(vals, alpha)| (&vals[i * a..(i + 1) * a], alpha));
                for w in recs.as_chunks::<3>().0 {
                    if w[0] as usize >= a || w[1] as usize >= nc {
                        return Err(ModelError::Invalid(format!(
                            "candidates: pair ({}, {}) out of range",
                            w[0], w[1]
                        ))
                        .into());
                    }
                    let raw = f32::from_bits(w[2]);
                    match iou_img {
                        Some((iou_vals, alpha)) => {
                            let (fused, _) = fuse_one_cls_iou(raw, iou_vals[w[0] as usize], alpha);
                            if fused > cand_conf {
                                list.push((w[0], w[1], fused));
                            }
                        }
                        None => list.push((w[0], w[1], raw)),
                    }
                }
                let bx = &boxes[i * 4 * a..(i + 1) * 4 * a];
                let bbox = |j: u32| {
                    let j = j as usize;
                    Xyxy::new(bx[j], bx[a + j], bx[2 * a + j], bx[3 * a + j])
                };
                Ok(crate::nms::non_max_suppression_pairs_with_inputs(list, bbox, dfl, nms))
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fusion::{BoxFusion, ScoreRule};
    use crate::test_util::assert_det_bits_eq;

    #[test]
    fn prediction_needs_a_material_reduction_in_class_readback() {
        assert_eq!(prediction_capacity(8400, 4), None);
        assert_eq!(prediction_capacity(8400, 80), Some(MIN_PAIRS));
        assert!(prediction_capacity(1089, 6).is_some());
        assert!(prediction_capacity(84000, 4).is_some());
    }

    #[test]
    fn validation_keeps_core_and_model_errors_distinct() {
        let read = |records| {
            let batch = PairBatch { records, decoded: Tensor::zeros([1, 5, 1]), iou: None, cap: 1 };
            batch.finish::<crate::Error>(&NmsConfig::val(), DflAuxOutputs::Host(DflAux::default()), |_, _| {})
        };
        // The readback expects u32 words. A valid buffer with an impossible
        // count instead fails in the model's candidate validation.
        assert!(matches!(
            read(Tensor::zeros([1, 4])),
            Err(crate::Error::Core(CoreError::DTypeMismatch { .. }))
        ));
        let invalid_count = Tensor::from_vec(vec![9u32; 4], [1, 4]).unwrap();
        assert!(matches!(read(invalid_count), Err(crate::Error::Nn(ModelError::Invalid(_)))));
    }

    #[test]
    fn unordered_pairs_and_overflow_match_dense_in_batch_order() {
        let (b, a, nc, cap) = (3, 4, 6, 5);
        let nms = NmsConfig {
            conf: 0.7,
            conf_inclusive: true,
            classes: Some(vec![0, 2]),
            max_candidates: 3,
            max_det: 2,
            ..NmsConfig::val()
        }
        .with_per_class_conf([(2, 0.5)].into());
        // A full record region in reverse order, an empty image, then an overflow.
        // The overflow region contains no usable records. Its best score comes last.
        let hits = [(3, 2, 0.5f32), (2, 0, 0.7), (1, 1, 0.99), (0, 2, 0.7), (0, 0, 0.7)];
        let region = folo_gpu::detect::candidate_region_words(cap);
        let mut words = vec![0u32; b * region];
        let mut rows = vec![0f32; b * a * (4 + nc)];
        for (j, row) in rows.chunks_exact_mut(4 + nc).enumerate() {
            let x = j as f32 * 8.;
            row[..4].copy_from_slice(&[x, 0., x + 6., 6.]);
        }
        words[0] = cap as u32;
        for (k, (j, c, s)) in hits.into_iter().enumerate() {
            words[1 + k * 3..][..3].copy_from_slice(&[j as u32, c as u32, s.to_bits()]);
            rows[j * (4 + nc) + 4 + c] = s;
        }
        words[2 * region] = (a * nc) as u32;
        for row in rows[2 * a * (4 + nc)..].chunks_exact_mut(4 + nc) {
            row[4..].fill(0.75);
        }
        rows[(b * a - 1) * (4 + nc) + 6] = 0.95;
        let decoded = Tensor::from_vec(rows.clone(), [b, a, 4 + nc])
            .unwrap()
            .transpose(1, 2)
            .unwrap()
            .contiguous()
            .unwrap();
        let logits: Vec<_> = (0..b * a).map(|i| 5. - i as f32 * 0.5).collect();
        let pairs = PairBatch {
            records: Tensor::from_vec(words, [b, region]).unwrap(),
            decoded,
            iou: Some((Tensor::from_vec(logits.clone(), [b, 1, a]).unwrap(), 0.)),
            cap,
        };
        let images = HeadOutput::split_decoded(&rows, a, nc);
        let rank = NmsConfig {
            fusion: BoxFusion::Sebf,
            score: ScoreRule::DflRank,
            iou_rank_blend: 0.25,
            ..nms.clone()
        };
        for cfg in [nms, rank] {
            let aux = || DflAux {
                precision: Some(vec![vec![[1.; 4]; a]; b]),
                bin_precision: None,
                entropy: Some(vec![vec![0.3; a]; b]),
                strides: Some(vec![8.; a]),
            };
            let got = pairs
                .finish::<ModelError>(&cfg, DflAuxOutputs::Host(aux()), |counts, _| {
                    assert_eq!(counts, [cap, 0, a * nc])
                })
                .unwrap();
            let dense = aux();
            assert_eq!(got.len(), b);
            for (i, (boxes, scores)) in images.iter().enumerate() {
                let mut dfl = dense.inputs(i);
                dfl.iou_logits = cfg.wants_iou_logits().then_some(&logits[i * a..(i + 1) * a]);
                let want = crate::nms::postprocess_with_inputs(boxes, scores, dfl, nc, &cfg, HeadMode::O2m);
                assert_eq!(want.is_empty(), i == 1);
                assert_det_bits_eq(&got[i], &want, "mixed pair readback");
            }
        }
    }
}
