//! In-plan GPU `Tensor::detect_candidates_with_iou` sparse decode (with fused GPU IoU score fusion
//! and exact first-class tie-breaking inside `detect.wgsl`) and tail-only batched overflow readbacks.

use folo_core::backend::DETECT_RECORD_WORDS;
use folo_core::{DType, DetectDecode, Device, Tensor};
use folo_vision::boxes::Xyxy;
use folo_vision::fusion::{BoxFusion, ScoreRule};
use folo_vision::model::HeadMode;
use folo_vision::nms::{Candidate, Detection, NmsConfig, nms_candidates, topk_candidates};

use crate::error::{OmniError, Result};

/// Max candidate records downloaded per image in the first readback (matches `folo-vision`).
pub(crate) const OMNI_CANDIDATE_READBACK: usize = 1024;

/// Whether the fast in-plan GPU `Tensor::detect_candidates_with_iou` sparse decode path applies for
/// the active detection head, suppression settings and fusion exponent.
#[inline]
pub(crate) fn can_use_gpu_candidate_decode(
    device: Device,
    nms: &NmsConfig,
    iou_alpha: f32,
    head: &crate::model::OmniDetectHead,
) -> bool {
    !device.is_cpu()
        && supports_candidate_config(nms, iou_alpha, head.has_iou_head.then_some(head.head_mode()))
}

fn supports_candidate_config(nms: &NmsConfig, iou_alpha: f32, quality_head: Option<HeadMode>) -> bool {
    // A plan must use the same score arithmetic as eager inference. For
    // instance, a fused sigmoid can move an inclusive validation score by
    // more than one ULP. Always validate alpha, even if there is no IoU head.
    if !(0.0..=1.0).contains(&iou_alpha) {
        return false;
    }
    if let Some(mode) = quality_head
        && iou_alpha > 0.0
        && !folo_vision::model::v2::HeadOutputV2::gpu_iou_candidates_apply(mode, nms, iou_alpha)
    {
        return false;
    }
    // Without any score adjustment, a single strict extraction floor
    // supplies both heads. The host applies per-class thresholds.
    !nms.multi_label
        && nms.fusion == BoxFusion::None
        && nms.score == ScoreRule::None
        && (f32::MIN_POSITIVE..1.0).contains(&nms.candidate_conf())
        && (0.0..=1.0).contains(&nms.conf)
        && nms.per_class_conf.as_ref().is_none_or(|m| m.values().all(|v| (0.0..=1.0).contains(v)))
}

/// Run the single-kernel GPU `Tensor::detect_candidates_with_iou` decode inside a `ForwardPlans`
/// closure (reading `F16` directly without casting, fusing optional `iou_raw` in `F32` with exact
/// first-class tie-breaking and thresholding directly against `conf`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn gpu_detect_candidates_in_plan(
    box_raw: &Tensor,
    cls_raw: &Tensor,
    iou_raw: Option<&Tensor>,
    anchors_t: &Tensor,
    reg_max: usize,
    num_classes: usize,
    conf: f32,
    iou_alpha: f32,
) -> Result<Option<Tensor>> {
    let use_iou = iou_raw.is_some() && iou_alpha > 0.0;
    let iou_opt = use_iou.then_some(iou_raw).flatten();
    let dtype_mismatch =
        box_raw.dtype() != cls_raw.dtype() || iou_opt.is_some_and(|iou| iou.dtype() != box_raw.dtype());
    let (box_in, cls_in, iou_in);
    let (box_ref, cls_ref, iou_ref) = if dtype_mismatch {
        box_in =
            if box_raw.dtype() == DType::F32 { box_raw.clone() } else { box_raw.to_dtype(DType::F32)? };
        cls_in =
            if cls_raw.dtype() == DType::F32 { cls_raw.clone() } else { cls_raw.to_dtype(DType::F32)? };
        iou_in = iou_opt
            .map(|iou| if iou.dtype() == DType::F32 { Ok(iou.clone()) } else { iou.to_dtype(DType::F32) })
            .transpose()?;
        (&box_in, &cls_in, iou_in.as_ref())
    } else {
        (box_raw, cls_raw, iou_opt)
    };
    let params = DetectDecode { reg_max, num_classes, conf };
    let eff_alpha = if use_iou { iou_alpha } else { 0.0 };
    Ok(Tensor::detect_candidates_with_iou(box_ref, cls_ref, iou_ref, anchors_t, &params, eff_alpha)?)
}

/// Convert a small host-resident `F32` or `F16` tensor to `Vec<f32>` on CPU (avoiding GPU F16->F32
/// cast dispatches inside `ForwardPlans` and halving PCIe download bytes for F16 tensors).
#[inline]
pub(crate) fn host_tensor_to_f32_vec(t: &Tensor) -> Result<Vec<f32>> {
    if t.dtype() == DType::F32 {
        Ok(t.to_vec::<f32>()?)
    } else {
        Ok(t.to_dtype(DType::F32)?.to_vec::<f32>()?)
    }
}

/// Decode already-downloaded `detect_candidates` host buffer (`[B, row_words]`) into per-image
/// [`Detection`] lists.
///
/// Returns `Ok(None)` if any image exceeded `cap = (row_words - 1) / DETECT_RECORD_WORDS` so the
/// caller can perform a tail-only readback for the overflowing image(s).
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_candidate_records_host(
    cands_host: &[u32],
    batch: usize,
    row_words: usize,
    num_anchors: usize,
    mode: HeadMode,
    nms: &NmsConfig,
) -> Result<Option<Vec<Vec<Detection>>>> {
    const W: usize = DETECT_RECORD_WORDS;
    let expected_cands = batch.checked_mul(row_words).ok_or_else(|| {
        OmniError::Invalid(format!(
            "decode_candidate_records_host: batch {batch} * row_words {row_words} overflows"
        ))
    })?;
    if row_words < 1 || cands_host.len() != expected_cands {
        return Err(OmniError::Invalid(format!(
            "decode_candidate_records_host: len {} != batch {batch} * row_words {row_words}",
            cands_host.len()
        )));
    }
    let cap = (row_words - 1) / W;
    for row in cands_host.chunks_exact(row_words) {
        let n = row[0] as usize;
        if n > num_anchors {
            return Err(OmniError::Invalid(format!(
                "detect_candidates: {n} candidates for {num_anchors} anchors"
            )));
        }
        if n > cap {
            return Ok(None);
        }
    }
    let mut out = Vec::with_capacity(batch);
    for row in cands_host.chunks_exact(row_words) {
        let n = row[0] as usize;
        out.push(decode_one_image_records(&row[1..1 + W * n], mode, nms));
    }
    Ok(Some(out))
}

pub(crate) fn decode_one_image_records(rec: &[u32], mode: HeadMode, nms: &NmsConfig) -> Vec<Detection> {
    const W: usize = DETECT_RECORD_WORDS;
    if rec.is_empty() {
        return Vec::new();
    }
    // Leave class cutoffs to the shared selectors. An O2o top-k slot can be
    // occupied by a class that is later filtered out, without backfilling it.
    let floor = nms.candidate_conf_for(mode);
    let mut cands = Vec::with_capacity(rec.len() / W);
    for chunk in rec.as_chunks::<W>().0 {
        let anchor = chunk[0];
        let class = chunk[1];
        let score = f32::from_bits(chunk[2]);
        if score.is_nan() || score <= floor {
            continue;
        }
        let bbox = Xyxy::new(
            f32::from_bits(chunk[3]),
            f32::from_bits(chunk[4]),
            f32::from_bits(chunk[5]),
            f32::from_bits(chunk[6]),
        );
        cands.push(Candidate { anchor, class, score, bbox });
    }
    if cands.is_empty() {
        return Vec::new();
    }
    cands.sort_unstable_by_key(|c| c.anchor);
    match mode {
        HeadMode::O2m => nms_candidates(&cands, nms),
        HeadMode::O2o => topk_candidates(&cands, nms),
    }
}

/// Download `[B, 1 + 7 * cap]` candidate records in ONE `folo_gpu::download_many` submission and
/// finish NMS / top-k on host, handling any overflowing images via ONE batched tail-only
/// `download_many` (reusing already-downloaded prefix records).
pub(crate) fn finish_gpu_candidate_tensors(
    cands_u32: &Tensor,
    num_anchors: usize,
    mode: HeadMode,
    nms: &NmsConfig,
) -> Result<Vec<Vec<Detection>>> {
    const W: usize = DETECT_RECORD_WORDS;
    let b = cands_u32.dims()[0];
    let cap = OMNI_CANDIDATE_READBACK.min(num_anchors);
    let row_words = 1 + W * cap;
    let cands_slice = if cands_u32.dims()[1] == row_words {
        cands_u32.clone()
    } else {
        cands_u32.narrow(1, 0, row_words)?
    };

    let ctx_opt = folo_gpu::context_for(cands_u32.device());
    let cands_host = if let Some(ref ctx) = ctx_opt {
        let mut host = folo_gpu::download_many(ctx, &[&cands_slice])?;
        host.pop().expect("cands").to_vec::<u32>()?
    } else {
        cands_slice.to_device(Device::Cpu)?.to_vec::<u32>()?
    };

    if let Some(dets) = decode_candidate_records_host(&cands_host, b, row_words, num_anchors, mode, nms)? {
        return Ok(dets);
    }

    // Rare overflow fallback: batch ONLY the missing tail records (`1 + W * cap .. 1 + W * n`) for
    // overflowing images in ONE `download_many`, reusing prefix records already on host.
    let mut overflow_imgs: Vec<(usize, usize, Tensor)> = Vec::new();
    for (i, row) in cands_host.chunks_exact(row_words).enumerate() {
        let n = row[0] as usize;
        if n > num_anchors {
            return Err(OmniError::Invalid(format!(
                "detect_candidates: {n} candidates for {num_anchors} anchors"
            )));
        }
        if n > cap {
            let extra = W * (n - cap);
            let tail_t = cands_u32.narrow(0, i, 1)?.narrow(1, 1 + W * cap, extra)?;
            overflow_imgs.push((i, n, tail_t));
        }
    }
    let tail_vecs: Vec<Vec<u32>> = if let Some(ref ctx) = ctx_opt {
        let refs: Vec<&Tensor> = overflow_imgs.iter().map(|(_, _, t)| t).collect();
        folo_gpu::download_many(ctx, &refs)?
            .into_iter()
            .map(|t| Ok(t.to_vec::<u32>()?))
            .collect::<Result<Vec<_>>>()?
    } else {
        overflow_imgs
            .iter()
            .map(|(_, _, t)| Ok(t.to_device(Device::Cpu)?.to_vec::<u32>()?))
            .collect::<Result<Vec<_>>>()?
    };
    let mut tail_iter = tail_vecs.into_iter();
    let mut out = Vec::with_capacity(b);
    for row in cands_host.chunks_exact(row_words) {
        let n = row[0] as usize;
        if n <= cap {
            out.push(decode_one_image_records(&row[1..1 + W * n], mode, nms));
        } else {
            let tail = tail_iter.next().expect("overflow tail");
            let mut full = Vec::with_capacity(W * n);
            full.extend_from_slice(&row[1..1 + W * cap]);
            full.extend_from_slice(&tail);
            out.push(decode_one_image_records(&full, mode, nms));
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use folo_core::Tensor;
    use folo_vision::model::HeadMode;
    use folo_vision::nms::NmsConfig;

    use super::decode_candidate_records_host;

    #[test]
    fn class_cutoffs_preserve_inclusive_scores_and_head_specific_ranking() {
        // The strongest box fails its own cutoff. O2o selects its top-k first,
        // while O2m should give the second anchor the vacant place.
        let record = |anchor: u32, class: u32, score: f32| {
            [anchor, class, score.to_bits(), 0, 0, 1f32.to_bits(), 1f32.to_bits()]
        };
        let records = [record(1, 1, 0.125), record(0, 0, 0.75)].concat();
        let mut nms = NmsConfig {
            conf: 0.5,
            max_det: 1,
            per_class_conf: Some([(0, 0.8), (1, 0.125)].into()),
            conf_inclusive: true,
            ..NmsConfig::default()
        };
        assert!(super::supports_candidate_config(&nms, 0.0, None));
        let o2m = super::decode_one_image_records(&records, HeadMode::O2m, &nms);
        assert_eq!(o2m.len(), 1);
        assert_eq!((o2m[0].class, o2m[0].score), (1, 0.125));
        assert!(super::decode_one_image_records(&records, HeadMode::O2o, &nms).is_empty());
        nms.conf_inclusive = false;
        assert!(super::decode_one_image_records(&records, HeadMode::O2m, &nms).is_empty());
        nms.max_det = 2;
        assert_eq!(
            super::decode_one_image_records(
                &[record(2, 2, 0.6), record(1, 1, 0.2)].concat(),
                HeadMode::O2o,
                &nms
            )
            .len(),
            2
        );
    }

    #[test]
    fn unsupported_class_cutoffs_stay_on_the_reference_path() {
        for threshold in [0., f32::from_bits(2), -0.1, 1.1, f32::INFINITY, f32::NAN] {
            let nms = NmsConfig::default().with_per_class_conf([(1, threshold)].into());
            assert!(!super::supports_candidate_config(&nms, 0.5, None));
        }
    }

    #[test]
    fn quality_replay_uses_only_eager_compatible_score_math() {
        use super::supports_candidate_config as eligible;
        use folo_vision::nms::NmsKind;
        let head = Some(HeadMode::O2m);
        let mut nms = NmsConfig { conf: 0.7, per_class_conf: Some([(0, 0.15)].into()), ..Default::default() };
        for alpha in [0.01, 0.99, 1.0] {
            assert!(!eligible(&nms, alpha, head));
            assert!(eligible(&nms, alpha, None));
        }
        for alpha in [-1.0, f32::NAN, f32::INFINITY, 1.1] {
            assert!(!eligible(&nms, alpha, None));
        }
        assert!(eligible(&NmsConfig::default(), 0.01, None));
        assert!(eligible(&nms, 0.5, head));
        assert!(!eligible(&NmsConfig { conf: f32::MIN_POSITIVE.sqrt(), ..Default::default() }, 0.5, head));
        nms.conf_inclusive = true;
        assert!(!eligible(&nms, 0.5, head));
        assert!(eligible(&nms, 0.0, head));
        nms.conf_inclusive = false;
        for kind in [NmsKind::SoftLinear, NmsKind::MatrixLinear] {
            nms.nms_kind = kind;
            assert!(!eligible(&nms, 0.5, head));
            assert!(eligible(&nms, 0.5, Some(HeadMode::O2o)));
        }
    }

    #[test]
    fn decode_candidate_records_host_rejects_mismatched_len() {
        let cands_host = vec![0u32; 5];
        let nms = NmsConfig::default();
        let err = decode_candidate_records_host(&cands_host, 1, 8, 1, HeadMode::O2m, &nms);
        assert!(err.is_err());
    }

    #[test]
    fn gpu_sparse_iou_fusion_preserves_first_class_tie_breaking_vs_dense() {
        let Ok(ctx) = folo_gpu::GpuContext::shared() else { return };
        if ctx.summary().device_type == "Cpu" && std::env::var("FOLO_GPU_TEST_SOFTWARE").is_err() {
            return;
        }
        if ctx.caps().max_storage_buffers < 5 {
            return;
        }
        let Ok(dev) = folo_gpu::init() else { return };

        let logit0 = 0.0f32;
        let logit1 = 2.0f32.powi(-22);
        let reg_max = 4usize;
        let num_classes = 2usize;
        let strides = [8u32, 16, 32];
        let pixel_hw = [32usize, 32];
        let anchors_cpu = folo_vision::decode::make_anchors(32, 32, &strides, 0.5);
        let num_anchors = anchors_cpu.len();

        let box_raw = Tensor::zeros_with([1, 4 * reg_max, num_anchors], folo_core::DType::F32, dev).unwrap();
        let mut cls_data = vec![-10.0f32; num_classes * num_anchors];
        // Anchor 5 has exact post-IoU tie: class 0 -> 0.5, class 1 -> 0.5.next_up(), both fuse to 0.5.
        cls_data[5] = logit0;
        cls_data[num_anchors + 5] = logit1;
        let cls_raw =
            Tensor::from_vec(cls_data, [1, num_classes, num_anchors]).unwrap().to_device(dev).unwrap();
        let iou_raw = Tensor::zeros_with([1, 1, num_anchors], folo_core::DType::F32, dev).unwrap();

        let nms = NmsConfig { conf: 0.25, iou: 0.45, ..NmsConfig::default() };
        let alpha = 0.5f32;

        // Dense HeadOutputV2 reference.
        let dense_head = folo_vision::model::v2::HeadOutputV2 {
            box_raw: box_raw.clone(),
            cls_raw: cls_raw.clone(),
            iou_raw: Some(iou_raw.clone()),
            mode: HeadMode::O2m,
            o2o: None,
            anchors: anchors_cpu,
            reg_max,
            num_classes,
        };
        let dense_dets = dense_head.detections(&nms, alpha).unwrap().pop().unwrap();
        assert_eq!(dense_dets.len(), 1);
        assert_eq!(dense_dets[0].class, 0);

        // Fast GPU candidate decode with fused IoU score fusion + exact first-class tie-breaking.
        let anchors_t = super::super::cached_omni_anchors_tensor(dev, pixel_hw, strides).unwrap();
        let cands = super::gpu_detect_candidates_in_plan(
            &box_raw,
            &cls_raw,
            Some(&iou_raw),
            &anchors_t,
            reg_max,
            num_classes,
            nms.conf,
            alpha,
        )
        .unwrap()
        .expect("GPU detect_candidates supported");
        let sparse_dets = super::finish_gpu_candidate_tensors(&cands, num_anchors, HeadMode::O2m, &nms)
            .unwrap()
            .pop()
            .unwrap();

        assert_eq!(sparse_dets.len(), dense_dets.len());
        assert_eq!(
            sparse_dets[0].class, dense_dets[0].class,
            "GPU sparse IoU tie-breaking must match dense HeadOutputV2::detections"
        );
        assert!((sparse_dets[0].score - dense_dets[0].score).abs() < 1e-6);

        // The winning score is exactly 0.5; the scalar fallback alone would discard it.
        let calibrated =
            NmsConfig { conf: 0.7, conf_inclusive: true, per_class_conf: Some([(0, 0.5)].into()), ..nms };
        let dense = dense_head.detections(&calibrated, alpha).unwrap().pop().unwrap();
        let candidates = super::gpu_detect_candidates_in_plan(
            &box_raw,
            &cls_raw,
            Some(&iou_raw),
            &anchors_t,
            reg_max,
            num_classes,
            calibrated.candidate_conf_for(HeadMode::O2m),
            alpha,
        )
        .unwrap()
        .expect("GPU detect_candidates supported");
        let sparse =
            super::finish_gpu_candidate_tensors(&candidates, num_anchors, HeadMode::O2m, &calibrated)
                .unwrap()
                .pop()
                .unwrap();
        assert_eq!(dense.len(), 1);
        assert_eq!(sparse.len(), 1);
        assert_eq!(sparse[0].class, dense[0].class);
        assert_eq!(sparse[0].score, dense[0].score);
    }
}
