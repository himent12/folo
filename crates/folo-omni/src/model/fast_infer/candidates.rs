//! In-plan GPU `Tensor::detect_candidates_with_iou` sparse decode (with fused GPU IoU score fusion
//! and exact first-class tie-breaking inside `detect.wgsl`) and tail-only batched overflow readbacks.

use folo_core::backend::DETECT_RECORD_WORDS;
use folo_core::{DType, DetectDecode, Device, Tensor};
use folo_vision::boxes::Xyxy;
use folo_vision::fusion::{BoxFusion, ScoreRule};
use folo_vision::model::HeadMode;
use folo_vision::nms::{Candidate, Detection, NmsConfig, nms_candidates, topk_candidates};

use super::super::ops::match_dtype;
use crate::error::{OmniError, Result, ensure_omni};

/// Max candidate records downloaded per image in the first readback (matches `folo-vision`).
pub(crate) const OMNI_CANDIDATE_READBACK: usize = 1024;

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
    if !(0.0..=1.0).contains(&iou_alpha) {
        return false;
    }
    if let Some(mode) = quality_head
        && iou_alpha > 0.0
        && !folo_vision::model::v2::HeadOutputV2::gpu_iou_candidates_apply(mode, nms, iou_alpha)
    {
        return false;
    }
    !nms.multi_label
        && nms.fusion == BoxFusion::None
        && nms.score == ScoreRule::None
        && (f32::MIN_POSITIVE..1.0).contains(&nms.candidate_conf())
        && (0.0..=1.0).contains(&nms.conf)
        && nms.per_class_conf.as_ref().is_none_or(|m| m.values().all(|v| (0.0..=1.0).contains(v)))
}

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
        box_in = match_dtype(box_raw, DType::F32)?;
        cls_in = match_dtype(cls_raw, DType::F32)?;
        iou_in = iou_opt.map(|iou| match_dtype(iou, DType::F32)).transpose()?;
        (&box_in, &cls_in, iou_in.as_ref())
    } else {
        (box_raw, cls_raw, iou_opt)
    };
    let params = DetectDecode { reg_max, num_classes, conf };
    Ok(Tensor::detect_candidates_with_iou(
        box_ref,
        cls_ref,
        iou_ref,
        anchors_t,
        &params,
        if use_iou { iou_alpha } else { 0.0 },
    )?)
}

#[inline]
pub(crate) fn host_tensor_to_f32_vec(t: &Tensor) -> Result<Vec<f32>> {
    Ok(match_dtype(t, DType::F32)?.to_vec::<f32>()?)
}

#[inline]
pub(crate) fn slice_candidate_prefix(
    cands_u32: &Tensor,
    num_anchors: usize,
) -> Result<(Tensor, usize, usize)> {
    let cap = OMNI_CANDIDATE_READBACK.min(num_anchors);
    let row_words = 1 + DETECT_RECORD_WORDS * cap;
    let slice = if cands_u32.dims()[1] == row_words {
        cands_u32.clone()
    } else {
        cands_u32.narrow(1, 0, row_words)?
    };
    Ok((slice, cap, row_words))
}

#[inline]
pub(crate) fn decode_cands_with_tail(
    head: &[u32],
    tail: Option<&[u32]>,
    n: usize,
    cap: usize,
    mode: HeadMode,
    nms: &NmsConfig,
    dfl_margin: u32,
) -> Vec<Detection> {
    const W: usize = DETECT_RECORD_WORDS;
    if let Some(tail) = tail {
        let mut full = Vec::with_capacity(W * n);
        full.extend_from_slice(&head[1..1 + W * cap]);
        full.extend_from_slice(tail);
        decode_one_image_records(&full, mode, nms, dfl_margin)
    } else {
        decode_one_image_records(&head[1..1 + W * n], mode, nms, dfl_margin)
    }
}

pub(crate) fn decode_candidate_records_host(
    cands_host: &[u32],
    batch: usize,
    row_words: usize,
    num_anchors: usize,
    mode: HeadMode,
    nms: &NmsConfig,
    dfl_margin: u32,
) -> Result<Option<Vec<Vec<Detection>>>> {
    const W: usize = DETECT_RECORD_WORDS;
    let expected_cands = batch.checked_mul(row_words).ok_or_else(|| {
        OmniError::Invalid(format!(
            "decode_candidate_records_host: batch {batch} * row_words {row_words} overflows"
        ))
    })?;
    ensure_omni!(
        row_words >= 1 && cands_host.len() == expected_cands,
        "decode_candidate_records_host: len {} != batch {batch} * row_words {row_words}",
        cands_host.len()
    );
    let cap = (row_words - 1) / W;
    for row in cands_host.chunks_exact(row_words) {
        let n = row[0] as usize;
        ensure_omni!(n <= num_anchors, "detect_candidates: {n} candidates for {num_anchors} anchors");
        if n > cap {
            return Ok(None);
        }
    }
    Ok(Some(
        cands_host
            .chunks_exact(row_words)
            .map(|row| decode_one_image_records(&row[1..1 + W * (row[0] as usize)], mode, nms, dfl_margin))
            .collect(),
    ))
}

pub(crate) fn decode_one_image_records(
    rec: &[u32],
    mode: HeadMode,
    nms: &NmsConfig,
    dfl_margin: u32,
) -> Vec<Detection> {
    const W: usize = DETECT_RECORD_WORDS;
    if rec.is_empty() {
        return Vec::new();
    }
    let floor = nms.candidate_conf_for(mode);
    let mut cands: Vec<Candidate> = rec
        .as_chunks::<W>()
        .0
        .iter()
        .filter_map(|chunk| {
            let score = f32::from_bits(chunk[2]);
            (!score.is_nan() && score > floor).then(|| Candidate {
                anchor: chunk[0],
                class: chunk[1],
                score,
                bbox: Xyxy::new(
                    f32::from_bits(chunk[3]),
                    f32::from_bits(chunk[4]),
                    f32::from_bits(chunk[5]),
                    f32::from_bits(chunk[6]),
                )
                .remove_dfl_margin(dfl_margin),
            })
        })
        .collect();
    if cands.is_empty() {
        return Vec::new();
    }
    cands.sort_unstable_by_key(|c| c.anchor);
    match mode {
        HeadMode::O2m => nms_candidates(&cands, nms),
        HeadMode::O2o => topk_candidates(&cands, nms),
    }
}

fn download_u32_batch(ctx_opt: Option<&folo_gpu::GpuContext>, tensors: &[&Tensor]) -> Result<Vec<Vec<u32>>> {
    if let Some(ctx) = ctx_opt {
        folo_gpu::download_many(ctx, tensors)?.into_iter().map(|t| Ok(t.to_vec::<u32>()?)).collect()
    } else {
        tensors.iter().map(|t| Ok(t.to_device(Device::Cpu)?.to_vec::<u32>()?)).collect()
    }
}

pub(crate) fn finish_gpu_candidate_tensors(
    cands_u32: &Tensor,
    num_anchors: usize,
    mode: HeadMode,
    nms: &NmsConfig,
    dfl_margin: u32,
) -> Result<Vec<Vec<Detection>>> {
    const W: usize = DETECT_RECORD_WORDS;
    let b = cands_u32.dims()[0];
    let (cands_slice, cap, row_words) = slice_candidate_prefix(cands_u32, num_anchors)?;
    let cands_host = cands_slice.to_vec::<u32>()?;
    if let Some(dets) =
        decode_candidate_records_host(&cands_host, b, row_words, num_anchors, mode, nms, dfl_margin)?
    {
        return Ok(dets);
    }

    let ctx_opt = folo_gpu::context_for(cands_u32.device());
    let mut overflow_tensors = Vec::new();
    for (i, row) in cands_host.chunks_exact(row_words).enumerate() {
        let n = row[0] as usize;
        ensure_omni!(n <= num_anchors, "detect_candidates: {n} candidates for {num_anchors} anchors");
        if n > cap {
            overflow_tensors.push(cands_u32.narrow(0, i, 1)?.narrow(1, row_words, W * (n - cap))?);
        }
    }
    let refs: Vec<&Tensor> = overflow_tensors.iter().collect();
    let mut tail_iter = download_u32_batch(ctx_opt.as_ref(), &refs)?.into_iter();
    Ok(cands_host
        .chunks_exact(row_words)
        .map(|row| {
            let n = row[0] as usize;
            let tail = (n > cap).then(|| tail_iter.next().expect("overflow tail"));
            decode_cands_with_tail(row, tail.as_deref(), n, cap, mode, nms, dfl_margin)
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use folo_core::Tensor;
    use folo_vision::model::HeadMode;
    use folo_vision::nms::NmsConfig;

    use super::decode_candidate_records_host;

    #[test]
    fn class_cutoffs_preserve_inclusive_scores_and_head_specific_ranking() {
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
        let o2m = super::decode_one_image_records(&records, HeadMode::O2m, &nms, 0);
        assert_eq!(o2m.len(), 1);
        assert_eq!((o2m[0].class, o2m[0].score), (1, 0.125));
        assert!(super::decode_one_image_records(&records, HeadMode::O2o, &nms, 0).is_empty());
        nms.conf_inclusive = false;
        assert!(super::decode_one_image_records(&records, HeadMode::O2m, &nms, 0).is_empty());
        nms.max_det = 2;
        assert_eq!(
            super::decode_one_image_records(
                &[record(2, 2, 0.6), record(1, 1, 0.2)].concat(),
                HeadMode::O2o,
                &nms,
                0,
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
    fn decode_one_image_records_applies_dfl_margin_near_borders() {
        // Pre-margin box [-3, -2, 6, 7] shrinks by 4 px to [1, 2, 2, 3] (< 4x4 near border).
        let rec_small = [
            0u32,
            1,
            0.9f32.to_bits(),
            (-3.0f32).to_bits(),
            (-2.0f32).to_bits(),
            6.0f32.to_bits(),
            7.0f32.to_bits(),
        ];
        // Pre-margin box [0, 0, 5, 5] shrinks symmetrically by min(4, (5 - 0.5) / 2) = 2.25 px per
        // side, preserving a 0.5 px minimum extent around center (2.5, 2.5) -> [2.25, 2.25, 2.75, 2.75].
        let rec_collapsed = [
            1u32,
            0,
            0.8f32.to_bits(),
            0.0f32.to_bits(),
            0.0f32.to_bits(),
            5.0f32.to_bits(),
            5.0f32.to_bits(),
        ];
        let records = [rec_small, rec_collapsed].concat();
        let nms = NmsConfig { conf: 0.25, iou: 0.5, ..NmsConfig::default() };
        let dets = super::decode_one_image_records(&records, HeadMode::O2m, &nms, 4);
        assert_eq!(dets.len(), 2);
        assert_eq!(dets[0].bbox, folo_vision::boxes::Xyxy::new(1.0, 2.0, 2.0, 3.0));
        assert_eq!(dets[1].bbox, folo_vision::boxes::Xyxy::new(2.25, 2.25, 2.75, 2.75));
    }

    #[test]
    fn decode_candidate_records_host_rejects_mismatched_len() {
        let err = decode_candidate_records_host(&[0u32; 5], 1, 8, 1, HeadMode::O2m, &NmsConfig::default(), 0);
        assert!(err.is_err());
    }

    #[test]
    fn gpu_sparse_iou_fusion_preserves_first_class_tie_breaking_vs_dense() {
        let Ok(ctx) = folo_gpu::GpuContext::shared() else { return };
        if (ctx.summary().device_type == "Cpu" && std::env::var("FOLO_GPU_TEST_SOFTWARE").is_err())
            || ctx.caps().max_storage_buffers < 5
        {
            return;
        }
        let Ok(dev) = folo_gpu::init() else { return };

        let (reg_max, num_classes, strides, pixel_hw) = (4usize, 2usize, [8u32, 16, 32], [32usize, 32]);
        let anchors_cpu = folo_vision::decode::make_anchors(32, 32, &strides, 0.5);
        let num_anchors = anchors_cpu.len();
        let box_raw = Tensor::zeros_with([1, 4 * reg_max, num_anchors], folo_core::DType::F32, dev).unwrap();
        let mut cls_data = vec![-10.0f32; num_classes * num_anchors];
        cls_data[5] = 0.0f32;
        cls_data[num_anchors + 5] = 2.0f32.powi(-22);
        let cls_raw =
            Tensor::from_vec(cls_data, [1, num_classes, num_anchors]).unwrap().to_device(dev).unwrap();
        let iou_raw = Tensor::zeros_with([1, 1, num_anchors], folo_core::DType::F32, dev).unwrap();

        let nms = NmsConfig { conf: 0.25, iou: 0.45, ..NmsConfig::default() };
        let alpha = 0.5f32;
        let mut dense_head = folo_vision::model::v2::HeadOutputV2 {
            box_raw: box_raw.clone(),
            cls_raw: cls_raw.clone(),
            iou_raw: Some(iou_raw.clone()),
            aux_box_raw: Vec::new(),
            mode: HeadMode::O2m,
            o2o: None,
            anchors: anchors_cpu,
            reg_max,
            num_classes,
        };
        let anchors_t = super::super::cached_omni_anchors_tensor(dev, pixel_hw, &strides).unwrap();
        let calibrated = NmsConfig {
            conf: 0.7,
            conf_inclusive: true,
            per_class_conf: Some([(0, 0.5)].into()),
            ..nms.clone()
        };
        for dfl_margin in [0u32, 4] {
            dense_head.anchors.dfl_margin = dfl_margin;
            for (cfg, floor, exact) in
                [(&nms, nms.conf, false), (&calibrated, calibrated.candidate_conf_for(HeadMode::O2m), true)]
            {
                let dense = dense_head.detections(cfg, alpha).unwrap().pop().unwrap();
                let cands = super::gpu_detect_candidates_in_plan(
                    &box_raw,
                    &cls_raw,
                    Some(&iou_raw),
                    &anchors_t,
                    reg_max,
                    num_classes,
                    floor,
                    alpha,
                )
                .unwrap()
                .expect("GPU detect_candidates supported");
                let sparse =
                    super::finish_gpu_candidate_tensors(&cands, num_anchors, HeadMode::O2m, cfg, dfl_margin)
                        .unwrap()
                        .pop()
                        .unwrap();
                assert_eq!(dense.len(), 1);
                assert_eq!(sparse.len(), dense.len());
                assert_eq!(sparse[0].class, 0);
                assert_eq!(sparse[0].class, dense[0].class);
                assert_eq!(sparse[0].bbox, dense[0].bbox, "dfl_margin={dfl_margin} bbox mismatch");
                if exact {
                    assert_eq!(sparse[0].score, dense[0].score);
                } else {
                    assert!((sparse[0].score - dense[0].score).abs() < 1e-6);
                }
            }
        }
    }
}
