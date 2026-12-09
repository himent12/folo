//! In-plan GPU `Tensor::detect_candidates` sparse decode, exact first-class IoU tie-breaking,
//! and tail-only batched overflow readbacks.

use folo_core::backend::DETECT_RECORD_WORDS;
use folo_core::{DType, DetectDecode, Device, Tensor};
use folo_vision::boxes::Xyxy;
use folo_vision::fusion::{BoxFusion, ScoreRule};
use folo_vision::model::HeadMode;
use folo_vision::nms::{Candidate, Detection, NmsConfig, nms_candidates, topk_candidates};

use crate::error::{OmniError, Result};

/// Max candidate records downloaded per image in the first readback (matches `folo-vision`).
pub(crate) const OMNI_CANDIDATE_READBACK: usize = 1024;

/// Outputs of [`gpu_detect_candidates_in_plan`] recorded inside a `ForwardPlans` closure.
pub(crate) struct GpuCandidateOutputs {
    /// `[B, 1 + 7 * A]` `U32` candidate records from `Tensor::detect_candidates`.
    pub cands: Tensor,
    /// Optional native-dtype IoU (+ runner-up logit when `num_classes > 1`) tensor:
    /// - `[B, 1, A]` when `use_iou && num_classes == 1`
    /// - `[2 * B, 1, A]` (`cat([iou_raw, runner_up_logit], 0)`) when `use_iou && num_classes > 1`
    /// - `None` when `!use_iou`.
    pub iou_packed: Option<Tensor>,
    /// Optional `[B, nc, A]` `cls_raw` kept on device (NOT downloaded on the happy path!) solely
    /// for rare exact first-class IoU tie resolution when `use_iou && num_classes > 1`.
    pub cls_raw: Option<Tensor>,
}

/// Whether the fast in-plan GPU `Tensor::detect_candidates` sparse decode path applies for
/// `(device, nms, iou_alpha)` without changing semantics.
#[inline]
pub(crate) fn can_use_gpu_candidate_decode(device: Device, nms: &NmsConfig, iou_alpha: f32) -> bool {
    !device.is_cpu()
        && !nms.multi_label
        && nms.fusion == BoxFusion::None
        && nms.score == ScoreRule::None
        && nms.per_class_conf.is_none()
        && !nms.conf_inclusive
        && nms.conf.is_finite()
        && nms.conf > 0.0
        && nms.conf < 1.0
        && iou_alpha.is_finite()
        && (0.0..1.0).contains(&iou_alpha)
}

/// Conservative pre-fusion class probability threshold such that any anchor whose fused score
/// `p_cls^(1 - alpha) * sigmoid(iou_logit)^alpha > conf` satisfies `p_cls > pre_conf`.
#[inline]
pub(crate) fn iou_pre_conf(conf: f32, alpha: f32) -> f32 {
    if !conf.is_finite() || conf <= 0.0 || conf >= 1.0 || alpha <= 0.0 {
        return conf;
    }
    if alpha >= 1.0 {
        return -f32::MIN_POSITIVE;
    }
    let bound = (f64::from(conf)).powf(1.0 / (1.0 - f64::from(alpha))) as f32;
    (bound * (1.0 - 1e-5)).min(bound.next_down()).max(0.0)
}

#[inline]
pub(crate) fn sigmoid_f32(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Exact per-candidate IoU score fusion matching `folo_vision::model::v2::fuse_cls_iou_scores`.
#[inline]
pub(crate) fn fuse_one_cls_iou(p_cls: f32, iou_logit: f32, alpha: f32) -> (f32, f32) {
    let p_iou = sigmoid_f32(iou_logit);
    if alpha == 0.0 {
        return (p_cls, p_iou);
    }
    let s = if p_cls.is_nan() { f32::NAN } else { p_cls.clamp(0.0, 1.0) };
    let fused = if alpha == 1.0 {
        p_iou
    } else if alpha == 0.5 {
        (s * p_iou).sqrt()
    } else {
        s.powf(1.0 - alpha) * p_iou.powf(alpha)
    };
    (fused, p_iou)
}

/// Run the single-kernel GPU `Tensor::detect_candidates` decode inside a `ForwardPlans` closure
/// (reading `F16` directly without casting), plus optional native-dtype `iou_raw` (+ per-anchor
/// runner-up class logit when `num_classes > 1` so exact first-class tie-breaking never needs an
/// extra sync on non-tied frames).
#[allow(clippy::too_many_arguments)]
pub(crate) fn gpu_detect_candidates_in_plan(
    box_raw: &Tensor,
    cls_raw: &Tensor,
    iou_raw: Option<&Tensor>,
    anchors_t: &Tensor,
    reg_max: usize,
    num_classes: usize,
    pre_conf: f32,
    use_iou: bool,
) -> Result<Option<GpuCandidateOutputs>> {
    let (box_in, cls_in);
    let (box_ref, cls_ref) = if box_raw.dtype() != cls_raw.dtype() {
        box_in = box_raw.to_dtype(DType::F32)?;
        cls_in = cls_raw.to_dtype(DType::F32)?;
        (&box_in, &cls_in)
    } else {
        (box_raw, cls_raw)
    };
    let params = DetectDecode { reg_max, num_classes, conf: pre_conf };
    let Some(cands) = Tensor::detect_candidates(box_ref, cls_ref, anchors_t, &params)? else {
        return Ok(None);
    };
    let (iou_packed, cls_keep) = match (use_iou, iou_raw) {
        (true, Some(iou)) if num_classes > 1 => {
            let top1 = cls_ref.max(1, true)?;
            let lt_raw = cls_ref.lt(&top1)?;
            let lt_cond = if lt_raw.dtype() == DType::F32 { lt_raw } else { lt_raw.to_dtype(DType::F32)? };
            let floor_t = Tensor::full_with([1, 1, 1], -1000.0, cls_ref.dtype(), cls_ref.device())?;
            let masked = lt_cond.where_cond(cls_ref, &floor_t)?;
            // Adding `(top1 - top1)` preserves NaN / +Inf in `top1` so the host safely inspects
            // `cls_raw` on non-finite logits.
            let runner_up = masked.max(1, true)?.add(&top1.sub(&top1)?)?;
            let packed = if iou.dtype() == runner_up.dtype() {
                Tensor::cat(&[iou.clone(), runner_up], 0)?
            } else {
                let iou_f32 = if iou.dtype() == DType::F32 { iou.clone() } else { iou.to_dtype(DType::F32)? };
                let ru_f32 = if runner_up.dtype() == DType::F32 {
                    runner_up
                } else {
                    runner_up.to_dtype(DType::F32)?
                };
                Tensor::cat(&[iou_f32, ru_f32], 0)?
            };
            (Some(packed), Some(cls_ref.clone()))
        }
        (true, Some(iou)) => (Some(iou.clone()), None),
        _ => (None, None),
    };
    Ok(Some(GpuCandidateOutputs { cands, iou_packed, cls_raw: cls_keep }))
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

/// Split a downloaded `iou_packed` host buffer into `(iou_logits [B*A], Option<runner_up_logits [B*A]>)`
/// with upfront length validation.
pub(crate) fn split_packed_iou_host(
    packed: &[f32],
    batch: usize,
    num_anchors: usize,
) -> Result<(&[f32], Option<&[f32]>)> {
    let expected = batch.checked_mul(num_anchors).ok_or_else(|| {
        OmniError::Invalid(format!(
            "split_packed_iou_host: batch {batch} * num_anchors {num_anchors} overflows"
        ))
    })?;
    if packed.len() == expected {
        Ok((packed, None))
    } else if expected.checked_mul(2) == Some(packed.len()) {
        let (iou, ru) = packed.split_at(expected);
        Ok((iou, Some(ru)))
    } else {
        Err(OmniError::Invalid(format!(
            "split_packed_iou_host: len {} != {expected} or {}",
            packed.len(),
            expected.saturating_mul(2)
        )))
    }
}

/// Decode already-downloaded `detect_candidates` host buffer (`[B, row_words]`) and optional
/// `iou_host` / `runner_up_host` (`[B * A]`) into per-image [`Detection`] lists.
///
/// Returns `Ok(None)` if any image exceeded `cap = (row_words - 1) / DETECT_RECORD_WORDS` so the
/// caller can perform a tail-only readback for the overflowing image(s).
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_candidate_records_host(
    cands_host: &[u32],
    iou_host: Option<&[f32]>,
    runner_up_host: Option<&[f32]>,
    cls_raw: Option<&Tensor>,
    batch: usize,
    row_words: usize,
    num_anchors: usize,
    mode: HeadMode,
    nms: &NmsConfig,
    iou_alpha: f32,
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
    let expected_iou = batch.checked_mul(num_anchors).ok_or_else(|| {
        OmniError::Invalid(format!(
            "decode_candidate_records_host: batch {batch} * num_anchors {num_anchors} overflows"
        ))
    })?;
    if let Some(all) = iou_host
        && all.len() != expected_iou
    {
        return Err(OmniError::Invalid(format!(
            "decode_candidate_records_host: iou_host len {} != batch {batch} * num_anchors {num_anchors}",
            all.len()
        )));
    }
    if let Some(all) = runner_up_host
        && all.len() != expected_iou
    {
        return Err(OmniError::Invalid(format!(
            "decode_candidate_records_host: runner_up_host len {} != batch {batch} * num_anchors {num_anchors}",
            all.len()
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
    for (img_idx, row) in cands_host.chunks_exact(row_words).enumerate() {
        let n = row[0] as usize;
        let iou_img = iou_host.map(|all| &all[img_idx * num_anchors..(img_idx + 1) * num_anchors]);
        let ru_img = runner_up_host.map(|all| &all[img_idx * num_anchors..(img_idx + 1) * num_anchors]);
        out.push(decode_one_image_records(
            &row[1..1 + W * n],
            iou_img,
            ru_img,
            cls_raw,
            img_idx,
            mode,
            nms,
            iou_alpha,
        )?);
    }
    Ok(Some(out))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_one_image_records(
    rec: &[u32],
    iou_img: Option<&[f32]>,
    runner_up_img: Option<&[f32]>,
    cls_raw: Option<&Tensor>,
    img_idx: usize,
    mode: HeadMode,
    nms: &NmsConfig,
    iou_alpha: f32,
) -> Result<Vec<Detection>> {
    const W: usize = DETECT_RECORD_WORDS;
    if rec.is_empty() {
        return Ok(Vec::new());
    }
    let mut cands = Vec::with_capacity(rec.len() / W);
    let mut tied: Vec<(usize, u32, f32)> = Vec::new();
    for chunk in rec.as_chunks::<W>().0 {
        let anchor = chunk[0];
        let mut class = chunk[1];
        let mut score = f32::from_bits(chunk[2]);
        let mut check_tie_iou = None;
        if let Some(iou_row) = iou_img {
            let iou_logit = iou_row[anchor as usize];
            let (fused, p_iou) = fuse_one_cls_iou(score, iou_logit, iou_alpha);
            if p_iou == 0.0 {
                class = 0;
            }
            if fused.is_nan() || fused <= nms.conf {
                continue;
            }
            if class > 0 && p_iou > 0.0 {
                let may_tie = match runner_up_img {
                    Some(ru_row) => {
                        let ru_logit = ru_row[anchor as usize];
                        if ru_logit.is_nan() {
                            true
                        } else {
                            let p_ru = sigmoid_f32(ru_logit).next_up().min(1.0);
                            fuse_one_cls_iou(p_ru, iou_logit, iou_alpha).0 >= fused
                        }
                    }
                    None => false,
                };
                if may_tie {
                    check_tie_iou = Some(iou_logit);
                }
            }
            score = fused;
        } else if score.is_nan() || score <= nms.conf {
            continue;
        }
        let bbox = Xyxy::new(
            f32::from_bits(chunk[3]),
            f32::from_bits(chunk[4]),
            f32::from_bits(chunk[5]),
            f32::from_bits(chunk[6]),
        );
        if let Some(iou_logit) = check_tie_iou {
            tied.push((cands.len(), anchor, iou_logit));
        }
        cands.push(Candidate { anchor, class, score, bbox });
    }
    if !tied.is_empty()
        && let Some(cls_t) = cls_raw
    {
        resolve_iou_ties_for_image(cls_t, img_idx, &tied, &mut cands, nms.conf, iou_alpha)?;
    }
    if cands.is_empty() {
        return Ok(Vec::new());
    }
    cands.sort_unstable_by_key(|c| c.anchor);
    Ok(match mode {
        HeadMode::O2m => nms_candidates(&cands, nms),
        HeadMode::O2o => topk_candidates(&cands, nms),
    })
}

/// Resolve rare post-IoU-fusion first-class ties for the specific suspect anchors of image `img_idx`
/// by gathering only `cls_raw[img_idx, :, tied_anchors]` (matching dense `HeadOutputV2::detections`
/// `to_dtype(F32).sigmoid()` + `fuse_cls_iou_scores` + first-class `argmax`).
fn resolve_iou_ties_for_image(
    cls_raw: &Tensor,
    img_idx: usize,
    tied: &[(usize, u32, f32)],
    cands: &mut Vec<Candidate>,
    conf: f32,
    iou_alpha: f32,
) -> Result<()> {
    let k = tied.len();
    let nc = cls_raw.dims()[1];
    let dev = cls_raw.device();
    let anchor_ids: Vec<u32> = tied.iter().map(|&(_, a, _)| a).collect();
    let mut idx_t = Tensor::from_vec(anchor_ids, [k])?;
    if !dev.is_cpu() {
        idx_t = idx_t.to_device(dev)?;
    }
    let cls_img = cls_raw.narrow(0, img_idx, 1)?.squeeze(0)?; // [nc, A]
    let probs = cls_img
        .index_select(1, &idx_t)?
        .to_dtype(DType::F32)?
        .sigmoid()?
        .to_device(Device::Cpu)?
        .to_vec::<f32>()?; // [nc, k]
    let mut keep_mask = vec![true; cands.len()];
    let mut any_dropped = false;
    for (j, &(cand_idx, _, iou_logit)) in tied.iter().enumerate() {
        let mut best_c = 0u32;
        let mut best_s = fuse_one_cls_iou(probs[j], iou_logit, iou_alpha).0;
        for c in 1..nc {
            let (s, _) = fuse_one_cls_iou(probs[c * k + j], iou_logit, iou_alpha);
            if s > best_s {
                best_s = s;
                best_c = c as u32;
            }
        }
        if best_s.is_nan() || best_s <= conf {
            keep_mask[cand_idx] = false;
            any_dropped = true;
        } else {
            cands[cand_idx].class = best_c;
            cands[cand_idx].score = best_s;
        }
    }
    if any_dropped {
        let mut idx = 0usize;
        cands.retain(|_| {
            let keep = keep_mask[idx];
            idx += 1;
            keep
        });
    }
    Ok(())
}

/// Download `[B, 1 + 7 * cap]` candidate records (plus optional native-dtype packed IoU / runner-up)
/// in ONE `folo_gpu::download_many` submission and finish NMS / top-k on host, handling any
/// overflowing images via ONE batched tail-only `download_many` (reusing already-downloaded prefix
/// records and IoU tensors).
#[allow(clippy::too_many_arguments)]
pub(crate) fn finish_gpu_candidate_tensors(
    cands_u32: &Tensor,
    iou_packed: Option<&Tensor>,
    cls_raw: Option<&Tensor>,
    num_anchors: usize,
    mode: HeadMode,
    nms: &NmsConfig,
    iou_alpha: f32,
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
    let (cands_host, iou_packed_host) = if let Some(ref ctx) = ctx_opt {
        if let Some(iou_t) = iou_packed {
            let mut host = folo_gpu::download_many(ctx, &[&cands_slice, iou_t])?;
            let iou_v = host_tensor_to_f32_vec(&host.pop().expect("iou"))?;
            let cands_v = host.pop().expect("cands").to_vec::<u32>()?;
            (cands_v, Some(iou_v))
        } else {
            let mut host = folo_gpu::download_many(ctx, &[&cands_slice])?;
            (host.pop().expect("cands").to_vec::<u32>()?, None)
        }
    } else {
        let cands_v = cands_slice.to_device(Device::Cpu)?.to_vec::<u32>()?;
        let iou_v = match iou_packed {
            Some(t) => Some(host_tensor_to_f32_vec(&t.to_device(Device::Cpu)?)?),
            None => None,
        };
        (cands_v, iou_v)
    };

    let (iou_host, ru_host) = match iou_packed_host.as_deref() {
        Some(all) => {
            let (iou, ru) = split_packed_iou_host(all, b, num_anchors)?;
            (Some(iou), ru)
        }
        None => (None, None),
    };

    if let Some(dets) = decode_candidate_records_host(
        &cands_host,
        iou_host,
        ru_host,
        cls_raw,
        b,
        row_words,
        num_anchors,
        mode,
        nms,
        iou_alpha,
    )? {
        return Ok(dets);
    }

    // Rare overflow fallback: batch ONLY the missing tail records (`1 + W * cap .. 1 + W * n`) for
    // overflowing images in ONE `download_many`, reusing prefix records and IoU already on host.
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
    for (i, row) in cands_host.chunks_exact(row_words).enumerate() {
        let n = row[0] as usize;
        let iou_img = iou_host.map(|all| &all[i * num_anchors..(i + 1) * num_anchors]);
        let ru_img = ru_host.map(|all| &all[i * num_anchors..(i + 1) * num_anchors]);
        if n <= cap {
            out.push(decode_one_image_records(
                &row[1..1 + W * n],
                iou_img,
                ru_img,
                cls_raw,
                i,
                mode,
                nms,
                iou_alpha,
            )?);
        } else {
            let tail = tail_iter.next().expect("overflow tail");
            let mut full = Vec::with_capacity(W * n);
            full.extend_from_slice(&row[1..1 + W * cap]);
            full.extend_from_slice(&tail);
            out.push(decode_one_image_records(&full, iou_img, ru_img, cls_raw, i, mode, nms, iou_alpha)?);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use folo_core::Tensor;
    use folo_vision::model::HeadMode;
    use folo_vision::nms::NmsConfig;

    use super::{decode_candidate_records_host, fuse_one_cls_iou, sigmoid_f32};

    #[test]
    fn sparse_iou_fusion_preserves_first_class_tie_breaking() {
        // Exact tie counterexample: p_cls[0] = 0.5, p_cls[1] = 0.5.next_up() (0.5000000596046448),
        // p_iou = 0.5 (logit = 0.0), alpha = 0.5 -> both fuse to exact 0.5f32, so class 0 MUST win!
        let logit0 = 0.0f32;
        let logit1 = 2.0f32.powi(-22); // sigmoid(2^-22) == 0.5000000596046448 == 0.5f32.next_up()
        let p0 = sigmoid_f32(logit0);
        let p1 = sigmoid_f32(logit1);
        assert_eq!(p0, 0.5f32);
        assert_eq!(p1, 0.5f32.next_up());
        assert_eq!(fuse_one_cls_iou(p0, 0.0, 0.5).0, 0.5f32);
        assert_eq!(fuse_one_cls_iou(p1, 0.0, 0.5).0, 0.5f32);

        // Simulated detect_candidates output: picked class 1 with p1 before IoU fusion.
        let cands_host: Vec<u32> = vec![
            1, // count = 1
            0, // anchor = 0
            1, // class = 1 (pre-fusion argmax)
            p1.to_bits(),
            0.0f32.to_bits(),
            0.0f32.to_bits(),
            10.0f32.to_bits(),
            10.0f32.to_bits(),
        ];
        let iou_host = [0.0f32]; // p_iou = 0.5
        let runner_up_host = [logit0]; // runner-up logit = 0.0 -> p_ru = 0.5
        let cls_raw = Tensor::from_slice(&[logit0, logit1], [1, 2, 1]).unwrap();
        let nms = NmsConfig { conf: 0.25, iou: 0.45, ..NmsConfig::default() };

        let dets = decode_candidate_records_host(
            &cands_host,
            Some(&iou_host),
            Some(&runner_up_host),
            Some(&cls_raw),
            1,
            cands_host.len(),
            1,
            HeadMode::O2m,
            &nms,
            0.5,
        )
        .unwrap()
        .unwrap();
        assert_eq!(dets.len(), 1);
        assert_eq!(dets[0].len(), 1);
        assert_eq!(dets[0][0].class, 0, "tied fused IoU score must break in favor of class 0");
        assert_eq!(dets[0][0].score, 0.5f32);
    }

    #[test]
    fn decode_candidate_records_host_rejects_mismatched_iou_len() {
        let cands_host = vec![0u32; 1 + 7];
        let nms = NmsConfig::default();
        let err = decode_candidate_records_host(
            &cands_host,
            Some(&[0.0, 0.0]), // len 2 != batch 1 * num_anchors 1
            None,
            None,
            1,
            cands_host.len(),
            1,
            HeadMode::O2m,
            &nms,
            0.5,
        );
        assert!(err.is_err());
    }

    #[test]
    fn gpu_sparse_iou_fusion_preserves_first_class_tie_breaking_vs_dense() {
        let Ok(ctx) = folo_gpu::GpuContext::shared() else { return };
        if ctx.summary().device_type == "Cpu" && std::env::var("FOLO_GPU_TEST_SOFTWARE").is_err() {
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

        // Fast GPU candidate decode + exact IoU tie-breaking.
        let anchors_t = super::super::cached_omni_anchors_tensor(dev, pixel_hw, strides).unwrap();
        let pre_conf = super::iou_pre_conf(nms.conf, alpha);
        let gpu_out = super::gpu_detect_candidates_in_plan(
            &box_raw,
            &cls_raw,
            Some(&iou_raw),
            &anchors_t,
            reg_max,
            num_classes,
            pre_conf,
            true,
        )
        .unwrap()
        .expect("GPU detect_candidates supported");
        let sparse_dets = super::finish_gpu_candidate_tensors(
            &gpu_out.cands,
            gpu_out.iou_packed.as_ref(),
            gpu_out.cls_raw.as_ref(),
            num_anchors,
            HeadMode::O2m,
            &nms,
            alpha,
        )
        .unwrap()
        .pop()
        .unwrap();

        assert_eq!(sparse_dets.len(), dense_dets.len());
        assert_eq!(
            sparse_dets[0].class, dense_dets[0].class,
            "GPU sparse IoU tie-breaking must match dense HeadOutputV2::detections"
        );
        assert!((sparse_dets[0].score - dense_dets[0].score).abs() < 1e-6);
    }
}
