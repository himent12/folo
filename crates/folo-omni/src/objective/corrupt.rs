//! Deterministic on-device temporal frame corruption (`TemporalOcclusionTraining`) that trains
//! [`crate::PredictiveFusionGate`] to recover detections on occluded, noisy, blurred, or dimmed frames.

use std::collections::HashMap;

use folo_core::rng::Rng;
use folo_core::{DType, Tensor, no_grad, with_autocast};
use folo_data::world::FrameBox;

use super::loss_helpers::{detach_f32, to_device_f32};
use crate::error::{OmniError, Result, check_prob_f32, ensure_omni};

/// Deterministically corrupt a random subset of target frames `x1` (`[B, C, H, W]`).
pub fn corrupt_target_frames(x1: &Tensor, prob: f32, rng: &mut Rng) -> Result<(Tensor, bool)> {
    corrupt_target_frames_with_boxes(x1, None, prob, rng)
}

/// Deterministically corrupt a random subset of target frames `x1` in pixel space with optional GT boxes.
pub fn corrupt_target_frames_with_boxes(
    x1: &Tensor,
    boxes: Option<&[Vec<FrameBox>]>,
    prob: f32,
    rng: &mut Rng,
) -> Result<(Tensor, bool)> {
    corrupt_target_frames_with_boxes_in_space(x1, boxes, prob, true, rng)
}

/// Deterministically corrupt a random subset of target frames `x1` in pixel or VAE latent space.
pub fn corrupt_target_frames_with_boxes_in_space(
    x1: &Tensor,
    boxes: Option<&[Vec<FrameBox>]>,
    prob: f32,
    pixel_space: bool,
    rng: &mut Rng,
) -> Result<(Tensor, bool)> {
    let (out, mask) = corrupt_target_frames_with_boxes_in_space_mask(x1, boxes, prob, pixel_space, rng)?;
    Ok((out, mask.iter().any(|&c| c)))
}

pub(crate) fn corrupt_target_frames_with_boxes_in_space_mask(
    x1: &Tensor,
    boxes: Option<&[Vec<FrameBox>]>,
    prob: f32,
    pixel_space: bool,
    rng: &mut Rng,
) -> Result<(Tensor, Vec<bool>)> {
    corrupt_target_frames_with_boxes_in_space_mask_opts(x1, boxes, prob, 0.0, pixel_space, rng)
}

/// Extended variant accepting opt-in `small_entity_knockout_prob` in `[0.0, 1.0]`.
pub fn corrupt_target_frames_with_small_entity_knockout(
    x1: &Tensor,
    boxes: Option<&[Vec<FrameBox>]>,
    prob: f32,
    small_entity_knockout_prob: f32,
    pixel_space: bool,
    rng: &mut Rng,
) -> Result<(Tensor, bool)> {
    let (out, mask) = corrupt_target_frames_with_boxes_in_space_mask_opts(
        x1,
        boxes,
        prob,
        small_entity_knockout_prob,
        pixel_space,
        rng,
    )?;
    Ok((out, mask.iter().any(|&c| c)))
}

fn validate_corrupt_common(
    x1: &Tensor,
    boxes: Option<&[Vec<FrameBox>]>,
    small_entity_knockout_prob: f32,
    caller: &str,
) -> Result<(usize, usize, usize)> {
    let (b, _, h, w) = x1.dims4().map_err(|_| {
        OmniError::Invalid(format!("corrupt_target_frames: expected 4-D [B, C, H, W], got {:?}", x1.dims()))
    })?;
    check_prob_f32(caller, "small_entity_knockout_prob", small_entity_knockout_prob)?;
    if let Some(bs) = boxes {
        ensure_omni!(
            bs.len() == b,
            "corrupt_target_frames_with_boxes: boxes len ({}) != batch size ({b})",
            bs.len()
        );
    }
    Ok((b, h, w))
}

pub(crate) fn corrupt_target_frames_with_boxes_in_space_mask_opts(
    x1: &Tensor,
    boxes: Option<&[Vec<FrameBox>]>,
    prob: f32,
    small_entity_knockout_prob: f32,
    pixel_space: bool,
    rng: &mut Rng,
) -> Result<(Tensor, Vec<bool>)> {
    check_prob_f32("corrupt_target_frames", "prob", prob)?;
    let (b, h, w) = validate_corrupt_common(x1, boxes, small_entity_knockout_prob, "corrupt_target_frames")?;
    if prob == 0.0 || b == 0 || h == 0 || w == 0 {
        return Ok((x1.clone(), vec![false; b]));
    }
    corrupt_frames_inner(x1, boxes, prob, None, small_entity_knockout_prob, pixel_space, rng)
}

pub(super) fn corrupt_frames_selected_in_space_mask_opts(
    x1: &Tensor,
    boxes: Option<&[Vec<FrameBox>]>,
    selected: &[bool],
    small_entity_knockout_prob: f32,
    pixel_space: bool,
    rng: &mut Rng,
) -> Result<(Tensor, Vec<bool>)> {
    let (b, h, w) =
        validate_corrupt_common(x1, boxes, small_entity_knockout_prob, "corrupt_frames_selected_in_space")?;
    ensure_omni!(
        selected.len() == b,
        "corrupt_frames_selected_in_space: selected len ({}) != batch size ({b})",
        selected.len()
    );
    if b == 0 || h == 0 || w == 0 || !selected.iter().any(|&s| s) {
        return Ok((x1.clone(), vec![false; b]));
    }
    corrupt_frames_inner(x1, boxes, 1.0, Some(selected), small_entity_knockout_prob, pixel_space, rng)
}

type OcclusionRect = (usize, usize, usize, usize);
type OcclusionPlan = (f32, Vec<OcclusionRect>);

#[inline]
fn box_to_padded_rect(fb: &FrameBox, wf: f32, hf: f32, pad: f32) -> Option<OcclusionRect> {
    let x0 = (((fb.cx - fb.w * 0.5) * wf).floor() - pad).max(0.0) as usize;
    let y0 = (((fb.cy - fb.h * 0.5) * hf).floor() - pad).max(0.0) as usize;
    let x1_r = (((fb.cx + fb.w * 0.5) * wf).ceil() + pad).clamp(0.0, wf) as usize;
    let y1_r = (((fb.cy + fb.h * 0.5) * hf).ceil() + pad).clamp(0.0, hf) as usize;
    (x1_r > x0 && y1_r > y0).then_some((x0, y0, x1_r, y1_r))
}

/// Convert a normalized [`FrameBox`] (`cx, cy, w, h in [0, 1]`) into a padded spatial grid
/// occlusion rectangle `[x0, y0, x1, y1]` clamped to `[0..=w] x [0..=h]`.
///
/// Returns `None` if `fb` has non-finite or non-positive extent or collapses to zero area.
pub fn frame_box_to_occlusion_rect(fb: &FrameBox, h: usize, w: usize, pad: f32) -> Option<[usize; 4]> {
    if !fb.cx.is_finite()
        || !fb.cy.is_finite()
        || !fb.w.is_finite()
        || !fb.h.is_finite()
        || fb.w <= 0.0
        || fb.h <= 0.0
        || !pad.is_finite()
        || pad < 0.0
        || h == 0
        || w == 0
    {
        return None;
    }
    box_to_padded_rect(fb, w as f32, h as f32, pad).map(|(x0, y0, x1, y1)| [x0, y0, x1, y1])
}

fn build_small_entity_knockout_rects(
    sample_boxes: &[FrameBox],
    h: usize,
    w: usize,
    pixel_space: bool,
    rng: &mut Rng,
) -> Vec<OcclusionRect> {
    let mut class_counts: HashMap<u32, usize> = HashMap::new();
    let mut valid: Vec<(usize, u32, f32)> = Vec::with_capacity(sample_boxes.len());
    for (idx, fb) in sample_boxes.iter().enumerate() {
        if fb.cx.is_finite()
            && fb.cy.is_finite()
            && fb.w.is_finite()
            && fb.h.is_finite()
            && fb.w > 0.0
            && fb.h > 0.0
        {
            *class_counts.entry(fb.class_id).or_insert(0) += 1;
            valid.push((idx, fb.class_id, fb.w * fb.h));
        }
    }
    if valid.is_empty() {
        return Vec::new();
    }

    let min_count = class_counts.values().copied().min().unwrap_or(1);
    const SMALL_AREA_THRESH: f32 = 0.025;
    valid.sort_by(|a, b| {
        let (ca, cb) = (class_counts[&a.1], class_counts[&b.1]);
        let (pa, pb) =
            (!(ca == min_count || a.2 <= SMALL_AREA_THRESH), !(cb == min_count || b.2 <= SMALL_AREA_THRESH));
        pa.cmp(&pb).then_with(|| ca.cmp(&cb)).then_with(|| a.2.total_cmp(&b.2)).then_with(|| a.0.cmp(&b.0))
    });

    let n_valid = valid.len();
    let base_k = (1 + (rng.next_u64() as usize % 3)).min(n_valid);
    let mut chosen: Vec<usize> = valid[..base_k].iter().map(|&(idx, _, _)| idx).collect();
    if n_valid > base_k {
        let rem = n_valid - base_k;
        let extra_n = (rng.next_u64() as usize % 3).min(rem);
        for _ in 0..extra_n {
            let idx = valid[base_k + (rng.next_u64() as usize % rem)].0;
            if !chosen.contains(&idx) {
                chosen.push(idx);
            }
        }
    }

    let (wf, hf) = (w as f32, h as f32);
    chosen
        .into_iter()
        .filter_map(|idx| {
            let pad = if pixel_space {
                2.0 + (rng.next_u64() % 3) as f32
            } else {
                1.0 + (rng.next_u64() % 2) as f32
            };
            box_to_padded_rect(&sample_boxes[idx], wf, hf, pad)
        })
        .collect()
}

fn corrupt_frames_inner(
    x1: &Tensor,
    boxes: Option<&[Vec<FrameBox>]>,
    prob: f32,
    selected: Option<&[bool]>,
    small_entity_knockout_prob: f32,
    pixel_space: bool,
    rng: &mut Rng,
) -> Result<(Tensor, Vec<bool>)> {
    let (b, c, h, w) = x1.dims4()?;

    let mut corrupted_mask = vec![false; b];
    let (mut any_corrupted, mut any_occ, mut any_noise, mut any_dim, mut any_blur) =
        (false, false, false, false, false);
    let mut occ_plans: Vec<Option<OcclusionPlan>> = vec![None; b];
    let mut noise_stds = vec![0.0f32; b];
    let mut dim_scales = vec![1.0f32; b];
    let mut dim_shifts = vec![0.0f32; b];
    let mut blur_mask = vec![0.0f32; b];

    for bi in 0..b {
        if !selected.map_or_else(|| rng.next_f32() < prob, |m| m[bi]) {
            continue;
        }
        corrupted_mask[bi] = true;
        any_corrupted = true;

        if small_entity_knockout_prob > 0.0
            && let Some(sample_boxes) = boxes.map(|bs| &bs[bi])
            && !sample_boxes.is_empty()
            && rng.next_f32() < small_entity_knockout_prob
        {
            let rects = build_small_entity_knockout_rects(sample_boxes, h, w, pixel_space, rng);
            if !rects.is_empty() {
                let fill_val = if pixel_space && rng.next_f32() < 0.80 { -1.0f32 } else { 0.0f32 };
                occ_plans[bi] = Some((fill_val, rects));
                any_occ = true;
                if rng.next_f32() < 0.30 {
                    let scale = rng.uniform(0.25, 0.55);
                    dim_scales[bi] = scale;
                    dim_shifts[bi] = if pixel_space { -(1.0 - scale) } else { 0.0 };
                    any_dim = true;
                    if h >= 2 && w >= 2 && h.is_multiple_of(2) && w.is_multiple_of(2) {
                        blur_mask[bi] = 1.0;
                        any_blur = true;
                    }
                }
                continue;
            }
        }

        match rng.next_u64() % 4 {
            0 | 1 => {
                let fill_val = if pixel_space && rng.next_f32() < 0.75 { -1.0f32 } else { 0.0f32 };
                let mut rects = Vec::new();
                if rng.next_f32() < 0.15 {
                    rects.push((0, 0, w, h));
                } else {
                    if let Some(sample_boxes) = boxes.map(|bs| &bs[bi])
                        && !sample_boxes.is_empty()
                    {
                        let n_boxes = sample_boxes.len();
                        let target_n = (rng.next_u64() as usize % n_boxes) + 1;
                        let (wf, hf) = (w as f32, h as f32);
                        let start = (rng.next_u64() as usize) % n_boxes;
                        for k in 0..target_n {
                            let fb = &sample_boxes[(start + k) % n_boxes];
                            if fb.cx.is_finite()
                                && fb.cy.is_finite()
                                && fb.w.is_finite()
                                && fb.h.is_finite()
                                && let Some(rect) = box_to_padded_rect(fb, wf, hf, 1.0)
                            {
                                rects.push(rect);
                            }
                        }
                    }
                    let n_bg = 1 + (rng.next_u64() as usize % 3);
                    for _ in 0..n_bg {
                        let rw = ((w as f32 * rng.uniform(0.15, 0.42)).round() as usize).clamp(1, w);
                        let rh = ((h as f32 * rng.uniform(0.15, 0.42)).round() as usize).clamp(1, h);
                        let x0 = if w > rw { (rng.next_u64() as usize) % (w - rw + 1) } else { 0 };
                        let y0 = if h > rh { (rng.next_u64() as usize) % (h - rh + 1) } else { 0 };
                        rects.push((x0, y0, x0 + rw, y0 + rh));
                    }
                }
                occ_plans[bi] = Some((fill_val, rects));
                any_occ = true;
            }
            2 => {
                noise_stds[bi] = rng.uniform(0.15, 0.40);
                any_noise = true;
            }
            _ => {
                let scale = rng.uniform(0.15, 0.45);
                dim_scales[bi] = scale;
                dim_shifts[bi] = if pixel_space { -(1.0 - scale) } else { 0.0 };
                any_dim = true;
            }
        }
    }

    if !any_corrupted {
        return Ok((x1.clone(), corrupted_mask));
    }

    let (device, orig_dt) = (x1.device(), x1.dtype());
    let _ng = no_grad();
    let out = with_autocast(false, || -> Result<Tensor> {
        let mut y = detach_f32(x1)?;
        if any_blur {
            let factor = if h >= 4 && w >= 4 && h.is_multiple_of(4) && w.is_multiple_of(4) { 4 } else { 2 };
            let blurred = y.avg_pool2d(factor, factor, 0)?.upsample_nearest2d(factor)?;
            let bm_t = to_device_f32(&blur_mask, [b, 1, 1, 1], device)?;
            y = blurred.mul(&bm_t)?.add(&y.mul(&bm_t.rsub_scalar(1.0)?)?)?;
        }
        if any_dim {
            let s_t = to_device_f32(&dim_scales, [b, 1, 1, 1], device)?;
            let b_t = to_device_f32(&dim_shifts, [b, 1, 1, 1], device)?;
            y = y.mul(&s_t)?.add(&b_t)?;
        }
        if any_noise {
            let std_t = to_device_f32(&noise_stds, [b, 1, 1, 1], device)?;
            let eps = Tensor::randn_on([b, c, h, w], 0.0, 1.0, DType::F32, device, rng)?;
            let y_noised = y.add(&eps.mul(&std_t)?)?;
            y = if pixel_space {
                let noised_mask: Vec<f32> =
                    noise_stds.iter().map(|&s| if s > 0.0 { 1.0 } else { 0.0 }).collect();
                let nm_t = to_device_f32(&noised_mask, [b, 1, 1, 1], device)?;
                y_noised.clamp(-1.0, 1.0)?.mul(&nm_t)?.add(&y.mul(&nm_t.rsub_scalar(1.0)?)?)?
            } else {
                y_noised
            };
        }
        if any_occ {
            let plane = h * w;
            let mut keep_mask = vec![1.0f32; b * plane];
            let mut fill_buf = vec![0.0f32; b * plane];
            for (bi, plan) in occ_plans.into_iter().enumerate() {
                if let Some((fill_val, rects)) = plan {
                    let base = bi * plane;
                    for (x0, y0, x1_r, y1_r) in rects {
                        for py in y0..y1_r {
                            let (start, end) = (base + py * w + x0, base + py * w + x1_r);
                            keep_mask[start..end].fill(0.0);
                            fill_buf[start..end].fill(fill_val);
                        }
                    }
                }
            }
            let m_t = to_device_f32(&keep_mask, [b, 1, h, w], device)?;
            let f_t = to_device_f32(&fill_buf, [b, 1, h, w], device)?;
            y = y.mul(&m_t)?.add(&f_t)?;
        }
        Ok(if orig_dt == DType::F32 { y } else { y.to_dtype(orig_dt)? })
    })?;

    Ok((out, corrupted_mask))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn corrupt_context_last_frame_selected_opts(
    ctx: &Tensor,
    c_z: usize,
    context_len: usize,
    cur_boxes: Option<&[Vec<FrameBox>]>,
    selected: &[bool],
    small_entity_knockout_prob: f32,
    pixel_space: bool,
    rng: &mut Rng,
) -> Result<(Tensor, bool)> {
    if context_len == 0 || !selected.iter().any(|&s| s) {
        return Ok((ctx.clone(), false));
    }
    let c_last = ctx.narrow(1, c_z * (context_len - 1), c_z)?;
    let (c_last_corrupt, mask) = corrupt_frames_selected_in_space_mask_opts(
        &c_last,
        cur_boxes,
        selected,
        small_entity_knockout_prob,
        pixel_space,
        rng,
    )?;
    if !mask.iter().any(|&c| c) {
        return Ok((ctx.clone(), false));
    }
    let out = if context_len == 1 {
        c_last_corrupt
    } else {
        Tensor::cat(&[ctx.narrow(1, 0, c_z * (context_len - 1))?, c_last_corrupt], 1)?
    };
    Ok((out, true))
}

/// Deterministically mask fixed per-lane spatial rectangles `[x0, y0, x1, y1]` across arbitrary
/// frame slots (`c_0..c_{L-1}` or single-frame `x1`) of a `[B, c_z * num_slots, H, W]` tensor.
///
/// - `lane_rects[bi]` specifies the optional grid-space rectangle `[x0, y0, x1, y1]` (clamped to
///   `[0..=W, 0..=H]`) for batch lane `bi`.
/// - `lane_slot_mask[bi][slot]` selects which frame slots `0..num_slots` of lane `bi` are masked.
/// - In pixel space (`pixel_space == true`), masked pixels are filled with `pixel_fill` (typically
///   `-1.0` black or `0.0` mid-gray, clamped to `[-1.0, 1.0]`). In latent space
///   (`pixel_space == false`), masked entries are always filled with `0.0`.
///
/// Runs inside `no_grad()` in `F32`, preserving input dtype and device. Returns `(out, any_masked)`.
pub fn corrupt_span_with_fixed_rects(
    frames: &Tensor,
    c_z: usize,
    lane_rects: &[Option<[usize; 4]>],
    lane_slot_mask: &[Vec<bool>],
    pixel_space: bool,
    pixel_fill: f32,
) -> Result<(Tensor, bool)> {
    let (b, c_total, h, w) = frames.dims4().map_err(|_| {
        OmniError::Invalid(format!(
            "corrupt_span_with_fixed_rects: expected 4-D [B, C, H, W], got {:?}",
            frames.dims()
        ))
    })?;
    ensure_omni!(
        c_z > 0 && c_total.is_multiple_of(c_z),
        "corrupt_span_with_fixed_rects: channel dim ({c_total}) must be a positive multiple of c_z ({c_z})"
    );
    ensure_omni!(
        pixel_fill.is_finite(),
        "corrupt_span_with_fixed_rects: pixel_fill must be finite, got {pixel_fill}"
    );
    let num_slots = c_total / c_z;
    ensure_omni!(
        lane_rects.len() == b,
        "corrupt_span_with_fixed_rects: lane_rects len ({}) != batch size ({b})",
        lane_rects.len()
    );
    ensure_omni!(
        lane_slot_mask.len() == b,
        "corrupt_span_with_fixed_rects: lane_slot_mask len ({}) != batch size ({b})",
        lane_slot_mask.len()
    );
    for (bi, mask) in lane_slot_mask.iter().enumerate() {
        ensure_omni!(
            mask.len() == num_slots,
            "corrupt_span_with_fixed_rects: lane_slot_mask[{bi}] len ({}) != num_slots ({num_slots})",
            mask.len()
        );
    }
    if b == 0 || num_slots == 0 || h == 0 || w == 0 {
        return Ok((frames.clone(), false));
    }

    let eff_fill = if pixel_space { pixel_fill.clamp(-1.0, 1.0) } else { 0.0f32 };
    let plane = h * w;
    let total_planes = b * num_slots;
    let mut keep_mask = vec![1.0f32; total_planes * plane];
    let mut fill_buf = vec![0.0f32; total_planes * plane];
    let mut any_masked = false;

    for bi in 0..b {
        let Some([rx0, ry0, rx1, ry1]) = lane_rects[bi] else {
            continue;
        };
        let (x0, y0, x1_r, y1_r) = (rx0.min(w), ry0.min(h), rx1.min(w), ry1.min(h));
        if x1_r <= x0 || y1_r <= y0 {
            continue;
        }
        for (slot, &mask_slot) in lane_slot_mask[bi].iter().enumerate() {
            if !mask_slot {
                continue;
            }
            any_masked = true;
            let base = (bi * num_slots + slot) * plane;
            for py in y0..y1_r {
                let (start, end) = (base + py * w + x0, base + py * w + x1_r);
                keep_mask[start..end].fill(0.0);
                fill_buf[start..end].fill(eff_fill);
            }
        }
    }

    if !any_masked {
        return Ok((frames.clone(), false));
    }

    let (device, orig_dt) = (frames.device(), frames.dtype());
    let _ng = no_grad();
    let out = with_autocast(false, || -> Result<Tensor> {
        let y = detach_f32(frames)?.contiguous()?.reshape([total_planes, c_z, h, w])?;
        let m_t = to_device_f32(&keep_mask, [total_planes, 1, h, w], device)?;
        let f_t = to_device_f32(&fill_buf, [total_planes, 1, h, w], device)?;
        let masked = y.mul(&m_t)?.add(&f_t)?.reshape([b, c_total, h, w])?;
        Ok(if orig_dt == DType::F32 { masked } else { masked.to_dtype(orig_dt)? })
    })?;
    Ok((out, true))
}
