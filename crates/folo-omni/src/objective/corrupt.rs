//! Deterministic on-device temporal frame corruption (`TemporalOcclusionTraining`) that trains
//! [`crate::PredictiveFusionGate`] to recover detections on occluded, noisy, blurred, or dimmed frames.

use std::collections::HashMap;

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad, with_autocast};
use folo_data::world::FrameBox;

use crate::error::{OmniError, Result};

/// Deterministically corrupt a random subset of target frames `x1` (`[B, C, H, W]`, `[-1, 1]` pixels
/// or latents) with probability `prob` per sample, returning `(corrupted, any_corrupted)`.
///
/// Equivalent to [`corrupt_target_frames_with_boxes`] with `boxes = None`.
pub fn corrupt_target_frames(x1: &Tensor, prob: f32, rng: &mut Rng) -> Result<(Tensor, bool)> {
    corrupt_target_frames_with_boxes(x1, None, prob, rng)
}

/// Deterministically corrupt a random subset of target frames `x1` (`[B, C, H, W]`, `[-1, 1]` pixels)
/// with probability `prob` per sample, optionally targeting ground-truth entity `boxes` with blackout
/// occlusion patches so [`crate::PredictiveFusionGate`] learns true object permanence.
///
/// Equivalent to [`corrupt_target_frames_with_boxes_in_space`] with `pixel_space = true`.
pub fn corrupt_target_frames_with_boxes(
    x1: &Tensor,
    boxes: Option<&[Vec<FrameBox>]>,
    prob: f32,
    rng: &mut Rng,
) -> Result<(Tensor, bool)> {
    corrupt_target_frames_with_boxes_in_space(x1, boxes, prob, true, rng)
}

/// Deterministically corrupt a random subset of target frames `x1` (`[B, C, H, W]`, `[-1, 1]` pixels
/// when `pixel_space == true` or unbounded VAE latents when `pixel_space == false`) with probability
/// `prob` per sample, optionally targeting ground-truth entity `boxes` with blackout occlusion
/// patches so [`crate::PredictiveFusionGate`] learns true object permanence.
///
/// Each corrupted sample deterministically receives one of three degradations:
/// 1. **Occlusion blackout**: entity-targeted blackout patches (when `boxes` is provided) plus 1–3
///    random blackout rectangles, or occasional full-frame blackout, filled with true black (`-1.0`
///    in `[-1, 1]` pixel space, or `0.0` in 25% of pixel-space samples for gray-blackout
///    generalization; always `0.0` in VAE latent space).
/// 2. **Gaussian sensor noise**: additive zero-mean Gaussian noise with `sigma in [0.15, 0.40]`.
///    Clamping to `[-1.0, 1.0]` is applied only in `pixel_space` and only to samples that received
///    Gaussian noise, preserving uncorrupted samples and unbounded VAE latents bit-identically.
/// 3. **Low-light contrast dimming**: brightness/contrast attenuation with `scale in [0.15, 0.45]`
///    (toward `-1.0` in `pixel_space`, or toward `0.0` in VAE latent space).
///
/// Runs cleanly on both CPU and GPU without mutating `x1`. When `prob == 0.0`, returns
/// `(x1.clone(), false)` with zero tensor ops or RNG draws.
pub fn corrupt_target_frames_with_boxes_in_space(
    x1: &Tensor,
    boxes: Option<&[Vec<FrameBox>]>,
    prob: f32,
    pixel_space: bool,
    rng: &mut Rng,
) -> Result<(Tensor, bool)> {
    let (out, mask) = corrupt_target_frames_with_boxes_in_space_mask(x1, boxes, prob, pixel_space, rng)?;
    let any = mask.iter().any(|&c| c);
    Ok((out, any))
}

/// Internal variant of [`corrupt_target_frames_with_boxes_in_space`] also returning the per-sample
/// `corrupted_mask: Vec<bool>` (`true` iff sample `bi` was modified) so [`super::OmniObjective`]
/// can reuse detached clean rows of the temporal vision forward pass as JEPA `target_neck`.
pub(crate) fn corrupt_target_frames_with_boxes_in_space_mask(
    x1: &Tensor,
    boxes: Option<&[Vec<FrameBox>]>,
    prob: f32,
    pixel_space: bool,
    rng: &mut Rng,
) -> Result<(Tensor, Vec<bool>)> {
    corrupt_target_frames_with_boxes_in_space_mask_opts(x1, boxes, prob, 0.0, pixel_space, rng)
}

/// Extended variant of [`corrupt_target_frames_with_boxes_in_space`] accepting opt-in
/// `small_entity_knockout_prob` in `[0.0, 1.0]` (`0.0` is bit-identical to legacy behavior),
/// returning `(corrupted, any_corrupted)`.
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

/// Extended variant of [`corrupt_target_frames_with_boxes_in_space_mask`] accepting opt-in
/// `small_entity_knockout_prob` in `[0.0, 1.0]` (`0.0` is bit-identical to legacy behavior).
pub(crate) fn corrupt_target_frames_with_boxes_in_space_mask_opts(
    x1: &Tensor,
    boxes: Option<&[Vec<FrameBox>]>,
    prob: f32,
    small_entity_knockout_prob: f32,
    pixel_space: bool,
    rng: &mut Rng,
) -> Result<(Tensor, Vec<bool>)> {
    let (b, _, h, w) = x1.dims4().map_err(|_| {
        OmniError::Invalid(format!("corrupt_target_frames: expected 4-D [B, C, H, W], got {:?}", x1.dims()))
    })?;
    if !prob.is_finite() || !(0.0..=1.0).contains(&prob) {
        return Err(OmniError::Invalid(format!(
            "corrupt_target_frames: prob must be finite and in [0.0, 1.0], got {prob}"
        )));
    }
    if !small_entity_knockout_prob.is_finite() || !(0.0..=1.0).contains(&small_entity_knockout_prob) {
        return Err(OmniError::Invalid(format!(
            "corrupt_target_frames: small_entity_knockout_prob must be finite and in [0.0, 1.0], got {small_entity_knockout_prob}"
        )));
    }
    if let Some(bs) = boxes
        && bs.len() != b
    {
        return Err(OmniError::Invalid(format!(
            "corrupt_target_frames_with_boxes: boxes len ({}) != batch size ({b})",
            bs.len()
        )));
    }
    if prob == 0.0 || b == 0 || h == 0 || w == 0 {
        return Ok((x1.clone(), vec![false; b]));
    }
    corrupt_frames_inner(x1, boxes, prob, None, small_entity_knockout_prob, pixel_space, rng)
}

/// Mask-returning variant corrupting ONLY the batch samples where `selected[bi]` is `true`,
/// with optional `small_entity_knockout_prob` (`0.0` matches legacy behavior bit-identically).
pub(super) fn corrupt_frames_selected_in_space_mask_opts(
    x1: &Tensor,
    boxes: Option<&[Vec<FrameBox>]>,
    selected: &[bool],
    small_entity_knockout_prob: f32,
    pixel_space: bool,
    rng: &mut Rng,
) -> Result<(Tensor, Vec<bool>)> {
    let (b, _, h, w) = x1.dims4().map_err(|_| {
        OmniError::Invalid(format!("corrupt_target_frames: expected 4-D [B, C, H, W], got {:?}", x1.dims()))
    })?;
    if selected.len() != b {
        return Err(OmniError::Invalid(format!(
            "corrupt_frames_selected_in_space: selected len ({}) != batch size ({b})",
            selected.len()
        )));
    }
    if !small_entity_knockout_prob.is_finite() || !(0.0..=1.0).contains(&small_entity_knockout_prob) {
        return Err(OmniError::Invalid(format!(
            "corrupt_frames_selected_in_space: small_entity_knockout_prob must be finite and in [0.0, 1.0], got {small_entity_knockout_prob}"
        )));
    }
    if let Some(bs) = boxes
        && bs.len() != b
    {
        return Err(OmniError::Invalid(format!(
            "corrupt_target_frames_with_boxes: boxes len ({}) != batch size ({b})",
            bs.len()
        )));
    }
    if b == 0 || h == 0 || w == 0 || !selected.iter().any(|&s| s) {
        return Ok((x1.clone(), vec![false; b]));
    }
    corrupt_frames_inner(x1, boxes, 1.0, Some(selected), small_entity_knockout_prob, pixel_space, rng)
}

type OcclusionRect = (usize, usize, usize, usize);
type OcclusionPlan = (f32, Vec<OcclusionRect>);

/// Select small / minority-class ground-truth boxes for localized 100%-coverage knockout, padded
/// by `2..=4` pixels in pixel space (or `1..=2` cells in latent space) so ZERO antialiased edge
/// pixels of tiny moving sprites (e.g. a 4×4 Breakout ball or distant pedestrian) leak through.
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
    // Prioritize boxes that are both minority-class and small-area, sorting ascending by
    // `(is_not_priority, class_count, area)` so rare tiny sprites (e.g. ball/paddle) come first.
    valid.sort_by(|a, b| {
        let ca = class_counts[&a.1];
        let cb = class_counts[&b.1];
        let pa = !(ca == min_count || a.2 <= SMALL_AREA_THRESH);
        let pb = !(cb == min_count || b.2 <= SMALL_AREA_THRESH);
        pa.cmp(&pb).then_with(|| ca.cmp(&cb)).then_with(|| a.2.total_cmp(&b.2)).then_with(|| a.0.cmp(&b.0))
    });

    // Always knock out the top 1..=3 rarest/smallest entities, plus 0..=2 additional small boxes
    // when the frame contains many entities (e.g. Breakout bricks).
    let n_valid = valid.len();
    let base_k = (1 + (rng.next_u64() as usize % 3)).min(n_valid);
    let mut chosen = Vec::with_capacity(base_k + 2);
    for &(idx, _, _) in &valid[..base_k] {
        chosen.push(idx);
    }
    if n_valid > base_k {
        let extra_n = (rng.next_u64() as usize % 3).min(n_valid - base_k);
        let rem = n_valid - base_k;
        for _ in 0..extra_n {
            let pick = base_k + (rng.next_u64() as usize % rem);
            let idx = valid[pick].0;
            if !chosen.contains(&idx) {
                chosen.push(idx);
            }
        }
    }

    let (wf, hf) = (w as f32, h as f32);
    let mut rects = Vec::with_capacity(chosen.len());
    for idx in chosen {
        let fb = &sample_boxes[idx];
        let pad = if pixel_space {
            2.0 + (rng.next_u64() % 3) as f32 // 2, 3, or 4 px full-margin pad
        } else {
            1.0 + (rng.next_u64() % 2) as f32 // 1 or 2 latent cells
        };
        let x0 = (((fb.cx - fb.w * 0.5) * wf).floor() - pad).max(0.0) as usize;
        let y0 = (((fb.cy - fb.h * 0.5) * hf).floor() - pad).max(0.0) as usize;
        let x1_r = (((fb.cx + fb.w * 0.5) * wf).ceil() + pad).clamp(0.0, wf) as usize;
        let y1_r = (((fb.cy + fb.h * 0.5) * hf).ceil() + pad).clamp(0.0, hf) as usize;
        if x1_r > x0 && y1_r > y0 {
            rects.push((x0, y0, x1_r, y1_r));
        }
    }
    rects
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
    let mut any_corrupted = false;
    let mut any_occ = false;
    let mut any_noise = false;
    let mut any_dim = false;
    let mut any_blur = false;

    // Each occluded sample stores `(fill_value, rects)` where `fill_value` is `-1.0` (true RGB
    // black in `[-1, 1]` space) or `0.0` (gray / latent zero blackout).
    let mut occ_plans: Vec<Option<OcclusionPlan>> = vec![None; b];
    let mut noise_stds = vec![0.0f32; b];
    let mut dim_scales = vec![1.0f32; b];
    let mut dim_shifts = vec![0.0f32; b];
    let mut blur_mask = vec![0.0f32; b];

    for bi in 0..b {
        let take = match selected {
            Some(mask) => mask[bi],
            None => rng.next_f32() < prob,
        };
        if !take {
            continue;
        }
        corrupted_mask[bi] = true;
        any_corrupted = true;

        // Opt-in localized small/minority entity knockout curriculum (`0.0` skips RNG draw entirely
        // for bit-exact legacy parity!).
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
                // On 30% of small-entity knockouts, pair with spatial blur + contrast dimming so
                // PredictiveFusionGate learns combined small-object occlusion + blur/low-light recovery.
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

        // Weight occlusion highest (50%) since blackout recovery requires PredictiveFusionGate most
        // strongly, while keeping noise (25%) and low-light dimming (25%) well represented.
        match rng.next_u64() % 4 {
            0 | 1 => {
                let fill_val = if pixel_space && rng.next_f32() < 0.75 { -1.0f32 } else { 0.0f32 };
                let mut rects = Vec::new();

                if rng.next_f32() < 0.15 {
                    // Occasional full-frame blackout forces PredictiveFusionGate to rely fully on
                    // the causal world-model FuturePyramid prior.
                    rects.push((0, 0, w, h));
                } else {
                    // Targeted entity-occluding blackout patches when GT boxes are available.
                    if let Some(sample_boxes) = boxes.map(|bs| &bs[bi])
                        && !sample_boxes.is_empty()
                    {
                        let n_boxes = sample_boxes.len();
                        let target_n = (rng.next_u64() as usize % n_boxes) + 1;
                        let (wf, hf) = (w as f32, h as f32);
                        let start = (rng.next_u64() as usize) % n_boxes;
                        for k in 0..target_n {
                            let fb = &sample_boxes[(start + k) % n_boxes];
                            if !(fb.cx.is_finite()
                                && fb.cy.is_finite()
                                && fb.w.is_finite()
                                && fb.h.is_finite())
                            {
                                continue;
                            }
                            let x0 = (((fb.cx - fb.w * 0.5) * wf).floor() - 1.0).max(0.0) as usize;
                            let y0 = (((fb.cy - fb.h * 0.5) * hf).floor() - 1.0).max(0.0) as usize;
                            let x1_r = (((fb.cx + fb.w * 0.5) * wf).ceil() + 1.0).clamp(0.0, wf) as usize;
                            let y1_r = (((fb.cy + fb.h * 0.5) * hf).ceil() + 1.0).clamp(0.0, hf) as usize;
                            if x1_r > x0 && y1_r > y0 {
                                rects.push((x0, y0, x1_r, y1_r));
                            }
                        }
                    }

                    // 1–3 random blackout occlusion rectangles covering 15–42% of frame width & height.
                    let n_bg = 1 + (rng.next_u64() as usize % 3);
                    for _ in 0..n_bg {
                        let frac_w = rng.uniform(0.15, 0.42);
                        let frac_h = rng.uniform(0.15, 0.42);
                        let rw = ((w as f32 * frac_w).round() as usize).clamp(1, w);
                        let rh = ((h as f32 * frac_h).round() as usize).clamp(1, h);
                        let x0 = if w > rw { (rng.next_u64() as usize) % (w - rw + 1) } else { 0 };
                        let y0 = if h > rh { (rng.next_u64() as usize) % (h - rh + 1) } else { 0 };
                        rects.push((x0, y0, x0 + rw, y0 + rh));
                    }
                }
                occ_plans[bi] = Some((fill_val, rects));
                any_occ = true;
            }
            2 => {
                // Additive Gaussian sensor noise: sigma in [0.15, 0.40].
                noise_stds[bi] = rng.uniform(0.15, 0.40);
                any_noise = true;
            }
            _ => {
                // Low-light contrast dimming:
                // - Pixel space `[-1, 1]`: `(x + 1.0) * scale - 1.0 == x * scale - (1.0 - scale)`.
                // - Latent space (zero-centered, unbounded): `x * scale` with zero shift.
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

    let device = x1.device();
    let orig_dt = x1.dtype();
    let _ng = no_grad();
    let out = with_autocast(false, || -> Result<Tensor> {
        let mut y = if orig_dt == DType::F32 { x1.detach() } else { x1.detach().to_dtype(DType::F32)? };

        if any_blur {
            let factor = if h >= 4 && w >= 4 && h.is_multiple_of(4) && w.is_multiple_of(4) { 4 } else { 2 };
            let blurred = y.avg_pool2d(factor, factor, 0)?.upsample_nearest2d(factor)?;
            let bm_t = to_device_f32(&blur_mask, [b, 1, 1, 1], device)?;
            let keep_t = bm_t.rsub_scalar(1.0)?;
            y = blurred.mul(&bm_t)?.add(&y.mul(&keep_t)?)?;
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
                let keep_mask: Vec<f32> =
                    noise_stds.iter().map(|&s| if s > 0.0 { 0.0 } else { 1.0 }).collect();
                let nm_t = to_device_f32(&noised_mask, [b, 1, 1, 1], device)?;
                let km_t = to_device_f32(&keep_mask, [b, 1, 1, 1], device)?;
                y_noised.clamp(-1.0, 1.0)?.mul(&nm_t)?.add(&y.mul(&km_t)?)?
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
                            let start = base + py * w + x0;
                            let end = base + py * w + x1_r;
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

/// Corrupt the most recent frame (`c_last`) inside a local copy of `ctx` (`[B, C_z * L, H, W]`) on
/// the selected batch lanes without mutating `ctx`, returning `(ctx_out, any_corrupted)`.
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
        let prefix = ctx.narrow(1, 0, c_z * (context_len - 1))?;
        Tensor::cat(&[prefix, c_last_corrupt], 1)?
    };
    Ok((out, true))
}

fn to_device_f32(vals: &[f32], shape: impl Into<folo_core::Shape>, device: Device) -> Result<Tensor> {
    let t = Tensor::from_slice(vals, shape)?;
    Ok(if device.is_cpu() { t } else { t.to_device(device)? })
}
