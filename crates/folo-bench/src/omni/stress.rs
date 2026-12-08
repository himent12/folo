//! Deterministic, zero-`libm` live-frame stress generators for Axis 2 of `folo-bench::omni`.
//!
//! Supported conditions:
//! - `"occlusion"`: deterministic blackout rectangles scaled by severity `1..=5`, including targeted
//!   entity-occluding blackout patches on alternating frames (`frame_idx % 2 == 0`) to test object
//!   permanence and temporal recovery.
//! - `"noise"`: seeded row-independent additive noise (`folo_core::rng::Rng` + Irwin-Hall `gauss`).
//! - `"low_light"`: deterministic linear-light gain attenuation + shot/read noise matching `folo-bench`.
//! - `"motion_blur"`: deterministic separable horizontal blur kernel matching `folo-bench`.
//!
//! Zero `libm` calls: bit-identical across Linux/Windows, debug/release builds, and rayon thread counts.

use folo_api::BENCH_SEVERITIES;
use folo_core::rng::Rng;
use folo_data::Image;
use folo_data::world::FrameBox;

use super::{OmniBenchError, Result};
use crate::pixels::{convolve_separable_u8, for_rows, gauss, mix, row_rng, srgb};

/// Canonical stress condition names accepted by [`OmniBenchConfig::stress_conditions`].
pub const SUPPORTED_STRESS_CONDITIONS: [&str; 4] = ["occlusion", "noise", "low_light", "motion_blur"];

/// Additive noise standard deviation per severity `1..=5` (in 8-bit RGB levels, matching `folo-bench`).
const NOISE_SIGMA: [f32; 5] = [5.0, 12.0, 22.0, 34.0, 50.0];
/// Low-light linear gain attenuation per severity `1..=5` (matching `folo-bench`).
const LOW_LIGHT_GAIN: [f32; 5] = [0.6, 0.4, 0.25, 0.15, 0.08];
/// Low-light linear shot/read noise level per severity `1..=5` (matching `folo-bench`).
const LOW_LIGHT_NOISE: [f32; 5] = [0.02, 0.03, 0.04, 0.05, 0.06];
/// Relative width fraction for horizontal motion blur half-width per severity `1..=5`.
const MOTION_BLUR_FRAC: [f32; 5] = [0.02, 0.04, 0.06, 0.09, 0.12];
/// Relative frame side fraction for background blackout rectangles per severity `1..=5`.
const OCCLUSION_RECT_FRAC: [f32; 5] = [0.10, 0.14, 0.18, 0.23, 0.28];

const OCCLUSION_TARGET_STREAM: u64 = 0x0CC1_7A86;
const OCCLUSION_BG_STREAM: u64 = 0x0CC1_B6D0;

/// Stress condition applied to live frames during Axis 2 evaluation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OmniStressCondition {
    /// Deterministic blackout rectangles including targeted entity-occluding patches on alternating frames.
    Occlusion,
    /// Seeded zero-`libm` additive noise scaled by severity `1..=5`.
    Noise,
    /// Deterministic linear-light exposure attenuation + shot/read sensor noise.
    LowLight,
    /// Deterministic separable horizontal motion blur.
    MotionBlur,
}

impl OmniStressCondition {
    /// Parses a stress condition name (case-insensitive, trimmed), rejecting unknown names cleanly.
    pub fn parse(name: &str) -> Result<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "occlusion" => Ok(Self::Occlusion),
            "noise" => Ok(Self::Noise),
            "low_light" => Ok(Self::LowLight),
            "motion_blur" => Ok(Self::MotionBlur),
            _ => Err(OmniBenchError::Config(format!(
                "unknown omni stress condition {name:?}; supported: {}",
                SUPPORTED_STRESS_CONDITIONS.join(", ")
            ))),
        }
    }

    /// Canonical wire string for this stress condition.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Occlusion => "occlusion",
            Self::Noise => "noise",
            Self::LowLight => "low_light",
            Self::MotionBlur => "motion_blur",
        }
    }

    /// Stable domain tag for deterministic seed mixing.
    pub(crate) const fn domain_tag(self) -> u64 {
        match self {
            Self::Occlusion => 0x0CC1_0001,
            Self::Noise => 0x0015_E002,
            Self::LowLight => 0x1011_6703,
            Self::MotionBlur => 0xB108_0004,
        }
    }
}

/// Validates a `(condition_name, severity)` pair, returning the parsed condition and validated severity.
pub fn validate_stress_condition(name: &str, severity: u8) -> Result<(OmniStressCondition, u8)> {
    let cond = OmniStressCondition::parse(name)?;
    if !(1..=BENCH_SEVERITIES).contains(&severity) {
        return Err(OmniBenchError::Config(format!(
            "stress condition {:?} severity {severity} is outside 1..={BENCH_SEVERITIES}",
            cond.as_str()
        )));
    }
    Ok((cond, severity))
}

/// Applies a deterministic zero-`libm` stress corruption to `frame` at `severity` (`1..=5`).
///
/// For [`OmniStressCondition::Occlusion`], `boxes` supplies the frame's ground-truth entity boxes so
/// alternating frames (`frame_idx % 2 == 0`) receive targeted entity-occluding blackout patches.
pub fn apply_stress(
    frame: &Image,
    boxes: &[FrameBox],
    condition: OmniStressCondition,
    severity: u8,
    frame_idx: usize,
    seed: u64,
) -> Result<Image> {
    if !(1..=BENCH_SEVERITIES).contains(&severity) {
        return Err(OmniBenchError::Config(format!(
            "stress severity {severity} is outside 1..={BENCH_SEVERITIES}"
        )));
    }
    let (w, h) = (frame.width as usize, frame.height as usize);
    let expected = w.checked_mul(h).and_then(|n| n.checked_mul(3)).ok_or_else(|| {
        OmniBenchError::Env(format!("frame size {}x{} overflows RGB buffer", frame.width, frame.height))
    })?;
    if frame.data.len() != expected {
        return Err(OmniBenchError::Env(format!(
            "frame buffer length {} does not match {}x{}x3 ({expected})",
            frame.data.len(),
            w,
            h
        )));
    }
    if w == 0 || h == 0 {
        return Ok(frame.clone());
    }
    let idx = (severity - 1) as usize;
    let data = match condition {
        OmniStressCondition::Occlusion => {
            apply_occlusion(&frame.data, w, h, boxes, severity, frame_idx, seed)
        }
        OmniStressCondition::Noise => apply_noise(&frame.data, w, NOISE_SIGMA[idx], seed),
        OmniStressCondition::LowLight => {
            apply_low_light(&frame.data, w, LOW_LIGHT_GAIN[idx], LOW_LIGHT_NOISE[idx], seed)
        }
        OmniStressCondition::MotionBlur => apply_motion_blur(&frame.data, w, h, severity, idx),
    };
    Ok(Image { width: frame.width, height: frame.height, data })
}

fn apply_occlusion(
    raw: &[u8],
    w: usize,
    h: usize,
    boxes: &[FrameBox],
    severity: u8,
    frame_idx: usize,
    seed: u64,
) -> Vec<u8> {
    let mut out = raw.to_vec();
    let idx = (severity - 1) as usize;

    // 1. Targeted entity-occluding blackout patches on alternating frames (`frame_idx % 2 == 0`) to test
    //    object permanence & temporal recovery from clean context / preceding visible frames.
    if frame_idx.is_multiple_of(2) && !boxes.is_empty() {
        let target_count = (boxes.len() * severity as usize).div_ceil(5).clamp(1, boxes.len());
        let mut actor_indices: Vec<usize> =
            boxes.iter().enumerate().filter(|(_, b)| b.class_id == 0).map(|(i, _)| i).collect();
        let mut other_indices: Vec<usize> =
            boxes.iter().enumerate().filter(|(_, b)| b.class_id != 0).map(|(i, _)| i).collect();

        // Deterministic Fisher-Yates shuffle on non-actor indices so higher severities vary coverage cleanly.
        let mut rng = Rng::seed(mix(seed ^ OCCLUSION_TARGET_STREAM, frame_idx as u64));
        for i in (1..other_indices.len()).rev() {
            let j = rng.below((i + 1) as u64) as usize;
            other_indices.swap(i, j);
        }
        actor_indices.extend(other_indices);

        let (wf, hf) = (w as f32, h as f32);
        for &bi in actor_indices.iter().take(target_count) {
            let b = &boxes[bi];
            if !(b.cx.is_finite() && b.cy.is_finite() && b.w.is_finite() && b.h.is_finite()) {
                continue;
            }
            let x0 = (((b.cx - b.w * 0.5) * wf).floor() - 1.0).max(0.0) as usize;
            let y0 = (((b.cy - b.h * 0.5) * hf).floor() - 1.0).max(0.0) as usize;
            let x1 = (((b.cx + b.w * 0.5) * wf).ceil() + 1.0).clamp(0.0, wf) as usize;
            let y1 = (((b.cy + b.h * 0.5) * hf).ceil() + 1.0).clamp(0.0, hf) as usize;
            fill_black_rect(&mut out, w, h, x0, y0, x1, y1);
        }
    }

    // 2. Deterministic background blackout rectangles scaled by severity `1..=5` on every frame.
    let mut bg_rng = Rng::seed(mix(seed ^ OCCLUSION_BG_STREAM, frame_idx as u64));
    let frac = OCCLUSION_RECT_FRAC[idx];
    for _ in 0..severity {
        let sx = bg_rng.uniform(0.7, 1.3);
        let sy = bg_rng.uniform(0.7, 1.3);
        let rw = ((w as f32 * frac * sx).round() as usize).clamp(2.min(w), w);
        let rh = ((h as f32 * frac * sy).round() as usize).clamp(2.min(h), h);
        let x0 = bg_rng.below((w.saturating_sub(rw) + 1) as u64) as usize;
        let y0 = bg_rng.below((h.saturating_sub(rh) + 1) as u64) as usize;
        fill_black_rect(&mut out, w, h, x0, y0, x0 + rw, y0 + rh);
    }

    out
}

fn fill_black_rect(data: &mut [u8], w: usize, h: usize, x0: usize, y0: usize, x1: usize, y1: usize) {
    let x0 = x0.min(w);
    let x1 = x1.min(w);
    let y0 = y0.min(h);
    let y1 = y1.min(h);
    if x0 >= x1 || y0 >= y1 {
        return;
    }
    for y in y0..y1 {
        data[(y * w + x0) * 3..(y * w + x1) * 3].fill(0);
    }
}

fn apply_noise(raw: &[u8], w: usize, sigma: f32, seed: u64) -> Vec<u8> {
    let stride = w * 3;
    let mut out = vec![0u8; raw.len()];
    for_rows(&mut out, stride, |y, dst| {
        let src = &raw[y * stride..(y + 1) * stride];
        let mut rng = row_rng(seed, y);
        for (o, &v) in dst.iter_mut().zip(src) {
            *o = (v as f32 + sigma * gauss(&mut rng) + 0.5).clamp(0.0, 255.0) as u8;
        }
    });
    out
}

fn apply_low_light(raw: &[u8], w: usize, gain: f32, noise: f32, seed: u64) -> Vec<u8> {
    let t = srgb();
    let s_lut: [f32; 256] = std::array::from_fn(|v| t.lin(v as u8) * gain);
    let sigma_lut: [f32; 256] = std::array::from_fn(|v| noise * (s_lut[v] + 0.004).sqrt());
    let stride = w * 3;
    let mut out = vec![0u8; raw.len()];
    for_rows(&mut out, stride, |y, dst| {
        let src = &raw[y * stride..(y + 1) * stride];
        let mut rng = row_rng(seed, y);
        for (o, &v) in dst.iter_mut().zip(src) {
            let idx = v as usize;
            *o = t.enc(s_lut[idx] + sigma_lut[idx] * gauss(&mut rng));
        }
    });
    out
}

fn apply_motion_blur(raw: &[u8], w: usize, h: usize, severity: u8, idx: usize) -> Vec<u8> {
    let scaled = ((w as f32 * MOTION_BLUR_FRAC[idx]).round() as usize).max(severity as usize);
    let radius = scaled.min(w.saturating_sub(1).max(1));
    let len = 2 * radius + 1;
    let inv = 1.0f64 / len as f64;
    let kx = vec![inv as f32; len];
    convolve_separable_u8(raw, w, h, &kx, &[1.0])
}
