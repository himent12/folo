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
use crate::conditions::{LOW_LIGHT_GAIN, LOW_LIGHT_NOISE, SENSOR_NOISE_SIGMA, low_light, sensor_noise};
use crate::pixels::{convolve_separable_u8, mix};

/// Canonical default stress condition names (`SUPPORTED_STRESS_CONDITIONS`, unchanged for golden parity).
pub const SUPPORTED_STRESS_CONDITIONS: [&str; 4] = ["occlusion", "noise", "low_light", "motion_blur"];

/// All accepted stress condition names, including opt-in `"sustained_occlusion"`.
pub const ALL_STRESS_CONDITIONS: [&str; 5] =
    ["occlusion", "sustained_occlusion", "noise", "low_light", "motion_blur"];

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
    /// Multi-frame sustained occlusion bursts (3 consecutive occluded frames, 2 visible frames).
    SustainedOcclusion,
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
            "sustained_occlusion" | "sustained-occlusion" => Ok(Self::SustainedOcclusion),
            "noise" => Ok(Self::Noise),
            "low_light" => Ok(Self::LowLight),
            "motion_blur" => Ok(Self::MotionBlur),
            _ => Err(OmniBenchError::Config(format!(
                "unknown omni stress condition {name:?}; supported: {}",
                ALL_STRESS_CONDITIONS.join(", ")
            ))),
        }
    }

    /// Canonical wire string for this stress condition.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Occlusion => "occlusion",
            Self::SustainedOcclusion => "sustained_occlusion",
            Self::Noise => "noise",
            Self::LowLight => "low_light",
            Self::MotionBlur => "motion_blur",
        }
    }

    /// Stable domain tag for deterministic seed mixing.
    pub(crate) const fn domain_tag(self) -> u64 {
        match self {
            Self::Occlusion => 0x0CC1_0001,
            Self::SustainedOcclusion => 0x0CC1_0005,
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
        OmniStressCondition::Occlusion => apply_occlusion(
            &frame.data,
            (w, h),
            boxes,
            severity,
            frame_idx,
            seed,
            frame_idx.is_multiple_of(2),
            None,
        ),
        OmniStressCondition::SustainedOcclusion => {
            // 5-frame cycle: frame 0 visible, frames 1..=3 occluded (3-frame burst), frame 4 visible.
            // Target selection rotates deterministically by burst index (`frame_idx / 5`) so the
            // exact same subset of entities remains occluded across all 3 frames of each burst.
            let phase = frame_idx % 5;
            let burst_occluded = (1..=3).contains(&phase);
            apply_occlusion(
                &frame.data,
                (w, h),
                boxes,
                severity,
                frame_idx,
                seed,
                burst_occluded,
                Some(frame_idx / 5),
            )
        }
        OmniStressCondition::Noise => sensor_noise(&frame.data, w, SENSOR_NOISE_SIGMA[idx], seed),
        OmniStressCondition::LowLight => {
            low_light(&frame.data, w, LOW_LIGHT_GAIN[idx], LOW_LIGHT_NOISE[idx], seed)
        }
        OmniStressCondition::MotionBlur => apply_motion_blur(&frame.data, w, h, severity, idx),
    };
    Ok(Image { width: frame.width, height: frame.height, data })
}

#[allow(clippy::too_many_arguments)]
fn apply_occlusion(
    raw: &[u8],
    (w, h): (usize, usize),
    boxes: &[FrameBox],
    severity: u8,
    frame_idx: usize,
    seed: u64,
    occlude_targets: bool,
    stable_burst_idx: Option<usize>,
) -> Vec<u8> {
    let mut out = raw.to_vec();
    let idx = (severity - 1) as usize;

    // 1. Targeted entity-occluding blackout patches on occluded frames to test object permanence
    //    and temporal recovery from clean context / preceding visible frames.
    if occlude_targets && !boxes.is_empty() {
        let target_count = (boxes.len() * severity as usize).div_ceil(5).clamp(1, boxes.len());
        let mut actor_indices: Vec<usize> =
            boxes.iter().enumerate().filter(|(_, b)| b.class_id == 0).map(|(i, _)| i).collect();
        let mut other_indices: Vec<usize> =
            boxes.iter().enumerate().filter(|(_, b)| b.class_id != 0).map(|(i, _)| i).collect();

        if let Some(burst_idx) = stable_burst_idx {
            // Burst-stable target selection: keep identical non-actor entities occluded across all
            // frames of a sustained-occlusion burst while rotating coverage across consecutive bursts.
            if !other_indices.is_empty() {
                let rot = burst_idx % other_indices.len();
                other_indices.rotate_left(rot);
            }
        } else {
            // Deterministic Fisher-Yates shuffle on non-actor indices so higher severities vary coverage cleanly.
            let mut rng = Rng::seed(mix(seed ^ OCCLUSION_TARGET_STREAM, frame_idx as u64));
            for i in (1..other_indices.len()).rev() {
                let j = rng.below((i + 1) as u64) as usize;
                other_indices.swap(i, j);
            }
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

    // 2. Deterministic background blackout rectangles scaled by severity `1..=5`.
    //    For legacy `Occlusion` (`stable_burst_idx == None`), apply on every frame keyed by
    //    `frame_idx` (preserving golden digests bit-identically). For `SustainedOcclusion`,
    //    keep visible cycle frames clean and hold background occluders fixed per burst.
    if stable_burst_idx.is_none() || occlude_targets {
        let bg_key = stable_burst_idx.unwrap_or(frame_idx) as u64;
        let mut bg_rng = Rng::seed(mix(seed ^ OCCLUSION_BG_STREAM, bg_key));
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

fn apply_motion_blur(raw: &[u8], w: usize, h: usize, severity: u8, idx: usize) -> Vec<u8> {
    let scaled = ((w as f32 * MOTION_BLUR_FRAC[idx]).round() as usize).max(severity as usize);
    let radius = scaled.min(w.saturating_sub(1).max(1));
    let len = 2 * radius + 1;
    let inv = 1.0f64 / len as f64;
    let kx = vec![inv as f32; len];
    convolve_separable_u8(raw, w, h, &kx, &[1.0])
}
