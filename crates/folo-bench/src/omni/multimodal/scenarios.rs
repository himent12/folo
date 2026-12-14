//! Deterministic zero-`libm` stochastic ambiguity scenarios, shared prefixes, box kinematics,
//! and scene rendering for [`super`].

use folo_data::world::{Action, FrameBox};
use folo_data::{Image, Rng};
use serde::{Deserialize, Serialize};

use super::{DEFAULT_CONTEXT_LEN, DEFAULT_HORIZON, DEFAULT_RES};
use crate::omni::{OmniBenchError, Result};
use crate::world::config::validate_resolution;
use crate::world::report::clean_f64;

/// Deterministic stochastic ambiguity scenarios whose prefixes are strictly identical across all
/// modes and whose future realizations branch probabilistically after the prefix.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum AmbiguousScenario {
    /// Class-0 actor approaches a T-junction and turns left (`p_left`) or right (`1 - p_left`).
    IntersectionFork {
        /// Probability of taking the left branch in `[0.0, 1.0]`.
        p_left: f64,
    },
    /// Class-0 target emerges from behind a central occluder either left (`p_left`) or right
    /// (`1 - p_left`), with a static class-1 observer landmark below.
    OccludedEmergence {
        /// Probability of emerging to the left of the occluder in `[0.0, 1.0]`.
        p_left: f64,
    },
    /// Class-0 approaching opponent continues straight (`1 - turn_prob`) or swerves left
    /// (`0.5 * turn_prob`) or right (`0.5 * turn_prob`).
    StochasticOpponent {
        /// Total probability of performing a lateral turn in `[0.0, 1.0]`.
        turn_prob: f64,
    },
}

/// Shared observed prefix context emitted by [`AmbiguousScenario::prefix_context`].
#[derive(Clone, Debug, PartialEq)]
pub struct AmbiguousPrefixContext {
    /// Scenario generating this prefix.
    pub scenario: AmbiguousScenario,
    /// Frame resolution `[width, height]`.
    pub resolution: [u32; 2],
    /// Number of observed prefix frames.
    pub context_len: usize,
    /// Number of future steps to forecast.
    pub horizon: usize,
    /// Deterministic seed identifying this prefix instance.
    pub prefix_seed: u64,
    /// Chronological observed prefix RGB frames (`len == context_len`).
    pub context_frames: Vec<Image>,
    /// Exact normalized ground-truth boxes per prefix frame (`len == context_len`).
    pub context_boxes: Vec<Vec<FrameBox>>,
    /// Neutral action sequence across the forecast horizon (`len == horizon`).
    pub actions: Vec<Action>,
}

/// One stochastic ground-truth future realization sampled after an ambiguous prefix.
#[derive(Clone, Debug, PartialEq)]
pub struct GroundTruthFuture {
    /// Realized mode index in `0..scenario.true_mode_probs().len()`.
    pub mode_index: usize,
    /// Future RGB frames for steps `1..=horizon`.
    pub frames: Vec<Image>,
    /// Exact normalized ground-truth boxes for steps `1..=horizon`.
    pub boxes: Vec<Vec<FrameBox>>,
}

#[inline]
fn rng_unit_f64(rng: &mut Rng) -> f64 {
    ((rng.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

#[inline]
fn validate_prob(name: &str, p: f64) -> Result<()> {
    if !p.is_finite() || !(0.0..=1.0).contains(&p) {
        return Err(OmniBenchError::Config(format!("{name} must be finite and in [0.0, 1.0], got {p}")));
    }
    Ok(())
}

impl AmbiguousScenario {
    /// Validate scenario probabilities.
    pub fn validate(&self) -> Result<()> {
        match *self {
            Self::IntersectionFork { p_left } => validate_prob("IntersectionFork::p_left", p_left),
            Self::OccludedEmergence { p_left } => validate_prob("OccludedEmergence::p_left", p_left),
            Self::StochasticOpponent { turn_prob } => {
                validate_prob("StochasticOpponent::turn_prob", turn_prob)
            }
        }
    }

    /// Canonical snake_case scenario identifier.
    pub const fn name(&self) -> &'static str {
        match self {
            Self::IntersectionFork { .. } => "intersection_fork",
            Self::OccludedEmergence { .. } => "occluded_emergence",
            Self::StochasticOpponent { .. } => "stochastic_opponent",
        }
    }

    /// Stable 64-bit domain tag for deterministic seed mixing.
    pub(crate) const fn domain_tag(&self) -> u64 {
        match self {
            Self::IntersectionFork { .. } => 0xA1B2_0001,
            Self::OccludedEmergence { .. } => 0xA1B2_0002,
            Self::StochasticOpponent { .. } => 0xA1B2_0003,
        }
    }

    /// Exact ground-truth discrete mode probabilities summing to `1.0`.
    pub fn true_mode_probs(&self) -> Vec<f64> {
        match *self {
            Self::IntersectionFork { p_left } | Self::OccludedEmergence { p_left } => {
                vec![clean_f64(p_left), clean_f64(1.0 - p_left)]
            }
            Self::StochasticOpponent { turn_prob } => {
                vec![clean_f64(1.0 - turn_prob), clean_f64(0.5 * turn_prob), clean_f64(0.5 * turn_prob)]
            }
        }
    }

    /// Generate the shared ambiguous prefix with default resolution `[64, 64]`, `context_len = 4`,
    /// and `horizon = 6`.
    pub fn prefix_context(&self, seed: u64) -> Result<AmbiguousPrefixContext> {
        self.prefix_context_with(seed, DEFAULT_RES, DEFAULT_CONTEXT_LEN, DEFAULT_HORIZON)
    }

    /// Generate the shared ambiguous prefix with explicit `resolution`, `context_len`, and `horizon`.
    pub fn prefix_context_with(
        &self,
        prefix_seed: u64,
        resolution: [u32; 2],
        context_len: usize,
        horizon: usize,
    ) -> Result<AmbiguousPrefixContext> {
        self.validate()?;
        validate_resolution(resolution).map_err(OmniBenchError::Config)?;
        if context_len == 0 || horizon == 0 {
            return Err(OmniBenchError::Config("context_len and horizon must be >= 1".into()));
        }
        let jitter = prefix_jitter(*self, prefix_seed);
        let mut context_frames = Vec::with_capacity(context_len);
        let mut context_boxes = Vec::with_capacity(context_len);
        for step in 0..context_len {
            let frac = if context_len <= 1 { 1.0 } else { (step as f64) / ((context_len - 1) as f64) };
            let boxes = prefix_boxes(*self, jitter, frac);
            let frame = render_scene(*self, resolution, &boxes);
            context_frames.push(frame);
            context_boxes.push(boxes);
        }
        Ok(AmbiguousPrefixContext {
            scenario: *self,
            resolution,
            context_len,
            horizon,
            prefix_seed,
            context_frames,
            context_boxes,
            actions: vec![Action::Discrete(0); horizon],
        })
    }

    /// Sample a stochastic ground-truth future realization using default `[64, 64]`, `context_len = 4`,
    /// `horizon = 6`.
    pub fn sample_ground_truth_future(
        &self,
        prefix_seed: u64,
        realization_seed: u64,
    ) -> Result<GroundTruthFuture> {
        self.sample_ground_truth_future_with(
            prefix_seed,
            realization_seed,
            DEFAULT_RES,
            DEFAULT_CONTEXT_LEN,
            DEFAULT_HORIZON,
        )
    }

    /// Sample a stochastic ground-truth future realization with explicit geometry and horizon.
    pub fn sample_ground_truth_future_with(
        &self,
        prefix_seed: u64,
        realization_seed: u64,
        resolution: [u32; 2],
        context_len: usize,
        horizon: usize,
    ) -> Result<GroundTruthFuture> {
        self.validate()?;
        validate_resolution(resolution).map_err(OmniBenchError::Config)?;
        if context_len == 0 || horizon == 0 {
            return Err(OmniBenchError::Config("context_len and horizon must be >= 1".into()));
        }
        let mode_index = self.sample_mode_index(prefix_seed, realization_seed);
        self.realize_mode_with(prefix_seed, mode_index, resolution, horizon)
    }

    /// Deterministically generate the exact future frames and boxes for a specific `mode_index`.
    pub fn realize_mode_with(
        &self,
        prefix_seed: u64,
        mode_index: usize,
        resolution: [u32; 2],
        horizon: usize,
    ) -> Result<GroundTruthFuture> {
        self.validate()?;
        validate_resolution(resolution).map_err(OmniBenchError::Config)?;
        let boxes = self.realize_mode_boxes_with(prefix_seed, mode_index, horizon)?;
        let frames = boxes.iter().map(|step_boxes| render_scene(*self, resolution, step_boxes)).collect();
        Ok(GroundTruthFuture { mode_index, frames, boxes })
    }

    /// Deterministically sample only the realized mode index for `(prefix_seed, realization_seed)`.
    pub(crate) fn sample_mode_index(&self, prefix_seed: u64, realization_seed: u64) -> usize {
        let probs = self.true_mode_probs();
        let mut rng = Rng::derive(&[prefix_seed, realization_seed, self.domain_tag(), 0x5245_414C]);
        let u = rng_unit_f64(&mut rng);
        let mut acc = 0.0f64;
        let mut mode_index = probs.len() - 1;
        for (idx, &p) in probs.iter().enumerate() {
            acc += p;
            if u < acc && p > 0.0 {
                mode_index = idx;
                break;
            }
        }
        if probs[mode_index] <= 0.0
            && let Some(active) = probs.iter().rposition(|&p| p > 0.0)
        {
            mode_index = active;
        }
        mode_index
    }

    /// Generate box-only future trajectories for `mode_index` without allocating RGB frames.
    pub(crate) fn realize_mode_boxes_with(
        &self,
        prefix_seed: u64,
        mode_index: usize,
        horizon: usize,
    ) -> Result<Vec<Vec<FrameBox>>> {
        self.validate()?;
        if horizon == 0 {
            return Err(OmniBenchError::Config("horizon must be >= 1".into()));
        }
        let n_modes = self.true_mode_probs().len();
        if mode_index >= n_modes {
            return Err(OmniBenchError::Config(format!(
                "mode_index {mode_index} out of range 0..{n_modes} for {}",
                self.name()
            )));
        }
        let jitter = prefix_jitter(*self, prefix_seed);
        let mut boxes = Vec::with_capacity(horizon);
        for h in 1..=horizon {
            let frac = (h as f64) / (horizon as f64);
            boxes.push(future_mode_boxes(*self, jitter, mode_index, frac));
        }
        Ok(boxes)
    }

    /// Sample a box-only ground-truth realization without allocating RGB frames (used by scoring).
    pub(crate) fn sample_ground_truth_boxes_with(
        &self,
        prefix_seed: u64,
        realization_seed: u64,
        horizon: usize,
    ) -> Result<Vec<Vec<FrameBox>>> {
        let mode_index = self.sample_mode_index(prefix_seed, realization_seed);
        self.realize_mode_boxes_with(prefix_seed, mode_index, horizon)
    }
}

fn prefix_jitter(scenario: AmbiguousScenario, prefix_seed: u64) -> [f64; 2] {
    let mut rng = Rng::derive(&[prefix_seed, scenario.domain_tag(), 0x4A49_5454]);
    let jx = (rng_unit_f64(&mut rng) - 0.5) * 0.06;
    let jy = (rng_unit_f64(&mut rng) - 0.5) * 0.06;
    [jx, jy]
}

fn make_box(class_id: u32, cx: f64, cy: f64, w: f64, h: f64) -> FrameBox {
    FrameBox {
        class_id,
        cx: cx.clamp(0.06, 0.94) as f32,
        cy: cy.clamp(0.06, 0.94) as f32,
        w: w as f32,
        h: h as f32,
    }
}

fn prefix_boxes(scenario: AmbiguousScenario, jitter: [f64; 2], frac: f64) -> Vec<FrameBox> {
    let [jx, jy] = jitter;
    match scenario {
        AmbiguousScenario::IntersectionFork { .. } => {
            let cx = 0.50 + jx;
            let cy = 0.84 - 0.32 * frac + jy * 0.5;
            vec![make_box(0, cx, cy, 0.12, 0.12)]
        }
        AmbiguousScenario::OccludedEmergence { .. } => {
            vec![make_box(1, 0.50 + jx * 0.5, 0.84, 0.12, 0.10)]
        }
        AmbiguousScenario::StochasticOpponent { .. } => {
            let cx = 0.50 + jx;
            let cy = 0.16 + 0.20 * frac + jy * 0.5;
            vec![make_box(0, cx, cy, 0.12, 0.12), make_box(1, 0.50, 0.88, 0.12, 0.08)]
        }
    }
}

fn future_mode_boxes(
    scenario: AmbiguousScenario,
    jitter: [f64; 2],
    mode_index: usize,
    frac: f64,
) -> Vec<FrameBox> {
    let [jx, jy] = jitter;
    match scenario {
        AmbiguousScenario::IntersectionFork { .. } => {
            let x0 = 0.50 + jx;
            let y0 = 0.52 + jy * 0.5;
            let dir = if mode_index == 0 { -1.0 } else { 1.0 };
            let cx = x0 + dir * 0.34 * frac;
            let cy = y0 - 0.06 * frac;
            vec![make_box(0, cx, cy, 0.12, 0.12)]
        }
        AmbiguousScenario::OccludedEmergence { .. } => {
            let dir = if mode_index == 0 { -1.0 } else { 1.0 };
            let cx = 0.50 + dir * (0.14 + 0.24 * frac);
            let cy = 0.48 + jy;
            vec![make_box(0, cx, cy, 0.12, 0.12), make_box(1, 0.50 + jx * 0.5, 0.84, 0.12, 0.10)]
        }
        AmbiguousScenario::StochasticOpponent { .. } => {
            let x0 = 0.50 + jx;
            let y0 = 0.36 + jy * 0.5;
            let (cx, cy) = match mode_index {
                0 => (x0, y0 + 0.40 * frac),
                1 => (x0 - 0.34 * frac, y0 + 0.18 * frac),
                _ => (x0 + 0.34 * frac, y0 + 0.18 * frac),
            };
            vec![make_box(0, cx, cy, 0.12, 0.12), make_box(1, 0.50, 0.88, 0.12, 0.08)]
        }
    }
}

fn fill_rect(img: &mut Image, x0: i32, y0: i32, x1: i32, y1: i32, rgb: [u8; 3]) {
    let w = img.width as i32;
    let h = img.height as i32;
    let rx0 = x0.clamp(0, w);
    let ry0 = y0.clamp(0, h);
    let rx1 = x1.clamp(0, w);
    let ry1 = y1.clamp(0, h);
    for y in ry0..ry1 {
        for x in rx0..rx1 {
            let idx = ((y as usize) * (img.width as usize) + (x as usize)) * 3;
            img.data[idx..idx + 3].copy_from_slice(&rgb);
        }
    }
}

fn render_scene(scenario: AmbiguousScenario, resolution: [u32; 2], boxes: &[FrameBox]) -> Image {
    let [w, h] = resolution;
    let mut img = Image { width: w, height: h, data: vec![0u8; (w as usize) * (h as usize) * 3] };
    for px in img.data.as_chunks_mut::<3>().0 {
        *px = [18, 22, 30];
    }
    let wf = w as f64;
    let hf = h as f64;
    match scenario {
        AmbiguousScenario::IntersectionFork { .. } => {
            fill_rect(
                &mut img,
                (0.42 * wf) as i32,
                (0.40 * hf) as i32,
                (0.58 * wf) as i32,
                h as i32,
                [38, 44, 56],
            );
            fill_rect(&mut img, 0, (0.38 * hf) as i32, w as i32, (0.56 * hf) as i32, [38, 44, 56]);
        }
        AmbiguousScenario::OccludedEmergence { .. } => {
            fill_rect(
                &mut img,
                (0.40 * wf) as i32,
                (0.28 * hf) as i32,
                (0.60 * wf) as i32,
                (0.72 * hf) as i32,
                [88, 96, 112],
            );
        }
        AmbiguousScenario::StochasticOpponent { .. } => {
            fill_rect(&mut img, 0, (0.48 * hf) as i32, w as i32, (0.50 * hf) as i32, [34, 40, 52]);
        }
    }
    for b in boxes {
        let color = if b.class_id == 0 { [235, 92, 62] } else { [64, 188, 228] };
        let x0 = ((b.cx - 0.5 * b.w) as f64 * wf) as i32;
        let y0 = ((b.cy - 0.5 * b.h) as f64 * hf) as i32;
        let x1 = ((b.cx + 0.5 * b.w) as f64 * wf) as i32;
        let y1 = ((b.cy + 0.5 * b.h) as f64 * hf) as i32;
        fill_rect(&mut img, x0, y0, x1.max(x0 + 1), y1.max(y0 + 1), color);
    }
    img
}
