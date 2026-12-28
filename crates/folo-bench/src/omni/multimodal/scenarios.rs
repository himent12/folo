//! Deterministic zero-`libm` stochastic ambiguity scenarios, shared prefixes, box kinematics,
//! and scene rendering for [`super`].

use folo_data::world::{Action, FrameBox};
use folo_data::{Image, Rng};
use serde::{Deserialize, Serialize};

use super::{DEFAULT_CONTEXT_LEN, DEFAULT_HORIZON, DEFAULT_RES};
use crate::omni::{OmniBenchError, Result};
use crate::pixels::fill_rect_rgb;
use crate::world::config::{validate_resolution, validate_unit_prob};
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

crate::bench_structs! {
    /// Shared observed prefix context emitted by [`AmbiguousScenario::prefix_context`].
    @plain AmbiguousPrefixContext {
        pub scenario: AmbiguousScenario => "Scenario generating this prefix.", pub resolution: [u32; 2] => "Frame resolution `[width, height]`.",
        pub context_len: usize => "Number of observed prefix frames.", pub horizon: usize => "Number of future steps to forecast.",
        pub prefix_seed: u64 => "Deterministic seed identifying this prefix instance.", pub context_frames: Vec<Image> => "Chronological observed prefix RGB frames (`len == context_len`).",
        pub context_boxes: Vec<Vec<FrameBox>> => "Exact normalized ground-truth boxes per prefix frame (`len == context_len`).", pub actions: Vec<Action> => "Neutral action sequence across the forecast horizon (`len == horizon`).",
    }
    /// One stochastic ground-truth future realization sampled after an ambiguous prefix.
    @plain GroundTruthFuture {
        pub mode_index: usize => "Realized mode index in `0..scenario.true_mode_probs().len()`.",
        pub frames: Vec<Image> => "Future RGB frames for steps `1..=horizon`.", pub boxes: Vec<Vec<FrameBox>> => "Exact normalized ground-truth boxes for steps `1..=horizon`.",
    }
}

#[inline]
fn rng_unit_f64(rng: &mut Rng) -> f64 {
    ((rng.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

impl AmbiguousScenario {
    fn meta(&self) -> (&'static str, u64, &'static str, f64) {
        match *self {
            Self::IntersectionFork { p_left } => {
                ("intersection_fork", 0xA1B2_0001, "IntersectionFork::p_left", p_left)
            }
            Self::OccludedEmergence { p_left } => {
                ("occluded_emergence", 0xA1B2_0002, "OccludedEmergence::p_left", p_left)
            }
            Self::StochasticOpponent { turn_prob } => {
                ("stochastic_opponent", 0xA1B2_0003, "StochasticOpponent::turn_prob", turn_prob)
            }
        }
    }
    /// Validate scenario probabilities.
    pub fn validate(&self) -> Result<()> {
        let (_, _, field, p) = self.meta();
        validate_unit_prob(field, p).map_err(OmniBenchError::Config)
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
    pub(crate) fn domain_tag(&self) -> u64 {
        self.meta().1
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

    fn validate_geometry(&self, resolution: [u32; 2], context_len: usize, horizon: usize) -> Result<()> {
        self.validate()?;
        validate_resolution(resolution).map_err(OmniBenchError::Config)?;
        crate::ensure!(
            context_len > 0 && horizon > 0,
            OmniBenchError::Config("context_len and horizon must be >= 1".into())
        );
        Ok(())
    }

    /// Generate the shared ambiguous prefix with explicit `resolution`, `context_len`, and `horizon`.
    pub fn prefix_context_with(
        &self,
        prefix_seed: u64,
        resolution: [u32; 2],
        context_len: usize,
        horizon: usize,
    ) -> Result<AmbiguousPrefixContext> {
        self.validate_geometry(resolution, context_len, horizon)?;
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
        self.validate_geometry(resolution, context_len, horizon)?;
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
        crate::ensure!(horizon > 0, OmniBenchError::Config("horizon must be >= 1".into()));
        let n_modes = self.true_mode_probs().len();
        crate::ensure!(
            mode_index < n_modes,
            OmniBenchError::Config(format!(
                "mode_index {mode_index} out of range 0..{n_modes} for {}",
                self.name()
            )),
        );
        let jitter = prefix_jitter(*self, prefix_seed);
        Ok((1..=horizon)
            .map(|h| future_mode_boxes(*self, jitter, mode_index, h as f64 / horizon as f64))
            .collect())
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

fn prefix_boxes(scenario: AmbiguousScenario, [jx, jy]: [f64; 2], frac: f64) -> Vec<FrameBox> {
    match scenario {
        AmbiguousScenario::IntersectionFork { .. } => {
            vec![make_box(0, 0.50 + jx, 0.84 - 0.32 * frac + jy * 0.5, 0.12, 0.12)]
        }
        AmbiguousScenario::OccludedEmergence { .. } => vec![make_box(1, 0.50 + jx * 0.5, 0.84, 0.12, 0.10)],
        AmbiguousScenario::StochasticOpponent { .. } => vec![
            make_box(0, 0.50 + jx, 0.16 + 0.20 * frac + jy * 0.5, 0.12, 0.12),
            make_box(1, 0.50, 0.88, 0.12, 0.08),
        ],
    }
}

fn future_mode_boxes(
    scenario: AmbiguousScenario,
    [jx, jy]: [f64; 2],
    mode_index: usize,
    frac: f64,
) -> Vec<FrameBox> {
    let dir = if mode_index == 0 { -1.0 } else { 1.0 };
    match scenario {
        AmbiguousScenario::IntersectionFork { .. } => {
            vec![make_box(0, 0.50 + jx + dir * 0.34 * frac, 0.52 + jy * 0.5 - 0.06 * frac, 0.12, 0.12)]
        }
        AmbiguousScenario::OccludedEmergence { .. } => vec![
            make_box(0, 0.50 + dir * (0.14 + 0.24 * frac), 0.48 + jy, 0.12, 0.12),
            make_box(1, 0.50 + jx * 0.5, 0.84, 0.12, 0.10),
        ],
        AmbiguousScenario::StochasticOpponent { .. } => {
            let (x0, y0) = (0.50 + jx, 0.36 + jy * 0.5);
            let (cx, cy) = match mode_index {
                0 => (x0, y0 + 0.40 * frac),
                1 => (x0 - 0.34 * frac, y0 + 0.18 * frac),
                _ => (x0 + 0.34 * frac, y0 + 0.18 * frac),
            };
            vec![make_box(0, cx, cy, 0.12, 0.12), make_box(1, 0.50, 0.88, 0.12, 0.08)]
        }
    }
}

fn fill_norm(img: &mut Image, [x0, y0, x1, y1]: [f64; 4], min_1px: bool, rgb: [u8; 3]) {
    let (wf, hf) = (img.width as f64, img.height as f64);
    let (ax, ay) = ((x0 * wf) as i32, (y0 * hf) as i32);
    let (mut bx, mut by) = ((x1 * wf) as i32, (y1 * hf) as i32);
    if min_1px {
        bx = bx.max(ax + 1);
        by = by.max(ay + 1);
    }
    let (w, h) = (img.width as usize, img.height as usize);
    let clamp = |v: i32, max: usize| v.clamp(0, max as i32) as usize;
    fill_rect_rgb(&mut img.data, w, h, clamp(ax, w), clamp(ay, h), clamp(bx, w), clamp(by, h), rgb);
}

fn render_scene(scenario: AmbiguousScenario, resolution: [u32; 2], boxes: &[FrameBox]) -> Image {
    let mut img = Image::new(resolution[0], resolution[1], [18, 22, 30]);
    match scenario {
        AmbiguousScenario::IntersectionFork { .. } => {
            fill_norm(&mut img, [0.42, 0.40, 0.58, 1.0], false, [38, 44, 56]);
            fill_norm(&mut img, [0.0, 0.38, 1.0, 0.56], false, [38, 44, 56]);
        }
        AmbiguousScenario::OccludedEmergence { .. } => {
            fill_norm(&mut img, [0.40, 0.28, 0.60, 0.72], false, [88, 96, 112]);
        }
        AmbiguousScenario::StochasticOpponent { .. } => {
            fill_norm(&mut img, [0.0, 0.48, 1.0, 0.50], false, [34, 40, 52]);
        }
    }
    for b in boxes {
        let color = if b.class_id == 0 { [235, 92, 62] } else { [64, 188, 228] };
        fill_norm(
            &mut img,
            [
                (b.cx - 0.5 * b.w) as f64,
                (b.cy - 0.5 * b.h) as f64,
                (b.cx + 0.5 * b.w) as f64,
                (b.cy + 0.5 * b.h) as f64,
            ],
            true,
            color,
        );
    }
    img
}
