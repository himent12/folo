//! Reference contestants for the stochastic ambiguity multimodal benchmark ([`OracleMultimodalEntry`],
//! [`ModeAverageBaselineEntry`], and [`CopyLastMultimodalEntry`]).

use folo_data::world::FrameBox;
use folo_vision::Detection;

use super::{
    AmbiguousPrefixContext, MultimodalFutureBranch, MultimodalOmniEntry, MultimodalPrediction,
    NUM_SCENARIO_CLASSES,
};
use crate::omni::Result;
use crate::omni::entries::frame_boxes_to_detections;

/// Exact oracle reference contestant returning the scenario's true modes with exact calibrated
/// mode probabilities.
#[derive(Clone, Debug)]
pub struct OracleMultimodalEntry {
    name: String,
}

impl Default for OracleMultimodalEntry {
    fn default() -> Self {
        Self::new()
    }
}

impl OracleMultimodalEntry {
    /// Create an oracle contestant named `"oracle-multimodal"`.
    pub fn new() -> Self {
        Self::named("oracle-multimodal")
    }

    /// Create an oracle contestant with a custom display name.
    pub fn named(name: impl Into<String>) -> Self {
        Self { name: name.into() }
    }
}

impl MultimodalOmniEntry for OracleMultimodalEntry {
    fn name(&self) -> &str {
        &self.name
    }

    fn forecast_futures(
        &mut self,
        prefix: &AmbiguousPrefixContext,
        num_futures: usize,
        _sample_seed: u64,
    ) -> Result<MultimodalPrediction> {
        let probs = prefix.scenario.true_mode_probs();
        let active_modes: Vec<(usize, f64)> =
            probs.iter().copied().enumerate().filter(|&(_, p)| p > 0.0).collect();
        let mut counts = vec![0usize; active_modes.len()];
        if num_futures >= active_modes.len() {
            counts.fill(1);
            let rem = num_futures - active_modes.len();
            let mut remainders: Vec<(usize, f64)> = Vec::with_capacity(active_modes.len());
            let mut assigned = 0usize;
            for (idx, &(_, p)) in active_modes.iter().enumerate() {
                let exact = p * (rem as f64);
                let whole = exact.floor() as usize;
                counts[idx] += whole;
                assigned += whole;
                remainders.push((idx, exact - (whole as f64)));
            }
            remainders.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            for &(idx, _) in remainders.iter().take(rem - assigned) {
                counts[idx] += 1;
            }
        } else {
            let mut by_prob: Vec<(usize, f64)> =
                active_modes.iter().enumerate().map(|(i, &(_, p))| (i, p)).collect();
            by_prob.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            for &(idx, _) in by_prob.iter().take(num_futures) {
                counts[idx] += 1;
            }
        }

        let mut branches = Vec::with_capacity(num_futures);
        let mut weights = Vec::with_capacity(num_futures);
        let covered_prob: f64 = active_modes
            .iter()
            .zip(&counts)
            .filter(|&(_, &c)| c > 0)
            .map(|(&(_, p), _)| p)
            .sum::<f64>()
            .max(1e-12);

        for (&(mode_idx, p), &count) in active_modes.iter().zip(&counts) {
            if count == 0 {
                continue;
            }
            let gt_boxes =
                prefix.scenario.realize_mode_boxes_with(prefix.prefix_seed, mode_idx, prefix.horizon)?;
            let step_dets: Vec<Vec<Detection>> =
                gt_boxes.iter().map(|b| frame_boxes_to_detections(b, prefix.resolution)).collect();
            let branch_w = (p / covered_prob) / (count as f64);
            for _ in 0..count {
                branches
                    .push(MultimodalFutureBranch { step_detections: step_dets.clone(), step_frames: None });
                weights.push(branch_w);
            }
        }
        Ok(MultimodalPrediction { branches, weights: Some(weights) })
    }
}

/// Deterministic conditional-expectation baseline averaging box centroids across all modes
/// (simulating deterministic `t = 0, z0 = 0` mode collapse).
#[derive(Clone, Debug)]
pub struct ModeAverageBaselineEntry {
    name: String,
}

impl Default for ModeAverageBaselineEntry {
    fn default() -> Self {
        Self::new()
    }
}

impl ModeAverageBaselineEntry {
    /// Create a mode-averaging baseline named `"mode-average-baseline"`.
    pub fn new() -> Self {
        Self::named("mode-average-baseline")
    }

    /// Create a mode-averaging baseline with a custom display name.
    pub fn named(name: impl Into<String>) -> Self {
        Self { name: name.into() }
    }
}

impl MultimodalOmniEntry for ModeAverageBaselineEntry {
    fn name(&self) -> &str {
        &self.name
    }

    fn forecast_futures(
        &mut self,
        prefix: &AmbiguousPrefixContext,
        num_futures: usize,
        _sample_seed: u64,
    ) -> Result<MultimodalPrediction> {
        let probs = prefix.scenario.true_mode_probs();
        let modes: Vec<Vec<Vec<FrameBox>>> = (0..probs.len())
            .map(|m| prefix.scenario.realize_mode_boxes_with(prefix.prefix_seed, m, prefix.horizon))
            .collect::<Result<Vec<_>>>()?;

        let mut avg_steps = Vec::with_capacity(prefix.horizon);
        for h in 0..prefix.horizon {
            let mut step_boxes = Vec::new();
            for cls in 0..(NUM_SCENARIO_CLASSES as u32) {
                let (mut w_sum, mut cx, mut cy, mut bw, mut bh) = (0.0f64, 0.0, 0.0, 0.0, 0.0);
                for (mode_boxes, &p) in modes.iter().zip(&probs) {
                    if p <= 0.0 {
                        continue;
                    }
                    if let Some(b) = mode_boxes[h].iter().find(|b| b.class_id == cls) {
                        w_sum += p;
                        cx += p * (b.cx as f64);
                        cy += p * (b.cy as f64);
                        bw += p * (b.w as f64);
                        bh += p * (b.h as f64);
                    }
                }
                if w_sum > 0.0 {
                    step_boxes.push(FrameBox {
                        class_id: cls,
                        cx: (cx / w_sum) as f32,
                        cy: (cy / w_sum) as f32,
                        w: (bw / w_sum) as f32,
                        h: (bh / w_sum) as f32,
                    });
                }
            }
            avg_steps.push(frame_boxes_to_detections(&step_boxes, prefix.resolution));
        }

        let branches = (0..num_futures)
            .map(|_| MultimodalFutureBranch { step_detections: avg_steps.clone(), step_frames: None })
            .collect();
        Ok(MultimodalPrediction { branches, weights: None })
    }
}

/// Naive persistence baseline repeating the final observed prefix boxes across all horizons and branches.
#[derive(Clone, Debug)]
pub struct CopyLastMultimodalEntry {
    name: String,
}

impl Default for CopyLastMultimodalEntry {
    fn default() -> Self {
        Self::new()
    }
}

impl CopyLastMultimodalEntry {
    /// Create a copy-last baseline named `"copy-last-multimodal"`.
    pub fn new() -> Self {
        Self::named("copy-last-multimodal")
    }

    /// Create a copy-last baseline with a custom display name.
    pub fn named(name: impl Into<String>) -> Self {
        Self { name: name.into() }
    }
}

impl MultimodalOmniEntry for CopyLastMultimodalEntry {
    fn name(&self) -> &str {
        &self.name
    }

    fn forecast_futures(
        &mut self,
        prefix: &AmbiguousPrefixContext,
        num_futures: usize,
        _sample_seed: u64,
    ) -> Result<MultimodalPrediction> {
        let last_boxes = prefix.context_boxes.last().map(Vec::as_slice).unwrap_or(&[]);
        let last_dets = frame_boxes_to_detections(last_boxes, prefix.resolution);
        let step_detections = vec![last_dets; prefix.horizon];
        let branches = (0..num_futures)
            .map(|_| MultimodalFutureBranch { step_detections: step_detections.clone(), step_frames: None })
            .collect();
        Ok(MultimodalPrediction { branches, weights: None })
    }
}
