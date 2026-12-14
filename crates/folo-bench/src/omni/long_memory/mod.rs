//! Deterministic 1–30 second long-horizon occlusion memory benchmark (`folo-bench::omni::long_memory`).
//!
//! Answers Real-World Question 2 (*"Can it remember an object after 5–30 seconds of invisibility?"*)
//! with deterministic, zero-`libm`, 128-bit fingerprinted retention curves across multi-second
//! occlusion horizons (`1s / 5s / 10s / 30s` at 30 FPS by default: `[30, 150, 300, 900]` frames).
//!
//! ## Anti-shortcut guarantees
//! 1. **Static, target-independent occluder pixels**: every occlusion window uses either a fixed
//!    vertical curtain (`[W/4, 3W/4) x [0, H)`) or a full-frame camera blackout (`[0, W) x [0, H)`).
//!    During all `D` occluded frames, the rendered image is bit-for-bit identical regardless of
//!    hidden target coordinates.
//! 2. **Shared-class multi-instance objects + reappearance distractor**: all tracked instances share
//!    `class_id = 0` and identical sprite RGB color, and a newly appearing same-class distractor
//!    shifts spatial rank orderings on reappearance so stateless `class_id` or rank-order assigners
//!    cannot recover pre-occlusion identity.
//! 3. **Identity-locked occlusion recall + hidden mAP@0.50 + prediction budget**: occluded recall
//!    requires retaining each target's exact pre-occlusion native `track_id`, predictions are capped
//!    at [`MAX_LONG_MEMORY_PREDS_PER_FRAME`] (100, COCO-standard), zero-score boxes are rejected,
//!    and hidden false positives are scored via [`LongMemoryHorizonScore::in_occlusion_map50`].
//!
//! Pure in-memory library: zero file IO, zero `unsafe`, zero platform `libm` calls, bit-identical
//! deterministic metrics and 128-bit FNV-1a fingerprints across OS, build profiles, and rayon
//! thread counts.

mod baselines;
mod scene;

use std::collections::{HashMap, HashSet};

use folo_data::Image;
use folo_vision::{Detection, Evaluator, TrackedDetection, Truth, Xyxy};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::{OmniBenchError, Result};
use crate::world::config::{MAX_BENCH_FRAME_BYTES, validate_resolution};
use crate::world::report::{Digest128, clean_f64};

pub use baselines::{
    OmniEntryLongMemoryAdapter, PersistentSlotOracleBaseline, ShortBufferMemoryBaseline,
    StatelessMemoryBaseline,
};
pub use scene::{
    LongMemoryEpisode, LongMemoryFrame, LongMemoryTarget, MAX_LONG_MEMORY_OBJECTS,
    generate_long_memory_episode,
};

use scene::{build_episode, sprite_side};

/// Engine version for the long-horizon occlusion memory benchmark (included in every fingerprint).
pub const LONG_MEMORY_BENCH_VERSION: u32 = 1;

/// Default occlusion horizons in frames (`1s, 5s, 10s, 30s` at 30 FPS).
pub const DEFAULT_LONG_MEMORY_DURATIONS: [u32; 4] = [30, 150, 300, 900];

/// Maximum tracked predictions retained per frame (matching COCO's 100 detections/image cap).
pub const MAX_LONG_MEMORY_PREDS_PER_FRAME: usize = 100;

/// Maximum target-frame history entries (`episodes * duration_frames * num_objects`) per horizon.
const MAX_LONG_MEMORY_TARGET_HISTORY: u64 = 16_000_000;

const IOU_MATCH_THRESHOLD: f64 = 0.50;
const NUM_SHARED_CLASSES: usize = 1;

/// Object motion dynamics regime evaluated by [`evaluate_long_memory`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LongMemoryRegime {
    /// Objects remain stationary inside the fixed occluder footprint: visible during warmup,
    /// completely hidden behind the static occluder/blackout for `D` frames, then revealed.
    #[default]
    StationaryHidden,
    /// Objects move continuously at exact integer velocity (`±1 px/frame`) across warmup,
    /// occlusion, and reappearance without entry or exit teleportation, bouncing deterministically
    /// between visible curtain rails (`FixedCurtain`) or frame walls (`FullBlackout`).
    MovingBehindOccluder,
}

impl LongMemoryRegime {
    pub(crate) const fn tag(self) -> u8 {
        match self {
            Self::StationaryHidden => 0,
            Self::MovingBehindOccluder => 1,
        }
    }
}

/// Target-independent static occluder geometry used during the occlusion window.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LongMemoryOccluder {
    /// Fixed vertical curtain covering `[W/4, W - W/4) x [0, H)` (middle ~50% of frame width).
    #[default]
    FixedCurtain,
    /// Full-frame camera blackout (`[0, W) x [0, H)`) for the entire `D`-frame occlusion window.
    FullBlackout,
}

impl LongMemoryOccluder {
    pub(crate) const fn tag(self) -> u8 {
        match self {
            Self::FixedCurtain => 0,
            Self::FullBlackout => 1,
        }
    }
}

/// Configuration for [`evaluate_long_memory`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LongMemoryConfig {
    /// Frame `[width, height]` in pixels (`32..=1024` per side; default `[64, 64]`).
    pub resolution: [u32; 2],
    /// Nominal frame rate in frames per second (`> 0.0`, finite; default `30.0`).
    pub fps: f64,
    /// Unique positive occlusion durations in frames (default `[30, 150, 300, 900]` = `1s/5s/10s/30s`).
    pub durations: Vec<u32>,
    /// Number of visible warmup frames before occlusion (`>= 4`; default `4`).
    pub warmup_frames: usize,
    /// Number of visible reappearance frames after occlusion (`>= 3`; default `3`).
    pub reappear_frames: usize,
    /// Number of tracked shared-class objects per episode (`1..=8`; default `3`).
    pub num_objects: usize,
    /// Number of independent deterministic episodes evaluated per duration (`>= 1`; default `2`).
    pub episodes: usize,
    /// Object dynamics regime (default [`LongMemoryRegime::StationaryHidden`]).
    pub regime: LongMemoryRegime,
    /// Static target-independent occluder kind (default [`LongMemoryOccluder::FixedCurtain`]).
    pub occluder: LongMemoryOccluder,
    /// Master deterministic RNG seed (default `0`). Use evaluator-owned seeds for held-out grading.
    pub seed: u64,
}

impl Default for LongMemoryConfig {
    fn default() -> Self {
        Self {
            resolution: [64, 64],
            fps: 30.0,
            durations: DEFAULT_LONG_MEMORY_DURATIONS.to_vec(),
            warmup_frames: 4,
            reappear_frames: 3,
            num_objects: 3,
            episodes: 2,
            regime: LongMemoryRegime::StationaryHidden,
            occluder: LongMemoryOccluder::FixedCurtain,
            seed: 0,
        }
    }
}

pub(super) fn validate_duration_budget(cfg: &LongMemoryConfig, duration_frames: u32) -> Result<()> {
    let secs = duration_frames as f64 / cfg.fps;
    if !secs.is_finite() {
        return Err(OmniBenchError::Config(format!(
            "long_memory duration {duration_frames} / fps {} overflows finite seconds",
            cfg.fps
        )));
    }
    let target_entries = (cfg.episodes as u64)
        .checked_mul(duration_frames as u64)
        .and_then(|n| n.checked_mul(cfg.num_objects as u64));
    if target_entries.is_none_or(|n| n > MAX_LONG_MEMORY_TARGET_HISTORY) {
        return Err(OmniBenchError::Config(format!(
            "long_memory target history (episodes={} * duration={} * num_objects={}) exceeds cap {MAX_LONG_MEMORY_TARGET_HISTORY}",
            cfg.episodes, duration_frames, cfg.num_objects
        )));
    }
    Ok(())
}

impl LongMemoryConfig {
    /// Validates every field of this configuration (including finite seconds and memory budgets)
    /// and returns [`OmniBenchError::Config`] on failure.
    pub fn validate(&self) -> Result<()> {
        validate_resolution(self.resolution).map_err(OmniBenchError::Config)?;
        if !self.fps.is_finite() || self.fps <= 0.0 {
            return Err(OmniBenchError::Config(format!(
                "long_memory fps must be finite and > 0.0, got {}",
                self.fps
            )));
        }
        if self.durations.is_empty() {
            return Err(OmniBenchError::Config(
                "long_memory durations must contain at least one occlusion duration".into(),
            ));
        }
        let mut seen = HashSet::with_capacity(self.durations.len());
        for &d in &self.durations {
            if d == 0 {
                return Err(OmniBenchError::Config("long_memory durations must all be >= 1 frame".into()));
            }
            if !seen.insert(d) {
                return Err(OmniBenchError::Config(format!("duplicate long_memory occlusion duration {d}")));
            }
        }
        if self.warmup_frames < 4 {
            return Err(OmniBenchError::Config(format!(
                "long_memory warmup_frames must be >= 4, got {}",
                self.warmup_frames
            )));
        }
        if self.reappear_frames < 3 {
            return Err(OmniBenchError::Config(format!(
                "long_memory reappear_frames must be >= 3, got {}",
                self.reappear_frames
            )));
        }
        if self.num_objects == 0 || self.num_objects > MAX_LONG_MEMORY_OBJECTS {
            return Err(OmniBenchError::Config(format!(
                "long_memory num_objects must be in 1..={MAX_LONG_MEMORY_OBJECTS}, got {}",
                self.num_objects
            )));
        }
        let sprite = sprite_side(self.resolution);
        let needed_h = self.num_objects * (sprite + 2);
        if needed_h > self.resolution[1] as usize {
            return Err(OmniBenchError::Config(format!(
                "long_memory num_objects ({}) does not fit in frame height {} with sprite size {sprite}",
                self.num_objects, self.resolution[1]
            )));
        }
        if self.episodes == 0 {
            return Err(OmniBenchError::Config("long_memory episodes must be >= 1".into()));
        }
        let frame_bytes =
            (self.resolution[0] as u64).checked_mul(self.resolution[1] as u64).and_then(|p| p.checked_mul(3));
        let frames_per_ep = (self.warmup_frames as u64)
            .checked_add(self.reappear_frames as u64)
            .and_then(|n| n.checked_add(1));
        let total_frame_bytes = frame_bytes
            .and_then(|fb| frames_per_ep.and_then(|fpe| fb.checked_mul(fpe)))
            .and_then(|ep_b| ep_b.checked_mul(self.episodes as u64));
        if total_frame_bytes.is_none_or(|b| b > MAX_BENCH_FRAME_BYTES) {
            return Err(OmniBenchError::Config(format!(
                "long_memory rendered frame buffer exceeds MAX_BENCH_FRAME_BYTES ({MAX_BENCH_FRAME_BYTES})"
            )));
        }
        for &d in &self.durations {
            validate_duration_budget(self, d)?;
        }
        Ok(())
    }

    fn sorted_durations(&self) -> Vec<u32> {
        let mut ds = self.durations.clone();
        ds.sort_unstable();
        ds
    }
}

/// Per-duration evaluation metrics in [`LongMemoryReport::horizons`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LongMemoryHorizonScore {
    /// Occlusion duration in frames (`D`).
    pub duration_frames: u32,
    /// Occlusion duration in seconds (`duration_frames as f64 / fps`).
    pub duration_secs: f64,
    /// Fraction of fully-occluded ground-truth boxes recalled at IoU >= 0.50 **while retaining
    /// their exact pre-occlusion native `track_id`** during occlusion.
    pub in_occlusion_recall_iou50: f64,
    /// Detection `mAP@0.50` across fully-occluded frames via [`folo_vision::Evaluator`], penalizing
    /// hallucinated false-positive box spam during invisibility.
    #[serde(default)]
    pub in_occlusion_map50: f64,
    /// Fraction of persistent pre-occlusion target observations retaining their exact pre-occlusion
    /// native `track_id` upon reappearance after `D` frames of invisibility.
    pub reappearance_reid_rate: f64,
    /// Detection `mAP@0.50` on the post-occlusion reappearance frames via [`folo_vision::Evaluator`].
    pub reappearance_map50: f64,
    /// Mean normalized centroid error (`sqrt((dx/W)^2 + (dy/H)^2)`) for identity-matched occluded
    /// predictions, or `None` when no occluded targets were matched at IoU >= 0.50 with valid ID.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_occlusion_center_err_norm: Option<f64>,
    /// Total fully-occluded target-frame observations scored across episodes.
    pub occluded_target_samples: u64,
    /// Total persistent post-occlusion reappearance target-frame observations scored across episodes.
    pub reappear_target_samples: u64,
}

/// Complete deterministic report returned by [`evaluate_long_memory`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LongMemoryReport {
    /// Engine version ([`LONG_MEMORY_BENCH_VERSION`]) that produced this report.
    pub engine_version: u32,
    /// Display name of the evaluated [`LongMemoryEntry`].
    pub entry_name: String,
    /// Configuration under which this benchmark was executed.
    pub config: LongMemoryConfig,
    /// Per-duration retention curve ordered by ascending `duration_frames`.
    pub horizons: Vec<LongMemoryHorizonScore>,
    /// Linearly interpolated horizon (in frames) where `reappearance_reid_rate` first drops below
    /// `0.50` starting from `>= 0.50` at the shortest horizon, or `None` if it stays always
    /// `>= 0.50` or already starts `< 0.50`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub half_life_frames: Option<f64>,
    /// Deterministic 128-bit lowercase hexadecimal FNV-1a fingerprint covering engine version,
    /// entry name, config, all horizon metrics, and `half_life_frames`.
    pub fingerprint: String,
}

/// Minimal stateful contestant trait evaluated by [`evaluate_long_memory`].
///
/// The evaluator calls [`Self::reset`] with the initial visible warmup frames (`warmup[..N-1]`),
/// then calls [`Self::step`] sequentially on the final visible pre-occlusion frame (recording each
/// target's pre-occlusion native `track_id`), every occluded frame (`0..D`), and every visible
/// reappearance frame (`0..reappear_frames`).
pub trait LongMemoryEntry {
    /// Display name recorded in [`LongMemoryReport::entry_name`].
    fn name(&self) -> &str;

    /// Resets internal tracking/memory state and ingests the initial visible warmup frames.
    fn reset(&mut self, warmup_frames: &[Image]) -> Result<()>;

    /// Processes the next live RGB24 frame and returns tracked detections with native `track_id`s.
    fn step(&mut self, frame: &Image) -> Result<Vec<TrackedDetection>>;
}

/// Evaluates `entry` across all configured multi-second occlusion durations and returns a
/// deterministic, finite-validated, 128-bit fingerprinted [`LongMemoryReport`].
pub fn evaluate_long_memory<E: LongMemoryEntry + ?Sized>(
    cfg: &LongMemoryConfig,
    entry: &mut E,
) -> Result<LongMemoryReport> {
    cfg.validate()?;
    let sorted_durations = cfg.sorted_durations();
    let [width, height] = cfg.resolution;
    let (wf, hf) = (width as f64, height as f64);
    let persistent_limit = cfg.num_objects as u32;

    let mut horizons = Vec::with_capacity(sorted_durations.len());
    for &duration_frames in &sorted_durations {
        let episodes: Vec<LongMemoryEpisode> = (0..cfg.episodes)
            .into_par_iter()
            .map(|ep_idx| build_episode(cfg, duration_frames, ep_idx))
            .collect();

        let (mut occ_matched, mut occ_total, mut occ_err_sum) = (0u64, 0u64, 0.0f64);
        let (mut reid_hits, mut reappear_total) = (0u64, 0u64);
        let mut occ_eval = Evaluator::new(NUM_SHARED_CLASSES);
        let mut reappear_eval = Evaluator::new(NUM_SHARED_CLASSES);

        for ep in &episodes {
            let split = ep.warmup.len() - 1;
            let warmup_imgs: Vec<Image> = ep.warmup[..split].iter().map(|f| f.image.clone()).collect();
            entry.reset(&warmup_imgs)?;

            // Final visible pre-occlusion frame establishes each object's native pre-occlusion track_id.
            let pre_frame = &ep.warmup[split];
            let pre_raw = entry.step(&pre_frame.image)?;
            let pre_dets = sanitize_tracked(&pre_raw, NUM_SHARED_CLASSES, cfg.resolution);
            let pre_matches = match_targets(&pre_dets, &pre_frame.targets);
            let mut pre_ids: HashMap<u32, u64> = HashMap::with_capacity(pre_frame.targets.len());
            for (obj_idx, det_opt) in pre_matches.into_iter().enumerate() {
                if let Some((det_idx, _)) = det_opt {
                    pre_ids.insert(pre_frame.targets[obj_idx].object_id, pre_dets[det_idx].track_id);
                }
            }

            // Score D fully-occluded frames using the single static anti-shortcut occluded image.
            for gt_targets in &ep.occluded_targets {
                let raw = entry.step(&ep.occluded_frame)?;
                let preds = sanitize_tracked(&raw, NUM_SHARED_CLASSES, cfg.resolution);
                let eligible: Vec<LongMemoryTarget> = gt_targets
                    .iter()
                    .copied()
                    .filter(|t| t.fully_occluded && box_inside(&t.bbox, &ep.occluder_rect))
                    .collect();
                occ_total += eligible.len() as u64;

                // Identity-locked occluded recall: each tracked object can only be matched by the
                // single prediction carrying its exact pre-occlusion native `track_id` at IoU >= 0.50.
                let pred_by_id: HashMap<u64, &TrackedDetection> =
                    preds.iter().map(|p| (p.track_id, p)).collect();
                for target in &eligible {
                    if let Some(&expected_id) = pre_ids.get(&target.object_id)
                        && let Some(&pred) = pred_by_id.get(&expected_id)
                        && pred.class_id == target.class_id
                        && box_iou_f64(&pred.bbox, &target.bbox) >= IOU_MATCH_THRESHOLD
                    {
                        occ_matched += 1;
                        let (pcx, pcy) = pred.bbox.center();
                        let (gcx, gcy) = target.bbox.center();
                        let dx = ((pcx as f64) - (gcx as f64)) / wf;
                        let dy = ((pcy as f64) - (gcy as f64)) / hf;
                        occ_err_sum += (dx * dx + dy * dy).sqrt();
                    }
                }

                let occ_dets: Vec<Detection> = preds
                    .iter()
                    .map(|t| Detection { bbox: t.bbox, score: t.score, class: t.class_id })
                    .collect();
                let occ_truths: Vec<Truth> =
                    eligible.iter().map(|t| Truth { bbox: t.bbox, class: t.class_id }).collect();
                occ_eval.add_image(&occ_dets, &occ_truths);
            }

            // Score post-occlusion reappearance frames (re-ID rate on persistent targets + mAP@0.50).
            for reap_frame in &ep.reappear {
                let raw = entry.step(&reap_frame.image)?;
                let preds = sanitize_tracked(&raw, NUM_SHARED_CLASSES, cfg.resolution);
                let matches = match_targets(&preds, &reap_frame.targets);
                for (t_idx, det_opt) in matches.into_iter().enumerate() {
                    let target = &reap_frame.targets[t_idx];
                    if target.object_id >= persistent_limit {
                        continue;
                    }
                    reappear_total += 1;
                    if let (Some(&expected_id), Some((det_idx, _))) =
                        (pre_ids.get(&target.object_id), det_opt)
                        && preds[det_idx].track_id == expected_id
                    {
                        reid_hits += 1;
                    }
                }

                let dets: Vec<Detection> = preds
                    .iter()
                    .map(|t| Detection { bbox: t.bbox, score: t.score, class: t.class_id })
                    .collect();
                let truths: Vec<Truth> =
                    reap_frame.targets.iter().map(|t| Truth { bbox: t.bbox, class: t.class_id }).collect();
                reappear_eval.add_image(&dets, &truths);
            }
        }

        let occ_map = occ_eval.compute();
        let map_rep = reappear_eval.compute();
        let in_occlusion_recall_iou50 =
            if occ_total > 0 { clean_f64(occ_matched as f64 / occ_total as f64) } else { 0.0 };
        let reappearance_reid_rate =
            if reappear_total > 0 { clean_f64(reid_hits as f64 / reappear_total as f64) } else { 0.0 };
        let mean_occlusion_center_err_norm =
            (occ_matched > 0).then(|| clean_f64(occ_err_sum / occ_matched as f64));

        horizons.push(LongMemoryHorizonScore {
            duration_frames,
            duration_secs: clean_f64(duration_frames as f64 / cfg.fps),
            in_occlusion_recall_iou50,
            in_occlusion_map50: clean_f64(occ_map.map50 as f64),
            reappearance_reid_rate,
            reappearance_map50: clean_f64(map_rep.map50 as f64),
            mean_occlusion_center_err_norm,
            occluded_target_samples: occ_total,
            reappear_target_samples: reappear_total,
        });
    }

    let half_life_frames = compute_half_life_frames(&horizons);
    let mut report = LongMemoryReport {
        engine_version: LONG_MEMORY_BENCH_VERSION,
        entry_name: entry.name().to_string(),
        config: cfg.clone(),
        horizons,
        half_life_frames,
        fingerprint: String::new(),
    };
    report.fingerprint = compute_fingerprint(&report);
    check_report_finite(&report)?;
    Ok(report)
}

/// Sanitizes tracked detections: rejects non-finite, zero-score, inverted, or out-of-range-class
/// entries, enforces unique `track_id`s per frame (highest score wins), and caps output to
/// [`MAX_LONG_MEMORY_PREDS_PER_FRAME`] highest-scoring tracks.
fn sanitize_tracked(
    dets: &[TrackedDetection],
    num_classes: usize,
    resolution: [u32; 2],
) -> Vec<TrackedDetection> {
    let (wf, hf) = (resolution[0] as f32, resolution[1] as f32);
    let mut best_by_id: HashMap<u64, TrackedDetection> = HashMap::with_capacity(dets.len());
    for d in dets {
        if (d.class_id as usize) >= num_classes
            || ![d.score, d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2].into_iter().all(f32::is_finite)
            || d.score <= 0.0
            || d.bbox.x2 <= d.bbox.x1
            || d.bbox.y2 <= d.bbox.y1
        {
            continue;
        }
        let (x1, y1) = (d.bbox.x1.clamp(0.0, wf), d.bbox.y1.clamp(0.0, hf));
        let (x2, y2) = (d.bbox.x2.clamp(0.0, wf), d.bbox.y2.clamp(0.0, hf));
        if x2 <= x1 || y2 <= y1 {
            continue;
        }
        let clean =
            TrackedDetection { bbox: Xyxy::new(x1, y1, x2, y2), score: d.score.clamp(0.0, 1.0), ..*d };
        best_by_id
            .entry(clean.track_id)
            .and_modify(|prev| {
                if clean.score > prev.score {
                    *prev = clean;
                }
            })
            .or_insert(clean);
    }
    let mut out: Vec<TrackedDetection> = best_by_id.into_values().collect();
    if out.len() > MAX_LONG_MEMORY_PREDS_PER_FRAME {
        out.sort_unstable_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.track_id.cmp(&b.track_id)));
        out.truncate(MAX_LONG_MEMORY_PREDS_PER_FRAME);
    }
    out.sort_unstable_by_key(|t| t.track_id);
    out
}

#[inline]
fn box_iou_f64(a: &Xyxy, b: &Xyxy) -> f64 {
    let (ax1, ay1, ax2, ay2) = (a.x1 as f64, a.y1 as f64, a.x2 as f64, a.y2 as f64);
    let (bx1, by1, bx2, by2) = (b.x1 as f64, b.y1 as f64, b.x2 as f64, b.y2 as f64);
    let ix1 = ax1.max(bx1);
    let iy1 = ay1.max(by1);
    let ix2 = ax2.min(bx2);
    let iy2 = ay2.min(by2);
    let inter = (ix2 - ix1).max(0.0) * (iy2 - iy1).max(0.0);
    if inter <= 0.0 {
        return 0.0;
    }
    let area_a = (ax2 - ax1).max(0.0) * (ay2 - ay1).max(0.0);
    let area_b = (bx2 - bx1).max(0.0) * (by2 - by1).max(0.0);
    let union = area_a + area_b - inter;
    if union > 0.0 { inter / union } else { 0.0 }
}

#[inline]
fn box_inside(inner: &Xyxy, outer: &Xyxy) -> bool {
    inner.x1 >= outer.x1 && inner.y1 >= outer.y1 && inner.x2 <= outer.x2 && inner.y2 <= outer.y2
}

/// Deterministic 1-to-1 greedy matching of same-class predictions to ground-truth targets at IoU >= 0.50.
fn match_targets(preds: &[TrackedDetection], targets: &[LongMemoryTarget]) -> Vec<Option<(usize, f64)>> {
    let mut pairs: Vec<(f64, f32, u64, usize, usize)> = Vec::new();
    for (t_idx, gt) in targets.iter().enumerate() {
        for (p_idx, pred) in preds.iter().enumerate() {
            if pred.class_id != gt.class_id {
                continue;
            }
            let iou = box_iou_f64(&pred.bbox, &gt.bbox);
            if iou >= IOU_MATCH_THRESHOLD {
                pairs.push((iou, pred.score, pred.track_id, t_idx, p_idx));
            }
        }
    }
    pairs.sort_unstable_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then_with(|| b.1.total_cmp(&a.1))
            .then_with(|| a.2.cmp(&b.2))
            .then_with(|| a.3.cmp(&b.3))
            .then_with(|| a.4.cmp(&b.4))
    });

    let mut matched_target = vec![None; targets.len()];
    let mut used_pred = vec![false; preds.len()];
    for (iou, _, _, t_idx, p_idx) in pairs {
        if matched_target[t_idx].is_none() && !used_pred[p_idx] {
            matched_target[t_idx] = Some((p_idx, iou));
            used_pred[p_idx] = true;
        }
    }
    matched_target
}

fn compute_half_life_frames(horizons: &[LongMemoryHorizonScore]) -> Option<f64> {
    if horizons.first().is_none_or(|h| h.reappearance_reid_rate < 0.5) {
        return None;
    }
    for pair in horizons.windows(2) {
        let (a, b) = (&pair[0], &pair[1]);
        let (ya, yb) = (a.reappearance_reid_rate, b.reappearance_reid_rate);
        if ya >= 0.5 && yb < 0.5 {
            let denom = ya - yb;
            let frac = if denom > 0.0 { (ya - 0.5) / denom } else { 0.0 };
            let d0 = a.duration_frames as f64;
            let d1 = b.duration_frames as f64;
            return Some(clean_f64(d0 + frac * (d1 - d0)));
        }
    }
    None
}

fn check_report_finite(report: &LongMemoryReport) -> Result<()> {
    let ok = report.config.fps.is_finite()
        && report.half_life_frames.is_none_or(f64::is_finite)
        && report.horizons.iter().all(|h| {
            [
                h.duration_secs,
                h.in_occlusion_recall_iou50,
                h.in_occlusion_map50,
                h.reappearance_reid_rate,
                h.reappearance_map50,
            ]
            .into_iter()
            .all(f64::is_finite)
                && h.mean_occlusion_center_err_norm.is_none_or(f64::is_finite)
        });
    if !ok {
        return Err(OmniBenchError::Entry(
            "long-memory benchmark report contains a non-finite floating-point value".into(),
        ));
    }
    Ok(())
}

fn compute_fingerprint(report: &LongMemoryReport) -> String {
    let mut h = Digest128::new(0x4C4F_4E47_4D45_4D52);
    h.write_u32(report.engine_version);
    h.write_str(&report.entry_name);
    let c = &report.config;
    h.write_u32s(&c.resolution);
    h.write_f64(c.fps);
    h.write_u64(c.durations.len() as u64);
    h.write_u32s(&c.sorted_durations());
    h.write_u64s(&[
        c.warmup_frames as u64,
        c.reappear_frames as u64,
        c.num_objects as u64,
        c.episodes as u64,
        c.seed,
    ]);
    h.write_u8(c.regime.tag());
    h.write_u8(c.occluder.tag());

    h.write_u64(report.horizons.len() as u64);
    for s in &report.horizons {
        h.write_u32(s.duration_frames);
        h.write_f64s(&[
            s.duration_secs,
            s.in_occlusion_recall_iou50,
            s.in_occlusion_map50,
            s.reappearance_reid_rate,
            s.reappearance_map50,
        ]);
        h.write_opt_f64(s.mean_occlusion_center_err_norm);
        h.write_u64s(&[s.occluded_target_samples, s.reappear_target_samples]);
    }
    h.write_opt_f64(report.half_life_frames);
    h.finish_hex()
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    fn mk_score(d: u32, reid: f64) -> LongMemoryHorizonScore {
        LongMemoryHorizonScore {
            duration_frames: d,
            duration_secs: d as f64 / 30.0,
            in_occlusion_recall_iou50: reid,
            in_occlusion_map50: reid,
            reappearance_reid_rate: reid,
            reappearance_map50: 1.0,
            mean_occlusion_center_err_norm: None,
            occluded_target_samples: 10,
            reappear_target_samples: 10,
        }
    }

    #[test]
    fn half_life_returns_none_when_initial_horizon_below_half() {
        let non_mono = [mk_score(30, 0.2), mk_score(150, 0.8), mk_score(300, 0.3), mk_score(900, 0.0)];
        assert_eq!(compute_half_life_frames(&non_mono), None);
        let exact_half = [mk_score(30, 0.5), mk_score(150, 0.0)];
        assert_eq!(compute_half_life_frames(&exact_half), Some(30.0));
        let single = [mk_score(30, 1.0)];
        assert_eq!(compute_half_life_frames(&single), None);
    }

    #[test]
    fn box_iou_f64_uses_consistent_f64_subtraction_at_threshold() {
        let truth = Xyxy::new(8.0, 0.0, 12.0, 4.0);
        let pred = Xyxy::new(f32::from_bits(4.0_f32.to_bits() - 1), 0.0, 12.0, 4.0);
        let iou = box_iou_f64(&pred, &truth);
        assert!(iou < 0.5, "expected < 0.5 in full f64 arithmetic, got {iou}");
    }
}
