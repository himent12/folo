//! World-prior-guided multi-object tracker ([`OmniTracker`]) coupling [`ByteTracker`] with
//! [`crate::FuturePyramid`] anticipated detections.
//!
//! 100% `wasm32`-clean and zero GPU overhead: runs purely on host-decoded [`Detection`] slices
//! right after detection post-processing in [`super::TemporalDetectEngine`] and
//! [`super::OmniReflexRunner`].

use folo_vision::boxes::{IouKind, Xyxy, iou as box_iou};
use folo_vision::nms::Detection;
use folo_vision::track::{ByteTracker, CoastingTrack, TrackConfig, TrackPriorBox, TrackedDetection};
use serde::{Deserialize, Serialize};

use crate::error::{Result, check_prob_f32, ensure_omni};

/// Configuration for [`OmniTracker`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct OmniTrackConfig {
    /// Underlying ByteTrack association thresholds and coasting buffer.
    pub track: TrackConfig,
    /// Blend weight in `[0.0, 1.0]` for world-model anticipated prior boxes. Default `0.75`.
    pub world_prior_trust: f32,
    /// Maximum normalized center distance (fraction of frame diagonal) for linking a track from
    /// `t - 1` to its world-model anticipated box at `t`. Default `0.25`.
    pub prior_match_radius_norm: f32,
    /// Whether to include recently coasting (temporarily occluded) tracks in [`OmniTracker::update`]
    /// output. Default `true`.
    pub emit_coasting: bool,
    /// Maximum consecutive missed frames a coasting track is emitted when `emit_coasting` is `true`.
    /// Default `8`.
    pub coast_max_age: u32,
}

impl Default for OmniTrackConfig {
    fn default() -> Self {
        Self {
            track: TrackConfig::default(),
            world_prior_trust: 0.75,
            prior_match_radius_norm: 0.25,
            emit_coasting: true,
            coast_max_age: 8,
        }
    }
}

impl OmniTrackConfig {
    /// Validate both the underlying [`TrackConfig`] and world-prior linking hyperparameters.
    pub fn validate(&self) -> Result<()> {
        self.track.validate()?;
        check_prob_f32("OmniTrackConfig", "world_prior_trust", self.world_prior_trust)?;
        ensure_omni!(
            self.prior_match_radius_norm.is_finite() && (0.0..=2.0).contains(&self.prior_match_radius_norm),
            "OmniTrackConfig: prior_match_radius_norm must be finite and in [0.0, 2.0], got {}",
            self.prior_match_radius_norm
        );
        Ok(())
    }
}

/// World-prior-guided multi-object tracker wrapping [`ByteTracker`] with previous-step
/// [`crate::FuturePyramid`] anticipated detections.
///
/// On frame `t`, links each active or coasting track from `t - 1` to its world-model predicted
/// box `b_world(t)` using class consistency and motion-feasible distance to either the `t - 1`
/// box or the 1-step linear Kalman forecast (so sharp wall bounces, collisions, and sudden turns
/// still link cleanly), then calls [`ByteTracker::update_with_priors`]. When no anticipated boxes
/// are available (or `world_prior_trust == 0.0`), association is bit-identical to [`ByteTracker`].
#[derive(Clone, Debug)]
pub struct OmniTracker {
    cfg: OmniTrackConfig,
    inner: ByteTracker,
    last_anticipated: Vec<Detection>,
}

impl OmniTracker {
    /// Create a validated [`OmniTracker`].
    pub fn new(cfg: OmniTrackConfig) -> Result<Self> {
        cfg.validate()?;
        let inner = ByteTracker::new(cfg.track.clone())?;
        Ok(Self { cfg, inner, last_anticipated: Vec::new() })
    }

    /// Borrow this tracker's configuration.
    pub fn config(&self) -> &OmniTrackConfig {
        &self.cfg
    }

    /// Borrow the underlying [`ByteTracker`].
    pub fn byte_tracker(&self) -> &ByteTracker {
        &self.inner
    }

    /// Currently active confirmed tracks sorted by ascending `track_id`.
    pub fn active_tracks(&self) -> Vec<TrackedDetection> {
        self.inner.active_tracks()
    }

    /// Currently coasting (unmatched/occluded) confirmed tracks sorted by ascending `track_id`.
    pub fn coasting_tracks(&self) -> Vec<CoastingTrack> {
        self.inner.coasting_tracks()
    }

    /// Non-mutating `steps`-ahead linear Kalman forecast from the underlying tracker state.
    pub fn forecast(&self, steps: u32, include_lost: bool) -> Vec<TrackedDetection> {
        self.inner.forecast(steps, include_lost)
    }

    /// Clear all tracks and cached anticipated world priors.
    pub fn reset(&mut self) {
        self.inner.reset();
        self.last_anticipated.clear();
    }

    /// Replace the cached anticipated detections that will serve as world priors on the next
    /// [`Self::update`] call (e.g., pushed from a slower System-2 world-model pass into
    /// [`super::OmniReflexRunner`]).
    pub fn set_anticipated_prior(&mut self, anticipated: Vec<Detection>) {
        self.last_anticipated = anticipated;
    }

    /// Discard any cached anticipated detections (for example when an action-conditioned step
    /// supersedes a previously predicted null-action prior).
    pub fn clear_anticipated_prior(&mut self) {
        self.last_anticipated.clear();
    }

    /// Advance the tracker on frame `t` using current observed `detections`, storing
    /// `next_anticipated` (predicted for `t + 1`) for the next step.
    ///
    /// Returns active tracks (plus coasting tracks with `time_since_update <= coast_max_age` when
    /// `emit_coasting` is `true`), sorted by ascending `track_id`.
    pub fn update(
        &mut self,
        detections: &[Detection],
        next_anticipated: &[Detection],
        frame_size: [u32; 2],
    ) -> Vec<TrackedDetection> {
        let priors = self.build_priors(frame_size);
        let mut out = self.inner.update_with_priors(detections, &priors);
        self.last_anticipated.clear();
        self.last_anticipated.extend_from_slice(next_anticipated);

        if self.cfg.emit_coasting && self.cfg.coast_max_age > 0 {
            let coast = self.inner.coasting_tracks();
            let mut added = false;
            for ct in coast {
                if ct.time_since_update <= self.cfg.coast_max_age {
                    out.push(ct.track);
                    added = true;
                }
            }
            if added {
                out.sort_unstable_by_key(|t| t.track_id);
            }
        }
        out
    }

    fn build_priors(&self, frame_size: [u32; 2]) -> Vec<TrackPriorBox> {
        if self.last_anticipated.is_empty()
            || self.cfg.world_prior_trust <= 0.0
            || self.cfg.prior_match_radius_norm <= 0.0
        {
            return Vec::new();
        }
        let prev_active = self.inner.active_tracks();
        let prev_lost = self.inner.coasting_tracks();
        if prev_active.is_empty() && prev_lost.is_empty() {
            return Vec::new();
        }

        let lin_all = self.inner.forecast(1, true);
        let mut candidates: Vec<(u64, u32, Xyxy, Xyxy)> =
            Vec::with_capacity(prev_active.len() + prev_lost.len());
        for tr in prev_active.into_iter().chain(prev_lost.into_iter().map(|c| c.track)) {
            let lin_box = lin_all
                .binary_search_by_key(&tr.track_id, |f| f.track_id)
                .map_or(tr.bbox, |idx| lin_all[idx].bbox);
            candidates.push((tr.track_id, tr.class_id, tr.bbox, lin_box));
        }

        let w = frame_size[0].max(1) as f32;
        let h = frame_size[1].max(1) as f32;
        let diag = (w * w + h * h).sqrt().max(1.0);
        let max_dist = self.cfg.prior_match_radius_norm * diag;
        let low_thresh = self.cfg.track.low_thresh;
        let high_thresh = self.cfg.track.high_thresh;
        let class_aware = self.cfg.track.class_aware;

        let mut pairs: Vec<(f32, usize, usize)> = Vec::new();
        for (ti, &(_, class_id, prev_box, lin_box)) in candidates.iter().enumerate() {
            for (ai, ant) in self.last_anticipated.iter().enumerate() {
                if ![ant.score, ant.bbox.x1, ant.bbox.y1, ant.bbox.x2, ant.bbox.y2]
                    .into_iter()
                    .all(f32::is_finite)
                    || ant.score < low_thresh
                    || ant.bbox.x2 <= ant.bbox.x1
                    || ant.bbox.y2 <= ant.bbox.y1
                {
                    continue;
                }
                if class_aware && ant.class != class_id {
                    continue;
                }
                let d_prev = center_distance(ant.bbox, prev_box);
                let d_lin = center_distance(ant.bbox, lin_box);
                let dist = d_prev.min(d_lin);
                if !dist.is_finite() || dist > max_dist {
                    continue;
                }
                let iou_best = box_iou(&ant.bbox, &lin_box, IouKind::Iou).max(box_iou(
                    &ant.bbox,
                    &prev_box,
                    IouKind::Iou,
                ));
                let iou_bonus = if iou_best.is_finite() { 0.25 * iou_best } else { 0.0 };
                let cost = (dist / max_dist) - iou_bonus;
                pairs.push((cost, ti, ai));
            }
        }
        if pairs.is_empty() {
            return Vec::new();
        }
        pairs.sort_unstable_by(|a, b| {
            a.0.total_cmp(&b.0)
                .then_with(|| candidates[a.1].0.cmp(&candidates[b.1].0))
                .then_with(|| a.2.cmp(&b.2))
        });

        let mut used_tr = vec![false; candidates.len()];
        let mut used_ant = vec![false; self.last_anticipated.len()];
        let mut priors = Vec::with_capacity(candidates.len().min(self.last_anticipated.len()));
        for (_, ti, ai) in pairs {
            if used_tr[ti] || used_ant[ai] {
                continue;
            }
            used_tr[ti] = true;
            used_ant[ai] = true;
            let ant = &self.last_anticipated[ai];
            let score_scale = if high_thresh > 0.0 && ant.score < high_thresh {
                (ant.score / high_thresh).clamp(0.0, 1.0)
            } else {
                1.0
            };
            let trust = (self.cfg.world_prior_trust * score_scale).clamp(0.0, 1.0);
            if trust > 0.0 {
                priors.push(TrackPriorBox { track_id: candidates[ti].0, predicted_bbox: ant.bbox, trust });
            }
        }
        priors
    }
}

#[inline]
fn center_distance(a: Xyxy, b: Xyxy) -> f32 {
    let dx = 0.5 * ((a.x1 + a.x2) - (b.x1 + b.x2));
    let dy = 0.5 * ((a.y1 + a.y2) - (b.y1 + b.y2));
    (dx * dx + dy * dy).sqrt()
}
