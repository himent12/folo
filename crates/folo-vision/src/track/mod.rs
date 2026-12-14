//! ByteTrack-style multi-object tracking ([`ByteTracker`]) wired into [`Predictor::predict_sequence`].

mod assign;
mod kalman;

#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;

#[cfg(target_arch = "wasm32")]
use web_time::Instant;

use folo_data::Image;
use serde::{Deserialize, Serialize};

use crate::boxes::Xyxy;
use crate::error::{Error, Result};
use crate::fusion::ScoreRule;
use crate::model::HeadMode;
use crate::nms::Detection;
use crate::predict::{Predictor, Timing, add_preds_timing, ms, rect_canvas};
use crate::tile::check_image;
use crate::tta::run_views_with_oom_fallback;

use self::assign::associate;
use self::kalman::KalmanBox;

const SEQUENCE_BATCH: usize = 8;
const CALIBRATED_LOGIT_HEADROOM: f64 = 1.5;

/// Settings for [`ByteTracker`] and [`Predictor::predict_sequence`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TrackConfig {
    /// Minimum score for high-confidence detections (stage-1 association). Default `0.5`.
    pub high_thresh: f32,
    /// Minimum score for low-confidence detections (stage-2 occlusion recovery). Default `0.1`.
    pub low_thresh: f32,
    /// Minimum score for an unmatched high-confidence detection to spawn a new track. Default `0.6`.
    pub new_track_thresh: f32,
    /// Minimum IoU for stage-1 association. Default `0.2`.
    pub match_iou: f32,
    /// Minimum IoU for stage-2 occlusion recovery. Default `0.5`.
    pub second_match_iou: f32,
    /// Minimum IoU for tentative (unconfirmed) tracks. Default `0.3`.
    pub tentative_match_iou: f32,
    /// Maximum consecutive missed frames a lost track coasts before retiring. Default `30`.
    pub track_buffer: u32,
    /// Consecutive matched detections required before confirming a new track. Default `1`.
    pub min_hits: u32,
    /// Require identical `class_id` when associating detections with tracks. Default `true`.
    pub class_aware: bool,
}

impl Default for TrackConfig {
    fn default() -> Self {
        TrackConfig {
            high_thresh: 0.5,
            low_thresh: 0.1,
            new_track_thresh: 0.6,
            match_iou: 0.2,
            second_match_iou: 0.5,
            tentative_match_iou: 0.3,
            track_buffer: 30,
            min_hits: 1,
            class_aware: true,
        }
    }
}

impl TrackConfig {
    /// Validate all thresholds and buffer parameters.
    pub fn validate(&self) -> Result<()> {
        for (name, v) in [
            ("low_thresh", self.low_thresh),
            ("high_thresh", self.high_thresh),
            ("new_track_thresh", self.new_track_thresh),
            ("match_iou", self.match_iou),
            ("second_match_iou", self.second_match_iou),
            ("tentative_match_iou", self.tentative_match_iou),
        ] {
            if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                return Err(Error::Config(format!("track {name} must be finite and in [0, 1], got {v}")));
            }
        }
        if self.low_thresh > self.high_thresh {
            return Err(Error::Config(format!(
                "track low_thresh ({}) must not exceed high_thresh ({})",
                self.low_thresh, self.high_thresh
            )));
        }
        if self.new_track_thresh < self.high_thresh {
            return Err(Error::Config(format!(
                "track new_track_thresh ({}) must be >= high_thresh ({})",
                self.new_track_thresh, self.high_thresh
            )));
        }
        if self.min_hits == 0 {
            return Err(Error::Config("track min_hits must be at least 1".into()));
        }
        Ok(())
    }
}

/// One active tracked detection emitted by [`ByteTracker::update`] or [`Predictor::predict_sequence`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrackedDetection {
    /// Persistent monotonically increasing track ID (starts at `1`).
    pub track_id: u64,
    /// Total frames elapsed since this track was created (`1` on creation frame).
    pub age: u32,
    /// Total matched detection updates accumulated by this track.
    pub hits: u32,
    /// Object class index (`Detection::class`).
    pub class_id: u32,
    /// Latest matched detection confidence score.
    pub score: f32,
    /// Current Kalman-filtered bounding box in image pixel coordinates.
    pub bbox: Xyxy,
}

/// A currently coasting (temporarily unmatched/occluded) confirmed track held in [`ByteTracker`]'s
/// recovery buffer.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CoastingTrack {
    /// Latest Kalman-predicted track state.
    pub track: TrackedDetection,
    /// Consecutive missed frames since the last matched detection (`>= 1`).
    pub time_since_update: u32,
}

/// External motion or world-model prior box for a specific existing track on the current frame.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrackPriorBox {
    /// Existing track ID (`TrackedDetection::track_id`) to steer before Hungarian association.
    pub track_id: u64,
    /// Predicted bounding box for the current frame in image pixel coordinates.
    pub predicted_bbox: Xyxy,
    /// Blend weight in `[0.0, 1.0]` (`0.0` ignores the prior; `1.0` uses it directly).
    pub trust: f32,
}

/// Tracked output of one frame from [`Predictor::predict_sequence`].
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct SequenceFrame {
    /// Zero-based index of this frame in the input slice.
    pub frame_index: usize,
    /// Original frame width in pixels.
    pub width: u32,
    /// Original frame height in pixels.
    pub height: u32,
    /// Active confirmed tracked objects on this frame, sorted by ascending `track_id`.
    pub tracks: Vec<TrackedDetection>,
    /// Per-frame timing breakdown (tracking cost included in `postprocess_ms`).
    pub timing: Timing,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TrackState {
    Tentative,
    Tracked,
    Lost,
}

#[derive(Clone, Debug)]
pub(crate) struct Track {
    pub(crate) id: u64,
    pub(crate) kalman: KalmanBox,
    pub(crate) class_id: u32,
    pub(crate) score: f32,
    pub(crate) age: u32,
    pub(crate) hits: u32,
    pub(crate) time_since_update: u32,
    pub(crate) state: TrackState,
}

impl Track {
    fn apply_match(&mut self, det: &Detection, class_aware: bool) {
        self.kalman.update(det.bbox);
        self.hits += 1;
        self.score = det.score;
        self.time_since_update = 0;
        if !class_aware {
            self.class_id = det.class;
        }
    }

    fn to_detection(&self) -> TrackedDetection {
        TrackedDetection {
            track_id: self.id,
            age: self.age,
            hits: self.hits,
            class_id: self.class_id,
            score: self.score,
            bbox: self.kalman.bbox(),
        }
    }
}

/// Deterministic two-stage ByteTrack multi-object tracker.
#[derive(Clone, Debug)]
pub struct ByteTracker {
    cfg: TrackConfig,
    frame_id: u64,
    next_id: u64,
    tracked: Vec<Track>,
    tentative: Vec<Track>,
    lost: Vec<Track>,
}

impl Default for ByteTracker {
    fn default() -> Self {
        ByteTracker::new(TrackConfig::default()).expect("default TrackConfig is valid")
    }
}

impl ByteTracker {
    /// Create a new tracker with validated [`TrackConfig`].
    pub fn new(cfg: TrackConfig) -> Result<Self> {
        cfg.validate()?;
        Ok(ByteTracker {
            cfg,
            frame_id: 0,
            next_id: 1,
            tracked: Vec::new(),
            tentative: Vec::new(),
            lost: Vec::new(),
        })
    }

    /// The tracker's configuration.
    pub fn config(&self) -> &TrackConfig {
        &self.cfg
    }

    /// Number of frames processed since creation or the last [`ByteTracker::reset`].
    pub fn frame_id(&self) -> u64 {
        self.frame_id
    }

    /// Number of currently active confirmed tracks.
    pub fn active_count(&self) -> usize {
        self.tracked.len()
    }

    /// Number of currently coasting lost tracks in the recovery buffer.
    pub fn lost_count(&self) -> usize {
        self.lost.len()
    }

    /// Snapshot of currently active confirmed tracks sorted by ascending `track_id`.
    pub fn active_tracks(&self) -> Vec<TrackedDetection> {
        self.tracked.iter().map(Track::to_detection).collect()
    }

    /// Snapshot of currently coasting (occluded/unmatched) confirmed tracks sorted by ascending `track_id`.
    pub fn coasting_tracks(&self) -> Vec<CoastingTrack> {
        self.lost
            .iter()
            .map(|t| CoastingTrack { track: t.to_detection(), time_since_update: t.time_since_update })
            .collect()
    }

    /// Current Kalman center velocity `(vx, vy)` in pixels per frame for an active or coasting track.
    pub fn track_velocity(&self, track_id: u64) -> Option<(f32, f32)> {
        self.tracked.iter().chain(&self.lost).find(|t| t.id == track_id).map(|t| t.kalman.velocity())
    }

    /// Non-mutating `steps`-ahead constant-velocity forecast for all active tracks (and optionally
    /// coasting lost tracks), sorted by ascending `track_id`.
    pub fn forecast(&self, steps: u32, include_lost: bool) -> Vec<TrackedDetection> {
        let cap = self.tracked.len() + if include_lost { self.lost.len() } else { 0 };
        let mut out = Vec::with_capacity(cap);
        for t in &self.tracked {
            out.push(TrackedDetection { bbox: t.kalman.forecast_bbox(steps, false), ..t.to_detection() });
        }
        if include_lost {
            for t in &self.lost {
                out.push(TrackedDetection { bbox: t.kalman.forecast_bbox(steps, true), ..t.to_detection() });
            }
            out.sort_unstable_by_key(|t| t.track_id);
        }
        out
    }

    /// Clear all active, tentative, and lost tracks and reset frame and track ID counters.
    pub fn reset(&mut self) {
        (self.frame_id, self.next_id) = (0, 1);
        self.tracked.clear();
        self.tentative.clear();
        self.lost.clear();
    }

    /// Process one frame's detections and return active confirmed [`TrackedDetection`]s sorted by ascending `track_id`.
    pub fn update(&mut self, detections: &[Detection]) -> Vec<TrackedDetection> {
        self.update_with_priors(detections, &[])
    }

    /// Process one frame's detections with optional external per-track prior boxes (`priors`).
    ///
    /// Runs `kalman.predict(coasting)` as usual, then blends any matching track's predicted box and
    /// velocity toward its [`TrackPriorBox`] by `trust` before Stage 1/2/3 Hungarian association.
    /// Calling with an empty `priors` slice is bit-identical to [`ByteTracker::update`].
    pub fn update_with_priors(
        &mut self,
        detections: &[Detection],
        priors: &[TrackPriorBox],
    ) -> Vec<TrackedDetection> {
        self.frame_id += 1;

        let mut valid: Vec<Detection> = detections
            .iter()
            .copied()
            .filter(|d| {
                d.score.is_finite()
                    && d.score >= self.cfg.low_thresh
                    && d.bbox.is_finite()
                    && d.bbox.x2 > d.bbox.x1
                    && d.bbox.y2 > d.bbox.y1
            })
            .collect();
        valid.sort_unstable_by(Detection::cmp_desc);

        let split = valid.partition_point(|d| d.score >= self.cfg.high_thresh);
        let high_dets: Vec<&Detection> = valid[..split].iter().collect();
        let low_dets: Vec<&Detection> = valid[split..].iter().collect();

        for (list, coasting) in
            [(&mut self.tracked, false), (&mut self.tentative, false), (&mut self.lost, true)]
        {
            for t in list.iter_mut() {
                let prev_center = (!priors.is_empty()).then(|| t.kalman.center());
                t.age += 1;
                t.kalman.predict(coasting);
                if let Some(prev) = prev_center
                    && let Some(prior) = priors.iter().rfind(|p| p.track_id == t.id)
                {
                    t.kalman.blend_with_prior(prior.predicted_bbox, prev, prior.trust);
                }
            }
        }

        let run_stage = |tracks: Vec<Track>, dets: &[&Detection], min_iou: f32| {
            let refs: Vec<&Track> = tracks.iter().collect();
            let (matched, unm_tr, unm_det) = associate(&refs, dets, min_iou, self.cfg.class_aware);
            let mut slots: Vec<Option<Track>> = tracks.into_iter().map(Some).collect();
            let matched: Vec<(Track, usize)> =
                matched.into_iter().map(|(ti, di)| (slots[ti].take().expect("unique match"), di)).collect();
            let unmatched: Vec<Track> =
                unm_tr.into_iter().map(|ti| slots[ti].take().expect("unmatched track")).collect();
            (matched, unmatched, unm_det)
        };

        // Stage 1: active + lost vs high-conf detections.
        let mut pool = Vec::with_capacity(self.tracked.len() + self.lost.len());
        pool.append(&mut self.tracked);
        pool.append(&mut self.lost);
        pool.sort_unstable_by_key(|t| t.id);
        let (matched1, unmatched_pool, unmatched_high_idx) = run_stage(pool, &high_dets, self.cfg.match_iou);
        let (mut next_tracked, mut next_lost, mut remain_active) = (Vec::new(), Vec::new(), Vec::new());
        let mut accept = |mut tr: Track, det: &Detection| {
            tr.apply_match(det, self.cfg.class_aware);
            tr.state = TrackState::Tracked;
            next_tracked.push(tr);
        };
        for (tr, di) in matched1 {
            accept(tr, high_dets[di]);
        }
        for mut tr in unmatched_pool {
            match tr.state {
                TrackState::Tracked => remain_active.push(tr),
                TrackState::Lost => {
                    tr.time_since_update += 1;
                    if tr.time_since_update <= self.cfg.track_buffer {
                        next_lost.push(tr);
                    }
                }
                TrackState::Tentative => {}
            }
        }

        // Stage 2: unmatched active tracks vs low-conf detections.
        let (matched2, unmatched_active, _) = run_stage(remain_active, &low_dets, self.cfg.second_match_iou);
        for (tr, di) in matched2 {
            accept(tr, low_dets[di]);
        }
        for mut tr in unmatched_active {
            (tr.state, tr.time_since_update) = (TrackState::Lost, 1);
            if tr.time_since_update <= self.cfg.track_buffer {
                next_lost.push(tr);
            }
        }

        // Stage 3: tentative tracks vs remaining high-conf detections.
        let rem_high: Vec<&Detection> = unmatched_high_idx.iter().map(|&i| high_dets[i]).collect();
        let mut prev_tent = std::mem::take(&mut self.tentative);
        prev_tent.sort_unstable_by_key(|t| t.id);
        let (matched3, _, unmatched_rem_high) = run_stage(prev_tent, &rem_high, self.cfg.tentative_match_iou);
        let mut next_tentative = Vec::new();
        for (mut tr, di) in matched3 {
            tr.apply_match(rem_high[di], self.cfg.class_aware);
            if tr.hits >= self.cfg.min_hits {
                tr.state = TrackState::Tracked;
                next_tracked.push(tr);
            } else {
                next_tentative.push(tr);
            }
        }

        for di in unmatched_rem_high {
            let det = rem_high[di];
            if det.score < self.cfg.new_track_thresh {
                continue;
            }
            let (id, confirmed) = (self.next_id, self.cfg.min_hits <= 1);
            self.next_id += 1;
            let tr = Track {
                id,
                kalman: KalmanBox::from_bbox(det.bbox),
                class_id: det.class,
                score: det.score,
                age: 1,
                hits: 1,
                time_since_update: 0,
                state: if confirmed { TrackState::Tracked } else { TrackState::Tentative },
            };
            if confirmed {
                next_tracked.push(tr);
            } else {
                next_tentative.push(tr);
            }
        }

        [&mut next_tracked, &mut next_tentative, &mut next_lost]
            .into_iter()
            .for_each(|v| v.sort_unstable_by_key(|t| t.id));

        let out = next_tracked.iter().map(Track::to_detection).collect();
        (self.tracked, self.tentative, self.lost) = (next_tracked, next_tentative, next_lost);
        out
    }
}

pub(crate) fn sequence_det_conf(
    pred_conf: f32,
    low_thresh: f32,
    score_rule: ScoreRule,
    head_mode: HeadMode,
) -> f32 {
    let target = pred_conf.min(low_thresh);
    if target <= 0.0 {
        return 0.0;
    }
    let strict_floor = target.next_down().max(0.0);
    if head_mode == HeadMode::O2m && score_rule.is_calibrated() {
        let p = (target as f64).clamp(1e-6, 1.0 - 1e-6);
        let logit = (p / (1.0 - p)).ln() - CALIBRATED_LOGIT_HEADROOM;
        ((1.0 / (1.0 + (-logit).exp())) as f32).min(strict_floor).max(0.0)
    } else {
        strict_floor
    }
}

fn canvas_runs(frames: &[Image], imgsz: u32, rect: bool) -> Vec<(usize, usize)> {
    let (mut runs, mut start) = (Vec::new(), 0usize);
    while start < frames.len() {
        let c0 = rect.then(|| rect_canvas(frames[start].width, frames[start].height, imgsz, true));
        let mut end = start + 1;
        while end < frames.len() && end - start < SEQUENCE_BATCH {
            if c0.is_some_and(|c| rect_canvas(frames[end].width, frames[end].height, imgsz, true) != c) {
                break;
            }
            end += 1;
        }
        runs.push((start, end));
        start = end;
    }
    runs
}

impl Predictor {
    /// Detect and track objects across an ordered sequence of frames using [`ByteTracker`].
    pub fn predict_sequence(&self, frames: &[Image], track_cfg: &TrackConfig) -> Result<Vec<SequenceFrame>> {
        let mut tracker = ByteTracker::new(track_cfg.clone())?;
        if frames.is_empty() {
            return Ok(Vec::new());
        }
        for frame in frames {
            check_image(frame)?;
        }

        let (score_rule, head_mode) = (self.config().score, self.detector().head_mode());
        let det_conf = |c: f32| sequence_det_conf(c, track_cfg.low_thresh, score_rule, head_mode);
        let nms_override = crate::predict::NmsOverride {
            conf: Some(crate::predict::ConfOverride {
                conf: det_conf(self.config().conf),
                per_class_conf: self
                    .per_class_conf()
                    .map(|m| m.iter().map(|(&c, &v)| (c, det_conf(v))).collect()),
                conf_inclusive: false,
            }),
            max_det: None,
        };
        let (imgsz, rect) = (self.config().imgsz, self.config().rect);
        let (mut out, mut frame_index) = (Vec::with_capacity(frames.len()), 0usize);

        for (start, end) in canvas_runs(frames, imgsz, rect) {
            let refs: Vec<&Image> = frames[start..end].iter().collect();
            let t_chunk = Instant::now();
            let preds = run_views_with_oom_fallback(&refs, &mut |sub| {
                self.run_with_imgsz_override(sub, rect, imgsz, Some(&nms_override))
            })?;
            let mut t_ms = [0.0; 3];
            add_preds_timing(&mut t_ms, &preds, ms(t_chunk) / refs.len() as f64);

            for pred in preds {
                let t_trk = Instant::now();
                let tracks = tracker.update(&pred.detections);
                out.push(SequenceFrame {
                    frame_index,
                    width: pred.width,
                    height: pred.height,
                    tracks,
                    timing: Timing::new(t_ms[0], t_ms[1], t_ms[2] + ms(t_trk)),
                });
                frame_index += 1;
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn det(x1: f32, y1: f32, x2: f32, y2: f32, score: f32, class: u32) -> Detection {
        Detection { bbox: Xyxy::new(x1, y1, x2, y2), score, class }
    }

    #[test]
    fn config_validation_and_second_stage_recovery() {
        assert!(TrackConfig::default().validate().is_ok());
        for bad in [
            TrackConfig { low_thresh: -0.1, ..Default::default() },
            TrackConfig { high_thresh: 1.1, ..Default::default() },
            TrackConfig { low_thresh: 0.6, high_thresh: 0.5, ..Default::default() },
            TrackConfig { high_thresh: 0.5, new_track_thresh: 0.4, ..Default::default() },
            TrackConfig { match_iou: f32::NAN, ..Default::default() },
            TrackConfig { min_hits: 0, ..Default::default() },
        ] {
            assert!(bad.validate().is_err());
        }

        let mut trk = ByteTracker::new(TrackConfig::default()).unwrap();
        for step in 0..=6 {
            let cx = 100.0 + step as f32 * 10.0;
            let out = trk.update(&[
                det(cx - 30.0, 60.0, cx + 30.0, 140.0, 0.90, 0),
                det(400.0, 400.0, 450.0, 450.0, 0.20, 0),
            ]);
            assert!(out.len() == 1 && (out[0].track_id, out[0].age, out[0].hits) == (1, step + 1, step + 1));
        }
        let rec = trk.update(&[det(119.0, 60.0, 179.0, 140.0, 0.20, 0)]);
        assert!(
            rec.len() == 1
                && (rec[0].track_id, rec[0].age, rec[0].hits) == (1, 8, 8)
                && (rec[0].score - 0.20).abs() < 1e-6
        );
    }

    #[test]
    fn coasting_crossing_min_hits_agnostic_reset_and_det_conf() {
        let mut trk = ByteTracker::new(TrackConfig { track_buffer: 3, ..Default::default() }).unwrap();
        let (mut id_a, mut id_b) = (0u64, 0u64);
        for f in 0..8 {
            let (ax, bx) = (50.0 + f as f32 * 12.0, 170.0 - f as f32 * 12.0);
            let mut frame =
                vec![det(ax, 100.0, ax + 50.0, 160.0, 0.90, 0), det(bx, 110.0, bx + 50.0, 170.0, 0.88, 0)];
            if f % 2 == 1 {
                frame.reverse();
            }
            let out = trk.update(&frame);
            assert_eq!(out.len(), 2);
            if f == 0 {
                id_a = out.iter().find(|t| t.bbox.x1 < 100.0).unwrap().track_id;
                id_b = out.iter().find(|t| t.bbox.x1 > 100.0).unwrap().track_id;
                assert_ne!(id_a, id_b);
            } else {
                assert!((out.iter().find(|t| t.track_id == id_a).unwrap().bbox.x1 - ax).abs() < 15.0);
                assert!((out.iter().find(|t| t.track_id == id_b).unwrap().bbox.x1 - bx).abs() < 15.0);
            }
        }
        for _ in 0..2 {
            assert!(trk.update(&[]).is_empty() && trk.lost_count() == 2);
        }
        let re =
            trk.update(&[det(170.0, 100.0, 220.0, 160.0, 0.91, 0), det(50.0, 110.0, 100.0, 170.0, 0.89, 0)]);
        assert!(re.len() == 2 && re.iter().any(|t| t.track_id == id_a && t.hits == 9 && t.age == 11));
        assert!(re.iter().any(|t| t.track_id == id_b && t.hits == 9 && t.age == 11));
        for _ in 0..4 {
            assert!(trk.update(&[]).is_empty());
        }
        assert_eq!((trk.active_count(), trk.lost_count()), (0, 0));
        trk.reset();
        let fresh = trk.update(&[det(10.0, 10.0, 50.0, 50.0, 0.9, 1)]);
        assert!(trk.frame_id() == 1 && fresh.len() == 1 && (fresh[0].track_id, fresh[0].class_id) == (1, 1));

        let mut mh =
            ByteTracker::new(TrackConfig { min_hits: 2, class_aware: true, ..Default::default() }).unwrap();
        assert!(
            mh.update(&[
                det(20., 20., 80., 80., 0.9, 0),
                det(20., 20., 80., 80., f32::NAN, 0),
                det(80., 20., 20., 80., 0.9, 0)
            ])
            .is_empty()
        );
        assert!(mh.update(&[det(20., 20., 80., 80., 0.9, 1)]).is_empty());
        let f3 = mh.update(&[det(20., 20., 80., 80., 0.9, 1)]);
        assert!(f3.len() == 1 && (f3[0].class_id, f3[0].hits, f3[0].age) == (1, 2, 2));

        let mut ag =
            ByteTracker::new(TrackConfig { class_aware: false, track_buffer: 0, ..Default::default() })
                .unwrap();
        assert_eq!((ag.update(&[det(10., 10., 60., 60., 0.9, 0)])[0].track_id, ag.active_count()), (1, 1));
        let t2 = ag.update(&[det(12., 10., 62., 60., 0.25, 2)]);
        assert!(t2.len() == 1 && (t2[0].track_id, t2[0].class_id) == (1, 2));
        assert!(ag.update(&[]).is_empty() && (ag.active_count(), ag.lost_count()) == (0, 0));

        assert_eq!(sequence_det_conf(0.25, 0.0, ScoreRule::None, HeadMode::O2m), 0.0);
        assert!((0.0..0.1).contains(&sequence_det_conf(0.25, 0.1, ScoreRule::None, HeadMode::O2o)));
        assert!((0.0..0.05).contains(&sequence_det_conf(0.25, 0.1, ScoreRule::Elc, HeadMode::O2m)));
    }

    #[test]
    fn coasting_tracks_non_mutating_forecast_and_empty_prior_bit_parity() {
        let cfg = TrackConfig { track_buffer: 6, ..Default::default() };
        let mut trk_ref = ByteTracker::new(cfg.clone()).unwrap();
        let mut trk_priors = ByteTracker::new(cfg).unwrap();

        for f in 0..5 {
            let x = 40.0 + f as f32 * 10.0;
            let frame = [
                det(x, 50.0, x + 30.0, 90.0, 0.92, 0),
                det(200.0 - x * 0.5, 120.0, 230.0 - x * 0.5, 160.0, 0.88, 1),
            ];
            let a = trk_ref.update(&frame);
            let b = trk_priors.update_with_priors(&frame, &[]);
            assert_eq!(a, b);
            assert_eq!(trk_ref.active_tracks(), a);
            assert!(trk_ref.coasting_tracks().is_empty());
        }

        // Verify non-mutating forecast(h) matches exact cloned multi-step Kalman rollout.
        let before_active = trk_ref.active_tracks();
        let before_vel = trk_ref.track_velocity(1).unwrap();
        assert!(before_vel.0 > 7.0 && before_vel.1.abs() < 1e-3);
        let f0 = trk_ref.forecast(0, true);
        assert_eq!(f0, before_active);
        let f3 = trk_ref.forecast(3, false);
        assert_eq!(trk_ref.active_tracks(), before_active, "forecast must not mutate tracker state");
        assert_eq!(trk_ref.frame_id(), 5);
        assert_eq!(f3.len(), 2);
        assert!(f3[0].bbox.x1 > before_active[0].bbox.x1 + 20.0);
        assert!(f3[1].bbox.x1 < before_active[1].bbox.x1 - 10.0);

        // Drop track 1 while keeping track 2 visible -> track 1 enters coasting_tracks().
        let only_two = [det(200.0 - 5.0 * 5.0, 120.0, 230.0 - 5.0 * 5.0, 160.0, 0.88, 1)];
        let a = trk_ref.update(&only_two);
        let b = trk_priors.update_with_priors(&only_two, &[]);
        assert_eq!(a, b);
        assert_eq!(a.len(), 1);
        let coast = trk_ref.coasting_tracks();
        assert_eq!(coast.len(), 1);
        assert_eq!((coast[0].track.track_id, coast[0].time_since_update), (1, 1));
        assert_eq!(trk_ref.forecast(2, false).len(), 1);
        let with_lost = trk_ref.forecast(2, true);
        assert_eq!(with_lost.len(), 2);
        assert_eq!(with_lost[0].track_id, 1);

        // External prior steers association across a sudden jump that linear Kalman misses.
        let jump_box = Xyxy::new(10.0, 50.0, 40.0, 90.0);
        let jump_det = det(10.0, 50.0, 40.0, 90.0, 0.90, 0);
        let ref_after = trk_ref.update(&[jump_det]);
        assert_ne!(ref_after[0].track_id, 1, "linear Kalman should spawn a new ID on large jump");
        let guided_after = trk_priors.update_with_priors(
            &[jump_det],
            &[TrackPriorBox { track_id: 1, predicted_bbox: jump_box, trust: 0.9 }],
        );
        assert_eq!(guided_after.len(), 1);
        assert_eq!(guided_after[0].track_id, 1, "prior-guided tracker must preserve track_id 1");
    }
}
