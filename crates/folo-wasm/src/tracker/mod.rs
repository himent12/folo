//! The multi-object trackers behind `FoloTracker` (ByteTrack, BoT-SORT and OC-SORT), free of `wasm-bindgen` types so
//! native tests exercise every code path directly.
//!
//! Wraps [`folo_vision::track::MultiObjectTracker`] over browser/JSON box shapes ([`TrackInputBox`] matches `FoloBox` /
//! `folo_api::ScoredBox`, and [`TrackedBox`] extends `FoloBox` with `track_id`, `age`, `hits`, and `state`).

use std::collections::HashMap;

use folo_vision::TrackConfig;
use folo_vision::boxes::Xyxy;
use folo_vision::nms::Detection;
use folo_vision::track::{
    BotSortConfig, FrameContext, GmcMethod, MultiObjectTracker, OcSortConfig, TrackedDetection,
    TrackerConfig as VisionConfig, TrackerKind,
};
use serde::{Deserialize, Deserializer, Serialize};

use crate::detector::{err, rgb_image, validate_rgba};

/// Lifecycle state reported on emitted [`TrackedBox`]es.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TrackStateLabel {
    /// Confirmed active track matched on the current frame.
    Tracked,
}

/// Reads a [`TrackerKind`] by any of its spellings (`"botsort"`, `"BoT-SORT"`), and `null` as the default.
fn deserialize_kind<'de, D: Deserializer<'de>>(deserializer: D) -> Result<TrackerKind, D::Error> {
    let name = Option::<String>::deserialize(deserializer)?;
    name.map_or(Ok(TrackerKind::default()), |n| n.parse().map_err(serde::de::Error::custom))
}

/// Options accepted by [`Tracker::new`] (JS: `FoloTrackOptions`; camelCase, unknown fields ignored).
///
/// The settings of one algorithm only are `None` unless given, and an error with another [`TrackerOptions::kind`].
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct TrackerOptions {
    /// The algorithm: `bytetrack` (default), `botsort` or `ocsort`.
    #[serde(deserialize_with = "deserialize_kind")]
    pub kind: TrackerKind,
    /// Minimum score for stage-1 high-confidence association (default `0.5`, in `[0, 1]`).
    pub high_thresh: f32,
    /// Minimum score for stage-2 low-confidence occlusion recovery (`<= high_thresh`, in `[0, 1]`).
    /// When omitted, defaults to `0.1_f32.min(high_thresh)`. OC-SORT reads it only with
    /// [`TrackerOptions::use_low_scores`].
    pub low_thresh: Option<f32>,
    /// Minimum score for an unmatched high-confidence detection to spawn a new track (`>= high_thresh`,
    /// in `[0, 1]`). When omitted, defaults to `0.6_f32.max(high_thresh)`.
    pub new_track_thresh: Option<f32>,
    /// Minimum IoU for stage-1 association (default `0.2`, in `[0, 1]`).
    pub match_iou: f32,
    /// Minimum IoU for stage-2 occlusion recovery (default `0.5`, in `[0, 1]`). OC-SORT reads it only with
    /// [`TrackerOptions::use_low_scores`].
    pub second_match_iou: f32,
    /// Minimum IoU for tentative (unconfirmed) tracks (default `0.3`, in `[0, 1]`). OC-SORT has no such step and
    /// ignores it.
    pub tentative_match_iou: f32,
    /// Maximum consecutive missed frames a lost track coasts before retiring (default `30`).
    pub track_buffer: u32,
    /// Consecutive matched detections required before a newly spawned track is confirmed and emitted
    /// (default `1`, must be `>= 1`).
    pub min_hits: u32,
    /// Require identical `class` when associating detections with tracks (default `true`).
    pub class_aware: bool,
    /// Optional class name table (indexed by `class`), used to populate [`TrackedBox::name`].
    pub classes: Vec<String>,
    /// BoT-SORT and OC-SORT: how to find the camera's motion in the frames that come with the boxes. Default
    /// `sparse_block_flow` for BoT-SORT and `none` for OC-SORT.
    pub gmc: Option<GmcMethod>,
    /// BoT-SORT: multiply the IoU by the detection's score (default `true`).
    pub fuse_score: Option<bool>,
    /// BoT-SORT: match by appearance too, with a color descriptor of each box (default `false`).
    pub with_reid: Option<bool>,
    /// BoT-SORT: minimum IoU for appearance to count (default `0.5`, in `[0, 1]`).
    pub proximity_iou: Option<f32>,
    /// BoT-SORT: maximum appearance distance for appearance to count (default `0.25`, in `[0, 1]`).
    pub appearance_dist: Option<f32>,
    /// BoT-SORT: share of a track's average appearance that a new one leaves (default `0.9`, in `[0, 1]`).
    pub appearance_momentum: Option<f32>,
    /// BoT-SORT: IoU above which an active and a lost track are one object (default `0.85`, in `[0, 1]`).
    pub duplicate_iou: Option<f32>,
    /// OC-SORT: frames over which the direction of motion is measured (default `3`, in `1..=1000`).
    pub delta_t: Option<u32>,
    /// OC-SORT: weight of the direction in the matching cost (default `0.2`, in `[0, 1]`).
    pub inertia: Option<f32>,
    /// OC-SORT: match the tracks that are left to low-confidence boxes too (default `false`).
    pub use_low_scores: Option<bool>,
}

impl Default for TrackerOptions {
    fn default() -> Self {
        let def = TrackConfig::default();
        TrackerOptions {
            kind: TrackerKind::default(),
            high_thresh: def.high_thresh,
            low_thresh: None,
            new_track_thresh: None,
            match_iou: def.match_iou,
            second_match_iou: def.second_match_iou,
            tentative_match_iou: def.tentative_match_iou,
            track_buffer: def.track_buffer,
            min_hits: def.min_hits,
            class_aware: def.class_aware,
            classes: Vec::new(),
            gmc: None,
            fuse_score: None,
            with_reid: None,
            proximity_iou: None,
            appearance_dist: None,
            appearance_momentum: None,
            duplicate_iou: None,
            delta_t: None,
            inertia: None,
            use_low_scores: None,
        }
    }
}

impl TrackerOptions {
    /// Validate and resolve into the tracker's own configuration.
    pub fn to_tracker_config(&self) -> Result<VisionConfig, String> {
        let track = self.to_track_config()?;
        let (bot_sort, oc_sort) = (self.kind == TrackerKind::BotSort, self.kind == TrackerKind::OcSort);
        for (name, given, known) in [
            ("gmc", self.gmc.is_some(), bot_sort || oc_sort),
            ("fuseScore", self.fuse_score.is_some(), bot_sort),
            ("withReid", self.with_reid.is_some(), bot_sort),
            ("proximityIou", self.proximity_iou.is_some(), bot_sort),
            ("appearanceDist", self.appearance_dist.is_some(), bot_sort),
            ("appearanceMomentum", self.appearance_momentum.is_some(), bot_sort),
            ("duplicateIou", self.duplicate_iou.is_some(), bot_sort),
            ("deltaT", self.delta_t.is_some(), oc_sort),
            ("inertia", self.inertia.is_some(), oc_sort),
            ("useLowScores", self.use_low_scores.is_some(), oc_sort),
        ] {
            if given && !known {
                return Err(format!("{name} is not an option of the {} tracker", self.kind));
            }
        }
        let cfg = match self.kind {
            TrackerKind::ByteTrack => VisionConfig::ByteTrack(track),
            TrackerKind::BotSort => {
                let def = BotSortConfig::default();
                VisionConfig::BotSort(BotSortConfig {
                    track,
                    fuse_score: self.fuse_score.unwrap_or(def.fuse_score),
                    gmc: self.gmc.unwrap_or(def.gmc),
                    with_reid: self.with_reid.unwrap_or(def.with_reid),
                    proximity_iou: self.proximity_iou.unwrap_or(def.proximity_iou),
                    appearance_dist: self.appearance_dist.unwrap_or(def.appearance_dist),
                    appearance_momentum: self.appearance_momentum.unwrap_or(def.appearance_momentum),
                    duplicate_iou: self.duplicate_iou.unwrap_or(def.duplicate_iou),
                })
            }
            TrackerKind::OcSort => {
                let def = OcSortConfig::default();
                VisionConfig::OcSort(OcSortConfig {
                    track,
                    delta_t: self.delta_t.unwrap_or(def.delta_t),
                    inertia: self.inertia.unwrap_or(def.inertia),
                    use_low_scores: self.use_low_scores.unwrap_or(def.use_low_scores),
                    gmc: self.gmc.unwrap_or(def.gmc),
                })
            }
        };
        cfg.validate().map_err(err)?;
        Ok(cfg)
    }

    /// Validate the thresholds that every tracker has and resolve them into [`TrackConfig`].
    pub fn to_track_config(&self) -> Result<TrackConfig, String> {
        let def = TrackConfig::default();
        if !self.high_thresh.is_finite() || !(0.0..=1.0).contains(&self.high_thresh) {
            return Err(format!("track high_thresh must be finite and in [0, 1], got {}", self.high_thresh));
        }
        let cfg = TrackConfig {
            high_thresh: self.high_thresh,
            low_thresh: self.low_thresh.unwrap_or_else(|| def.low_thresh.min(self.high_thresh)),
            new_track_thresh: self
                .new_track_thresh
                .unwrap_or_else(|| def.new_track_thresh.max(self.high_thresh)),
            match_iou: self.match_iou,
            second_match_iou: self.second_match_iou,
            tentative_match_iou: self.tentative_match_iou,
            track_buffer: self.track_buffer,
            min_hits: self.min_hits,
            class_aware: self.class_aware,
        };
        cfg.validate().map_err(|e| e.to_string())?;
        Ok(cfg)
    }
}

/// Resolved tracker configuration returned by [`Tracker::config`] (JS: `FoloTrackConfig`). The settings of the other
/// algorithms are absent.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct TrackerConfig {
    /// The algorithm: `bytetrack`, `botsort` or `ocsort`.
    pub kind: TrackerKind,
    /// Stage-1 high-confidence threshold.
    pub high_thresh: f32,
    /// Stage-2 low-confidence occlusion recovery threshold.
    pub low_thresh: f32,
    /// Score threshold required to spawn a new track.
    pub new_track_thresh: f32,
    /// Stage-1 IoU gate.
    pub match_iou: f32,
    /// Stage-2 IoU gate.
    pub second_match_iou: f32,
    /// Tentative-track IoU gate.
    pub tentative_match_iou: f32,
    /// Maximum missed frames a lost track coasts before retiring.
    pub track_buffer: u32,
    /// Consecutive hits required to confirm a new track.
    pub min_hits: u32,
    /// Whether association requires matching class IDs.
    pub class_aware: bool,
    /// BoT-SORT's settings.
    #[serde(flatten)]
    pub bot_sort: Option<BotSortSettings>,
    /// OC-SORT's settings.
    #[serde(flatten)]
    pub oc_sort: Option<OcSortSettings>,
}

/// What only BoT-SORT has in a [`TrackerConfig`].
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct BotSortSettings {
    /// How the camera's motion is found.
    pub gmc: GmcMethod,
    /// Whether the IoU is multiplied by the detection's score.
    pub fuse_score: bool,
    /// Whether appearance takes part in matching.
    pub with_reid: bool,
    /// Minimum IoU for appearance to count.
    pub proximity_iou: f32,
    /// Maximum appearance distance for appearance to count.
    pub appearance_dist: f32,
    /// Share of a track's average appearance that a new one leaves.
    pub appearance_momentum: f32,
    /// IoU above which an active and a lost track are one object.
    pub duplicate_iou: f32,
}

/// What only OC-SORT has in a [`TrackerConfig`].
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct OcSortSettings {
    /// How the camera's motion is found.
    pub gmc: GmcMethod,
    /// Frames over which the direction of motion is measured.
    pub delta_t: u32,
    /// Weight of the direction in the matching cost.
    pub inertia: f32,
    /// Whether the tracks that are left are matched to low-confidence boxes too.
    pub use_low_scores: bool,
}

impl From<&VisionConfig> for TrackerConfig {
    fn from(cfg: &VisionConfig) -> Self {
        let c = cfg.shared();
        let (mut bot_sort, mut oc_sort) = (None, None);
        match cfg {
            VisionConfig::ByteTrack(_) => {}
            VisionConfig::BotSort(b) => {
                bot_sort = Some(BotSortSettings {
                    gmc: b.gmc,
                    fuse_score: b.fuse_score,
                    with_reid: b.with_reid,
                    proximity_iou: b.proximity_iou,
                    appearance_dist: b.appearance_dist,
                    appearance_momentum: b.appearance_momentum,
                    duplicate_iou: b.duplicate_iou,
                });
            }
            VisionConfig::OcSort(o) => {
                oc_sort = Some(OcSortSettings {
                    gmc: o.gmc,
                    delta_t: o.delta_t,
                    inertia: o.inertia,
                    use_low_scores: o.use_low_scores,
                });
            }
        }
        TrackerConfig {
            kind: cfg.kind(),
            high_thresh: c.high_thresh,
            low_thresh: c.low_thresh,
            new_track_thresh: c.new_track_thresh,
            match_iou: c.match_iou,
            second_match_iou: c.second_match_iou,
            tentative_match_iou: c.tentative_match_iou,
            track_buffer: c.track_buffer,
            min_hits: c.min_hits,
            class_aware: c.class_aware,
            bot_sort,
            oc_sort,
        }
    }
}

/// Live tracker telemetry and configuration returned by [`Tracker::info`] (JS: `FoloTrackerInfo`).
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct TrackerInfo {
    /// Number of camera frames since creation or the last [`Tracker::reset`], with those of [`Tracker::skip_frames`].
    pub frame_id: u64,
    /// Number of currently active confirmed tracks.
    pub active_tracks: usize,
    /// Number of currently coasting lost tracks in the recovery buffer.
    pub lost_tracks: usize,
    /// Whether the tracker reads the frames given to [`Tracker::update_with_frame`].
    pub uses_frames: bool,
    /// Effective validated tracker configuration.
    pub config: TrackerConfig,
}

/// One detection box passed into [`Tracker::update`].
///
/// Matches `FoloBox` / `folo_api::ScoredBox` directly (with optional `name` and `class_id`/`classId` aliases for
/// `class`), so `res.boxes` from `FoloDetector.detect()` passes in unchanged.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrackInputBox {
    /// Object class index.
    #[serde(alias = "class_id", alias = "classId")]
    pub class: u32,
    /// Optional class label (remembered for matching tracked output boxes).
    #[serde(default)]
    pub name: Option<String>,
    /// Detection confidence score.
    pub score: f32,
    /// Left coordinate in image pixels.
    pub x1: f32,
    /// Top coordinate in image pixels.
    pub y1: f32,
    /// Right coordinate in image pixels.
    pub x2: f32,
    /// Bottom coordinate in image pixels.
    pub y2: f32,
}

impl From<&folo_api::ScoredBox> for TrackInputBox {
    fn from(b: &folo_api::ScoredBox) -> Self {
        TrackInputBox {
            class: b.class,
            name: Some(b.name.clone()),
            score: b.score,
            x1: b.x1,
            y1: b.y1,
            x2: b.x2,
            y2: b.y2,
        }
    }
}

/// One active tracked detection emitted by [`Tracker::update`] (JS: `FoloTrackedBox`).
///
/// Extends `FoloBox` (`class`, `name`, `score`, `x1`, `y1`, `x2`, `y2`) with identity and lifecycle
/// fields (`track_id`, `age`, `hits`, `state`) so existing box renderers can draw tracked boxes directly. The box is the
/// Kalman filter's with ByteTrack and BoT-SORT, and the detection's own with OC-SORT.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrackedBox {
    /// Persistent monotonically increasing track ID (starts at `1`).
    pub track_id: u64,
    /// Total frames elapsed since this track was created (`1` on the creation frame).
    pub age: u32,
    /// Total matched detection updates accumulated by this track.
    pub hits: u32,
    /// Lifecycle state of emitted tracks (`"tracked"`).
    pub state: TrackStateLabel,
    /// Object class index (`FoloBox.class`).
    pub class: u32,
    /// Human-readable class name (`TrackerOptions::classes`, input box `name`, or `"class{N}"`).
    pub name: String,
    /// Latest matched detection confidence score.
    pub score: f32,
    /// Left coordinate in image pixels.
    pub x1: f32,
    /// Top coordinate in image pixels.
    pub y1: f32,
    /// Right coordinate in image pixels.
    pub x2: f32,
    /// Bottom coordinate in image pixels.
    pub y2: f32,
}

/// Stateful multi-object tracker: ByteTrack, BoT-SORT or OC-SORT.
#[derive(Clone, Debug)]
pub struct Tracker {
    inner: MultiObjectTracker,
    config: TrackerConfig,
    /// Boxes with a lower score are left out by the tracker.
    min_score: f32,
    configured_classes: Vec<String>,
    seen_names: HashMap<u32, String>,
    /// The last frame's RGB buffer, for the next one.
    rgb: Vec<u8>,
}

impl Default for Tracker {
    fn default() -> Self {
        Tracker::new(TrackerOptions::default()).expect("default TrackerOptions is valid")
    }
}

impl Tracker {
    /// Create a new tracker from validated [`TrackerOptions`].
    pub fn new(opts: TrackerOptions) -> Result<Self, String> {
        let cfg = opts.to_tracker_config()?;
        let min_score = match &cfg {
            VisionConfig::OcSort(c) if !c.use_low_scores => c.track.high_thresh,
            c => c.shared().low_thresh,
        };
        Ok(Tracker {
            config: TrackerConfig::from(&cfg),
            min_score,
            inner: MultiObjectTracker::new(cfg).map_err(err)?,
            configured_classes: opts.classes,
            seen_names: HashMap::new(),
            rgb: Vec::new(),
        })
    }

    /// Process one frame's detection boxes and return all active confirmed [`TrackedBox`]es sorted by ascending
    /// `track_id`.
    ///
    /// Input box order does not affect output (including learned class labels when multiple eligible boxes of the
    /// same class appear in one frame); non-finite scores, boxes with a score below the tracker's lowest threshold,
    /// and non-finite/degenerate boxes are ignored cleanly by both name learning and the tracker.
    pub fn update(&mut self, boxes: &[TrackInputBox]) -> Vec<TrackedBox> {
        let tracks = self.inner.update(&detections(boxes));
        self.name_tracks(boxes, tracks)
    }

    /// [`Tracker::update`] with the frame the boxes were found in (`width * height * 4` RGBA bytes, alpha ignored), for
    /// camera motion compensation and matching by appearance. A tracker that does neither ([`Tracker::uses_frames`])
    /// only checks the size. On an error the tracker is unchanged.
    pub fn update_with_frame(
        &mut self,
        boxes: &[TrackInputBox],
        rgba: &[u8],
        width: u32,
        height: u32,
    ) -> Result<Vec<TrackedBox>, String> {
        validate_rgba(rgba, width, height)?;
        if !self.uses_frames() {
            return Ok(self.update(boxes));
        }
        let image = rgb_image(rgba, width, height, std::mem::take(&mut self.rgb));
        let tracks = FrameContext::new()
            .with_image(&image)
            .and_then(|frame| self.inner.update_with(&detections(boxes), &frame));
        self.rgb = image.data;
        Ok(self.name_tracks(boxes, tracks.map_err(err)?))
    }

    /// Notes that `frames` camera frames passed without a detection, as [`MultiObjectTracker::skip_frames`] does.
    pub fn skip_frames(&mut self, frames: u32) {
        self.inner.skip_frames(frames);
    }

    /// Whether frames change the result: with camera motion compensation or matching by appearance.
    pub fn uses_frames(&self) -> bool {
        self.inner.uses_pixels()
    }

    /// Learns class names from the boxes that the tracker used, and names the tracks.
    fn name_tracks(&mut self, boxes: &[TrackInputBox], tracks: Vec<TrackedDetection>) -> Vec<TrackedBox> {
        let mut best_name: HashMap<u32, (f32, f32, f32, f32, f32, &str)> = HashMap::new();
        for b in boxes {
            let eligible = [b.score, b.x1, b.y1, b.x2, b.y2].into_iter().all(f32::is_finite)
                && b.score >= self.min_score
                && b.x2 > b.x1
                && b.y2 > b.y1;
            if eligible && let Some(name) = b.name.as_deref().filter(|s| !s.is_empty()) {
                let cand = (b.score, b.x1, b.y1, b.x2, b.y2, name);
                let replace = best_name.get(&b.class).is_none_or(|prev| {
                    cand.0
                        .total_cmp(&prev.0)
                        .then_with(|| prev.1.total_cmp(&cand.1))
                        .then_with(|| prev.2.total_cmp(&cand.2))
                        .then_with(|| prev.3.total_cmp(&cand.3))
                        .then_with(|| prev.4.total_cmp(&cand.4))
                        .then_with(|| prev.5.cmp(cand.5))
                        .is_gt()
                });
                if replace {
                    best_name.insert(b.class, cand);
                }
            }
        }
        for (class_id, (_, _, _, _, _, name)) in best_name {
            self.seen_names.insert(class_id, name.to_string());
        }
        tracks
            .into_iter()
            .map(|t| TrackedBox {
                track_id: t.track_id,
                age: t.age,
                hits: t.hits,
                state: TrackStateLabel::Tracked,
                class: t.class_id,
                name: self.class_name(t.class_id),
                score: t.score,
                x1: t.bbox.x1,
                y1: t.bbox.y1,
                x2: t.bbox.x2,
                y2: t.bbox.y2,
            })
            .collect()
    }

    /// Clear all active, tentative, and lost tracks and reset frame and track ID counters.
    ///
    /// Preserves the tracker configuration and any explicit `classes` table passed at construction, while
    /// clearing dynamically observed class names from earlier frames.
    pub fn reset(&mut self) {
        self.inner.reset();
        self.seen_names.clear();
    }

    /// Return the resolved tracker configuration.
    pub fn config(&self) -> TrackerConfig {
        self.config.clone()
    }

    /// Return current frame/track counters alongside the resolved configuration.
    pub fn info(&self) -> TrackerInfo {
        TrackerInfo {
            frame_id: self.inner.frame_id(),
            active_tracks: self.inner.active_count(),
            lost_tracks: self.inner.lost_count(),
            uses_frames: self.uses_frames(),
            config: self.config(),
        }
    }

    /// Number of camera frames since creation or the last [`Tracker::reset`], with those of [`Tracker::skip_frames`].
    pub fn frame_id(&self) -> u64 {
        self.inner.frame_id()
    }

    /// Number of currently active confirmed tracks.
    pub fn active_tracks(&self) -> usize {
        self.inner.active_count()
    }

    /// Number of currently coasting lost tracks in the recovery buffer.
    pub fn lost_tracks(&self) -> usize {
        self.inner.lost_count()
    }

    fn class_name(&self, class_id: u32) -> String {
        self.configured_classes
            .get(class_id as usize)
            .filter(|s| !s.is_empty())
            .or_else(|| self.seen_names.get(&class_id))
            .cloned()
            .unwrap_or_else(|| format!("class{class_id}"))
    }
}

fn detections(boxes: &[TrackInputBox]) -> Vec<Detection> {
    boxes
        .iter()
        .map(|b| Detection { bbox: Xyxy::new(b.x1, b.y1, b.x2, b.y2), score: b.score, class: b.class })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn options_defaults_and_ergonomic_threshold_resolution() {
        let def = TrackerOptions::default().to_track_config().unwrap();
        assert_eq!(def, TrackConfig::default());

        // Raising high_thresh without setting new_track_thresh raises new_track_thresh to match.
        let hi = TrackerOptions { high_thresh: 0.75, ..Default::default() }.to_track_config().unwrap();
        assert_eq!((hi.low_thresh, hi.high_thresh, hi.new_track_thresh), (0.1, 0.75, 0.75));

        // Lowering high_thresh below 0.1 without setting low_thresh lowers low_thresh to match.
        let lo = TrackerOptions { high_thresh: 0.05, ..Default::default() }.to_track_config().unwrap();
        assert_eq!((lo.low_thresh, lo.high_thresh, lo.new_track_thresh), (0.05, 0.05, 0.6));

        // Explicit conflicting bounds are still rejected.
        for bad in [
            TrackerOptions { high_thresh: 0.5, new_track_thresh: Some(0.4), ..Default::default() },
            TrackerOptions { high_thresh: 0.5, low_thresh: Some(0.6), ..Default::default() },
            TrackerOptions { min_hits: 0, ..Default::default() },
        ] {
            assert!(bad.to_track_config().is_err());
        }
    }
}
