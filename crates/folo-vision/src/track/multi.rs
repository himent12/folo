//! One interface over every tracker: [`TrackerKind`], [`TrackerConfig`] and [`MultiObjectTracker`].

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};
use crate::nms::Detection;

use super::{
    BotSortConfig, BotSortTracker, ByteTracker, CoastingTrack, FrameContext, OcSortConfig, OcSortTracker,
    TrackConfig, TrackedDetection,
};

/// The tracking algorithms. As text: `bytetrack`, `botsort`, `ocsort`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TrackerKind {
    /// [`ByteTracker`]: IoU in two stages. The fastest, for a camera that stands still.
    #[default]
    ByteTrack,
    /// [`BotSortTracker`]: follows a moving camera, and can match by appearance.
    BotSort,
    /// [`OcSortTracker`]: for objects that turn, cross and disappear for a while.
    OcSort,
}

impl TrackerKind {
    /// Every kind, in the order to list them.
    pub const ALL: [TrackerKind; 3] = [TrackerKind::ByteTrack, TrackerKind::BotSort, TrackerKind::OcSort];

    /// The name that [`std::str::FromStr`] reads.
    pub const fn name(self) -> &'static str {
        match self {
            TrackerKind::ByteTrack => "bytetrack",
            TrackerKind::BotSort => "botsort",
            TrackerKind::OcSort => "ocsort",
        }
    }
}

impl std::fmt::Display for TrackerKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::str::FromStr for TrackerKind {
    type Err = Error;

    /// Ignores case, `-` and `_`, so `BoT-SORT` and `oc_sort` work.
    fn from_str(s: &str) -> Result<Self> {
        let plain: String =
            s.chars().filter(|c| !matches!(c, '-' | '_')).map(|c| c.to_ascii_lowercase()).collect();
        TrackerKind::ALL.into_iter().find(|k| k.name() == plain).ok_or_else(|| {
            Error::Config(format!("unknown tracker {s:?}, expected bytetrack, botsort or ocsort"))
        })
    }
}

/// A tracker and its settings. As JSON, the settings of the kind next to `"kind"`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum TrackerConfig {
    /// For [`ByteTracker`].
    ByteTrack(TrackConfig),
    /// For [`BotSortTracker`].
    BotSort(BotSortConfig),
    /// For [`OcSortTracker`].
    OcSort(OcSortConfig),
}

impl Default for TrackerConfig {
    fn default() -> Self {
        TrackerKind::default().into()
    }
}

impl From<TrackerKind> for TrackerConfig {
    /// The kind's default settings.
    fn from(kind: TrackerKind) -> Self {
        match kind {
            TrackerKind::ByteTrack => TrackerConfig::ByteTrack(TrackConfig::default()),
            TrackerKind::BotSort => TrackerConfig::BotSort(BotSortConfig::default()),
            TrackerKind::OcSort => TrackerConfig::OcSort(OcSortConfig::default()),
        }
    }
}

impl TrackerConfig {
    /// Which tracker this configures.
    pub fn kind(&self) -> TrackerKind {
        match self {
            TrackerConfig::ByteTrack(_) => TrackerKind::ByteTrack,
            TrackerConfig::BotSort(_) => TrackerKind::BotSort,
            TrackerConfig::OcSort(_) => TrackerKind::OcSort,
        }
    }

    /// The thresholds that every tracker has.
    pub fn shared(&self) -> &TrackConfig {
        match self {
            TrackerConfig::ByteTrack(c) => c,
            TrackerConfig::BotSort(c) => &c.track,
            TrackerConfig::OcSort(c) => &c.track,
        }
    }

    /// [`Self::shared`], to change them.
    pub fn shared_mut(&mut self) -> &mut TrackConfig {
        match self {
            TrackerConfig::ByteTrack(c) => c,
            TrackerConfig::BotSort(c) => &mut c.track,
            TrackerConfig::OcSort(c) => &mut c.track,
        }
    }

    pub(super) fn uses_pixels(&self) -> bool {
        match self {
            TrackerConfig::ByteTrack(_) => false,
            TrackerConfig::BotSort(c) => c.uses_pixels(),
            TrackerConfig::OcSort(c) => c.uses_pixels(),
        }
    }

    /// Validate all thresholds.
    pub fn validate(&self) -> Result<()> {
        match self {
            TrackerConfig::ByteTrack(c) => c.validate(),
            TrackerConfig::BotSort(c) => c.validate(),
            TrackerConfig::OcSort(c) => c.validate(),
        }
    }
}

/// Any of the trackers behind one interface.
///
/// ```
/// use folo_vision::track::{MultiObjectTracker, TrackerKind};
/// use folo_vision::{Detection, Xyxy};
///
/// for kind in TrackerKind::ALL {
///     let mut tracker = MultiObjectTracker::new(kind)?;
///     for x in [10.0, 14.0, 18.0] {
///         let bbox = Xyxy::new(x, 20.0, x + 40.0, 100.0);
///         let tracks = tracker.update(&[Detection { bbox, score: 0.9, class: 0 }]);
///         assert_eq!(tracks[0].track_id, 1);
///     }
/// }
/// # Ok::<(), folo_vision::Error>(())
/// ```
#[derive(Clone, Debug)]
pub enum MultiObjectTracker {
    /// See [`TrackerKind::ByteTrack`].
    ByteTrack(ByteTracker),
    /// See [`TrackerKind::BotSort`].
    BotSort(BotSortTracker),
    /// See [`TrackerKind::OcSort`].
    OcSort(OcSortTracker),
}

macro_rules! each {
    ($self:expr, $t:ident => $body:expr) => {
        match $self {
            MultiObjectTracker::ByteTrack($t) => $body,
            MultiObjectTracker::BotSort($t) => $body,
            MultiObjectTracker::OcSort($t) => $body,
        }
    };
}

impl MultiObjectTracker {
    /// Create a tracker from a [`TrackerKind`] or a validated [`TrackerConfig`].
    pub fn new(cfg: impl Into<TrackerConfig>) -> Result<Self> {
        Ok(match cfg.into() {
            TrackerConfig::ByteTrack(c) => MultiObjectTracker::ByteTrack(ByteTracker::new(c)?),
            TrackerConfig::BotSort(c) => MultiObjectTracker::BotSort(BotSortTracker::new(c)?),
            TrackerConfig::OcSort(c) => MultiObjectTracker::OcSort(OcSortTracker::new(c)?),
        })
    }

    /// Which tracker this is.
    pub fn kind(&self) -> TrackerKind {
        match self {
            MultiObjectTracker::ByteTrack(_) => TrackerKind::ByteTrack,
            MultiObjectTracker::BotSort(_) => TrackerKind::BotSort,
            MultiObjectTracker::OcSort(_) => TrackerKind::OcSort,
        }
    }

    /// The thresholds that every tracker has.
    pub fn shared_config(&self) -> &TrackConfig {
        match self {
            MultiObjectTracker::ByteTrack(t) => t.config(),
            MultiObjectTracker::BotSort(t) => &t.config().track,
            MultiObjectTracker::OcSort(t) => &t.config().track,
        }
    }

    /// Whether [`FrameContext::with_image`] would change the result. If not, there is no need to keep the pixels.
    pub fn uses_pixels(&self) -> bool {
        match self {
            MultiObjectTracker::ByteTrack(_) => false,
            MultiObjectTracker::BotSort(t) => t.uses_pixels(),
            MultiObjectTracker::OcSort(t) => t.uses_pixels(),
        }
    }

    /// Process one frame's detections and return active confirmed tracks sorted by ascending `track_id`.
    pub fn update(&mut self, detections: &[Detection]) -> Vec<TrackedDetection> {
        each!(self, t => t.update(detections))
    }

    /// [`Self::update`] with what else is known about the frame. [`ByteTracker`] uses only the detections. On an error
    /// the tracker is unchanged.
    pub fn update_with(
        &mut self,
        detections: &[Detection],
        frame: &FrameContext<'_>,
    ) -> Result<Vec<TrackedDetection>> {
        match self {
            MultiObjectTracker::ByteTrack(t) => {
                frame.check(detections.len())?;
                Ok(t.update(detections))
            }
            MultiObjectTracker::BotSort(t) => t.update_with(detections, frame),
            MultiObjectTracker::OcSort(t) => t.update_with(detections, frame),
        }
    }

    /// Notes that `frames` camera frames passed without a detection. See [`ByteTracker::skip_frames`].
    pub fn skip_frames(&mut self, frames: u32) {
        each!(self, t => t.skip_frames(frames))
    }

    /// Clear all tracks and reset the frame and track ID counters.
    pub fn reset(&mut self) {
        each!(self, t => t.reset())
    }

    /// Number of camera frames since creation or the last [`Self::reset`], with those of [`Self::skip_frames`].
    pub fn frame_id(&self) -> u64 {
        each!(self, t => t.frame_id())
    }

    /// Number of currently active confirmed tracks.
    pub fn active_count(&self) -> usize {
        each!(self, t => t.active_count())
    }

    /// Number of currently coasting lost tracks in the recovery buffer.
    pub fn lost_count(&self) -> usize {
        each!(self, t => t.lost_count())
    }

    /// Active confirmed tracks sorted by ascending `track_id`.
    pub fn active_tracks(&self) -> Vec<TrackedDetection> {
        each!(self, t => t.active_tracks())
    }

    /// For each of [`Self::active_tracks`], the index of its detection in the last frame's input.
    pub fn active_sources(&self) -> Vec<usize> {
        each!(self, t => t.active_sources())
    }

    /// Coasting (occluded or unmatched) confirmed tracks sorted by ascending `track_id`.
    pub fn coasting_tracks(&self) -> Vec<CoastingTrack> {
        each!(self, t => t.coasting_tracks())
    }

    /// Center velocity `(vx, vy)` in pixels per camera frame of an active or coasting track.
    pub fn track_velocity(&self, track_id: u64) -> Option<(f32, f32)> {
        each!(self, t => t.track_velocity(track_id))
    }

    /// Constant-velocity boxes `steps` camera frames ahead, sorted by ascending `track_id`. The tracker does not change.
    pub fn forecast(&self, steps: u32, include_lost: bool) -> Vec<TrackedDetection> {
        each!(self, t => t.forecast(steps, include_lost))
    }
}
