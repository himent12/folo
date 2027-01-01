//! Tracking of rotated boxes ([`ObbTracker`]).

use crate::error::Result;
use crate::obb::{ObbBox, ObbDetection};

use super::botsort::BotCore;
use super::gaussian::Gaussian;
use super::kalman::{KalmanLongBox, KalmanLongSort, KalmanTurnedXywh};
use super::ocsort::OcCore;
use super::shape::{Candidate, canonical};
use super::store::TrackStore;
use super::turned::Turning;
use super::{CoastingTrack, FrameContext, TrackConfig, TrackedDetection, TrackerConfig, TrackerKind};

/// An active track of an [`ObbTracker`]. The box is described the same way from frame to frame: `w` stays on the side
/// it began on, the long one, and `angle` is in `[-π/2, π/2)`, since a box looks the same after half a turn. The sides
/// can only change places when a box turns by over 45° more in a frame than its track expects, or when its lengths
/// change a lot. The longer the box, the more it takes.
pub type TrackedObb = TrackedDetection<ObbBox>;

/// Follows rotated boxes with any of the algorithms of [`super::MultiObjectTracker`] and the same settings.
///
/// Boxes are matched by ProbIoU in place of the IoU, so ships side by side stay apart although their upright boxes
/// overlap, and all thresholds on the IoU apply to it. It is [`probiou`](crate::obb::probiou) without the constant for
/// gradients, so equal boxes have exactly 1. Each track's filter follows the angle too. It does not matter how the
/// detector describes a box: turned by 180°, or by 90° with the sides swapped, it is the same box. Boxes with a side
/// below a thousandth of a pixel are ignored.
///
/// Below 4096 radians, the `f32` value nearest to a quarter turn counts as exactly that. Larger angles are too coarse
/// for it and keep the direction they have, so bring a rotation that adds up over time back to one turn before you make
/// it an `f32`.
///
/// ```
/// use folo_vision::obb::{ObbBox, ObbDetection};
/// use folo_vision::track::{ObbTracker, TrackerKind};
///
/// let mut tracker = ObbTracker::new(TrackerKind::ByteTrack)?;
/// for (x, angle) in [(100.0, 0.7), (104.0, 0.75), (108.0, 0.8 - std::f32::consts::PI)] {
///     let ship = ObbDetection { bbox: ObbBox::new(x, 60.0, 90.0, 20.0, angle), score: 0.9, class: 0 };
///     let tracks = tracker.update(&[ship]);
///     assert_eq!(tracks[0].track_id, 1);
///     assert!((tracks[0].bbox.angle - angle.rem_euclid(std::f32::consts::PI)).abs() < 0.05);
/// }
/// # Ok::<(), folo_vision::Error>(())
/// ```
#[derive(Clone, Debug)]
pub struct ObbTracker {
    cfg: TrackerConfig,
    core: Core,
}

#[derive(Clone, Debug)]
enum Core {
    Byte(TrackStore<Turning<KalmanLongBox>>),
    Bot(Box<BotCore<Turning<KalmanTurnedXywh>>>),
    Oc(Box<OcCore<Turning<KalmanLongSort>>>),
}

/// Runs `$body` with the tracker's [`TrackStore`] as `$s`.
macro_rules! with_store {
    ($self:expr, $s:ident => $body:expr) => {
        match $self {
            Core::Byte($s) => $body,
            Core::Bot(c) => {
                let $s = &c.store;
                $body
            }
            Core::Oc(c) => {
                let $s = &c.store;
                $body
            }
        }
    };
}

impl ObbTracker {
    /// Create a tracker from a [`TrackerKind`] or a validated [`TrackerConfig`].
    pub fn new(cfg: impl Into<TrackerConfig>) -> Result<Self> {
        let cfg = cfg.into();
        cfg.validate()?;
        let core = match &cfg {
            TrackerConfig::ByteTrack(_) => Core::Byte(TrackStore::new()),
            TrackerConfig::BotSort(c) => Core::Bot(Box::new(BotCore::new(c.clone()))),
            TrackerConfig::OcSort(c) => Core::Oc(Box::new(OcCore::new(c.clone()))),
        };
        Ok(ObbTracker { cfg, core })
    }

    /// Which algorithm this uses.
    pub fn kind(&self) -> TrackerKind {
        self.cfg.kind()
    }

    /// The tracker's configuration.
    pub fn config(&self) -> &TrackerConfig {
        &self.cfg
    }

    /// The thresholds that every tracker has.
    pub fn shared_config(&self) -> &TrackConfig {
        self.cfg.shared()
    }

    /// Whether [`FrameContext::with_image`] would change the result. If not, there is no need to keep the pixels.
    pub fn uses_pixels(&self) -> bool {
        self.cfg.uses_pixels()
    }

    /// Process one frame's detections and return active confirmed tracks sorted by ascending `track_id`.
    pub fn update(&mut self, detections: &[ObbDetection]) -> Vec<TrackedObb> {
        self.step(detections, &FrameContext::new())
    }

    /// [`Self::update`] with what else is known about the frame. ByteTrack uses only the detections. On an error the
    /// tracker is unchanged.
    pub fn update_with(
        &mut self,
        detections: &[ObbDetection],
        frame: &FrameContext<'_>,
    ) -> Result<Vec<TrackedObb>> {
        frame.check(detections.len())?;
        Ok(self.step(detections, frame))
    }

    fn step(&mut self, detections: &[ObbDetection], frame: &FrameContext<'_>) -> Vec<TrackedObb> {
        let found = detections.iter().enumerate().map(Candidate::<Gaussian>::turned);
        match &mut self.core {
            Core::Byte(store) => {
                let cfg = self.cfg.shared();
                store.advance();
                store.two_stage(cfg, canonical(found, cfg.low_thresh), cfg);
            }
            Core::Bot(core) => core.step(found, frame),
            Core::Oc(core) => core.step(found, frame),
        }
        self.active_tracks()
    }

    /// Notes that `frames` camera frames passed without a detection. See [`ByteTracker::skip_frames`](super::ByteTracker::skip_frames).
    pub fn skip_frames(&mut self, frames: u32) {
        match &mut self.core {
            Core::Byte(store) => store.skip(frames),
            Core::Bot(core) => core.store.skip(frames),
            Core::Oc(core) => core.store.skip(frames),
        }
    }

    /// Clear all tracks and the last frame, and reset the frame and track ID counters.
    pub fn reset(&mut self) {
        match &mut self.core {
            Core::Byte(store) => store.reset(),
            Core::Bot(core) => core.reset(),
            Core::Oc(core) => core.reset(),
        }
    }

    /// Number of camera frames since creation or the last [`Self::reset`], with those of [`Self::skip_frames`].
    pub fn frame_id(&self) -> u64 {
        with_store!(&self.core, s => s.frame_id)
    }

    /// Number of currently active confirmed tracks.
    pub fn active_count(&self) -> usize {
        with_store!(&self.core, s => s.tracked.len())
    }

    /// Number of currently coasting lost tracks in the recovery buffer.
    pub fn lost_count(&self) -> usize {
        with_store!(&self.core, s => s.lost.len())
    }

    /// Active confirmed tracks sorted by ascending `track_id`.
    pub fn active_tracks(&self) -> Vec<TrackedObb> {
        with_store!(&self.core, s => s.active_tracks())
    }

    /// For each of [`Self::active_tracks`], the index of its detection in the last frame's input.
    pub fn active_sources(&self) -> Vec<usize> {
        with_store!(&self.core, s => s.active_sources())
    }

    /// Coasting (occluded or unmatched) confirmed tracks sorted by ascending `track_id`.
    pub fn coasting_tracks(&self) -> Vec<CoastingTrack<ObbBox>> {
        with_store!(&self.core, s => s.coasting_tracks())
    }

    /// Center velocity `(vx, vy)` in pixels per camera frame of an active or coasting track.
    pub fn track_velocity(&self, track_id: u64) -> Option<(f32, f32)> {
        with_store!(&self.core, s => s.track_velocity(track_id))
    }

    /// Boxes `steps` camera frames ahead at a constant velocity and rate of turn, sorted by ascending `track_id`. The tracker
    /// does not change.
    pub fn forecast(&self, steps: u32, include_lost: bool) -> Vec<TrackedObb> {
        with_store!(&self.core, s => s.forecast(steps, include_lost))
    }
}
