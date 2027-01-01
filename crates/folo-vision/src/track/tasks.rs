//! Tracking of objects that carry more than a box, such as a mask ([`TrackedSegment`]) or keypoints ([`TrackedPose`]).

use serde::{Deserialize, Serialize};

use crate::boxes::Xyxy;
use crate::error::Result;
use crate::nms::Detection;
use crate::pose::PoseDetection;
use crate::segment::SegDetection;

use super::kalman::BoxFilter;
use super::store::{Memory, TrackStore};
use super::{FrameContext, MultiObjectTracker, TrackedDetection};

/// An object that [`MultiObjectTracker::update_objects`] can follow by its box.
pub trait Trackable {
    /// Box, score and class.
    fn detection(&self) -> Detection;
}

impl Trackable for Detection {
    fn detection(&self) -> Detection {
        *self
    }
}

impl Trackable for SegDetection {
    fn detection(&self) -> Detection {
        self.detection
    }
}

impl Trackable for PoseDetection {
    fn detection(&self) -> Detection {
        self.detection
    }
}

impl<T: Trackable + ?Sized> Trackable for &T {
    fn detection(&self) -> Detection {
        (**self).detection()
    }
}

/// An active track and the object it was matched to in this frame.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Tracked<T> {
    /// The track. Its box may be smoothed, unlike the box in `object`.
    pub track: TrackedDetection,
    /// Velocity of the center `(vx, vy)` in pixels per frame.
    pub velocity: (f32, f32),
    /// The object as it was detected, with its mask, keypoints or whatever else it carries.
    pub object: T,
}

/// A tracked object with its mask.
pub type TrackedSegment = Tracked<SegDetection>;

/// A tracked object with its keypoints.
pub type TrackedPose = Tracked<PoseDetection>;

impl<F: BoxFilter<Shape = Xyxy>, M: Memory<F>> TrackStore<F, M> {
    /// Moves the object of each active track out of `objects`, which are in the order of the tracker's input.
    fn gather<T>(&self, mut objects: Vec<Option<T>>) -> Vec<Tracked<T>> {
        let tracks = self.tracked.iter().filter_map(|t| {
            let object = objects[t.source].take()?;
            Some(Tracked { track: t.to_detection(), velocity: t.kalman.velocity(), object })
        });
        tracks.collect()
    }
}

impl MultiObjectTracker {
    /// [`Self::update_with`] for objects that carry more than a box. Each active track comes with its object of this
    /// frame, sorted by ascending `track_id`. Objects are matched by box, score, class and what `frame` adds, so the
    /// tracks are those that the boxes alone would give.
    ///
    /// Objects are moved, never copied, and those without an active track are dropped. Pass references to keep them.
    /// A track that is not matched in a frame keeps only its box ([`Self::coasting_tracks`]), and has an object again
    /// once it is found.
    ///
    /// ```
    /// use folo_vision::pose::{Keypoint, PoseDetection};
    /// use folo_vision::track::{FrameContext, MultiObjectTracker, TrackerKind};
    /// use folo_vision::{Detection, Xyxy};
    ///
    /// let mut tracker = MultiObjectTracker::new(TrackerKind::OcSort)?;
    /// for x in [10.0, 14.0, 18.0] {
    ///     let detection = Detection { bbox: Xyxy::new(x, 20.0, x + 40.0, 100.0), score: 0.9, class: 0 };
    ///     let nose = Keypoint { x: x + 20.0, y: 30.0, score: 0.8 };
    ///     let people = vec![PoseDetection { detection, keypoints: vec![nose] }];
    ///     let tracked = tracker.update_objects(&people, &FrameContext::new())?;
    ///     assert_eq!((tracked[0].track.track_id, tracked[0].object.keypoints[0]), (1, nose));
    /// }
    /// # Ok::<(), folo_vision::Error>(())
    /// ```
    pub fn update_objects<T: Trackable>(
        &mut self,
        objects: impl IntoIterator<Item = T>,
        frame: &FrameContext<'_>,
    ) -> Result<Vec<Tracked<T>>> {
        let objects: Vec<Option<T>> = objects.into_iter().map(Some).collect();
        let detections: Vec<Detection> = objects.iter().flatten().map(T::detection).collect();
        self.update_with(&detections, frame)?;
        Ok(match self {
            MultiObjectTracker::ByteTrack(t) => t.store.gather(objects),
            MultiObjectTracker::BotSort(t) => t.core.store.gather(objects),
            MultiObjectTracker::OcSort(t) => t.core.store.gather(objects),
        })
    }

    /// [`Self::update_objects`] for segmentation: tracks that keep the mask of this frame.
    pub fn update_segments(
        &mut self,
        segments: Vec<SegDetection>,
        frame: &FrameContext<'_>,
    ) -> Result<Vec<TrackedSegment>> {
        self.update_objects(segments, frame)
    }

    /// [`Self::update_objects`] for pose estimation: tracks that keep the keypoints of this frame.
    /// [`PoseSmoother`](super::PoseSmoother) steadies them.
    pub fn update_poses(
        &mut self,
        poses: Vec<PoseDetection>,
        frame: &FrameContext<'_>,
    ) -> Result<Vec<TrackedPose>> {
        self.update_objects(poses, frame)
    }
}
