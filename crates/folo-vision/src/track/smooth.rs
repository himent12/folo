//! Steadier keypoints of tracked people ([`PoseSmoother`]).

use crate::error::Result;

use super::TrackedPose;

/// A moving average of each track's keypoints, against the jitter of single frames. Trackers do not use it: call
/// [`Self::smooth`] on what [`update_poses`](super::MultiObjectTracker::update_poses) returns.
///
/// The average is taken in coordinates of the track's box, so keypoints do not lag behind a person who walks or a
/// camera that moves. They do lag behind limbs that move fast, more so with a higher `keep`. Each keypoint counts by
/// its score, so a hidden one that the model guesses stays near where it was last seen, relative to the box.
#[derive(Clone, Debug)]
pub struct PoseSmoother {
    keep: f32,
    last: Averages,
    next: Averages,
}

/// The averages of one frame. The buffers are kept from frame to frame.
#[derive(Clone, Debug, Default)]
struct Averages {
    /// Track ID, first keypoint and number of keypoints. In `last`, by ascending ID.
    tracks: Vec<(u64, usize, usize)>,
    /// `x` and `y` in units of the box from its center, and the weight.
    points: Vec<[f32; 3]>,
}

impl Averages {
    fn get(&self, id: u64) -> &[[f32; 3]] {
        match self.tracks.binary_search_by_key(&id, |t| t.0) {
            Ok(i) => &self.points[self.tracks[i].1..][..self.tracks[i].2],
            Err(_) => &[],
        }
    }
}

impl PoseSmoother {
    /// `keep` is the share of the average that a new frame of the same score leaves in the long run, from 0 to less
    /// than 1. 0 changes nothing, and 0.5 is a good start.
    pub fn new(keep: f32) -> Result<Self> {
        config_error_if!(
            !(0.0..1.0).contains(&keep),
            "pose smoothing must be from 0 to less than 1, got {keep}"
        );
        Ok(PoseSmoother { keep, last: Averages::default(), next: Averages::default() })
    }

    /// Forgets every track.
    pub fn reset(&mut self) {
        (self.last, self.next) = Default::default();
    }

    /// Replaces the positions of the keypoints in `poses`, all tracks of one frame, with their averages. Scores stay. A
    /// track that is not in `poses` is forgotten and starts afresh when it comes back.
    pub fn smooth(&mut self, poses: &mut [TrackedPose]) {
        if self.keep == 0.0 {
            return;
        }
        self.next.tracks.clear();
        self.next.points.clear();
        for pose in poses {
            let (b, points) = (pose.track.bbox, &mut pose.object.keypoints);
            let ((cx, cy), (w, h)) = (b.center(), (b.width().max(1.0), b.height().max(1.0)));
            let before = self.last.get(pose.track.track_id);
            self.next.tracks.push((pose.track.track_id, self.next.points.len(), points.len()));
            for (i, p) in points.iter_mut().enumerate() {
                let now = [(p.x - cx) / w, (p.y - cy) / h, p.score.max(0.0)];
                let old = before.get(i).copied().unwrap_or_default();
                let (kept, weight) = (self.keep * old[2], self.keep * old[2] + now[2]);
                let mixed = |k: usize| (kept * old[k] + now[2] * now[k]) / weight;
                let mean = [mixed(0), mixed(1), weight];
                // Without a weight or a finite position there is nothing to average.
                if kept > 0.0 && mean.iter().all(|v| v.is_finite()) {
                    (p.x, p.y) = (cx + w * mean[0], cy + h * mean[1]);
                    self.next.points.push(mean);
                } else {
                    self.next.points.push(if now.iter().all(|v| v.is_finite()) { now } else { [0.0; 3] });
                }
            }
        }
        // They are in this order already, unless the caller has sorted them otherwise.
        self.next.tracks.sort_unstable_by_key(|t| t.0);
        std::mem::swap(&mut self.last, &mut self.next);
    }
}
