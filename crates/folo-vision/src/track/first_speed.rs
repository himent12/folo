//! A speed for the tracks that ByteTrack has seen only once, when it did not see every camera frame.
//!
//! Such a track has no speed yet. After a pause of a third of a second, somebody who walks no longer overlaps their last
//! box, so they would get a new ID, again without a speed, and so on with every result.

use std::ops::RangeInclusive;

use crate::boxes::{IouKind, Xyxy, iou};

use super::kalman::{BoxFilter, SidesFilter, center_size};
use super::shape::Candidate;
use super::store::{Track, TrackStore};

/// After more skipped frames than this, the nearest box is only a guess.
const MOST_SKIPPED: u64 = 90;
/// The farthest that a center moves per camera frame, in heights of the box. At 30 frames per second, 1.5 per second.
const REACH: f64 = 0.05;
/// The height of the next box, in heights of the last one.
const HEIGHTS: RangeInclusive<f64> = 0.7..=1.43;
/// The least IoU with which an older track keeps the box that it overlaps most.
const KEPT_IOU: f32 = 0.3;

fn is_new(track: &Track) -> bool {
    track.hits == 1 && track.time_since_update == 0
}

impl TrackStore {
    /// Lets every track that was seen only once, in the last update, head for its nearest free box in `found`. It runs
    /// between [`TrackStore::begin`] and the move of the tracks. The matching then decides as always.
    pub(super) fn give_first_speed(&mut self, found: &[Candidate<Xyxy>], class_aware: bool) {
        // One of the frames is that of this update.
        let frames = self.frames;
        if !(2..=MOST_SKIPPED + 1).contains(&frames)
            || !self.tracked.iter().chain(&self.tentative).any(is_new)
        {
            return;
        }
        let fits = |track: &Track, det: &Candidate<Xyxy>| !class_aware || track.class_id == det.class;

        let mut kept = vec![false; found.len()];
        for track in self.tracked.iter().chain(&self.tentative).chain(&self.lost).filter(|t| !is_new(t)) {
            let (b, (vx, vy)) = (track.kalman.bbox(), track.kalman.velocity());
            let (dx, dy) = (vx * frames as f32, vy * frames as f32);
            let ahead = Xyxy::new(b.x1 + dx, b.y1 + dy, b.x2 + dx, b.y2 + dy);
            let best = (found.iter().enumerate())
                .filter(|(_, det)| fits(track, det))
                .map(|(k, det)| (k, iou(&ahead, &det.bbox, IouKind::Iou)))
                .max_by(|a, b| a.1.total_cmp(&b.1));
            if let Some((k, _)) = best.filter(|&(_, overlap)| overlap >= KEPT_IOU) {
                kept[k] = true;
            }
        }

        let mut new: Vec<&mut Track> =
            self.tracked.iter_mut().chain(&mut self.tentative).filter(|t| is_new(t)).collect();
        let mut pairs = Vec::new();
        for (i, track) in new.iter().enumerate() {
            let [cx, cy, _, height] = track.kalman.sides();
            let height = height.max(1.0);
            for (k, det) in found.iter().enumerate().filter(|&(k, det)| !kept[k] && fits(track, det)) {
                let [x, y, _, h] = center_size(det.bbox);
                let (dx, dy) = (x - cx, y - cy);
                let distance = dx.hypot(dy) / height;
                if distance <= REACH * frames as f64 && HEIGHTS.contains(&(h / height)) {
                    pairs.push((distance, i, k, [dx, dy]));
                }
            }
        }
        // The nearest pair first. `found` is in canonical order, so the order of the input does not matter.
        pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| (a.1, a.2).cmp(&(b.1, b.2))));
        let mut done = vec![false; new.len()];
        for (_, i, k, step) in pairs {
            if !done[i] && !kept[k] {
                (done[i], kept[k]) = (true, true);
                new[i].kalman.set_velocity(step.map(|d| d / frames as f64));
            }
        }
    }
}
