//! OC-SORT ([`OcSortTracker`]): a SORT that trusts observations over its own predictions
//! (Cao et al., CVPR 2023, <https://arxiv.org/abs/2203.14360>).
//!
//! - **Momentum** (OCM): a pair costs less when it keeps the direction in which the track has been observed to move.
//! - **Recovery** (OCR): tracks and detections that are left are matched again by the track's last observed box.
//! - **Re-update** (ORU): a track found after a gap runs its filter again over the straight line between the two
//!   observations, which removes the drift of the frames it was not seen in.

use std::collections::VecDeque;
use std::f64::consts::{FRAC_PI_2, PI};

use serde::{Deserialize, Serialize};

use crate::error::Result;
use crate::nms::Detection;
use crate::tile::check_unit;

use super::assign::solve;
use super::frame::FrameContext;
use super::gmc::{AffineWarp, CameraMotion, GmcMethod, warp_tracks};
use super::kalman::{BoxFilter, KalmanSort, Warp};
use super::shape::{Candidate, Shape, canonical};
use super::store::{MOST_STEPS, Memory, Track, TrackState, TrackStore};
use super::{CoastingTrack, TrackConfig, TrackedDetection};

/// Settings for [`OcSortTracker`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct OcSortConfig {
    /// The thresholds shared with ByteTrack. `match_iou` also applies to recovery (the paper uses `0.3`).
    /// `low_thresh` and `second_match_iou` count only with `use_low_scores`, and `tentative_match_iou` never, since
    /// tentative tracks compete with all others.
    pub track: TrackConfig,
    /// Frames over which the direction of motion is measured. Default `3`.
    pub delta_t: u32,
    /// Weight of the direction in the matching cost. `0.0` leaves plain IoU. Default `0.2`.
    pub inertia: f32,
    /// Match the tracks that are left to low-confidence detections before recovery. Unlike ByteTrack's second stage,
    /// this includes lost and tentative tracks, as in the authors' code. Default `false`.
    pub use_low_scores: bool,
    /// How to find camera motion when a frame comes with pixels. Default [`GmcMethod::None`], as in the paper.
    pub gmc: GmcMethod,
}

impl Default for OcSortConfig {
    fn default() -> Self {
        OcSortConfig {
            track: TrackConfig::default(),
            delta_t: 3,
            inertia: 0.2,
            use_low_scores: false,
            gmc: GmcMethod::None,
        }
    }
}

impl OcSortConfig {
    /// Validate all thresholds.
    pub fn validate(&self) -> Result<()> {
        self.track.validate()?;
        check_unit("track inertia", self.inertia, true)?;
        config_error_if!(
            !(1..=1000).contains(&self.delta_t),
            "track delta_t must be from 1 to 1000, got {}",
            self.delta_t
        );
        Ok(())
    }

    pub(super) fn uses_pixels(&self) -> bool {
        self.gmc != GmcMethod::None
    }
}

/// What a track was seen to do.
#[derive(Clone, Debug)]
pub(crate) struct Observations<F: BoxFilter> {
    /// Described as the filter was when the track was matched.
    last: F::Shape,
    /// Observed boxes and the track's age at each, oldest first. Goes back `delta_t` frames.
    recent: VecDeque<(u32, F::Shape)>,
    /// Unit vector of the observed motion.
    direction: Option<[f64; 2]>,
    /// The filter as the last observation left it.
    filter: F,
    /// Steps that the filter took in updates without a match since then.
    steps: u64,
}

impl<F: BoxFilter + Warp> Memory<F> for Observations<F> {
    fn observed(&self) -> Option<F::Shape> {
        Some(self.last)
    }

    fn warp(&mut self, warp: &AffineWarp) {
        self.last = self.last.warp(warp);
        for (_, b) in &mut self.recent {
            *b = b.warp(warp);
        }
        self.direction =
            self.direction.and_then(|[x, y]| unit(warp.a * x + warp.b * y, warp.c * x + warp.d * y));
        self.filter.warp(warp, self.filter.bbox().angle());
    }
}

fn unit(x: f64, y: f64) -> Option<[f64; 2]> {
    let n = x.hypot(y);
    (n > 1e-6 && n.is_finite()).then_some([x / n, y / n])
}

/// The direction from the center of `a` to the center of `b`. None if they coincide.
fn heading<B: Shape>(a: &B, b: &B) -> Option<[f64; 2]> {
    let ((ax, ay), (bx, by)) = (a.center(), b.center());
    unit(bx - ax, by - ay)
}

impl<F: BoxFilter> Observations<F> {
    fn new(b: F::Shape) -> Self {
        Observations {
            last: b,
            steps: 0,
            recent: VecDeque::from([(1, b)]),
            direction: None,
            filter: F::from_bbox(b),
        }
    }

    /// Steps of the filter from the last observation to an update that stands for `frames` camera frames.
    fn steps_to(&self, frames: u64) -> u64 {
        self.steps + frames.min(MOST_STEPS)
    }

    /// The oldest box seen at most `delta_t` frames before `age`, or else the last one.
    fn before(&self, age: u32, delta_t: u32) -> &F::Shape {
        self.recent.iter().find(|(a, _)| a.saturating_add(delta_t) >= age).map_or(&self.last, |(_, b)| b)
    }
}

type OcTrack<F> = Track<F, Observations<F>>;

/// `frames` is how many camera frames this update stands for.
fn matched<F: BoxFilter + Warp>(
    t: &mut OcTrack<F>,
    det: &Candidate<F::Shape>,
    cfg: &OcSortConfig,
    frames: u64,
) {
    let seen = &mut t.memory;
    let bbox = det.bbox.described_like(&t.kalman.bbox());
    let steps = seen.steps_to(frames);
    if steps > 1 {
        // Re-update: replay the gap from the last observation along the line to this one.
        t.kalman = seen.filter.clone();
        for i in 1..=steps {
            t.kalman.predict(false);
            t.kalman.update(seen.last.between(&bbox, i as f32 / steps as f32));
        }
    } else {
        t.kalman.update(bbox);
    }
    seen.direction = heading(seen.before(t.age, cfg.delta_t), &bbox);
    (seen.last, seen.steps) = (bbox, 0);
    seen.recent.push_back((t.age, bbox));
    while seen.recent.front().is_some_and(|(a, _)| a.saturating_add(cfg.delta_t) <= t.age) {
        seen.recent.pop_front();
    }
    seen.filter = t.kalman.clone();
    t.count_match(det, cfg.track.class_aware);
    if t.state == TrackState::Lost || t.hits >= cfg.track.min_hits {
        t.state = TrackState::Tracked;
    }
}

/// Deterministic observation-centric multi-object tracker. The box of an active track is its detection's box, and
/// the filter only predicts.
#[derive(Clone, Debug)]
pub struct OcSortTracker {
    pub(super) core: OcCore<KalmanSort>,
}

/// OC-SORT for any box, with the filter `F`.
#[derive(Clone, Debug)]
pub(super) struct OcCore<F: BoxFilter> {
    cfg: OcSortConfig,
    pub(super) store: TrackStore<F, Observations<F>>,
    camera: CameraMotion,
}

impl Default for OcSortTracker {
    fn default() -> Self {
        OcSortTracker::new(OcSortConfig::default()).expect("default OcSortConfig is valid")
    }
}

impl OcSortTracker {
    /// Create a new tracker with validated [`OcSortConfig`].
    pub fn new(cfg: OcSortConfig) -> Result<Self> {
        cfg.validate()?;
        Ok(OcSortTracker { core: OcCore::new(cfg) })
    }

    /// The tracker's configuration.
    pub fn config(&self) -> &OcSortConfig {
        &self.core.cfg
    }

    /// Whether [`FrameContext::with_image`] would change the result.
    pub fn uses_pixels(&self) -> bool {
        self.core.cfg.uses_pixels()
    }

    super::tracker_accessors!(core.store);

    /// Clear all tracks and the last frame, and reset the frame and track ID counters.
    pub fn reset(&mut self) {
        self.core.reset();
    }

    /// Process one frame's detections without pixels, so without camera motion compensation.
    pub fn update(&mut self, detections: &[Detection]) -> Vec<TrackedDetection> {
        self.step(detections, &FrameContext::new())
    }

    /// Process one frame's detections and what else is known about the frame. Returns active confirmed tracks sorted
    /// by ascending `track_id`. On an error the tracker is unchanged. Embeddings are not used.
    pub fn update_with(
        &mut self,
        detections: &[Detection],
        frame: &FrameContext<'_>,
    ) -> Result<Vec<TrackedDetection>> {
        frame.check(detections.len())?;
        Ok(self.step(detections, frame))
    }

    fn step(&mut self, detections: &[Detection], frame: &FrameContext<'_>) -> Vec<TrackedDetection> {
        self.core.step(detections.iter().enumerate().map(Candidate::<crate::Xyxy>::new), frame);
        self.active_tracks()
    }
}

impl<F: BoxFilter + Warp> OcCore<F> {
    /// `cfg` must be valid.
    pub(super) fn new(cfg: OcSortConfig) -> Self {
        OcCore { cfg, store: TrackStore::new(), camera: CameraMotion::new() }
    }

    pub(super) fn reset(&mut self) {
        self.store.reset();
        self.camera.reset();
    }

    pub(super) fn step(
        &mut self,
        found: impl Iterator<Item = Candidate<F::Shape>>,
        frame: &FrameContext<'_>,
    ) {
        let cfg = &self.cfg;
        let shared = &cfg.track;
        let floor = if cfg.use_low_scores { shared.low_thresh } else { shared.high_thresh };
        let dets = canonical(found, floor);
        let (high, low) = dets.split_at(dets.partition_point(|d| d.score >= shared.high_thresh));

        self.store.advance();
        let warp = self.camera.follow(cfg.gmc, frame, &dets);
        warp_tracks(&mut self.store, &warp);

        let mut pool: Vec<OcTrack<F>> = Vec::with_capacity(self.store.tracked.len() + self.store.lost.len());
        pool.append(&mut self.store.tracked);
        pool.append(&mut self.store.lost);
        pool.append(&mut self.store.tentative);
        pool.sort_unstable_by_key(|t| t.id);

        let first = associate_by_direction(&pool, high, cfg);
        let mut found: Vec<Option<&Candidate<F::Shape>>> =
            first.by_track.iter().map(|m| m.map(|i| &high[i])).collect();
        // Before recovery, as in the authors' code. The other order changed the ID switches by less than 1% on
        // synthetic scenes.
        if !low.is_empty() {
            by_iou(&pool, &mut found, low, shared.second_match_iou, shared.class_aware, |t| t.kalman.bbox());
        }
        // Recovery.
        let left: Vec<Candidate<F::Shape>> =
            high.iter().zip(&first.det_used).filter(|(_, used)| !**used).map(|(d, _)| *d).collect();
        let used = by_iou(&pool, &mut found, &left, shared.match_iou, shared.class_aware, |t| t.memory.last);

        for (mut t, det) in pool.into_iter().zip(found) {
            if let Some(det) = det {
                matched(&mut t, det, cfg, self.store.frames);
            } else if t.state == TrackState::Tentative {
                continue;
            } else {
                // However long a pause was, the next update can still find a track that was active before it.
                let was_active = t.time_since_update == 0 && shared.track_buffer > 0;
                t.state = TrackState::Lost;
                t.memory.steps = t.memory.steps_to(self.store.frames);
                if !t.miss(self.store.frames, shared.track_buffer) && !was_active {
                    continue;
                }
            }
            match t.state {
                TrackState::Tentative => self.store.tentative.push(t),
                TrackState::Tracked => self.store.tracked.push(t),
                TrackState::Lost => self.store.lost.push(t),
            }
        }
        for (det, used) in left.iter().zip(used) {
            if !used && det.score >= shared.new_track_thresh {
                self.store.spawn(det, shared.min_hits, Observations::new(det.bbox));
            }
        }
        self.store.sort();
    }
}

/// Matches predicted boxes to detections by IoU and by how well each pair keeps the track's direction.
fn associate_by_direction<F: BoxFilter>(
    tracks: &[OcTrack<F>],
    dets: &[Candidate<F::Shape>],
    cfg: &OcSortConfig,
) -> super::assign::Association {
    let (least, weight) = (cfg.track.match_iou, cfg.inertia as f64);
    let gate = F::Shape::gate(least);
    solve(tracks.len(), dets.len(), |ti, edges| {
        let t = &tracks[ti];
        let (tb, from) = (t.kalman.bbox(), t.memory.before(t.age, cfg.delta_t));
        for (di, det) in dets.iter().enumerate() {
            if cfg.track.class_aware && t.class_id != det.class {
                continue;
            }
            let Some(iou) = tb.overlap(&det.bbox, gate).filter(|iou| *iou >= least) else { continue };
            let mut cost = 1.0 - iou as f64;
            if weight > 0.0
                && let (Some(a), Some(b)) = (t.memory.direction, heading(from, &det.bbox))
            {
                let angle = (a[0] * b[0] + a[1] * b[1]).clamp(-1.0, 1.0).acos();
                cost -= weight * det.score as f64 * (FRAC_PI_2 - angle) / PI;
            }
            edges.allow(di, cost);
        }
    })
}

/// Matches the tracks that have found nothing to `dets` by IoU with `box_of`, and returns which of `dets` were taken.
fn by_iou<'d, F: BoxFilter>(
    pool: &[OcTrack<F>],
    found: &mut [Option<&'d Candidate<F::Shape>>],
    dets: &'d [Candidate<F::Shape>],
    least: f32,
    class_aware: bool,
    box_of: impl Fn(&OcTrack<F>) -> F::Shape,
) -> Vec<bool> {
    let gate = F::Shape::gate(least);
    let left: Vec<usize> = (0..pool.len()).filter(|&i| found[i].is_none()).collect();
    let got = solve(left.len(), dets.len(), |li, edges| {
        let t = &pool[left[li]];
        let tb = box_of(t);
        for (di, det) in dets.iter().enumerate() {
            if class_aware && t.class_id != det.class {
                continue;
            }
            let Some(iou) = tb.overlap(&det.bbox, gate) else { continue };
            if iou >= least {
                edges.allow(di, 1.0 - iou as f64);
            }
        }
    });
    for (&i, m) in left.iter().zip(&got.by_track) {
        if let Some(di) = *m {
            found[i] = Some(&dets[di]);
        }
    }
    got.det_used
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::det;

    #[test]
    fn every_pause_in_a_gap_is_replayed_with_a_limit() {
        let track = TrackConfig { track_buffer: u32::MAX, ..Default::default() };
        let mut tracker = OcSortTracker::new(OcSortConfig { track, ..Default::default() }).unwrap();
        tracker.update(&[det(0., 0., 30., 30., 0.9, 0)]);
        let mut steps = 0;
        for (skipped, more) in
            [(0, 1), (4, 5), (998, 999), (999, 1000), (1000, 1000), (u32::MAX - 9999, 1000), (0, 1)]
        {
            tracker.skip_frames(skipped);
            tracker.update(&[]);
            steps += more;
            assert_eq!(tracker.core.store.lost[0].memory.steps_to(1), steps + 1, "{skipped}");
        }
    }
}
