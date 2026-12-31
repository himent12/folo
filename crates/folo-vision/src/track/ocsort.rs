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

use crate::boxes::{IouKind, Xyxy, iou as box_iou};
use crate::error::Result;
use crate::nms::Detection;
use crate::tile::check_unit;

use super::assign::{disjoint, solve};
use super::frame::FrameContext;
use super::gmc::{AffineWarp, CameraMotion, GmcMethod, warp_tracks};
use super::kalman::{BoxFilter, KalmanSort, Warp};
use super::store::{Memory, Track, TrackState, TrackStore, canonical};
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
}

/// What a track was seen to do.
#[derive(Clone, Debug)]
pub(crate) struct Observations {
    last: Xyxy,
    /// Observed boxes and the track's age at each, oldest first. Goes back `delta_t` frames.
    recent: VecDeque<(u32, Xyxy)>,
    /// Unit vector of the observed motion.
    direction: Option<[f64; 2]>,
    /// The filter as the last observation left it.
    filter: KalmanSort,
}

impl Memory for Observations {
    fn observed(&self) -> Option<Xyxy> {
        Some(self.last)
    }

    fn warp(&mut self, warp: &AffineWarp) {
        self.last = warp.apply_box(&self.last);
        for (_, b) in &mut self.recent {
            *b = warp.apply_box(b);
        }
        self.direction =
            self.direction.and_then(|[x, y]| unit(warp.a * x + warp.b * y, warp.c * x + warp.d * y));
        self.filter.warp(warp);
    }
}

fn unit(x: f64, y: f64) -> Option<[f64; 2]> {
    let n = x.hypot(y);
    (n > 1e-6 && n.is_finite()).then_some([x / n, y / n])
}

/// The direction from the center of `a` to the center of `b`. None if they coincide.
fn heading(a: &Xyxy, b: &Xyxy) -> Option<[f64; 2]> {
    let ((ax, ay), (bx, by)) = (a.center(), b.center());
    unit(bx as f64 - ax as f64, by as f64 - ay as f64)
}

impl Observations {
    fn new(b: Xyxy) -> Self {
        Observations {
            last: b,
            recent: VecDeque::from([(1, b)]),
            direction: None,
            filter: KalmanSort::from_bbox(b),
        }
    }

    /// The oldest box seen at most `delta_t` frames before `age`, or else the last one.
    fn before(&self, age: u32, delta_t: u32) -> &Xyxy {
        self.recent.iter().find(|(a, _)| a + delta_t >= age).map_or(&self.last, |(_, b)| b)
    }
}

type OcTrack = Track<KalmanSort, Observations>;

fn matched(t: &mut OcTrack, det: &Detection, cfg: &OcSortConfig) {
    let seen = &mut t.memory;
    if t.time_since_update > 0 {
        // Re-update: replay the gap from the last observation along the line to this one.
        let (from, to) = (seen.last.to_array(), det.bbox.to_array());
        let steps = t.time_since_update + 1;
        t.kalman = seen.filter;
        for i in 1..=steps {
            let part = i as f32 / steps as f32;
            t.kalman.predict(false);
            t.kalman.update(Xyxy::from_array(std::array::from_fn(|k| from[k] + part * (to[k] - from[k]))));
        }
    } else {
        t.kalman.update(det.bbox);
    }
    seen.direction = heading(seen.before(t.age, cfg.delta_t), &det.bbox);
    seen.last = det.bbox;
    seen.recent.push_back((t.age, det.bbox));
    while seen.recent.front().is_some_and(|(a, _)| a + cfg.delta_t <= t.age) {
        seen.recent.pop_front();
    }
    seen.filter = t.kalman;
    t.count_match(det, cfg.track.class_aware);
    if t.state == TrackState::Lost || t.hits >= cfg.track.min_hits {
        t.state = TrackState::Tracked;
    }
}

/// Deterministic observation-centric multi-object tracker. The box of an active track is its detection's box, and
/// the filter only predicts.
#[derive(Clone, Debug)]
pub struct OcSortTracker {
    cfg: OcSortConfig,
    store: TrackStore<KalmanSort, Observations>,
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
        Ok(OcSortTracker { cfg, store: TrackStore::new(), camera: CameraMotion::new() })
    }

    /// The tracker's configuration.
    pub fn config(&self) -> &OcSortConfig {
        &self.cfg
    }

    /// Whether [`FrameContext::with_image`] would change the result.
    pub fn uses_pixels(&self) -> bool {
        self.cfg.gmc != GmcMethod::None
    }

    super::tracker_accessors!();

    /// Clear all tracks and the last frame, and reset the frame and track ID counters.
    pub fn reset(&mut self) {
        self.store.reset();
        self.camera.reset();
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
        let cfg = &self.cfg;
        let shared = &cfg.track;
        self.store.frame_id += 1;
        let floor = if cfg.use_low_scores { shared.low_thresh } else { shared.high_thresh };
        let dets: Vec<Detection> = canonical(detections, floor).into_iter().map(|(d, _)| d).collect();
        let (high, low) = dets.split_at(dets.partition_point(|d| d.score >= shared.high_thresh));

        for t in self.store.iter_mut() {
            t.age += 1;
            t.kalman.predict(t.time_since_update > 0);
        }
        let warp = self.camera.follow(cfg.gmc, frame, &dets);
        warp_tracks(&mut self.store, &warp);

        let mut pool: Vec<OcTrack> = Vec::with_capacity(self.store.tracked.len() + self.store.lost.len());
        pool.append(&mut self.store.tracked);
        pool.append(&mut self.store.lost);
        pool.append(&mut self.store.tentative);
        pool.sort_unstable_by_key(|t| t.id);

        let first = associate_by_direction(&pool, high, cfg);
        let mut found: Vec<Option<&Detection>> = first.by_track.iter().map(|m| m.map(|i| &high[i])).collect();
        // Before recovery, as in the authors' code. The other order changed the ID switches by less than 1% on
        // synthetic scenes.
        if !low.is_empty() {
            by_iou(&pool, &mut found, low, shared.second_match_iou, shared.class_aware, |t| t.kalman.bbox());
        }
        // Recovery.
        let left: Vec<Detection> =
            high.iter().zip(&first.det_used).filter(|(_, used)| !**used).map(|(d, _)| *d).collect();
        let used = by_iou(&pool, &mut found, &left, shared.match_iou, shared.class_aware, |t| t.memory.last);

        for (mut t, det) in pool.into_iter().zip(found) {
            if let Some(det) = det {
                matched(&mut t, det, cfg);
            } else if t.state == TrackState::Tentative {
                continue;
            } else {
                t.state = TrackState::Lost;
                t.time_since_update += 1;
                if t.time_since_update > shared.track_buffer {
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
        self.store.active_tracks()
    }
}

/// Matches predicted boxes to detections by IoU and by how well each pair keeps the track's direction.
fn associate_by_direction(
    tracks: &[OcTrack],
    dets: &[Detection],
    cfg: &OcSortConfig,
) -> super::assign::Association {
    let (least, weight) = (cfg.track.match_iou, cfg.inertia as f64);
    solve(tracks.len(), dets.len(), |ti, edges| {
        let t = &tracks[ti];
        let (tb, from) = (t.kalman.bbox(), t.memory.before(t.age, cfg.delta_t));
        for (di, det) in dets.iter().enumerate() {
            if cfg.track.class_aware && t.class_id != det.class || least > 0.0 && disjoint(&tb, &det.bbox) {
                continue;
            }
            let iou = box_iou(&tb, &det.bbox, IouKind::Iou);
            if iou < least {
                continue;
            }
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
fn by_iou<'d>(
    pool: &[OcTrack],
    found: &mut [Option<&'d Detection>],
    dets: &'d [Detection],
    least: f32,
    class_aware: bool,
    box_of: impl Fn(&OcTrack) -> Xyxy,
) -> Vec<bool> {
    let left: Vec<usize> = (0..pool.len()).filter(|&i| found[i].is_none()).collect();
    let got = solve(left.len(), dets.len(), |li, edges| {
        let t = &pool[left[li]];
        let tb = box_of(t);
        for (di, det) in dets.iter().enumerate() {
            if class_aware && t.class_id != det.class || least > 0.0 && disjoint(&tb, &det.bbox) {
                continue;
            }
            let iou = box_iou(&tb, &det.bbox, IouKind::Iou);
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
