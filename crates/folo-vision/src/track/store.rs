//! The tracks a tracker holds, and the two-stage association that ByteTrack and BoT-SORT share.

use super::assign::Association;
use super::gmc::AffineWarp;
use super::kalman::{BoxFilter, KalmanBox};
use super::shape::{Candidate, Shape};
use super::{CoastingTrack, TrackConfig, TrackedDetection};

/// The most steps that one pause moves a filter. So a stream that stood still for hours costs next to nothing.
pub(super) const MOST_STEPS: u64 = 1000;

/// `count` and `frames` more, at most `u32::MAX`.
fn plus(count: u32, frames: u64) -> u32 {
    u32::try_from(frames.saturating_add(count.into())).unwrap_or(u32::MAX)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TrackState {
    Tentative,
    Tracked,
    Lost,
}

/// The box that callers see of a filter's.
type Public<F> = <<F as BoxFilter>::Shape as Shape>::Public;

/// What a tracker remembers about a track besides its filter `F`.
pub(crate) trait Memory<F: BoxFilter> {
    /// The box to report while the track is matched, if it is not the filtered one.
    fn observed(&self) -> Option<F::Shape> {
        None
    }

    /// Moves remembered positions with the camera.
    fn warp(&mut self, _warp: &AffineWarp) {}
}

impl<F: BoxFilter> Memory<F> for () {}

#[derive(Clone, Debug)]
pub(crate) struct Track<F = KalmanBox, M = ()> {
    pub(crate) id: u64,
    pub(crate) kalman: F,
    pub(crate) class_id: u32,
    pub(crate) score: f32,
    /// Index of the last matched detection in the input of its frame.
    pub(crate) source: usize,
    pub(crate) age: u32,
    pub(crate) hits: u32,
    pub(crate) time_since_update: u32,
    pub(crate) state: TrackState,
    pub(crate) memory: M,
}

impl<F: BoxFilter, M: Memory<F>> Track<F, M> {
    /// Lets the track age and move by `frames` camera frames. Nobody has looked for its object in any but the last, so
    /// from the second step on it coasts.
    pub(super) fn advance(&mut self, frames: u64) {
        self.age = plus(self.age, frames);
        let coasting = self.time_since_update > 0;
        for step in 0..frames.min(MOST_STEPS) {
            self.kalman.predict(coasting || step > 0);
        }
    }

    /// Counts an update without a match. False if the track has now been missed for more than `track_buffer` frames.
    pub(super) fn miss(&mut self, frames: u64, track_buffer: u32) -> bool {
        // Not by the counter, which stops at its limit and would never pass a buffer of that length.
        let missed = frames.saturating_add(self.time_since_update.into());
        self.time_since_update = plus(self.time_since_update, frames);
        missed <= track_buffer.into()
    }

    /// Counts a match. The caller updates the filter.
    pub(super) fn count_match(&mut self, det: &Candidate<F::Shape>, class_aware: bool) {
        self.hits += 1;
        self.score = det.score;
        self.source = det.source;
        self.time_since_update = 0;
        if !class_aware {
            self.class_id = det.class;
        }
    }

    pub(super) fn to_detection(&self) -> TrackedDetection<Public<F>> {
        let observed = if self.time_since_update == 0 { self.memory.observed() } else { None };
        TrackedDetection {
            track_id: self.id,
            age: self.age,
            hits: self.hits,
            class_id: self.class_id,
            score: self.score,
            bbox: observed.unwrap_or_else(|| self.kalman.bbox()).public(),
        }
    }

    fn forecast(&self, steps: u32) -> TrackedDetection<Public<F>> {
        let now = self.to_detection();
        if steps == 0 {
            return now;
        }
        let bbox = self.kalman.forecast_bbox(steps, self.state == TrackState::Lost).public();
        TrackedDetection { bbox, ..now }
    }
}

crate::pub_enums! {
    /// The three association rounds of [`TrackStore::two_stage`].
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(super) enum Stage {
        High => "Active and lost tracks against high-confidence detections.",
        Low => "Active tracks that are still unmatched against low-confidence detections.",
        Tentative => "Tentative tracks against the high-confidence detections that are left.",
    }
}

/// Where the two-stage trackers differ. `id_of` maps a detection's index in `dets` to its canonical index.
pub(super) trait TwoStagePolicy<F: BoxFilter, M> {
    fn associate(
        &self,
        stage: Stage,
        tracks: &[Track<F, M>],
        dets: &[Candidate<F::Shape>],
        id_of: impl Fn(usize) -> usize,
    ) -> Association;

    /// Remembers the detection that a track was matched to.
    fn remember(&self, memory: &mut M, id: usize);

    /// The memory of a track that starts at a detection.
    fn start(&self, id: usize) -> M;
}

/// Every live track by state, each list sorted by ascending ID between updates.
#[derive(Clone, Debug)]
pub(crate) struct TrackStore<F = KalmanBox, M = ()> {
    pub(crate) frame_id: u64,
    pub(crate) next_id: u64,
    /// Camera frames without detections that the next update counts.
    skipped: u64,
    /// Camera frames that the current update stands for: its own and the skipped ones.
    pub(super) frames: u64,
    pub(crate) tracked: Vec<Track<F, M>>,
    pub(crate) tentative: Vec<Track<F, M>>,
    pub(crate) lost: Vec<Track<F, M>>,
}

impl<F: BoxFilter, M: Memory<F>> TrackStore<F, M> {
    crate::short_fns! {
        pub(super) fn new() -> Self => TrackStore { frame_id: 0, next_id: 1, skipped: 0, frames: 1, tracked: Vec::new(), tentative: Vec::new(), lost: Vec::new() } => "Creates an empty track store.";
        pub(super) fn reset(&mut self) => { (self.frame_id, self.next_id, self.skipped, self.frames) = (0, 1, 0, 1); self.tracked.clear(); self.tentative.clear(); self.lost.clear(); } => "Clears all tracks and resets frame and ID counters.";
        pub(super) fn iter_mut(&mut self) -> impl Iterator<Item = &mut Track<F, M>> => self.tracked.iter_mut().chain(&mut self.tentative).chain(&mut self.lost) => "Iterates mutably over tracked, tentative, and lost tracks.";
        pub(super) fn skip(&mut self, frames: u32) => { self.skipped = self.skipped.saturating_add(frames.into()); } => "Notes `frames` camera frames without detections for the next update.";
        pub(super) fn begin(&mut self) -> u64 => { self.frames = std::mem::take(&mut self.skipped).saturating_add(1); self.frame_id = self.frame_id.saturating_add(self.frames); self.frames } => "Starts an update and returns how many camera frames it stands for. The tracks do not move yet.";
        pub(super) fn advance(&mut self) => { let frames = self.begin(); for t in self.iter_mut() { t.advance(frames); } } => "Starts an update: every track ages and moves ahead.";
        pub(super) fn active_tracks(&self) -> Vec<TrackedDetection<Public<F>>> => self.tracked.iter().map(Track::to_detection).collect() => "Returns active confirmed track detections.";
        pub(super) fn active_sources(&self) -> Vec<usize> => self.tracked.iter().map(|t| t.source).collect() => "Between updates, every active track has been matched in the last frame.";
        pub(super) fn coasting_tracks(&self) -> Vec<CoastingTrack<Public<F>>> => self.lost.iter().map(|t| CoastingTrack { track: t.to_detection(), time_since_update: t.time_since_update }).collect() => "Returns currently coasting lost tracks.";
        pub(super) fn track_velocity(&self, track_id: u64) -> Option<(f32, f32)> => self.tracked.iter().chain(&self.lost).find(|t| t.id == track_id).map(|t| t.kalman.velocity()) => "Returns Kalman velocity for an active or lost track.";
        pub(super) fn sort(&mut self) => { self.tracked.sort_unstable_by_key(|t| t.id); self.lost.sort_unstable_by_key(|t| t.id); } => "Sorts tracked and lost track lists by ascending ID.";
    }

    pub(super) fn forecast(&self, steps: u32, include_lost: bool) -> Vec<TrackedDetection<Public<F>>> {
        let cap = self.tracked.len() + if include_lost { self.lost.len() } else { 0 };
        let mut out = Vec::with_capacity(cap);
        out.extend(self.tracked.iter().map(|t| t.forecast(steps)));
        if include_lost {
            out.extend(self.lost.iter().map(|t| t.forecast(steps)));
            out.sort_unstable_by_key(|t| t.track_id);
        }
        out
    }

    /// Starts a track at `det`.
    pub(super) fn spawn(&mut self, det: &Candidate<F::Shape>, min_hits: u32, memory: M) {
        let confirmed = min_hits <= 1;
        let tr = Track {
            id: self.next_id,
            kalman: F::from_bbox(det.bbox),
            class_id: det.class,
            score: det.score,
            source: det.source,
            age: 1,
            hits: 1,
            time_since_update: 0,
            state: if confirmed { TrackState::Tracked } else { TrackState::Tentative },
            memory,
        };
        self.next_id += 1;
        if confirmed {
            self.tracked.push(tr);
        } else {
            self.tentative.push(tr);
        }
    }

    /// Matches predicted tracks to the canonical detections `valid`, then starts and retires tracks.
    pub(super) fn two_stage(
        &mut self,
        cfg: &TrackConfig,
        mut valid: Vec<Candidate<F::Shape>>,
        policy: &impl TwoStagePolicy<F, M>,
    ) {
        let split = valid.partition_point(|d| d.score >= cfg.high_thresh);
        let (high_dets, low_dets) = valid.split_at(split);

        // Stage 1: active + lost vs high-conf detections. Refill the emptied state
        // vectors in place. The assignment indexes the pool in its original ID order.
        let mut pool = Vec::with_capacity(self.tracked.len() + self.lost.len());
        pool.append(&mut self.tracked);
        if !self.lost.is_empty() {
            pool.append(&mut self.lost);
            pool.sort_unstable_by_key(|t| t.id);
        }
        let first = policy.associate(Stage::High, &pool, high_dets, |i| i);
        let mut remain_active = Vec::new();
        for (mut tr, matched) in pool.into_iter().zip(first.by_track) {
            if let Some(di) = matched {
                tr.kalman.update(high_dets[di].bbox);
                tr.count_match(&high_dets[di], cfg.class_aware);
                policy.remember(&mut tr.memory, di);
                tr.state = TrackState::Tracked;
                self.tracked.push(tr);
            } else if tr.state == TrackState::Tracked {
                remain_active.push(tr);
            } else if tr.miss(self.frames, cfg.track_buffer) {
                self.lost.push(tr);
            }
        }

        // Stage 2: unmatched active tracks vs low-conf detections.
        let second = policy.associate(Stage::Low, &remain_active, low_dets, |i| split + i);
        for (mut tr, matched) in remain_active.into_iter().zip(second.by_track) {
            if let Some(di) = matched {
                tr.kalman.update(low_dets[di].bbox);
                tr.count_match(&low_dets[di], cfg.class_aware);
                policy.remember(&mut tr.memory, split + di);
                self.tracked.push(tr);
            } else if cfg.track_buffer > 0 {
                // However long the pause was, the next update can still find it.
                tr.state = TrackState::Lost;
                tr.miss(self.frames, cfg.track_buffer);
                self.lost.push(tr);
            }
        }

        // Stage 3: keep the surviving high detections in canonical order for confirmation and births.
        let ids: Vec<usize> =
            first.det_used.iter().enumerate().filter(|(_, used)| !**used).map(|(i, _)| i).collect();
        valid.truncate(split);
        let mut used = first.det_used.into_iter();
        valid.retain(|_| !used.next().unwrap());
        let third = policy.associate(Stage::Tentative, &self.tentative, &valid, |i| ids[i]);
        let previous = std::mem::take(&mut self.tentative);
        for (mut tr, matched) in previous.into_iter().zip(third.by_track) {
            let Some(di) = matched else { continue };
            tr.kalman.update(valid[di].bbox);
            tr.count_match(&valid[di], cfg.class_aware);
            policy.remember(&mut tr.memory, ids[di]);
            if tr.hits >= cfg.min_hits {
                tr.state = TrackState::Tracked;
                self.tracked.push(tr);
            } else {
                self.tentative.push(tr);
            }
        }

        for ((det, used), &id) in valid.iter().zip(third.det_used).zip(&ids) {
            if !used && det.score >= cfg.new_track_thresh {
                self.spawn(det, cfg.min_hits, policy.start(id));
            }
        }
        self.sort();
    }
}
