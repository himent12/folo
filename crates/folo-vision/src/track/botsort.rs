//! BoT-SORT ([`BotSortTracker`]): ByteTrack's two stages with camera motion compensation, scores fused into the
//! matching cost, and optional appearance (Aharon et al., 2022, <https://arxiv.org/abs/2206.14651>).

use serde::{Deserialize, Serialize};

use crate::error::Result;
use crate::nms::Detection;
use crate::tile::check_unit;

use super::assign::{Association, associate, solve};
use super::frame::FrameContext;
use super::gmc::{CameraMotion, GmcMethod, warp_tracks};
use super::kalman::{BoxFilter, KalmanXywh, Warp};
use super::reid::{APPEARANCE_DIM, Appearance, Embeddings, cosine_distance, normalize_into};
use super::shape::{Candidate, Shape, canonical};
use super::store::{Stage, Track, TrackStore, TwoStagePolicy};
use super::{CoastingTrack, TrackConfig, TrackedDetection};

/// Settings for [`BotSortTracker`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct BotSortConfig {
    /// The thresholds shared with ByteTrack. With `fuse_score`, `match_iou` and `tentative_match_iou` apply to
    /// `IoU * score`.
    pub track: TrackConfig,
    /// Multiply the IoU by the detection's score in the high-confidence and tentative stages. Default `true`.
    pub fuse_score: bool,
    /// How to find camera motion when a frame comes with pixels. Default [`GmcMethod::SparseBlockFlow`].
    pub gmc: GmcMethod,
    /// Match by appearance too, with the caller's embeddings or else the built-in color descriptor
    /// ([`super::describe`]). Default `false`.
    pub with_reid: bool,
    /// Minimum IoU for appearance to count. Default `0.5`.
    pub proximity_iou: f32,
    /// Maximum appearance distance, `(1 - cosine) / 2`, for appearance to count. Default `0.25`.
    pub appearance_dist: f32,
    /// Share of a track's average embedding that a new one leaves. Default `0.9`.
    pub appearance_momentum: f32,
    /// An active and a lost track that overlap by more than this are one object, and the track that has been
    /// followed for longer stays. `1.0` keeps both. Default `0.85`.
    pub duplicate_iou: f32,
}

impl Default for BotSortConfig {
    fn default() -> Self {
        BotSortConfig {
            track: TrackConfig::default(),
            fuse_score: true,
            gmc: GmcMethod::default(),
            with_reid: false,
            proximity_iou: 0.5,
            appearance_dist: 0.25,
            appearance_momentum: 0.9,
            duplicate_iou: 0.85,
        }
    }
}

impl BotSortConfig {
    /// Validate all thresholds.
    pub fn validate(&self) -> Result<()> {
        self.track.validate()?;
        check_unit("track proximity_iou", self.proximity_iou, true)?;
        check_unit("track appearance_dist", self.appearance_dist, true)?;
        check_unit("track appearance_momentum", self.appearance_momentum, true)?;
        check_unit("track duplicate_iou", self.duplicate_iou, true)
    }

    pub(super) fn uses_pixels(&self) -> bool {
        self.gmc != GmcMethod::None || self.with_reid
    }
}

/// Deterministic BoT-SORT multi-object tracker.
#[derive(Clone, Debug)]
pub struct BotSortTracker {
    pub(super) core: BotCore<KalmanXywh>,
}

/// BoT-SORT for any box, with the filter `F`.
#[derive(Clone, Debug)]
pub(super) struct BotCore<F> {
    cfg: BotSortConfig,
    pub(super) store: TrackStore<F, Appearance>,
    camera: CameraMotion,
    embeddings: Embeddings,
}

impl Default for BotSortTracker {
    fn default() -> Self {
        BotSortTracker::new(BotSortConfig::default()).expect("default BotSortConfig is valid")
    }
}

/// The settings and one frame's embeddings by canonical detection index.
struct Matcher<'a> {
    cfg: &'a BotSortConfig,
    embeddings: &'a Embeddings,
}

impl<F: BoxFilter> TwoStagePolicy<F, Appearance> for Matcher<'_> {
    fn associate(
        &self,
        stage: Stage,
        tracks: &[Track<F, Appearance>],
        dets: &[Candidate<F::Shape>],
        id_of: impl Fn(usize) -> usize,
    ) -> Association {
        let BotSortConfig { track: cfg, proximity_iou, .. } = self.cfg;
        let least = match stage {
            Stage::Low => return associate(tracks, dets, cfg.second_match_iou, cfg.class_aware),
            Stage::High => cfg.match_iou,
            Stage::Tentative => cfg.tentative_match_iou,
        };
        let by_look = !self.embeddings.is_empty();
        // Without looks a pair needs an overlap of `least`, since no score is above 1.
        let gate = F::Shape::gate(if by_look { least.min(*proximity_iou) } else { least });
        solve(tracks.len(), dets.len(), |ti, edges| {
            let track = &tracks[ti];
            let tb = track.kalman.bbox();
            for (di, det) in dets.iter().enumerate() {
                if cfg.class_aware && track.class_id != det.class {
                    continue;
                }
                let Some(iou) = tb.overlap(&det.bbox, gate) else { continue };
                let mut similarity = if self.cfg.fuse_score { iou * det.score } else { iou };
                if by_look
                    && iou >= *proximity_iou
                    && let Some(look) = self.embeddings.get(id_of(di))
                    && let Some(distance) = cosine_distance(&track.memory.mean, look).map(|d| 0.5 * d)
                    && distance <= self.cfg.appearance_dist
                {
                    similarity = similarity.max(1.0 - distance);
                }
                if similarity >= least {
                    edges.allow(di, 1.0 - similarity as f64);
                }
            }
        })
    }

    fn remember(&self, memory: &mut Appearance, id: usize) {
        if let Some(e) = self.embeddings.get(id) {
            memory.add(e, self.cfg.appearance_momentum);
        }
    }

    fn start(&self, id: usize) -> Appearance {
        Appearance { mean: self.embeddings.get(id).map(<[f32]>::to_vec).unwrap_or_default() }
    }
}

impl BotSortTracker {
    /// Create a new tracker with validated [`BotSortConfig`].
    pub fn new(cfg: BotSortConfig) -> Result<Self> {
        cfg.validate()?;
        Ok(BotSortTracker { core: BotCore::new(cfg) })
    }

    /// The tracker's configuration.
    pub fn config(&self) -> &BotSortConfig {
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

    /// Process one frame's detections without pixels, so without camera motion compensation or color.
    pub fn update(&mut self, detections: &[Detection]) -> Vec<TrackedDetection> {
        self.step(detections, &FrameContext::new())
    }

    /// Process one frame's detections and what else is known about the frame. Returns active confirmed tracks sorted
    /// by ascending `track_id`. On an error the tracker is unchanged.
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

impl<F: BoxFilter + Warp> BotCore<F> {
    /// `cfg` must be valid.
    pub(super) fn new(cfg: BotSortConfig) -> Self {
        BotCore {
            cfg,
            store: TrackStore::new(),
            camera: CameraMotion::new(),
            embeddings: Embeddings::default(),
        }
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
        let cfg = &self.cfg.track;
        let valid = canonical(found, cfg.low_thresh);
        self.store.advance();
        let warp = self.camera.follow(self.cfg.gmc, frame, &valid);
        warp_tracks(&mut self.store, &warp);

        // Only high-confidence detections have an appearance. An occluded object looks like what hides it.
        let high = valid.partition_point(|d| d.score >= cfg.high_thresh);
        self.embeddings.clear(frame.embeddings.map_or(APPEARANCE_DIM, |(_, dim)| dim));
        match (self.cfg.with_reid, frame.embeddings, frame.pixels) {
            (true, Some((data, dim)), _) => {
                for d in &valid[..high] {
                    self.embeddings.push(|out| normalize_into(&data[d.source * dim..][..dim], out));
                }
            }
            (true, None, Some(pixels)) => {
                for d in &valid[..high] {
                    self.embeddings.push(|out| d.bbox.describe(pixels, out));
                }
            }
            _ => {}
        }
        let matcher = Matcher { cfg: &self.cfg, embeddings: &self.embeddings };
        self.store.two_stage(cfg, valid, &matcher);
        self.drop_duplicates();
    }

    fn drop_duplicates(&mut self) {
        let (limit, class_aware) = (self.cfg.duplicate_iou, self.cfg.track.class_aware);
        if limit >= 1.0 || self.store.lost.is_empty() {
            return;
        }
        let (tracked, lost) = (&self.store.tracked, &self.store.lost);
        let gate = F::Shape::gate(limit);
        let lost_boxes: Vec<F::Shape> = lost.iter().map(|t| t.kalman.bbox()).collect();
        let (mut drop_tracked, mut drop_lost) = (vec![false; tracked.len()], vec![false; lost.len()]);
        for (t, drop_t) in tracked.iter().zip(&mut drop_tracked) {
            let tb = t.kalman.bbox();
            for ((l, lb), drop_l) in lost.iter().zip(&lost_boxes).zip(&mut drop_lost) {
                if class_aware && t.class_id != l.class_id
                    || tb.overlap(lb, gate).is_none_or(|iou| iou <= limit)
                {
                    continue;
                }
                // Frames from the start to the last match.
                let followed = |t: &Track<F, Appearance>| t.age - t.time_since_update;
                if followed(t) > followed(l) {
                    *drop_l = true;
                } else {
                    *drop_t = true;
                }
            }
        }
        retain(&mut self.store.tracked, drop_tracked);
        retain(&mut self.store.lost, drop_lost);
    }
}

fn retain<T>(items: &mut Vec<T>, drop: Vec<bool>) {
    let mut drop = drop.into_iter();
    items.retain(|_| !drop.next().unwrap());
}
