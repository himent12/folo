//! BoT-SORT ([`BotSortTracker`]): ByteTrack's two stages with camera motion compensation, scores fused into the
//! matching cost, and optional appearance (Aharon et al., 2022, <https://arxiv.org/abs/2206.14651>).

use serde::{Deserialize, Serialize};

use crate::boxes::{IouKind, Xyxy, iou as box_iou};
use crate::error::Result;
use crate::nms::Detection;
use crate::tile::check_unit;

use super::assign::{Association, associate, disjoint, solve};
use super::frame::FrameContext;
use super::gmc::{CameraMotion, GmcMethod, warp_tracks};
use super::kalman::{BoxFilter, KalmanXywh};
use super::reid::{APPEARANCE_DIM, Appearance, Embeddings, cosine_distance, describe_into, normalize_into};
use super::store::{Stage, Track, TrackStore, TwoStagePolicy, canonical};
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
}

/// Deterministic BoT-SORT multi-object tracker.
#[derive(Clone, Debug)]
pub struct BotSortTracker {
    cfg: BotSortConfig,
    store: TrackStore<KalmanXywh, Appearance>,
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

impl TwoStagePolicy<KalmanXywh, Appearance> for Matcher<'_> {
    fn associate(
        &self,
        stage: Stage,
        tracks: &[Track<KalmanXywh, Appearance>],
        dets: &[Detection],
        id_of: impl Fn(usize) -> usize,
    ) -> Association {
        let BotSortConfig { track: cfg, proximity_iou, .. } = self.cfg;
        let least = match stage {
            Stage::Low => return associate(tracks, dets, cfg.second_match_iou, cfg.class_aware),
            Stage::High => cfg.match_iou,
            Stage::Tentative => cfg.tentative_match_iou,
        };
        let by_look = !self.embeddings.is_empty();
        let must_overlap = least > 0.0 && (!by_look || *proximity_iou > 0.0);
        solve(tracks.len(), dets.len(), |ti, edges| {
            let track = &tracks[ti];
            let tb = track.kalman.bbox();
            for (di, det) in dets.iter().enumerate() {
                if cfg.class_aware && track.class_id != det.class || must_overlap && disjoint(&tb, &det.bbox)
                {
                    continue;
                }
                let iou = box_iou(&tb, &det.bbox, IouKind::Iou);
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
        Ok(BotSortTracker {
            cfg,
            store: TrackStore::new(),
            camera: CameraMotion::new(),
            embeddings: Embeddings::default(),
        })
    }

    /// The tracker's configuration.
    pub fn config(&self) -> &BotSortConfig {
        &self.cfg
    }

    /// Whether [`FrameContext::with_image`] would change the result.
    pub fn uses_pixels(&self) -> bool {
        self.cfg.gmc != GmcMethod::None || self.cfg.with_reid
    }

    super::tracker_accessors!();

    /// Clear all tracks and the last frame, and reset the frame and track ID counters.
    pub fn reset(&mut self) {
        self.store.reset();
        self.camera.reset();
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
        let cfg = &self.cfg.track;
        self.store.frame_id += 1;
        let (valid, source): (Vec<Detection>, Vec<usize>) =
            canonical(detections, cfg.low_thresh).into_iter().unzip();

        for t in self.store.iter_mut() {
            let coasting = t.time_since_update > 0;
            t.age += 1;
            t.kalman.predict(coasting);
        }
        let warp = self.camera.follow(self.cfg.gmc, frame, &valid);
        warp_tracks(&mut self.store, &warp);

        // Only high-confidence detections have an appearance. An occluded object looks like what hides it.
        let high = valid.partition_point(|d| d.score >= cfg.high_thresh);
        self.embeddings.clear(frame.embeddings.map_or(APPEARANCE_DIM, |(_, dim)| dim));
        match (self.cfg.with_reid, frame.embeddings, frame.pixels) {
            (true, Some((data, dim)), _) => {
                for &i in &source[..high] {
                    self.embeddings.push(|out| normalize_into(&data[i * dim..][..dim], out));
                }
            }
            (true, None, Some(pixels)) => {
                for d in &valid[..high] {
                    self.embeddings.push(|out| describe_into(pixels, &d.bbox, out));
                }
            }
            _ => {}
        }
        let matcher = Matcher { cfg: &self.cfg, embeddings: &self.embeddings };
        self.store.two_stage(cfg, valid, &matcher);
        self.drop_duplicates();
        self.store.active_tracks()
    }

    fn drop_duplicates(&mut self) {
        let (limit, class_aware) = (self.cfg.duplicate_iou, self.cfg.track.class_aware);
        if limit >= 1.0 || self.store.lost.is_empty() {
            return;
        }
        let (tracked, lost) = (&self.store.tracked, &self.store.lost);
        let lost_boxes: Vec<Xyxy> = lost.iter().map(|t| t.kalman.bbox()).collect();
        let (mut drop_tracked, mut drop_lost) = (vec![false; tracked.len()], vec![false; lost.len()]);
        for (t, drop_t) in tracked.iter().zip(&mut drop_tracked) {
            let tb = t.kalman.bbox();
            for ((l, lb), drop_l) in lost.iter().zip(&lost_boxes).zip(&mut drop_lost) {
                if class_aware && t.class_id != l.class_id
                    || disjoint(&tb, lb)
                    || box_iou(&tb, lb, IouKind::Iou) <= limit
                {
                    continue;
                }
                // Frames from the start to the last match.
                let followed = |t: &Track<KalmanXywh, Appearance>| t.age - t.time_since_update;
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
