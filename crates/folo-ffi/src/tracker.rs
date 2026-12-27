//! ByteTrack multi-object tracker handle registry and frame update logic.

use std::sync::Mutex;

use folo_vision::{ByteTracker, Detection, TrackConfig, Xyxy};
use serde_json::json;

use crate::error::{FfiError, FfiResult, lock_unpoisoned, to_json};
use crate::types::{FoloDetection, FoloTrackList, FoloTracker, HandleTable, alloc_track_list};

pub(crate) struct TrackerHandle {
    inner: Mutex<ByteTracker>,
}

pub(crate) static TRACKERS: HandleTable<TrackerHandle, FoloTracker> = HandleTable::new("tracker");

pub(crate) fn create_tracker(cfg: TrackConfig) -> FfiResult<*mut FoloTracker> {
    TRACKERS
        .insert(TrackerHandle { inner: Mutex::new(ByteTracker::new(cfg).map_err(FfiError::from_vision)?) })
}

pub(crate) fn update_tracker_handle(
    handle: &TrackerHandle,
    detections: &[FoloDetection],
) -> FfiResult<*mut FoloTrackList> {
    let dets: Vec<Detection> = detections
        .iter()
        .map(|d| Detection { bbox: Xyxy::new(d.x1, d.y1, d.x2, d.y2), score: d.score, class: d.class_id })
        .collect();
    let mut trk = lock_unpoisoned(&handle.inner);
    let active = trk.update(&dets);
    let frame_id = trk.frame_id();
    let tracks: Vec<_> = active
        .iter()
        .map(|t| json!({ "track_id": t.track_id, "age": t.age, "hits": t.hits, "class": t.class_id, "score": t.score, "x1": t.bbox.x1, "y1": t.bbox.y1, "x2": t.bbox.x2, "y2": t.bbox.y2 }))
        .collect();
    let json_obj = json!({ "frame_id": frame_id, "active_count": trk.active_count(), "lost_count": trk.lost_count(), "tracks": tracks });
    alloc_track_list(&active, frame_id, to_json(&json_obj)?)
}

pub(crate) fn reset_tracker(ptr: *mut FoloTracker) -> FfiResult<()> {
    let handle = TRACKERS.lookup(ptr)?;
    lock_unpoisoned(&handle.inner).reset();
    Ok(())
}
