//! ByteTrack multi-object tracker handle registry and frame update logic.

use std::sync::Mutex;

use folo_vision::{ByteTracker, Detection, TrackConfig, Xyxy};

use crate::error::{FfiError, FfiResult, lock_unpoisoned};
use crate::results::tracks_json;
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
    let (frame_id, active_count, lost_count) = (trk.frame_id(), trk.active_count(), trk.lost_count());
    drop(trk);
    Ok(alloc_track_list(&active, frame_id, tracks_json(&active, frame_id, active_count, lost_count)?))
}

pub(crate) fn reset_tracker(ptr: *mut FoloTracker) -> FfiResult<()> {
    let handle = TRACKERS.lookup(ptr)?;
    lock_unpoisoned(&handle.inner).reset();
    Ok(())
}
