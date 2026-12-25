//! ByteTrack multi-object tracker handle registry and frame update logic.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use folo_vision::{ByteTracker, Detection, TrackConfig, Xyxy};
use serde::Serialize;

use crate::detector::next_handle_token;
use crate::error::{FfiError, FfiResult};
use crate::types::{FoloDetection, FoloTrackList, FoloTracker, alloc_track_list};

pub(crate) struct TrackerHandle {
    inner: Mutex<ByteTracker>,
}

fn trackers() -> &'static RwLock<HashMap<usize, Arc<TrackerHandle>>> {
    static TABLE: OnceLock<RwLock<HashMap<usize, Arc<TrackerHandle>>>> = OnceLock::new();
    TABLE.get_or_init(|| RwLock::new(HashMap::new()))
}

pub(crate) fn create_tracker(cfg: TrackConfig) -> FfiResult<*mut FoloTracker> {
    let tracker = ByteTracker::new(cfg).map_err(FfiError::from_vision)?;
    let token = next_handle_token();
    trackers()
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .insert(token, Arc::new(TrackerHandle { inner: Mutex::new(tracker) }));
    Ok(std::ptr::without_provenance_mut(token))
}

fn lookup_tracker(ptr: *const FoloTracker) -> FfiResult<Arc<TrackerHandle>> {
    if ptr.is_null() {
        return Err(FfiError::invalid_handle("tracker"));
    }
    let token = ptr.addr();
    trackers()
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .get(&token)
        .cloned()
        .ok_or_else(|| FfiError::invalid_handle("tracker"))
}

pub(crate) fn remove_tracker(ptr: *mut FoloTracker) {
    if ptr.is_null() {
        return;
    }
    let token = ptr.addr();
    let _ = trackers().write().unwrap_or_else(|e| e.into_inner()).remove(&token);
}

#[derive(Serialize)]
struct TrackEntryJson {
    track_id: u64,
    age: u32,
    hits: u32,
    class: u32,
    score: f32,
    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
}

#[derive(Serialize)]
struct TrackListJson {
    frame_id: u64,
    active_count: usize,
    lost_count: usize,
    tracks: Vec<TrackEntryJson>,
}

pub(crate) fn update_tracker(
    ptr: *mut FoloTracker,
    detections: &[FoloDetection],
) -> FfiResult<*mut FoloTrackList> {
    let handle = lookup_tracker(ptr)?;
    let dets: Vec<Detection> = detections
        .iter()
        .map(|d| Detection { bbox: Xyxy::new(d.x1, d.y1, d.x2, d.y2), score: d.score, class: d.class_id })
        .collect();

    let mut trk = handle.inner.lock().unwrap_or_else(|e| e.into_inner());
    let active = trk.update(&dets);
    let frame_id = trk.frame_id();
    let active_count = trk.active_count();
    let lost_count = trk.lost_count();

    let json_obj = TrackListJson {
        frame_id,
        active_count,
        lost_count,
        tracks: active
            .iter()
            .map(|t| TrackEntryJson {
                track_id: t.track_id,
                age: t.age,
                hits: t.hits,
                class: t.class_id,
                score: t.score,
                x1: t.bbox.x1,
                y1: t.bbox.y1,
                x2: t.bbox.x2,
                y2: t.bbox.y2,
            })
            .collect(),
    };
    let json_str = serde_json::to_string(&json_obj)
        .map_err(|e| FfiError::internal(format!("JSON serialization failed: {e}")))?;
    alloc_track_list(&active, frame_id, json_str)
}

pub(crate) fn reset_tracker(ptr: *mut FoloTracker) -> FfiResult<()> {
    let handle = lookup_tracker(ptr)?;
    handle.inner.lock().unwrap_or_else(|e| e.into_inner()).reset();
    Ok(())
}
