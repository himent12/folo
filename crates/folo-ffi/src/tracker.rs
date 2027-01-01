//! Multi-object tracker handles (ByteTrack, BoT-SORT, OC-SORT), their frame updates and skipped frames.

use std::sync::Mutex;

use folo_vision::{
    Detection, FrameContext, MultiObjectTracker, TrackedDetection, TrackerConfig, TrackerKind, Xyxy,
};

use crate::error::{FfiError, FfiResult, lock_unpoisoned};
use crate::ingest::packed_pixels;
use crate::results::tracks_json;
use crate::types::{
    FoloDetection, FoloImageView, FoloTrackList, FoloTracker, FoloTrackerKind, HandleTable, alloc_track_list,
};

pub(crate) struct TrackerHandle {
    inner: Mutex<MultiObjectTracker>,
    /// It compares colors, so red and blue must not trade places.
    needs_rgb: bool,
}

pub(crate) static TRACKERS: HandleTable<TrackerHandle, FoloTracker> = HandleTable::new("tracker");

/// The algorithm of a [`FoloTrackerKind`] value.
pub(crate) fn tracker_kind(code: i32) -> FfiResult<TrackerKind> {
    match FoloTrackerKind::from_code(code) {
        Some(FoloTrackerKind::ByteTrack) => Ok(TrackerKind::ByteTrack),
        Some(FoloTrackerKind::BotSort) => Ok(TrackerKind::BotSort),
        Some(FoloTrackerKind::OcSort) => Ok(TrackerKind::OcSort),
        None => Err(FfiError::invalid_config(format!(
            "tracker kind must be 0 (ByteTrack), 1 (BoT-SORT) or 2 (OC-SORT), got {code}"
        ))),
    }
}

pub(crate) fn create_tracker(cfg: TrackerConfig) -> FfiResult<*mut FoloTracker> {
    let needs_rgb = matches!(&cfg, TrackerConfig::BotSort(c) if c.with_reid);
    let inner = Mutex::new(MultiObjectTracker::new(cfg).map_err(FfiError::from_vision)?);
    TRACKERS.insert(TrackerHandle { inner, needs_rgb })
}

fn from_c(detections: &[FoloDetection]) -> Vec<Detection> {
    detections
        .iter()
        .map(|d| Detection { bbox: Xyxy::new(d.x1, d.y1, d.x2, d.y2), score: d.score, class: d.class_id })
        .collect()
}

fn advance(
    handle: &TrackerHandle,
    update: impl FnOnce(&mut MultiObjectTracker) -> folo_vision::Result<Vec<TrackedDetection>>,
) -> FfiResult<*mut FoloTrackList> {
    let mut trk = lock_unpoisoned(&handle.inner);
    let active = update(&mut trk).map_err(FfiError::from_vision)?;
    // Under the same lock, so all of it is about this frame.
    let sources = trk.active_sources();
    let (frame_id, active_count, lost_count) = (trk.frame_id(), trk.active_count(), trk.lost_count());
    drop(trk);
    let json = tracks_json(&active, &sources, frame_id, active_count, lost_count)?;
    Ok(alloc_track_list(&active, frame_id, json))
}

pub(crate) fn update_tracker_handle(
    handle: &TrackerHandle,
    detections: &[FoloDetection],
) -> FfiResult<*mut FoloTrackList> {
    let dets = from_c(detections);
    advance(handle, |trk| Ok(trk.update(&dets)))
}

/// Advances the tracker by a frame with pixels. They are checked even if the tracker has no use for them.
///
/// # Safety
/// As [`crate::ingest::borrow_image`] for `frame`.
pub(crate) unsafe fn update_tracker_pixels(
    handle: &TrackerHandle,
    detections: &[FoloDetection],
    frame: &FoloImageView,
) -> FfiResult<*mut FoloTrackList> {
    // SAFETY: Forwarded from the caller.
    unsafe { crate::ingest::borrow_image(frame)? };
    if !lock_unpoisoned(&handle.inner).uses_pixels() {
        return update_tracker_handle(handle, detections);
    }
    // Camera motion is found on the mean of the three channels, which does not depend on their order.
    // SAFETY: Forwarded from the caller.
    let pixels = unsafe { packed_pixels(frame, !handle.needs_rgb)? };
    let context = FrameContext::new()
        .with_rgb(frame.width, frame.height, &pixels)
        .map_err(|e| FfiError::invalid_image(e.summary()))?;
    let dets = from_c(detections);
    advance(handle, |trk| trk.update_with(&dets, &context))
}

/// The number is signed, so that a caller's -1 is an error and not a pause of 4 billion frames.
pub(crate) fn skip_tracker_frames(ptr: *mut FoloTracker, frames: i32) -> FfiResult<()> {
    let handle = TRACKERS.lookup(ptr)?;
    let frames = u32::try_from(frames)
        .map_err(|_| FfiError::invalid_config(format!("frames must be 0 or more, got {frames}")))?;
    lock_unpoisoned(&handle.inner).skip_frames(frames);
    Ok(())
}

pub(crate) fn reset_tracker(ptr: *mut FoloTracker) -> FfiResult<()> {
    let handle = TRACKERS.lookup(ptr)?;
    lock_unpoisoned(&handle.inner).reset();
    Ok(())
}
