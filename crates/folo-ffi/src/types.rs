//! C-compatible `#[repr(C)]` FFI structs and RAII-staged allocation/cleanup.

use std::collections::HashMap;
use std::ffi::{CString, c_char};
use std::marker::PhantomData;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock, RwLock};

use folo_vision::{Detection, Prediction, TrackedDetection};

use crate::error::{FfiError, FfiResult, make_cstring};

macro_rules! c_structs {
    ($($(#[$m:meta])* $([$($d:ident),*])? $name:ident { $($vis:vis $f:ident: $t:ty $(=> $doc:literal)?),* $(,)? })*) => {$(
        $(#[$m])*
        #[repr(C)]
        $(#[derive($($d),*)])?
        pub struct $name { $($(#[doc = $doc])? $vis $f: $t,)* }
    )*};
}

c_structs! {
    /// Opaque handle to a loaded FOLO detector (`folo-*` or `folo2-*`).
    FoloDetector { _private: [u8; 0] }
    /// Opaque handle to a ByteTrack multi-object tracker.
    FoloTracker { _private: [u8; 0] }
}

const MAX_HANDLE_ID: usize = usize::MAX >> 3;
static NEXT_HANDLE_ID: AtomicUsize = AtomicUsize::new(1);

/// Allocates a unique, non-zero, 8-byte-aligned handle token that never wraps or collides.
fn next_handle_token() -> FfiResult<usize> {
    let mut cur = NEXT_HANDLE_ID.load(Ordering::Relaxed);
    loop {
        if cur > MAX_HANDLE_ID {
            return Err(FfiError::internal("FFI handle space exhausted"));
        }
        match NEXT_HANDLE_ID.compare_exchange_weak(cur, cur + 1, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(id) => return Ok(id << 3),
            Err(observed) => cur = observed,
        }
    }
}

/// Monotonic, double-free-safe registry mapping opaque C handle tokens to `Arc<H>`.
pub(crate) struct HandleTable<H, C> {
    kind: &'static str,
    entries: OnceLock<RwLock<HashMap<usize, Arc<H>>>>,
    _marker: PhantomData<fn() -> *mut C>,
}

impl<H, C> HandleTable<H, C> {
    pub(crate) const fn new(kind: &'static str) -> Self {
        Self { kind, entries: OnceLock::new(), _marker: PhantomData }
    }

    fn map(&self) -> &RwLock<HashMap<usize, Arc<H>>> {
        self.entries.get_or_init(|| RwLock::new(HashMap::new()))
    }

    pub(crate) fn insert(&self, handle: H) -> FfiResult<*mut C> {
        let token = next_handle_token()?;
        self.map().write().unwrap_or_else(|e| e.into_inner()).insert(token, Arc::new(handle));
        Ok(std::ptr::without_provenance_mut(token))
    }

    pub(crate) fn lookup(&self, ptr: *const C) -> FfiResult<Arc<H>> {
        if ptr.is_null() {
            return Err(FfiError::invalid_handle(self.kind));
        }
        self.map()
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&ptr.addr())
            .cloned()
            .ok_or_else(|| FfiError::invalid_handle(self.kind))
    }

    pub(crate) fn remove(&self, ptr: *mut C) {
        if !ptr.is_null() {
            let _ = self.map().write().unwrap_or_else(|e| e.into_inner()).remove(&ptr.addr());
        }
    }
}

c_structs! {
    /// One detected bounding box in original-image pixel coordinates (`xyxy`).
    [Clone, Copy, Debug, PartialEq] FoloDetection {
        pub x1: f32 => "Left coordinate in pixels.", pub y1: f32 => "Top coordinate in pixels.",
        pub x2: f32 => "Right coordinate in pixels.", pub y2: f32 => "Bottom coordinate in pixels.",
        pub score: f32 => "Confidence score in `[0, 1]`.", pub class_id: u32 => "Zero-based class index.",
    }
    /// Per-stage wall-clock timing breakdown in milliseconds.
    [Clone, Copy, Debug, Default, PartialEq] FoloTiming {
        pub preprocess_ms: f64 => "Decode + letterbox + upload time in milliseconds.",
        pub inference_ms: f64 => "Model forward pass time in milliseconds.",
        pub postprocess_ms: f64 => "Decode + NMS + fusion + rescore + edge refinement + rescale time in milliseconds.",
        pub total_ms: f64 => "Total end-to-end wall time in milliseconds.",
    }
    /// Single-image prediction result (free at most once with `folo_prediction_free`).
    FoloPrediction {
        pub width: u32 => "Original image width in pixels.", pub height: u32 => "Original image height in pixels.",
        pub detections: *mut FoloDetection => "Owned array of `num_detections` detections (NULL when `num_detections == 0`).",
        pub num_detections: usize => "Number of entries in `detections`.", pub timing: FoloTiming => "Per-stage timing breakdown.",
        pub json: *const c_char => "Full structured JSON response (owned by this struct; do not pass to `folo_string_free`).",
    }
    /// Batch prediction result (free at most once with `folo_batch_prediction_free`).
    FoloBatchPrediction {
        pub items: *mut FoloPrediction => "Owned array of `count` predictions (NULL when `count == 0`).",
        pub count: usize => "Number of entries in `items`.",
        pub json: *const c_char => "Full batch JSON response (owned by this struct; do not pass to `folo_string_free`).",
    }
    /// Borrowed HWC `u8` image buffer view (`channels` = 3 RGB or 4 RGBA, optional row stride).
    [Clone, Copy, Debug] FoloImageView {
        pub data: *const u8 => "Pointer to pixel bytes (`H x stride_bytes` or `H x W x channels`).",
        pub data_len: usize => "Total readable byte length starting at `data`.",
        pub width: u32 => "Image width in pixels (`> 0`).", pub height: u32 => "Image height in pixels (`> 0`).",
        pub channels: u32 => "Channel count: `3` (RGB) or `4` (RGBA).",
        pub stride_bytes: usize => "Row stride in bytes (`0` means tightly packed `width * channels`).",
    }
    /// One active tracked object emitted by ByteTrack.
    [Clone, Copy, Debug, PartialEq] FoloTrackedDetection {
        pub track_id: u64 => "Persistent monotonically increasing track ID (starts at `1`).",
        pub age: u32 => "Total frames elapsed since this track was created.",
        pub hits: u32 => "Total matched detection updates accumulated by this track.",
        pub class_id: u32 => "Object class index.", pub score: f32 => "Latest matched detection confidence score.",
        pub x1: f32 => "Left coordinate in pixels.", pub y1: f32 => "Top coordinate in pixels.",
        pub x2: f32 => "Right coordinate in pixels.", pub y2: f32 => "Bottom coordinate in pixels.",
    }
    /// Active tracks returned by `folo_tracker_update` (free at most once with `folo_track_list_free`).
    FoloTrackList {
        pub tracks: *mut FoloTrackedDetection => "Owned array of `count` tracked detections (NULL when `count == 0`).",
        pub count: usize => "Number of entries in `tracks`.",
        pub frame_id: u64 => "Tracker frame counter after this update.",
        pub json: *const c_char => "Full structured JSON response (owned by this struct; do not pass to `folo_string_free`).",
    }
}

impl From<&Detection> for FoloDetection {
    fn from(d: &Detection) -> Self {
        Self { x1: d.bbox.x1, y1: d.bbox.y1, x2: d.bbox.x2, y2: d.bbox.y2, score: d.score, class_id: d.class }
    }
}

impl From<folo_vision::Timing> for FoloTiming {
    fn from(t: folo_vision::Timing) -> Self {
        Self {
            preprocess_ms: t.preprocess_ms,
            inference_ms: t.inference_ms,
            postprocess_ms: t.postprocess_ms,
            total_ms: t.total_ms,
        }
    }
}

impl FoloImageView {
    pub(crate) fn packed(data: *const u8, data_len: usize, width: u32, height: u32, channels: u32) -> Self {
        Self { data, data_len, width, height, channels, stride_bytes: 0 }
    }
}

impl From<&TrackedDetection> for FoloTrackedDetection {
    fn from(t: &TrackedDetection) -> Self {
        Self {
            track_id: t.track_id,
            age: t.age,
            hits: t.hits,
            class_id: t.class_id,
            score: t.score,
            x1: t.bbox.x1,
            y1: t.bbox.y1,
            x2: t.bbox.x2,
            y2: t.bbox.y2,
        }
    }
}

/// Safe RAII staging representation of one [`FoloPrediction`] so fallible serialization/CString steps
/// can never leak raw heap pointers on error or unwind.
pub(crate) struct StagedPrediction {
    width: u32,
    height: u32,
    timing: FoloTiming,
    detections: Box<[FoloDetection]>,
    json: CString,
}

impl StagedPrediction {
    pub(crate) fn new(pred: &Prediction, json_str: String) -> FfiResult<Self> {
        Ok(Self {
            width: pred.width,
            height: pred.height,
            timing: FoloTiming::from(pred.timing),
            detections: pred.detections.iter().map(FoloDetection::from).collect(),
            json: make_cstring(json_str)?,
        })
    }

    fn into_raw_struct(self) -> FoloPrediction {
        let (detections, num_detections) = boxed_slice_into_raw(self.detections);
        FoloPrediction {
            width: self.width,
            height: self.height,
            detections,
            num_detections,
            timing: self.timing,
            json: self.json.into_raw().cast_const(),
        }
    }
}

fn boxed_slice_into_raw<T>(slice: Box<[T]>) -> (*mut T, usize) {
    let len = slice.len();
    if len == 0 { (std::ptr::null_mut(), 0) } else { (Box::into_raw(slice) as *mut T, len) }
}

unsafe fn free_boxed_slice<T>(ptr: *mut T, len: usize) {
    if !ptr.is_null() && len > 0 {
        // SAFETY: `ptr` and `len` came from `boxed_slice_into_raw` with matching type `T`.
        let _ = unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(ptr, len)) };
    }
}

unsafe fn free_struct_cstring(ptr: *const c_char) {
    if !ptr.is_null() {
        // SAFETY: `ptr` came from `CString::into_raw` in this module and has not been freed.
        let _ = unsafe { CString::from_raw(ptr.cast_mut()) };
    }
}

/// Box a single [`FoloPrediction`] cleanly (infallible once [`StagedPrediction`] succeeds).
pub(crate) fn alloc_prediction(pred: &Prediction, json_str: String) -> FfiResult<*mut FoloPrediction> {
    Ok(Box::into_raw(Box::new(StagedPrediction::new(pred, json_str)?.into_raw_struct())))
}

unsafe fn drop_prediction_fields(pred: &mut FoloPrediction) {
    // SAFETY: `detections`/`num_detections` and `json` were allocated by `StagedPrediction::into_raw_struct`.
    unsafe {
        free_boxed_slice(pred.detections, pred.num_detections);
        free_struct_cstring(pred.json);
    }
    (pred.detections, pred.num_detections, pred.json) = (std::ptr::null_mut(), 0, std::ptr::null());
}

/// Frees a [`FoloPrediction`] allocated by [`alloc_prediction`]. Safe on NULL; free non-null pointers at most once.
///
/// # Safety
/// `ptr` must be NULL or a live pointer previously returned by [`alloc_prediction`].
pub(crate) unsafe fn free_prediction(ptr: *mut FoloPrediction) {
    if !ptr.is_null() {
        // SAFETY: Caller guarantees `ptr` was returned by `alloc_prediction` and has not been freed.
        unsafe { drop_prediction_fields(&mut Box::from_raw(ptr)) };
    }
}

/// Box a [`FoloBatchPrediction`] from already-staged items and batch JSON (zero leak on any error).
pub(crate) fn alloc_batch_prediction(
    staged_items: Vec<StagedPrediction>,
    batch_json: String,
) -> FfiResult<*mut FoloBatchPrediction> {
    let batch_cstr = make_cstring(batch_json)?;
    let (items, count) =
        boxed_slice_into_raw(staged_items.into_iter().map(StagedPrediction::into_raw_struct).collect());
    Ok(Box::into_raw(Box::new(FoloBatchPrediction {
        items,
        count,
        json: batch_cstr.into_raw().cast_const(),
    })))
}

/// Frees a [`FoloBatchPrediction`] and all owned [`FoloPrediction`] items. Safe on NULL; free at most once.
///
/// # Safety
/// `ptr` must be NULL or a live pointer previously returned by [`alloc_batch_prediction`].
pub(crate) unsafe fn free_batch_prediction(ptr: *mut FoloBatchPrediction) {
    if ptr.is_null() {
        return;
    }
    // SAFETY: Caller guarantees `ptr` was returned by `alloc_batch_prediction` and has not been freed.
    let boxed = unsafe { Box::from_raw(ptr) };
    if !boxed.items.is_null() && boxed.count > 0 {
        // SAFETY: `items` and `count` came from `boxed_slice_into_raw`.
        for item in
            unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(boxed.items, boxed.count)) }.iter_mut()
        {
            // SAFETY: Each item was produced by `StagedPrediction::into_raw_struct`.
            unsafe { drop_prediction_fields(item) };
        }
    }
    // SAFETY: `json` came from `CString::into_raw`.
    unsafe { free_struct_cstring(boxed.json) };
}

/// Box a [`FoloTrackList`] with RAII staging so no raw pointer leaks on failure.
pub(crate) fn alloc_track_list(
    tracks_vec: &[TrackedDetection],
    frame_id: u64,
    json_str: String,
) -> FfiResult<*mut FoloTrackList> {
    let cstr = make_cstring(json_str)?;
    let (tracks, count) = boxed_slice_into_raw(tracks_vec.iter().map(FoloTrackedDetection::from).collect());
    Ok(Box::into_raw(Box::new(FoloTrackList { tracks, count, frame_id, json: cstr.into_raw().cast_const() })))
}

/// Frees a [`FoloTrackList`] allocated by [`alloc_track_list`]. Safe on NULL; free at most once.
///
/// # Safety
/// `ptr` must be NULL or a live pointer previously returned by [`alloc_track_list`].
pub(crate) unsafe fn free_track_list(ptr: *mut FoloTrackList) {
    if !ptr.is_null() {
        // SAFETY: Caller guarantees `ptr` was returned by `alloc_track_list` and has not been freed.
        let boxed = unsafe { Box::from_raw(ptr) };
        unsafe {
            free_boxed_slice(boxed.tracks, boxed.count);
            free_struct_cstring(boxed.json);
        }
    }
}
