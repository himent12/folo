//! C-compatible `#[repr(C)]` FFI structs, RAII-staged allocation/cleanup, and checked image-view decoding.

use std::collections::HashMap;
use std::ffi::{CString, c_char};
use std::marker::PhantomData;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock, RwLock};

use folo_data::Image;
use folo_vision::{Detection, Prediction, TrackedDetection};

use crate::error::{FfiError, FfiResult, make_cstring};

/// Maximum single raw image buffer accepted across FFI (256 MiB, preventing pathological allocations).
const MAX_IMAGE_BYTES: usize = 256 * 1024 * 1024;

/// Opaque handle to a loaded FOLO detector (`folo-*` or `folo2-*`).
#[repr(C)]
pub struct FoloDetector {
    _private: [u8; 0],
}

/// Opaque handle to a ByteTrack multi-object tracker.
#[repr(C)]
pub struct FoloTracker {
    _private: [u8; 0],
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

/// One detected bounding box in original-image pixel coordinates (`xyxy`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FoloDetection {
    /// Left coordinate in pixels.
    pub x1: f32,
    /// Top coordinate in pixels.
    pub y1: f32,
    /// Right coordinate in pixels.
    pub x2: f32,
    /// Bottom coordinate in pixels.
    pub y2: f32,
    /// Confidence score in `[0, 1]`.
    pub score: f32,
    /// Zero-based class index.
    pub class_id: u32,
}

impl From<&Detection> for FoloDetection {
    fn from(d: &Detection) -> Self {
        Self { x1: d.bbox.x1, y1: d.bbox.y1, x2: d.bbox.x2, y2: d.bbox.y2, score: d.score, class_id: d.class }
    }
}

/// Per-stage wall-clock timing breakdown in milliseconds.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FoloTiming {
    /// Decode + letterbox + upload time in milliseconds.
    pub preprocess_ms: f64,
    /// Model forward pass time in milliseconds.
    pub inference_ms: f64,
    /// Decode + NMS + fusion + rescore + edge refinement + rescale time in milliseconds.
    pub postprocess_ms: f64,
    /// Total end-to-end wall time in milliseconds.
    pub total_ms: f64,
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

/// Single-image prediction result (free at most once with `folo_prediction_free`).
#[repr(C)]
pub struct FoloPrediction {
    /// Original image width in pixels.
    pub width: u32,
    /// Original image height in pixels.
    pub height: u32,
    /// Owned array of `num_detections` detections (NULL when `num_detections == 0`).
    pub detections: *mut FoloDetection,
    /// Number of entries in `detections`.
    pub num_detections: usize,
    /// Per-stage timing breakdown.
    pub timing: FoloTiming,
    /// Full structured JSON response (owned by this struct; do not pass to `folo_string_free`).
    pub json: *const c_char,
}

/// Batch prediction result (free at most once with `folo_batch_prediction_free`).
#[repr(C)]
pub struct FoloBatchPrediction {
    /// Owned array of `count` predictions (NULL when `count == 0`).
    pub items: *mut FoloPrediction,
    /// Number of entries in `items`.
    pub count: usize,
    /// Full batch JSON response (owned by this struct; do not pass to `folo_string_free`).
    pub json: *const c_char,
}

/// Borrowed HWC `u8` image buffer view (`channels` = 3 RGB or 4 RGBA, optional row stride).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct FoloImageView {
    /// Pointer to pixel bytes (`H x stride_bytes` or `H x W x channels`).
    pub data: *const u8,
    /// Total readable byte length starting at `data`.
    pub data_len: usize,
    /// Image width in pixels (`> 0`).
    pub width: u32,
    /// Image height in pixels (`> 0`).
    pub height: u32,
    /// Channel count: `3` (RGB) or `4` (RGBA).
    pub channels: u32,
    /// Row stride in bytes (`0` means tightly packed `width * channels`).
    pub stride_bytes: usize,
}

impl FoloImageView {
    pub(crate) fn packed(data: *const u8, data_len: usize, width: u32, height: u32, channels: u32) -> Self {
        Self { data, data_len, width, height, channels, stride_bytes: 0 }
    }
}

/// One active tracked object emitted by ByteTrack.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FoloTrackedDetection {
    /// Persistent monotonically increasing track ID (starts at `1`).
    pub track_id: u64,
    /// Total frames elapsed since this track was created.
    pub age: u32,
    /// Total matched detection updates accumulated by this track.
    pub hits: u32,
    /// Object class index.
    pub class_id: u32,
    /// Latest matched detection confidence score.
    pub score: f32,
    /// Left coordinate in pixels.
    pub x1: f32,
    /// Top coordinate in pixels.
    pub y1: f32,
    /// Right coordinate in pixels.
    pub x2: f32,
    /// Bottom coordinate in pixels.
    pub y2: f32,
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

/// Active tracks returned by `folo_tracker_update` (free at most once with `folo_track_list_free`).
#[repr(C)]
pub struct FoloTrackList {
    /// Owned array of `count` tracked detections (NULL when `count == 0`).
    pub tracks: *mut FoloTrackedDetection,
    /// Number of entries in `tracks`.
    pub count: usize,
    /// Tracker frame counter after this update.
    pub frame_id: u64,
    /// Full structured JSON response (owned by this struct; do not pass to `folo_string_free`).
    pub json: *const c_char,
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
        let json = make_cstring(json_str)?;
        let detections: Box<[FoloDetection]> = pred.detections.iter().map(FoloDetection::from).collect();
        Ok(Self {
            width: pred.width,
            height: pred.height,
            timing: FoloTiming::from(pred.timing),
            detections,
            json,
        })
    }

    fn into_raw_struct(self) -> FoloPrediction {
        let (detections, num_detections) = boxed_slice_into_raw(self.detections);
        let json = self.json.into_raw().cast_const();
        FoloPrediction {
            width: self.width,
            height: self.height,
            detections,
            num_detections,
            timing: self.timing,
            json,
        }
    }
}

fn boxed_slice_into_raw<T>(slice: Box<[T]>) -> (*mut T, usize) {
    let len = slice.len();
    if len == 0 {
        return (std::ptr::null_mut(), 0);
    }
    let ptr = Box::into_raw(slice) as *mut T;
    (ptr, len)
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
    let staged = StagedPrediction::new(pred, json_str)?;
    Ok(Box::into_raw(Box::new(staged.into_raw_struct())))
}

unsafe fn drop_prediction_fields(pred: &mut FoloPrediction) {
    // SAFETY: `detections`/`num_detections` and `json` were allocated by `StagedPrediction::into_raw_struct`.
    unsafe {
        free_boxed_slice(pred.detections, pred.num_detections);
        free_struct_cstring(pred.json);
    }
    pred.detections = std::ptr::null_mut();
    pred.num_detections = 0;
    pred.json = std::ptr::null();
}

/// Frees a [`FoloPrediction`] allocated by [`alloc_prediction`]. Safe on NULL; free non-null pointers at most once.
///
/// # Safety
/// `ptr` must be NULL or a live pointer previously returned by [`alloc_prediction`].
pub(crate) unsafe fn free_prediction(ptr: *mut FoloPrediction) {
    if ptr.is_null() {
        return;
    }
    // SAFETY: Caller guarantees `ptr` was returned by `alloc_prediction` and has not been freed.
    let mut boxed = unsafe { Box::from_raw(ptr) };
    // SAFETY: Fields were populated by `StagedPrediction::into_raw_struct`.
    unsafe { drop_prediction_fields(&mut boxed) };
}

/// Box a [`FoloBatchPrediction`] from already-staged items and batch JSON (zero leak on any error).
pub(crate) fn alloc_batch_prediction(
    staged_items: Vec<StagedPrediction>,
    batch_json: String,
) -> FfiResult<*mut FoloBatchPrediction> {
    let batch_cstr = make_cstring(batch_json)?;
    // From here on, conversions into raw pointers are infallible (except Box allocation).
    let raw_items: Box<[FoloPrediction]> =
        staged_items.into_iter().map(StagedPrediction::into_raw_struct).collect();
    let (items, count) = boxed_slice_into_raw(raw_items);
    let json = batch_cstr.into_raw().cast_const();
    Ok(Box::into_raw(Box::new(FoloBatchPrediction { items, count, json })))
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
        let mut slice =
            unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(boxed.items, boxed.count)) };
        for item in slice.iter_mut() {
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
    let converted: Box<[FoloTrackedDetection]> = tracks_vec.iter().map(FoloTrackedDetection::from).collect();
    let (tracks, count) = boxed_slice_into_raw(converted);
    let json = cstr.into_raw().cast_const();
    Ok(Box::into_raw(Box::new(FoloTrackList { tracks, count, frame_id, json })))
}

/// Frees a [`FoloTrackList`] allocated by [`alloc_track_list`]. Safe on NULL; free at most once.
///
/// # Safety
/// `ptr` must be NULL or a live pointer previously returned by [`alloc_track_list`].
pub(crate) unsafe fn free_track_list(ptr: *mut FoloTrackList) {
    if ptr.is_null() {
        return;
    }
    // SAFETY: Caller guarantees `ptr` was returned by `alloc_track_list` and has not been freed.
    let boxed = unsafe { Box::from_raw(ptr) };
    // SAFETY: `tracks`/`count` and `json` were allocated by `alloc_track_list`.
    unsafe {
        free_boxed_slice(boxed.tracks, boxed.count);
        free_struct_cstring(boxed.json);
    }
}

/// Validates and copies a borrowed HWC `u8` buffer (RGB or RGBA, optional row stride) into an owned RGB [`Image`].
///
/// # Safety
/// If `view.data` is non-null, it must be valid for reads of `view.data_len` bytes.
pub(crate) unsafe fn image_from_view(view: &FoloImageView) -> FfiResult<Image> {
    if view.data.is_null() {
        return Err(FfiError::null_ptr("image.data"));
    }
    if view.width == 0 || view.height == 0 {
        return Err(FfiError::invalid_image(format!(
            "image dimensions must be positive, got {}x{}",
            view.width, view.height
        )));
    }
    if view.channels != 3 && view.channels != 4 {
        return Err(FfiError::invalid_image(format!(
            "image channels must be 3 (RGB) or 4 (RGBA), got {}",
            view.channels
        )));
    }
    if view.data_len > isize::MAX as usize {
        return Err(FfiError::invalid_image(format!(
            "image buffer length {} exceeds platform limit",
            view.data_len
        )));
    }

    let w = view.width as usize;
    let h = view.height as usize;
    let c = view.channels as usize;
    let row_bytes =
        w.checked_mul(c).ok_or_else(|| FfiError::invalid_image("image row byte size overflowed"))?;
    let rgb_len = w
        .checked_mul(h)
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| FfiError::invalid_image("image RGB byte size overflowed"))?;
    if rgb_len > MAX_IMAGE_BYTES {
        return Err(FfiError::invalid_image(format!(
            "image {}x{} requires {} RGB bytes, exceeding {MAX_IMAGE_BYTES}-byte limit",
            view.width, view.height, rgb_len
        )));
    }

    let stride = if view.stride_bytes == 0 {
        let exact =
            h.checked_mul(row_bytes).ok_or_else(|| FfiError::invalid_image("image byte size overflowed"))?;
        if view.data_len != exact {
            return Err(FfiError::invalid_image(format!(
                "tightly packed {}x{}x{} buffer expects exactly {} bytes, got {}",
                view.width, view.height, view.channels, exact, view.data_len
            )));
        }
        row_bytes
    } else {
        if view.stride_bytes < row_bytes {
            return Err(FfiError::invalid_image(format!(
                "image stride_bytes ({}) is smaller than row width ({row_bytes} bytes for {}x{}x{})",
                view.stride_bytes, view.width, view.height, view.channels
            )));
        }
        let required = (h - 1)
            .checked_mul(view.stride_bytes)
            .and_then(|n| n.checked_add(row_bytes))
            .ok_or_else(|| FfiError::invalid_image("strided image byte size overflowed"))?;
        if view.data_len < required {
            return Err(FfiError::invalid_image(format!(
                "strided {}x{}x{} buffer (stride {}) needs at least {} bytes, got {}",
                view.width, view.height, view.channels, view.stride_bytes, required, view.data_len
            )));
        }
        view.stride_bytes
    };

    // SAFETY: Caller guarantees `view.data` is valid for reads of `view.data_len` bytes, and
    // we verified `data_len <= isize::MAX` and `data_len >= required`.
    let src = unsafe { std::slice::from_raw_parts(view.data, view.data_len) };

    let data = if c == 3 && stride == row_bytes {
        src[..rgb_len].to_vec()
    } else if c == 3 {
        let mut out = Vec::with_capacity(rgb_len);
        for y in 0..h {
            let start = y * stride;
            out.extend_from_slice(&src[start..start + row_bytes]);
        }
        out
    } else {
        let mut out = vec![0u8; rgb_len];
        if stride == row_bytes {
            // An explicit stride permits extra bytes after the image.
            folo_data::rgba_to_rgb(&src[..h * row_bytes], &mut out);
        } else {
            // The last row need not include its padding.
            for (row_in, row_out) in src.chunks(stride).zip(out.chunks_exact_mut(w * 3)) {
                folo_data::rgba_to_rgb(&row_in[..row_bytes], row_out);
            }
        }
        out
    };

    Ok(Image { width: view.width, height: view.height, data })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::FoloStatus;

    #[test]
    fn rgba_views_match_scalar_across_vector_tails_and_row_padding() {
        for h in [1, 3] {
            for w in 1..=33 {
                let row = w * 4;
                for (stride_bytes, extra) in [(0, 0), (row, 5), (row + 7, 0), (row + 7, 7)] {
                    let stride = stride_bytes.max(row);
                    let required = (h - 1) * stride + row;
                    // Offset the first pixel by a byte and vary all channels, including alpha.
                    let buf: Vec<u8> = (0..=required + extra).map(|i| (i * 73 + 19) as u8).collect();
                    let src = &buf[1..];
                    let mut expected = Vec::new();
                    for y in 0..h {
                        for x in 0..w {
                            let i = y * stride + x * 4;
                            expected.extend_from_slice(&src[i..i + 3]);
                        }
                    }
                    let view = FoloImageView {
                        data: src.as_ptr(),
                        data_len: src.len(),
                        width: w as u32,
                        height: h as u32,
                        channels: 4,
                        stride_bytes,
                    };
                    // SAFETY: Both views are bounded by the live source slice.
                    let image = unsafe { image_from_view(&view) }.unwrap();
                    assert_eq!((image.width, image.height), (view.width, view.height));
                    assert_eq!(
                        image.data, expected,
                        "width={w} height={h} stride={stride_bytes} extra={extra}"
                    );
                    let short = FoloImageView { data_len: required - 1, ..view };
                    let err = unsafe { image_from_view(&short) }.unwrap_err();
                    assert_eq!(err.status, FoloStatus::InvalidImage);
                }
            }
        }
    }

    #[test]
    fn image_view_checks_null_zero_overflow_channels_and_stride() {
        let buf = [10u8, 20, 30, 255, 40, 50, 60, 128];
        let view = FoloImageView::packed(buf.as_ptr(), buf.len(), 2, 1, 3);
        let missing = FoloImageView::packed(std::ptr::null(), 3, 1, 1, 3);
        let err = unsafe { image_from_view(&missing) }.unwrap_err();
        assert_eq!(err.status, FoloStatus::NullPointer);

        for invalid in [
            FoloImageView::packed(buf.as_ptr(), 0, 0, 1, 3),
            FoloImageView::packed(buf.as_ptr(), 0, 1, 0, 3),
            FoloImageView { channels: 2, ..view },
            FoloImageView { width: 1, channels: 4, ..view },
            FoloImageView { width: u32::MAX, height: u32::MAX, ..view },
            FoloImageView { stride_bytes: 5, ..view },
        ] {
            // SAFETY: All views point into the live buffer and declare at most its length.
            let err = unsafe { image_from_view(&invalid) }.unwrap_err();
            assert_eq!(err.status, FoloStatus::InvalidImage, "{invalid:?}");
        }

        let rgba = FoloImageView { channels: 4, ..view };
        let img = unsafe { image_from_view(&rgba) }.unwrap();
        assert_eq!((img.width, img.height), (2, 1));
        assert_eq!(img.data, vec![10, 20, 30, 40, 50, 60]);

        let strided = [1u8, 2, 3, 99, 4, 5, 6, 88];
        let img = unsafe {
            image_from_view(&FoloImageView {
                data: strided.as_ptr(),
                data_len: strided.len(),
                width: 1,
                height: 2,
                channels: 3,
                stride_bytes: 4,
            })
        }
        .unwrap();
        assert_eq!(img.data, vec![1, 2, 3, 4, 5, 6]);
    }
}
