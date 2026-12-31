//! C-compatible `#[repr(C)]` FFI structs and RAII-staged allocation/cleanup.

use std::collections::HashMap;
use std::ffi::{CString, c_char};
use std::marker::PhantomData;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock, RwLock};

use folo_vision::obb::ObbDetection;
use folo_vision::pose::PoseDetection;
use folo_vision::{Detection, Prediction, Timing, TrackedDetection};

use crate::error::{FfiError, FfiResult};
use crate::task::Depths;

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
    /// Opaque handle to a multi-object tracker: ByteTrack, BoT-SORT or OC-SORT.
    FoloTracker { _private: [u8; 0] }
    /// Opaque handle to a loaded instance segmentation model (`folo.task` is `"segment"`).
    FoloSegmentModel { _private: [u8; 0] }
    /// Opaque handle to a loaded pose model (`folo.task` is `"pose"`).
    FoloPoseModel { _private: [u8; 0] }
    /// Opaque handle to a loaded image classifier (`folo.task` is `"classify"`).
    FoloClassifyModel { _private: [u8; 0] }
    /// Opaque handle to a loaded oriented-box detector (`folo.task` is `"obb"`).
    FoloObbModel { _private: [u8; 0] }
    /// Opaque handle to a loaded semantic segmentation model (`folo.task` is `"semseg"`).
    FoloSemsegModel { _private: [u8; 0] }
    /// Opaque handle to a loaded depth model (`folo.task` is `"depth"`).
    FoloDepthModel { _private: [u8; 0] }
}

macro_rules! c_enums {
    ($($(#[$m:meta])* $name:ident: $repr:ident { $($(#[$vm:meta])* $v:ident = $n:literal,)* })*) => {$(
        $(#[$m])*
        #[repr($repr)]
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum $name { $($(#[$vm])* $v = $n,)* }

        impl $name {
            /// The value C callers pass.
            pub const fn code(self) -> $repr { self as $repr }

            /// The variant with this value.
            pub const fn from_code(code: $repr) -> Option<Self> {
                match code { $($n => Some(Self::$v),)* _ => None }
            }
        }
    )*};
}

c_enums! {
    /// Byte order of a pixel, for [`FoloImageView::channels`]. The low byte is the number of bytes per pixel, so the
    /// channel counts 3 and 4 mean RGB and RGBA.
    FoloPixelFormat: u32 {
        /// `R G B`.
        Rgb24 = 3,
        /// `R G B A`. Alpha is ignored.
        Rgba32 = 4,
        /// `B G R`, as OpenCV stores images.
        Bgr24 = 0x103,
        /// `B G R A`. Alpha is ignored.
        Bgra32 = 0x104,
    }
    /// How [`FoloMask::data`] stores a mask.
    FoloMaskFormat: u32 {
        /// One bit per pixel. The leftmost pixel of each byte is its highest bit, and rows start at whole bytes.
        Bits = 0,
        /// One byte per pixel, 0 or 255.
        Bytes = 1,
    }
    /// Tracking algorithm of `folo_tracker_new_kind`.
    FoloTrackerKind: i32 {
        /// ByteTrack: IoU in two stages, for a camera that stands still.
        ByteTrack = 0,
        /// BoT-SORT: follows a moving camera, and can match by appearance.
        BotSort = 1,
        /// OC-SORT: for objects that turn, cross and disappear for a while.
        OcSort = 2,
    }
}

impl FoloPixelFormat {
    pub(crate) const fn bytes_per_pixel(self) -> usize {
        (self.code() & 0xff) as usize
    }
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
    /// Borrowed HWC `u8` image buffer view (RGB, RGBA, BGR or BGRA, optional row stride).
    [Clone, Copy, Debug] FoloImageView {
        pub data: *const u8 => "Pointer to pixel bytes (`H x stride_bytes`, or `H x W` whole pixels).",
        pub data_len: usize => "Total readable byte length starting at `data`.",
        pub width: u32 => "Image width in pixels (`> 0`).", pub height: u32 => "Image height in pixels (`> 0`).",
        pub channels: u32 => "A [`FoloPixelFormat`] value. The channel counts `3` (RGB) and `4` (RGBA) are two of them.",
        pub stride_bytes: usize => "Row stride in bytes (`0` means tightly packed rows).",
    }
    /// One active tracked object.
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
    /// The mask of one object: a window of the image around all of its pixels.
    [Clone, Copy, Debug] FoloMask {
        pub x: u32 => "Image column of the window's left edge.", pub y: u32 => "Image row of the window's top edge.",
        pub width: u32 => "Window width in pixels (0 for an empty mask).", pub height: u32 => "Window height in pixels (0 for an empty mask).",
        pub stride_bytes: usize => "Bytes from one row of `data` to the next.",
        pub area: u64 => "Number of pixels in the mask.",
        pub data: *const u8 => "`height * stride_bytes` bytes inside `FoloSegmentResult.mask_data` (NULL for an empty mask).",
    }
    /// Objects and masks of one image (free at most once with `folo_segment_result_free`).
    FoloSegmentResult {
        pub width: u32 => "Original image width in pixels.", pub height: u32 => "Original image height in pixels.",
        pub detections: *mut FoloDetection => "Owned array of `num_detections` detections, best first (NULL when there are none).",
        pub masks: *mut FoloMask => "Owned array of `num_detections` masks: `masks[i]` belongs to `detections[i]` (NULL when there are none).",
        pub num_detections: usize => "Number of entries in `detections` and in `masks`.",
        pub mask_data: *mut u8 => "Owned buffer with the pixels of all masks, one after the other (NULL when it is empty).",
        pub mask_data_len: usize => "Bytes in `mask_data`.",
        pub mask_format: u32 => "The [`FoloMaskFormat`] of all masks.",
        pub timing: FoloTiming => "Per-stage timing breakdown.",
        pub json: *const c_char => "Full structured JSON response (owned by this struct; do not pass to `folo_string_free`).",
    }
    /// Objects and keypoints of one image (free at most once with `folo_pose_result_free`).
    FoloPoseResult {
        pub width: u32 => "Original image width in pixels.", pub height: u32 => "Original image height in pixels.",
        pub detections: *mut FoloDetection => "Owned array of `num_detections` detections, best first (NULL when there are none).",
        pub num_detections: usize => "Number of entries in `detections`.",
        pub keypoints: *mut f32 => "Owned array of `num_detections * kpt_count * kpt_stride` values: `x, y, conf` in image pixels for each keypoint of each detection (NULL when there are none).",
        pub kpt_count: u32 => "Keypoints per detection.", pub kpt_stride: u32 => "Values from one keypoint to the next (3).",
        pub timing: FoloTiming => "Per-stage timing breakdown.",
        pub json: *const c_char => "Full structured JSON response (owned by this struct; do not pass to `folo_string_free`).",
    }
    /// One class of a classified image.
    [Clone, Copy, Debug] FoloClassScore {
        pub class_id: u32 => "Zero-based class index.",
        pub score: f32 => "Probability of the class in `[0, 1]`.",
        pub name: *const c_char => "Class name (owned by the result; do not pass to `folo_string_free`).",
    }
    /// Class probabilities of one image (free at most once with `folo_classify_result_free`).
    FoloClassifyResult {
        pub width: u32 => "Original image width in pixels.", pub height: u32 => "Original image height in pixels.",
        pub top: *mut FoloClassScore => "Owned array of the `num_top` most likely classes, best first.",
        pub num_top: usize => "Number of entries in `top`: `top_k`, or all classes if there are fewer.",
        pub scores: *mut f32 => "Owned array with the probability of every class, by class index. They add up to 1.",
        pub num_classes: usize => "Number of entries in `scores`.",
        pub timing: FoloTiming => "Per-stage timing breakdown.",
        pub json: *const c_char => "Full structured JSON response (owned by this struct; do not pass to `folo_string_free`).",
    }
    /// One detected oriented box in original-image pixels.
    [Clone, Copy, Debug, PartialEq] FoloObbDetection {
        pub cx: f32 => "Centre x in pixels.", pub cy: f32 => "Centre y in pixels.",
        pub w: f32 => "Side along the direction of `angle`, in pixels.", pub h: f32 => "The other side in pixels.",
        pub angle: f32 => "Rotation in radians in `[0, pi/2)`, clockwise on screen.",
        pub corners: [f32; 8] => "The corners `x0, y0, x1, y1, x2, y2, x3, y3` in drawing order. They can lie outside the image.",
        pub score: f32 => "Confidence score in `[0, 1]`.", pub class_id: u32 => "Zero-based class index.",
    }
    /// Oriented boxes of one image (free at most once with `folo_obb_result_free`).
    FoloObbResult {
        pub width: u32 => "Original image width in pixels.", pub height: u32 => "Original image height in pixels.",
        pub detections: *mut FoloObbDetection => "Owned array of `num_detections` detections, best first (NULL when there are none).",
        pub num_detections: usize => "Number of entries in `detections`.",
        pub timing: FoloTiming => "Per-stage timing breakdown.",
        pub json: *const c_char => "Full structured JSON response (owned by this struct; do not pass to `folo_string_free`).",
    }
    /// How much of an image one class covers.
    [Clone, Copy, Debug] FoloClassShare {
        pub class_id: u32 => "Zero-based class index.",
        pub pixels: u64 => "Number of pixels of the class.",
        pub fraction: f64 => "Their part of the image in `(0, 1]`: `pixels / (width * height)`.",
        pub name: *const c_char => "Class name (owned by the result; do not pass to `folo_string_free`).",
    }
    /// The class of every pixel of one image (free at most once with `folo_semseg_result_free`).
    FoloSemsegResult {
        pub width: u32 => "Image width in pixels.", pub height: u32 => "Image height in pixels.",
        pub class_map: *mut u8 => "Owned array with the class index of every pixel, `class_map[y * width + x]`.",
        pub class_map_len: usize => "Number of entries in `class_map`: `width * height`.",
        pub shares: *mut FoloClassShare => "Owned array of the `num_shares` classes that have pixels, the largest first, equal ones by index.",
        pub num_shares: usize => "Number of entries in `shares`.",
        pub timing: FoloTiming => "Per-stage timing breakdown.",
        pub json: *const c_char => "Full structured JSON response (owned by this struct; do not pass to `folo_string_free`).",
    }
    /// The depth of every pixel of one image (free at most once with `folo_depth_result_free`).
    FoloDepthResult {
        pub width: u32 => "Image width in pixels.", pub height: u32 => "Image height in pixels.",
        pub depth: *mut f32 => "Owned array with the depth of every pixel, `depth[y * width + x]`, in the unit of the training data.",
        pub depth_len: usize => "Number of entries in `depth`: `width * height`.",
        pub min_depth: f32 => "The smallest value in `depth`.", pub max_depth: f32 => "The largest value in `depth`.",
        pub mean_depth: f32 => "The mean of all values in `depth`.",
        pub timing: FoloTiming => "Per-stage timing breakdown.",
        pub json: *const c_char => "Full structured JSON response (owned by this struct; do not pass to `folo_string_free`).",
    }
}

impl From<&Detection> for FoloDetection {
    fn from(d: &Detection) -> Self {
        Self { x1: d.bbox.x1, y1: d.bbox.y1, x2: d.bbox.x2, y2: d.bbox.y2, score: d.score, class_id: d.class }
    }
}

impl From<&ObbDetection> for FoloObbDetection {
    fn from(d: &ObbDetection) -> Self {
        let ([cx, cy, w, h, angle], [a, b, c, e]) = (d.bbox.to_array(), d.bbox.corners());
        let corners = [a[0], a[1], b[0], b[1], c[0], c[1], e[0], e[1]];
        Self { cx, cy, w, h, angle, corners, score: d.score, class_id: d.class }
    }
}

impl From<Timing> for FoloTiming {
    fn from(t: Timing) -> Self {
        Self {
            preprocess_ms: t.preprocess_ms,
            inference_ms: t.inference_ms,
            postprocess_ms: t.postprocess_ms,
            total_ms: t.total_ms,
        }
    }
}

impl FoloImageView {
    pub(crate) fn packed(
        data: *const u8,
        data_len: usize,
        width: u32,
        height: u32,
        format: FoloPixelFormat,
    ) -> Self {
        Self { data, data_len, width, height, channels: format.code(), stride_bytes: 0 }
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
    pub(crate) fn new(pred: &Prediction, json: CString) -> Self {
        Self {
            width: pred.width,
            height: pred.height,
            timing: FoloTiming::from(pred.timing),
            detections: pred.detections.iter().map(FoloDetection::from).collect(),
            json,
        }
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

/// Box a single [`FoloPrediction`].
pub(crate) fn alloc_prediction(pred: &Prediction, json: CString) -> *mut FoloPrediction {
    Box::into_raw(Box::new(StagedPrediction::new(pred, json).into_raw_struct()))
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

/// Box a [`FoloBatchPrediction`] from already-staged items and batch JSON.
pub(crate) fn alloc_batch_prediction(
    staged_items: Vec<StagedPrediction>,
    json: CString,
) -> *mut FoloBatchPrediction {
    let (items, count) =
        boxed_slice_into_raw(staged_items.into_iter().map(StagedPrediction::into_raw_struct).collect());
    Box::into_raw(Box::new(FoloBatchPrediction { items, count, json: json.into_raw().cast_const() }))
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

/// Box a [`FoloTrackList`].
pub(crate) fn alloc_track_list(
    tracks_vec: &[TrackedDetection],
    frame_id: u64,
    json: CString,
) -> *mut FoloTrackList {
    let (tracks, count) = boxed_slice_into_raw(tracks_vec.iter().map(FoloTrackedDetection::from).collect());
    Box::into_raw(Box::new(FoloTrackList { tracks, count, frame_id, json: json.into_raw().cast_const() }))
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

/// The masks of one image, packed into one buffer. Each mask's `data` is still NULL, and `offsets` tells where in
/// `data` it goes.
pub(crate) struct StagedMasks {
    pub(crate) format: FoloMaskFormat,
    pub(crate) masks: Vec<FoloMask>,
    pub(crate) offsets: Vec<usize>,
    pub(crate) data: Vec<u8>,
}

/// Box a [`FoloSegmentResult`]. `staged` has one mask per detection.
pub(crate) fn alloc_segment_result(
    [width, height]: [u32; 2],
    detections: Vec<FoloDetection>,
    staged: StagedMasks,
    timing: Timing,
    json: CString,
) -> *mut FoloSegmentResult {
    assert_eq!(detections.len(), staged.masks.len(), "one mask per detection");
    let (mask_data, mask_data_len) = boxed_slice_into_raw(staged.data.into_boxed_slice());
    let mut masks = staged.masks;
    for (mask, offset) in masks.iter_mut().zip(staged.offsets) {
        let bytes = mask.height as usize * mask.stride_bytes;
        assert!(offset + bytes <= mask_data_len, "mask outside its buffer");
        if bytes > 0 {
            // SAFETY: The offset is inside the allocation, as just checked.
            mask.data = unsafe { mask_data.add(offset) };
        }
    }
    let (detections, num_detections) = boxed_slice_into_raw(detections.into_boxed_slice());
    let (masks, _) = boxed_slice_into_raw(masks.into_boxed_slice());
    Box::into_raw(Box::new(FoloSegmentResult {
        width,
        height,
        detections,
        masks,
        num_detections,
        mask_data,
        mask_data_len,
        mask_format: staged.format.code(),
        timing: timing.into(),
        json: json.into_raw().cast_const(),
    }))
}

/// Frees a [`FoloSegmentResult`]. Safe on NULL; free at most once.
///
/// # Safety
/// `ptr` must be NULL or a live pointer previously returned by [`alloc_segment_result`].
pub(crate) unsafe fn free_segment_result(ptr: *mut FoloSegmentResult) {
    if !ptr.is_null() {
        // SAFETY: Caller guarantees `ptr` was returned by `alloc_segment_result` and has not been freed.
        let boxed = unsafe { Box::from_raw(ptr) };
        unsafe {
            free_boxed_slice(boxed.detections, boxed.num_detections);
            free_boxed_slice(boxed.masks, boxed.num_detections);
            free_boxed_slice(boxed.mask_data, boxed.mask_data_len);
            free_struct_cstring(boxed.json);
        }
    }
}

/// Values per keypoint in [`FoloPoseResult::keypoints`]: `x`, `y` and `conf`.
const KEYPOINT_VALUES: usize = 3;

/// Box a [`FoloPoseResult`]. Every object has `kpt_count` keypoints.
pub(crate) fn alloc_pose_result(
    [width, height]: [u32; 2],
    found: &[PoseDetection],
    kpt_count: usize,
    timing: Timing,
    json: CString,
) -> *mut FoloPoseResult {
    let flat: Vec<f32> = found.iter().flat_map(|d| &d.keypoints).flat_map(|k| [k.x, k.y, k.score]).collect();
    assert_eq!(flat.len(), found.len() * kpt_count * KEYPOINT_VALUES, "{kpt_count} keypoints per object");
    let (keypoints, _) = boxed_slice_into_raw(flat.into_boxed_slice());
    let (detections, num_detections) =
        boxed_slice_into_raw(found.iter().map(|d| FoloDetection::from(&d.detection)).collect());
    Box::into_raw(Box::new(FoloPoseResult {
        width,
        height,
        detections,
        num_detections,
        keypoints,
        kpt_count: kpt_count as u32,
        kpt_stride: KEYPOINT_VALUES as u32,
        timing: timing.into(),
        json: json.into_raw().cast_const(),
    }))
}

/// Frees a [`FoloPoseResult`]. Safe on NULL; free at most once.
///
/// # Safety
/// `ptr` must be NULL or a live pointer previously returned by [`alloc_pose_result`].
pub(crate) unsafe fn free_pose_result(ptr: *mut FoloPoseResult) {
    if !ptr.is_null() {
        // SAFETY: Caller guarantees `ptr` was returned by `alloc_pose_result` and has not been freed.
        let boxed = unsafe { Box::from_raw(ptr) };
        let values = boxed.num_detections * boxed.kpt_count as usize * boxed.kpt_stride as usize;
        unsafe {
            free_boxed_slice(boxed.detections, boxed.num_detections);
            free_boxed_slice(boxed.keypoints, values);
            free_struct_cstring(boxed.json);
        }
    }
}

/// One of the most likely classes of an image: id, probability and name.
pub(crate) type NamedClass = (u32, f32, CString);

/// Box a [`FoloClassifyResult`].
pub(crate) fn alloc_classify_result(
    [width, height]: [u32; 2],
    top: Vec<NamedClass>,
    scores: Vec<f32>,
    timing: Timing,
    json: CString,
) -> *mut FoloClassifyResult {
    let named =
        |(class_id, score, name): NamedClass| FoloClassScore { class_id, score, name: name.into_raw() };
    let (top, num_top) = boxed_slice_into_raw(top.into_iter().map(named).collect());
    let (scores, num_classes) = boxed_slice_into_raw(scores.into_boxed_slice());
    Box::into_raw(Box::new(FoloClassifyResult {
        width,
        height,
        top,
        num_top,
        scores,
        num_classes,
        timing: timing.into(),
        json: json.into_raw().cast_const(),
    }))
}

/// Frees a [`FoloClassifyResult`]. Safe on NULL; free at most once.
///
/// # Safety
/// `ptr` must be NULL or a live pointer previously returned by [`alloc_classify_result`].
pub(crate) unsafe fn free_classify_result(ptr: *mut FoloClassifyResult) {
    if !ptr.is_null() {
        // SAFETY: Caller guarantees `ptr` was returned by `alloc_classify_result` and has not been freed.
        let boxed = unsafe { Box::from_raw(ptr) };
        unsafe {
            if !boxed.top.is_null() {
                for i in 0..boxed.num_top {
                    free_struct_cstring((*boxed.top.add(i)).name);
                }
            }
            free_boxed_slice(boxed.top, boxed.num_top);
            free_boxed_slice(boxed.scores, boxed.num_classes);
            free_struct_cstring(boxed.json);
        }
    }
}

/// Box a [`FoloObbResult`].
pub(crate) fn alloc_obb_result(
    [width, height]: [u32; 2],
    found: &[ObbDetection],
    timing: Timing,
    json: CString,
) -> *mut FoloObbResult {
    let (detections, num_detections) =
        boxed_slice_into_raw(found.iter().map(FoloObbDetection::from).collect());
    Box::into_raw(Box::new(FoloObbResult {
        width,
        height,
        detections,
        num_detections,
        timing: timing.into(),
        json: json.into_raw().cast_const(),
    }))
}

/// Frees a [`FoloObbResult`]. Safe on NULL; free at most once.
///
/// # Safety
/// `ptr` must be NULL or a live pointer previously returned by [`alloc_obb_result`].
pub(crate) unsafe fn free_obb_result(ptr: *mut FoloObbResult) {
    if !ptr.is_null() {
        // SAFETY: Caller guarantees `ptr` was returned by `alloc_obb_result` and has not been freed.
        let boxed = unsafe { Box::from_raw(ptr) };
        unsafe {
            free_boxed_slice(boxed.detections, boxed.num_detections);
            free_struct_cstring(boxed.json);
        }
    }
}

/// A class with pixels: its id, their number, their part of the image, and its name.
pub(crate) type NamedShare = (u32, u64, f64, CString);

/// Box a [`FoloSemsegResult`].
pub(crate) fn alloc_semseg_result(
    [width, height]: [u32; 2],
    class_map: Vec<u8>,
    shares: Vec<NamedShare>,
    timing: Timing,
    json: CString,
) -> *mut FoloSemsegResult {
    let named = |(class_id, pixels, fraction, name): NamedShare| FoloClassShare {
        class_id,
        pixels,
        fraction,
        name: name.into_raw(),
    };
    let (class_map, class_map_len) = boxed_slice_into_raw(class_map.into_boxed_slice());
    let (shares, num_shares) = boxed_slice_into_raw(shares.into_iter().map(named).collect());
    Box::into_raw(Box::new(FoloSemsegResult {
        width,
        height,
        class_map,
        class_map_len,
        shares,
        num_shares,
        timing: timing.into(),
        json: json.into_raw().cast_const(),
    }))
}

/// Frees a [`FoloSemsegResult`]. Safe on NULL; free at most once.
///
/// # Safety
/// `ptr` must be NULL or a live pointer previously returned by [`alloc_semseg_result`].
pub(crate) unsafe fn free_semseg_result(ptr: *mut FoloSemsegResult) {
    if !ptr.is_null() {
        // SAFETY: Caller guarantees `ptr` was returned by `alloc_semseg_result` and has not been freed.
        let boxed = unsafe { Box::from_raw(ptr) };
        unsafe {
            if !boxed.shares.is_null() {
                for i in 0..boxed.num_shares {
                    free_struct_cstring((*boxed.shares.add(i)).name);
                }
            }
            free_boxed_slice(boxed.shares, boxed.num_shares);
            free_boxed_slice(boxed.class_map, boxed.class_map_len);
            free_struct_cstring(boxed.json);
        }
    }
}

/// Box a [`FoloDepthResult`].
pub(crate) fn alloc_depth_result(
    [width, height]: [u32; 2],
    depths: Depths,
    timing: Timing,
    json: CString,
) -> *mut FoloDepthResult {
    let (depth, depth_len) = boxed_slice_into_raw(depths.map.into_boxed_slice());
    Box::into_raw(Box::new(FoloDepthResult {
        width,
        height,
        depth,
        depth_len,
        min_depth: depths.min,
        max_depth: depths.max,
        mean_depth: depths.mean,
        timing: timing.into(),
        json: json.into_raw().cast_const(),
    }))
}

/// Frees a [`FoloDepthResult`]. Safe on NULL; free at most once.
///
/// # Safety
/// `ptr` must be NULL or a live pointer previously returned by [`alloc_depth_result`].
pub(crate) unsafe fn free_depth_result(ptr: *mut FoloDepthResult) {
    if !ptr.is_null() {
        // SAFETY: Caller guarantees `ptr` was returned by `alloc_depth_result` and has not been freed.
        let boxed = unsafe { Box::from_raw(ptr) };
        unsafe {
            free_boxed_slice(boxed.depth, boxed.depth_len);
            free_struct_cstring(boxed.json);
        }
    }
}
