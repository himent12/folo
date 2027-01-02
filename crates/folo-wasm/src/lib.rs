//! FOLO detectors, instance and semantic segmentation, pose estimation, oriented boxes, image classification,
//! monocular depth, multi-object tracking, interactive world models, and unified FOLO-Omni Vision + World models in the
//! browser:
//! [wasm-bindgen](https://wasm-bindgen.github.io/wasm-bindgen/) bindings over `folo-vision`'s predictor (`folo-*` and
//! `folo2-*`), task models and trackers, `folo-world`'s [`folo_world::RolloutEngine`], and `folo-omni`'s [`folo_omni::OmniRolloutEngine`] /
//! [`folo_omni::TemporalDetectEngine`] / [`folo_omni::OmniPlanner`], running on WebGPU (`folo-gpu`) or
//! the wasm CPU backend (`folo-core`, SIMD128).
//!
//! The JS API (docs/WASM.md):
//!
//! ```js
//! import init, {
//!   FoloClassifier, FoloDepth, FoloDetector, FoloObbDetector, FoloOmni, FoloPoseEstimator, FoloSegmenter, FoloSemSeg,
//!   FoloTracker, FoloWorld, hasWebGpu, inspectModelTask,
//! } from "./folo-wasm/folo_wasm.js";
//! await init();
//! const det = await FoloDetector.load(bytes, { backend: "auto" }); // "auto" | "webgpu" | "cpu"
//! const res = await det.detect(imageData, undefined, undefined, { preset: "balanced", conf: 0.25 });
//! const prof = await det.profile({ budgetMs: 33.3 });
//! const tiled = await det.detectTiled(imageData, undefined, undefined, { tileSize: 640, overlap: 0.2 });
//! const tta = await det.detectTta(imageData, undefined, undefined, { hflip: true, scales: [0.83, 1.0, 1.17] });
//! const cars = await det.detect(imageData, undefined, undefined, { classes: ["car", 7], agnosticNms: true });
//! const tracker = new FoloTracker({ kind: "botsort", highThresh: 0.5, lowThresh: 0.1, trackBuffer: 30 });
//! const tracks = tracker.update(res.boxes, imageData); // kind: "bytetrack" (default) | "botsort" | "ocsort"
//! const task = inspectModelTask(taskBytes); // "detect" | "segment" | "pose" | "obb" | "classify" | "semseg" | ..
//! const seg = await FoloSegmenter.load(segmentBytes, { backend: "auto" });
//! const masks = await seg.predict(imageData, undefined, undefined, { masks: "polygons" }); // or "rle"
//! const pose = await FoloPoseEstimator.load(poseBytes, { backend: "auto" });
//! const people = await pose.predict(imageData); // boxes[i].keypoints: [[x, y, visibility], ..]
//! const obb = await FoloObbDetector.load(obbBytes, { backend: "auto" });
//! const ships = await obb.predict(imageData); // boxes[i]: { cx, cy, w, h, angle, corners, .. }
//! const cls = await FoloClassifier.load(classifyBytes, { backend: "auto" });
//! const { top } = await cls.predict(imageData, undefined, undefined, { topK: 3 }); // [{ class, name, score }, ..]
//! const semseg = await FoloSemSeg.load(semsegBytes, { backend: "auto" });
//! const { mask, classes } = await semseg.predict(imageData); // mask.data[y * mask.width + x]: class id
//! ctx.putImageData(new ImageData(semseg.overlayRgba(mask, imageData), imageData.width), 0, 0);
//! const estimator = await FoloDepth.load(depthBytes, { backend: "auto" });
//! const { depth } = await estimator.predict(imageData); // depth.data[y * depth.width + x]: metres, for metric data
//! ctx.putImageData(new ImageData(estimator.colorize(depth), depth.width), 0, 0);
//! const world = await FoloWorld.load(worldBytes, { backend: "auto", precision: "auto" });
//! const initRgba = world.resetEnv("arena", 42);
//! const step = await world.step(1);
//! const omni = await FoloOmni.load(omniBytes, { backend: "auto", precision: "auto" });
//! const omniInit = omni.resetEnv("arena", 42);
//! const omniStep = await omni.step(1);
//! // res: docs/API.md's /api/predict response (including `effective`), plus `backend`
//! ```
//!
//! The logic lives in [`detector`], [`tasks`], [`tracker`], [`world`], and [`omni`], which have no `wasm-bindgen`
//! types and are tested natively.

macro_rules! bail_if {
    ($cond:expr, $err:expr $(,)?) => {
        if $cond {
            return Err($err);
        }
    };
}

/// Generates concise one-expression methods and functions while preserving docs and signatures.
macro_rules! delegate_methods {
    () => {};
    (@gen [$($head:tt)*] [$($g:tt)*] > ($($args:tt)*) $(-> $ret:ty)? => $body:expr; $($rest:tt)*) => {
        $($head)* < $($g)* > ($($args)*) $(-> $ret)? { $body }
        delegate_methods!($($rest)*);
    };
    (@gen [$($head:tt)*] [$($g:tt)*] > ($($args:tt)*) $(-> $ret:ty)? { $($body:tt)* } $($rest:tt)*) => {
        $($head)* < $($g)* > ($($args)*) $(-> $ret)? { $($body)* }
        delegate_methods!($($rest)*);
    };
    (@gen [$($head:tt)*] [$($g:tt)*] >> ($($args:tt)*) $(-> $ret:ty)? => $body:expr; $($rest:tt)*) => {
        $($head)* < $($g)* > > ($($args)*) $(-> $ret)? { $body }
        delegate_methods!($($rest)*);
    };
    (@gen [$($head:tt)*] [$($g:tt)*] >> ($($args:tt)*) $(-> $ret:ty)? { $($body:tt)* } $($rest:tt)*) => {
        $($head)* < $($g)* > > ($($args)*) $(-> $ret)? { $($body)* }
        delegate_methods!($($rest)*);
    };
    (@gen [$($head:tt)*] [$($g:tt)*] $t:tt $($rest:tt)*) => {
        delegate_methods!(@gen [$($head)*] [$($g)* $t] $($rest)*);
    };
    ($(#[$m:meta])* $vis:vis fn $name:ident < $($rest:tt)*) => { delegate_methods!(@gen [$(#[$m])* $vis fn $name] [] $($rest)*); };
    ($(#[$m:meta])* $vis:vis fn $name:ident($($args:tt)*) $(-> $ret:ty)? => $body:expr; $($rest:tt)*) => {
        $(#[$m])* $vis fn $name($($args)*) $(-> $ret)? { $body }
        delegate_methods!($($rest)*);
    };
    ($(#[$m:meta])* $vis:vis fn $name:ident($($args:tt)*) $(-> $ret:ty)? { $($body:tt)* } $($rest:tt)*) => {
        $(#[$m])* $vis fn $name($($args)*) $(-> $ret)? { $($body)* }
        delegate_methods!($($rest)*);
    };
}

pub mod detector;
mod js_util;
pub mod omni;
mod omni_js;
mod runtime;
mod simd;
pub mod tasks;
mod tasks_js;
pub mod tracker;
mod ts_tasks;
mod ts_types;
pub mod world;
mod world_js;

use std::rc::Rc;

use js_sys::Promise;
use wasm_bindgen::prelude::*;

pub use detector::{
    Backend, BackendChoice, ClassRef, DetectOptions, DetectResult, Detector, DetectorInfo, FrameFitMode,
    LoadOptions, MAX_BROWSER_TILES, Precision, ProfileOptions, ProfileResult, TileDetectOptions,
    TtaDetectOptions,
};
use js_util::{
    ImageCall, bytes_of, catch_crash, js_err, js_present, parse_frame_count, parse_options,
    parse_track_boxes, parse_track_options, prepare_rgba_input, promise, to_js,
};
pub use omni::{
    MAX_OMNI_ANTICIPATE_EVALS, MAX_OMNI_ANTICIPATE_HORIZON, MAX_OMNI_SNAPSHOTS, MAX_OMNI_SNAPSHOTS_CAP,
    OmniAnticipateOptions, OmniAnticipateOutput, OmniAnticipatedStep, OmniDetectOutput, OmniInfo,
    OmniLoadOptions, OmniPlanAndStepOutput, OmniPlanOptions, OmniPolicyInfo, OmniResetOutput, OmniRuntime,
    OmniStepOptions, OmniStepOutput, OmniTemporalOptions, OmniTemporalOutput,
};
pub use omni_js::FoloOmni;
use runtime::{PooledBytes, RgbaPool};
pub use tasks::{
    ClassScore, ClassShare, Classifier, ClassifyOptions, ClassifyResult, DepthEstimator, DepthOptions,
    DepthPaintOptions, DepthPrediction, DepthResult, MaskFormat, MaskRle, ObbDetector, ObbResult,
    OrientedBox, PaintOptions, PoseBox, PoseEstimator, PoseResult, SegmentBox, SegmentOptions, SegmentResult,
    Segmenter, SemSegOptions, SemSegResult, SemSegmenter, TaskInfo, TaskOptions, TaskResult,
    inspect_model_task,
};
pub use tasks_js::{
    FoloClassifier, FoloDepth, FoloObbDetector, FoloPoseEstimator, FoloSegmenter, FoloSemSeg,
};
pub use tracker::{
    BotSortSettings, OcSortSettings, TrackInputBox, TrackStateLabel, TrackedBox, Tracker, TrackerConfig,
    TrackerInfo, TrackerOptions,
};
pub use world::{
    MAX_WORLD_SNAPSHOTS, WorldActionValue, WorldInfo, WorldLoadOptions, WorldNoiseMode,
    WorldPlanAndStepOutput, WorldPlanOptions, WorldPlanResult, WorldPlanStrategy, WorldPrecision,
    WorldPrecisionChoice, WorldRuntime, WorldStepOptions, WorldStepOutput,
};
pub use world_js::FoloWorld;

#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(js_namespace = console, js_name = error)]
    fn console_error(msg: &str);
}

/// Most bytes of free CPU buffers that the engine keeps for reuse. It reuses a buffer only for exactly the same length, so
/// each new picture shape adds its own, and the memory of a page never shrinks. With the engine's default of 1 GiB,
/// folo-n at 640 needed 712 MiB after all 39 picture shapes. It needs 140 MiB with this limit and is as fast.
const BUFFER_CACHE_LIMIT: usize = 64 << 20;

/// Module start: route Rust panics to `console.error` (instead of a bare "unreachable") and limit the buffer cache.
#[wasm_bindgen(start)]
pub fn start() {
    folo_core::cpu::set_buffer_cache_limit(BUFFER_CACHE_LIMIT);
    std::panic::set_hook(Box::new(|info| console_error(&format!("folo-wasm panicked: {info}"))));
}

/// Whether the page exposes WebGPU (`navigator.gpu`). `auto` loading still checks that a device works.
#[wasm_bindgen(js_name = hasWebGpu)]
pub fn has_webgpu() -> bool {
    let nav = js_sys::Reflect::get(&js_sys::global(), &"navigator".into()).unwrap_or(JsValue::UNDEFINED);
    !nav.is_undefined()
        && js_sys::Reflect::get(&nav, &"gpu".into()).is_ok_and(|g| !g.is_undefined() && !g.is_null())
}

/// The crate version.
#[wasm_bindgen]
pub fn version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}

/// True when `v` is an image input (`Uint8Array` / `Uint8ClampedArray` or object carrying a defined `data` field).
fn is_image_arg(v: &JsValue) -> Result<bool, JsValue> {
    if v.is_instance_of::<js_sys::Uint8Array>() || v.is_instance_of::<js_sys::Uint8ClampedArray>() {
        return Ok(true);
    }
    if !v.is_object() {
        return Ok(false);
    }
    let data = js_sys::Reflect::get(v, &"data".into())
        .map_err(|_| js_err("profile: cannot read property `data`"))?;
    Ok(!data.is_undefined())
}

type ParsedProfileCall = (Option<(PooledBytes, u32, u32)>, ProfileOptions);

/// A FOLO detector (`folo-*` or `folo2-*`) loaded from `.folo` bytes. Create with `FoloDetector.load`; call
/// `free()` to release it.
#[wasm_bindgen]
pub struct FoloDetector {
    inner: Rc<Detector>,
    pool: Rc<RgbaPool>,
}

impl FoloDetector {
    fn prepare_profile_call(
        &self,
        image_or_opts: Option<JsValue>,
        width: Option<JsValue>,
        height: Option<JsValue>,
        options_: Option<JsValue>,
    ) -> Result<ParsedProfileCall, JsValue> {
        let Some(first) = image_or_opts.filter(|v| !v.is_undefined() && !v.is_null()) else {
            bail_if!(
                js_present(width.as_ref()).is_some() || js_present(height.as_ref()).is_some(),
                js_err(
                    "profile: width and height cannot be passed without an image (use profile(options) or profile(null, undefined, undefined, options))"
                )
            );
            return Ok((None, parse_options(options_.as_ref())?));
        };
        let has_tail = js_present(width.as_ref()).is_some()
            || js_present(height.as_ref()).is_some()
            || js_present(options_.as_ref()).is_some();
        if !has_tail && !is_image_arg(&first)? {
            return Ok((None, parse_options(Some(&first))?));
        }
        let (rgba, w, h, opts) =
            ImageCall { image: first, width, height, options: options_ }.read("profile", &self.pool)?;
        Ok((Some((rgba, w, h)), opts))
    }
}

#[wasm_bindgen]
impl FoloDetector {
    /// Load a `.folo` file (`Uint8Array` or `ArrayBuffer`, `folo-*` or `folo2-*`) onto WebGPU or the CPU
    /// (`options.backend`). (TypeScript: declared in the custom section.)
    #[wasm_bindgen(skip_typescript)]
    pub async fn load(bytes: JsValue, options_: Option<JsValue>) -> Result<FoloDetector, JsValue> {
        catch_crash(async move {
            let bytes = bytes_of(&bytes, "load")?;
            let opts: LoadOptions = parse_options(options_.as_ref())?;
            let det = Detector::load(bytes, opts).await.map_err(js_err)?;
            Ok(FoloDetector { inner: Rc::new(det), pool: Rc::default() })
        })
        .await
    }

    /// `"webgpu"` or `"cpu"`.
    #[wasm_bindgen(getter)]
    pub fn backend(&self) -> String {
        self.inner.backend().as_str().to_string()
    }

    /// Backend, adapter, fallback reason, model and class details.
    #[wasm_bindgen(unchecked_return_type = "FoloDetectorInfo")]
    pub fn info(&self) -> Result<JsValue, JsValue> {
        to_js(&self.inner.info())
    }

    /// Profile `fast`, `balanced`, and `accurate` presets on this detector's live WebGPU or CPU backend and
    /// recommend the best preset for a latency budget. Accepts `(options?)` (synthetic 640×480 probe) or
    /// `(image, width?, height?, options?)`. (TypeScript: declared in the custom section.)
    #[wasm_bindgen(skip_typescript)]
    pub fn profile(
        &self,
        image_or_opts: Option<JsValue>,
        width: Option<JsValue>,
        height: Option<JsValue>,
        options_: Option<JsValue>,
    ) -> Promise {
        let prepared = self.prepare_profile_call(image_or_opts, width, height, options_);
        let inner = self.inner.clone();
        promise(async move {
            let (probe, opts) = prepared?;
            let res = match &probe {
                Some((rgba, w, h)) => inner.profile(Some((&rgba.buf, *w, *h)), opts).await,
                None => inner.profile(None, opts).await,
            }
            .map_err(js_err)?;
            to_js(&res)
        })
    }
}

macro_rules! detector_image_methods {
    ($($(#[$meta:meta])* fn $fn:ident($op:literal);)*) => {
        #[wasm_bindgen]
        impl FoloDetector {
            $(
                $(#[$meta])*
                pub fn $fn(
                    &self,
                    image: JsValue,
                    width: Option<JsValue>,
                    height: Option<JsValue>,
                    options_: Option<JsValue>,
                ) -> Promise {
                    let inner = self.inner.clone();
                    ImageCall { image, width, height, options: options_ }.run(
                        $op,
                        &self.pool,
                        |rgba, w, h, opts| async move { inner.$fn(&rgba.buf, w, h, opts).await },
                    )
                }
            )*
        }
    };
}

detector_image_methods! {
    /// Detect objects. `image` is an `ImageData` (or `{ data, width, height }`; `width` / `height` may then be
    /// omitted) or raw RGBA bytes with `width` and `height`. Resolves to the /api/predict response shape.
    /// (TypeScript: declared in the custom section.)
    #[wasm_bindgen(skip_typescript)]
    fn detect("detect");
    /// Detect objects using SAHI overlapping tiled inference. Resolves to the /api/predict response shape.
    /// (TypeScript: declared in the custom section.)
    #[wasm_bindgen(js_name = detectTiled, skip_typescript)]
    fn detect_tiled("detectTiled");
    /// Detect objects using multi-scale and/or horizontal-flip Test-Time Augmentation. Resolves to the
    /// /api/predict response shape. (TypeScript: declared in the custom section.)
    #[wasm_bindgen(js_name = detectTta, skip_typescript)]
    fn detect_tta("detectTta");
}

/// Stateful multi-object tracker (ByteTrack, BoT-SORT or OC-SORT) for frame-by-frame browser detection streams.
/// Create with `new FoloTracker(options?)`; call `free()` to release it.
#[wasm_bindgen]
pub struct FoloTracker {
    inner: Tracker,
    pool: Rc<RgbaPool>,
}

#[wasm_bindgen]
impl FoloTracker {
    /// Create a new multi-object tracker with optional configuration (`FoloTrackOptions`).
    #[wasm_bindgen(constructor)]
    pub fn new(
        #[wasm_bindgen(unchecked_optional_param_type = "FoloTrackOptions")] options: Option<JsValue>,
    ) -> Result<FoloTracker, JsValue> {
        let opts = parse_track_options(options.as_ref())?;
        let inner = Tracker::new(opts).map_err(js_err)?;
        Ok(FoloTracker { inner, pool: Rc::default() })
    }

    /// Advance the tracker by one frame with an array of detection boxes (`FoloBox[]`, `FoloTrackInputBox[]`, or the
    /// `boxes` of a segmentation or pose result) and return all active confirmed tracked boxes sorted by ascending
    /// `track_id`. Pass the frame's image too if `info().usesFrames`: camera motion compensation and matching by
    /// appearance need it, and are skipped for a frame without one. Other trackers do not read the image.
    #[wasm_bindgen(unchecked_return_type = "FoloTrackedBox[]")]
    pub fn update(
        &mut self,
        #[wasm_bindgen(unchecked_param_type = "FoloTrackInputBox[]")] boxes: JsValue,
        #[wasm_bindgen(unchecked_optional_param_type = "FoloImage")] image: Option<JsValue>,
        #[wasm_bindgen(unchecked_optional_param_type = "number")] width: Option<JsValue>,
        #[wasm_bindgen(unchecked_optional_param_type = "number")] height: Option<JsValue>,
    ) -> Result<JsValue, JsValue> {
        let parsed = parse_track_boxes(&boxes)?;
        let tracks = match js_present(image.as_ref()).filter(|_| self.inner.uses_frames()) {
            Some(image) => {
                let (rgba, w, h) =
                    prepare_rgba_input(image, width.as_ref(), height.as_ref(), "update", &self.pool)?;
                self.inner.update_with_frame(&parsed, &rgba.buf, w, h).map_err(js_err)?
            }
            None => self.inner.update(&parsed),
        };
        to_js(&tracks)
    }

    /// Note that `frames` camera frames passed without an `update`, so that the next one moves and ages every track by
    /// them too. Calls add up. Throws if `frames` is not a non-negative integer.
    #[wasm_bindgen(js_name = skipFrames)]
    pub fn skip_frames(
        &mut self,
        #[wasm_bindgen(unchecked_param_type = "number")] frames: JsValue,
    ) -> Result<(), JsValue> {
        self.inner.skip_frames(parse_frame_count(&frames, "skipFrames")?);
        Ok(())
    }

    /// Clear all active, tentative, and lost tracks and reset frame and track ID counters.
    pub fn reset(&mut self) {
        self.inner.reset();
    }

    /// Return the resolved validated tracker configuration.
    #[wasm_bindgen(unchecked_return_type = "FoloTrackConfig")]
    pub fn config(&self) -> Result<JsValue, JsValue> {
        to_js(&self.inner.config())
    }

    /// Return current frame/track counters alongside the resolved configuration.
    #[wasm_bindgen(unchecked_return_type = "FoloTrackerInfo")]
    pub fn info(&self) -> Result<JsValue, JsValue> {
        to_js(&self.inner.info())
    }
}
