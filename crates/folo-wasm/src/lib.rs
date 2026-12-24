//! FOLO detectors, ByteTrack multi-object tracking, interactive world models, and unified FOLO-Omni
//! Vision + World models in the browser: [wasm-bindgen](https://wasm-bindgen.github.io/wasm-bindgen/)
//! bindings over `folo-vision`'s predictor (`folo-*` and `folo2-*`), `ByteTracker`, `folo-world`'s
//! [`folo_world::RolloutEngine`], and `folo-omni`'s [`folo_omni::OmniRolloutEngine`] /
//! [`folo_omni::TemporalDetectEngine`] / [`folo_omni::OmniPlanner`], running on WebGPU (`folo-gpu`) or
//! the wasm CPU backend (`folo-core`, SIMD128).
//!
//! The JS API (docs/WASM.md):
//!
//! ```js
//! import init, { FoloDetector, FoloOmni, FoloTracker, FoloWorld, hasWebGpu } from "./folo-wasm/folo_wasm.js";
//! await init();
//! const det = await FoloDetector.load(bytes, { backend: "auto" }); // "auto" | "webgpu" | "cpu"
//! const res = await det.detect(imageData, undefined, undefined, { preset: "balanced", conf: 0.25 });
//! const prof = await det.profile({ budgetMs: 33.3 });
//! const tiled = await det.detectTiled(imageData, undefined, undefined, { tileSize: 640, overlap: 0.2 });
//! const tta = await det.detectTta(imageData, undefined, undefined, { hflip: true, scales: [0.83, 1.0, 1.17] });
//! const tracker = new FoloTracker({ highThresh: 0.5, lowThresh: 0.1, trackBuffer: 30 });
//! const tracks = tracker.update(res.boxes);
//! const world = await FoloWorld.load(worldBytes, { backend: "auto", precision: "auto" });
//! const initRgba = world.resetEnv("arena", 42);
//! const step = await world.step(1);
//! const omni = await FoloOmni.load(omniBytes, { backend: "auto", precision: "auto" });
//! const omniInit = omni.resetEnv("arena", 42);
//! const omniStep = await omni.step(1);
//! // res: docs/API.md's /api/predict response (including `effective`), plus `backend`
//! ```
//!
//! The logic lives in [`detector`], [`tracker`], [`world`], and [`omni`], which have no `wasm-bindgen`
//! types and are tested natively.

pub mod detector;
mod js_util;
pub mod omni;
mod omni_js;
mod runtime;
mod simd;
pub mod tracker;
mod ts_types;
pub mod world;
mod world_js;

use std::rc::Rc;

use js_sys::Promise;
use wasm_bindgen::prelude::*;

pub use detector::{
    Backend, BackendChoice, DetectOptions, DetectResult, Detector, DetectorInfo, FrameFitMode, LoadOptions,
    MAX_BROWSER_TILES, Precision, ProfileOptions, ProfileResult, TileDetectOptions, TtaDetectOptions,
};
use js_util::{
    byte_view, bytes_of, extract_rgba_source, js_err, parse_options, parse_track_boxes, parse_track_options,
    to_js,
};
pub use omni::{
    MAX_OMNI_ANTICIPATE_EVALS, MAX_OMNI_ANTICIPATE_HORIZON, MAX_OMNI_SNAPSHOTS, MAX_OMNI_SNAPSHOTS_CAP,
    OmniAnticipateOptions, OmniAnticipateOutput, OmniAnticipatedStep, OmniDetectOutput, OmniInfo,
    OmniLoadOptions, OmniPlanAndStepOutput, OmniPlanOptions, OmniPolicyInfo, OmniResetOutput, OmniRuntime,
    OmniStepOptions, OmniStepOutput, OmniTemporalOptions, OmniTemporalOutput,
};
pub use omni_js::FoloOmni;
pub use tracker::{
    TrackInputBox, TrackStateLabel, TrackedBox, Tracker, TrackerConfig, TrackerInfo, TrackerOptions,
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

/// Module start: route Rust panics to `console.error` (instead of a bare "unreachable").
#[wasm_bindgen(start)]
pub fn start() {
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

/// RAII wrapper returning the pooled RGBA input buffer to [`Detector`] when an async call completes.
struct PooledBytes {
    inner: Rc<Detector>,
    buf: Vec<u8>,
}

impl Drop for PooledBytes {
    fn drop(&mut self) {
        let buf = std::mem::take(&mut self.buf);
        self.inner.return_rgba_buffer(buf);
    }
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

fn is_present_js(v: &Option<JsValue>) -> bool {
    v.as_ref().is_some_and(|val| !val.is_undefined() && !val.is_null())
}

/// A FOLO detector (`folo-*` or `folo2-*`) loaded from `.folo` bytes. Create with `FoloDetector.load`; call
/// `free()` to release it.
#[wasm_bindgen]
pub struct FoloDetector {
    inner: Rc<Detector>,
}

impl FoloDetector {
    /// Validate JS arguments and copy RGBA pixels into a pooled WASM buffer synchronously before any `.await`.
    fn prepare_rgba_call<O: serde::de::DeserializeOwned + Default>(
        &self,
        image: JsValue,
        width: Option<JsValue>,
        height: Option<JsValue>,
        options_: Option<JsValue>,
        op: &str,
    ) -> Result<(PooledBytes, u32, u32, O), JsValue> {
        let (data, w, h, expected) = extract_rgba_source(&image, width.as_ref(), height.as_ref(), op)?;
        let (view, byte_len) = byte_view(&data, op)?;
        let len_err = |got: usize| {
            js_err(format!("{op}: expected {expected} RGBA bytes for a {w}x{h} image, got {got}"))
        };
        if byte_len != expected {
            return Err(len_err(byte_len));
        }
        let opts: O = parse_options(options_.as_ref())?;
        let mut pooled =
            PooledBytes { inner: self.inner.clone(), buf: self.inner.take_rgba_buffer(expected) };
        if let Some(view) = view {
            if view.length() as usize != expected {
                return Err(len_err(view.length() as usize));
            }
            view.copy_to(&mut pooled.buf);
        }
        Ok((pooled, w, h, opts))
    }

    fn run_rgba_call<O, F, Fut>(
        &self,
        image: JsValue,
        width: Option<JsValue>,
        height: Option<JsValue>,
        options_: Option<JsValue>,
        op: &str,
        run: F,
    ) -> Promise
    where
        O: serde::de::DeserializeOwned + Default + 'static,
        F: FnOnce(Rc<Detector>, PooledBytes, u32, u32, O) -> Fut + 'static,
        Fut: std::future::Future<Output = Result<DetectResult, String>> + 'static,
    {
        let prepared = self.prepare_rgba_call::<O>(image, width, height, options_, op);
        let inner = self.inner.clone();
        wasm_bindgen_futures::future_to_promise(async move {
            let (rgba, w, h, opts) = prepared?;
            let res = run(inner, rgba, w, h, opts).await.map_err(js_err)?;
            to_js(&res)
        })
    }

    fn prepare_profile_call(
        &self,
        image_or_opts: Option<JsValue>,
        width: Option<JsValue>,
        height: Option<JsValue>,
        options_: Option<JsValue>,
    ) -> Result<ParsedProfileCall, JsValue> {
        let Some(first) = image_or_opts.filter(|v| !v.is_undefined() && !v.is_null()) else {
            if is_present_js(&width) || is_present_js(&height) {
                return Err(js_err(
                    "profile: width and height cannot be passed without an image (use profile(options) or profile(null, undefined, undefined, options))",
                ));
            }
            let opts: ProfileOptions = parse_options(options_.as_ref())?;
            return Ok((None, opts));
        };
        let has_tail = is_present_js(&width) || is_present_js(&height) || is_present_js(&options_);
        if !has_tail && !is_image_arg(&first)? {
            let opts: ProfileOptions = parse_options(Some(&first))?;
            return Ok((None, opts));
        }
        let (rgba, w, h, opts) =
            self.prepare_rgba_call::<ProfileOptions>(first, width, height, options_, "profile")?;
        Ok((Some((rgba, w, h)), opts))
    }
}

#[wasm_bindgen]
impl FoloDetector {
    /// Load a `.folo` file (`Uint8Array` or `ArrayBuffer`, `folo-*` or `folo2-*`) onto WebGPU or the CPU
    /// (`options.backend`). (TypeScript: declared in the custom section.)
    #[wasm_bindgen(skip_typescript)]
    pub async fn load(bytes: JsValue, options_: Option<JsValue>) -> Result<FoloDetector, JsValue> {
        let bytes = bytes_of(&bytes, "load")?;
        let opts: LoadOptions = parse_options(options_.as_ref())?;
        let det = Detector::load(bytes, opts).await.map_err(js_err)?;
        Ok(FoloDetector { inner: Rc::new(det) })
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

    /// Detect objects. `image` is an `ImageData` (or `{ data, width, height }`; `width` / `height` may then be
    /// omitted) or raw RGBA bytes with `width` and `height`. Resolves to the /api/predict response shape.
    /// (TypeScript: declared in the custom section.)
    #[wasm_bindgen(skip_typescript)]
    pub fn detect(
        &self,
        image: JsValue,
        width: Option<JsValue>,
        height: Option<JsValue>,
        options_: Option<JsValue>,
    ) -> Promise {
        self.run_rgba_call::<DetectOptions, _, _>(
            image,
            width,
            height,
            options_,
            "detect",
            |inner, rgba, w, h, opts| async move { inner.detect(&rgba.buf, w, h, opts).await },
        )
    }

    /// Detect objects using SAHI overlapping tiled inference. Resolves to the /api/predict response shape.
    /// (TypeScript: declared in the custom section.)
    #[wasm_bindgen(js_name = detectTiled, skip_typescript)]
    pub fn detect_tiled(
        &self,
        image: JsValue,
        width: Option<JsValue>,
        height: Option<JsValue>,
        options_: Option<JsValue>,
    ) -> Promise {
        self.run_rgba_call::<TileDetectOptions, _, _>(
            image,
            width,
            height,
            options_,
            "detectTiled",
            |inner, rgba, w, h, opts| async move { inner.detect_tiled(&rgba.buf, w, h, opts).await },
        )
    }

    /// Detect objects using multi-scale and/or horizontal-flip Test-Time Augmentation. Resolves to the
    /// /api/predict response shape. (TypeScript: declared in the custom section.)
    #[wasm_bindgen(js_name = detectTta, skip_typescript)]
    pub fn detect_tta(
        &self,
        image: JsValue,
        width: Option<JsValue>,
        height: Option<JsValue>,
        options_: Option<JsValue>,
    ) -> Promise {
        self.run_rgba_call::<TtaDetectOptions, _, _>(
            image,
            width,
            height,
            options_,
            "detectTta",
            |inner, rgba, w, h, opts| async move { inner.detect_tta(&rgba.buf, w, h, opts).await },
        )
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
        wasm_bindgen_futures::future_to_promise(async move {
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

/// Stateful ByteTrack multi-object tracker for frame-by-frame browser detection streams.
/// Create with `new FoloTracker(options?)`; call `free()` to release it.
#[wasm_bindgen]
pub struct FoloTracker {
    inner: Tracker,
}

#[wasm_bindgen]
impl FoloTracker {
    /// Create a new ByteTrack multi-object tracker with optional configuration (`FoloTrackOptions`).
    #[wasm_bindgen(constructor)]
    pub fn new(
        #[wasm_bindgen(unchecked_optional_param_type = "FoloTrackOptions")] options: Option<JsValue>,
    ) -> Result<FoloTracker, JsValue> {
        let opts = parse_track_options(options.as_ref())?;
        let inner = Tracker::new(opts).map_err(js_err)?;
        Ok(FoloTracker { inner })
    }

    /// Advance the tracker by one frame with an array of detection boxes (`FoloBox[]` or `FoloTrackInputBox[]`)
    /// and return all active confirmed tracked boxes sorted by ascending `track_id`.
    #[wasm_bindgen(unchecked_return_type = "FoloTrackedBox[]")]
    pub fn update(
        &mut self,
        #[wasm_bindgen(unchecked_param_type = "FoloTrackInputBox[]")] boxes: JsValue,
    ) -> Result<JsValue, JsValue> {
        let parsed = parse_track_boxes(&boxes)?;
        let tracks = self.inner.update(&parsed);
        to_js(&tracks)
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
