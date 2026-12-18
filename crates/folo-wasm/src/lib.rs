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
//! const res = await det.detect(imageData, undefined, undefined, { conf: 0.25, iou: 0.7, maxDet: 300 });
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
//! // res: docs/API.md's /api/predict response, plus `backend`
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
pub mod world;
mod world_js;

use std::rc::Rc;

use js_sys::Promise;
use wasm_bindgen::prelude::*;

pub use detector::{
    Backend, BackendChoice, DetectOptions, DetectResult, Detector, DetectorInfo, FrameFitMode, LoadOptions,
    MAX_BROWSER_TILES, Precision, TileDetectOptions, TtaDetectOptions,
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

#[wasm_bindgen(typescript_custom_section)]
const TS_TYPES: &'static str = r#"
/** Options of `FoloDetector.load`. */
export interface FoloLoadOptions {
  backend?: "auto" | "webgpu" | "cpu";
  modelId?: string;
  imgsz?: number;
  precision?: "f32" | "f16" | "int8";
}

/** How an arbitrary-aspect RGBA frame is fitted into a fixed-size `FoloOmni` model input. */
export type FoloFrameFitMode = "stretch" | "letterbox";

/** Options of `FoloDetector.detect` and `FoloOmni.detect`, with /api/predict's defaults. */
export interface FoloDetectOptions {
  conf?: number;
  iou?: number;
  maxDet?: number;
  perClassConf?: Record<number, number>;
  confInclusive?: boolean;
  /** Frame fitting mode for `FoloOmni.detect`: `"stretch"` (default) or `"letterbox"` (aspect-preserving). */
  fitMode?: FoloFrameFitMode;
}

export type FoloTileMergeMetric = "ios" | "iou";
export type FoloBoxFusion = "none" | "vote" | "dfl" | "sebf";

/** Options of `FoloDetector.detectTiled` (SAHI overlapping tiled inference). */
export interface FoloTileDetectOptions extends FoloDetectOptions {
  tileSize?: number;
  tileWidth?: number;
  tileHeight?: number;
  overlap?: number;
  overlapX?: number;
  overlapY?: number;
  fullImage?: boolean;
  fullImagePass?: boolean;
  tileBatch?: number;
  mergeMetric?: FoloTileMergeMetric;
  mergeThreshold?: number;
  mergeIou?: number;
  mergeFusion?: FoloBoxFusion;
  classAgnostic?: boolean;
}

/** Options of `FoloDetector.detectTta` (Test-Time Augmentation). */
export interface FoloTtaDetectOptions extends FoloDetectOptions {
  hflip?: boolean;
  scales?: number[];
  mergeIou?: number;
  mergeFusion?: FoloBoxFusion;
  classAgnostic?: boolean;
}

/** docs/API.md's ScoredBox. */
export interface FoloBox {
  class: number;
  name: string;
  score: number;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

/** docs/API.md's /api/predict response, plus the backend that ran it. */
export interface FoloDetectResult {
  model_id: string;
  image: { width: number; height: number };
  boxes: FoloBox[];
  timing: { preprocess_ms: number; inference_ms: number; postprocess_ms: number; total_ms: number };
  device: string;
  backend: "webgpu" | "cpu";
}

/** `FoloDetector.info()`. */
export interface FoloDetectorInfo {
  backend: "webgpu" | "cpu";
  device: string;
  adapter: string | null;
  fallback: string | null;
  precision: "f32" | "f16" | "int8";
  precisionFallback: string | null;
  simd128: boolean;
  threads: number;
  family: "folo" | "folo2";
  arch: string;
  headMode: "o2m" | "o2o";
  hasO2o: boolean;
  hasIouHead: boolean;
  imgsz: number;
  classes: string[];
  modelId: string;
}

export type FoloImage = ImageData | { data: Uint8Array | Uint8ClampedArray; width: number; height: number } | Uint8Array | Uint8ClampedArray;

/** Options of `new FoloTracker(options?)` (ByteTrack multi-object tracking). */
export interface FoloTrackOptions {
  highThresh?: number;
  lowThresh?: number;
  newTrackThresh?: number;
  matchIou?: number;
  secondMatchIou?: number;
  tentativeMatchIou?: number;
  trackBuffer?: number;
  minHits?: number;
  classAware?: boolean;
  classes?: string[];
}

export interface FoloTrackConfig {
  highThresh: number;
  lowThresh: number;
  newTrackThresh: number;
  matchIou: number;
  secondMatchIou: number;
  tentativeMatchIou: number;
  trackBuffer: number;
  minHits: number;
  classAware: boolean;
}

export interface FoloTrackInputBox {
  class: number;
  name?: string;
  score: number;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

export type FoloTrackState = "tracked";

export interface FoloTrackedBox extends FoloBox {
  track_id: number;
  age: number;
  hits: number;
  state: FoloTrackState;
}

export interface FoloTrackerInfo {
  frameId: number;
  activeTracks: number;
  lostTracks: number;
  config: FoloTrackConfig;
}

export interface FoloDetector {
  detect(image: FoloImage, width?: number, height?: number, options?: FoloDetectOptions): Promise<FoloDetectResult>;
  detectTiled(image: FoloImage, width?: number, height?: number, options?: FoloTileDetectOptions): Promise<FoloDetectResult>;
  detectTta(image: FoloImage, width?: number, height?: number, options?: FoloTtaDetectOptions): Promise<FoloDetectResult>;
}
export declare namespace FoloDetector {
  function load(bytes: Uint8Array | ArrayBuffer, options?: FoloLoadOptions): Promise<FoloDetector>;
}

/** Active execution backend of `FoloDetector`, `FoloWorld`, or `FoloOmni`. */
export type FoloBackend = "webgpu" | "cpu";

/** Rectified Flow ODE solver for `FoloWorld`. */
export type WorldOdeSolver = "euler" | "midpoint" | "heun" | "unipc2";

/** Requested precision for `FoloWorld.load`. */
export type WorldPrecisionChoice = "auto" | "f16" | "f32";

/** Active floating precision of a loaded `FoloWorld`. */
export type WorldPrecision = "f32" | "f16";

/** Action space of a loaded world model (`WorldInfo.actionSpace`). */
export type WorldActionSpace =
  | { kind: "discrete"; names: string[] }
  | { kind: "continuous"; dim: number; names: string[]; low: number[]; high: number[] };

/** Options of `FoloWorld.load` and `FoloWorld.loadWithVae`. */
export interface WorldLoadOptions {
  backend?: "auto" | "webgpu" | "cpu";
  precision?: WorldPrecisionChoice;
  solver?: WorldOdeSolver;
  denoiseSteps?: number;
  seed?: number;
  /** Optional paired `world-vae` `.folo` bytes for latent-space models (accepted by `FoloWorld.load`). */
  vaeBytes?: Uint8Array | ArrayBuffer;
}

/** Per-step or configuration override options of `FoloWorld.step` and `FoloWorld.setSampleConfig`. */
export interface WorldStepOptions {
  solver?: WorldOdeSolver;
  denoiseSteps?: number;
  cfgScale?: number;
}

/** `FoloWorld.info()`. */
export interface WorldInfo {
  arch: string;
  width: number;
  height: number;
  contextFrames: number;
  latentSpace: boolean;
  memoryChannels: number;
  defaultSolver: WorldOdeSolver;
  defaultDenoiseSteps: number;
  actionSpace: WorldActionSpace;
  predictReward: boolean;
  predictDone: boolean;
  params: number;
  backend: FoloBackend;
  precision: WorldPrecision;
  device: string;
  adapter: string | null;
  fallback: string | null;
  precisionFallback: string | null;
  simd128: boolean;
  threads: number;
  shadowEnv: string | null;
}

/** Resolved output of `FoloWorld.step`. */
export interface WorldStepJsResult {
  step: number;
  width: number;
  height: number;
  rgba: Uint8Array;
  reward: number | null;
  done: boolean | null;
  latencyMs: number;
  realRgba: Uint8Array | null;
  realReward: number | null;
  realDone: boolean | null;
}

/** MPC planning strategy for `FoloWorld.plan` and `FoloWorld.planAndStep`. */
export type WorldPlanStrategy = "exhaustive" | "beam" | "cem" | "mppi";

/** Parallel noise sharing mode for `FoloWorld.plan` (`"shared"` CRN or `"independent"`). */
export type WorldNoiseMode = "shared" | "independent";

/** Action value returned by `FoloWorld.plan` (discrete index or continuous vector). */
export type WorldActionValue = number | number[];

/** Options of `FoloWorld.plan` and `FoloWorld.planAndStep`. */
export interface WorldPlanOptions {
  strategy?: WorldPlanStrategy;
  horizon?: number;
  branches?: number;
  beamWidth?: number;
  iterations?: number;
  elites?: number;
  temperature?: number;
  discount?: number;
  terminalPenalty?: number;
  survivalWeighting?: boolean;
  warmStart?: boolean;
  actionRepeat?: number;
  initStd?: number;
  minStd?: number;
  momentum?: number;
  noiseMode?: WorldNoiseMode;
  seed?: number;
  solver?: WorldOdeSolver;
  denoiseSteps?: number;
  cfgScale?: number;
}

/** Resolved output of `FoloWorld.plan`. */
export interface WorldPlanResult {
  strategy: WorldPlanStrategy;
  action: WorldActionValue;
  actionIndex: number | null;
  actionName: string | null;
  actionSequence: WorldActionValue[];
  expectedReturn: number;
  survivalProb: number;
  branchesEvaluated: number;
  imaginedSteps: number;
  planningMs: number;
}

/** Resolved output of `FoloWorld.planAndStep`. */
export interface WorldPlanAndStepJsResult {
  plan: WorldPlanResult;
  step: WorldStepJsResult;
}

export interface FoloWorld {
  resetRgba(
    rgba: Uint8Array | Uint8ClampedArray | (Uint8Array | Uint8ClampedArray)[],
    width: number,
    height: number,
    seed?: number,
  ): void;
  resetEnv(envId: string, seed?: number): Uint8Array;
  step(action: number | number[] | Float32Array, options?: WorldStepOptions): Promise<WorldStepJsResult>;
  plan(options?: WorldPlanOptions): Promise<WorldPlanResult>;
  planAndStep(planOptions?: WorldPlanOptions, stepOptions?: WorldStepOptions): Promise<WorldPlanAndStepJsResult>;
  restore(handle: number): void;
  dropSnapshot(handle: number): void;
  setSampleConfig(options: WorldStepOptions): void;
}
export declare namespace FoloWorld {
  function load(bytes: Uint8Array | ArrayBuffer, options?: WorldLoadOptions): Promise<FoloWorld>;
  function loadWithVae(
    modelBytes: Uint8Array | ArrayBuffer,
    vaeBytes: Uint8Array | ArrayBuffer,
    options?: WorldLoadOptions,
  ): Promise<FoloWorld>;
}

/** Options of `FoloOmni.load`. */
export interface FoloOmniLoadOptions {
  backend?: "auto" | "webgpu" | "cpu";
  precision?: WorldPrecisionChoice;
  solver?: WorldOdeSolver;
  denoiseSteps?: number;
  seed?: number;
  /** Optional paired `world-vae` `.folo` bytes for latent-space (`latentSpace: true`) omni models. */
  vaeBytes?: Uint8Array | ArrayBuffer;
  /** Maximum live counterfactual snapshots retained before evicting oldest (default 64, max 1024). */
  maxSnapshots?: number;
}

/** `FoloOmni.info()`. */
export interface FoloOmniInfo {
  backend: FoloBackend;
  device: string;
  adapter: string | null;
  fallback: string | null;
  precision: WorldPrecision;
  precisionFallback: string | null;
  arch: string;
  scale: string;
  width: number;
  height: number;
  numClasses: number;
  classNames: string[];
  contextLen: number;
  memoryChannels: number;
  hasRewardDone: boolean;
  hasIouHead: boolean;
  hasO2o: boolean;
  latentSpace: boolean;
  objectPrior: boolean;
  predictiveFusion: boolean;
  actionSpace: WorldActionSpace;
  params: number;
  simd128: boolean;
  threads: number;
  defaultSolver: WorldOdeSolver;
  defaultDenoiseSteps: number;
  shadowEnv: string | null;
  /** Whether `planAndStep` is supported on the active backend (`false` on `wasm32` WebGPU; load with `{ backend: "cpu" }` for browser planning). */
  supportsPlanning: boolean;
}

/** Resolved output of `FoloOmni.detect`. */
export interface FoloOmniDetectResult {
  width: number;
  height: number;
  boxes: FoloBox[];
  timingMs: number;
  backend: FoloBackend;
  device: string;
}

/** Output of `FoloOmni.resetEnv` and `FoloOmni.resetRgba`. */
export interface FoloOmniResetResult {
  width: number;
  height: number;
  rgba: Uint8Array;
  detections: FoloBox[];
  anticipatedDetections: FoloBox[];
  reward: number | null;
  doneProb: number | null;
  shadowEnv: string | null;
  timingMs: number;
}

/** Per-step options of `FoloOmni.step`. */
export interface FoloOmniStepOptions extends WorldStepOptions {
  conf?: number;
  iou?: number;
  maxDet?: number;
  decodeAnticipated?: boolean;
}

/** Resolved output of `FoloOmni.step`. */
export interface FoloOmniStepResult {
  step: number;
  width: number;
  height: number;
  rgba: Uint8Array;
  shadowRgba: Uint8Array | null;
  shadowReward: number | null;
  shadowDone: boolean | null;
  anticipatedDetections: FoloBox[];
  reward: number | null;
  doneProb: number | null;
  done: boolean | null;
  stepMs: number;
}

/** Per-frame options of `FoloOmni.detectNext`. */
export interface FoloOmniTemporalOptions {
  conf?: number;
  iou?: number;
  maxDet?: number;
  usePredictiveFusion?: boolean;
  solver?: WorldOdeSolver;
  denoiseSteps?: number;
  /** Frame fitting mode: `"stretch"` (default) or `"letterbox"` (aspect-preserving). */
  fitMode?: FoloFrameFitMode;
}

/** Resolved output of `FoloOmni.detectNext`. */
export interface FoloOmniTemporalResult {
  frameIndex: number;
  width: number;
  height: number;
  detections: FoloBox[];
  anticipatedDetections: FoloBox[];
  reward: number | null;
  doneProb: number | null;
  usedPrior: boolean;
  timingMs: number;
}

/** Options of `FoloOmni.anticipatePassive`. */
export interface FoloOmniAnticipateOptions {
  conf?: number;
  iou?: number;
  maxDet?: number;
  solver?: WorldOdeSolver;
  denoiseSteps?: number;
}

/** One future horizon step returned by `FoloOmni.anticipatePassive`. */
export interface FoloOmniAnticipatedStep {
  horizon: number;
  detections: FoloBox[];
  reward: number | null;
  doneProb: number | null;
}

/** Resolved output of `FoloOmni.anticipatePassive` (coordinates match the last committed `detectNext` frame's `width × height` and `fitMode`, or model dimensions directly after reset). */
export interface FoloOmniAnticipateResult {
  width: number;
  height: number;
  steps: FoloOmniAnticipatedStep[];
  timingMs: number;
}

/** Object-aware planning objective for `FoloOmni.planAndStep` (accepts camelCase or snake_case fields). */
export type FoloOmniPlanObjective =
  | { kind: "neural_reward" | "neuralReward"; weight?: number }
  | { kind: "approach"; actorClass: string; targetClass: string; weight?: number }
  | { kind: "approach"; actor_class: string; target_class: string; weight?: number }
  | { kind: "avoid"; actorClass: string; hazardClass: string; minDistNorm: number; penalty: number }
  | { kind: "avoid"; actor_class: string; hazard_class: string; min_dist_norm: number; penalty: number }
  | { kind: "align_axis" | "alignAxis"; actorClass: string; targetClass: string; axis: "x" | "y"; weight?: number }
  | { kind: "align_axis" | "alignAxis"; actor_class: string; target_class: string; axis: "x" | "y"; weight?: number }
  | { kind: "keep_visible" | "keepVisible"; className: string; bonus: number }
  | { kind: "keep_visible" | "keepVisible"; class_name: string; bonus: number };

/** RL perception feature pooling mode reported by `FoloOmni.loadPolicyFromBytes`. */
export type FoloOmniRlFeatureMode = "legacy_pool" | "geo_spatial" | "object_relations";

/** Summary metadata returned by `FoloOmni.loadPolicyFromBytes`. */
export interface FoloOmniPolicyInfo {
  family: string;
  spec: number;
  featureMode: FoloOmniRlFeatureMode;
  featureDim: number;
  hiddenDim: number;
  numLayers: number;
  numCritics: number;
  simnormGroups: number;
  useQCritic: boolean;
  twohotBins: number;
  actionSpace: WorldActionSpace;
}

/** Options of `FoloOmni.planAndStep`. */
export interface FoloOmniPlanOptions extends WorldPlanOptions {
  objectives?: FoloOmniPlanObjective[];
  conf?: number;
  iou?: number;
  maxDet?: number;
  valueWeight?: number;
  policyPriorFraction?: number;
  policyPriorWeight?: number;
  fastFuturePrior?: boolean;
  fastFutureRlFeatures?: boolean;
}

/** Resolved output of `FoloOmni.planAndStep`. */
export interface FoloOmniPlanAndStepResult {
  plan: WorldPlanResult;
  step: FoloOmniStepResult;
}

export interface FoloOmni {
  detect(image: FoloImage, width?: number, height?: number, options?: FoloDetectOptions): Promise<FoloOmniDetectResult>;
  resetEnv(envName: string, seed?: number): FoloOmniResetResult;
  resetRgba(image: FoloImage, width?: number, height?: number, seed?: number): FoloOmniResetResult;
  step(action: number | number[] | Float32Array, options?: FoloOmniStepOptions): Promise<FoloOmniStepResult>;
  detectNext(
    image: FoloImage,
    width?: number,
    height?: number,
    prevAction?: number | number[] | Float32Array | null,
    options?: FoloOmniTemporalOptions,
  ): Promise<FoloOmniTemporalResult>;
  anticipatePassive(horizon: number, options?: FoloOmniAnticipateOptions): Promise<FoloOmniAnticipateResult>;
  restore(id: number): void;
  dropSnapshot(id: number): void;
  planAndStep(options?: FoloOmniPlanOptions): Promise<FoloOmniPlanAndStepResult>;
  loadPolicyFromBytes(bytes: Uint8Array | ArrayBuffer): FoloOmniPolicyInfo;
  clearPolicy(): void;
  hasPolicy(): boolean;
  selectPolicyAction(deterministic?: boolean, seed?: number): WorldActionValue;
  setSampleConfig(options: WorldStepOptions): void;
}
export declare namespace FoloOmni {
  function load(bytes: Uint8Array | ArrayBuffer, options?: FoloOmniLoadOptions): Promise<FoloOmni>;
}
"#;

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
