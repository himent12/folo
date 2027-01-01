//! Hand-written TypeScript declarations emitted into `folo_wasm.d.ts` via `wasm_bindgen`.

use wasm_bindgen::prelude::*;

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

/** Named inference preset (`fast`, `balanced`, or `accurate`). */
export type FoloInferencePreset = "fast" | "balanced" | "accurate";

/** Inference task whose baseline defaults (`conf`, `rect`, `multi_label`) apply. */
export type FoloInferenceTask = "predict" | "val";

export type FoloTileMergeMetric = "ios" | "iou";
export type FoloBoxFusion = "none" | "vote" | "dfl" | "sebf" | "w2";
export type FoloScoreRule =
  | "none"
  | "consensus"
  | "elc"
  | "dfl-consensus"
  | "dfl-repulse"
  | "dfl-cgr"
  | "dfl-cgr-diou"
  | "dfl-loop"
  | "dfl-rank";
export type FoloNmsKindName =
  | "standard"
  | "diou"
  | "soft_linear"
  | "soft_gaussian"
  | "matrix_linear"
  | "matrix_gaussian";
export type FoloNmsKind =
  | FoloNmsKindName
  | { kind: "standard" | "diou" | "soft_linear" | "matrix_linear" }
  | { kind: "soft_gaussian" | "matrix_gaussian"; sigma?: number };

/** Options of `FoloDetector.detect`, with /api/predict's defaults. */
export interface FoloDetectOptions {
  /** Inference preset (`"balanced"` by default when omitted without explicit post-processing overrides). */
  preset?: FoloInferencePreset;
  conf?: number;
  iou?: number;
  maxDet?: number;
  rect?: boolean;
  head?: "o2m" | "o2o";
  fusion?: FoloBoxFusion;
  fusionIou?: number;
  score?: FoloScoreRule;
  nmsKind?: FoloNmsKind;
  iouAlpha?: number;
  iouRankBlend?: number;
  refineEdges?: boolean;
  perClassConf?: Record<number, number>;
  confInclusive?: boolean;
  /** Keep only these classes, by id or name. */
  classes?: (number | string)[];
  /** Let boxes of different classes suppress each other, also where tiles or views are merged. */
  agnosticNms?: boolean;
}

/** Options of `FoloOmni.detect`. */
export interface FoloOmniDetectOptions {
  conf?: number;
  iou?: number;
  maxDet?: number;
  perClassConf?: Record<number, number>;
  confInclusive?: boolean;
  /** Keep only these classes, by id or name. */
  classes?: (number | string)[];
  /** Let boxes of different classes suppress each other. */
  agnosticNms?: boolean;
  /** Frame fitting mode: `"stretch"` (default) or `"letterbox"` (aspect-preserving). */
  fitMode?: FoloFrameFitMode;
}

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

/** Resolved effective inference settings echoed in `FoloDetectResult.effective` and `FoloPresetProfileEntry.effective`. */
export interface FoloEffectiveInference {
  preset?: FoloInferencePreset | null;
  task: FoloInferenceTask;
  imgsz: number;
  rect: boolean;
  conf: number;
  iou: number;
  max_det: number;
  multi_label: boolean;
  head: "o2m" | "o2o";
  fusion: FoloBoxFusion;
  fusion_iou: number;
  score: FoloScoreRule;
  nms_kind: FoloNmsKindName;
  nms_sigma?: number;
  iou_alpha: number;
  refine_edges: boolean;
  checkpoint_profile: string;
  overrides?: string[];
  notes?: string[];
}

/** Options of `FoloDetector.profile`. */
export interface FoloProfileOptions {
  /** Optional target per-image latency budget in milliseconds (finite, > 0). */
  budgetMs?: number;
  /** Optional explicit preset override (`selected` honors this while `recommended` reflects measured feasibility). */
  overridePreset?: FoloInferencePreset;
  /** Task defaults to profile: `"predict"` (default) or `"val"`. */
  task?: FoloInferenceTask;
  /** Optional input size override (multiple of 32 in 32..=8192). */
  imgsz?: number;
  /** Optional rectangular letterbox override. */
  rect?: boolean;
  /** Optional confidence threshold override in `0..=1`. */
  conf?: number;
  /** Optional maximum detections override (`>= 1`). */
  maxDet?: number;
  /** Optional head branch override (`"o2m"` or `"o2o"`). */
  head?: "o2m" | "o2o";
  /** Warmup passes per distinct preset (`0..=100`; defaults: 3 CPU / 5 WebGPU). */
  warmup?: number;
  /** Timed repeats per preset (`1..=500`; defaults: 10 CPU / 20 WebGPU). */
  repeats?: number;
}

/** Measured latency summary for one preset in `FoloInferenceProfileReport.presets`. */
export interface FoloPresetProfileEntry {
  preset: FoloInferencePreset;
  effective: FoloEffectiveInference;
  median_ms: number;
  p90_ms: number;
  p95_ms: number;
  min_ms: number;
  max_ms: number;
  preprocess_ms: number;
  inference_ms: number;
  postprocess_ms: number;
  mean_detections: number;
  meets_budget?: boolean | null;
}

/** Result of `FoloDetector.profile(...)` (superset of `POST /api/models/{id}/profile`, plus `backend`). */
export interface FoloInferenceProfileReport {
  model_id?: string | null;
  arch: string;
  device: string;
  precision: "f32" | "f16" | "int8";
  task: FoloInferenceTask;
  probe_size: { width: number; height: number };
  probe_source: string;
  warmup: number;
  repeats: number;
  budget_ms?: number | null;
  presets: FoloPresetProfileEntry[];
  recommended: FoloInferencePreset;
  selected: FoloInferencePreset;
  overridden: boolean;
  meets_budget?: boolean | null;
  reason: string;
  backend: "webgpu" | "cpu";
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
  effective?: FoloEffectiveInference;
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
  checkpointProfile: string;
  imgsz: number;
  classes: string[];
  modelId: string;
}

export type FoloImageData = ImageData | { data: Uint8Array | Uint8ClampedArray; width: number; height: number };
export type FoloRawRgba = Uint8Array | Uint8ClampedArray;
export type FoloImage = FoloImageData | FoloRawRgba;

/** Tracking algorithm: ByteTrack (default), BoT-SORT or OC-SORT. */
export type FoloTrackerKind = "bytetrack" | "botsort" | "ocsort";

/** Camera motion compensation: none, or the optical flow of a sparse grid of blocks between frames. */
export type FoloGmcMethod = "none" | "sparse_block_flow";

/** Options of `new FoloTracker(options?)`. Those from `gmc` on are an error with an algorithm that lacks them. */
export interface FoloTrackOptions {
  kind?: FoloTrackerKind;
  highThresh?: number;
  /** OC-SORT uses it only with `useLowScores`. */
  lowThresh?: number;
  newTrackThresh?: number;
  matchIou?: number;
  /** OC-SORT uses it only with `useLowScores`. */
  secondMatchIou?: number;
  /** OC-SORT ignores it. */
  tentativeMatchIou?: number;
  trackBuffer?: number;
  minHits?: number;
  classAware?: boolean;
  /** Class names by id, for the `name` of tracked boxes. */
  classes?: string[];
  /** BoT-SORT (default `"sparse_block_flow"`) and OC-SORT (default `"none"`). Needs the image in `update`. */
  gmc?: FoloGmcMethod;
  /** BoT-SORT: multiply the IoU by the score (default `true`). */
  fuseScore?: boolean;
  /** BoT-SORT: match by a color descriptor of each box too (default `false`). Needs the image in `update`. */
  withReid?: boolean;
  /** BoT-SORT with `withReid`: minimum IoU for appearance to count (default 0.5). */
  proximityIou?: number;
  /** BoT-SORT with `withReid`: maximum appearance distance for it to count (default 0.25). */
  appearanceDist?: number;
  /** BoT-SORT with `withReid`: share of a track's average appearance that a new one leaves (default 0.9). */
  appearanceMomentum?: number;
  /** BoT-SORT: IoU above which an active and a lost track are one object (default 0.85). */
  duplicateIou?: number;
  /** OC-SORT: frames over which the direction of motion is measured, 1..=1000 (default 3). */
  deltaT?: number;
  /** OC-SORT: weight of the direction in the matching cost (default 0.2). */
  inertia?: number;
  /** OC-SORT: match the tracks that are left to low-confidence boxes too (default `false`). */
  useLowScores?: boolean;
}

/** Resolved tracker settings. Those of other algorithms than `kind` are absent. */
export interface FoloTrackConfig {
  kind: FoloTrackerKind;
  highThresh: number;
  lowThresh: number;
  newTrackThresh: number;
  matchIou: number;
  secondMatchIou: number;
  tentativeMatchIou: number;
  trackBuffer: number;
  minHits: number;
  classAware: boolean;
  gmc?: FoloGmcMethod;
  fuseScore?: boolean;
  withReid?: boolean;
  proximityIou?: number;
  appearanceDist?: number;
  appearanceMomentum?: number;
  duplicateIou?: number;
  deltaT?: number;
  inertia?: number;
  useLowScores?: boolean;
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
  /** Updates since the start or the last `reset`, and the frames of `skipFrames` from the next `update` on. */
  frameId: number;
  activeTracks: number;
  lostTracks: number;
  /** Whether `update` reads the frame's image. */
  usesFrames: boolean;
  config: FoloTrackConfig;
}

export interface FoloDetector {
  detect(image: FoloImage, width?: number, height?: number, options?: FoloDetectOptions): Promise<FoloDetectResult>;
  detectTiled(image: FoloImage, width?: number, height?: number, options?: FoloTileDetectOptions): Promise<FoloDetectResult>;
  detectTta(image: FoloImage, width?: number, height?: number, options?: FoloTtaDetectOptions): Promise<FoloDetectResult>;
  profile(options?: FoloProfileOptions): Promise<FoloInferenceProfileReport>;
  profile(
    image: null | undefined,
    width?: undefined,
    height?: undefined,
    options?: FoloProfileOptions,
  ): Promise<FoloInferenceProfileReport>;
  profile(
    image: FoloImageData,
    width?: number,
    height?: number,
    options?: FoloProfileOptions,
  ): Promise<FoloInferenceProfileReport>;
  profile(
    image: FoloRawRgba,
    width: number,
    height: number,
    options?: FoloProfileOptions,
  ): Promise<FoloInferenceProfileReport>;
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
  detect(image: FoloImage, width?: number, height?: number, options?: FoloOmniDetectOptions): Promise<FoloOmniDetectResult>;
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
