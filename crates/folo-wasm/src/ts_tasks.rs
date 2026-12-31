//! Hand-written TypeScript declarations of `FoloSegmenter`, `FoloPoseEstimator`, `FoloObbDetector`, `FoloClassifier`,
//! `FoloSemSeg` and `inspectModelTask`, emitted into `folo_wasm.d.ts` after those of `ts_types.rs`.

use wasm_bindgen::prelude::*;

#[wasm_bindgen(typescript_custom_section)]
const TS_TASKS: &'static str = r#"
/** What `inspectModelTask` returns. Other names, such as `"world-vae"`, are of files that no class here loads alone. */
export type FoloModelTask =
  "detect" | "segment" | "pose" | "obb" | "classify" | "semseg" | "world" | "omni" | (string & {});

/** Options of `load` of `FoloSegmenter`, `FoloPoseEstimator`, `FoloObbDetector`, `FoloClassifier` and `FoloSemSeg`. */
export interface FoloTaskLoadOptions {
  backend?: "auto" | "webgpu" | "cpu";
  modelId?: string;
  /** Longest side of the network's input (for `FoloClassifier` every side), a multiple of 32. Default: the file's. */
  imgsz?: number;
  /** `"f16"` needs WebGPU with `shader-f16` and falls back to `"f32"`. */
  precision?: "f32" | "f16";
}

/** Options of `FoloPoseEstimator.predict`. */
export interface FoloPoseOptions {
  /** Score threshold (default 0.25). */
  conf?: number;
  /** NMS IoU threshold (default 0.7). */
  iou?: number;
  /** Objects kept (default 300). */
  maxDet?: number;
  perClassConf?: Record<number, number>;
  confInclusive?: boolean;
  /** Keep only these classes, by id or name. */
  classes?: (number | string)[];
  /** Let boxes of different classes suppress each other. */
  agnosticNms?: boolean;
  /** Pad the image only to the next multiple of 32 (default `true`), or to a square like `folo predict` (`false`). */
  rect?: boolean;
}

/** Options of `FoloSegmenter.predict`. */
export interface FoloSegmentOptions extends FoloPoseOptions {
  /** `"polygons"` (default) fills `boxes[i].polygons`, `"rle"` fills `boxes[i].rle`. */
  masks?: "polygons" | "rle";
  /** Probability above which a pixel belongs to the object (default 0.5). */
  maskThreshold?: number;
  /** Longest side of the masks, 32..=8192 (default 2048). Larger images get coarser masks. */
  maskSize?: number;
}

/** Options of `FoloObbDetector.predict`. */
export interface FoloObbOptions extends FoloPoseOptions {
  /** NMS threshold on the exact overlap of the oriented boxes (default 0.45). */
  iou?: number;
  /** Keep a score equal to its threshold too (default `true`). */
  confInclusive?: boolean;
}

/** Options of `FoloClassifier.predict`. */
export interface FoloClassifyOptions {
  /** Classes returned (default 5). A model with fewer classes returns them all. */
  topK?: number;
}

/** Options of `FoloSemSeg.predict`. */
export interface FoloSemSegOptions {
  /** Pad the image only to the next multiple of 32 (default `true`), or to a square (`false`). */
  rect?: boolean;
  /** Longest side of the mask, 32..=8192 (default 2048). Larger images get a coarser mask. */
  maskSize?: number;
}

/** Options of `FoloSemSeg.colorize` and `FoloSemSeg.overlayRgba`. */
export interface FoloPaintOptions {
  /** Strength of the colours, from 0 (invisible) to 1 (they hide the image). Default 0.5. */
  opacity?: number;
  /** `#rrggbb` for each class, by id (default `info().colors`). */
  colors?: string[];
  /** Paint only these classes, by id or name. */
  classes?: (number | string)[];
}

/** COCO's uncompressed run lengths: column by column, counts of cells outside and inside in turn, outside first. */
export interface FoloMaskRle {
  /** `[height, width]` of the mask: the image's, or less if that exceeds `maskSize`. */
  size: [number, number];
  counts: number[];
}

export interface FoloSegmentBox extends FoloBox {
  /** Area of the mask in image pixels. */
  area: number;
  /** Outlines `[x0, y0, x1, y1, ...]` in image pixels, largest first. Fill all of them with the even-odd rule. */
  polygons?: number[][];
  rle?: FoloMaskRle;
}

/** `[x, y, visibility]`: image pixels, and the probability that the point is there, seen or hidden. */
export type FoloKeypoint = [x: number, y: number, visibility: number];

export interface FoloPoseBox extends FoloBox {
  keypoints: FoloKeypoint[];
}

/** `x1` to `y2` are the upright rectangle around the oriented box, cut at the edges of the image. */
export interface FoloObbBox extends FoloBox {
  /** Centre in image pixels. */
  cx: number;
  cy: number;
  /** Side along the angle's direction. */
  w: number;
  /** The other side. */
  h: number;
  /** Clockwise turn in radians, in `[0, π/2)`. */
  angle: number;
  /** `[x, y]` of the corners in order around the box. They can lie outside the image. */
  corners: [[number, number], [number, number], [number, number], [number, number]];
}

export interface FoloClassScore {
  class: number;
  name: string;
  /** Probability of the class. Those of all classes add up to 1. */
  score: number;
}

/** The class of every pixel. */
export interface FoloClassMask {
  /** Size of the mask: the image's, or less if that exceeds `maskSize`. */
  width: number;
  height: number;
  /** Class ids row by row: that of pixel `(x, y)` is `data[y * width + x]`. */
  data: Uint8Array;
}

export interface FoloClassShare {
  class: number;
  name: string;
  /** Pixels of the mask with this class. */
  pixels: number;
  /** Their part of the mask, from 0 to 1. */
  fraction: number;
}

/** docs/API.md's /api/predict response with task-specific boxes, plus the backend that ran it. */
export type FoloSegmentResult = Omit<FoloDetectResult, "boxes" | "effective"> & { boxes: FoloSegmentBox[] };
export type FoloPoseResult = Omit<FoloDetectResult, "boxes" | "effective"> & { boxes: FoloPoseBox[] };
export type FoloObbResult = Omit<FoloDetectResult, "boxes" | "effective"> & { boxes: FoloObbBox[] };
/** `top`: the most likely classes, best first. */
export type FoloClassifyResult = Omit<FoloDetectResult, "boxes" | "effective"> & { top: FoloClassScore[] };
/** `classes`: the classes in the mask, largest first. */
export type FoloSemSegResult = Omit<FoloDetectResult, "boxes" | "effective"> & {
  mask: FoloClassMask;
  classes: FoloClassShare[];
};

/** What `info()` of the five task classes shares. */
export interface FoloTaskInfo {
  task: "segment" | "pose" | "obb" | "classify" | "semseg";
  backend: "webgpu" | "cpu";
  device: string;
  adapter: string | null;
  fallback: string | null;
  precision: "f32" | "f16";
  precisionFallback: string | null;
  simd128: boolean;
  threads: number;
  family: "folo" | "folo2";
  arch: string;
  imgsz: number;
  classes: string[];
  modelId: string;
}

export interface FoloSegmenterInfo extends FoloTaskInfo {
  task: "segment";
  numProtos: number;
}

export interface FoloPoseEstimatorInfo extends FoloTaskInfo {
  task: "pose";
  /** Number of keypoints, and of values predicted for each: 3 with a visibility, else 2. */
  kptShape: [number, number];
}

export interface FoloObbDetectorInfo extends FoloTaskInfo {
  task: "obb";
}

export interface FoloClassifierInfo extends FoloTaskInfo {
  task: "classify";
}

export interface FoloSemSegInfo extends FoloTaskInfo {
  task: "semseg";
  /** The colour of each class in `colorize` and `overlayRgba`, as `#rrggbb`. */
  colors: string[];
}

export interface FoloSegmenter {
  predict(image: FoloImage, width?: number, height?: number, options?: FoloSegmentOptions): Promise<FoloSegmentResult>;
}
export declare namespace FoloSegmenter {
  function load(bytes: Uint8Array | ArrayBuffer, options?: FoloTaskLoadOptions): Promise<FoloSegmenter>;
}

export interface FoloPoseEstimator {
  predict(image: FoloImage, width?: number, height?: number, options?: FoloPoseOptions): Promise<FoloPoseResult>;
}
export declare namespace FoloPoseEstimator {
  function load(bytes: Uint8Array | ArrayBuffer, options?: FoloTaskLoadOptions): Promise<FoloPoseEstimator>;
}

export interface FoloObbDetector {
  predict(image: FoloImage, width?: number, height?: number, options?: FoloObbOptions): Promise<FoloObbResult>;
}
export declare namespace FoloObbDetector {
  function load(bytes: Uint8Array | ArrayBuffer, options?: FoloTaskLoadOptions): Promise<FoloObbDetector>;
}

export interface FoloClassifier {
  predict(image: FoloImage, width?: number, height?: number, options?: FoloClassifyOptions): Promise<FoloClassifyResult>;
}
export declare namespace FoloClassifier {
  function load(bytes: Uint8Array | ArrayBuffer, options?: FoloTaskLoadOptions): Promise<FoloClassifier>;
}

export interface FoloSemSeg {
  predict(image: FoloImage, width?: number, height?: number, options?: FoloSemSegOptions): Promise<FoloSemSegResult>;
  /**
   * A mask in the colours of its classes, transparent elsewhere: RGBA pixels at the size of the mask, for a canvas over
   * the image. Values that are no class, such as 255, stay transparent.
   */
  colorize(mask: FoloClassMask, options?: FoloPaintOptions): ImageData["data"];
  /** The image's RGBA pixels with the colours of a mask blended in. The mask is stretched over the image. */
  overlayRgba(
    mask: FoloClassMask, image: FoloImage, width?: number, height?: number, options?: FoloPaintOptions,
  ): ImageData["data"];
}
export declare namespace FoloSemSeg {
  function load(bytes: Uint8Array | ArrayBuffer, options?: FoloTaskLoadOptions): Promise<FoloSemSeg>;
}
"#;
