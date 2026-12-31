//! Hand-written TypeScript declarations of `FoloSegmenter`, `FoloPoseEstimator` and `inspectModelTask`, emitted into
//! `folo_wasm.d.ts` after those of `ts_types.rs`.

use wasm_bindgen::prelude::*;

#[wasm_bindgen(typescript_custom_section)]
const TS_TASKS: &'static str = r#"
/** What `inspectModelTask` returns. Other names, such as `"classify"`, are of files that no class here loads alone. */
export type FoloModelTask = "detect" | "segment" | "pose" | "world" | "omni" | (string & {});

/** Options of `FoloSegmenter.load` and `FoloPoseEstimator.load`. */
export interface FoloTaskLoadOptions {
  backend?: "auto" | "webgpu" | "cpu";
  modelId?: string;
  /** Longest side of the network's input, a multiple of 32. Default: the file's. */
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

/** docs/API.md's /api/predict response with task-specific boxes, plus the backend that ran it. */
export type FoloSegmentResult = Omit<FoloDetectResult, "boxes" | "effective"> & { boxes: FoloSegmentBox[] };
export type FoloPoseResult = Omit<FoloDetectResult, "boxes" | "effective"> & { boxes: FoloPoseBox[] };

/** What `FoloSegmenter.info()` and `FoloPoseEstimator.info()` share. */
export interface FoloTaskInfo {
  task: "segment" | "pose";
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
"#;
