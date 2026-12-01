// Inference: single-image prediction and validation with calibrated thresholds (docs/API.md, Inference).
import type { InferenceMeta, ServerTilePayload, ServerTtaPayload } from '$lib/inference/options';
import type { ScoredBox, Split } from './datasets';
import type { Epoch } from './runs';

/** Prediction box with optional ByteTrack `track_id` in live tracking mode. */
export interface PredictBox extends ScoredBox { track_id?: number; }
/** Inference timing breakdown (ms). */
export interface Timing { preprocess_ms: number; inference_ms: number; postprocess_ms: number; total_ms: number; }
/** Prediction response from server `/api/predict` or browser `folo-wasm`. */
export interface Prediction { model_id: string; image: { width: number; height: number }; boxes: PredictBox[]; timing: Timing; device: string; backend?: 'webgpu' | 'cpu'; cold?: boolean; inference?: InferenceMeta; }
/** Options passed to `Api.predict`. */
export interface PredictOptions { model_id: string; conf?: number; iou?: number; max_det?: number; tile?: ServerTilePayload; tta?: ServerTtaPayload; }
/** Image input for `Api.predict` (uploaded file or registered dataset image). */
export type PredictInput = { kind: 'file'; file: Blob } | { kind: 'dataset'; dataset_id: string; image_id: string };
/** `POST /api/val` body. */
export interface ValRequest { model_id: string; dataset_id: string; split?: Split; imgsz?: number | null; conf?: number; iou?: number; }
/** Global F1-optimal confidence operating point. */
export interface ThresholdOperatingPoint { best_conf: number; best_f1: number; precision: number; recall: number; }
/** Per-class F1-optimal confidence threshold. */
export interface ClassThreshold { class: number; name?: string; best_conf: number; best_f1: number; precision: number; recall: number; truths: number; preds: number; }
/** Global and per-class calibrated thresholds (`POST /api/val`, feature `threshold_calibration`). */
export interface ThresholdCalibration { global: ThresholdOperatingPoint; macro_f1: number; per_class: ClassThreshold[]; }
/** `POST /api/val` response. */
export interface ValReport { model_id: string; dataset_id: string; dataset_name?: string | null; split: Split; imgsz: number; images: number; val: Epoch['val']; timing: { total_s: number; per_image_ms: number }; thresholds?: ThresholdCalibration; }
