// Models: weights metadata, evaluation curves/confusion, and exports (docs/API.md, Models).
import type { Split } from './datasets';
import type { ClassMetrics } from './runs';
import type { Time } from './time';

/** Detector architecture family. */
export type ArchFamily = 'folo' | 'folo2';
/** Detector architecture scale. */
export type ArchScale = 'n' | 's' | 'm' | 'l' | 'x';
/** Canonical FOLO architecture identifier. */
export type Arch = 'folo-n' | 'folo-s' | 'folo-m' | 'folo-l' | 'folo-x' | 'folo2-n' | 'folo2-s' | 'folo2-m' | 'folo2-l' | 'folo2-x';
/** Headline validation metrics for a model or epoch. */
export interface ModelMetrics { map50: number; map50_95: number; precision: number; recall: number; best_f1_conf?: number | null; }
/** Training summary stored in a model checkpoint (`Model.trained_with`). */
export interface TrainedWith { amp: boolean; imgsz: number; epochs: number; }

/** Registered or published model weights record. */
export interface Model {
  id: string; name: string; arch: Arch; imgsz: number; classes: string[]; params: number; flops_g: number; bytes: number;
  created: Time; run_id: string | null; metrics: ModelMetrics | null; head?: 'o2m' | 'o2o';
  trained_with?: TrainedWith | null; precision?: 'f32' | 'f16'; fused?: boolean; path?: string; source?: 'run' | 'file' | 'published'; about?: string;
}

/** Supported model export formats. */
export type ExportFormat = 'folo-f16' | 'onnx';
/** Optional ONNX export switches (`export_onnx_switches` / `export_dynamic_axes`). */
export interface OnnxSwitches { decode?: boolean; dynamic?: boolean; dynamic_batch?: boolean; dynamic_hw?: boolean; half?: boolean; }
/** 101-point COCO-interpolated precision-recall curve at IoU 0.5 for one class. */
export interface PrCurve { class: number; recall: number[]; precision: number[]; ap50: number; }
/** Explains why `/eval` fell back to another split (e.g. `empty_split`). */
export interface SplitFallback { requested: Split; reason: string; message: string; }

/** `GET /api/models/{id}/eval` response. */
export interface ModelEval {
  pr: PrCurve[]; confusion: number[][]; per_class: ClassMetrics[]; images: number; best_f1_conf?: number | null;
  dataset_id?: string | null; dataset_name?: string | null; split?: Split | null; split_fallback?: SplitFallback | null;
  confusion_conf?: number | null; confusion_iou?: number | null;
}

/** `POST /api/models/{id}/export` response. */
export interface ExportResult { path: string; bytes: number; }
