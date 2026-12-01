// Throughput, run estimates, and benchmark probe types (docs/API.md).
import type { CostEstimate } from './cloud';
import type { Arch } from './models';
import type { Time } from './time';

/** Origin of a throughput figure (`measured` on this host or `reference`). */
export type ThroughputSource = 'measured' | 'reference';
/** Confidence tier of an estimate. */
export type Confidence = 'high' | 'medium' | 'low';
/** Median throughput rate with 10th/90th percentile bounds. */
export interface Rate { imgs_per_s: number; low: number; high: number; samples: number; }

/** Measured or reference training throughput row. */
export interface TrainThroughput {
  device: string; measured_on: string; arch: Arch; imgsz: number; batch: number; amp: boolean;
  imgs_per_s: number; mosaic: Rate | null; close_mosaic: Rate | null; val: Rate | null;
  startup_s: number | null; peak_vram_bytes: number | null; source: ThroughputSource;
  samples: number; probes: number; updated: Time | null; note: string | null;
}

/** Measured or reference inference throughput row (`batch` is always 1). */
export interface InferThroughput {
  device: string; measured_on: string; arch: Arch; imgsz: number; batch: number;
  precision: 'f32' | 'f16'; tensor_cores: boolean; latency_ms: number; latency_ms_low: number; latency_ms_high: number;
  inference_ms: number | null; imgs_per_s: number; source: ThroughputSource; samples: number; updated: Time | null; note: string | null;
}

/** `GET /api/system/throughput`. */
export interface ThroughputTable { device: string; device_name: string; training: TrainThroughput[]; inference: InferThroughput[]; }
/** Estimated time breakdown for mosaic or close-mosaic training phase. */
export interface EstimatePhase { phase: 'mosaic' | 'close_mosaic'; epochs: number; train_imgs_per_s: number; train_s: number; val_s: number; epoch_s: number; }

/** Reference/measured basis row backing a `RunEstimate`. */
export interface EstimateBasis {
  source: ThroughputSource; arch: Arch; imgsz: number; batch: number; amp: boolean;
  measured_on: string; samples: number; updated: Time | null; exact: boolean; note: string;
}

/** `POST /api/runs/estimate` response. */
export interface RunEstimate {
  device: string; device_name: string; train_images: number; val_images: number; batches_per_epoch: number; epochs: number;
  phases: EstimatePhase[]; val_imgs_per_s: number; startup_s: number; est_epoch_s: number;
  est_total_s: number; est_total_s_low: number; est_total_s_high: number;
  source: ThroughputSource; confidence: Confidence; basis: EstimateBasis; val_source: ThroughputSource;
  est_peak_vram_bytes: number | null; vram_source: ThroughputSource | null;
  close_mosaic?: number; cli?: string | null; cost?: CostEstimate;
}

/** `POST /api/system/benchmark` body. */
export interface BenchmarkRequest { arch?: Arch; imgsz?: number; batch?: number; amp?: boolean; budget_s?: number; }

/** `POST /api/system/benchmark` response. */
export interface BenchmarkReport {
  device: string; device_name: string; train_imgs_per_s: number; train_batches: number;
  latency_ms: number; predictions: number; elapsed_s: number; training: TrainThroughput; inference: InferThroughput;
}
