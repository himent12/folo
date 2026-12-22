// Keep the browser payload small. Load the raw records only while building the documentation.
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { REPO_DIR } from './config.ts';

export const detectorSources = ['tools/charts/data.json', 'bench/baselines/results-matched-cpu1.json'];

interface Model {
  model: string;
  bytes: number;
  params: number;
  gflops: number;
  scores: number[];
  edges?: number[];
}
interface TimingRecord {
  device: string;
  cpu: string;
  precision: string;
  rayon_threads: number;
  torch_threads: number;
  imgsz: number;
  rect: boolean;
  batch: number;
  conf: number;
  max_det: number;
  folo: { fusion: string; score: string; iou: number };
  yolo_nms_iou: number;
  val2017: number[];
  measurements: Record<string, { calls: number; median_ms: number; p90_ms: number; round_medians_ms: number[] }>;
}

/** Package only the metrics needed for the plot, table and client-side exports. */
export function detectorComparison() {
  const read = (file: string) => JSON.parse(readFileSync(resolve(REPO_DIR, file), 'utf8'));
  const { metrics, rows } = read(detectorSources[0]).detectors as { metrics: string[]; rows: Model[] };
  const run: TimingRecord = read(detectorSources[1]);
  if (
    run.device !== 'cpu' ||
    !run.cpu.includes('i7-14700KF') ||
    run.precision !== 'FP32' ||
    run.rayon_threads !== 1 ||
    run.torch_threads !== 1 ||
    run.imgsz !== 640 ||
    run.rect ||
    run.batch !== 1 ||
    run.conf !== 0.25 ||
    run.max_det !== 300 ||
    run.folo.fusion !== 'sebf' ||
    run.folo.score !== 'dfl-rank' ||
    run.folo.iou !== 0.78 ||
    run.yolo_nms_iou !== 0.7 ||
    run.val2017.length !== 64
  ) {
    throw new Error('CPU measurements do not match the published comparison settings');
  }

  const models = rows.flatMap(({ model, bytes, params, gflops, scores, edges }) => {
    const variants: { mode: 'rank' | 'edges' | 'nms'; scores: number[] }[] = edges
      ? [
          { mode: 'rank', scores },
          { mode: 'edges', scores: edges },
        ]
      : [{ mode: 'nms', scores }];
    return variants.map((variant) => {
      const key = `${model}/${variant.mode}`;
      const time = run.measurements[key];
      if (!time) throw new Error(`Missing CPU measurements for ${key}`);
      const costs = [bytes / 1e6, params / 1e6, gflops, time.median_ms, time.p90_ms];
      const rounds = time.round_medians_ms;
      if (
        time.calls !== 512 ||
        rounds.length !== 8 ||
        variant.scores.length !== metrics.length ||
        ![...variant.scores, ...costs, ...rounds].every(Number.isFinite)
      ) {
        throw new Error(`Incomplete benchmark data for ${model}`);
      }
      return { model, ...variant, costs, roundMin: Math.min(...rounds), roundMax: Math.max(...rounds) };
    });
  });
  return { metrics, models };
}

export type Comparison = ReturnType<typeof detectorComparison>;
export type Detector = Comparison['models'][number];
