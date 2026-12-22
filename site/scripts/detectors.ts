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
  precision: string;
  rayon_threads: number;
  torch_threads: number;
  measurements: Record<string, { median_ms: number; p90_ms: number }>;
}

/** Package only the metrics needed for the plot, table and client-side exports. */
export function detectorComparison() {
  const read = (file: string) => JSON.parse(readFileSync(resolve(REPO_DIR, file), 'utf8'));
  const { metrics, rows } = read(detectorSources[0]).detectors as { metrics: string[]; rows: Model[] };
  const run: TimingRecord = read(detectorSources[1]);
  if (run.device !== 'cpu' || run.precision !== 'FP32' || run.rayon_threads !== 1 || run.torch_threads !== 1) {
    throw new Error('Expected a single-thread FP32 CPU comparison');
  }

  const models = rows.flatMap(({ model, bytes, params, gflops, scores, edges }) => {
    const variants: { mode: 'rank' | 'edges' | 'nms'; scores: number[] }[] = edges
      ? [
          { mode: 'rank', scores },
          { mode: 'edges', scores: edges },
        ]
      : [{ mode: 'nms', scores }];
    return variants.map((variant) => {
      const time = run.measurements[`${model}/${variant.mode}`];
      const costs = [bytes / 1e6, params / 1e6, gflops, time.median_ms, time.p90_ms];
      if (variant.scores.length !== metrics.length || ![...variant.scores, ...costs].every(Number.isFinite)) {
        throw new Error(`Incomplete benchmark data for ${model}`);
      }
      return { model, ...variant, costs };
    });
  });
  return { metrics, models };
}

export type Comparison = ReturnType<typeof detectorComparison>;
export type Detector = Comparison['models'][number];
