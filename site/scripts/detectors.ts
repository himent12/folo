// Keep the browser payload small. Load the raw records only while building the documentation.
import { deepStrictEqual } from 'node:assert';
import { readRepoJson } from './config.ts';

export const detectorSources = ['tools/charts/data.json', 'bench/baselines/results-matched-cpu1.json'];

interface Model {
  model: string; bytes: number; params: number; gflops: number;
  rank?: number[]; edges?: number[]; nms?: number[]; e2e?: number[];
}
interface TimingRecord {
  device: string; cpu: string; precision: string; rayon_threads: number; torch_threads: number;
  imgsz: number; rect: boolean; batch: number; conf: number; max_det: number;
  folo: { fusion: string; score: string; iou: number }; yolo_nms_iou: number; val2017: number[];
  measurements: Record<string, { calls: number; median_ms: number; p90_ms: number; round_medians_ms: number[] }>;
}

/** Package only the metrics needed for the plot, table and client-side exports. */
export function detectorComparison() {
  const { metrics, rows } = readRepoJson<{ detectors: { metrics: string[]; rows: Model[] } }>(detectorSources[0]).detectors;
  const run = readRepoJson<TimingRecord>(detectorSources[1]);
  try {
    deepStrictEqual(
      [
        run.device, run.cpu.includes('i7-14700KF'), run.precision, run.rayon_threads, run.torch_threads,
        run.imgsz, run.rect, run.batch, run.conf, run.max_det, run.folo, run.yolo_nms_iou, run.val2017.length,
      ],
      ['cpu', true, 'FP32', 1, 1, 640, false, 1, 0.25, 300, { fusion: 'sebf', score: 'dfl-rank', iou: 0.78 }, 0.7, 64],
    );
  } catch {
    throw new Error('CPU measurements do not match the published comparison settings');
  }

  const models = rows.flatMap((row) => {
    const { model, bytes, params, gflops } = row;
    const folo = model.startsWith('folo-');
    return (folo ? (['rank', 'edges'] as const) : (['e2e', 'nms'] as const)).map((mode) => {
      const key = `${model}/${mode}`, time = run.measurements[key];
      if (!time) throw new Error(`Missing CPU measurements for ${key}`);
      const costs = [bytes / 1e6, params / 1e6, gflops, time.median_ms, time.p90_ms];
      const rounds = time.round_medians_ms, scores = row[mode];
      if (time.calls !== 512 || rounds.length !== 8 || scores?.length !== metrics.length || ![...scores, ...costs, ...rounds].every(Number.isFinite)) {
        throw new Error(`Incomplete benchmark data for ${key}`);
      }
      return { model, folo, mode, scores, costs, roundMin: Math.min(...rounds), roundMax: Math.max(...rounds) };
    });
  });
  return { metrics, models };
}

export type Comparison = ReturnType<typeof detectorComparison>;
export type Detector = Comparison['models'][number];
