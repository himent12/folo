// Measured reference speeds from docs/BENCHMARKS.md (2026-11-08, RTX 4080 SUPER & i7-14700KF, 640 × 640).

import type { Arch } from '$lib/api/types';

export const BENCH_SOURCE = "FOLO's reference benchmarks, 2026-11-08 · RTX 4080 SUPER · 640 px";

/** Per FOLO size: GPU end-to-end latency at batch 1 (f32, decoded image in to boxes out with NMS). */
export const e2eMs: Partial<Record<Arch, number>> = { 'folo-n': 5.18, 'folo-s': 7.87 };

/** Model size as listed in docs/BENCHMARKS.md (params, GFLOPs at 640). */
export const modelSize: Partial<Record<Arch, { params: number; gflops: number }>> = {
  'folo-n': { params: 2_624_064, gflops: 6.54 },
  'folo-s': { params: 9_458_736, gflops: 21.59 },
};

export interface Versus {
  metric: string;
  unit: 'ms' | 'img/s' | 'MiB';
  better: 'lower' | 'higher';
  folo: number;
  yolo: number;
  note?: string;
  caveat?: string;
}

/** `folo-n` vs `yolo26n` on the same machine (every summary row where both have measurements). */
export const versusYolo26n: Versus[] = [
  { metric: 'GPU forward, batch 1', unit: 'ms', better: 'lower', folo: 2.99, yolo: 4.95 },
  { metric: 'GPU forward throughput, batch 16', unit: 'img/s', better: 'higher', folo: 1385, yolo: 1454, caveat: 'YOLO26n in strict fp32 does 1,334 img/s; FOLO did 1,461 in the previous run.' },
  { metric: 'GPU end to end, batch 1', unit: 'ms', better: 'lower', folo: 5.18, yolo: 6.92 },
  { metric: 'GPU end-to-end throughput, batch 16', unit: 'img/s', better: 'higher', folo: 722, yolo: 615 },
  { metric: 'CPU forward, batch 1', unit: 'ms', better: 'lower', folo: 21.4, yolo: 22.8 },
  { metric: 'CPU end to end, batch 1', unit: 'ms', better: 'lower', folo: 26.9, yolo: 24.8 },
  { metric: 'Training step, batch 16', unit: 'img/s', better: 'higher', folo: 219, yolo: 202, note: 'YOLO26n with AMP: 252 img/s' },
  { metric: 'Training peak GPU memory', unit: 'MiB', better: 'lower', folo: 3474, yolo: 4353, note: 'YOLO26n with AMP: 2,435 MiB', caveat: "FOLO's train step against YOLO26n's whole trainer; YOLO26n's train step alone peaks at 4,517 MiB." },
];

/** Reasons a row is not a like-for-like comparison (different precision and/or workload). */
export interface Unlike {
  kinds: ('precision' | 'workload')[];
  differs: string;
}

/** Formats a row's non-comparable condition for mobile ("Different precision: f32 vs TensorFloat-32"). */
export function unlikeCondition(u: Unlike): string {
  const what = u.kinds.includes('precision') && u.kinds.includes('workload') ? 'precision and work' : u.kinds.includes('precision') ? 'precision' : 'work';
  return `Different ${what}: ${u.differs}`;
}

export const unlike: Record<string, Unlike> = {
  'GPU forward throughput, batch 16': { kinds: ['precision'], differs: 'f32 vs TensorFloat-32' },
  'GPU end to end, batch 1': { kinds: ['workload'], differs: 'less NMS work for FOLO' },
  'GPU end-to-end throughput, batch 16': { kinds: ['precision', 'workload'], differs: 'f32 vs fp16' },
  'CPU forward, batch 1': { kinds: ['workload'], differs: 'FOLO under other load' },
  'CPU end to end, batch 1': { kinds: ['workload'], differs: 'less NMS work for FOLO' },
  'Training peak GPU memory': { kinds: ['workload'], differs: 'train step vs trainer' },
};

/** Whether a row compares like with like and may state a winner. */
export const comparable = (v: Versus) => !unlike[v.metric];

/** FOLO's factor over the incumbent (> 1 means FOLO is ahead) in the metric's direction. */
export const advantage = (v: Versus): number => (v.better === 'lower' ? v.yolo / v.folo : v.folo / v.yolo);
