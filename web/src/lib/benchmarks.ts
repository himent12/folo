// Measured reference speeds from docs/BENCHMARKS.md (2026-11-08, RTX 4080 SUPER & i7-14700KF, 640 × 640).
import type { Arch } from '$lib/api/types';

export const BENCH_SOURCE = "FOLO's reference benchmarks, 2026-11-08 · RTX 4080 SUPER · 640 px";
export const e2eMs: Partial<Record<Arch, number>> = { 'folo-n': 5.18, 'folo-s': 7.87 };
export const modelSize: Partial<Record<Arch, { params: number; gflops: number }>> = {
  'folo-n': { params: 2_624_064, gflops: 6.54 },
  'folo-s': { params: 9_458_736, gflops: 21.59 },
};
export interface Versus { metric: string; unit: 'ms' | 'img/s' | 'MiB'; better: 'lower' | 'higher'; folo: number; yolo: number; note?: string; caveat?: string }
export interface Unlike { kinds: ('precision' | 'workload')[]; differs: string }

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

export const unlike: Record<string, Unlike> = {
  'GPU forward throughput, batch 16': { kinds: ['precision'], differs: 'f32 vs TensorFloat-32' },
  'GPU end to end, batch 1': { kinds: ['workload'], differs: 'less NMS work for FOLO' },
  'GPU end-to-end throughput, batch 16': { kinds: ['precision', 'workload'], differs: 'f32 vs fp16' },
  'CPU forward, batch 1': { kinds: ['workload'], differs: 'FOLO under other load' },
  'CPU end to end, batch 1': { kinds: ['workload'], differs: 'less NMS work for FOLO' },
  'Training peak GPU memory': { kinds: ['workload'], differs: 'train step vs trainer' },
};

export const unlikeCondition = (u: Unlike): string =>
  `Different ${u.kinds.includes('precision') && u.kinds.includes('workload') ? 'precision and work' : u.kinds.includes('precision') ? 'precision' : 'work'}: ${u.differs}`;
export const comparable = (v: Versus) => !unlike[v.metric];
export const advantage = (v: Versus): number => (v.better === 'lower' ? v.yolo / v.folo : v.folo / v.yolo);
