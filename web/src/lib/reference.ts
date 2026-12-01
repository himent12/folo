// Reference training figures and scaling rules (docs/BENCHMARKS.md, "Trainer throughput").

import type { Arch } from '$lib/api/types';
import { modelSize } from '$lib/benchmarks';

/** Params and GFLOPs at 640 px: docs/BENCHMARKS.md for v1 n/s, docs/MODEL.md for v1 m/l/x and v2 n..x. */
export const archSpec: Record<Arch, { params: number; gflops: number }> = {
  'folo-n': modelSize['folo-n']!,
  'folo-s': modelSize['folo-s']!,
  'folo-m': { params: 20_050_000, gflops: 68.0 },
  'folo-l': { params: 25_310_000, gflops: 86.9 },
  'folo-x': { params: 56_880_000, gflops: 195.3 },
  'folo2-n': { params: 1_980_992, gflops: 5.43 },
  'folo2-s': { params: 7_179_024, gflops: 18.2 },
  'folo2-m': { params: 18_159_872, gflops: 48.46 },
  'folo2-l': { params: 25_059_616, gflops: 83.32 },
  'folo2-x': { params: 47_235_760, gflops: 135.57 },
};

/** Images per second of a training phase: with mosaic, without (close mosaic), and validation. */
export interface PhaseRates {
  mosaic: number;
  close: number;
  val: number;
}

interface RefRow extends PhaseRates {
  arch: Arch;
  imgsz: number;
  amp: boolean;
  cpu: boolean;
}

const ROWS: RefRow[] = [
  { arch: 'folo-n', imgsz: 640, amp: false, cpu: false, mosaic: 208, close: 215, val: 275 },
  { arch: 'folo-s', imgsz: 640, amp: false, cpu: false, mosaic: 105, close: 110, val: 97 },
  { arch: 'folo-n', imgsz: 320, amp: false, cpu: false, mosaic: 440, close: 471, val: 365 },
  { arch: 'folo-n', imgsz: 320, amp: true, cpu: false, mosaic: 406, close: 430, val: 395 },
  { arch: 'folo-n', imgsz: 640, amp: true, cpu: false, mosaic: 208 * 1.24, close: 215 * 1.24, val: 275 },
  { arch: 'folo-s', imgsz: 640, amp: true, cpu: false, mosaic: 105 * 1.61, close: 110 * 1.61, val: 97 },
  { arch: 'folo-n', imgsz: 320, amp: false, cpu: true, mosaic: 14, close: 20, val: 60 },
];

/** The reference machine where the rows were measured. */
export const REF_GPU = 'NVIDIA GeForce RTX 4080 SUPER';
export const REF_CPU = 'Intel Core i7-14700KF';
/** Human-readable reference source label ("FOLO's reference benchmarks (RTX 4080 SUPER)"). */
export const referenceSource = (cpu: boolean) => `FOLO's reference benchmarks (${cpu ? 'Core i7-14700KF' : 'RTX 4080 SUPER'})`;
/** First-epoch overhead over a steady epoch (pipeline compilation, buffer pool growth). */
export const REF_STARTUP_S = 6;

/** Compute of a setting: GFLOPs at the image size. */
export const compute = (arch: Arch, imgsz: number) => archSpec[arch].gflops * (imgsz / 640) ** 2;

/** Scales rates across compute ratio (`-0.55` within 4x, `-0.8` above 4x, `-0.25` below 0.25x). */
export function computeFactor(from: number, to: number): number {
  const r = to / from;
  if (r > 4) return 4 ** -0.55 * (r / 4) ** -0.8;
  if (r < 0.25) return 4 ** 0.55 * (r * 4) ** -0.25;
  return r ** -0.55;
}

/** Reference phase rates from the nearest matching precision/device row scaled by `computeFactor`. */
export function referenceRates(arch: Arch, imgsz: number, amp: boolean, cpu: boolean): PhaseRates {
  const half = amp && !cpu;
  const c = compute(arch, imgsz);
  const near = ROWS.filter((r) => r.amp === half && r.cpu === cpu).sort(
    (a, b) => Math.abs(Math.log(compute(a.arch, a.imgsz) / c)) - Math.abs(Math.log(compute(b.arch, b.imgsz) / c)),
  )[0]!;
  const k = computeFactor(compute(near.arch, near.imgsz), c);
  return { mosaic: near.mosaic * k, close: near.close * k, val: near.val * k };
}

const MiB = 2 ** 20;
const ACT_MIB: Record<Arch, number> = {
  'folo-n': 214.6, 'folo-s': 399.8, 'folo-m': 757.5, 'folo-l': 989.0, 'folo-x': 1683.4,
  'folo2-n': 180.0, 'folo2-s': 330.0, 'folo2-m': 620.0, 'folo2-l': 840.0, 'folo2-x': 1350.0,
};
const ampFactor = (arch: Arch) => (arch === 'folo-n' || arch === 'folo2-n' ? 0.58 : 0.56);

/** Trainable (unfused) parameter counts used for resident training VRAM estimates. */
export const TRAIN_PARAMS: Record<Arch, number> = {
  'folo-n': archSpec['folo-n'].params, 'folo-s': archSpec['folo-s'].params, 'folo-m': archSpec['folo-m'].params,
  'folo-l': archSpec['folo-l'].params, 'folo-x': archSpec['folo-x'].params,
  'folo2-n': 2_576_032, 'folo2-s': 9_052_912, 'folo2-m': 23_870_560, 'folo2-l': 33_252_432, 'folo2-x': 63_416_576,
};

/** Peak GPU memory of a training run: 16 bytes per trainable parameter plus batch activations. */
export const referenceVram = (arch: Arch, imgsz: number, batch: number, amp: boolean): number =>
  TRAIN_PARAMS[arch] * 16 + batch * (imgsz / 640) ** 2 * ACT_MIB[arch] * MiB * (amp ? ampFactor(arch) : 1);

/** Spread around a reference estimate: -30%/+60% on the reference machine, -60%/+200% elsewhere. */
export const referenceSpread = (sameMachine: boolean): [number, number] => (sameMachine ? [-0.3, 0.6] : [-0.6, 2]);
