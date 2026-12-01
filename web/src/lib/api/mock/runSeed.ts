// Seeded demo runs (local and cloud) and resolved trainer config helper.

import type { Arch, TrainConfig } from '../types';
import { specs } from './datasets';
import { GPU_NAME, cloudFinish, optimizerSteps, resolveTrain, type RunProfile } from './runs';
import { RTX_4090, trainAt, type CloudTimeline } from './cloud';
import type { Scenario } from './scenario';
import { DAY, HOUR, MIN } from './util';

export { DAY } from './util';
export const DEVICE = `${GPU_NAME} (vulkan)`;

const DEFAULT_AUG = { mosaic: 1, mixup: 0, hsv: [0.015, 0.7, 0.4] as [number, number, number], fliplr: 0.5, scale: 0.5, translate: 0.1, close_mosaic: 10 };

const EASE: Record<string, number[]> = {
  ds_fasteners: [1.05, 1.1, 1.12, 0.92, 0.78, 1.0, 0.85, 0.7],
  ds_shapes_hard: [1.1, 1.05, 1, 0.82, 0.95, 0.75],
  ds_shapes: [1.04, 1.0, 0.95],
  ds_fasteners_mini: [1.02, 0.97],
};

function cfg(name: string, dataset_id: string, arch: Arch, epochs: number, extra: Partial<TrainConfig> = {}): TrainConfig {
  return { name, dataset_id, arch, epochs, batch: 16, imgsz: 640, device: 'gpu:0', optimizer: 'auto', lr0: 0.01, weights: null, augment: { ...DEFAULT_AUG }, seed: 0, ...extra };
}

type SeedRun = Omit<RunProfile, 'classNames' | 'classes' | 'classEase' | 'device'> & { device?: string };

function run(
  id: string,
  name: string,
  dsId: string,
  arch: Arch,
  epochs: number,
  extra: Partial<TrainConfig>,
  p: Omit<SeedRun, 'id' | 'name' | 'config'>,
): Omit<RunProfile, 'classNames'> {
  const ease = EASE[dsId]!;
  return { id, name, config: cfg(name, dsId, arch, epochs, extra), classes: ease.length, classEase: ease, device: DEVICE, ...p };
}

export function profiles(t0: number, scenario: Scenario = 'normal'): RunProfile[] {
  const live = t0 - 222_000;
  const list: Omit<RunProfile, 'classNames'>[] = [
    run('run_q4n2', 'shapes-hard-l', 'ds_shapes_hard', 'folo-l', 120, { batch: 32 }, { stepsPerEpoch: 125, epochSeconds: 30, mapMax: 0.7, tau: 16, imgsPerS: 140, createdAt: t0 - 40_000, startedAt: null }),
    run('run_q7c5', 'fasteners-m', 'ds_fasteners', 'folo-m', 80, {}, { stepsPerEpoch: 120, epochSeconds: 14, mapMax: 0.69, tau: 15, imgsPerS: 170, createdAt: t0 - 25_000, startedAt: null }),
    run('run_7d1e', 'fasteners-s', 'ds_fasteners', 'folo-s', 100, { weights: 'm_coco_s' }, { stepsPerEpoch: 120, epochSeconds: 6, mapMax: 0.66, tau: 14, imgsPerS: 318, createdAt: live - 5_000, startedAt: live, loop: true, modelId: 'm_fast_s' }),
    run('run_c19a', 'fasteners-n', 'ds_fasteners', 'folo-n', 150, { weights: 'm_shapes_n', amp: true }, { stepsPerEpoch: 120, epochSeconds: 21.4, mapMax: 0.58, tau: 18, imgsPerS: 512, createdAt: t0 - DAY - 2 * HOUR, startedAt: t0 - DAY - 2 * HOUR + 4_000, terminal: { status: 'completed', atEpoch: 150 }, modelId: 'm_fast_n' }),
    run('run_f15c', 'fasteners-n-ft', 'ds_fasteners', 'folo-n', 15, { weights: 'm_fast_n', amp: true, head: 'o2o' }, { stepsPerEpoch: 120, epochSeconds: 21.4, mapMax: 0.6, tau: 4, imgsPerS: 90, createdAt: t0 - DAY - 4 * HOUR, startedAt: t0 - DAY - 4 * HOUR + 3_000, terminal: { status: 'completed', atEpoch: 15 } }),
    run('run_a2f0', 'shapes-hard-m', 'ds_shapes_hard', 'folo-m', 100, { batch: 32, imgsz: 960, augment: { ...DEFAULT_AUG, close_mosaic: 15 } }, { stepsPerEpoch: 125, epochSeconds: 41, mapMax: 0.68, tau: 15, imgsPerS: 98, createdAt: t0 - DAY - 6 * HOUR, startedAt: t0 - DAY - 6 * HOUR + 3_000, terminal: { status: 'failed', atEpoch: 23.4, error: 'the GPU ran out of memory (wgpu backend: Out of Memory)' } }),
    run('run_5be3', 'shapes-hard-s', 'ds_shapes_hard', 'folo-s', 100, { weights: 'm_shapes_s' }, { stepsPerEpoch: 250, epochSeconds: 19, mapMax: 0.61, tau: 13, imgsPerS: 330, createdAt: t0 - 2 * DAY - 3 * HOUR, startedAt: t0 - 2 * DAY - 3 * HOUR + 2_000, terminal: { status: 'stopped', atEpoch: 61 }, modelId: 'm_hard_s' }),
    run('run_0e77', 'shapes-s', 'ds_shapes', 'folo-s', 100, { head: 'o2o' }, { stepsPerEpoch: 50, epochSeconds: 8.2, mapMax: 0.83, tau: 9, imgsPerS: 335, createdAt: t0 - 11 * DAY, startedAt: t0 - 11 * DAY + 2_000, terminal: { status: 'completed', atEpoch: 100 }, modelId: 'm_shapes_s' }),
    run('run_31aa', 'shapes-n', 'ds_shapes', 'folo-n', 100, {}, { stepsPerEpoch: 50, epochSeconds: 5.1, mapMax: 0.77, tau: 10, imgsPerS: 540, createdAt: t0 - 12 * DAY, startedAt: t0 - 12 * DAY + 2_000, terminal: { status: 'completed', atEpoch: 100 }, modelId: 'm_shapes_n', device: 'cpu (AMD Ryzen 9 7950X)' }),
    ...(scenario === 'short-run'
      ? [run('run_s5q1', 'shapes-quick', 'ds_shapes', 'folo-n', 5, { batch: 32 }, { stepsPerEpoch: optimizerSteps(800, 32), epochSeconds: 6, mapMax: 0.3, tau: 40, imgsPerS: 540, createdAt: t0 - 2 * HOUR, startedAt: t0 - 2 * HOUR + 2_000, terminal: { status: 'completed', atEpoch: 5 } })]
      : []),
  ];
  const finishing = run('run_e6b9', 'shapes-hard-n', 'ds_shapes_hard', 'folo-n', 60, {}, { stepsPerEpoch: 250, epochSeconds: 6, mapMax: 0.52, tau: 12, imgsPerS: 520, createdAt: t0 - 60 * 6000 - 5000, startedAt: t0 - 60 * 6000 + 3000 });
  const trainSplit = run('run_m1n1', 'fasteners-mini-n', 'ds_fasteners_mini', 'folo-n', 60, { weights: 'm_fast_n' }, { stepsPerEpoch: optimizerSteps(24, 16), epochSeconds: 2.5, mapMax: 0.74, tau: 9, imgsPerS: 480, createdAt: t0 - 3 * HOUR, startedAt: t0 - 3 * HOUR + 2_000, terminal: { status: 'completed', atEpoch: 60 }, modelId: 'm_mini_run' });

  const all = [
    ...(scenario === 'finishing' ? [...list.filter((p) => p.id !== 'run_7d1e'), finishing] : scenario === 'train-split' ? [...list, trainSplit] : list),
    ...cloudRuns(t0, scenario),
  ];
  return all.map((p) => withResolved({ ...p, classNames: [...(specs.find((s) => s.id === p.config.dataset_id)?.classes ?? [])] }));
}

function rented(id: string, nonce: string, providerRef: string, launchedAt: number, [provisionMs, bootMs, syncMs]: [number, number, number], uploadMiB: number, weightsMiB: number, maxHours: number): CloudTimeline {
  const MiB = 2 ** 20;
  return { connectionId: 'cc_4d2a', provider: 'runpod', offer: RTX_4090, maxHours, instanceId: `ci_${nonce}`, instanceName: `folo-${id}-${nonce}`, providerRef, launchedAt, provisionMs, bootMs, syncMs, uploadBytes: uploadMiB * MiB, weightsBytes: weightsMiB * MiB };
}

function cloudRuns(t0: number, scenario: Scenario): Omit<RunProfile, 'classNames'>[] {
  if (['cloud-off', 'cloud-none', 'no-throughput', 'empty'].includes(scenario)) return [];
  const compute = (max_hours: number) => ({ device: 'auto' as const, compute: { connection_id: 'cc_4d2a', offer_id: RTX_4090.id, max_hours } });
  const GPU_4090 = 'NVIDIA GeForce RTX 4090 (vulkan)';

  const finishedAt = scenario === 'cloud-trouble' ? t0 - 2 * HOUR : t0 - 2 * DAY - 5 * HOUR;
  const done = rented('run_c3d5', '4c1a', 'k2x9wq7m3fz1', finishedAt, [40_000, 3 * MIN, 70_000], 64, 330, 2);
  if (scenario === 'cloud-trouble') done.stuck = 'RunPod rejected this API key';
  const finished = run('run_c3d5', 'shapes-m', 'ds_shapes', 'folo-m', 100, compute(2), { stepsPerEpoch: optimizerSteps(800, 16), epochSeconds: 9.4, mapMax: 0.8, tau: 9, imgsPerS: 410, createdAt: finishedAt, startedAt: trainAt(done), modelId: 'm_shapes_m', device: GPU_4090, cloud: done });
  finished.terminal = { status: 'completed', atEpoch: 100, at: cloudFinish({ ...finished, cloud: done }) };

  const out = [finished];
  if (scenario === 'cloud-training') {
    const c = rented('run_c7b1', '9d03', 'p7m2v8x4qk1c', t0 - 40 * MIN, [40_000, 3 * MIN, 140_000], 515, 410, 3);
    out.push(run('run_c7b1', 'fasteners-l', 'ds_fasteners', 'folo-l', 100, compute(3), { stepsPerEpoch: optimizerSteps(1920, 16), epochSeconds: 60, mapMax: 0.7, tau: 16, imgsPerS: 160, createdAt: c.launchedAt, startedAt: trainAt(c), device: GPU_4090, cloud: c }));
  }
  if (scenario === 'cloud-upload') {
    const c = rented('run_c9e4', '2b7e', 'q4w8e2r6t1y5', t0 - 3 * MIN, [30_000, 60_000, 6 * MIN], 460, 1100, 8);
    out.push(run('run_c9e4', 'shapes-hard-x', 'ds_shapes_hard', 'folo-x', 100, compute(8), { stepsPerEpoch: optimizerSteps(4000, 16), epochSeconds: 45, mapMax: 0.72, tau: 14, imgsPerS: 120, createdAt: c.launchedAt, startedAt: trainAt(c), device: GPU_4090, cloud: c }));
  }
  return out;
}

export function withResolved(p: RunProfile, train?: number): RunProfile {
  const images = train ?? specs.find((s) => s.id === p.config.dataset_id)?.splits.train ?? 0;
  return { ...p, resolved: resolveTrain(p.config, images, p.classes, p.stepsPerEpoch) };
}
