import { describe, expect, it } from 'vitest';
import type { Gpu, Run } from '$lib/api/types';
import type { ScoreContext } from '$lib/scoreSummary';
import { bestNote, deviceLine, runGpu, slotRun, unrankedKinds } from './helpers';

const run = (id: string, status: Run['status'], extra: Partial<Run> = {}) => ({ id, status, ...extra }) as unknown as Run;
const devRun = (device: string, label: string) => ({ device: label, config: { device } }) as unknown as Pick<Run, 'device' | 'config'>;
const ctx = (kind: ScoreContext['kind']): ScoreContext => ({ kind, datasetId: null, datasetName: null, split: null });
const gpus: Gpu[] = [
  { ordinal: 0, name: 'NVIDIA GeForce RTX 4080 SUPER', backend: 'vulkan', memory_bytes: 16e9, util: 0.93 },
  { ordinal: 1, name: 'NVIDIA GeForce RTX 3060', backend: 'vulkan', memory_bytes: 12e9, util: 0.12 },
];

describe('slotRun', () => {
  it('picks running/stopping, else starting local run, else undefined', () => {
    expect(slotRun([run('a', 'completed'), run('b', 'running'), run('c', 'queued', { queue_position: 1 })])?.id).toBe('b');
    expect(slotRun([run('a', 'stopping'), run('c', 'queued', { queue_position: null })])?.id).toBe('a');
    expect(slotRun([run('a', 'queued', { queue_position: 1 }), run('b', 'queued', { queue_position: null })])?.id).toBe('b');
    expect(slotRun([run('a', 'queued', { queue_position: 2 }), run('b', 'queued', { queue_position: 1 })])?.id).toBe('b');
    expect(slotRun([run('a', 'completed'), run('b', 'queued')])?.id).toBe('b');
    expect(slotRun(undefined)).toBeUndefined();
    expect(slotRun([run('a', 'completed'), run('b', 'queued', { queue_position: 2 })])).toBeUndefined();
    expect(slotRun([run('a', 'queued', { queue_position: null, cloud: {} as Run['cloud'] })])).toBeUndefined();
  });
});

describe('bestNote', () => {
  it('explains extra datasets, models trained elsewhere, and unknown splits', () => {
    const why = 'evaluation split unknown';
    expect(bestNote({ more: 0, elsewhere: 0, unknown: 0, why })).toBe('');
    expect(bestNote({ more: 0, ...unrankedKinds([ctx('imported'), ctx('published')]), why })).toBe(
      '2 models trained elsewhere (imported or downloaded) are not ranked.',
    );
    expect(bestNote({ more: 14, ...unrankedKinds([ctx('published'), ctx('run')]), why })).toBe(
      '14 more datasets in All models. 1 model trained elsewhere (imported or downloaded) is not ranked. 1 model not ranked: evaluation split unknown.',
    );
    expect(bestNote({ more: 1, elsewhere: 0, unknown: 2, why: 'could not load runs' })).toBe(
      '1 more dataset in All models. 2 models not ranked: could not load runs.',
    );
  });
});

describe('runGpu / deviceLine', () => {
  it('matches ordinal or unique adapter name and stays silent for CPU or unknown GPUs', () => {
    expect(runGpu(devRun('cpu', 'AMD Ryzen 9 7950X (cpu)'), gpus)).toBeNull();
    expect(deviceLine(devRun('cpu', 'AMD Ryzen 9 7950X (cpu)'), gpus)).toBe('Ryzen 9 7950X (CPU)');
    expect(runGpu(devRun('gpu:1', 'NVIDIA GeForce RTX 3060 (vulkan)'), gpus)?.ordinal).toBe(1);
    expect(deviceLine(devRun('gpu:1', 'NVIDIA GeForce RTX 3060 (vulkan)'), gpus)).toBe('RTX 3060 · GPU 12% busy');
    expect(runGpu(devRun('auto', 'NVIDIA GeForce RTX 4080 SUPER (vulkan)'), gpus)?.ordinal).toBe(0);
    expect(runGpu(devRun('auto', 'Some other adapter'), gpus)).toBeNull();
    expect(runGpu(devRun('gpu:7', 'x'), gpus)).toBeNull();
  });
});
