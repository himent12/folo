import { describe, expect, it } from 'vitest';
import { ApiError } from '../client';
import type { TrainConfig } from '../types';
import { MockApi } from './index';

const base: TrainConfig = {
  name: 'e', dataset_id: 'ds_shapes', arch: 'folo-n', epochs: 50, batch: 16, imgsz: 640, device: 'auto',
  optimizer: 'auto', lr0: 0.01, weights: null, seed: 0, amp: false,
  augment: { mosaic: 1, mixup: 0, hsv: [0.015, 0.7, 0.4], fliplr: 0.5, scale: 0.5, translate: 0.1, close_mosaic: 10 },
};

describe('mock throughput (docs/API.md)', () => {
  it('lists measured rows before reference, estimates accurately across settings/CPU, and probes with conflicts', async () => {
    const api = new MockApi('normal', 0);
    const t = await api.throughput();
    const firstRef = t.training.findIndex((r) => r.source === 'reference');
    expect(t.training.slice(0, firstRef).every((r) => r.source === 'measured')).toBe(true);
    expect(t.training.slice(firstRef).every((r) => r.source === 'reference' && r.samples === 0 && r.updated === null)).toBe(true);
    expect(t.training.filter((r) => r.device === 'gpu:0' && r.arch === 'folo-n' && r.imgsz === 640 && r.batch === 16 && !r.amp)).toHaveLength(1);
    for (const arch of ['folo-m', 'folo-x'] as const) expect(t.inference.some((r) => r.arch === arch && r.imgsz === 320 && r.device === 'cpu')).toBe(true);

    const e = await api.estimateRun(base);
    expect([e.source, e.confidence, e.basis.exact]).toEqual(['measured', 'high', true]);
    expect(e.est_total_s_high / e.est_total_s).toBeLessThan(1.2);
    expect(e.phases.map((p) => [p.phase, p.epochs])).toEqual([['mosaic', 40], ['close_mosaic', 10]]);
    expect(e.est_total_s).toBeCloseTo(e.startup_s + e.phases.reduce((s, p) => s + p.epochs * p.epoch_s, 0), 0);
    const totalS = (c: Partial<TrainConfig>) => api.estimateRun({ ...base, ...c }).then((x) => x.est_total_s);
    expect(await totalS({ epochs: 100 })).toBeGreaterThan(e.est_total_s);
    expect(await totalS({ arch: 'folo-l' })).toBeGreaterThan(e.est_total_s);
    expect(await totalS({ imgsz: 320 })).toBeLessThan(e.est_total_s);
    expect(await totalS({ amp: true })).not.toBe(e.est_total_s);
    const b32 = await api.estimateRun({ ...base, batch: 32 });
    expect(b32.basis.exact).toBe(false);
    expect(b32.est_peak_vram_bytes!).toBeGreaterThan(e.est_peak_vram_bytes!);

    const cpu = await api.estimateRun({ ...base, device: 'cpu' });
    expect([cpu.source, cpu.confidence, cpu.est_peak_vram_bytes]).toEqual(['reference', 'low', null]);
    expect(cpu.est_total_s_high / cpu.est_total_s).toBeCloseTo(3);

    await expect(api.estimateRun({ ...base, dataset_id: 'nope' })).rejects.toMatchObject({ code: 'dataset_not_found' });
    await expect(api.estimateRun({ ...base, epochs: 0 })).rejects.toMatchObject({ code: 'invalid_config' });
    const off = new MockApi('no-throughput', 0);
    await expect(off.estimateRun(base)).rejects.toBeInstanceOf(ApiError);
    expect((await off.system()).features).not.toContain('throughput');
    expect((await api.system()).features).toEqual(expect.arrayContaining(['throughput', 'run_estimate', 'benchmark']));

    expect((await api.benchmark({})).training).toMatchObject({ arch: 'folo-n', imgsz: 320, amp: false, source: 'measured', probes: 1 });
    expect((await api.throughput()).training[0]).toMatchObject({ arch: 'folo-n', imgsz: 320, amp: false, source: 'measured', probes: 1 });
    await expect(api.benchmark({ budget_s: 11 })).rejects.toMatchObject({ code: 'invalid_body' });
    await api.createRun({ ...base, name: 'busy' });
    await expect(api.benchmark({})).rejects.toMatchObject({ status: 409, code: 'run_active' });
  });
});
