import { describe, expect, it } from 'vitest';
import { ApiError } from '$lib/api/client';
import type { TrainConfig } from '$lib/api/types';
import { referenceVram } from '$lib/reference';
import { fitFix, fitFixes, fitsGpu, isOom, largestFittingBatch, oomCalibration, oomDetail, oomFixes, retryPath, useLabel, vramForecaster, type VramOf } from './oom';

const GiB = 2 ** 30;
const cfg = (c: Partial<TrainConfig>) => ({ batch: 16, imgsz: 640, arch: 'folo-s' as const, device: 'auto' as const, ...c });
const full = (c: Partial<TrainConfig> = {}): TrainConfig => ({
  name: 'r', dataset_id: 'ds', arch: 'folo-m', epochs: 100, batch: 32, imgsz: 960, device: 'auto', optimizer: 'auto', lr0: 0.01,
  weights: null, augment: { mosaic: 1, mixup: 0, hsv: [0.015, 0.7, 0.4], fliplr: 0.5, scale: 0.5, translate: 0.1, close_mosaic: 10 }, seed: 0, ...c,
});
const reference: VramOf = async (c) => ({ bytes: referenceVram(c.arch, c.imgsz, c.batch, c.amp ?? false), measured: false });

describe('isOom & oomDetail', () => {
  it('recognises GPU OOM wordings and API codes, ignoring unrelated failures', () => {
    for (const yes of [
      'the GPU ran out of memory (wgpu backend: Out of Memory)',
      'gpu:0 out of memory: tried to allocate 2.25 GiB (15.21 GiB of 15.99 GiB in use)',
      'GPU out of memory: tried to allocate 1.19 GiB',
      new ApiError(507, 'gpu_out_of_memory', 'the GPU ran out of memory (x)', 'lower `batch`'),
      new ApiError(500, 'internal', 'wgpu backend: OutOfMemory'),
    ]) expect(isOom(yes)).toBe(true);

    for (const no of [
      'dataset folder is gone',
      'invalid config: out of memory? no',
      new ApiError(400, 'invalid_config', 'batch 4096 would run out of memory'),
      'io error: failed to decode image: out of memory (host)',
      'training failed: the loader ran out of memory',
      new ApiError(404, 'device_not_found', 'device gpu:3 is not available'),
      null,
      undefined,
    ]) expect(isOom(no)).toBe(false);

    expect([
      oomDetail('the GPU ran out of memory (wgpu backend: Out of Memory)'),
      oomDetail('gpu:0 out of memory: tried to allocate 2.25 GiB'),
      oomDetail('the GPU ran out of memory'),
      oomDetail(null),
    ]).toEqual(['wgpu backend: Out of Memory', 'gpu:0 out of memory: tried to allocate 2.25 GiB', null, null]);
  });
});

describe('oomFixes', () => {
  it('orders fixes by batch size, steps off non-standard sizes, falls back to CPU, and builds retry links', () => {
    expect(oomFixes(cfg({ batch: 32, imgsz: 960, arch: 'folo-m' })).map((f) => f.label)).toEqual(['Retry with batch 16', 'Retry at 640 px', 'Retry with folo-s']);
    expect(oomFixes(cfg({ batch: 4 })).map((f) => f.kind)).toEqual(['imgsz', 'arch', 'batch']);
    expect(oomFixes(cfg({ batch: 1 })).map((f) => f.kind)).toEqual(['imgsz', 'arch']);
    const [b, s] = oomFixes(cfg({ batch: 7, imgsz: 1024 }));
    expect([b?.query, s?.query]).toEqual([{ batch: '3' }, { imgsz: '960' }]);
    expect(oomFixes(cfg({ batch: 1, imgsz: 320, arch: 'folo-n' })).map((f) => f.kind)).toEqual(['cpu']);
    expect(oomFixes(cfg({ batch: 1, imgsz: 320, arch: 'folo-n', device: 'cpu' }))).toEqual([]);
    const [fix] = oomFixes(cfg({ batch: 64 }));
    expect([retryPath('run_a2f0', fix), retryPath('run_a2f0')]).toEqual(['/runs/new?from=run_a2f0&batch=32', '/runs/new?from=run_a2f0']);
  });
});

describe('fitFixes & largestFittingBatch', () => {
  it('fits each fix with 10% headroom, calibrates reference (never measured), and falls back to CPU or unforecast', async () => {
    const fixes = await fitFixes(full(), 16 * GiB, reference);
    expect(fixes[0]).toMatchObject({ kind: 'batch', label: 'Retry with batch 8', query: { batch: '8' }, fits: true });
    expect(fixes[0]!.vram! / GiB).toBeCloseTo(13.6, 1);
    expect(referenceVram('folo-m', 960, 16, false) / GiB).toBeCloseTo(26.9, 1);
    expect([fitsGpu(fixes[0]!.vram!, 16 * GiB), fitsGpu(referenceVram('folo-m', 960, 9, false), 16 * GiB)]).toEqual([true, false]);
    expect(fixes.map((f) => f.label)).toEqual(['Retry with batch 8', 'Retry at 640 px, batch 19', 'Retry with folo-s, batch 16']);
    expect(fixes.every((f) => f.fits && fitsGpu(f.vram!, 16 * GiB))).toBe(true);
    expect(fixes[1]!.query).toEqual({ imgsz: '640', batch: '19' });

    const tight: VramOf = async (c) => ({ bytes: c.batch >= 16 ? 15 * GiB : 7 * GiB, measured: false });
    expect((await fitFixes(full({ batch: 32, imgsz: 320, arch: 'folo-n' }), 16 * GiB, tight))[0]).toMatchObject({ label: 'Retry with batch 15', fits: true });

    const low = full({ arch: 'folo-n', batch: 32, imgsz: 640 });
    const k = oomCalibration(low, 16 * GiB);
    expect(k).toBeGreaterThan(1);
    const [ref] = await fitFixes(low, 16 * GiB, reference, k);
    expect(ref!.vram).toBeCloseTo(referenceVram('folo-n', 640, Number(ref!.query.batch), false) * k, 0);
    const measured: VramOf = async (c) => ({ bytes: c.batch * 0.5 * GiB, measured: true });
    expect((await fitFixes(low, 16 * GiB, measured, k))[0]).toMatchObject({ query: { batch: '28' }, vram: 14 * GiB });

    const huge = await fitFixes(full(), 16 * GiB, async () => ({ bytes: 99 * GiB, measured: false }));
    expect(huge[0]).toMatchObject({ kind: 'cpu', fits: true });
    expect(huge.slice(1).every((f) => f.fits === false)).toBe(true);
    expect(await fitFixes(full(), null, reference)).toEqual(oomFixes(full()));

    const linear: VramOf = async (c) => ({ bytes: c.batch * GiB, measured: false });
    expect((await fitFixes(full({ batch: 32 }), 16 * GiB, linear))[0]).toMatchObject({ kind: 'batch', label: 'Retry with batch 14', query: { batch: '14' }, vram: 14 * GiB, fits: true });
  });

  it('bounds forecast concurrency and count, and stops on abort', async () => {
    let out = 0, peak = 0;
    const asked: number[] = [];
    const counted: VramOf = async (c) => {
      asked.push(c.batch);
      peak = Math.max(peak, ++out);
      await new Promise((r) => setTimeout(r, 1));
      out--;
      return { bytes: referenceVram(c.arch, c.imgsz, c.batch, false), measured: false };
    };
    expect(await fitFixes(full({ batch: 32 }), 16 * GiB, counted)).toHaveLength(3);
    expect(peak).toBeLessThanOrEqual(3);
    expect(asked.length).toBeLessThanOrEqual(17);

    let calls = 0;
    await expect(fitFixes(full({ batch: 32 }), 16 * GiB, async () => { calls++; throw new DOMException('aborted', 'AbortError'); })).rejects.toThrow('aborted');
    expect(calls).toBe(3);
  });

  it('binary searches largestFittingBatch in O(log max) calls and handles misses/null', async () => {
    const linear = (calls: number[]) => async (b: number) => (calls.push(b), b * GiB);
    const under = (limit: number) => (v: number) => v <= limit * GiB;
    for (const [max, limit] of [[31, 14], [31, 31], [15, 1], [1024, 700], [7, 6]] as const) {
      const calls: number[] = [];
      expect(await largestFittingBatch(max, linear(calls), under(limit))).toEqual({ batch: limit, bytes: limit * GiB, fits: true });
      expect(calls.length).toBeLessThanOrEqual(Math.ceil(Math.log2(max + 1)));
    }
    expect(await largestFittingBatch(31, linear([]), under(0.5))).toEqual({ batch: 1, bytes: GiB, fits: false });
    expect(await largestFittingBatch(31, async () => null, under(8))).toBeNull();
    expect(await largestFittingBatch(0, linear([]), under(8))).toBeNull();
  });

  it('picks fitFix (never CPU), formats useLabel, and falls back in vramForecaster', async () => {
    const f = await fitFix(full({ batch: 16 }), 16 * GiB, reference);
    expect(f && useLabel(f)).toBe('Use batch 8');
    expect(useLabel({ kind: 'imgsz', label: 'Retry at 640 px, batch 16', query: {} })).toBe('Use 640 px, batch 16');
    expect(useLabel({ kind: 'cpu', label: 'Retry on the CPU', query: {} })).toBe('Use the CPU');
    expect(await fitFix(full(), 16 * GiB, async () => ({ bytes: 99 * GiB, measured: false }))).toBeNull();

    const sys = (features: string[]) => ({ features }) as unknown as Parameters<typeof vramForecaster>[1];
    const api = { estimateRun: async () => ({ est_peak_vram_bytes: 5 * GiB, vram_source: 'measured' }) } as unknown as Parameters<typeof vramForecaster>[0];
    expect(await vramForecaster(api, sys(['run_estimate']))(full())).toEqual({ bytes: 5 * GiB, measured: true });
    expect(await vramForecaster(api, sys([]))(full())).toEqual({ bytes: referenceVram('folo-m', 960, 32, false), measured: false });
    const broken = { estimateRun: async () => Promise.reject(new Error('down')) } as unknown as Parameters<typeof vramForecaster>[0];
    expect((await vramForecaster(broken, sys(['run_estimate']))(full()))?.measured).toBe(false);
    expect(await vramForecaster(api, sys(['run_estimate']))(full({ device: 'cpu' }))).toBeNull();
  });
});
