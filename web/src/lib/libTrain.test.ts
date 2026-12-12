// Training estimation, OOM recovery, throughput provenance, and `folo train` CLI builder + shared Rust fixture tests.
import { readFileSync, writeFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { ApiError } from '$lib/api/client';
import { MockApi } from '$lib/api/mock';
import type { Model, RunEstimate, TrainConfig } from '$lib/api/types';
import { referenceVram } from '$lib/reference';
import { fitFix, fitFixes, fitsGpu, isOom, largestFittingBatch, oomCalibration, oomDetail, oomFixes, retryPath, useLabel, vramForecaster, type VramOf } from './oom';
import { basisLine, loadThroughput, measuredHere, measuredLatency, measuredRows, measuredTraining, timeRange } from './throughput';
import { cliServerUrl, quote, serverCommand, trainCommand, weightsRef } from './trainCli';

const GiB = 2 ** 30;
const baseCfg: TrainConfig = {
  name: 'fasteners-s', dataset_id: 'ds_fasteners', arch: 'folo-s', epochs: 100, batch: 16, imgsz: 640,
  device: 'auto', optimizer: 'auto', lr0: 0.01, weights: null,
  augment: { mosaic: 1, mixup: 0, hsv: [0.015, 0.7, 0.4], fliplr: 0.5, scale: 0.5, translate: 0.1, close_mosaic: 10 },
  seed: 0,
};

describe('oom', () => {
  const cfg = (c: Partial<TrainConfig>) => ({ batch: 16, imgsz: 640, arch: 'folo-s' as const, device: 'auto' as const, ...c });
  const full = (c: Partial<TrainConfig> = {}): TrainConfig => ({ ...baseCfg, name: 'r', dataset_id: 'ds', arch: 'folo-m', batch: 32, imgsz: 960, ...c });
  const reference: VramOf = async (c) => ({ bytes: referenceVram(c.arch, c.imgsz, c.batch, c.amp ?? false), measured: false });

  it('recognises GPU OOM wordings/API codes, orders fixes, and builds retry links', () => {
    for (const yes of [
      'the GPU ran out of memory (wgpu backend: Out of Memory)',
      'gpu:0 out of memory: tried to allocate 2.25 GiB (15.21 GiB of 15.99 GiB in use)',
      'GPU out of memory: tried to allocate 1.19 GiB',
      new ApiError(507, 'gpu_out_of_memory', 'the GPU ran out of memory (x)', 'lower `batch`'),
      new ApiError(500, 'internal', 'wgpu backend: OutOfMemory'),
    ]) expect(isOom(yes)).toBe(true);
    expect(isOom('Allocation failed', 'gpu_out_of_memory')).toBe(true);
    expect(isOom(null, 'gpu_out_of_memory')).toBe(true);
    for (const no of [
      'dataset folder is gone', 'invalid config: out of memory? no',
      new ApiError(400, 'invalid_config', 'batch 4096 would run out of memory'),
      'io error: failed to decode image: out of memory (host)',
      'training failed: the loader ran out of memory',
      new ApiError(404, 'device_not_found', 'device gpu:3 is not available'), null, undefined,
    ]) expect(isOom(no)).toBe(false);
    expect([
      oomDetail('the GPU ran out of memory (wgpu backend: Out of Memory)'),
      oomDetail('gpu:0 out of memory: tried to allocate 2.25 GiB'),
      oomDetail('the GPU ran out of memory'), oomDetail(null),
    ]).toEqual(['wgpu backend: Out of Memory', 'gpu:0 out of memory: tried to allocate 2.25 GiB', null, null]);

    expect(oomFixes(cfg({ batch: 32, imgsz: 960, arch: 'folo-m' })).map((f) => f.label)).toEqual(['Review with batch 16', 'Review at 640 px', 'Review with folo-s']);
    expect(oomFixes(cfg({ batch: 4 })).map((f) => f.kind)).toEqual(['imgsz', 'arch', 'batch']);
    expect(oomFixes(cfg({ batch: 1 })).map((f) => f.kind)).toEqual(['imgsz', 'arch']);
    const [b, s] = oomFixes(cfg({ batch: 7, imgsz: 1024 }));
    expect([b?.query, s?.query]).toEqual([{ batch: '3' }, { imgsz: '960' }]);
    expect(oomFixes(cfg({ batch: 1, imgsz: 320, arch: 'folo-n' })).map((f) => f.kind)).toEqual(['cpu']);
    expect(oomFixes(cfg({ batch: 1, imgsz: 320, arch: 'folo-n', device: 'cpu' }))).toEqual([]);
    const [fix] = oomFixes(cfg({ batch: 64 }));
    expect([retryPath('run_a2f0', fix), retryPath('run_a2f0')]).toEqual(['/runs/new?from=run_a2f0&batch=32', '/runs/new?from=run_a2f0']);
  });

  it('fits fixes with headroom/calibration, bounds search concurrency, and falls back in vramForecaster', async () => {
    const fixes = await fitFixes(full(), 16 * GiB, reference);
    expect(fixes[0]).toMatchObject({ kind: 'batch', label: 'Review with batch 8', query: { batch: '8' }, fits: true });
    expect(fixes[0]!.vram! / GiB).toBeCloseTo(13.6, 1);
    expect(referenceVram('folo-m', 960, 16, false) / GiB).toBeCloseTo(26.9, 1);
    expect([fitsGpu(fixes[0]!.vram!, 16 * GiB), fitsGpu(referenceVram('folo-m', 960, 9, false), 16 * GiB)]).toEqual([true, false]);
    expect(fixes.map((f) => f.label)).toEqual(['Review with batch 8', 'Review at 640 px, batch 19', 'Review with folo-s, batch 16']);
    expect(fixes.every((f) => f.fits && fitsGpu(f.vram!, 16 * GiB))).toBe(true);
    expect(fixes[1]!.query).toEqual({ imgsz: '640', batch: '19' });

    const tight: VramOf = async (c) => ({ bytes: c.batch >= 16 ? 15 * GiB : 7 * GiB, measured: false });
    expect((await fitFixes(full({ batch: 32, imgsz: 320, arch: 'folo-n' }), 16 * GiB, tight))[0]).toMatchObject({ label: 'Review with batch 15', fits: true });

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
    expect((await fitFixes(full({ batch: 32 }), 16 * GiB, async (c) => ({ bytes: c.batch * GiB, measured: false })))[0]).toMatchObject({
      kind: 'batch', label: 'Review with batch 14', query: { batch: '14' }, vram: 14 * GiB, fits: true,
    });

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

    let abortCalls = 0;
    await expect(fitFixes(full({ batch: 32 }), 16 * GiB, async () => { abortCalls++; throw new DOMException('aborted', 'AbortError'); })).rejects.toThrow('aborted');
    expect(abortCalls).toBe(3);

    const lin = (calls: number[]) => async (b: number) => (calls.push(b), b * GiB);
    const under = (limit: number) => (v: number) => v <= limit * GiB;
    for (const [max, limit] of [[31, 14], [31, 31], [15, 1], [1024, 700], [7, 6]] as const) {
      const calls: number[] = [];
      expect(await largestFittingBatch(max, lin(calls), under(limit))).toEqual({ batch: limit, bytes: limit * GiB, fits: true });
      expect(calls.length).toBeLessThanOrEqual(Math.ceil(Math.log2(max + 1)));
    }
    expect(await largestFittingBatch(31, lin([]), under(0.5))).toEqual({ batch: 1, bytes: GiB, fits: false });
    expect([await largestFittingBatch(31, async () => null, under(8)), await largestFittingBatch(0, lin([]), under(8))]).toEqual([null, null]);

    const f = await fitFix(full({ batch: 16 }), 16 * GiB, reference);
    expect([
      f && useLabel(f), useLabel({ kind: 'imgsz', label: 'Review at 640 px, batch 16', query: {} }),
      useLabel({ kind: 'cpu', label: 'Review on the CPU', query: {} }),
      await fitFix(full(), 16 * GiB, async () => ({ bytes: 99 * GiB, measured: false })),
    ]).toEqual(['Use batch 8', 'Use 640 px, batch 16', 'Use the CPU', null]);

    const sys = (features: string[]) => ({ features }) as unknown as Parameters<typeof vramForecaster>[1];
    const api = { estimateRun: async () => ({ est_peak_vram_bytes: 5 * GiB, vram_source: 'measured' }) } as unknown as Parameters<typeof vramForecaster>[0];
    expect(await vramForecaster(api, sys(['run_estimate']))(full())).toEqual({ bytes: 5 * GiB, measured: true });
    expect(await vramForecaster(api, sys([]))(full())).toEqual({ bytes: referenceVram('folo-m', 960, 32, false), measured: false });
    const broken = { estimateRun: async () => Promise.reject(new Error('down')) } as unknown as Parameters<typeof vramForecaster>[0];
    expect((await vramForecaster(broken, sys(['run_estimate']))(full()))?.measured).toBe(false);
    expect(await vramForecaster(api, sys(['run_estimate']))(full({ device: 'cpu' }))).toBeNull();
  });
});

describe('throughput', () => {
  it('formats timeRange, reads throughput tables, and builds basisLine', async () => {
    expect([
      timeRange(18.4 * 60, 23.2 * 60), timeRange(4300, 5800), timeRange(50 * 60, 4300),
      timeRange(4300, 4310), timeRange(10, 50), timeRange(10, 70),
    ]).toEqual(['18–24 min', '1.2–1.6 h', '50 min – 1.2 h', '~1.2 h', 'under 1 min', '1–2 min']);

    expect([await loadThroughput(new MockApi('no-throughput', 0)), await loadThroughput(new MockApi('error', 0))]).toEqual([null, null]);
    const t = (await loadThroughput(new MockApi('normal', 0)))!;
    const m = measuredRows(t);
    expect(m.training.length).toBeGreaterThan(0);
    const other = m.inference.find((r) => r.measured_on !== t.device_name)!;
    expect([measuredHere(t, other), measuredLatency(t, 'folo-s'), measuredLatency(t, 'folo-n')?.latency_ms, measuredTraining(t, 'folo-n')?.imgs_per_s]).toEqual([
      false, undefined, 5.9, 212.4,
    ]);
    expect(t.training.some((r) => r.source === 'reference' && measuredHere(t, r))).toBe(false);

    const est = (o: Partial<RunEstimate['basis']>, e: Partial<RunEstimate> = {}) => ({
      device: 'gpu:0', device_name: 'NVIDIA GeForce RTX 4080 SUPER', confidence: 'high',
      basis: { source: 'measured', arch: 'folo-n', imgsz: 640, batch: 16, amp: false, measured_on: 'NVIDIA GeForce RTX 4080 SUPER', samples: 99, updated: null, exact: true, note: '', ...o },
      ...e,
    }) as RunEstimate;
    expect([
      basisLine(est({})), basisLine(est({ samples: 1 }, { device: 'cpu' })),
      basisLine(est({ exact: false, arch: 'folo-s' })), basisLine(est({ exact: false, arch: 'folo-s' }, { confidence: 'low' })),
      basisLine(est({ source: 'reference' })),
      basisLine(est({ source: 'reference', measured_on: 'Intel Core i7-14700KF' }, { device: 'cpu', device_name: 'AMD Ryzen 9' })),
    ]).toEqual([
      'Measured on this GPU · 99 samples', 'Measured on this CPU · 1 sample',
      'Scaled from folo-s at 640 px on this GPU', 'Wide range: scaled from folo-s at 640 px',
      'Reference benchmarks · not run here yet', 'Wide range: not run on this CPU yet',
    ]);
  });
});

describe('trainCommand & shared Rust CLI fixture', () => {
  const model = (extra: Partial<Model> = {}) => ({ id: 'm_d849e303', name: 'fasteners-n-best', arch: 'folo-n', ...extra }) as Model;
  const ft = (extra: Partial<TrainConfig> = {}): TrainConfig => ({ ...baseCfg, name: 'fasteners-n-2', arch: 'folo-n', epochs: 15, weights: 'm_d849e303', ...extra });
  const split = (line: string): string[] => {
    const out: string[] = [];
    const re = /['‘’‚‛]((?:[^'‘’‚‛]|['‘’‚‛]{2})*)['‘’‚‛]|(\S+)/g;
    for (let m = re.exec(line); m; m = re.exec(line)) out.push(m[1] !== undefined ? m[1].replace(/(['‘’‚‛])['‘’‚‛]/g, '$1') : m[2]!);
    return out;
  };

  it('handles fine-tuning paths/placeholders/published weights, quoting, cloud flags, and autoBatch', () => {
    const c = trainCommand(ft({ amp: true }), 'D:/folo-dogfood3/fasteners', model({ path: 'D:/folo/models/fasteners-n-best.folo' }));
    expect(c.line).toBe('folo train --data D:/folo-dogfood3/fasteners --weights D:/folo/models/fasteners-n-best.folo --epochs 15 --batch 16 --imgsz 640 --amp --head o2m --name fasteners-n-2');
    expect([c.argv.includes('--model'), c.placeholder]).toEqual([false, null]);

    const ph = trainCommand(ft(), 'D:/fasteners', model());
    expect(ph.line).toContain('--weights <path to fasteners-n-best.folo>');
    expect(ph.line).not.toContain('m_d849e303');
    expect([ph.placeholder, weightsRef('m_x', undefined)]).toEqual(['fasteners-n-best.folo', { kind: 'placeholder', value: '<path to m_x.folo>', file: 'm_x.folo' }]);

    const coco = model({ id: 'folo-n-coco', name: 'folo-n-coco', source: 'published', about: 'folo-n trained on COCO' });
    const pub = trainCommand(ft({ weights: 'folo-n-coco' }), 'D:/fasteners', coco);
    expect([pub.line, pub.placeholder, weightsRef('folo-n-coco', { ...coco, path: 'C:/Users/me/.folo/weights/folo-n-coco.folo' })]).toEqual([
      'folo train --data D:/fasteners --weights folo-n-coco --epochs 15 --batch 16 --imgsz 640 --head o2m --name fasteners-n-2',
      null, { kind: 'path', value: 'folo-n-coco' },
    ]);
    expect(trainCommand(baseCfg, 'D:/fasteners').line).toBe('folo train --data D:/fasteners --model folo-s --epochs 100 --batch 16 --imgsz 640 --name fasteners-s');

    const custom = trainCommand(
      { ...baseCfg, device: 'gpu:1', optimizer: 'adamw', lr0: 0.002, head: 'o2o', seed: 7, augment: { mosaic: 0.5, mixup: 0.1, hsv: [0, 0.5, 0.3], fliplr: 0, scale: 0.25, translate: 0.2, close_mosaic: 5 } },
      'D:/fasteners',
    );
    expect(custom.parts.slice(6)).toEqual([
      '--device gpu:1', '--optimizer adamw', '--lr0 0.002', '--head o2o', '--mosaic 0.5', '--mixup 0.1',
      '--hsv 0 0.5 0.3', '--fliplr 0', '--scale 0.25', '--translate 0.2', '--close-mosaic 5', '--seed 7', '--name fasteners-s',
    ]);

    expect([quote('D:/data/fasteners'), quote('D:\\data\\fasteners'), quote('D:/my data/fasteners'), quote("D:/O'Brien/data"), quote('D:/O’Brien’s/data')]).toEqual([
      'D:/data/fasteners', 'D:\\data\\fasteners', "'D:/my data/fasteners'", "'D:/O''Brien/data'", "'D:/O’’Brien’’s/data'",
    ]);
    for (const w of ['a,b', '@x', '$x', '#x', 'a`b', '(x)', 'a;b', '--%']) expect(quote(w)).toBe(`'${w}'`);

    const spaced = trainCommand(baseCfg, 'C:/Users/me/My Datasets/fasteners');
    expect(split(spaced.line).slice(1)).toEqual(spaced.argv);
    const apos = trainCommand(ft({ name: "Bob's fasteners" }), "D:/O'Brien/data", model({ path: "D:/models/O'Brien's best.folo" }));
    expect(apos.line).toBe("folo train --data 'D:/O''Brien/data' --weights 'D:/models/O''Brien''s best.folo' --epochs 15 --batch 16 --imgsz 640 --head o2m --name 'Bob''s fasteners'");
    expect(split(apos.line).slice(1)).toEqual(apos.argv);
    expect(apos.argv).toContain("D:/O'Brien/data");

    const dash = trainCommand({ ...baseCfg, name: '--amp' }, 'D:/fasteners');
    expect([dash.argv.includes('--name=--amp'), dash.argv.includes('--amp'), dash.line]).toEqual([
      true, false, 'folo train --data D:/fasteners --model folo-s --epochs 100 --batch 16 --imgsz 640 --name=--amp',
    ]);
    const dashSpaced = trainCommand({ ...baseCfg, name: '-my run' }, 'D:/fasteners');
    expect([dashSpaced.argv.at(-1), split(dashSpaced.line).slice(1)]).toEqual(['--name=-my run', dashSpaced.argv]);
    expect([serverCommand({ cli: 'folo train --data x' }), serverCommand({}), serverCommand(null)]).toEqual(['folo train --data x', null, null]);
    const ab = trainCommand(baseCfg, 'D:/fasteners', undefined, { autoBatch: true });
    expect([ab.argv.slice(-2), ab.parts.at(-1), split(ab.line).slice(1)]).toEqual([['--set', 'auto_batch=true'], '--set auto_batch=true', ab.argv]);

    const cloudCfg: TrainConfig = { ...baseCfg, device: 'gpu:0', compute: { connection_id: 'cc_4d2a', offer_id: 'NVIDIA GeForce RTX 4090@secure', max_hours: 8, disk_gb: 60 } };
    const cl = trainCommand(cloudCfg, 'D:/fasteners', undefined, { autoBatch: true, maxPreemptRetries: 5 });
    expect([cl.argv.includes('--device'), cl.argv.includes('--set'), split(cl.line).slice(1)]).toEqual([false, false, cl.argv]);
    expect(cl.line).toBe("folo train --data D:/fasteners --model folo-s --epochs 100 --batch 16 --imgsz 640 --name fasteners-s --cloud cc_4d2a --offer 'NVIDIA GeForce RTX 4090@secure' --max-hours 8 --disk-gb 60 --max-preempt-retries 5");

    const defCloud: TrainConfig = { ...baseCfg, compute: { connection_id: 'cc_4d2a', offer_id: 'gpu:0', max_hours: 12 } };
    expect(trainCommand(defCloud, 'D:/fasteners', undefined, { maxPreemptRetries: 3 }).line).toBe('folo train --data D:/fasteners --model folo-s --epochs 100 --batch 16 --imgsz 640 --name fasteners-s --cloud cc_4d2a --offer gpu:0');
    const disabled = trainCommand(defCloud, 'D:/fasteners', undefined, { maxPreemptRetries: 0 });
    expect([disabled.line.includes('--max-preempt-retries 0'), split(disabled.line).slice(1)]).toEqual([true, disabled.argv]);
    expect(trainCommand(defCloud, 'D:/fasteners', undefined, { maxPreemptRetries: 21 }).argv).not.toContain('--max-preempt-retries');
    expect(trainCommand({ ...baseCfg, compute: { connection_id: '', offer_id: 'gpu:0' } }, 'D:/fasteners').argv).not.toContain('--cloud');

    const cloudFt = trainCommand({ ...ft({ weights: 'm_saved42' }), compute: { connection_id: 'cc_4d2a', offer_id: 'gpu:0' } }, 'D:/fasteners', model({ id: 'm_saved42', path: 'D:/folo/models/saved.folo', source: 'run' }), { serverUrl: 'http://gpu-box:7878' });
    expect([cloudFt.placeholder, cloudFt.argv[cloudFt.argv.indexOf('--weights') + 1], cloudFt.line.includes('saved.folo'), cloudFt.line.includes('--server http://gpu-box:7878'), split(cloudFt.line).slice(1)]).toEqual([
      null, 'm_saved42', false, true, cloudFt.argv,
    ]);
    const cloudNoPath = trainCommand({ ...ft({ weights: 'm_imported' }), compute: { connection_id: 'cc_4d2a', offer_id: 'gpu:0' } }, 'D:/fasteners', model({ id: 'm_imported', path: undefined }));
    expect([cloudNoPath.placeholder, cloudNoPath.argv[cloudNoPath.argv.indexOf('--weights') + 1]]).toEqual([null, 'm_imported']);
    expect([
      cliServerUrl('http://gpu-box:7878/', 'mock', 'http://localhost:3000'),
      cliServerUrl('https://büro.example/équipe/', 'mock', 'http://localhost:3000'),
      cliServerUrl('', 'live', 'https://studio.example.com/'),
      cliServerUrl('', 'mock', 'http://localhost:3000'),
    ]).toEqual(['http://gpu-box:7878', 'https://xn--bro-hoa.example/%C3%A9quipe', 'https://studio.example.com', null]);
  });

  it('keeps trainCli.fixtures.json in sync with crates/folo-cli/tests/studio_cli.rs', () => {
    const FIXTURE = new URL('./trainCli.fixtures.json', import.meta.url);
    const withPath = model({ path: 'D:/folo/data/models/fasteners-n-best.folo' });
    const cases: { name: string; config: TrainConfig; data: string; model?: Model }[] = [
      { name: 'from scratch', config: baseCfg, data: 'D:/folo-dogfood3/fasteners' },
      { name: 'fine-tune from a path', config: ft(), data: 'D:/folo-dogfood3/fasteners', model: withPath },
      { name: 'fine-tune, mixed precision, end to end', config: ft({ amp: true, head: 'o2o', device: 'gpu:0' }), data: 'D:/folo-dogfood3/fasteners', model: withPath },
      { name: 'mixed precision', config: { ...baseCfg, amp: true }, data: 'D:/fasteners' },
      { name: 'end to end', config: { ...baseCfg, head: 'o2o' }, data: 'D:/fasteners' },
      { name: 'device auto', config: { ...baseCfg, device: 'auto' }, data: 'D:/fasteners' },
      { name: 'device cpu', config: { ...baseCfg, device: 'cpu' }, data: 'D:/fasteners' },
      { name: 'device gpu:0', config: { ...baseCfg, device: 'gpu:0' }, data: 'D:/fasteners' },
      { name: 'device gpu:1', config: { ...baseCfg, device: 'gpu:1' }, data: 'D:/fasteners' },
      { name: 'adamw at a custom lr0', config: { ...baseCfg, optimizer: 'adamw', lr0: 0.002 }, data: 'D:/fasteners' },
      { name: 'sgd at a custom lr0', config: { ...baseCfg, optimizer: 'sgd', lr0: 0.05 }, data: 'D:/fasteners' },
      { name: 'augmentation and seed', config: { ...baseCfg, arch: 'folo-m', batch: 8, imgsz: 960, epochs: 300, seed: 42, augment: { mosaic: 0.5, mixup: 0.1, hsv: [0, 0.5, 0.3], fliplr: 0, scale: 0.25, translate: 0.2, close_mosaic: 0 } }, data: 'D:/fasteners' },
      { name: 'a dataset path with spaces', config: { ...baseCfg, arch: 'folo-n' }, data: 'C:/Users/me/My Datasets/fasteners' },
      { name: 'a Windows path', config: { ...baseCfg, arch: 'folo-l' }, data: 'D:\\data\\shapes' },
      { name: 'an apostrophe in the dataset path and the name', config: { ...baseCfg, name: "Bob's fasteners" }, data: "D:/O'Brien/data" },
      { name: 'a name that starts with a dash', config: { ...baseCfg, name: '--amp' }, data: 'D:/fasteners' },
      { name: 'an apostrophe in the weights path', config: ft(), data: 'D:/fasteners', model: model({ path: "C:/Users/O'Brien/FOLO models/fasteners-n-best.folo" }) },
      { name: 'fine-tune from published weights', config: ft({ weights: 'folo-n-coco' }), data: 'D:/folo-dogfood3/fasteners', model: model({ id: 'folo-n-coco', name: 'folo-n-coco', source: 'published' }) },
    ];
    const fixture = cases.map(({ name, config, data, model: m }) => {
      const c = trainCommand(config, data, m);
      expect(c.placeholder).toBeNull();
      expect(split(c.line).slice(1)).toEqual(c.argv);
      return {
        name, command: c.line, argv: c.argv,
        expect: {
          data, model: config.weights ? null : config.arch, weights: config.weights ? (weightsRef(config.weights, m).value ?? null) : null,
          epochs: config.epochs, batch: config.batch, imgsz: config.imgsz, device: config.device,
          optimizer: config.optimizer, lr0: config.lr0, amp: !!config.amp,
          head: config.head === 'o2o' ? 'o2o' : config.weights ? 'o2m' : null,
          mosaic: config.augment.mosaic, mixup: config.augment.mixup, hsv: config.augment.hsv,
          fliplr: config.augment.fliplr, scale: config.augment.scale, translate: config.augment.translate,
          close_mosaic: config.augment.close_mosaic, seed: config.seed, name: config.name,
        },
      };
    });
    const text = `${JSON.stringify(fixture, null, 2)}\n`;
    let committed = '';
    try { committed = readFileSync(FIXTURE, 'utf8'); } catch { /* first run */ }
    if (committed !== text) writeFileSync(FIXTURE, text);
    expect(committed, 'trainCli.fixtures.json was out of date and has been rewritten: commit it').toBe(text);
  });
});
