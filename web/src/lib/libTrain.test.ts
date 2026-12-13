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

describe('oom & throughput', () => {
  const cfg = (c: Partial<TrainConfig>) => ({ batch: 16, imgsz: 640, arch: 'folo-s' as const, device: 'auto' as const, ...c });
  const full = (c: Partial<TrainConfig> = {}): TrainConfig => ({ ...baseCfg, name: 'r', dataset_id: 'ds', arch: 'folo-m', batch: 32, imgsz: 960, ...c });
  const reference: VramOf = async (c) => ({ bytes: referenceVram(c.arch, c.imgsz, c.batch, c.amp ?? false), measured: false });

  it('recognises OOM, fits VRAM fixes with bounded concurrency, and resolves throughput tables/basisLine', async () => {
    for (const yes of ['the GPU ran out of memory (wgpu backend: Out of Memory)', new ApiError(507, 'gpu_out_of_memory', 'oom')]) expect(isOom(yes)).toBe(true);
    expect([isOom(null, 'gpu_out_of_memory'), isOom('dataset folder is gone'), isOom(new ApiError(400, 'invalid_config', 'out of memory')), oomDetail('the GPU ran out of memory (wgpu backend: Out of Memory)')]).toEqual([true, false, false, 'wgpu backend: Out of Memory']);
    expect([oomFixes(cfg({ batch: 32, imgsz: 960, arch: 'folo-m' })).map((f) => f.label), oomFixes(cfg({ batch: 1, imgsz: 320, arch: 'folo-n' })).map((f) => f.kind), retryPath('run_a', oomFixes(cfg({ batch: 64 }))[0])]).toEqual([
      ['Review with batch 16', 'Review at 640 px', 'Review with folo-s'], ['cpu'], '/runs/new?from=run_a&batch=32',
    ]);

    const fixes = await fitFixes(full(), 16 * GiB, reference);
    expect([fixes.map((f) => f.label), fixes.every((f) => f.fits && fitsGpu(f.vram!, 16 * GiB))]).toEqual([['Review with batch 8', 'Review at 640 px, batch 19', 'Review with folo-s, batch 16'], true]);
    const low = full({ arch: 'folo-n', batch: 32, imgsz: 640 }), k = oomCalibration(low, 16 * GiB);
    expect([k > 1, (await fitFixes(low, 16 * GiB, async (c) => ({ bytes: c.batch * 0.5 * GiB, measured: true }), k))[0]?.query.batch]).toEqual([true, '28']);
    expect((await fitFixes(full(), 16 * GiB, async () => ({ bytes: 99 * GiB, measured: false })))[0]).toMatchObject({ kind: 'cpu', fits: true });

    let out = 0, peak = 0; const calls: number[] = [];
    await fitFixes(full({ batch: 32 }), 16 * GiB, async (c) => { peak = Math.max(peak, ++out); await new Promise((r) => setTimeout(r, 1)); out--; return { bytes: referenceVram(c.arch, c.imgsz, c.batch, false), measured: false }; });
    expect(peak).toBeLessThanOrEqual(3);
    expect(await largestFittingBatch(31, async (b) => (calls.push(b), b * GiB), (v) => v <= 14 * GiB)).toEqual({ batch: 14, bytes: 14 * GiB, fits: true });
    expect([calls.length <= 5, useLabel((await fitFix(full({ batch: 16 }), 16 * GiB, reference))!)]).toEqual([true, 'Use batch 8']);
    const api = { estimateRun: async () => ({ est_peak_vram_bytes: 5 * GiB, vram_source: 'measured' }) } as unknown as Parameters<typeof vramForecaster>[0];
    expect([await vramForecaster(api, { features: ['run_estimate'] } as never)(full()), await vramForecaster(api, { features: ['run_estimate'] } as never)(full({ device: 'cpu' }))]).toEqual([{ bytes: 5 * GiB, measured: true }, null]);

    expect([timeRange(18.4 * 60, 23.2 * 60), timeRange(50 * 60, 4300), timeRange(10, 50), await loadThroughput(new MockApi('no-throughput', 0))]).toEqual(['18–24 min', '50 min – 1.2 h', 'under 1 min', null]);
    const t = (await loadThroughput(new MockApi('normal', 0)))!, m = measuredRows(t);
    expect([measuredHere(t, m.inference.find((r) => r.measured_on !== t.device_name)!), measuredLatency(t, 'folo-n')?.latency_ms, measuredTraining(t, 'folo-n')?.imgs_per_s]).toEqual([false, 5.9, 212.4]);
    const est = (o: Partial<RunEstimate['basis']>, e: Partial<RunEstimate> = {}) => ({
      device: 'gpu:0', device_name: 'RTX 4080 SUPER', confidence: 'high',
      basis: { source: 'measured', arch: 'folo-n', imgsz: 640, batch: 16, amp: false, measured_on: 'RTX 4080 SUPER', samples: 99, updated: null, exact: true, note: '', ...o }, ...e,
    }) as RunEstimate;
    expect([basisLine(est({})), basisLine(est({ exact: false, arch: 'folo-s' }, { confidence: 'low' })), basisLine(est({ source: 'reference' }))]).toEqual([
      'Measured on this GPU · 99 samples', 'Wide range: scaled from folo-s at 640 px', 'Reference benchmarks · not run here yet',
    ]);
  });
});

describe('trainCommand & shared Rust CLI fixture', () => {
  const model = (extra: Partial<Model> = {}) => ({ id: 'm_d849e303', name: 'fasteners-n-best', arch: 'folo-n', ...extra }) as Model;
  const ft = (extra: Partial<TrainConfig> = {}): TrainConfig => ({ ...baseCfg, name: 'fasteners-n-2', arch: 'folo-n', epochs: 15, weights: 'm_d849e303', ...extra });
  const split = (line: string): string[] => {
    const out: string[] = [], re = /['‘’‚‛]((?:[^'‘’‚‛]|['‘’‚‛]{2})*)['‘’‚‛]|(\S+)/g;
    for (let m = re.exec(line); m; m = re.exec(line)) out.push(m[1] !== undefined ? m[1].replace(/(['‘’‚‛])['‘’‚‛]/g, '$1') : m[2]!);
    return out;
  };

  it('builds fine-tune, quoted, dash-prefixed, autoBatch, and cloud commands', () => {
    const ph = trainCommand(ft(), 'D:/fasteners', model());
    expect([ph.placeholder, weightsRef('m_x', undefined)]).toEqual(['fasteners-n-best.folo', { kind: 'placeholder', value: '<path to m_x.folo>', file: 'm_x.folo' }]);
    const apos = trainCommand(ft({ name: "Bob's fasteners" }), "D:/O'Brien/data", model({ path: "D:/models/O'Brien's best.folo" }));
    expect([split(apos.line).slice(1), quote('D:/my data'), quote('a;b'), serverCommand({ cli: 'folo train' }), serverCommand(null)]).toEqual([apos.argv, "'D:/my data'", "'a;b'", 'folo train', null]);
    const dash = trainCommand({ ...baseCfg, name: '--amp' }, 'D:/fasteners');
    expect([dash.argv.includes('--name=--amp'), trainCommand(baseCfg, 'D:/fasteners', undefined, { autoBatch: true }).argv.slice(-2)]).toEqual([true, ['--set', 'auto_batch=true']]);
    const cl = trainCommand({ ...baseCfg, device: 'gpu:0', compute: { connection_id: 'cc_4d2a', offer_id: 'RTX 4090@secure', max_hours: 8, disk_gb: 60 } }, 'D:/fasteners', undefined, { autoBatch: true, maxPreemptRetries: 5 });
    expect([cl.argv.includes('--device'), cl.argv.includes('--set'), split(cl.line).slice(1)]).toEqual([false, false, cl.argv]);
    expect([
      trainCommand({ ...ft({ weights: 'm_saved' }), compute: { connection_id: 'cc_1', offer_id: 'gpu:0' } }, 'D:/f', model({ id: 'm_saved', path: 'D:/s.folo' }), { serverUrl: 'http://gpu:7878' }).line.includes('--server http://gpu:7878'),
      cliServerUrl('https://büro.example/équipe/', 'mock', 'http://localhost:3000'), cliServerUrl('', 'live', 'https://studio.example.com/'),
    ]).toEqual([true, 'https://xn--bro-hoa.example/%C3%A9quipe', 'https://studio.example.com']);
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
      expect([c.placeholder, split(c.line).slice(1)]).toEqual([null, c.argv]);
      return {
        name, command: c.line, argv: c.argv,
        expect: {
          data, model: config.weights ? null : config.arch, weights: config.weights ? (weightsRef(config.weights, m).value ?? null) : null,
          epochs: config.epochs, batch: config.batch, imgsz: config.imgsz, device: config.device, optimizer: config.optimizer, lr0: config.lr0,
          amp: !!config.amp, head: config.head === 'o2o' ? 'o2o' : config.weights ? 'o2m' : null,
          mosaic: config.augment.mosaic, mixup: config.augment.mixup, hsv: config.augment.hsv, fliplr: config.augment.fliplr,
          scale: config.augment.scale, translate: config.augment.translate, close_mosaic: config.augment.close_mosaic, seed: config.seed, name: config.name,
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
