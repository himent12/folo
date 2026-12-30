import { readFileSync, writeFileSync } from 'node:fs';
import { describe, expect, it, vi } from 'vitest';
import { ApiError } from '$lib/api/client';
import { MockApi } from '$lib/api/mock';
import type { CloudOffer, Model, ModelEval, Run, RunCloud, RunEstimate, RunStatus, TrainConfig } from '$lib/api/types';
import { referenceVram } from '$lib/reference';
import { advantage, versusYolo26n } from './benchmarks';
import { bestMark, bestWord } from './bestMark';
import { unitTop } from './charts/domain';
import { isChunkEvalError, isChunkFetchError } from './chunkError';
import { article, beforeTraining, cloudGpu, defaultMaxHours, inHandover, isAlive, limitText, menuOrder, panelPhaseLabel, phaseIndex, phaseLabel, phaseStates, phaseTitle, pickOffer, providerName, transferShare, transferText, validHours, type PhaseRun } from './cloud';
import { evalSource, fallbackNotice, imagesOf, matrixAt, matrixVsPr, runEvalSource, scoresTitle, type EvalSource } from './evaluated';
import { ago, atBestF1, axisMetric, bytes, clock, compact, conf, count, date, deviceName, duration, eta, exactTime, hoursText, lr, metric, ms, pct, pricePerHour, score, scoreDecimals, sentence, sizeParts, timeOfDay, usd, usdRange } from './format';
import { formatKeys } from './keys';
import { boxRevision } from './label';
import { origin, originTip } from './lineage';
import { fitFix, fitFixes, fitsGpu, isOom, largestFittingBatch, oomCalibration, oomDetail, oomFixes, retryPath, useLabel, vramForecaster, type VramOf } from './oom';
import { pretrainedOn, publishedSummary } from './published';
import { runDatasetLabel } from './runDataset';
import { groupKey, modelChoices, rankByContext, rankKey, scoreContext, scoreTag, type ScoreContext } from './scoreSummary';
import { basisLine, loadThroughput, measuredHere, measuredLatency, measuredRows, measuredTraining, timeRange } from './throughput';
import { cliServerUrl, quote, serverCommand, trainCommand, weightsRef } from './trainCli';

const GiB = 2 ** 30;

describe('core helpers: benchmarks, bestMark, keys, label, lineage, published, runDataset, chunkError', () => {
  it('computes benchmark advantages, bestMark ties, formatKeys, boxRevision, lineage, published, runDatasetLabel, and chunk errors', () => {
    expect(advantage(versusYolo26n.find((v) => v.metric === 'GPU forward, batch 1')!)).toBeCloseTo(4.95 / 2.99);
    const single = bestMark([0.599, 0.604, null]), tie = bestMark([0.6041, 0.6041, 0.5]), close = bestMark([0.60413, 0.60409]);
    expect([[...single.best], bestWord(single), [...tie.best].sort(), bestWord(tie), close.decimals, bestMark([0.6]).best.size]).toEqual([[1], 'best', [0, 1], 'joint best', 5, 0]);
    expect([formatKeys('G R'), formatKeys('Mod+Shift+K').length, boxRevision([]), boxRevision([{ class: 0, x1: 4, y1: 5, x2: 18, y2: 20 }])]).toEqual([['G', 'R'], 3, '0-811c9dc5', '1-961f3115']);

    const models = [{ id: 'm_coco_s', name: 'sample-small' }] as Model[];
    expect([origin(null, models).kind, origin('m_coco_s', models).label, origin('C:\\w\\last.folo', models).label, originTip(origin('m_coco_s', models)), originTip(origin(null))]).toEqual(['scratch', 'sample-small', 'last.folo', 'Model m_coco_s', undefined]);
    const about = 'folo-n trained from scratch on COCO train2017 at 640 px (EMA); examples/coco';
    expect([publishedSummary({ about, classes: Array.from({ length: 80 }, (_, i) => `c${i}`) }), pretrainedOn('other')]).toEqual(['Pretrained on COCO (80 classes) · good for fine-tuning', null]);

    const loaded = new Map([['ds_1', { name: 'shapes' }]]), run = (dataset_id: string, recorded?: string) => ({ config: { dataset_id }, dataset: recorded ? { name: recorded, classes: [] } : undefined }) as Pick<Run, 'config' | 'dataset'>;
    expect([runDatasetLabel(run('ds_1', 'old'), loaded, false), runDatasetLabel(run('ds_1', 'shapes'), undefined, true), runDatasetLabel(run('ds_2', 'fast'), loaded, false), runDatasetLabel(run('ds_2'), loaded, false)]).toEqual(['shapes', 'shapes', 'fast (removed)', 'removed dataset']);

    for (const err of [new TypeError('Failed to fetch dynamically imported module: x.js'), new Error('Unable to preload CSS for /a.css'), new DOMException('Aborted', 'AbortError')])
      expect([isChunkFetchError(err), isChunkEvalError(err)]).toEqual([true, false]);
    for (const err of [new SyntaxError('Unexpected token <'), new ReferenceError('x'), 'bad'])
      expect([isChunkFetchError(err), isChunkEvalError(err)]).toEqual([false, true]);
  });
});

describe('cloud, evaluated, scoreSummary, and format', () => {
  const offer = (id: string, gpu: string, vram: number, price: number | null, availability: CloudOffer['availability'] = 'high'): CloudOffer =>
    ({ id, gpu, gpu_count: 1, vram_bytes: vram * GiB, price_per_hour: price, region: null, detail: 'Secure Cloud', availability });
  const mkCloud = (phase: string, extra: Partial<RunCloud> = {}): RunCloud => ({
    connection_id: 'cc_1', provider: 'runpod', offer: offer('o', 'RTX 4090', 24, 0.69), instance_id: 'ci_1', phase, progress: null, max_hours: 12, deadline: null, cost_usd: null, synced: null, ...extra,
  });

  it('handles cloud phases, handover, transfer text, GPU naming, offers, and limits', () => {
    expect([phaseLabel('migrating'), phaseIndex('migrating'), beforeTraining('syncing'), inHandover({ status: 'queued', cloud: { phase: 'syncing' } as RunCloud }), inHandover({ status: 'stopped', cloud: { phase: 'booting' } as RunCloud })]).toEqual(['migrating', -1, true, true, false]);
    expect([
      phaseTitle(mkCloud('provisioning'), 'RunPod'), phaseTitle(mkCloud('booting', { instance_id: null }), 'Lab'),
      phaseTitle(mkCloud('syncing', { progress: { done_bytes: 1.2 * GiB, total_bytes: 4.8 * GiB } }), 'RunPod'),
      transferText({ done_bytes: 1.2 * GiB, total_bytes: 4.8 * GiB }), transferShare({ done_bytes: 1, total_bytes: 4 }), article('RTX 4090'), article('Tesla T4'),
    ]).toEqual(['Provisioning an RTX 4090 at RunPod', 'Connecting to Lab', 'Uploading data · 25%', '1.2 of 4.8 GiB', 0.25, 'an', 'a']);

    const run = (status: RunStatus, error_code?: string): PhaseRun => ({ status, error_code });
    const marks = (list: { phase: string; state: string }[]) => list.map((p) => `${p.state} ${p.phase}`);
    const ended = (phase: string) => mkCloud('released', { ended_in: phase as RunCloud['phase'] });
    expect(marks(phaseStates(ended('syncing'), run('failed'), true))).toEqual(['done provisioning', 'done booting', 'failed syncing', 'skipped training', 'skipped collecting', 'done releasing', 'done released']);
    expect(marks(phaseStates(ended('collecting'), run('failed', 'oom'), true)).filter((m) => !m.startsWith('done'))).toEqual(['failed training']);
    expect(marks(phaseStates(ended('collecting'), run('failed', 'cloud_sync_failed'), true)).filter((m) => !m.startsWith('done'))).toEqual(['failed collecting']);
    expect([panelPhaseLabel('booting', false), panelPhaseLabel('booting', true)]).toEqual(['Connecting', 'Booting']);

    const offers = [offer('a4000', 'RTX A4000', 16, 0.17), offer('3090', 'RTX 3090', 24, 0.22, 'low'), offer('a100', 'A100 PCIe', 80, 1.64, 'none'), offer('h100', 'H100 SXM', 80, 2.99)];
    expect([
      cloudGpu({ device: 'NVIDIA GeForce RTX 4080 SUPER (vulkan)', cloud: { offer: offer('o', 'NVIDIA GeForce RTX 4080 SUPER', 16, null) } as RunCloud }),
      providerName('remote', undefined), validHours(0.25), validHours(0), pickOffer(offers, 20 * GiB), pickOffer(offers, 40 * GiB),
      menuOrder([offer('a2000', 'RTX A2000', 6, 0.12, 'none'), ...offers]).map((o) => o.id), defaultMaxHours(3600), limitText(0.69, 12), isAlive('running'), isAlive('terminated'),
    ]).toEqual(['RTX 4080 SUPER', 'Remote FOLO server', true, false, '3090', 'h100', ['a4000', '3090', 'h100', 'a2000', 'a100'], 2, '$8.28 at 12 h', true, false]);
  });

  it('resolves evalSource, scoreContext ranking, and all formatters', () => {
    const base: ModelEval = { pr: [], confusion: [], per_class: [], images: 360 };
    const val: EvalSource = { datasetId: 'ds_f', datasetName: 'fasteners', split: 'val', fallback: null };
    const mini = runEvalSource({ id: 'ds_m', name: 'fasteners-mini', splits: { train: 24, val: 0, test: 0 } })!;
    expect([evalSource({ ...base, dataset_id: 'ds_f', dataset_name: 'fasteners', split: 'val' }), fallbackNotice(val), fallbackNotice(mini)?.text.startsWith('Evaluated on the training split'), imagesOf(val, 360), scoresTitle(mini), scoresTitle(val)]).toEqual([
      val, null, true, '360 validation images of fasteners', 'Training-split', 'Validation',
    ]);
    const mat = matrixAt({ ...base, confusion_conf: 0.25, confusion_iou: 0.45 });
    expect([mat, matrixVsPr(mat, 'at conf 0.31').includes('0.25')]).toEqual([{ conf: 0.25, iou: 0.45 }, true]);

    const ds = (id: string, v: number) => ({ id, name: id, splits: { train: 100, val: v, test: 0 } });
    const datasets = new Map([ds('ds_f', 360), ds('ds_m', 0)].map((d) => [d.id, d]));
    const runs = new Map([['r1', { config: { dataset_id: 'ds_f' } } as never], ['r2', { config: { dataset_id: 'ds_m' } } as never]]);
    const model = (id: string, run_id: string | null, map: number, extra: Partial<Model> = {}): Model => ({ id, name: id, arch: 'folo-n', imgsz: 640, classes: [], params: 0, flops_g: 0, bytes: 0, created: '2026-11-01T00:00:00Z', run_id, metrics: { map50: map, map50_95: map, precision: 0, recall: 0 }, source: run_id ? 'run' : 'file', ...extra });
    const ctx = (m: Model) => scoreContext(m, runs, datasets);
    const list = [model('imp', null, 0.7), model('a', 'r1', 0.6), model('b', 'r1', 0.65), model('m', 'r2', 0.74), model('pub', null, 0.3, { source: 'published' })];
    const ranked = rankByContext(list, ctx, (m) => m.metrics?.map50_95, (m) => m.created);
    expect([ranked.groups.map((g) => [g.key, g.items.map((m) => m.id)]), ranked.unranked.map((m) => m.id), scoreTag(ctx(list[1]!)), scoreTag(ctx(list[3]!) as ScoreContext) !== null, rankKey(ctx(list[1]!)), groupKey(ctx(list[4]!)), modelChoices(list.slice(0, 4), ctx).map((x) => x.short)]).toEqual([
      [['ds_f:val', ['b', 'a']], ['ds_m:train', ['m']]], ['imp', 'pub'], null, true, 'ds_f:val', '~published', ['b', 'a', 'm', 'imp'],
    ]);

    const now = Date.parse('2026-11-08T14:30:00Z'), localNow = new Date(2026, 10, 8, 9, 0).getTime();
    expect([
      metric(0.74123), metric(null), pct(0.7412), score(0.00042), score(0.000004), axisMetric(0.00042, unitTop(0.00042)), scoreDecimals(0.00042),
      compact(2_630_000), compact(-999_999), bytes(16 * GiB), bytes(5_400_000, 'metric'), sizeParts(38_797_312),
      duration(750), eta(3661), ms(3.14159), lr(0.009996), ago('2026-11-08T14:27:00Z', now), ago('2026-10-20T23:00:00Z', now),
      deviceName('NVIDIA GeForce RTX 4080 SUPER (vulkan)'), conf(0.312), atBestF1(0.312), pricePerHour(0.69), usd(0.004), usdRange(0.93, 0.12),
      hoursText(0.5), timeOfDay(new Date(2026, 10, 8, 14, 32).toISOString(), localNow), sentence('run `folo serve` first', true), count(2400, 'image'),
    ]).toEqual([
      '0.741', '—', '74.1%', '0.00042', '<0.00001', '0.00042', 5,
      '2.63M', '-1M', '16.0 GiB', '5.4 MB', ['37.0', 'MiB'],
      '12m 30s', '1h 02m', '3.14 ms', '1.00 × 10⁻²', '3m ago', date('2026-10-20T23:00:00Z'),
      'RTX 4080 SUPER', '0.31', 'at conf 0.31 (best F1)', '$0.69/h', '<$0.01', '$0.12–$0.93',
      '0.5 h', '14:32', 'Run folo serve first.', '2,400 images',
    ]);
  });

  it('writes dates exactly as toLocaleString does, in the current time zone, with formatters it keeps', () => {
    const at = { hour: '2-digit', minute: '2-digit', hour12: false } as const, day = { month: 'short', day: 'numeric' } as const, sec = { second: '2-digit' } as const;
    const isos = Array.from({ length: 200 }, (_, i) => new Date(Date.UTC(2026, 0, 1) + i * (43 * 3_600_000 + 60_001)).toISOString()), home = new Intl.DateTimeFormat().resolvedOptions().timeZone, savedTz = process.env.TZ;
    // Lagos and Casablanca share their January and July offsets, but not the one during Ramadan. Los Angeles and Vancouver part in newer zone data.
    const ramadan = '2026-03-01T23:30:05Z';
    const same = () => {
      for (const iso of [...isos, ramadan, '2026-12-01T12:00:05Z', new Date(2026, 6, 4, 0, 0, 0).toISOString()]) {
        const d = new Date(iso);
        expect([clock(iso), date(iso), exactTime(iso), timeOfDay(iso, d.getTime())]).toEqual([
          d.toLocaleTimeString('en-US', { ...at, ...sec }), d.toLocaleString('en-US', { ...day, ...at }),
          d.toLocaleString('en-US', { year: 'numeric', ...day, ...at, ...sec }), d.toLocaleTimeString('en-US', at),
        ]);
      }
    };
    try {
      const seen = ['Asia/Tokyo', 'America/New_York', 'Europe/London'].map((tz) => { process.env.TZ = tz; same(); return clock('2026-07-01T12:00:05Z'); });
      expect(seen).toEqual(['21:00:05', '08:00:05', '13:00:05']);
      const near = ['Africa/Lagos', 'Africa/Casablanca', 'America/Los_Angeles', 'America/Vancouver'].map((tz) => { process.env.TZ = tz; same(); return clock('2026-03-01T12:30:05Z'); });
      expect(near).toEqual(['13:30:05', '12:30:05', '04:30:05', '04:30:05']);
    } finally {
      process.env.TZ = savedTz ?? home; // Deleting it alone leaves Node in the last zone set.
      if (savedTz === undefined) delete process.env.TZ;
    }
    expect([null, undefined, '', 'not a date'].map((x) => [clock(x), date(x), exactTime(x)])).toEqual(Array(4).fill(['—', '—', undefined]));
    const built = vi.spyOn(Intl, 'DateTimeFormat'), before = isos.map(clock);
    built.mockClear(); expect([isos.map(clock), built.mock.calls.length]).toEqual([before, 0]); built.mockRestore();
  });
});

describe('oom, throughput & trainCli', () => {
  const baseCfg: TrainConfig = { name: 'fasteners-s', dataset_id: 'ds_fasteners', arch: 'folo-s', epochs: 100, batch: 16, imgsz: 640, device: 'auto', optimizer: 'auto', lr0: 0.01, weights: null, augment: { mosaic: 1, mixup: 0, hsv: [0.015, 0.7, 0.4], fliplr: 0.5, scale: 0.5, translate: 0.1, close_mosaic: 10 }, seed: 0 };
  const model = (extra: Partial<Model> = {}) => ({ id: 'm_d849e303', name: 'fasteners-n-best', arch: 'folo-n', ...extra }) as Model;
  const ft = (extra: Partial<TrainConfig> = {}): TrainConfig => ({ ...baseCfg, name: 'fasteners-n-2', arch: 'folo-n', epochs: 15, weights: 'm_d849e303', ...extra });
  const split = (line: string): string[] => { const out: string[] = [], re = /['‘’‚‛]((?:[^'‘’‚‛]|['‘’‚‛]{2})*)['‘’‚‛]|(\S+)/g; for (let m = re.exec(line); m; m = re.exec(line)) out.push(m[1] !== undefined ? m[1].replace(/(['‘’‚‛])['‘’‚‛]/g, '$1') : m[2]!); return out; };

  it('recognises OOM, fits VRAM fixes, resolves throughput tables, builds trainCommand, and keeps Rust CLI fixture in sync', async () => {
    const cfg = (c: Partial<TrainConfig>) => ({ batch: 16, imgsz: 640, arch: 'folo-s' as const, device: 'auto' as const, ...c });
    const full = (c: Partial<TrainConfig> = {}): TrainConfig => ({ ...baseCfg, name: 'r', dataset_id: 'ds', arch: 'folo-m', batch: 32, imgsz: 960, ...c });
    const reference: VramOf = async (c) => ({ bytes: referenceVram(c.arch, c.imgsz, c.batch, c.amp ?? false), measured: false });
    for (const yes of ['the GPU ran out of memory (wgpu backend: Out of Memory)', new ApiError(507, 'gpu_out_of_memory', 'oom')]) expect(isOom(yes)).toBe(true);
    expect([isOom(null, 'gpu_out_of_memory'), isOom('dataset folder is gone'), isOom(new ApiError(400, 'invalid_config', 'out of memory')), oomDetail('the GPU ran out of memory (wgpu backend: Out of Memory)')]).toEqual([true, false, false, 'wgpu backend: Out of Memory']);
    expect([oomFixes(cfg({ batch: 32, imgsz: 960, arch: 'folo-m' })).map((f) => f.label), oomFixes(cfg({ batch: 1, imgsz: 320, arch: 'folo-n' })).map((f) => f.kind), retryPath('run_a', oomFixes(cfg({ batch: 64 }))[0])]).toEqual([['Review with batch 16', 'Review at 640 px', 'Review with folo-s'], ['cpu'], '/runs/new?from=run_a&batch=32']);
    const fixes = await fitFixes(full(), 16 * GiB, reference), low = full({ arch: 'folo-n', batch: 32, imgsz: 640 }), k = oomCalibration(low, 16 * GiB);
    expect([fixes.map((f) => f.label), fixes.every((f) => f.fits && fitsGpu(f.vram!, 16 * GiB)), k > 1, (await fitFixes(low, 16 * GiB, async (c) => ({ bytes: c.batch * 0.5 * GiB, measured: true }), k))[0]?.query.batch]).toEqual([['Review with batch 8', 'Review at 640 px, batch 19', 'Review with folo-s, batch 16'], true, true, '28']);
    expect((await fitFixes(full(), 16 * GiB, async () => ({ bytes: 99 * GiB, measured: false })))[0]).toMatchObject({ kind: 'cpu', fits: true });
    let out = 0, peak = 0; const calls: number[] = [];
    await fitFixes(full({ batch: 32 }), 16 * GiB, async (c) => { peak = Math.max(peak, ++out); await new Promise((r) => setTimeout(r, 1)); out--; return { bytes: referenceVram(c.arch, c.imgsz, c.batch, false), measured: false }; });
    expect([peak <= 3, await largestFittingBatch(31, async (b) => (calls.push(b), b * GiB), (v) => v <= 14 * GiB), calls.length <= 5, useLabel((await fitFix(full({ batch: 16 }), 16 * GiB, reference))!)]).toEqual([true, { batch: 14, bytes: 14 * GiB, fits: true }, true, 'Use batch 8']);
    const api = { estimateRun: async () => ({ est_peak_vram_bytes: 5 * GiB, vram_source: 'measured' }) } as unknown as Parameters<typeof vramForecaster>[0];
    expect([await vramForecaster(api, { features: ['run_estimate'] } as never)(full()), await vramForecaster(api, { features: ['run_estimate'] } as never)(full({ device: 'cpu' }))]).toEqual([{ bytes: 5 * GiB, measured: true }, null]);

    expect([timeRange(18.4 * 60, 23.2 * 60), timeRange(50 * 60, 4300), timeRange(10, 50), await loadThroughput(new MockApi('no-throughput', 0))]).toEqual(['18–24 min', '50 min – 1.2 h', 'under 1 min', null]);
    const t = (await loadThroughput(new MockApi('normal', 0)))!, m = measuredRows(t);
    const est = (o: Partial<RunEstimate['basis']>, e: Partial<RunEstimate> = {}) => ({ device: 'gpu:0', device_name: 'RTX 4080 SUPER', confidence: 'high', basis: { source: 'measured', arch: 'folo-n', imgsz: 640, batch: 16, amp: false, measured_on: 'RTX 4080 SUPER', samples: 99, updated: null, exact: true, note: '', ...o }, ...e }) as RunEstimate;
    expect([measuredHere(t, m.inference.find((r) => r.measured_on !== t.device_name)!), measuredLatency(t, 'folo-n')?.latency_ms, measuredTraining(t, 'folo-n')?.imgs_per_s, basisLine(est({})), basisLine(est({ exact: false, arch: 'folo-s' }, { confidence: 'low' })), basisLine(est({ source: 'reference' }))]).toEqual([false, 5.9, 212.4, 'Measured on this GPU · 99 samples', 'Wide range: scaled from folo-s at 640 px', 'Reference benchmarks · not run here yet']);

    const ph = trainCommand(ft(), 'D:/fasteners', model()), apos = trainCommand(ft({ name: "Bob's fasteners" }), "D:/O'Brien/data", model({ path: "D:/models/O'Brien's best.folo" }));
    const dash = trainCommand({ ...baseCfg, name: '--amp' }, 'D:/fasteners'), cl = trainCommand({ ...baseCfg, device: 'gpu:0', compute: { connection_id: 'cc_4d2a', offer_id: 'RTX 4090@secure', max_hours: 8, disk_gb: 60 } }, 'D:/fasteners', undefined, { autoBatch: true, maxPreemptRetries: 5 });
    expect([ph.placeholder, weightsRef('m_x', undefined), split(apos.line).slice(1), quote('D:/my data'), quote('a;b'), serverCommand({ cli: 'folo train' }), serverCommand(null), dash.argv.includes('--name=--amp'), trainCommand(baseCfg, 'D:/fasteners', undefined, { autoBatch: true }).argv.slice(-2), cl.argv.includes('--device'), cl.argv.includes('--set'), split(cl.line).slice(1), trainCommand({ ...ft({ weights: 'm_saved' }), compute: { connection_id: 'cc_1', offer_id: 'gpu:0' } }, 'D:/f', model({ id: 'm_saved', path: 'D:/s.folo' }), { serverUrl: 'http://gpu:7878' }).line.includes('--server http://gpu:7878'), cliServerUrl('https://büro.example/équipe/', 'mock', 'http://localhost:3000'), cliServerUrl('', 'live', 'https://studio.example.com/')]).toEqual(['fasteners-n-best.folo', { kind: 'placeholder', value: '<path to m_x.folo>', file: 'm_x.folo' }, apos.argv, "'D:/my data'", "'a;b'", 'folo train', null, true, ['--set', 'auto_batch=true'], false, false, cl.argv, true, 'https://xn--bro-hoa.example/%C3%A9quipe', 'https://studio.example.com']);

    const FIXTURE = new URL('./trainCli.fixtures.json', import.meta.url), withPath = model({ path: 'D:/folo/data/models/fasteners-n-best.folo' });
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
      { name: 'fine-tune from published weights', config: ft({ weights: 'folo-n' }), data: 'D:/folo-dogfood3/fasteners', model: model({ id: 'folo-n', name: 'folo-n', source: 'published' }) },
    ];
    const fixture = cases.map(({ name, config, data, model: mod }) => {
      const c = trainCommand(config, data, mod);
      expect([c.placeholder, split(c.line).slice(1)]).toEqual([null, c.argv]);
      return {
        name, command: c.line, argv: c.argv,
        expect: {
          data, model: config.weights ? null : config.arch, weights: config.weights ? (weightsRef(config.weights, mod).value ?? null) : null,
          epochs: config.epochs, batch: config.batch, imgsz: config.imgsz, device: config.device, optimizer: config.optimizer, lr0: config.lr0,
          amp: !!config.amp, head: config.head === 'o2o' ? 'o2o' : config.weights ? 'o2m' : null,
          mosaic: config.augment.mosaic, mixup: config.augment.mixup, hsv: config.augment.hsv, fliplr: config.augment.fliplr,
          scale: config.augment.scale, translate: config.augment.translate, close_mosaic: config.augment.close_mosaic, seed: config.seed, name: config.name,
        },
      };
    });
    const text = `${JSON.stringify(fixture, null, 2)}\n`; let committed = '';
    try { committed = readFileSync(FIXTURE, 'utf8'); } catch {}
    if (committed !== text) writeFileSync(FIXTURE, text);
    expect(committed, 'trainCli.fixtures.json was out of date and has been rewritten: commit it').toBe(text);
  });
});
