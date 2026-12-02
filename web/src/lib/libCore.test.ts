// Core pure-logic unit tests: benchmarks, bestMark, chunkError, cloud, evaluated, format, keys, label, lineage, published, runDataset, scoreSummary.
import { describe, expect, it } from 'vitest';
import type { CloudOffer, Model, ModelEval, Run, RunCloud, RunStatus } from '$lib/api/types';
import { advantage, versusYolo26n } from './benchmarks';
import { bestMark, bestWord } from './bestMark';
import { unitTop } from './charts/domain';
import { isChunkEvalError, isChunkFetchError } from './chunkError';
import {
  article, beforeTraining, cloudGpu, defaultMaxHours, inHandover, isAlive, limitText, menuOrder,
  panelPhaseLabel, phaseIndex, phaseLabel, phaseStates, phaseTitle, pickOffer, providerName,
  transferShare, transferText, validHours, type PhaseRun,
} from './cloud';
import { evalSource, fallbackNotice, imagesOf, matrixAt, matrixVsPr, runEvalSource, scoresTitle, type EvalSource } from './evaluated';
import {
  ago, atBestF1, axisMetric, bytes, compact, conf, count, date, deviceName, duration, eta, hoursText,
  lr, metric, ms, pct, pricePerHour, score, scoreDecimals, sentence, sizeParts, timeOfDay, usd, usdRange,
} from './format';
import { formatKeys } from './keys';
import { boxRevision } from './label';
import { origin, originTip } from './lineage';
import { pretrainedOn, publishedSummary } from './published';
import { runDatasetLabel } from './runDataset';
import { groupKey, modelChoices, rankByContext, rankKey, scoreContext, scoreTag, type ScoreContext } from './scoreSummary';

const GiB = 2 ** 30;

describe('benchmarks, bestMark, keys, label, lineage, published, runDataset', () => {
  it('computes benchmark advantages, bestMark ties/decimals, keys, and boxRevision', () => {
    expect(advantage(versusYolo26n.find((v) => v.metric === 'GPU forward, batch 1')!)).toBeCloseTo(4.95 / 2.99);
    expect(advantage(versusYolo26n.find((v) => v.metric === 'GPU end-to-end throughput, batch 16')!)).toBeCloseTo(722 / 615);

    const single = bestMark([0.599, 0.604, null]);
    expect([[...single.best], single.joint, bestWord(single), single.decimals]).toEqual([[1], false, 'best', 3]);
    expect([...bestMark([0, 0, null]).best]).toEqual([]);
    const tie = bestMark([0.6041, 0.6041, 0.5]);
    expect([[...tie.best].sort(), tie.joint, bestWord(tie)]).toEqual([[0, 1], true, 'joint best']);
    const close = bestMark([0.60413, 0.60409]);
    expect([[...close.best], close.decimals]).toEqual([[0], 5]);
    expect((0.60413).toFixed(close.decimals)).not.toBe((0.60409).toFixed(close.decimals));
    expect([bestMark([0.6]).best.size, bestMark([0.6, null, undefined]).best.size]).toEqual([0, 0]);

    expect([formatKeys('G R'), formatKeys('+ -'), formatKeys('Mod+K').at(-1), formatKeys('Mod+Shift+K').length]).toEqual([
      ['G', 'R'], ['+', '-'], 'K', 3,
    ]);

    expect(boxRevision([])).toBe('0-811c9dc5');
    expect(boxRevision([{ class: 0, x1: 4, y1: 5, x2: 18, y2: 20 }])).toBe('1-961f3115');
    const two = [{ class: 0, x1: 4, y1: 5, x2: 18, y2: 20 }, { class: 1, x1: 0.5, y1: 1.25, x2: 9.75, y2: 30 }];
    const revs = [two, [two[1]!, two[0]!], [{ ...two[0]!, class: 1 }, two[1]!], [two[0]!, { ...two[1]!, x2: 9.5 }]].map(boxRevision);
    expect(new Set(revs).size).toBe(4);
    expect(revs[0]).toMatch(/^2-[0-9a-f]{8}$/);
  });

  it('resolves lineage origin/tips, published summaries, and runDatasetLabel', () => {
    const models = [{ id: 'm_coco_s', name: 'folo-s-coco80' }, { id: 'm_7d1e', name: 'fasteners-s-best' }] as Model[];
    expect(origin(null, models)).toEqual({ kind: 'scratch', label: 'scratch' });
    expect(origin('  ', models).kind).toBe('scratch');
    expect(origin('m_coco_s', models)).toEqual({ kind: 'model', id: 'm_coco_s', label: 'folo-s-coco80' });
    expect(origin('m_7d1e', new Map(models.map((m) => [m.id, m]))).label).toBe('fasteners-s-best');
    expect(origin('/data/weights/folo-l-coco.folo', models)).toEqual({ kind: 'file', path: '/data/weights/folo-l-coco.folo', label: 'folo-l-coco.folo' });
    expect([origin('C:\\w\\last.folo', models).label, origin('m_shapes_n').kind]).toEqual(['last.folo', 'model']);
    expect(origin('m_gone', [])).toEqual({ kind: 'model', id: 'm_gone', label: 'm_gone' });
    expect([originTip(origin('m_coco_s', models)), originTip(origin('m_gone', [])), originTip(origin('/w/last.folo')), originTip(origin(null))]).toEqual([
      'Model m_coco_s', undefined, '/w/last.folo', undefined,
    ]);

    const about = 'folo-n trained from scratch on COCO train2017 at 640 px (EMA weights, f32, unfused: fine-tune or predict); examples/coco';
    expect(publishedSummary({ about, classes: Array.from({ length: 80 }, (_, i) => `c${i}`) })).toBe('Pretrained on COCO (80 classes) · good for fine-tuning');
    expect(pretrainedOn('weights from somewhere')).toBeNull();
    expect(publishedSummary({ about: undefined, classes: ['a'] })).toBe('Pretrained (1 class) · good for fine-tuning');

    const loaded = new Map([['ds_cbb5', { name: 'shapes-small' }]]);
    const run = (dataset_id: string, recorded?: string) => ({ config: { dataset_id }, dataset: recorded ? { name: recorded, classes: [] } : undefined }) as Pick<Run, 'config' | 'dataset'>;
    expect([
      runDatasetLabel(run('ds_cbb5', 'old-name'), loaded, false),
      runDatasetLabel(run('ds_cbb5', 'shapes-small'), undefined, false),
      runDatasetLabel(run('ds_cbb5', 'shapes-small'), undefined, true),
      runDatasetLabel(run('ds_cbb5'), undefined, true),
      runDatasetLabel(run('ds_977d', 'fasteners'), loaded, false),
      runDatasetLabel(run('ds_977d'), loaded, false),
    ]).toEqual(['shapes-small', undefined, 'shapes-small', null, 'fasteners (removed)', 'removed dataset']);
  });
});

describe('chunkError', () => {
  it('classifies retryable fetch errors vs non-retryable evaluation errors', () => {
    const fetchErrs: unknown[] = [
      new TypeError('Failed to fetch dynamically imported module: https://studio/assets/mock.js'),
      new TypeError('error loading dynamically imported module: https://studio/assets/Runs.js'),
      new TypeError('Importing a module script failed.'),
      new TypeError('Load failed'),
      new TypeError('NetworkError when attempting to fetch resource.'),
      new Error('Unable to preload CSS for /assets/Overview-abc.css'),
      Object.assign(new Error('Loading chunk 42 failed'), { name: 'ChunkLoadError' }),
      new Error('wrapper', { cause: new TypeError('Failed to fetch dynamically imported module') }),
      new DOMException('Aborted', 'AbortError'),
    ];
    for (const err of fetchErrs) expect([isChunkFetchError(err), isChunkEvalError(err)]).toEqual([true, false]);

    const evalErrs: unknown[] = [
      new SyntaxError('Unexpected token <'),
      new ReferenceError('foo is not defined'),
      new TypeError("Cannot read properties of undefined (reading 'x')"),
      new Error('mock init exploded'),
      'bad module',
    ];
    for (const err of evalErrs) expect([isChunkFetchError(err), isChunkEvalError(err)]).toEqual([false, true]);
  });
});

describe('cloud', () => {
  const offer = (id: string, gpu: string, vram: number, price: number | null, availability: CloudOffer['availability'] = 'high'): CloudOffer =>
    ({ id, gpu, gpu_count: 1, vram_bytes: vram * GiB, price_per_hour: price, region: null, detail: 'Secure Cloud', availability });
  const mkCloud = (phase: string, extra: Partial<RunCloud> = {}): RunCloud => ({
    connection_id: 'cc_1', provider: 'runpod', offer: offer('o', 'RTX 4090', 24, 0.69), instance_id: 'ci_1',
    phase, progress: null, max_hours: 12, deadline: null, cost_usd: null, synced: null, ...extra,
  });

  it('handles phases, handover, titles, transfers, articles, and panel states', () => {
    expect([phaseLabel('migrating'), phaseIndex('migrating'), beforeTraining('syncing'), beforeTraining('training'), beforeTraining('migrating')]).toEqual(['migrating', -1, true, false, false]);
    const rCloud = (status: RunStatus, phase: string | null) => ({ status, cloud: phase === null ? undefined : ({ phase } as RunCloud) });
    expect([
      inHandover(rCloud('queued', 'provisioning')), inHandover(rCloud('queued', 'syncing')),
      inHandover(rCloud('queued', 'training')), inHandover(rCloud('queued', 'migrating')),
      inHandover(rCloud('queued', null)), inHandover(rCloud('stopped', 'booting')),
    ]).toEqual([true, true, false, false, false, false]);
    expect([
      phaseTitle(mkCloud('provisioning'), 'RunPod'), phaseTitle(mkCloud('booting', { instance_id: null }), 'Lab server'),
      phaseTitle(mkCloud('syncing', { progress: { done_bytes: 1.2 * GiB, total_bytes: 4.8 * GiB } }), 'RunPod'),
      phaseTitle(mkCloud('syncing', { progress: { done_bytes: 5, total_bytes: 0 } }), 'RunPod'),
    ]).toEqual(['Provisioning an RTX 4090 at RunPod', 'Connecting to Lab server', 'Uploading data · 25%', 'Uploading data']);
    expect([
      transferText({ done_bytes: 1.2 * GiB, total_bytes: 4.8 * GiB }), transferText({ done_bytes: 300 * 2 ** 20, total_bytes: 4.8 * GiB }),
      transferText({ done_bytes: 300 * 2 ** 20, total_bytes: 0 }), transferShare({ done_bytes: 1, total_bytes: 4 }),
      transferShare({ done_bytes: 1, total_bytes: 0 }), transferShare(null),
    ]).toEqual(['1.2 of 4.8 GiB', '300.0 MiB of 4.8 GiB', '300.0 MiB', 0.25, null, null]);
    expect(['RTX 4090', 'A100 PCIe', 'H100 SXM', 'L40S', 'GeForce GTX', 'Tesla T4'].map(article)).toEqual(['an', 'an', 'an', 'an', 'a', 'a']);

    const run = (status: RunStatus, error_code?: string): PhaseRun => ({ status, error_code });
    const marks = (list: { phase: string; state: string }[]) => list.map((p) => `${p.state} ${p.phase}`);
    const ended = (phase: string) => mkCloud('released', { ended_in: phase as RunCloud['phase'] });
    expect(marks(phaseStates(mkCloud('syncing'), run('queued'), true))).toEqual([
      'done provisioning', 'done booting', 'now syncing', 'next training', 'next collecting', 'next releasing', 'next released',
    ]);
    expect(marks(phaseStates(ended('syncing'), run('failed'), true))).toEqual([
      'done provisioning', 'done booting', 'failed syncing', 'skipped training', 'skipped collecting', 'done releasing', 'done released',
    ]);
    expect(marks(phaseStates(ended('provisioning'), run('failed'), true)).slice(0, 2)).toEqual(['failed provisioning', 'skipped booting']);
    const nonDone = (phase: string, r: PhaseRun) => marks(phaseStates(ended(phase), r, true)).filter((m) => !m.startsWith('done'));
    expect(nonDone('training', run('failed'))).toEqual(['failed training', 'skipped collecting']);
    expect(nonDone('collecting', run('failed', 'oom'))).toEqual(['failed training']);
    expect(nonDone('collecting', run('failed', 'cloud_sync_failed'))).toEqual(['failed collecting']);
    expect(nonDone('collecting', run('failed', 'cloud_instance_lost'))).toEqual(['failed collecting']);
    expect(nonDone('booting', run('stopped'))).toEqual(['skipped booting', 'skipped syncing', 'skipped training', 'skipped collecting']);
    expect(nonDone('training', run('stopped'))).toEqual(['skipped collecting']);
    expect(phaseStates(ended('collecting'), run('completed'), true).every((p) => p.state === 'done')).toBe(true);
    expect(phaseStates(mkCloud('released'), run('failed'), true).every((p) => p.state === 'done')).toBe(true);
    const remote = mkCloud('released', { provider: 'remote', instance_id: null, ended_in: 'booting' });
    expect(marks(phaseStates(remote, run('failed'), false))).toEqual(['failed booting', 'skipped syncing', 'skipped training', 'skipped collecting', 'done released']);
    expect(['booting', 'released', 'syncing'].map((p) => panelPhaseLabel(p as never, false))).toEqual(['Connecting', 'Done', 'Uploading data']);
    expect(panelPhaseLabel('booting', true)).toBe('Booting');
    expect(marks(phaseStates(ended('collecting'), run('completed'), true, true)).slice(-2)).toEqual(['now releasing', 'next released']);
  });

  it('names GPUs/providers, validates hours, picks/orders offers, and checks limits and liveness', () => {
    const offers = [
      offer('a4000', 'RTX A4000', 16, 0.17), offer('3090', 'RTX 3090', 24, 0.22, 'low'),
      offer('4090', 'RTX 4090', 24, 0.69), offer('a100', 'A100 PCIe', 80, 1.64, 'none'), offer('h100', 'H100 SXM', 80, 2.99),
    ];
    const c = { offer: offer('o', 'NVIDIA GeForce RTX 4080 SUPER', 16, null) } as RunCloud;
    expect([
      cloudGpu({ device: 'NVIDIA GeForce RTX 4080 SUPER at Remote FOLO server', cloud: c }),
      cloudGpu({ device: '', cloud: c }), cloudGpu({ device: 'NVIDIA GeForce RTX 4080 SUPER (vulkan)', cloud: c }),
    ]).toEqual(['RTX 4080 SUPER', 'RTX 4080 SUPER', 'RTX 4080 SUPER']);
    expect([
      providerName('remote', undefined), providerName('runpod', undefined), providerName('lab', undefined),
      providerName('remote', [{ id: 'remote', name: 'Your server' } as never]),
    ]).toEqual(['Remote FOLO server', 'RunPod', 'lab', 'Your server']);
    expect([null, 0, -3, 0.01, 0.25, 72, 720, 1000].map(validHours)).toEqual([false, false, false, false, true, true, true, false]);
    expect([
      pickOffer(offers, null), pickOffer(offers, 6 * GiB), pickOffer(offers, 20 * GiB),
      pickOffer(offers, 40 * GiB), pickOffer(offers.slice(0, 3), 100 * GiB),
      pickOffer([offers[3]!], null), pickOffer([offers[2]!, offer('own', 'RTX 3090', 24, null)], 8 * GiB),
    ]).toEqual(['a4000', 'a4000', '3090', 'h100', '3090', null, 'own']);
    const catalogue = [offer('a2000', 'RTX A2000', 6, 0.12, 'none'), ...offers];
    expect(menuOrder(catalogue).map((o) => o.id)).toEqual(['a4000', '3090', '4090', 'h100', 'a2000', 'a100']);
    expect([menuOrder(offers.slice(0, 3)), menuOrder([])]).toEqual([offers.slice(0, 3), []]);
    expect([defaultMaxHours(null), defaultMaxHours(10 * 60), defaultMaxHours(3600), defaultMaxHours(5 * 3600), defaultMaxHours(1000 * 3600)]).toEqual([12, 1, 2, 8, 720]);
    expect([limitText(0.69, 12), limitText(null, 12)]).toEqual(['$8.28 at 12 h', '12 h']);
    expect(['launching', 'starting', 'running', 'terminating'].every((s) => isAlive(s as never))).toBe(true);
    expect(isAlive('terminated') || isAlive('lost')).toBe(false);
  });
});

describe('evaluated & scoreSummary', () => {
  it('reads evaluation provenance, fallback notices, imagesOf, matrix thresholds, and scoresTitle', () => {
    const base: ModelEval = { pr: [], confusion: [], per_class: [], images: 360 };
    const val: EvalSource = { datasetId: 'ds_fasteners', datasetName: 'fasteners', split: 'val', fallback: null };
    const fellBack: EvalSource = {
      datasetId: 'ds_fasteners_mini', datasetName: 'fasteners-mini', split: 'train',
      fallback: { requested: 'val', reason: 'empty_split', message: "dataset 'fasteners-mini' has no val images, so this is its train split (24 images): training-set numbers, not held-out ones" },
    };
    const unknown: EvalSource = { datasetId: null, datasetName: null, split: null, fallback: null };

    expect(evalSource(base)).toEqual(unknown);
    expect(evalSource({ ...base, dataset_id: 'ds_fasteners', dataset_name: 'fasteners', split: 'val', split_fallback: null })).toEqual(val);
    expect(evalSource({ ...base, split_fallback: fellBack.fallback }).split).toBe('train');
    for (const s of [fellBack, { ...fellBack, datasetName: null }, { ...fellBack, fallback: { requested: 'val', reason: 'unreadable', message: 'val labels could not be read' } }, { ...val, split: 'train' }] as EvalSource[])
      expect(fallbackNotice(s)?.text).toMatch(/^Evaluated on the training split: /);
    expect(fallbackNotice(fellBack)!.why).toMatch(/^fasteners-mini has no validation images/);
    expect(fallbackNotice({ ...fellBack, datasetName: null })!.why).toMatch(/^This dataset has no validation images/);
    expect([fallbackNotice(val), fallbackNotice(unknown)]).toEqual([null, null]);
    expect([imagesOf(val, 360), imagesOf(fellBack, 24), imagesOf(unknown, 1500), imagesOf({ ...val, split: null }, 1)]).toEqual([
      '360 validation images of fasteners', '24 training images of fasteners-mini', '1,500 images', '1 image of fasteners',
    ]);
    const m = matrixAt({ ...base, confusion_conf: 0.25, confusion_iou: 0.45 });
    expect([m, matrixAt(base), matrixAt({ ...base, confusion_conf: 0.25, confusion_iou: null })]).toEqual([{ conf: 0.25, iou: 0.45 }, null, null]);
    expect(matrixVsPr(m, 'at conf 0.31 (best F1)')).toContain('confidence is above 0.25');
    expect(matrixVsPr(null, 'at conf 0.31 (best F1)')).not.toMatch(/0\.25|0\.45/);
    const mini = runEvalSource({ id: 'ds_m', name: 'fasteners-mini', splits: { train: 24, val: 0, test: 0 } });
    const full = runEvalSource({ id: 'ds_f', name: 'fasteners', splits: { train: 1920, val: 360, test: 120 } });
    expect(mini).toMatchObject({ split: 'train', fallback: { requested: 'val', reason: 'empty_split' } });
    expect([
      scoresTitle(mini), scoresTitle(full), fallbackNotice(full!),
      scoresTitle(runEvalSource(undefined)), scoresTitle(null), scoresTitle(unknown),
      scoresTitle({ datasetId: 'ds_t', datasetName: 'test-only', split: 'test', fallback: null }),
    ]).toEqual(['Training-split', 'Validation', null, 'Evaluation', 'Evaluation', 'Evaluation', 'Test-split']);
  });

  it('resolves scoreContext, tags, keys, ranking within dataset+split, ties, and modelChoices', () => {
    const ds = (id: string, val: number) => ({ id, name: id.replace('ds_', '').replace('_', '-'), splits: { train: 100, val, test: 0 } });
    const datasets = new Map([ds('ds_fasteners', 360), ds('ds_fasteners_mini', 0), ds('ds_shapes', 200)].map((d) => [d.id, d]));
    const runs = new Map([['r_fast', 'ds_fasteners'], ['r_fast2', 'ds_fasteners'], ['r_mini', 'ds_fasteners_mini'], ['r_shapes', 'ds_shapes'], ['r_gone', 'ds_deleted']].map(([id, dataset_id]) => [id!, { config: { dataset_id } } as never]));
    runs.set('r_removed', { config: { dataset_id: 'ds_removed' }, dataset: { name: 'bolts', classes: [] } } as never);
    const model = (id: string, run_id: string | null, map: number | null, extra: Partial<Model> = {}): Model => ({
      id, name: id, arch: 'folo-n', imgsz: 640, classes: [], params: 0, flops_g: 0, bytes: 0,
      created: `2026-11-0${id.length % 9}T00:00:00Z`, run_id,
      metrics: map === null ? null : { map50: map, map50_95: map, precision: 0, recall: 0 },
      source: run_id ? 'run' : 'file', ...extra,
    });
    const ctx = (m: Model) => scoreContext(m, runs, datasets);
    const val = ctx(model('a', 'r_fast', 0.6)), train = ctx(model('b', 'r_mini', 0.7));
    const imported = ctx(model('c', null, 0.7)), published = ctx(model('d', null, 0.3, { source: 'published' }));

    expect(val).toEqual({ kind: 'run', datasetId: 'ds_fasteners', datasetName: 'fasteners', split: 'val' });
    expect(train).toEqual({ kind: 'run', datasetId: 'ds_fasteners_mini', datasetName: 'fasteners-mini', split: 'train' });
    expect([imported.split, imported.kind, published.kind]).toEqual([null, 'imported', 'published']);
    expect(ctx(model('e', 'r_gone', 0.5))).toEqual({ kind: 'run', datasetId: 'ds_deleted', datasetName: null, split: null });
    expect(ctx(model('f', 'r_unknown', 0.5))).toEqual({ kind: 'run', datasetId: null, datasetName: null, split: null });
    expect(ctx(model('g', 'r_removed', 0.5))).toEqual({ kind: 'run', datasetId: 'ds_removed', datasetName: 'bolts', split: null });

    expect(scoreTag(val)).toBeNull();
    for (const c of [train, imported, published, { kind: 'run', datasetId: 'ds_x', datasetName: 'x', split: null } as ScoreContext]) expect(scoreTag(c)).not.toBeNull();
    expect([rankKey(val), rankKey(train)]).toEqual(['ds_fasteners:val', 'ds_fasteners_mini:train']);
    expect([imported, published, ctx(model('e', 'r_gone', 0.5))].map(rankKey)).toEqual([null, null, null]);
    expect([groupKey(imported), groupKey(published)]).toEqual(['~imported', '~published']);

    const list = [
      model('mini-n', null, 0.701), model('fast-a', 'r_fast', 0.6), model('mini-run', 'r_mini', 0.74),
      model('shapes-s', 'r_shapes', 0.854), model('fast-b', 'r_fast2', 0.604), model('coco', null, 0.314, { source: 'published' }),
    ];
    const r = rankByContext(list, ctx, (m) => m.metrics?.map50_95, (m) => m.created);
    expect(r.groups.map((g) => [g.key, g.items.map((m) => m.id)])).toEqual([
      ['ds_fasteners:val', ['fast-b', 'fast-a']], ['ds_fasteners_mini:train', ['mini-run']], ['ds_shapes:val', ['shapes-s']],
    ]);
    expect(r.unranked.map((m) => m.id)).toEqual(['mini-n', 'coco']);
    const tie = rankByContext([model('fast-zz', 'r_fast', 0.6), model('fast-a', 'r_fast', 0.6)], ctx, (m) => m.metrics?.map50_95, (m) => m.created);
    expect(tie.groups[0]!.items.map((m) => m.id)).toEqual(['fast-a', 'fast-zz']);
    expect(modelChoices([model('mini-n', null, 0.701), model('fast-a', 'r_fast', 0.6), model('mini-run', 'r_mini', 0.74)], ctx).map((x) => x.short)).toEqual([
      'fast-a', 'mini-run', 'mini-n',
    ]);
  });
});

describe('format', () => {
  it('formats metrics, scores, axis decimals, compact counts, and bytes/sizeParts', () => {
    expect([metric(0.74123), metric(null), pct(0.7412), metric(0.00042)]).toEqual(['0.741', '—', '74.1%', '0.000']);
    for (const [v, want] of [[0, '0.000'], [0.0005, '0.001'], [0.00042, '0.00042'], [0.00049, '0.00049'], [0.000094, '0.00009'], [0.000004, '<0.00001']] as const)
      expect(score(v)).toBe(want);
    expect(score(0.00042)).toBe(axisMetric(0.00042, unitTop(0.00042)));
    for (const [top, d] of [[1, 3], [0.5, 3], [0.05, 3], [0.01, 3], [0.005, 4], [0.001, 4], [0.00042, 5], [0.0001, 5], [0.000094, 5], [0.00001, 5], [0, 3]] as const)
      expect(scoreDecimals(top), String(top)).toBe(d);
    expect([
      axisMetric(0.00007, 0.00042), axisMetric(0.00039, 0.00042), axisMetric(0.00051, 0.001), axisMetric(0.00094, 0.001),
      axisMetric(0.00007, 1), axisMetric(0.5, 1), axisMetric(0.000094, unitTop(0.000094)), axisMetric(null),
    ]).toEqual(['0.00007', '0.00039', '0.0005', '0.0009', '0.000', '0.500', '0.00009', '—']);

    for (const [v, want] of [[940, '940'], [12_400, '12.4k'], [2_630_000, '2.63M'], [56_970_000, '57M'], [20_000, '20k'], [999_999, '1M'], [999_499, '999k'], [999_950_000, '1B'], [-999_999, '-1M']] as const)
      expect(compact(v)).toBe(want);

    expect([bytes(16 * GiB), bytes(5_400_000, 'metric'), bytes(512), bytes(2 ** 20 - 1), bytes(GiB - 1), bytes(999_999, 'metric'), bytes(1023)]).toEqual([
      '16.0 GiB', '5.4 MB', '512 B', '1.0 MiB', '1.0 GiB', '1.0 MB', '1,023 B',
    ]);
    expect([sizeParts(38_797_312), sizeParts(1.25 * GiB), sizeParts(300 * 1024 + 300), sizeParts(512), sizeParts(5_400_000, 'metric'), sizeParts(null)]).toEqual([
      ['37.0', 'MiB'], ['1.3', 'GiB'], ['300', 'KiB'], ['512', 'B'], ['5.4', 'MB'], ['—', ''],
    ]);
  });

  it('formats durations, eta, ms, lr, relative/wall times, devices, money, sentences, and counts', () => {
    expect([duration(42), duration(750), duration(3840)]).toEqual(['42s', '12m 30s', '1h 04m']);
    expect([eta(45), eta(119), eta(373), eta(376), eta(3600), eta(3661), eta(null)]).toEqual(['45s', '1m 59s', '7m', '7m', '1h 00m', '1h 02m', '—']);
    expect([ms(3.14159), ms(12.34)]).toEqual(['3.14 ms', '12.3 ms']);
    expect([lr(0.0098), lr(0.009996), lr(0.00099951), lr(-0.009996)]).toEqual(['9.80 × 10⁻³', '1.00 × 10⁻²', '1.00 × 10⁻³', '-1.00 × 10⁻²']);

    const now = Date.parse('2026-11-08T14:30:00Z'), t2 = Date.parse('2026-11-15T12:00:00Z');
    expect([
      ago('2026-11-08T14:29:40Z', now), ago('2026-11-08T14:27:00Z', now), ago('2026-11-08T12:30:00Z', now),
      ago('2026-11-07T10:00:00Z', now), ago('2026-11-03T14:30:00Z', now),
      ago('2026-11-15T11:00:20Z', t2), ago('2026-11-14T12:15:00Z', t2),
      ago('2026-11-01T23:00:00Z', t2), ago('2026-11-09T14:00:00Z', t2),
    ]).toEqual(['just now', '3m ago', '2h ago', 'yesterday', '5d ago', '1h ago', 'yesterday', date('2026-11-01T23:00:00Z'), '6d ago']);

    expect([
      deviceName('NVIDIA GeForce RTX 4080 SUPER (vulkan)'), deviceName('NVIDIA GeForce RTX 4080 SUPER'),
      deviceName('AMD Radeon RX 7900 XTX (dx12)'), deviceName('cpu'),
      deviceName('CPU (24 threads)'), deviceName('AMD Ryzen 9 7950X (cpu)'),
    ]).toEqual(['RTX 4080 SUPER', 'RTX 4080 SUPER', 'RX 7900 XTX', 'CPU', 'CPU', 'Ryzen 9 7950X (CPU)']);
    expect([conf(0.312), conf(0.045), atBestF1(0.312), atBestF1(null), atBestF1(undefined)]).toEqual([
      '0.31', '0.045', 'at conf 0.31 (best F1)', 'at the best-F1 confidence', 'at the best-F1 confidence',
    ]);
    expect([pricePerHour(0.69), pricePerHour(2.5), pricePerHour(null)]).toEqual(['$0.69/h', '$2.50/h', '—']);
    expect([usd(0.42), usd(0), usd(0.004), usd(0.005), usd(99.994), usd(1240.4), usd(undefined)]).toEqual(['$0.42', '$0.00', '<$0.01', '$0.01', '$99.99', '$1,240', '—']);
    expect([usdRange(0.12, 0.93), usdRange(0.93, 0.12), usdRange(0.421, 0.419)]).toEqual(['$0.12–$0.93', '$0.12–$0.93', '$0.42']);
    expect([hoursText(12), hoursText(0.5), hoursText(0.25)]).toEqual(['12 h', '0.5 h', '0.25 h']);

    const localNow = new Date(2026, 10, 8, 9, 0).getTime();
    expect([timeOfDay(new Date(2026, 10, 8, 14, 32).toISOString(), localNow), timeOfDay(new Date(2026, 10, 9, 2, 5).toISOString(), localNow), timeOfDay(null, localNow)]).toEqual([
      '14:32', 'Nov 9, 02:05', '—',
    ]);
    expect([
      sentence('device gpu:3 is not available'), sentence('`claude` printed no result'),
      sentence('`claude` printed no result', true), sentence('run `folo serve` first', true),
    ]).toEqual(['Device gpu:3 is not available.', '`claude` printed no result.', 'claude printed no result.', 'Run folo serve first.']);
    expect([count(1, 'class'), count(2, 'class'), count(0, 'image'), count(2400, 'image'), count(1, 'box'), count(3, 'box')]).toEqual([
      '1 class', '2 classes', '0 images', '2,400 images', '1 box', '3 boxes',
    ]);
  });
});
