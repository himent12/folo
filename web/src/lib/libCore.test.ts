import { describe, expect, it } from 'vitest';
import type { CloudOffer, Model, ModelEval, Run, RunCloud, RunStatus } from '$lib/api/types';
import { advantage, versusYolo26n } from './benchmarks';
import { bestMark, bestWord } from './bestMark';
import { unitTop } from './charts/domain';
import { isChunkEvalError, isChunkFetchError } from './chunkError';
import { article, beforeTraining, cloudGpu, defaultMaxHours, inHandover, isAlive, limitText, menuOrder, panelPhaseLabel, phaseIndex, phaseLabel, phaseStates, phaseTitle, pickOffer, providerName, transferShare, transferText, validHours, type PhaseRun } from './cloud';
import { evalSource, fallbackNotice, imagesOf, matrixAt, matrixVsPr, runEvalSource, scoresTitle, type EvalSource } from './evaluated';
import { ago, atBestF1, axisMetric, bytes, compact, conf, count, date, deviceName, duration, eta, hoursText, lr, metric, ms, pct, pricePerHour, score, scoreDecimals, sentence, sizeParts, timeOfDay, usd, usdRange } from './format';
import { formatKeys } from './keys';
import { boxRevision } from './label';
import { origin, originTip } from './lineage';
import { pretrainedOn, publishedSummary } from './published';
import { runDatasetLabel } from './runDataset';
import { groupKey, modelChoices, rankByContext, rankKey, scoreContext, scoreTag, type ScoreContext } from './scoreSummary';

const GiB = 2 ** 30;

describe('core helpers: benchmarks, bestMark, keys, label, lineage, published, runDataset, chunkError', () => {
  it('computes benchmark advantages, bestMark ties, formatKeys, boxRevision, lineage, published, runDatasetLabel, and chunk errors', () => {
    expect(advantage(versusYolo26n.find((v) => v.metric === 'GPU forward, batch 1')!)).toBeCloseTo(4.95 / 2.99);
    const single = bestMark([0.599, 0.604, null]), tie = bestMark([0.6041, 0.6041, 0.5]), close = bestMark([0.60413, 0.60409]);
    expect([[...single.best], bestWord(single), [...tie.best].sort(), bestWord(tie), close.decimals, bestMark([0.6]).best.size]).toEqual([[1], 'best', [0, 1], 'joint best', 5, 0]);
    expect([formatKeys('G R'), formatKeys('Mod+Shift+K').length, boxRevision([]), boxRevision([{ class: 0, x1: 4, y1: 5, x2: 18, y2: 20 }])]).toEqual([['G', 'R'], 3, '0-811c9dc5', '1-961f3115']);

    const models = [{ id: 'm_coco_s', name: 'folo-s-coco80' }] as Model[];
    expect([origin(null, models).kind, origin('m_coco_s', models).label, origin('C:\\w\\last.folo', models).label, originTip(origin('m_coco_s', models)), originTip(origin(null))]).toEqual(['scratch', 'folo-s-coco80', 'last.folo', 'Model m_coco_s', undefined]);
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
});
