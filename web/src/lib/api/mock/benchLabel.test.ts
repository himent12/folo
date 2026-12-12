// MockApi tests for Vision Benchmarks (CRUD, design, entries, external predictions, loops) and Agent Labeling.
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { AXES, AXIS_WEIGHT, rankEntries } from '../../bench/rules';
import { conditionRetention, expectedCalibrationError, histogramMeanIou, labelOperatingPoint, localizationAxis, readiness, retention, robustnessAxis, scoreTotal } from '../../bench/score';
import { boxRevision } from '../../label';
import { teardownApi } from '../testHelpers.testing';
import type { BenchEntry, BenchImage, BenchResult, LabelEventMap, LabelJob, StartLabeling } from '../types';
import { OPEN_BOXES_MAX, setOpenBoxesMax } from './bench';
import { designPlan } from './benchCatalog';
import { MockApi, type Scenario } from './index';
import { BATCH_MS } from './label';
import { conditionBoxes, distanceScale } from './render';

const NOW = Date.parse('2026-11-09T12:00:00Z');
const mk = (s: Scenario = 'normal') => new MockApi(s, 0);
const toPreds = (images: BenchImage[], score = 0.9, cond?: string, sev?: number) =>
  images.map((i) => ({ image: i.id, ...(cond ? { condition: cond, severity: sev } : {}), boxes: i.boxes.map((b) => ({ ...b, score })) }));
const stepUntil = async (done: () => Promise<boolean>, maxSteps = 200) => { for (let t = 0; t < maxSteps && !(await done()); t++) await vi.advanceTimersByTimeAsync(1000); };
const balanced = (j: LabelJob) => j.counts.pending + j.counts.labeled + j.counts.failed === j.counts.images;

beforeEach(() => vi.useFakeTimers({ now: NOW }));
afterEach(teardownApi);

function expectConsistent(r: BenchResult, benchImages: number, planConditions: number) {
  const a = r.accuracy, s = r.entry.score!;
  expect(a.map50_95).toBeCloseTo(a.per_class.reduce((acc, c) => acc + c.map50_95, 0) / a.per_class.length, 3);
  expect(a.ci95[0] <= a.map50_95 && a.map50_95 <= a.ci95[1] && a.map50 >= a.map50_95 && a.map75 <= a.map50).toBe(true);
  if (r.robustness) {
    for (const c of r.robustness.conditions) {
      for (const p of c.points) expect(p.retention).toBeCloseTo(retention(p.map50_95, a.map50_95), 3);
      expect(c.retention).toBeCloseTo(conditionRetention(c.points), 3);
    }
    expect(r.robustness.retention).toBeCloseTo(robustnessAxis(r.robustness.conditions)!, 3);
  }
  if (r.calibration) expect(r.calibration.ece).toBeCloseTo(expectedCalibrationError(r.calibration.bins), 3);
  if (r.localization.mean_iou !== null) expect(r.localization.mean_iou).toBeCloseTo(histogramMeanIou(r.localization.histogram)!, 3);
  const op = labelOperatingPoint(r.self_labeling.curve);
  expect([r.self_labeling.threshold, r.self_labeling.readiness, s.axes.map((x) => x.axis)]).toEqual([op.threshold, readiness(r.self_labeling.recall), [...AXES]]);
  for (const x of s.axes) expect(x.weight).toBe(AXIS_WEIGHT[x.axis]);
  expect(s.axes[4]!.value).toBeCloseTo(localizationAxis(r.localization.mean_iou), 3);
  expect(s.total).toBeCloseTo(scoreTotal(s.axes), 1);
  const partial = s.axes.some((x) => x.value === null && (x.axis !== 'robustness' || planConditions > 0)) || r.entry.images < benchImages || (!!r.robustness && r.robustness.conditions.length < planConditions);
  expect([s.partial, r.entry.map50_95]).toEqual([partial, a.map50_95]);
}

describe('MockApi vision benchmarks', () => {
  it('reconciles seeded benchmarks, scores, conditions, Pond aspect ratios, CRUD, design agents, and entries', async () => {
    const api = mk();
    for (const b of await api.benches()) {
      const es = await api.benchEntries(b.id);
      expect(rankEntries(es).map((e) => e.id)).toEqual(es.map((e) => e.id));
      for (const e of es.filter((x) => x.status === 'done')) expectConsistent(await api.benchResult(b.id, e.id), b.images, b.plan.conditions.length);
    }
    const worst = await api.benchEntryImages('bn_3c90', 'be_f103', { sort: 'worst', limit: 30 });
    const bad = worst.images.map((i) => i.missed + i.wrong);
    expect(bad).toEqual([...bad].sort((a, b) => b - a));
    await expect(api.benchEntryImages('bn_3c90', 'be_f108')).rejects.toMatchObject({ status: 409, code: 'bench_entry_not_done' });
    await expect(mk('no-bench').benches()).rejects.toMatchObject({ status: 501, code: 'not_implemented' });

    const plain = (await api.benchImages('bn_3c90', { limit: 5 })).images;
    const far = (await api.benchImages('bn_3c90', { limit: 5, condition: 'distance', severity: 5 })).images;
    const im = plain.find((i) => i.boxes.length)!, moved = far.find((i) => i.id === im.id)!.boxes[0]!;
    expect(moved.x2 - moved.x1).toBeCloseTo((im.boxes[0]!.x2 - im.boxes[0]!.x1) * distanceScale(5), 0);
    expect(conditionBoxes(im.boxes, im.width, im.height, 'distance', 1)[0]!.x2 - conditionBoxes(im.boxes, im.width, im.height, 'distance', 1)[0]!.x1).toBeGreaterThan(moved.x2 - moved.x1);
    const pond = (await api.benchImages('bn_7a41', { limit: 200 })).images;
    expect(new Set(pond.map((x) => `${x.width}x${x.height}`))).toEqual(expect.objectContaining(new Set(['960x720', '720x960', '1280x720', '1600x520'])));

    // CRUD, design, frozen plans, and model/agent entries.
    const b = await api.createBench({ name: 'hard-100', source: { kind: 'dataset', dataset_id: 'ds_shapes_hard', split: 'val' }, max_images: 100 });
    expect([b.images, b.source_name, b.plan.conditions.length]).toEqual([100, 'shapes-hard', 12]);
    const fromJob = await api.createBench({ name: 'review', source: { kind: 'label_job', job_id: 'lb_51d0' } });
    expect(fromJob.images).toBe(36);
    for (const [body, err] of [
      [{ name: 'x', source: { kind: 'dataset' as const, dataset_id: 'ds_nope' } }, { status: 404 }],
      [{ name: ' ', source: { kind: 'dataset' as const, dataset_id: 'ds_shapes' } }, { code: 'invalid_body' }],
      [{ name: 'big', source: { kind: 'dataset' as const, dataset_id: 'ds_shapes' }, seed: 2 ** 53 }, { status: 400 }],
    ] as const) await expect(api.createBench(body)).rejects.toMatchObject(err);

    const plan = { conditions: [{ condition: 'low_light', severities: [2, 4], weight: 2, why: null }], rationale: null, designed_by: null };
    expect((await api.designBench('bn_9f03', { agent: 'claude', note: '' })).plan.designed_by).toEqual({ agent: 'claude', model: 'haiku' });
    expect(designPlan('a koi pond', 'claude', null).conditions.map((c) => c.condition)).toEqual(expect.arrayContaining(['haze', 'color_cast']));
    await expect(mk('bench-agent-fails').designBench('bn_9f03', { agent: 'claude' })).rejects.toMatchObject({ status: 502, code: 'agent_failed' });
    expect((await api.updateBench('bn_9f03', { plan })).plan.conditions).toEqual(plan.conditions);
    await expect(api.updateBench('bn_3c90', { plan })).rejects.toMatchObject({ status: 409, code: 'bench_frozen' });
    await expect(api.deleteBench('bn_3c90')).rejects.toMatchObject({ status: 409, code: 'bench_active' });
    await api.deleteBench('bn_9f03'); await expect(api.bench('bn_9f03')).rejects.toMatchObject({ status: 404 });

    const eApi = mk();
    const me = await eApi.startBenchEntry('bn_3c90', { contestant: { kind: 'model', model_id: 'm_fast_n' }, max_images: 40 });
    await vi.advanceTimersByTimeAsync(110_000);
    expect(await eApi.benchEntry('bn_3c90', me.id)).toMatchObject({ status: 'done', score: { partial: true } });
    const ag = await eApi.startBenchEntry('bn_9f03', { contestant: { kind: 'agent', agent: 'claude' } });
    await vi.advanceTimersByTimeAsync(20_000);
    expect(await eApi.benchEntry('bn_9f03', ag.id)).toMatchObject({ status: 'done', usage: { calls: 12 } });
    await expect(eApi.startBenchEntry('bn_3c90', { contestant: { kind: 'model', model_id: 'm_coco_s' } })).rejects.toMatchObject({ status: 400, code: 'bench_class_mismatch' });
    expect((await mk('all-agents').startBenchEntry('bn_9f03', { contestant: { kind: 'agent', agent: 'antigravity', model: 'gemini-4-neon-xhigh' } })).contestant).toMatchObject({ effort: 'high' });

    const stopApi = mk();
    expect((await stopApi.stopBenchEntry('bn_3c90', 'be_f108')).status).toBe('stopping');
    await vi.advanceTimersByTimeAsync(1500);
    expect((await stopApi.benchEntry('bn_3c90', 'be_f108')).status).toBe('stopped');
    await stopApi.deleteBenchEntry('bn_3c90', 'be_f108');
    expect((await stopApi.benchEntries('bn_3c90')).some((e) => e.id === 'be_f108')).toBe(false);
  });

  it('scores inline & multi-part open external entries, runs self-improvement loops, and checks ranking', async () => {
    const api = mk(), b = await api.bench('bn_9f03');
    const images = (await api.benchImages('bn_9f03', { limit: 1000 })).images, preds = toPreds(images, 0.9);
    const inline = await api.startBenchEntry('bn_9f03', { name: 'perfect', contestant: { kind: 'external', predictions: preds } });
    expect([inline.status, inline.score!.partial, inline.map50_95! > 0.5]).toEqual(['done', true, true]);
    await expect(api.startBenchEntry('bn_9f03', { name: 'gap', contestant: { kind: 'external', predictions: preds.slice(1) } })).rejects.toMatchObject({ code: 'invalid_body' });

    const recs = toPreds(images, 0.8);
    const e = await api.startBenchEntry('bn_9f03', { name: 'parts', contestant: { kind: 'external', open: true, predictions: recs.slice(0, 50) } });
    await expect(api.sendBenchPredictions('bn_9f03', e.id, recs.slice(40, 60).map((r, k) => (k === 5 ? { ...r, boxes: [] } : r)))).rejects.toMatchObject({ status: 400 });
    setOpenBoxesMax(10);
    try { await expect(api.sendBenchPredictions('bn_9f03', e.id, recs.slice(50, 70))).rejects.toMatchObject({ status: 400 }); } finally { setOpenBoxesMax(OPEN_BOXES_MAX); }
    expect((await api.sendBenchPredictions('bn_9f03', e.id, recs.slice(50))).progress.done).toBe(200);
    const haze = b.plan.conditions.find((c) => c.condition === 'haze')!;
    await api.sendBenchPredictions('bn_9f03', e.id, toPreds(images, 0.8, 'haze', haze.severities[0]!));
    await expect(api.finishBenchEntry('bn_9f03', e.id)).rejects.toMatchObject({ status: 400 });
    for (const s of haze.severities.slice(1)) await api.sendBenchPredictions('bn_9f03', e.id, toPreds(images, 0.8, 'haze', s));
    expect(await api.finishBenchEntry('bn_9f03', e.id)).toMatchObject({ status: 'done', conditions_run: 1, score: { partial: true } });

    const fresh = mk();
    const idleE = await fresh.startBenchEntry('bn_9f03', { name: 'idle', contestant: { kind: 'external', open: true } });
    await vi.advanceTimersByTimeAsync(31 * 60_000);
    expect(await fresh.benchEntry('bn_9f03', idleE.id)).toMatchObject({ status: 'failed', error: 'no predictions arrived for 30 minutes' });

    // Loops.
    const lApi = mk(), pool = { kind: 'dataset' as const, dataset_id: 'ds_shapes', split: 'train' as const };
    expect((await lApi.benchLoops('bn_5e12')).map((l) => [l.status, l.verdict, l.generations.length])).toEqual([['failed', null, 2], ['done', 'held', 2], ['done', 'improved', 4]]);
    const noConf = await lApi.startBenchLoop('bn_5e12', { teacher: 'm_shapes_e5', pool });
    await vi.advanceTimersByTimeAsync(1000);
    expect((await lApi.benchLoop('bn_5e12', noConf.id)).status).toBe('failed');

    const phases: string[] = [];
    const closeL = lApi.benchEvents('bn_5e12', { loop: (l) => phases.push(`${l.generations.length}:${l.phase ?? l.status}`) });
    const l = await lApi.startBenchLoop('bn_5e12', { teacher: 'm_shapes_n', pool, generations: 1 });
    await stepUntil(async () => (await lApi.benchLoop('bn_5e12', l.id)).status !== 'running', 120);
    const doneL = await lApi.benchLoop('bn_5e12', l.id);
    expect([doneL.status, doneL.verdict !== null, /labeling.*training.*benchmarking.*done/.test(phases.join(' '))]).toEqual(['done', true, true]);
    closeL();

    const g0 = mk('bench-loop-gen0');
    await stepUntil(async () => (await g0.benchLoop('bn_3c90', 'bl_g0a1')).generations.length >= 2, 200);
    expect((await g0.benchLoop('bn_3c90', 'bl_g0a1')).phase).toBe('labeling');

    const mkE = (id: string, status: BenchEntry['status'], total: number | null, created: string) =>
      ({ id, status, created, score: total === null ? null : { total, partial: false, axes: [] } }) as unknown as BenchEntry;
    expect(rankEntries([mkE('a', 'running', null, '2026-01-02'), mkE('b', 'done', 50, '2026-01-01'), mkE('c', 'done', 70, '2026-01-01'), mkE('d', 'failed', null, '2026-01-03')]).map((x) => x.id)).toEqual(['c', 'b', 'd', 'a']);
  });
});

describe('MockApi agent labeling', () => {
  it('seeds jobs, streams batches, stops, validates agents/edits/revisions, and handles datasets/imports/uploads', async () => {
    const api = mk(), jobs = await api.labelJobs();
    expect(jobs.map((j) => j.name)).toEqual(['warehouse-bins', 'shapes-sorting', 'fasteners-review', 'parts-bench']);
    for (const j of jobs) expect(balanced(j)).toBe(true);
    await expect(mk('no-labeling').labelJobs()).rejects.toMatchObject({ status: 501, code: 'not_implemented' });

    const seen: { [K in keyof LabelEventMap]?: LabelEventMap[K][] } = {};
    const push = <K extends keyof LabelEventMap>(k: K) => (d: LabelEventMap[K]) => void ((seen[k] ??= []) as LabelEventMap[K][]).push(d);
    const close = api.labelEvents('lb_7c21', { job: push('job'), image: push('image'), log: push('log') });
    expect(await api.startLabeling('lb_7c21', { agent: 'claude' })).toMatchObject({ status: 'running', run: { agent: 'claude', model: 'haiku', total: 40 } });
    await vi.advanceTimersByTimeAsync(11 * BATCH_MS);
    const end = await api.labelJob('lb_7c21');
    expect([end.status, end.run!.outcome, end.run!.done + end.run!.failed, seen.log!.length > 1]).toEqual(['idle', 'completed', 40, true]);
    close();

    const stopApi = mk();
    await stopApi.startLabeling('lb_7c21', { agent: 'claude' }); await vi.advanceTimersByTimeAsync(BATCH_MS);
    expect((await stopApi.stopLabeling('lb_7c21')).status).toBe('stopping');
    await vi.advanceTimersByTimeAsync(1000);
    expect((await stopApi.labelJob('lb_7c21')).run?.outcome).toBe('stopped');

    for (const body of [{ batch: 0 }, { parallel: 9 }, { model: 'a'.repeat(101) }, { image_ids: ['1', 'nope'] }] as Partial<StartLabeling>[])
      await expect(mk().startLabeling('lb_7c21', { agent: 'claude', ...body })).rejects.toMatchObject({ status: 400, code: 'invalid_body' });
    expect((await mk('all-agents').startLabeling('lb_7c21', { agent: 'antigravity', model: 'gemini-4-neon-xhigh' })).run).toMatchObject({ effort: 'high' });

    // Edits, optimistic revision checks, review, dataset export, imports, and upload dedup.
    const ed = mk(), img = (await ed.labelImages('lb_7c21', { limit: 1 })).images[0]!;
    expect(await ed.updateLabelImage('lb_7c21', img.id, [{ class: 1, x1: -20, y1: 10, x2: 50, y2: img.height + 40 }])).toMatchObject({ status: 'labeled', source: 'manual', boxes: [{ class: 1, x1: 0, y1: 10, x2: 50, y2: img.height }] });
    const target = (await ed.labelImages('lb_51d0', { limit: 23 })).images[22]!, rev = boxRevision(target.boxes);
    await ed.updateLabelImage('lb_51d0', target.id, [], rev);
    await expect(ed.reviewLabelImage('lb_51d0', target.id, true, rev)).rejects.toMatchObject({ status: 409, code: 'label_boxes_changed' });
    expect(await ed.reviewLabelImage('lb_51d0', target.id, false, boxRevision([]))).toMatchObject({ boxes: [], reviewed: false });

    const ds = await ed.createLabelDataset('lb_51d0', { val_fraction: 0.2 });
    expect([ds.name, ds.splits.train + ds.splits.val, (await ed.createLabelDataset('lb_51d0', {})).name]).toEqual(['fasteners-review', 36, 'fasteners-review-2']);

    const job = await ed.createLabelJob({ name: 'mini', classes: ['bolt', 'nut'] });
    expect((await ed.importLabelImages(job.id, 'D:/data/fasteners-mini')).added).toHaveLength(24);
    expect((await ed.importLabelImages(job.id, 'D:/data/fasteners-mini')).skipped).toHaveLength(24);

    vi.stubGlobal('createImageBitmap', async () => ({ width: 64, height: 48, close() {} }));
    const file = (name: string, bytes: string) => new File([bytes], name, { type: 'image/jpeg' });
    const up = await ed.createLabelJob({ name: 'up', classes: ['a'] });
    await ed.addLabelImages(up.id, [file('a.jpg', 'AAAA')]);
    const again = await ed.addLabelImages(up.id, [file('copy.jpg', 'AAAA'), file('b.jpg', 'BBBB')]);
    expect([again.added.map((i) => i.file), again.skipped.length]).toEqual([['b.jpg'], 1]);
  });
});
