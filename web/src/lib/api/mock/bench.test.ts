import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { BenchEntry, BenchEventMap, BenchImage, BenchResult } from '../types';
import { AXES, AXIS_WEIGHT, rankEntries } from '../../bench/rules';
import { conditionRetention, expectedCalibrationError, histogramMeanIou, labelOperatingPoint, localizationAxis, readiness, retention, robustnessAxis, scoreTotal } from '../../bench/score';
import { designPlan } from './benchCatalog';
import { conditionBoxes, distanceScale } from './benchRender';
import { OPEN_BOXES_MAX, setOpenBoxesMax } from './bench';
import { MockApi, type Scenario } from './index';

const NOW = Date.parse('2026-11-09T12:00:00Z');
const mk = (s: Scenario = 'normal') => new MockApi(s, 0);
const toPreds = (images: BenchImage[], score = 0.9, cond?: string, sev?: number) =>
  images.map((i) => ({ image: i.id, ...(cond ? { condition: cond, severity: sev } : {}), boxes: i.boxes.map((b) => ({ ...b, score })) }));

async function stepUntil(done: () => Promise<boolean>, maxSteps = 200) {
  for (let t = 0; t < maxSteps && !(await done()); t++) await vi.advanceTimersByTimeAsync(1000);
}

beforeEach(() => vi.useFakeTimers({ now: NOW }));
afterEach(() => vi.useRealTimers());

function expectConsistent(r: BenchResult, benchImages: number, planConditions: number) {
  const a = r.accuracy;
  expect(a.map50_95).toBeCloseTo(a.per_class.reduce((s, c) => s + c.map50_95, 0) / a.per_class.length, 3);
  expect(a.ci95[0]).toBeLessThanOrEqual(a.map50_95);
  expect(a.ci95[1]).toBeGreaterThanOrEqual(a.map50_95);
  expect(a.map50).toBeGreaterThanOrEqual(a.map50_95);
  expect(a.map75).toBeLessThanOrEqual(a.map50);
  if (r.robustness) {
    for (const c of r.robustness.conditions) {
      for (const p of c.points) expect(p.retention).toBeCloseTo(retention(p.map50_95, a.map50_95), 3);
      expect(c.retention).toBeCloseTo(conditionRetention(c.points), 3);
      expect(c.points.map((p) => p.severity)).toEqual([...c.points.map((p) => p.severity)].sort((x, y) => x - y));
    }
    expect(r.robustness.retention).toBeCloseTo(robustnessAxis(r.robustness.conditions)!, 3);
  }
  if (r.calibration) {
    expect(r.calibration.bins).toHaveLength(10);
    expect(r.calibration.bins[0]!.count).toBe(0);
    expect(r.calibration.ece).toBeCloseTo(expectedCalibrationError(r.calibration.bins), 3);
    expect(r.calibration.detections).toBe(r.calibration.bins.reduce((s, b) => s + b.count, 0));
  }
  expect(r.localization.histogram).toHaveLength(10);
  expect(r.localization.histogram.reduce((s, n) => s + n, 0)).toBe(r.localization.matches);
  if (r.localization.mean_iou !== null) expect(r.localization.mean_iou).toBeCloseTo(histogramMeanIou(r.localization.histogram)!, 3);
  const op = labelOperatingPoint(r.self_labeling.curve);
  expect([r.self_labeling.threshold, r.self_labeling.recall, r.self_labeling.readiness]).toEqual([op.threshold, op.point?.recall ?? 0, readiness(r.self_labeling.recall)]);
  expect(r.self_labeling.curve).toHaveLength(r.entry.scored ? 101 : 1);
  const s = r.entry.score!;
  expect(s.axes.map((x) => x.axis)).toEqual([...AXES]);
  for (const x of s.axes) expect(x.weight).toBe(AXIS_WEIGHT[x.axis]);
  expect(s.axes[0]!.value).toBe(a.map50_95);
  expect(s.axes[1]!.value).toBe(r.robustness ? r.robustness.retention : null);
  expect(s.axes[2]!.value).toBeCloseTo(r.self_labeling.recall, 4);
  expect(s.axes[3]!.value).toBe(r.calibration ? Math.round((1 - r.calibration.ece) * 1e4) / 1e4 : null);
  expect(s.axes[4]!.value).toBeCloseTo(localizationAxis(r.localization.mean_iou), 3);
  expect(s.total).toBeCloseTo(scoreTotal(s.axes), 1);
  const partial = s.axes.some((x) => x.value === null && (x.axis !== 'robustness' || planConditions > 0)) || r.entry.images < benchImages || (!!r.robustness && r.robustness.conditions.length < planConditions);
  expect([s.partial, r.entry.map50_95]).toEqual([partial, a.map50_95]);
}

describe('MockApi vision benchmarks: seeds & contract', () => {
  it('ranks Fasteners val, reconciles every finished result, and enforces scenario flags', async () => {
    const api = mk();
    const entries = await api.benchEntries('bn_3c90');
    expect(rankEntries(entries).map((e) => e.id)).toEqual(entries.map((e) => e.id));
    const done = entries.filter((e) => e.status === 'done');
    const [complete, partial] = [done.filter((e) => !e.score!.partial), done.filter((e) => e.score!.partial)];
    expect(done).toEqual([...complete, ...partial]);
    for (const g of [complete, partial]) expect(g.map((e) => e.score!.total)).toEqual([...g.map((e) => e.score!.total)].sort((a, b) => b - a));
    expect(partial.length).toBeGreaterThan(0);
    const running = entries.find((e) => e.status === 'running')!;
    expect(running.progress.done).toBeGreaterThan(0);
    expect(running.progress.done).toBeLessThan(running.progress.total);
    expect([running.progress.total, running.score]).toEqual([360 * 37, null]);

    for (const b of await api.benches()) {
      const es = await api.benchEntries(b.id);
      const ls = await api.benchLoops(b.id);
      expect(b.active).toBe(es.some((e) => ['queued', 'running', 'stopping'].includes(e.status)) || ls.some((l) => l.status === 'running' || l.status === 'stopping'));
      const lead = es.find((e) => e.status === 'done' && e.fingerprint === b.fingerprint);
      expect(b.best).toEqual(lead ? { entry_id: lead.id, name: lead.name, score: lead.score!.total, partial: lead.score!.partial } : null);
      for (const e of es) {
        if (e.status !== 'done') {
          expect([e.ci95, e.conditions_run]).toEqual([null, 0]);
          continue;
        }
        const r = await api.benchResult(b.id, e.id);
        expectConsistent(r, b.images, b.plan.conditions.length);
        expect([e.ci95, e.conditions_run]).toEqual([r.accuracy.ci95, r.robustness?.conditions.length ?? 0]);
        expect(e.conditions_run).toBeLessThanOrEqual(b.plan.conditions.length);
      }
    }
    const by = new Map((await api.benches()).map((b) => [b.name, b]));
    expect([by.get('Fasteners val')!.active, by.get('Shapes val')!.active]).toEqual([true, false]);

    // External partial conditions, no-threshold t=0, unscored single operating point.
    const p203 = await api.benchResult('bn_7a41', 'be_p203');
    expect(p203.robustness!.conditions.map((c) => c.condition)).toEqual(['low_light', 'low_contrast', 'haze', 'color_cast']);
    expect([p203.calibration, p203.entry.score!.partial, p203.entry.conditions_run]).toEqual([null, true, 4]);
    const p204 = await api.benchResult('bn_7a41', 'be_p204');
    const sl = p204.self_labeling;
    expect(p204.entry.scored).toBe(true);
    expect(sl.curve.every((p) => p.precision === null || p.precision < 0.9)).toBe(true);
    expect([sl.threshold, sl.recall, sl.readiness, sl.curve[0]!.confidence, sl.precision, p204.entry.score!.axes[2]!.value]).toEqual([null, 0, 'not_ready', 0, sl.curve[0]!.precision, 0]);
    expect(sl.labels_per_image).toBeCloseTo(sl.curve[0]!.labels / p204.entry.images, 2);
    for (const [bId, eId] of [['bn_3c90', 'be_f104'], ['bn_7a41', 'be_p203']] as const) {
      const r = await api.benchResult(bId, eId);
      expect([r.self_labeling.curve.length, r.self_labeling.curve[0]!.confidence, r.self_labeling.threshold, r.calibration]).toEqual([1, 0, null, null]);
    }

    // Per-image results: order & worst sort.
    const order = await api.benchEntryImages('bn_3c90', 'be_f103', { limit: 20 });
    expect([order.total, order.images.map((i) => i.image.id).slice(0, 3)]).toEqual([360, ['1', '2', '3']]);
    const worst = await api.benchEntryImages('bn_3c90', 'be_f103', { sort: 'worst', limit: 360 });
    const bad = worst.images.map((i) => i.missed + i.wrong);
    expect(bad).toEqual([...bad].sort((a, b) => b - a));
    for (const i of worst.images) {
      expect(i.missed).toBeLessThanOrEqual(i.image.boxes.length);
      expect(i.wrong).toBeLessThanOrEqual(i.detections.length);
    }
    await expect(api.benchEntryImages('bn_3c90', 'be_f108')).rejects.toMatchObject({ status: 409, code: 'bench_entry_not_done' });

    // Empty and no-bench scenarios.
    expect(await mk('empty').benches()).toEqual([]);
    const off = mk('no-bench');
    expect((await off.system()).features).not.toContain('vision_bench');
    await expect(off.benches()).rejects.toMatchObject({ status: 501, code: 'not_implemented' });
    expect((await api.system()).features).toContain('vision_bench');
  });

  it('serves truth under conditions and Pond fish photos of varied aspect ratios', async () => {
    const api = mk();
    const plain = (await api.benchImages('bn_3c90', { limit: 5 })).images;
    const far = (await api.benchImages('bn_3c90', { limit: 5, condition: 'distance', severity: 5 })).images;
    const hazy = (await api.benchImages('bn_3c90', { limit: 5, condition: 'haze', severity: 5 })).images;
    expect(hazy.map((i) => i.boxes)).toEqual(plain.map((i) => i.boxes));
    const im = plain.find((i) => i.boxes.length)!;
    const moved = far.find((i) => i.id === im.id)!.boxes[0]!;
    expect(moved.x2 - moved.x1).toBeCloseTo((im.boxes[0]!.x2 - im.boxes[0]!.x1) * distanceScale(5), 0);
    const s1 = conditionBoxes(im.boxes, im.width, im.height, 'distance', 1)[0]!;
    expect(s1.x2 - s1.x1).toBeGreaterThan(moved.x2 - moved.x1);
    await expect(api.benchImages('bn_3c90', { condition: 'haze' })).rejects.toMatchObject({ status: 400, code: 'invalid_query' });
    await expect(api.benchImages('bn_3c90', { condition: 'rain', severity: 2 })).rejects.toMatchObject({ status: 400 });

    const inside = (b: { x1: number; y1: number; x2: number; y2: number }, w: number, h: number) => b.x1 >= 0 && b.y1 >= 0 && b.x2 <= w && b.y2 <= h && b.x2 > b.x1 && b.y2 > b.y1;
    const pond = (await api.benchImages('bn_7a41', { limit: 1000 })).images;
    const shapes = new Map<string, number>();
    for (const x of pond) shapes.set(`${x.width}x${x.height}`, (shapes.get(`${x.width}x${x.height}`) ?? 0) + 1);
    expect([...shapes.keys()]).toEqual(expect.arrayContaining(['960x720', '720x960', '1280x720', '1600x520']));
    expect([...shapes.entries()].sort((a, b) => b[1] - a[1])[0]![0]).toBe('960x720');
    expect(pond.some((i) => i.height > i.width)).toBe(true);
    for (const x of pond) for (const b of x.boxes) expect(inside(b, x.width, x.height)).toBe(true);
    const pondFar = (await api.benchImages('bn_7a41', { limit: 1000, condition: 'distance', severity: 5 })).images;
    for (const x of pondFar) {
      const p = pond.find((i) => i.id === x.id)!;
      expect([x.width, x.height]).toEqual([p.width, p.height]);
      for (const b of x.boxes) expect(inside(b, x.width, x.height)).toBe(true);
      if (p.boxes[0]) {
        const [px, py] = [(p.boxes[0].x1 + p.boxes[0].x2) / 2, (p.boxes[0].y1 + p.boxes[0].y2) / 2];
        const [fx, fy] = [(x.boxes[0]!.x1 + x.boxes[0]!.x2) / 2, (x.boxes[0]!.y1 + x.boxes[0]!.y2) / 2];
        expect(Math.abs(fx - x.width / 2)).toBeLessThanOrEqual(Math.abs(px - x.width / 2) + 0.1);
        expect(Math.abs(fy - x.height / 2)).toBeLessThanOrEqual(Math.abs(py - x.height / 2) + 0.1);
      }
    }
    const page = await api.benchEntryImages('bn_7a41', 'be_p201', { sort: 'worst', limit: 100 });
    expect(new Set(page.images.map((i) => i.image.width / i.image.height)).size).toBeGreaterThan(2);
    for (const i of page.images) for (const d of i.detections) expect(d.x2 > 0 && d.y2 > 0 && d.x1 < i.image.width && d.y1 < i.image.height).toBe(true);
  });
});

describe('MockApi vision benchmarks: CRUD, plans, and design', () => {
  it('creates from datasets and labeling jobs, validates inputs, updates/freezes plans, and deletes', async () => {
    const api = mk();
    const b = await api.createBench({ name: 'hard-100', source: { kind: 'dataset', dataset_id: 'ds_shapes_hard', split: 'val' }, max_images: 100 });
    expect(b).toMatchObject({ images: 100, entries: 0, source_name: 'shapes-hard', best: null });
    expect(b.id).toMatch(/^bn_[0-9a-f]{12}$/);
    expect(b.plan.conditions).toHaveLength(12);
    expect((await api.benches())[0]!.id).toBe(b.id);
    expect((await api.bench(b.id)).id).toBe(b.id);
    expect((await api.createBench({ name: 'hard-100', source: { kind: 'dataset', dataset_id: 'ds_shapes_hard', split: 'val' }, max_images: 100 })).fingerprint).toBe(b.fingerprint);

    const fromJob = await api.createBench({ name: 'review', source: { kind: 'label_job', job_id: 'lb_51d0' } });
    expect([fromJob.images, fromJob.classes]).toEqual([36, ['bolt', 'nut', 'washer', 'screw']]);
    for (const [body, err] of [
      [{ name: 'none', source: { kind: 'label_job' as const, job_id: 'lb_7c21' } }, { status: 400, code: 'invalid_dataset' }],
      [{ name: 'x', source: { kind: 'dataset' as const, dataset_id: 'ds_nope' } }, { status: 404, code: 'dataset_not_found' }],
      [{ name: 'x', source: { kind: 'dataset' as const, dataset_id: 'ds_fasteners_mini', split: 'val' as const } }, { code: 'invalid_dataset' }],
      [{ name: ' ', source: { kind: 'dataset' as const, dataset_id: 'ds_shapes' } }, { code: 'invalid_body' }],
      [{ name: 'big seed', source: { kind: 'dataset' as const, dataset_id: 'ds_shapes' }, seed: 2 ** 53 }, { status: 400, message: expect.stringMatching(/seed/) }],
    ] as const) {
      await expect(api.createBench(body)).rejects.toMatchObject(err);
    }
    expect((await api.createBench({ name: 'ok seed', source: { kind: 'dataset', dataset_id: 'ds_shapes' }, seed: Number.MAX_SAFE_INTEGER })).seed).toBe(Number.MAX_SAFE_INTEGER);

    const plan = { conditions: [{ condition: 'low_light', severities: [2, 4], weight: 2, why: null }], rationale: null, designed_by: null };
    expect((await api.updateBench('bn_9f03', { plan })).plan.conditions).toEqual(plan.conditions);
    await expect(api.updateBench('bn_9f03', { plan: { conditions: [{ condition: 'low_light', severities: [4, 2], weight: 1 }] } })).rejects.toMatchObject({ code: 'invalid_body' });
    await expect(api.updateBench('bn_3c90', { plan })).rejects.toMatchObject({ status: 409, code: 'bench_frozen' });
    expect((await api.updateBench('bn_3c90', { name: 'Fasteners, val split' })).name).toBe('Fasteners, val split');

    await expect(api.deleteBench('bn_3c90')).rejects.toMatchObject({ status: 409, code: 'bench_active' });
    await api.deleteBench('bn_9f03');
    await expect(api.bench('bn_9f03')).rejects.toMatchObject({ status: 404 });

    // bench-failed-only keeps plan open.
    const fo = mk('bench-failed-only');
    expect((await fo.benchEntries('bn_9f03'))[0]).toMatchObject({ status: 'failed', name: 'Claude Code (haiku)' });
    expect((await fo.updateBench('bn_9f03', { plan })).plan.conditions).toHaveLength(1);
  });

  it('designs plans from description, checks agent availability/errors, and matches keywords', async () => {
    const api = mk();
    const d = await api.designBench('bn_9f03', { agent: 'claude', note: '' });
    expect(d.plan.conditions.map((c) => c.condition)).toEqual(expect.arrayContaining(['low_light', 'sensor_noise', 'motion_blur']));
    expect([d.plan.designed_by, d.usage.calls, (await api.bench('bn_9f03')).plan.designed_by]).toEqual([{ agent: 'claude', model: 'haiku' }, 1, null]);
    for (const agent of ['codex', 'antigravity'] as const)
      await expect(api.designBench('bn_9f03', { agent })).rejects.toMatchObject({ status: 501, code: 'not_supported' });
    expect((await mk('all-agents').designBench('bn_9f03', { agent: 'antigravity', model: 'gemini-4-neon', note: '' })).plan.designed_by).toEqual({ agent: 'antigravity', model: 'gemini-4-neon' });
    await expect(mk('bench-agent-fails').designBench('bn_9f03', { agent: 'claude' })).rejects.toMatchObject({ status: 502, code: 'agent_failed' });

    const ids = (t: string) => designPlan(t, 'claude', null).conditions.map((c) => c.condition);
    expect(ids('a koi pond')).toEqual(expect.arrayContaining(['haze', 'color_cast']));
    expect(ids('a drone, far above the field')).toEqual(expect.arrayContaining(['distance', 'low_resolution']));
    expect(ids('nothing to say')).toHaveLength(5);
  });
});

describe('MockApi vision benchmarks: entries', () => {
  it('queues and runs model entries, runs agent entries, and validates models/classes/effort', async () => {
    const api = mk();
    const seen: BenchEventMap['entry'][] = [];
    const close = api.benchEvents('bn_3c90', { entry: (e) => seen.push(e) });
    const e = await api.startBenchEntry('bn_3c90', { contestant: { kind: 'model', model_id: 'm_fast_n' }, max_images: 40 });
    expect([e.status, e.progress.total]).toEqual(['queued', 40 * 37]);
    await vi.advanceTimersByTimeAsync(75_000);
    expect(['running', 'done']).toContain((await api.benchEntry('bn_3c90', e.id)).status);
    await vi.advanceTimersByTimeAsync(30_000);
    expect(await api.benchEntry('bn_3c90', e.id)).toMatchObject({ status: 'done', score: { partial: true } });
    expect(seen.some((x) => x.id === e.id && x.status === 'running' && x.progress.condition)).toBe(true);
    close();

    const ag = await api.startBenchEntry('bn_9f03', { contestant: { kind: 'agent', agent: 'claude' } });
    expect(ag).toMatchObject({ images: 48, conditions: false, scored: false, name: 'Claude Code (haiku)' });
    await vi.advanceTimersByTimeAsync(20_000);
    expect(await api.benchEntry('bn_9f03', ag.id)).toMatchObject({ status: 'done', usage: { calls: 12 } });
    for (const agent of ['codex', 'antigravity'] as const)
      await expect(api.startBenchEntry('bn_9f03', { contestant: { kind: 'agent', agent } })).rejects.toMatchObject({ status: 501 });
    expect(await mk('all-agents').startBenchEntry('bn_9f03', { contestant: { kind: 'agent', agent: 'antigravity', model: 'gemini-4-neon' } }))
      .toMatchObject({ images: 48, conditions: false, scored: false, name: 'Antigravity (gemini-4-neon)' });
    await expect(api.startBenchEntry('bn_3c90', { contestant: { kind: 'model', model_id: 'm_coco_s' } })).rejects.toMatchObject({ status: 400, code: 'bench_class_mismatch' });

    const all = mk('all-agents');
    for (const [model, effort, msg] of [
      ['bad model-xhigh', 'high' as const, /model must be/],
      ['gemini-4-neon-xhigh', 'low' as const, /conflicts/],
    ] as const) {
      await expect(all.designBench('bn_9f03', { agent: 'antigravity', model, effort })).rejects.toMatchObject({ status: 400, code: 'invalid_body', message: expect.stringMatching(msg) });
      await expect(all.startBenchEntry('bn_9f03', { contestant: { kind: 'agent', agent: 'antigravity', model, effort } })).rejects.toMatchObject({ status: 400, code: 'invalid_body', message: expect.stringMatching(msg) });
    }
    expect((await all.startBenchEntry('bn_9f03', { contestant: { kind: 'agent', agent: 'antigravity', model: 'gemini-4-neon-xhigh' } })).contestant)
      .toEqual({ kind: 'agent', agent: 'antigravity', model: 'gemini-4-neon-xhigh', effort: 'high' });
  });

  it('scores inline and multi-part open external entries, handles retries, caps boxes, and times out idle ones', async () => {
    const api = mk();
    const b = await api.bench('bn_9f03');
    const images = (await api.benchImages('bn_9f03', { limit: 1000 })).images;
    const preds = toPreds(images, 0.9);
    const inline = await api.startBenchEntry('bn_9f03', { name: 'perfect', contestant: { kind: 'external', predictions: preds } });
    expect([inline.status, inline.score!.partial]).toEqual(['done', true]);
    expect(inline.map50_95).toBeGreaterThan(0.5);
    await expect(api.startBenchEntry('bn_9f03', { name: 'gap', contestant: { kind: 'external', predictions: preds.slice(1) } })).rejects.toMatchObject({ code: 'invalid_body', message: expect.stringMatching(/no record without a condition/) });
    await expect(api.startBenchEntry('bn_9f03', { contestant: { kind: 'external', predictions: preds } })).rejects.toMatchObject({ code: 'invalid_body' });

    // Multi-part open external entry + retries + cap.
    const passes = b.plan.conditions.reduce((n, c) => n + c.severities.length, 0);
    const recs = toPreds(images, 0.8);
    const e = await api.startBenchEntry('bn_9f03', { name: 'parts', contestant: { kind: 'external', open: true, predictions: recs.slice(0, 50) } });
    expect(e).toMatchObject({ status: 'running', progress: { done: 50, total: 200 * (1 + passes), condition: null } });
    expect((await api.bench('bn_9f03')).active).toBe(true);
    const changed = recs.slice(40, 60).map((r, k) => (k === 5 ? { ...r, boxes: [] } : r));
    await expect(api.sendBenchPredictions('bn_9f03', e.id, changed)).rejects.toMatchObject({ status: 400, code: 'invalid_body', message: expect.stringMatching(/received before with other boxes/) });
    expect((await api.benchEntry('bn_9f03', e.id)).progress.done).toBe(50);
    expect((await api.sendBenchPredictions('bn_9f03', e.id, recs.slice(0, 120))).progress.done).toBe(120);
    setOpenBoxesMax(10);
    try {
      await expect(api.sendBenchPredictions('bn_9f03', e.id, recs.slice(120, 140))).rejects.toMatchObject({ status: 400, message: expect.stringMatching(/boxes in memory, more than its 10: send it pass by pass/) });
    } finally {
      setOpenBoxesMax(OPEN_BOXES_MAX);
    }
    expect((await api.sendBenchPredictions('bn_9f03', e.id, recs.slice(120))).progress.done).toBe(200);
    const haze = b.plan.conditions.find((c) => c.condition === 'haze')!;
    await api.sendBenchPredictions('bn_9f03', e.id, toPreds(images, 0.8, 'haze', haze.severities[0]!));
    await expect(api.finishBenchEntry('bn_9f03', e.id)).rejects.toMatchObject({ status: 400, message: expect.stringMatching(/Haze is answered in part/) });
    expect((await api.benchEntry('bn_9f03', e.id)).status).toBe('running');
    for (const s of haze.severities.slice(1)) await api.sendBenchPredictions('bn_9f03', e.id, toPreds(images, 0.8, 'haze', s));
    expect(await api.finishBenchEntry('bn_9f03', e.id)).toMatchObject({ status: 'done', conditions: true, conditions_run: 1, score: { partial: true } });
    await expect(api.sendBenchPredictions('bn_9f03', e.id, [])).rejects.toMatchObject({ status: 409, code: 'bench_entry_not_open' });
    await expect(api.finishBenchEntry('bn_3c90', 'be_f101')).rejects.toMatchObject({ status: 409, code: 'bench_entry_not_open' });

    const gone = await api.startBenchEntry('bn_9f03', { name: 'gone', contestant: { kind: 'external', open: true } });
    expect((await api.stopBenchEntry('bn_9f03', gone.id)).status).toBe('stopped');
    expect((await api.benchEntries('bn_9f03')).find((x) => x.id === gone.id)?.status).toBe('stopped');
    await api.deleteBenchEntry('bn_9f03', gone.id);
    expect((await api.benchEntries('bn_9f03')).some((x) => x.id === gone.id)).toBe(false);

    // Idle open entry times out after 30 min and unfreezes the plan.
    const fresh = mk();
    const plan = { conditions: [{ condition: 'haze', severities: [1], weight: 1, why: null }], rationale: null, designed_by: null };
    const idle = await fresh.startBenchEntry('bn_9f03', { name: 'idle', contestant: { kind: 'external', open: true } });
    await expect(fresh.updateBench('bn_9f03', { plan })).rejects.toMatchObject({ status: 409, code: 'bench_frozen' });
    await vi.advanceTimersByTimeAsync(29 * 60_000);
    expect((await fresh.benchEntry('bn_9f03', idle.id)).status).toBe('running');
    await vi.advanceTimersByTimeAsync(61_000);
    expect(await fresh.benchEntry('bn_9f03', idle.id)).toMatchObject({ status: 'failed', error: 'no predictions arrived for 30 minutes' });
    expect((await fresh.updateBench('bn_9f03', { plan })).plan.conditions).toHaveLength(1);
    expect((await fresh.bench('bn_9f03')).active).toBe(false);

    // Empty plan produces non-partial external entry.
    const noCond = mk();
    await noCond.updateBench('bn_9f03', { plan: { conditions: [], rationale: null, designed_by: null } });
    const allClean = await noCond.startBenchEntry('bn_9f03', { name: 'all', contestant: { kind: 'external', predictions: preds } });
    expect([allClean.score!.axes[1]!.value, allClean.score!.partial, allClean.conditions_run]).toEqual([null, false, 0]);
  });

  it('stops and deletes running entries with expected 409 conflicts and removed events', async () => {
    const api = mk();
    await expect(api.deleteBenchEntry('bn_3c90', 'be_f108')).rejects.toMatchObject({ status: 409, code: 'bench_entry_active' });
    expect((await api.stopBenchEntry('bn_3c90', 'be_f108')).status).toBe('stopping');
    await vi.advanceTimersByTimeAsync(1500);
    expect((await api.benchEntry('bn_3c90', 'be_f108')).status).toBe('stopped');
    await expect(api.stopBenchEntry('bn_3c90', 'be_f108')).rejects.toMatchObject({ status: 409, code: 'bench_entry_not_active' });
    await expect(api.benchResult('bn_3c90', 'be_f108')).rejects.toMatchObject({ status: 409, code: 'bench_entry_not_done' });
    const removed: string[] = [];
    const close = api.benchEvents('bn_3c90', { removed: ({ id }) => removed.push(id) });
    await api.deleteBenchEntry('bn_3c90', 'be_f108');
    expect(removed).toEqual(['be_f108']);
    expect((await api.benchEntries('bn_3c90')).some((e) => e.id === 'be_f108')).toBe(false);
    close();
  });
});

describe('MockApi vision benchmarks: loops & ranking', () => {
  it('seeds improved/held/failed loops, runs new loops through phases, and enforces validation', async () => {
    const api = mk();
    const loops = await api.benchLoops('bn_5e12');
    expect(loops.map((l) => [l.status, l.verdict, l.generations.length])).toEqual([['failed', null, 2], ['done', 'held', 2], ['done', 'improved', 4]]);
    const entries = new Map((await api.benchEntries('bn_5e12')).map((e) => [e.id, e]));
    for (const l of loops.filter((x) => x.status === 'done')) {
      const [first, last] = [l.generations[0]!, l.generations.at(-1)!];
      expect(first.labels).toBeNull();
      for (const g of l.generations.slice(1)) {
        const k = g.labels!;
        expect(k.threshold).toBeGreaterThan(0);
        expect(k.labeled_images).toBeLessThan(k.images);
        expect(k.labeled_images).toBeLessThanOrEqual(k.boxes);
        expect(k.labeled_images).toBeGreaterThanOrEqual(10);
      }
      for (const g of l.generations) expect(entries.get(g.entry_id!)!.map50_95).toBe(g.map50_95);
      expect(l.verdict).toBe(last.map50_95! > first.ci95![1] ? 'improved' : last.map50_95! < first.ci95![0] ? 'regressed' : 'held');
    }
    const improved = loops.find((l) => l.verdict === 'improved')!;
    expect(improved.name).toBe('shapes-n-best loop');
    expect(improved.generations.map((g) => g.model_name)).toEqual(['shapes-n-best', 'shapes-n-best loop gen 1-best', 'shapes-n-best loop gen 2-best', 'shapes-n-best loop gen 3-best']);

    // Failed loop & teacher without threshold / starved / low confidence recovery.
    const failed = loops.find((l) => l.status === 'failed')!;
    expect(failed).toMatchObject({ id: 'bl_9e40', name: 'shapes-n-early loop', phase: null, verdict: null });
    expect(failed.generations[0]!.map50_95).not.toBeNull();
    expect(failed.generations[1]).toMatchObject({ generation: 1, labels: null, run_id: null, model_id: null });
    expect([failed.error, failed.hint]).toEqual([expect.stringMatching(/no confidence to label the pool from/), expect.stringMatching(/min_confidence/)]);
    const r = await api.benchResult('bn_5e12', failed.generations[0]!.entry_id!);
    expect(r.self_labeling).toMatchObject({ threshold: null, recall: 0, readiness: 'not_ready', labels: r.self_labeling.curve[0]!.labels });
    expect(r.self_labeling.curve.some((p) => p.precision !== null && p.precision >= 0.9 && p.labels > 0 && p.labels < 10)).toBe(true);

    const pool = { kind: 'dataset' as const, dataset_id: 'ds_shapes', split: 'train' as const };
    const noConf = await api.startBenchLoop('bn_5e12', { teacher: 'm_shapes_e5', pool });
    await vi.advanceTimersByTimeAsync(1000);
    expect(await api.benchLoop('bn_5e12', noConf.id)).toMatchObject({ status: 'failed', error: expect.stringMatching(/no confidence to label the pool from/) });

    const high = await api.startBenchLoop('bn_5e12', { teacher: 'm_shapes_e5', min_confidence: 0.9, pool });
    await stepUntil(async () => (await api.benchLoop('bn_5e12', high.id)).status !== 'running', 20);
    const starved = await api.benchLoop('bn_5e12', high.id);
    expect(starved.status).toBe('failed');
    const m = /on (\d+) of the pool's 800 images/.exec(starved.error!);
    expect(m, starved.error!).not.toBeNull();
    expect(Number(m![1])).toBeLessThan(10);

    const low = await api.startBenchLoop('bn_5e12', { teacher: 'm_shapes_e5', min_confidence: 0.05, pool });
    await stepUntil(async () => !!(await api.benchLoop('bn_5e12', low.id)).generations[1]?.labels, 20);
    const kept = (await api.benchLoop('bn_5e12', low.id)).generations[1]!.labels!;
    expect(kept.threshold).toBe(0.05);
    expect(kept.labeled_images).toBeGreaterThanOrEqual(10);
    expect(kept.labeled_images).toBeLessThan(kept.images);

    // New loop reuses teacher entry, streams phases, names student, and validates student config.
    const phases: string[] = [];
    const close = api.benchEvents('bn_5e12', { loop: (l) => phases.push(`${l.generations.length}:${l.phase ?? l.status}`) });
    const l = await api.startBenchLoop('bn_5e12', { teacher: 'm_shapes_n', pool, generations: 1 });
    expect([l.status, l.name, l.generations[0]!.entry_id]).toEqual(['running', 'shapes-n-best loop', 'be_5a10']);
    await stepUntil(async () => (await api.benchLoop('bn_5e12', l.id)).status !== 'running', 120);
    const done = await api.benchLoop('bn_5e12', l.id);
    expect([done.status, done.generations[1]!.model_name, (await api.benchEntry('bn_5e12', done.generations[1]!.entry_id!)).name]).toEqual(['done', 'shapes-n-best loop gen 1-best', 'shapes-n-best loop gen 1-best']);
    expect(done.verdict).not.toBeNull();
    expect(done.generations[1]!.run_id).toMatch(/^run_/);
    expect(phases.join(' ')).toMatch(/labeling.*training.*benchmarking.*done/);
    close();

    for (const [body, err] of [
      [{ teacher: 'm_fast_n', pool }, { code: 'invalid_body' }],
      [{ teacher: 'm_shapes_n', pool: { kind: 'dataset' as const, dataset_id: 'ds_shapes', split: 'val' as const } }, { code: 'invalid_dataset' }],
      [{ teacher: 'm_shapes_n', pool, student: { weights: 'm_gone' } }, { status: 404, code: 'model_not_found' }],
      [{ teacher: 'm_shapes_n', pool, student: { device: 'gpu:3' } }, { status: 404, code: 'device_not_found' }],
      [{ teacher: 'm_shapes_n', pool, student: { imgsz: 32 } }, { status: 400, code: 'invalid_config', message: expect.stringMatching(/imgsz/) }],
      [{ teacher: 'm_shapes_n', pool, student: { seed: 2 ** 60 } }, { status: 400 }],
    ] as const) {
      await expect(api.startBenchLoop('bn_5e12', body)).rejects.toMatchObject(err);
    }
  });

  it('benchmarks gen-0 teacher in `bench-loop-gen0` and ranks entries properly', async () => {
    const api = mk('bench-loop-gen0');
    const l = await api.benchLoop('bn_3c90', 'bl_g0a1');
    expect(l).toMatchObject({ name: 'fasteners-n-f16 loop', status: 'running', phase: 'benchmarking' });
    expect(l.generations).toHaveLength(1);
    expect(l.generations[0]).toMatchObject({ generation: 0, labels: null, run_id: null, model_id: 'm_fast_n_f16', score: null });
    expect(await api.benchEntry('bn_3c90', l.generations[0]!.entry_id!)).toMatchObject({ name: 'fasteners-n-f16', status: 'queued' });
    await expect(mk().benchLoop('bn_3c90', 'bl_g0a1')).rejects.toMatchObject({ status: 404 });
    await stepUntil(async () => (await api.benchLoop('bn_3c90', 'bl_g0a1')).generations.length >= 2, 200);
    const next = await api.benchLoop('bn_3c90', 'bl_g0a1');
    expect(next.generations[0]!.map50_95).not.toBeNull();
    expect([next.phase, next.generations[1]]).toEqual(['labeling', expect.objectContaining({ generation: 1, labels: null, run_id: null })]);

    const e = (id: string, status: BenchEntry['status'], total: number | null, created: string) =>
      ({ id, status, created, score: total === null ? null : { total, partial: false, axes: [] } }) as unknown as BenchEntry;
    expect(rankEntries([e('a', 'running', null, '2026-01-02'), e('b', 'done', 50, '2026-01-01'), e('c', 'done', 70, '2026-01-01'), e('d', 'failed', null, '2026-01-03')]).map((x) => x.id))
      .toEqual(['c', 'b', 'd', 'a']);
  });
});
