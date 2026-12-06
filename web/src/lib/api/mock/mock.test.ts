// MockApi tests: datasets, issues, synthEvaluation, runs, queue, throughput/estimation, cloud lifecycle, and SSE hubs.
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { scheduleWarnings as foundWarnings } from '../../../routes/run/warnings';
import { ApiError } from '../client';
import { mergeLogs } from '../live';
import { teardownApi } from '../testHelpers.testing';
import type { RunCloud, TrainConfig } from '../types';
import { cloudLog, REMOTE_OFFER, RTX_4090, RUNPOD_OFFERS, trainAt, type CloudTimeline } from './cloud';
import { area, image, issues, specs, stats, synthEvaluation, total } from './datasets';
import { MockApi, type Scenario } from './index';
import { EventHub } from './util';
import { epochAt, progressAt, stepAt } from './runs';

const NOW = Date.parse('2026-11-08T14:30:00Z');
const mk = (s: Scenario = 'normal') => new MockApi(s, 0);
const mean = (xs: number[]) => xs.reduce((a, b) => a + b, 0) / xs.length;
const places = async (api: MockApi) => Object.fromEntries((await api.runs()).filter((r) => r.queue_position != null).map((r) => [r.id, r.queue_position]));
const idle = async (api: MockApi) => { for (const id of ['run_7d1e', 'run_q4n2', 'run_q7c5']) await api.stopRun(id); vi.advanceTimersByTime(1300); };
const cloudConfig = async (api: MockApi, extra: Partial<TrainConfig['compute']> = {}): Promise<TrainConfig> =>
  ({ ...(await api.run('run_31aa')).config, name: 'shapes-cloud', epochs: 10, device: 'auto', compute: { connection_id: 'cc_4d2a', offer_id: RTX_4090.id, max_hours: 2, ...extra } });

beforeEach(() => { vi.useFakeTimers(); vi.setSystemTime(NOW); });
afterEach(teardownApi);

describe('mock datasets, issues, and synthEvaluation', () => {
  it('generates deterministic bounded images, matching stats, consistent issues, and monotone PR/confusion matrices', () => {
    expect(image(specs[0]!, 42)).toEqual(image(specs[0]!, 42));
    expect(image(specs[0]!, 42)).not.toEqual(image(specs[0]!, 43));
    for (const s of specs) {
      for (let i = 0; i < 200; i++) {
        for (const b of image(s, i).boxes) {
          expect(b.x1).toBeGreaterThanOrEqual(0);
          expect(b.y1).toBeGreaterThanOrEqual(0);
          expect(b.x2).toBeLessThanOrEqual(s.width);
          expect(b.y2).toBeLessThanOrEqual(s.height);
          expect(b.x2).toBeGreaterThan(b.x1);
          expect(b.class).toBeLessThan(s.classes.length);
        }
      }
      const st = stats(s);
      expect(st.class_counts.reduce((a, b) => a + b, 0)).toBe(st.boxes);
      expect(st.boxes_per_image_hist.counts.reduce((a, b) => a + b, 0)).toBe(total(s));
      expect(st.box_size_hist.edges.length).toBe(st.box_size_hist.counts.length + 1);
      const list = issues(s);
      expect([list.filter((i) => i.severity === 'error').length, list.filter((i) => i.kind === 'empty_image').length]).toEqual([st.broken_labels, st.empty_images]);
      for (const i of list) {
        expect(i.file).toMatch(/^(images|labels)\//);
        if (i.line !== null) expect(i.line).toBeGreaterThan(0);
      }
    }

    const classes = ['bolt', 'nut', 'washer', 'screw', 'spring', 'rivet', 'pin', 'bearing'];
    const metrics = { map50: 0.78, map50_95: 0.6, precision: 0.82, recall: 0.74 };
    const ev = synthEvaluation({ seed: 'm_test', classes, metrics });
    expect(synthEvaluation({ seed: 'm_test', classes, metrics })).toEqual(ev);
    expect(synthEvaluation({ seed: 'm_other', classes, metrics })).not.toEqual(ev);
    ev.curves.forEach((curve, c) => {
      for (let i = 1; i < curve.length; i++) {
        expect(curve[i]!.x).toBeGreaterThanOrEqual(curve[i - 1]!.x);
        expect(curve[i]!.y).toBeLessThanOrEqual(curve[i - 1]!.y);
      }
      expect(area(curve)).toBeCloseTo(ev.perClass[c]!.ap50, 1);
    });
    expect(Math.abs(mean(ev.perClass.map((c) => c.ap50)) - metrics.map50)).toBeLessThan(0.001);
    expect(Math.abs(mean(ev.perClass.map((c) => c.ap50_95)) - metrics.map50_95)).toBeLessThan(0.001);
    expect(Math.abs(mean(ev.mean.map((p) => p.y)) - metrics.map50)).toBeLessThan(0.001);
    const perClass = classes.map((_, c) => ({ class: c, map50: 0.5, map50_95: 0.3, precision: 0.7, recall: 0.6 }));
    const instances = classes.map((_, c) => 100 + c);
    const custom = synthEvaluation({ seed: 'm', classes, metrics, perClass, instances });
    expect([custom.perClass.map((c) => c.ap50), custom.perClass.map((c) => c.instances)]).toEqual([classes.map(() => 0.5), instances]);
    expect(ev.confusion).toHaveLength(classes.length + 1);
    for (let t = 0; t < classes.length; t++) {
      const row = ev.confusion[t]!;
      expect([row.reduce((a, b) => a + b, 0), row[t]]).toEqual([ev.perClass[t]!.instances, Math.max(...row)]);
    }
    expect(ev.confusion[0]![3]!).toBeGreaterThan(ev.confusion[0]![1]!);
    expect(ev.confusion[classes.length]![classes.length]).toBe(0);
  });
});

describe('mock runs, datasets, scenarios, and inference', () => {
  it('lists runs newest first, streams steps/epochs, stops cleanly, and handles synthetic datasets & seeding', async () => {
    const api = mk();
    const runs = await api.runs();
    expect(runs.map((r) => r.created)).toEqual([...runs.map((r) => r.created)].sort().reverse());
    const live = runs.filter((r) => r.status === 'running');
    expect(live).toHaveLength(1);
    expect(live[0]!.epoch).toBeGreaterThan(20);
    expect(live[0]!.epoch).toBeLessThan(60);

    const run = await api.run('run_7d1e');
    const m = await api.runMetrics('run_7d1e');
    expect(m.epochs).toHaveLength(run.epoch - 1);
    expect(m.steps.at(-1)!.step).toBeLessThanOrEqual(run.step);
    expect(m.epochs.at(-1)!.val.map50_95).toBeGreaterThan(m.epochs[0]!.val.map50_95);

    const [steps, epochs] = [[] as number[], [] as number[]];
    const off = api.runEvents('run_7d1e', { step: (s) => steps.push(s.step), epoch: (e) => epochs.push(e.epoch) });
    vi.advanceTimersByTime(7000);
    off();
    expect(steps.length).toBeGreaterThan(50);
    expect(steps).toEqual([...steps].sort((a, b) => a - b));
    expect(epochs.length).toBeGreaterThanOrEqual(1);

    let reconnects = 0;
    const statuses: string[] = [];
    const offQ = api.runEvents('run_q4n2', { reconnect: () => reconnects++, status: (s) => statuses.push(s.status) });
    vi.advanceTimersByTime(1000);
    offQ();
    expect([reconnects, statuses]).toEqual([0, ['queued']]);

    expect((await api.stopRun('run_7d1e')).status).toBe('stopping');
    vi.advanceTimersByTime(2000);
    expect((await api.run('run_7d1e')).status).toBe('stopped');

    const api2 = mk();
    await idle(api2);
    const body = { name: 'n', classes: ['a'], imgsz: 320, seed: 0 };
    for (const [images, status] of [[10.5, 422], [-1, 422], [0, 400], [100_001, 400]] as const)
      await expect(api2.createSyntheticDataset({ ...body, images })).rejects.toMatchObject({ status, code: 'invalid_body' });
    for (const images of [1, 100_000])
      expect(Object.values((await api2.createSyntheticDataset({ ...body, name: `n${images}`, images })).splits).reduce((x, y) => x + y, 0)).toBe(images);

    const ds = await api2.createSyntheticDataset({ name: 'tiny', images: 20, classes: ['a', 'b'], imgsz: 320, seed: 0 });
    const cfg = (await api2.run('run_31aa')).config;
    const rTiny = await api2.createRun({ ...cfg, name: 'tiny-n', dataset_id: ds.id, epochs: 2 });
    const events: string[] = [];
    const offT = api2.runEvents(rTiny.id, { epoch: (e) => events.push(`epoch ${e.epoch}`), status: (s) => events.push(s.status) });
    vi.advanceTimersByTime(1500 + 2 * 300 * 1000 + 500);
    offT();
    expect(events.filter((e) => e.startsWith('epoch'))).toEqual(['epoch 1', 'epoch 2']);
    expect(events.indexOf('epoch 2')).toBeLessThan(events.indexOf('completed'));
    expect((await api2.models()).find((x) => x.run_id === rTiny.id)?.classes).toEqual(['a', 'b']);

    const many = await api2.createSyntheticDataset({ name: 'many', images: 10, classes: ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h'], imgsz: 320, seed: 0 });
    const full = await api2.dataset(many.id);
    expect([full.classes.length, full.stats!.class_counts.length]).toEqual([6, 6]);
    const rMany = await api2.createRun({ ...cfg, name: 'many-n', dataset_id: many.id, epochs: 1 });
    vi.advanceTimersByTime(1500 + 700 * 1000);
    const s = await api2.runSamples(rMany.id);
    expect(s.samples.length).toBe(full.splits.val);
    for (const x of s.samples) expect(Number(x.image_id.slice(4))).toBeLessThan(10);

    const [a1, a2] = [mk(), mk()];
    const seedBody = { name: 'seeded', images: 20, classes: ['a', 'b'], imgsz: 320 };
    const c1 = await a1.createSyntheticDataset({ ...seedBody, seed: 1 });
    const c9 = await a1.createSyntheticDataset({ ...seedBody, name: 'nine', seed: 999 });
    await a2.createSyntheticDataset({ ...seedBody, name: 'other', seed: 2 });
    const b1 = await a2.createSyntheticDataset({ ...seedBody, seed: 1 });
    const imgs = (a: MockApi, id: string) => a.datasetImages(id, { limit: 5 }).then((x) => x.images);
    expect(await imgs(a1, c1.id)).not.toEqual(await imgs(a1, c9.id));
    expect((await imgs(a2, b1.id)).map((i) => i.boxes)).toEqual((await imgs(a1, c1.id)).map((i) => i.boxes));
  });

  it('covers curves, class-space predict, error/oom/gpu-unplugged/short-run scenarios, name limits, and issues', async () => {
    const api = mk();
    const p = await api.predict({ kind: 'dataset', dataset_id: 'ds_fasteners', image_id: 'img_000000' }, { model_id: 'm_shapes_n', conf: 0 });
    for (const b of p.boxes) { expect(b.class).toBeLessThan(3); expect(['circle', 'square', 'triangle']).toContain(b.name); }
    await api.deleteDataset('ds_shapes');
    expect((await api.model('m_shapes_n')).classes).toEqual(['circle', 'square', 'triangle']);
    await expect(mk('error').runs()).rejects.toMatchObject({ code: 'network' });

    const prof = {
      id: 'x', name: 'x',
      config: { name: 'x', dataset_id: 'ds_shapes', arch: 'folo-n' as const, epochs: 50, batch: 16, imgsz: 640, device: 'auto' as const, optimizer: 'auto' as const, lr0: 0.01, weights: null, seed: 0, augment: { mosaic: 1, mixup: 0, hsv: [0.015, 0.7, 0.4] as [number, number, number], fliplr: 0.5, scale: 0.5, translate: 0.1, close_mosaic: 10 } },
      classes: 3, classNames: ['a', 'b', 'c'], classEase: [1, 1, 1], stepsPerEpoch: 10, epochSeconds: 1, mapMax: 0.7, tau: 8, imgsPerS: 300,
      createdAt: NOW, startedAt: NOW, device: 'cpu',
    };
    expect(epochAt(prof, 49).val.map50_95).toBeGreaterThan(epochAt(prof, 2).val.map50_95);
    expect(stepAt(prof, 499).loss.total).toBeLessThan(stepAt(prof, 5).loss.total);
    expect([1, 10, 11, 500].map((n) => stepAt(prof, n).epoch)).toEqual([1, 1, 2, 50]);
    expect([epochAt(prof, 0).epoch, progressAt(prof, NOW + 25_000).status, progressAt(prof, NOW + 60_000).status]).toEqual([1, 'running', 'completed']);

    const input = { kind: 'dataset' as const, dataset_id: 'ds_shapes', image_id: '0' };
    const oom = mk('oom');
    await expect(oom.predict(input, { model_id: 'm_shapes_s' })).rejects.toMatchObject({ status: 507, code: 'gpu_out_of_memory' });
    await expect(oom.predictInPage(input, { model_id: 'm_shapes_s' })).resolves.toMatchObject({ model_id: 'm_shapes_s' });
    await expect(oom.predict(input, { model_id: 'm_shapes_n' })).resolves.toMatchObject({ model_id: 'm_shapes_n' });

    const unp = mk('gpu-unplugged');
    expect((await unp.system()).gpus.map((g) => g.ordinal)).toEqual([0, 1]);
    await expect(unp.createRun({ ...(await unp.run('run_c19a')).config, name: 'x', device: 'gpu:1' })).rejects.toMatchObject({ status: 404, code: 'device_not_found' });
    expect((await unp.system()).gpus.map((g) => g.ordinal)).toEqual([0]);

    const short = mk('short-run');
    expect((await short.runs()).map((r) => r.id)).toContain('run_s5q1');
    const { lines } = await short.runLogs('run_s5q1');
    expect(lines[1]).toMatchObject({ level: 'warn', message: expect.stringMatching(/65 optimizer steps \(5 epochs × 13/) });
    expect(lines[2]!.message).toMatch(/warmup takes 39 of the run's 65 optimizer steps/);
    expect(foundWarnings(lines)).toHaveLength(2);

    const fresh = mk();
    for (const r of await fresh.runs()) expect(foundWarnings((await fresh.runLogs(r.id)).lines), r.id).toEqual([]);
    const c = (await fresh.run('run_c19a')).config;
    await expect(fresh.createRun({ ...c, name: 'x'.repeat(65) })).rejects.toMatchObject({ status: 400, code: 'invalid_config' });
    await expect(fresh.createRun({ ...c, name: 'x'.repeat(64) })).resolves.toMatchObject({ name: 'x'.repeat(64) });
    const beforeDs = (await fresh.datasets()).length;
    expect((await fresh.createDataset({ name: 'shapes', path: 'd:\\data\\shapes\\', format: 'auto' })).id).toBe('ds_shapes');
    expect(await fresh.datasets()).toHaveLength(beforeDs);
    const allIssues = await fresh.datasetIssues('ds_shapes_hard', { limit: 1000 });
    const errs = await fresh.datasetIssues('ds_shapes_hard', { severity: 'error' });
    expect([errs.counts, errs.counts?.error]).toEqual([allIssues.counts, 3]);
    expect(errs.issues.every((i) => i.fix?.startsWith('delete line'))).toBe(true);
    expect(allIssues.issues.filter((i) => i.severity === 'info').every((i) => i.fix === undefined)).toBe(true);
  });
});

describe('mock queue, eval reconciliation, throughput, and server contracts', () => {
  it('manages queue moves, promotion, stop/delete, and SSE subscriber safety', async () => {
    const api = mk();
    expect(await places(api)).toEqual({ run_q4n2: 1, run_q7c5: 2 });
    expect((await api.run('run_7d1e')).queue_position).toBeNull();
    expect((await api.system()).features).toEqual(expect.arrayContaining(['queue_control', 'weights_onnx']));

    const [queue, logs] = [[] as { position: number; waiting: number }[], [] as string[]];
    const off = api.runEvents('run_q7c5', { queue: (q) => queue.push(q), log: (l) => logs.push(l.message) });
    expect((await api.moveRun('run_q7c5', { action: 'up' })).queue_position).toBe(1);
    expect(await places(api)).toEqual({ run_q7c5: 1, run_q4n2: 2 });
    vi.advanceTimersByTime(250);
    off();
    expect([logs.length, queue, (await api.runLogs('run_q7c5')).lines.map((l) => l.message)]).toEqual([1, [{ position: 1, waiting: 2 }], logs]);

    const api2 = mk();
    expect(await api2.moveRun('run_q7c5', { action: 'start' })).toMatchObject({ status: 'queued', queue_position: 1 });
    expect((await api2.run('run_7d1e')).status).toBe('running');

    const api3 = mk();
    expect((await api3.run('run_q4n2')).resolved).toBeNull();
    await api3.stopRun('run_7d1e');
    vi.advanceTimersByTime(1300);
    expect((await api3.run('run_q4n2')).queue_position).toBeNull();
    await expect(api3.moveRun('run_q4n2', { action: 'down' })).rejects.toMatchObject({ status: 409, code: 'run_not_queued' });
    vi.advanceTimersByTime(2000);
    expect(await api3.run('run_q4n2')).toMatchObject({ status: 'running', resolved: { optimizer: 'musgd', lr0: 0.01, batch: 32, accumulate: 2 } });
    expect(await places(api3)).toEqual({ run_q7c5: 1 });
    await expect(api3.moveRun('run_31aa', { action: 'up' })).rejects.toMatchObject({ status: 409, code: 'run_not_queued' });
    await expect(api3.moveRun('run_q7c5', { position: 0 })).rejects.toMatchObject({ status: 400, code: 'invalid_body' });

    const api4 = mk();
    expect(await api4.stopRun('run_q4n2')).toMatchObject({ status: 'stopped', queue_position: null, resolved: null });
    expect(await api4.createRun({ ...(await api4.run('run_31aa')).config, name: 'shapes-n-2' })).toMatchObject({ status: 'queued', queue_position: 2 });
    const api5 = mk();
    await api5.deleteRun('run_q4n2');
    expect(await places(api5)).toEqual({ run_q7c5: 1 });
    await expect(api5.run('run_q4n2')).rejects.toMatchObject({ status: 404 });
    await expect(api5.deleteRun('run_7d1e')).rejects.toMatchObject({ status: 409, code: 'run_active' });

    // EventHub idempotent unsubscribe and receiver preservation.
    const hub = new EventHub<(v: string) => void>();
    const got: string[] = [];
    const off1 = hub.subscribe('a', (v) => got.push(`1:${v}`));
    off1();
    const off2 = hub.subscribe('a', (v) => got.push(`2:${v}`));
    off1();
    hub.emit('a', (fn) => fn('ping'));
    off2();
    expect(got).toEqual(['2:ping']);

    const api6 = mk();
    const qLogs: string[] = [];
    const close1 = api6.runEvents('run_q7c5', { log: (l) => qLogs.push(`old:${l.message}`) });
    close1();
    const close2 = api6.runEvents('run_q7c5', { log: (l) => qLogs.push(`new:${l.message}`) });
    close1();
    await api6.moveRun('run_q7c5', { action: 'up' });
    close2();
    expect(qLogs).toHaveLength(1);
    expect(qLogs[0]).toMatch(/^new:/);

    const seen: string[] = [];
    const mkH = (tag: string) => ({ tag, connection(this: { tag: string }, s: 'open' | 'reconnecting') { seen.push(`${this.tag}:${s}`); } });
    const offL = api6.labelEvents((await api6.labelJobs())[0]!.id, mkH('label'));
    const offB = api6.benchEvents((await api6.benches())[0]!.id, mkH('bench'));
    vi.advanceTimersByTime(50);
    offL();
    offB();
    expect(seen).toEqual(['label:open', 'bench:open']);
  });

  it('reconciles operating points, /eval provenance, PR curves, weights/CLI/amp, and throughput/benchmark probes', async () => {
    const api = mk();
    const m = await api.model('m_fast_n');
    const c = m.metrics?.best_f1_conf ?? 0;
    expect(c).toBeGreaterThan(0.1);
    expect(c).toBeLessThan(0.6);
    expect(Math.abs(c * 1000 - Math.round(c * 1000))).toBeLessThan(1e-6);
    expect((await api.modelEval('m_fast_n')).best_f1_conf).toBe(c);
    expect((await api.runMetrics('run_c19a')).epochs.every((e) => typeof e.val.best_f1_conf === 'number')).toBe(true);
    expect([(await api.model('m_coco_s')).metrics?.best_f1_conf, (await api.modelEval('m_coco_s')).best_f1_conf]).toEqual([null, null]);

    expect(await api.modelEval('m_fast_n')).toMatchObject({ dataset_id: 'ds_fasteners', dataset_name: 'fasteners', split: 'val', split_fallback: null, images: 360, confusion_conf: 0.25, confusion_iou: 0.45 });
    const mini = await api.modelEval('m_mini_n');
    expect(mini).toMatchObject({
      dataset_id: 'ds_fasteners_mini', dataset_name: 'fasteners-mini', split: 'train', images: 24,
      split_fallback: { requested: 'val', reason: 'empty_split', message: "dataset 'fasteners-mini' has no val images, so this is its train split (24 images): training-set numbers, not held-out ones" },
    });
    expect(mini.confusion.slice(0, 2).map((r) => r.reduce((a, b) => a + b, 0))).toEqual((await api.dataset('ds_fasteners_mini')).stats!.class_counts);
    const coco = await api.modelEval('m_coco_s');
    for (const k of ['dataset_id', 'dataset_name', 'split', 'split_fallback', 'confusion_conf', 'confusion_iou'] as const) expect(coco[k]).toBeUndefined();

    for (const scenario of ['normal', 'no-throughput'] as const) {
      const a = mk(scenario);
      const models = await a.models();
      expect(models.length).toBeGreaterThan(3);
      for (const mod of models) {
        if (!mod.metrics) continue;
        const ev = await a.modelEval(mod.id);
        expect(ev.per_class).toHaveLength(mod.classes.length);
        expect(Math.abs(mean(ev.per_class.map((x) => x.map50)) - mod.metrics.map50)).toBeLessThan(0.001);
        expect(Math.abs(mean(ev.per_class.map((x) => x.map50_95)) - mod.metrics.map50_95)).toBeLessThan(0.001);
        for (const cl of ev.per_class) {
          const pr = ev.pr[cl.class]!;
          expect(Math.abs(mean(pr.precision) - pr.ap50)).toBeLessThan(0.0001);
          expect(pr.ap50).toBe(cl.map50);
        }
        expect(Math.abs(mean(ev.pr[0]!.recall.map((_, i) => mean(ev.pr.map((p) => p.precision[i]!)))) - mod.metrics.map50)).toBeLessThan(0.001);
      }
    }
    for (const r of await api.runs()) {
      for (const e of (await api.runMetrics(r.id)).epochs) {
        if (!e.val.per_class.length) continue;
        expect(Math.abs(mean(e.val.per_class.map((x) => x.map50)) - e.val.map50)).toBeLessThan(0.001);
        expect(Math.abs(mean(e.val.per_class.map((x) => x.map50_95)) - e.val.map50_95)).toBeLessThan(0.001);
      }
    }

    const baseCfg = (await api.run('run_31aa')).config;
    const ft = { ...baseCfg, name: 'coco-ft', arch: 'folo-s' as const, weights: 'folo-n-coco' };
    expect([(await api.estimateRun(ft)).basis.arch, (await api.createRun(ft)).config.arch]).toEqual(['folo-n', 'folo-n']);
    await expect(api.createRun({ ...ft, weights: 'folo-x-nope' })).rejects.toMatchObject({ status: 404, code: 'model_not_found' });

    expect((await api.system()).features).toContain('run_cli');
    const { cli, argv } = await api.runCli('run_c19a');
    expect([argv.slice(0, 2), argv.join(' ')]).toEqual([['folo', 'train'], cli]);
    await expect(api.runCli('run_nope')).rejects.toMatchObject({ status: 404, code: 'run_not_found' });
    const old = mk('no-throughput');
    expect((await old.system()).features).not.toContain('run_cli');
    await expect(old.runCli('run_c19a')).rejects.toMatchObject({ status: 404 });

    const ftCfg = (await api.run('run_f15c')).config;
    expect([(await api.estimateRun(ftCfg)).close_mosaic, (await api.run('run_f15c')).resolved?.close_mosaic, (await api.estimateRun({ ...ftCfg, epochs: 100 })).close_mosaic]).toEqual([7, 7, 10]);

    const tcOff = mk('tensor-cores-off');
    const ampCfg = { ...baseCfg, name: 'amp', device: 'auto' as const, amp: true };
    const before = (await tcOff.runs()).length;
    await expect(tcOff.createRun(ampCfg)).rejects.toMatchObject({ status: 501, code: 'not_supported', message: (await tcOff.system()).capabilities?.amp.reason });
    expect((await tcOff.runs()).length).toBe(before);
    await expect(api.createRun({ ...ampCfg, device: 'cpu' })).rejects.toMatchObject({ status: 501, code: 'not_supported' });
    await expect(api.estimateRun({ ...ampCfg, device: 'cpu' })).rejects.toMatchObject({ status: 501, code: 'not_supported' });
    await expect(api.createRun(ampCfg)).resolves.toMatchObject({ config: { amp: true } });

    const restarted = mk('amp-refused');
    expect((await restarted.system()).capabilities?.amp.available).toBe(true);
    await expect(restarted.estimateRun(ampCfg)).resolves.toBeTruthy();
    expect((await restarted.system()).capabilities?.amp.available).toBe(true);
    await expect(restarted.createRun(ampCfg)).rejects.toMatchObject({ status: 501, code: 'not_supported' });
    expect((await restarted.system()).capabilities).toMatchObject({ amp: { available: false }, tensor_cores: { available: true, enabled: false } });
    await expect(restarted.createRun({ ...ampCfg, amp: false })).resolves.toMatchObject({ config: { amp: false } });

    // Throughput table, run estimation, and benchmark probes.
    const tpApi = mk();
    const base: TrainConfig = {
      name: 'e', dataset_id: 'ds_shapes', arch: 'folo-n', epochs: 50, batch: 16, imgsz: 640, device: 'auto',
      optimizer: 'auto', lr0: 0.01, weights: null, seed: 0, amp: false,
      augment: { mosaic: 1, mixup: 0, hsv: [0.015, 0.7, 0.4], fliplr: 0.5, scale: 0.5, translate: 0.1, close_mosaic: 10 },
    };
    const t = await tpApi.throughput();
    const firstRef = t.training.findIndex((r) => r.source === 'reference');
    expect(t.training.slice(0, firstRef).every((r) => r.source === 'measured')).toBe(true);
    expect(t.training.slice(firstRef).every((r) => r.source === 'reference' && r.samples === 0 && r.updated === null)).toBe(true);
    expect(t.training.filter((r) => r.device === 'gpu:0' && r.arch === 'folo-n' && r.imgsz === 640 && r.batch === 16 && !r.amp)).toHaveLength(1);
    for (const arch of ['folo-m', 'folo-x'] as const) expect(t.inference.some((r) => r.arch === arch && r.imgsz === 320 && r.device === 'cpu')).toBe(true);

    const e = await tpApi.estimateRun(base);
    expect([e.source, e.confidence, e.basis.exact]).toEqual(['measured', 'high', true]);
    expect(e.est_total_s_high / e.est_total_s).toBeLessThan(1.2);
    expect(e.phases.map((p) => [p.phase, p.epochs])).toEqual([['mosaic', 40], ['close_mosaic', 10]]);
    expect(e.est_total_s).toBeCloseTo(e.startup_s + e.phases.reduce((s, p) => s + p.epochs * p.epoch_s, 0), 0);
    const totalS = (cfg: Partial<TrainConfig>) => tpApi.estimateRun({ ...base, ...cfg }).then((x) => x.est_total_s);
    expect(await totalS({ epochs: 100 })).toBeGreaterThan(e.est_total_s);
    expect(await totalS({ arch: 'folo-l' })).toBeGreaterThan(e.est_total_s);
    expect(await totalS({ imgsz: 320 })).toBeLessThan(e.est_total_s);
    expect(await totalS({ amp: true })).not.toBe(e.est_total_s);
    const b32 = await tpApi.estimateRun({ ...base, batch: 32 });
    expect(b32.basis.exact).toBe(false);
    expect(b32.est_peak_vram_bytes!).toBeGreaterThan(e.est_peak_vram_bytes!);
    const cpu = await tpApi.estimateRun({ ...base, device: 'cpu' });
    expect([cpu.source, cpu.confidence, cpu.est_peak_vram_bytes]).toEqual(['reference', 'low', null]);
    expect(cpu.est_total_s_high / cpu.est_total_s).toBeCloseTo(3);
    await expect(tpApi.estimateRun({ ...base, dataset_id: 'nope' })).rejects.toMatchObject({ code: 'dataset_not_found' });
    await expect(tpApi.estimateRun({ ...base, epochs: 0 })).rejects.toMatchObject({ code: 'invalid_config' });
    await expect(old.estimateRun(base)).rejects.toBeInstanceOf(ApiError);
    expect((await old.system()).features).not.toContain('throughput');
    expect((await tpApi.system()).features).toEqual(expect.arrayContaining(['throughput', 'run_estimate', 'benchmark']));
    expect((await tpApi.benchmark({})).training).toMatchObject({ arch: 'folo-n', imgsz: 320, amp: false, source: 'measured', probes: 1 });
    expect((await tpApi.throughput()).training[0]).toMatchObject({ arch: 'folo-n', imgsz: 320, amp: false, source: 'measured', probes: 1 });
    await expect(tpApi.benchmark({ budget_s: 11 })).rejects.toMatchObject({ code: 'invalid_body' });
    await tpApi.createRun({ ...base, name: 'busy' });
    await expect(tpApi.benchmark({})).rejects.toMatchObject({ status: 409, code: 'run_active' });
  });
});

describe('mock cloud: connections, remote URL validation, lifecycle, termination, and logs', () => {
  const COPYING = 'the run ended on the worker; copying its weights';
  const TERMINATING = 'terminating the instance';

  it('manages providers, offers, remote URL validation, secret redaction, trouble state, and disconnect', async () => {
    const api = mk();
    expect((await api.system()).features).toContain('cloud');
    expect((await api.cloudConnections())[0]).toMatchObject({ id: 'cc_4d2a', status: 'ok' });
    const { offers } = await api.cloudOffers('cc_4d2a');
    expect(offers.map((o) => o.availability)).toEqual(expect.arrayContaining(['none', 'low']));
    const prices = offers.map((o) => o.price_per_hour ?? 0);
    expect(prices).toEqual([...prices].sort((a, b) => a - b));

    expect(await mk('cloud-none').cloudConnections()).toEqual([]);
    const off = mk('cloud-off');
    expect((await off.system()).features).not.toContain('cloud');
    await expect(off.cloudConnections()).rejects.toMatchObject({ status: 404 });
    expect((await off.runs()).some((r) => r.cloud)).toBe(false);

    const cn = mk('cloud-none');
    const err = await cn.connectCloud({ provider: 'runpod', values: { api_key: 'rpa_badkey123' } }).catch((e) => e);
    expect(err).toMatchObject({ status: 422, code: 'cloud_auth_failed' });
    expect(`${err.message} ${err.hint}`).not.toContain('rpa_badkey123');
    await expect(cn.connectCloud({ provider: 'runpod', values: { api_key: ' ' } })).rejects.toMatchObject({ code: 'invalid_body', message: expect.stringContaining('`api_key`') });
    await expect(cn.connectCloud({ provider: 'vast', values: {} })).rejects.toMatchObject({ status: 404, code: 'provider_not_found' });

    for (const url of [
      'http://127.0.0.1:99999', 'http://127.0.0.1:0', 'http://127.0.0.1:', 'http://user:pass@10.0.0.5:7878',
      'http://10.0.0.5:7878?token=abc', 'http://10.0.0.5:7878#top', 'ftp://10.0.0.5:7878', 'http://bad host:7878', 'http://gpu%2Dbox.example.com:7878',
    ]) await expect(cn.connectCloud({ provider: 'remote', name: '', values: { url, token: '' } })).rejects.toMatchObject({ status: 400, code: 'invalid_body' });
    expect(await cn.cloudConnections()).toEqual([]);
    expect(await cn.connectCloud({ provider: 'remote', name: '', values: { url: 'http://127.0.0.1:7878/api%20path', token: '' } })).toMatchObject({ provider: 'remote', account: '127.0.0.1:7878', note: null });
    expect(await cn.connectCloud({ provider: 'remote', name: 'IPv6 Box', values: { url: 'http://[::1]:7878/', token: '' } })).toMatchObject({ provider: 'remote', account: '[::1]:7878', note: null });
    expect((await cn.connectCloud({ provider: 'remote', name: 'Mapped Box', values: { url: 'http://[::ffff:192.168.0.2]:7878', token: '' } })).note).toBeNull();
    for (const url of ['http://gpu.example.com:7878', 'http://172.16.example.com:7878', 'http://169.254.example.com:7878', 'http://10.example.com:7878'])
      expect((await cn.connectCloud({ provider: 'remote', name: url, values: { url, token: '' } })).note).toContain('unencrypted');

    const c2 = await api.connectCloud({ provider: 'runpod', values: { api_key: 'rpa_SECRETxyz9', worker_base_url: '' } });
    expect(c2).toMatchObject({ name: 'RunPod 2', status: 'ok', values: { api_key: '••••xyz9' } });
    expect(JSON.stringify(await api.cloudConnections())).not.toContain('SECRET');
    const remote = await api.connectCloud({ provider: 'remote', name: 'Lab', values: { url: 'http://gpu-box.example.com:7878', token: 'tok_1234' } });
    expect(remote).toMatchObject({ name: 'Lab', account: 'gpu-box.example.com:7878', balance_usd: null, note: expect.stringContaining('unencrypted') });
    expect((await api.cloudOffers(remote.id)).offers).toHaveLength(1);
    const colab = await api.connectCloud({ provider: 'colab', name: 'Ultra', values: { credentials_key: 'ya29.valid_token_9876' } });
    expect(colab).toMatchObject({ provider: 'colab', account: 'Colab Pro+ / AI Ultra', balance_usd: null });
    expect((await api.cloudOffers(colab.id)).offers.every((o) => o.price_per_hour === null)).toBe(true);
    const gcp = await api.connectCloud({ provider: 'gcp', name: 'GCP', values: { project: 'folo-dev', zone: 'us-east1-b', credentials_key: 'ya29.valid_token_9876' } });
    expect(gcp).toMatchObject({ provider: 'gcp', account: 'folo-dev (us-east1-b)', balance_usd: null });
    expect((await api.cloudOffers(gcp.id)).offers.length).toBeGreaterThan(0);

    const trouble = mk('cloud-trouble');
    vi.setSystemTime(NOW + 60_000);
    expect(await trouble.checkCloudConnection('cc_4d2a')).toMatchObject({ status: 'error', error: expect.stringContaining('rejected this API key'), checked: new Date(NOW + 60_000).toISOString() });
    await expect(trouble.cloudOffers('cc_4d2a')).rejects.toMatchObject({ status: 422, code: 'cloud_auth_failed' });
    expect((await trouble.cloudInstances())[0]).toMatchObject({ status: 'terminating', error: expect.stringContaining('rejected this API key'), ended: null });

    await expect(mk('cloud-training').disconnectCloud('cc_4d2a')).rejects.toMatchObject({ status: 409, code: 'connection_in_use', message: expect.stringContaining('folo-run_c7b1-9d03') });
    const idleApi = mk();
    await idleApi.disconnectCloud('cc_4d2a');
    expect(await idleApi.cloudConnections()).toEqual([]);
    await expect(idleApi.disconnectCloud('cc_4d2a')).rejects.toMatchObject({ code: 'connection_not_found' });
  });

  it('simulates all 7 phases, streaming, cost, estimates, stopping, manual termination, and control-plane logs', async () => {
    const api = mk();
    const seeded = await api.run('run_c3d5');
    expect(seeded).toMatchObject({ status: 'completed', device: 'NVIDIA GeForce RTX 4090 (vulkan)', model_id: 'm_shapes_m', cloud: { phase: 'released', provider: 'runpod', instance_id: 'ci_4c1a', progress: null } });
    expect(seeded.cloud!.cost_usd).toBeGreaterThan(0.1);
    const [inst] = await api.cloudInstances();
    expect(inst).toMatchObject({ id: 'ci_4c1a', status: 'terminated', run_id: 'run_c3d5', cost_usd: seeded.cloud!.cost_usd });
    expect(inst!.ended).not.toBeNull();

    const none = RUNPOD_OFFERS.find((o) => o.availability === 'none')!;
    for (const [cfg, err] of [
      [await cloudConfig(api, { offer_id: none.id }), { status: 409, code: 'cloud_refused' }],
      [await cloudConfig(api, { offer_id: 'nope' }), { status: 404, code: 'offer_not_found' }],
      [await cloudConfig(api, { connection_id: 'cc_x' }), { status: 404, code: 'connection_not_found' }],
      [await cloudConfig(api, { max_hours: 0.1 }), { code: 'invalid_config', message: expect.stringContaining('max_hours') }],
      [{ ...(await cloudConfig(api)), device: 'gpu:0' as const }, { code: 'invalid_config', message: expect.stringContaining('device') }],
    ] as const) await expect(api.createRun(cfg)).rejects.toMatchObject(err);

    const est = await api.estimateRun(await cloudConfig(api));
    expect(est).toMatchObject({ device: 'cloud', device_name: 'RTX 4090', source: 'reference', confidence: 'low', cost: { price_per_hour: 0.69, max_usd: 1.38 } });
    expect(est.cost!.est_usd_low).toBeLessThanOrEqual(est.cost!.est_usd);
    expect(est.cost!.est_usd_high).toBeGreaterThanOrEqual(est.cost!.est_usd);
    expect((await api.estimateRun(await cloudConfig(api, { offer_id: none.id }))).cost).toBeDefined();

    const created = await api.createRun(await cloudConfig(api));
    expect(created).toMatchObject({ status: 'queued', queue_position: null, device: '' });
    expect((await api.createRun({ ...(await api.run('run_31aa')).config, name: 'local' })).queue_position).toBe(3);

    const events: RunCloud[] = [];
    const stopStream = api.runEvents(created.id, { cloud: (c) => events.push(c) });
    await vi.advanceTimersByTimeAsync(7000);
    stopStream();
    expect(events.map((e) => e.phase).filter((p, i, a) => a[i - 1] !== p)).toEqual(['booting', 'syncing', 'training']);
    const uploads = events.filter((e) => e.phase === 'syncing');
    expect(uploads.length).toBeGreaterThanOrEqual(2);
    expect(uploads.length).toBeLessThanOrEqual(3);

    const at = async (ms: number) => (vi.setSystemTime(NOW + ms), api.run(created.id));
    const seen: [string, string, string | undefined][] = [];
    for (let ms = 0; ms <= 615_000; ms += 500) {
      const r = await at(ms);
      const ci = (await api.cloudInstances()).find((i) => i.run_id === created.id);
      const key: [string, string, string | undefined] = [r.cloud!.phase, r.status, ci?.status];
      if (JSON.stringify(seen.at(-1)) !== JSON.stringify(key)) seen.push(key);
    }
    expect(seen).toEqual([
      ['provisioning', 'queued', 'launching'], ['booting', 'queued', 'starting'], ['syncing', 'queued', 'running'],
      ['training', 'running', 'running'], ['collecting', 'running', 'running'], ['releasing', 'running', 'terminating'], ['released', 'completed', 'terminated'],
    ]);
    const half = (await at(5000)).cloud!;
    expect(half.progress!.done_bytes / half.progress!.total_bytes).toBeCloseTo(0.5, 2);
    expect(half.deadline).toBe(new Date(NOW + 2 * 3_600_000).toISOString());
    const training = await at(300_000);
    expect([training.device, training.cloud!.synced !== null]).toEqual(['NVIDIA GeForce RTX 4090 (vulkan)', true]);
    expect(training.cloud!.cost_usd).toBeCloseTo((0.69 * 300) / 3600, 2);
    const done = await at(700_000);
    expect(done.cloud!.cost_usd).toBeCloseTo((0.69 * 610) / 3600, 2);
    expect((await at(800_000)).cloud!.cost_usd).toBe(done.cloud!.cost_usd);

    vi.setSystemTime(NOW);
    const msgs = (await api.runLogs('run_c3d5', 5000)).lines.map((l) => l.message);
    const idx = (m: string) => (expect(msgs.filter((x) => x === m), m).toHaveLength(1), msgs.indexOf(m));
    const finalEp = msgs.findIndex((m) => m.startsWith('epoch 100/100'));
    const copied = msgs.findIndex((m) => m.startsWith('copied best.folo and last.folo'));
    expect(finalEp).toBeGreaterThan(idx('upload done; the worker trains'));
    expect(idx(COPYING)).toBeGreaterThan(finalEp);
    expect(idx(COPYING)).toBeLessThan(copied);
    expect(copied).toBeLessThan(idx(TERMINATING));
    expect(idx(TERMINATING)).toBeLessThan(idx('terminated folo-run_c3d5-4c1a'));

    const cStop = await api.createRun(await cloudConfig(api));
    vi.setSystemTime(NOW + 3000);
    expect((await api.stopRun(cStop.id)).status).toBe('stopping');
    expect((await api.run(cStop.id)).cloud!.phase).toBe('releasing');
    vi.setSystemTime(NOW + 6000);
    expect(await api.run(cStop.id)).toMatchObject({ status: 'stopped', started: null, cloud: { phase: 'released' } });
    const stoppedMsgs = (await api.runLogs(cStop.id)).lines.map((l) => l.message);
    expect(stoppedMsgs).not.toContain(COPYING);
    expect(stoppedMsgs).toContain(TERMINATING);

    vi.setSystemTime(NOW);
    const lost = mk('cloud-training');
    expect((await lost.terminateCloudInstance('ci_9d03')).status).toBe('terminating');
    expect(await lost.run('run_c7b1')).toMatchObject({ status: 'failed', error_code: 'cloud_instance_lost', cloud: { phase: 'released' } });
    vi.setSystemTime(NOW + 10_000);
    expect((await lost.cloudInstances()).find((i) => i.id === 'ci_9d03')).toMatchObject({ status: 'terminated' });
    await expect(lost.terminateCloudInstance('ci_x')).rejects.toMatchObject({ status: 404, code: 'instance_not_found' });
    const gone = (await lost.runLogs('run_c7b1')).lines.map((l) => l.message);
    const lostAt = gone.indexOf('instance folo-run_c7b1-9d03 was terminated before the run ended');
    expect(lostAt).toBeGreaterThan(-1);
    expect(gone).not.toContain(COPYING);
    expect(gone).not.toContain('terminated folo-run_c7b1-9d03');
    expect(gone.indexOf(TERMINATING)).toBeGreaterThan(lostAt);
    expect(gone.indexOf(TERMINATING)).toBeGreaterThan(gone.findLastIndex((m) => m.startsWith('epoch ')));

    const apiCol = mk();
    vi.setSystemTime(NOW);
    const col = await apiCol.createRun(await cloudConfig(apiCol));
    vi.setSystemTime(NOW + 606_000 + 1750);
    expect((await apiCol.run(col.id)).cloud!.phase).toBe('collecting');
    const before = (await apiCol.runLogs(col.id, 5000)).lines;
    expect(before.map((l) => l.message)).toContain(COPYING);
    await apiCol.terminateCloudInstance((await apiCol.cloudInstances()).find((i) => i.run_id === col.id)!.id);
    const after = (await apiCol.runLogs(col.id, 5000)).lines;
    for (const ls of [after.map((l) => l.message), mergeLogs(after, before).map((l) => l.message)]) {
      expect(ls.filter((m) => m === COPYING)).toHaveLength(1);
      expect(ls.indexOf(COPYING)).toBeGreaterThan(ls.findIndex((m) => m.startsWith('epoch 10/10')));
      expect(ls.indexOf(TERMINATING)).toBeGreaterThan(ls.indexOf(COPYING));
    }

    const remote: CloudTimeline = {
      connectionId: 'cc_r', provider: 'remote', offer: REMOTE_OFFER, maxHours: 2, instanceId: null,
      instanceName: 'folo-run_r-0001', providerRef: 'r', launchedAt: NOW, provisionMs: 0, bootMs: 2000, syncMs: 2000, uploadBytes: 1000, weightsBytes: 1000,
    };
    const end = trainAt(remote) + 60_000;
    const rLines = cloudLog(remote, end, end + 60_000, 'shapes').map((l) => l.message);
    expect(rLines).toContain(COPYING);
    expect(rLines).not.toContain(TERMINATING);
    expect(rLines.some((m) => m.startsWith('terminated '))).toBe(false);
  });
});
