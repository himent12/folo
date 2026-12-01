import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { scheduleWarnings as foundWarnings } from '../../../routes/run/warnings';
import { image, issues, specs, stats, total } from './datasets';
import { MockApi, type Scenario } from './index';
import { epochAt, progressAt, stepAt } from './runs';
import { EventHub } from './util';

const NOW = Date.parse('2026-11-08T14:30:00Z');
const mk = (s: Scenario = 'normal') => new MockApi(s, 0);
const mean = (xs: number[]) => xs.reduce((a, b) => a + b, 0) / xs.length;
const places = async (api: MockApi) => Object.fromEntries((await api.runs()).filter((r) => r.queue_position != null).map((r) => [r.id, r.queue_position]));

async function idle(api: MockApi) {
  for (const id of ['run_7d1e', 'run_q4n2', 'run_q7c5']) await api.stopRun(id);
  vi.advanceTimersByTime(1300);
}

beforeEach(() => {
  vi.useFakeTimers();
  vi.setSystemTime(NOW);
});
afterEach(() => vi.useRealTimers());

describe('mock datasets & issues', () => {
  it('generates deterministic bounded images, matching stats, and consistent issues', () => {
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
  });
});

describe('mock runs, datasets, and inference', () => {
  it('lists runs newest first with one live run, consistent metrics, streaming, and stop', async () => {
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

    const steps: number[] = [];
    const epochs: number[] = [];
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
  });

  it('handles synthetic datasets, validation limits, seeded images, final epoch order, and samples', async () => {
    const api = mk();
    await idle(api);
    const body = { name: 'n', classes: ['a'], imgsz: 320, seed: 0 };
    for (const [images, status] of [[10.5, 422], [-1, 422], [0, 400], [100_001, 400]] as const)
      await expect(api.createSyntheticDataset({ ...body, images })).rejects.toMatchObject({ status, code: 'invalid_body' });
    for (const images of [1, 100_000]) {
      const ds = await api.createSyntheticDataset({ ...body, name: `n${images}`, images });
      expect(Object.values(ds.splits).reduce((x, y) => x + y, 0)).toBe(images);
    }

    // Final epoch before completed status + model classes preserved.
    const ds = await api.createSyntheticDataset({ name: 'tiny', images: 20, classes: ['a', 'b'], imgsz: 320, seed: 0 });
    const cfg = (await api.run('run_31aa')).config;
    const run = await api.createRun({ ...cfg, name: 'tiny-n', dataset_id: ds.id, epochs: 2 });
    const events: string[] = [];
    const off = api.runEvents(run.id, { epoch: (e) => events.push(`epoch ${e.epoch}`), status: (s) => events.push(s.status) });
    vi.advanceTimersByTime(1500 + 2 * 300 * 1000 + 500);
    off();
    expect(events.filter((e) => e.startsWith('epoch'))).toEqual(['epoch 1', 'epoch 2']);
    expect(events.indexOf('epoch 2')).toBeLessThan(events.indexOf('completed'));
    expect((await api.models()).find((m) => m.run_id === run.id)?.classes).toEqual(['a', 'b']);

    // Synthetic class cap (6) and samples.
    const many = await api.createSyntheticDataset({ name: 'many', images: 10, classes: ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h'], imgsz: 320, seed: 0 });
    const full = await api.dataset(many.id);
    expect([full.classes.length, full.stats!.class_counts.length]).toEqual([6, 6]);
    const rMany = await api.createRun({ ...cfg, name: 'many-n', dataset_id: many.id, epochs: 1 });
    vi.advanceTimersByTime(1500 + 700 * 1000);
    const s = await api.runSamples(rMany.id);
    expect(s.samples.length).toBe(full.splits.val);
    for (const x of s.samples) expect(Number(x.image_id.slice(4))).toBeLessThan(10);

    // Seed determines synthetic images independently of id.
    const a1 = mk();
    const a2 = mk();
    const seedBody = { name: 'seeded', images: 20, classes: ['a', 'b'], imgsz: 320 };
    const c1 = await a1.createSyntheticDataset({ ...seedBody, seed: 1 });
    const c9 = await a1.createSyntheticDataset({ ...seedBody, name: 'nine', seed: 999 });
    await a2.createSyntheticDataset({ ...seedBody, name: 'other', seed: 2 });
    const b1 = await a2.createSyntheticDataset({ ...seedBody, seed: 1 });
    const imgs = (a: MockApi, id: string) => a.datasetImages(id, { limit: 5 }).then((x) => x.images);
    expect(await imgs(a1, c1.id)).not.toEqual(await imgs(a1, c9.id));
    expect((await imgs(a2, b1.id)).map((i) => i.boxes)).toEqual((await imgs(a1, c1.id)).map((i) => i.boxes));
  });

  it('produces plausible curves, predicts in model class space, preserves classes on delete, and fails in error scenario', async () => {
    const api = mk();
    const p = await api.predict({ kind: 'dataset', dataset_id: 'ds_fasteners', image_id: 'img_000000' }, { model_id: 'm_shapes_n', conf: 0 });
    for (const b of p.boxes) {
      expect(b.class).toBeLessThan(3);
      expect(['circle', 'square', 'triangle']).toContain(b.name);
    }
    await api.deleteDataset('ds_shapes');
    expect((await api.model('m_shapes_n')).classes).toEqual(['circle', 'square', 'triangle']);
    await expect(mk('error').runs()).rejects.toMatchObject({ code: 'network' });

    const prof = {
      id: 'x', name: 'x',
      config: {
        name: 'x', dataset_id: 'ds_shapes', arch: 'folo-n' as const, epochs: 50, batch: 16, imgsz: 640, device: 'auto' as const,
        optimizer: 'auto' as const, lr0: 0.01, weights: null, seed: 0,
        augment: { mosaic: 1, mixup: 0, hsv: [0.015, 0.7, 0.4] as [number, number, number], fliplr: 0.5, scale: 0.5, translate: 0.1, close_mosaic: 10 },
      },
      classes: 3, classNames: ['a', 'b', 'c'], classEase: [1, 1, 1], stepsPerEpoch: 10, epochSeconds: 1, mapMax: 0.7, tau: 8, imgsPerS: 300,
      createdAt: NOW, startedAt: NOW, device: 'cpu',
    };
    expect(epochAt(prof, 49).val.map50_95).toBeGreaterThan(epochAt(prof, 2).val.map50_95);
    expect(stepAt(prof, 499).loss.total).toBeLessThan(stepAt(prof, 5).loss.total);
    expect([1, 10, 11, 500].map((n) => stepAt(prof, n).epoch)).toEqual([1, 1, 2, 50]);
    expect([epochAt(prof, 0).epoch, progressAt(prof, NOW + 25_000).status, progressAt(prof, NOW + 60_000).status]).toEqual([1, 'running', 'completed']);
  });

  it('covers oom, gpu-unplugged, short-run warnings, name limits, deduped datasets, and issue counts', async () => {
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

    const api = mk();
    for (const r of await api.runs()) expect(foundWarnings((await api.runLogs(r.id)).lines), r.id).toEqual([]);
    const c = (await api.run('run_c19a')).config;
    await expect(api.createRun({ ...c, name: 'x'.repeat(65) })).rejects.toMatchObject({ status: 400, code: 'invalid_config' });
    await expect(api.createRun({ ...c, name: 'x'.repeat(64) })).resolves.toMatchObject({ name: 'x'.repeat(64) });
    const beforeDs = (await api.datasets()).length;
    expect((await api.createDataset({ name: 'shapes', path: 'd:\\data\\shapes\\', format: 'auto' })).id).toBe('ds_shapes');
    expect(await api.datasets()).toHaveLength(beforeDs);
    const allIssues = await api.datasetIssues('ds_shapes_hard', { limit: 1000 });
    const errs = await api.datasetIssues('ds_shapes_hard', { severity: 'error' });
    expect([errs.counts, errs.counts?.error]).toEqual([allIssues.counts, 3]);
    expect(errs.issues.every((i) => i.fix?.startsWith('delete line'))).toBe(true);
    expect(allIssues.issues.filter((i) => i.severity === 'info').every((i) => i.fix === undefined)).toBe(true);
  });
});

describe('mock queue, operating point, metrics reconciliation, and server contracts', () => {
  it('manages queue order, move logs/SSE, slot promotion, stop while waiting, and deletion', async () => {
    const api = mk();
    expect(await places(api)).toEqual({ run_q4n2: 1, run_q7c5: 2 });
    expect((await api.run('run_7d1e')).queue_position).toBeNull();
    expect((await api.system()).features).toEqual(expect.arrayContaining(['queue_control', 'weights_onnx']));

    const queue: { position: number; waiting: number }[] = [];
    const logs: string[] = [];
    const off = api.runEvents('run_q7c5', { queue: (q) => queue.push(q), log: (l) => logs.push(l.message) });
    expect((await api.moveRun('run_q7c5', { action: 'up' })).queue_position).toBe(1);
    expect(await places(api)).toEqual({ run_q7c5: 1, run_q4n2: 2 });
    vi.advanceTimersByTime(250);
    off();
    expect(logs).toHaveLength(1);
    expect([queue, (await api.runLogs('run_q7c5')).lines.map((l) => l.message)]).toEqual([[{ position: 1, waiting: 2 }], logs]);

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
  });

  it('reconciles operating points, /eval provenance, class means, and PR curves across scenarios', async () => {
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
        const all = mean(ev.pr[0]!.recall.map((_, i) => mean(ev.pr.map((p) => p.precision[i]!))));
        expect(Math.abs(all - mod.metrics.map50)).toBeLessThan(0.001);
      }
    }
    for (const r of await api.runs()) {
      for (const e of (await api.runMetrics(r.id)).epochs) {
        if (!e.val.per_class.length) continue;
        expect(Math.abs(mean(e.val.per_class.map((x) => x.map50)) - e.val.map50)).toBeLessThan(0.001);
        expect(Math.abs(mean(e.val.per_class.map((x) => x.map50_95)) - e.val.map50_95)).toBeLessThan(0.001);
      }
    }
  });

  it('enforces weight arch override, run_cli, close_mosaic cap, amp refusal, and remote URL checks', async () => {
    const api = mk();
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

    const cn = mk('cloud-none');
    for (const url of [
      'http://127.0.0.1:99999', 'http://127.0.0.1:0', 'http://127.0.0.1:', 'http://user:pass@10.0.0.5:7878',
      'http://10.0.0.5:7878?token=abc', 'http://10.0.0.5:7878#top', 'ftp://10.0.0.5:7878', 'http://bad host:7878', 'http://gpu%2Dbox.example.com:7878',
    ]) {
      await expect(cn.connectCloud({ provider: 'remote', name: '', values: { url, token: '' } })).rejects.toMatchObject({ status: 400, code: 'invalid_body' });
    }
    expect(await cn.cloudConnections()).toEqual([]);
    expect(await cn.connectCloud({ provider: 'remote', name: '', values: { url: 'http://127.0.0.1:7878/api%20path', token: '' } })).toMatchObject({ provider: 'remote', account: '127.0.0.1:7878', note: null });
    expect(await cn.connectCloud({ provider: 'remote', name: 'IPv6 Box', values: { url: 'http://[::1]:7878/', token: '' } })).toMatchObject({ provider: 'remote', account: '[::1]:7878', note: null });
    expect((await cn.connectCloud({ provider: 'remote', name: 'Mapped Box', values: { url: 'http://[::ffff:192.168.0.2]:7878', token: '' } })).note).toBeNull();
    for (const url of ['http://gpu.example.com:7878', 'http://172.16.example.com:7878', 'http://169.254.example.com:7878', 'http://10.example.com:7878'])
      expect((await cn.connectCloud({ provider: 'remote', name: url, values: { url, token: '' } })).note).toContain('unencrypted');
  });

  it('keeps replacement SSE subscribers after closing an old subscription twice and preserves connection receiver', async () => {
    const hub = new EventHub<(v: string) => void>();
    const got: string[] = [];
    const off1 = hub.subscribe('a', (v) => got.push(`1:${v}`));
    off1();
    const off2 = hub.subscribe('a', (v) => got.push(`2:${v}`));
    off1();
    hub.emit('a', (fn) => fn('ping'));
    off2();
    expect(got).toEqual(['2:ping']);

    const api = mk();
    const logs: string[] = [];
    const close1 = api.runEvents('run_q7c5', { log: (l) => logs.push(`old:${l.message}`) });
    close1();
    const close2 = api.runEvents('run_q7c5', { log: (l) => logs.push(`new:${l.message}`) });
    close1();
    await api.moveRun('run_q7c5', { action: 'up' });
    close2();
    expect(logs).toHaveLength(1);
    expect(logs[0]).toMatch(/^new:/);

    const seen: string[] = [];
    const mkHandler = (tag: string) => ({
      tag,
      connection(this: { tag: string }, s: 'open' | 'reconnecting') { seen.push(`${this.tag}:${s}`); },
    });
    const offLabel = api.labelEvents((await api.labelJobs())[0]!.id, mkHandler('label'));
    const offBench = api.benchEvents((await api.benches())[0]!.id, mkHandler('bench'));
    vi.advanceTimersByTime(50);
    offLabel();
    offBench();
    expect(seen).toEqual(['label:open', 'bench:open']);
  });
});
