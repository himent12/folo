// MockApi tests: datasets, issues, synthEvaluation, runs, queue, throughput/estimation, cloud lifecycle, and SSE hubs.
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { scheduleWarnings as foundWarnings } from '../../../routes/run/warnings';
import { ApiError } from '../client';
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
  it('generates deterministic bounded images, matching stats/issues, and monotone PR/confusion matrices', () => {
    expect(image(specs[0]!, 42)).toEqual(image(specs[0]!, 42));
    expect(image(specs[0]!, 42)).not.toEqual(image(specs[0]!, 43));
    for (const s of specs) {
      for (let i = 0; i < 40; i++) for (const b of image(s, i).boxes) expect(b.x1 >= 0 && b.y1 >= 0 && b.x2 <= s.width && b.y2 <= s.height && b.x2 > b.x1 && b.class < s.classes.length).toBe(true);
      const st = stats(s), list = issues(s);
      expect([st.class_counts.reduce((a, b) => a + b, 0), st.boxes_per_image_hist.counts.reduce((a, b) => a + b, 0), list.filter((i) => i.severity === 'error').length, list.filter((i) => i.kind === 'empty_image').length])
        .toEqual([st.boxes, total(s), st.broken_labels, st.empty_images]);
    }
    const classes = ['bolt', 'nut', 'washer', 'screw', 'spring', 'rivet', 'pin', 'bearing'];
    const metrics = { map50: 0.78, map50_95: 0.6, precision: 0.82, recall: 0.74 };
    const ev = synthEvaluation({ seed: 'm_test', classes, metrics });
    expect(synthEvaluation({ seed: 'm_test', classes, metrics })).toEqual(ev);
    ev.curves.forEach((curve, c) => {
      for (let i = 1; i < curve.length; i++) expect(curve[i]!.x >= curve[i - 1]!.x && curve[i]!.y <= curve[i - 1]!.y).toBe(true);
      expect(area(curve)).toBeCloseTo(ev.perClass[c]!.ap50, 1);
    });
    expect(Math.abs(mean(ev.perClass.map((c) => c.ap50)) - metrics.map50)).toBeLessThan(0.001);
    expect([ev.confusion.length, ev.confusion[classes.length]![classes.length]]).toEqual([classes.length + 1, 0]);
  });
});

describe('mock runs, datasets, scenarios, queue, and throughput', () => {
  it('lists runs, streams steps/epochs, handles synthetic datasets, scenarios, and curves', async () => {
    const api = mk(), runs = await api.runs();
    expect(runs.map((r) => r.created)).toEqual([...runs.map((r) => r.created)].sort().reverse());
    expect(runs.filter((r) => r.status === 'running')).toHaveLength(1);

    const [steps, epochs] = [[] as number[], [] as number[]];
    const off = api.runEvents('run_7d1e', { step: (s) => steps.push(s.step), epoch: (e) => epochs.push(e.epoch) });
    vi.advanceTimersByTime(7000); off();
    expect([steps.length > 50, epochs.length >= 1]).toEqual([true, true]);
    expect((await api.stopRun('run_7d1e')).status).toBe('stopping');
    vi.advanceTimersByTime(2000); expect((await api.run('run_7d1e')).status).toBe('stopped');

    const api2 = mk(); await idle(api2);
    const body = { name: 'n', classes: ['a'], imgsz: 320, seed: 0 };
    for (const [images, status] of [[10.5, 422], [0, 400], [100_001, 400]] as const)
      await expect(api2.createSyntheticDataset({ ...body, images })).rejects.toMatchObject({ status, code: 'invalid_body' });
    const ds = await api2.createSyntheticDataset({ name: 'tiny', images: 20, classes: ['a', 'b'], imgsz: 320, seed: 0 });
    const cfg = (await api2.run('run_31aa')).config;
    const rTiny = await api2.createRun({ ...cfg, name: 'tiny-n', dataset_id: ds.id, epochs: 2 });
    const evs: string[] = [];
    const offT = api2.runEvents(rTiny.id, { epoch: (e) => evs.push(`epoch ${e.epoch}`), status: (s) => evs.push(s.status) });
    vi.advanceTimersByTime(1500 + 2 * 300 * 1000 + 500); offT();
    expect(evs.filter((e) => e.startsWith('epoch'))).toEqual(['epoch 1', 'epoch 2']);
    expect((await api2.models()).find((x) => x.run_id === rTiny.id)?.classes).toEqual(['a', 'b']);

    const p = await api.predict({ kind: 'dataset', dataset_id: 'ds_fasteners', image_id: 'img_000000' }, { model_id: 'm_shapes_n', conf: 0 });
    for (const b of p.boxes) expect(['circle', 'square', 'triangle']).toContain(b.name);
    await expect(mk('error').runs()).rejects.toMatchObject({ code: 'network' });

    const prof = { id: 'x', name: 'x', config: { ...cfg, epochs: 50 }, classes: 3, classNames: ['a', 'b', 'c'], classEase: [1, 1, 1], stepsPerEpoch: 10, epochSeconds: 1, mapMax: 0.7, tau: 8, imgsPerS: 300, createdAt: NOW, startedAt: NOW, device: 'cpu' };
    expect(epochAt(prof, 49).val.map50_95).toBeGreaterThan(epochAt(prof, 2).val.map50_95);
    expect(stepAt(prof, 499).loss.total).toBeLessThan(stepAt(prof, 5).loss.total);
    expect([progressAt(prof, NOW + 25_000).status, progressAt(prof, NOW + 60_000).status]).toEqual(['running', 'completed']);

    const oom = mk('oom'), inp = { kind: 'dataset' as const, dataset_id: 'ds_shapes', image_id: '0' };
    await expect(oom.predict(inp, { model_id: 'm_shapes_s' })).rejects.toMatchObject({ status: 507, code: 'gpu_out_of_memory' });
    await expect(oom.predictInPage(inp, { model_id: 'm_shapes_s' })).resolves.toMatchObject({ model_id: 'm_shapes_s' });

    const unp = mk('gpu-unplugged');
    await expect(unp.createRun({ ...(await unp.run('run_c19a')).config, name: 'x', device: 'gpu:1' })).rejects.toMatchObject({ status: 404, code: 'device_not_found' });
    expect((await unp.system()).gpus.map((g) => g.ordinal)).toEqual([0]);
    expect(foundWarnings((await mk('short-run').runLogs('run_s5q1')).lines)).toHaveLength(2);
  });

  it('manages queue moves, promotion, delete, EventHub safety, eval provenance, CLI, amp, and throughput probes', async () => {
    const api = mk();
    expect(await places(api)).toEqual({ run_q4n2: 1, run_q7c5: 2 });
    const qLogs: string[] = [];
    const off = api.runEvents('run_q7c5', { log: (l) => qLogs.push(l.message) });
    expect((await api.moveRun('run_q7c5', { action: 'up' })).queue_position).toBe(1);
    vi.advanceTimersByTime(250); off(); expect(qLogs).toHaveLength(1);
    await api.stopRun('run_7d1e'); vi.advanceTimersByTime(1300); await api.run('run_q7c5'); vi.advanceTimersByTime(2000);
    expect(await api.run('run_q7c5')).toMatchObject({ status: 'running' });
    await expect(api.deleteRun('run_q7c5')).rejects.toMatchObject({ status: 409, code: 'run_active' });
    await api.deleteRun('run_q4n2'); await expect(api.run('run_q4n2')).rejects.toMatchObject({ status: 404 });

    const hub = new EventHub<(v: string) => void>(), got: string[] = [];
    const off1 = hub.subscribe('a', (v) => got.push(`1:${v}`)); off1();
    const off2 = hub.subscribe('a', (v) => got.push(`2:${v}`)); off1();
    hub.emit('a', (fn) => fn('ping')); off2(); expect(got).toEqual(['2:ping']);

    // Eval provenance, PR curves, CLI, amp refusals, throughput/estimate/benchmark.
    const a2 = mk();
    expect(await a2.modelEval('m_fast_n')).toMatchObject({ dataset_id: 'ds_fasteners', split: 'val', split_fallback: null, images: 360 });
    expect(await a2.modelEval('m_mini_n')).toMatchObject({ split: 'train', split_fallback: { requested: 'val', reason: 'empty_split' } });
    const { cli, argv } = await a2.runCli('run_c19a');
    expect([argv.slice(0, 2), argv.join(' ')]).toEqual([['folo', 'train'], cli]);

    const baseCfg = (await a2.run('run_31aa')).config;
    const ampCfg = { ...baseCfg, name: 'amp', device: 'auto' as const, amp: true };
    await expect(mk('tensor-cores-off').createRun(ampCfg)).rejects.toMatchObject({ status: 501, code: 'not_supported' });
    const restarted = mk('amp-refused');
    await expect(restarted.createRun(ampCfg)).rejects.toMatchObject({ status: 501, code: 'not_supported' });
    expect((await restarted.system()).capabilities?.amp.available).toBe(false);

    const t = await a2.throughput(), e = await a2.estimateRun({ ...baseCfg, name: 'e', dataset_id: 'ds_shapes', arch: 'folo-n', epochs: 50, batch: 16, imgsz: 640, amp: false });
    expect([t.training[0]!.source, e.source, e.confidence, e.basis.exact]).toEqual(['measured', 'measured', 'high', true]);
    const cpu = await a2.estimateRun({ ...baseCfg, device: 'cpu' });
    expect([cpu.source, cpu.confidence, cpu.est_peak_vram_bytes]).toEqual(['reference', 'low', null]);
    expect((await a2.benchmark({})).training).toMatchObject({ arch: 'folo-n', imgsz: 320, source: 'measured', probes: 1 });
    const old = mk('no-throughput');
    await expect(old.estimateRun(baseCfg)).rejects.toBeInstanceOf(ApiError);
    await expect(old.runCli('run_c19a')).rejects.toMatchObject({ status: 404 });
  });
});

describe('mock cloud: connections, remote URLs, lifecycle, termination, and logs', () => {
  const COPYING = 'the run ended on the worker; copying its weights';
  const TERMINATING = 'terminating the instance';

  it('manages providers, offers, remote URL validation, redaction, trouble state, and disconnect', async () => {
    const api = mk();
    expect((await api.cloudConnections())[0]).toMatchObject({ id: 'cc_4d2a', status: 'ok' });
    const { offers } = await api.cloudOffers('cc_4d2a');
    expect(offers.map((o) => o.price_per_hour ?? 0)).toEqual([...offers.map((o) => o.price_per_hour ?? 0)].sort((a, b) => a - b));
    await expect(mk('cloud-off').cloudConnections()).rejects.toMatchObject({ status: 404 });

    const cn = mk('cloud-none');
    const err = await cn.connectCloud({ provider: 'runpod', values: { api_key: 'rpa_badkey123' } }).catch((e) => e);
    expect(err).toMatchObject({ status: 422, code: 'cloud_auth_failed' });
    expect(`${err.message} ${err.hint}`).not.toContain('rpa_badkey123');
    for (const url of ['http://127.0.0.1:99999', 'http://user:pass@10.0.0.5:7878', 'ftp://10.0.0.5:7878', 'http://10.0.0.5:7878?q=1'])
      await expect(cn.connectCloud({ provider: 'remote', name: '', values: { url, token: '' } })).rejects.toMatchObject({ status: 400, code: 'invalid_body' });
    expect(await cn.connectCloud({ provider: 'remote', name: '', values: { url: 'http://[::1]:7878/', token: '' } })).toMatchObject({ account: '[::1]:7878', note: null });
    expect((await cn.connectCloud({ provider: 'remote', name: 'Ext', values: { url: 'http://gpu.example.com:7878', token: '' } })).note).toContain('unencrypted');

    const c2 = await api.connectCloud({ provider: 'runpod', values: { api_key: 'rpa_SECRETxyz9' } });
    expect(c2).toMatchObject({ status: 'ok', values: { api_key: '••••xyz9' } });
    expect(JSON.stringify(await api.cloudConnections())).not.toContain('SECRET');
    expect((await api.connectCloud({ provider: 'colab', name: 'Ultra', values: { credentials_key: 'ya29.valid_token_9876' } })).provider).toBe('colab');
    expect((await api.connectCloud({ provider: 'gcp', name: 'GCP', values: { project: 'folo-dev', zone: 'us-east1-b', credentials_key: 'ya29.valid_token_9876' } })).provider).toBe('gcp');

    await expect(mk('cloud-trouble').cloudOffers('cc_4d2a')).rejects.toMatchObject({ status: 422, code: 'cloud_auth_failed' });
    await expect(mk('cloud-training').disconnectCloud('cc_4d2a')).rejects.toMatchObject({ status: 409, code: 'connection_in_use' });
    const idleApi = mk(); await idleApi.disconnectCloud('cc_4d2a'); expect(await idleApi.cloudConnections()).toEqual([]);
  });

  it('simulates all 7 cloud phases, cost, stopping, termination, and control-plane logs', async () => {
    const api = mk();
    const none = RUNPOD_OFFERS.find((o) => o.availability === 'none')!;
    for (const [cfg, err] of [
      [await cloudConfig(api, { offer_id: none.id }), { status: 409, code: 'cloud_refused' }],
      [await cloudConfig(api, { max_hours: 0.1 }), { code: 'invalid_config' }],
      [{ ...(await cloudConfig(api)), device: 'gpu:0' as const }, { code: 'invalid_config' }],
    ] as const) await expect(api.createRun(cfg)).rejects.toMatchObject(err);

    const est = await api.estimateRun(await cloudConfig(api));
    expect(est).toMatchObject({ device: 'cloud', device_name: 'RTX 4090', cost: { price_per_hour: 0.69, max_usd: 1.38 } });

    const created = await api.createRun(await cloudConfig(api));
    const events: RunCloud[] = [];
    const stopStream = api.runEvents(created.id, { cloud: (c) => events.push(c) });
    await vi.advanceTimersByTimeAsync(7000); stopStream();
    expect(events.map((e) => e.phase).filter((p, i, a) => a[i - 1] !== p)).toEqual(['booting', 'syncing', 'training']);

    const seen: [string, string, string | undefined][] = [];
    for (let ms = 0; ms <= 615_000; ms += 1000) {
      vi.setSystemTime(NOW + ms);
      const r = await api.run(created.id), ci = (await api.cloudInstances()).find((i) => i.run_id === created.id);
      const key: [string, string, string | undefined] = [r.cloud!.phase, r.status, ci?.status];
      if (JSON.stringify(seen.at(-1)) !== JSON.stringify(key)) seen.push(key);
    }
    expect(seen).toEqual([
      ['provisioning', 'queued', 'launching'], ['booting', 'queued', 'starting'], ['syncing', 'queued', 'running'],
      ['training', 'running', 'running'], ['collecting', 'running', 'running'], ['releasing', 'running', 'terminating'], ['released', 'completed', 'terminated'],
    ]);

    vi.setSystemTime(NOW);
    const msgs = (await api.runLogs('run_c3d5', 5000)).lines.map((l) => l.message);
    expect(msgs.indexOf(COPYING)).toBeGreaterThan(msgs.findIndex((m) => m.startsWith('epoch 100/100')));
    expect(msgs.indexOf(TERMINATING)).toBeGreaterThan(msgs.indexOf(COPYING));

    const cStop = await api.createRun(await cloudConfig(api));
    vi.setSystemTime(NOW + 3000); expect((await api.stopRun(cStop.id)).status).toBe('stopping');
    vi.setSystemTime(NOW + 6000); expect(await api.run(cStop.id)).toMatchObject({ status: 'stopped', cloud: { phase: 'released' } });

    vi.setSystemTime(NOW);
    const lost = mk('cloud-training');
    expect((await lost.terminateCloudInstance('ci_9d03')).status).toBe('terminating');
    expect(await lost.run('run_c7b1')).toMatchObject({ status: 'failed', error_code: 'cloud_instance_lost', cloud: { phase: 'released' } });

    const remote: CloudTimeline = { connectionId: 'cc_r', provider: 'remote', offer: REMOTE_OFFER, maxHours: 2, instanceId: null, instanceName: 'folo-run_r-0001', providerRef: 'r', launchedAt: NOW, provisionMs: 0, bootMs: 2000, syncMs: 2000, uploadBytes: 1000, weightsBytes: 1000 };
    const end = trainAt(remote) + 60_000, rLines = cloudLog(remote, end, end + 60_000, 'shapes').map((l) => l.message);
    expect([rLines.includes(COPYING), rLines.includes(TERMINATING)]).toEqual([true, false]);
  });
});
