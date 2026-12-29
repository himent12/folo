// MockApi tests: datasets, runs, queue, throughput, cloud, world models, vision benchmarks, and agent labeling.
import { afterEach, beforeEach, describe, expect, expectTypeOf, it, vi } from 'vitest';
import { scheduleWarnings as foundWarnings } from '../../../routes/run/warnings';
import { AXES, AXIS_WEIGHT, rankEntries } from '../../bench/rules';
import { conditionRetention, expectedCalibrationError, histogramMeanIou, labelOperatingPoint, localizationAxis, readiness, retention, robustnessAxis, scoreTotal } from '../../bench/score';
import { boxRevision } from '../../label';
import { ApiError, type Api } from '../client';
import { teardownApi } from '../testHelpers.testing';
import { FEATURE_WORLD_MODELS, type BenchEntry, type BenchImage, type BenchResult, type LabelEventMap, type LabelImagesAdded, type LabelJob, type RunCloud, type StartLabeling, type TrainConfig } from '../types';
import { OPEN_BOXES_MAX, setOpenBoxesMax } from './bench';
import { designPlan } from './benchCatalog';
import { cloudLog, REMOTE_OFFER, RTX_4090, RUNPOD_OFFERS, trainAt, type CloudTimeline } from './cloud';
import { area, image, issues, specs, stats, synthEvaluation, total } from './datasets';
import { MockApi, type Scenario } from './index';
import { BATCH_MS } from './label';
import { planMockLabelSplit, type SplitCandidateImage } from './labelSplit';
import { conditionBoxes, distanceScale } from './render';
import { epochAt, progressAt, stepAt } from './runs';
import { EventHub } from './util';

const NOW = Date.parse('2026-11-08T14:30:00Z');
const mk = (s: Scenario = 'normal') => new MockApi(s, 0);
const mean = (xs: number[]) => xs.reduce((a, b) => a + b, 0) / xs.length;
const places = async (api: MockApi) => Object.fromEntries((await api.runs()).filter((r) => r.queue_position != null).map((r) => [r.id, r.queue_position]));
const idle = async (api: MockApi) => { for (const id of ['run_7d1e', 'run_q4n2', 'run_q7c5']) await api.stopRun(id); vi.advanceTimersByTime(1300); };
const cloudConfig = async (api: MockApi, extra: Partial<TrainConfig['compute']> = {}): Promise<TrainConfig> =>
  ({ ...(await api.run('run_31aa')).config, name: 'shapes-cloud', epochs: 10, device: 'auto', compute: { connection_id: 'cc_4d2a', offer_id: RTX_4090.id, max_hours: 2, ...extra } });

beforeEach(() => { vi.useFakeTimers(); vi.setSystemTime(NOW); });
afterEach(teardownApi);

describe('mock datasets, runs, queue, throughput, cloud & world models', () => {
  it('generates deterministic datasets/issues/synthEvaluation, streams runs, handles scenarios/queue/EventHub/eval/throughput', async () => {
    expect(image(specs[0]!, 42)).toEqual(image(specs[0]!, 42));
    expect(image(specs[0]!, 42)).not.toEqual(image(specs[0]!, 43));
    for (const s of specs) {
      for (let i = 0; i < 40; i++) for (const b of image(s, i).boxes) expect(b.x1 >= 0 && b.y1 >= 0 && b.x2 <= s.width && b.y2 <= s.height && b.x2 > b.x1 && b.class < s.classes.length).toBe(true);
      const st = stats(s), list = issues(s);
      expect([st.class_counts.reduce((a, b) => a + b, 0), st.boxes_per_image_hist.counts.reduce((a, b) => a + b, 0), list.filter((i) => i.severity === 'error').length, list.filter((i) => i.kind === 'empty_image').length])
        .toEqual([st.boxes, total(s), st.broken_labels, st.empty_images]);
    }
    const classes = ['bolt', 'nut', 'washer', 'screw', 'spring', 'rivet', 'pin', 'bearing'], metrics = { map50: 0.78, map50_95: 0.6, precision: 0.82, recall: 0.74 };
    const ev = synthEvaluation({ seed: 'm_test', classes, metrics });
    expect(synthEvaluation({ seed: 'm_test', classes, metrics })).toEqual(ev);
    ev.curves.forEach((curve, c) => { for (let i = 1; i < curve.length; i++) expect(curve[i]!.x >= curve[i - 1]!.x && curve[i]!.y <= curve[i - 1]!.y).toBe(true); expect(area(curve)).toBeCloseTo(ev.perClass[c]!.ap50, 1); });
    expect([Math.abs(mean(ev.perClass.map((c) => c.ap50)) - metrics.map50) < 0.001, ev.confusion.length, ev.confusion[classes.length]![classes.length]]).toEqual([true, classes.length + 1, 0]);

    const api = mk(), runs = await api.runs();
    expect([runs.map((r) => r.created), runs.filter((r) => r.status === 'running').length]).toEqual([[...runs.map((r) => r.created)].sort().reverse(), 1]);
    const [steps, epochs] = [[] as number[], [] as number[]];
    const off = api.runEvents('run_7d1e', { step: (s) => steps.push(s.step), epoch: (e) => epochs.push(e.epoch) });
    vi.advanceTimersByTime(7000); off(); expect([steps.length > 50, epochs.length >= 1]).toEqual([true, true]);
    expect((await api.stopRun('run_7d1e')).status).toBe('stopping'); vi.advanceTimersByTime(2000); expect((await api.run('run_7d1e')).status).toBe('stopped');

    const api2 = mk(); await idle(api2);
    const body = { name: 'n', classes: ['a'], imgsz: 320, seed: 0 };
    for (const [images, status] of [[10.5, 422], [0, 400], [100_001, 400]] as const) await expect(api2.createSyntheticDataset({ ...body, images })).rejects.toMatchObject({ status, code: 'invalid_body' });
    const ds = await api2.createSyntheticDataset({ name: 'tiny', images: 20, classes: ['a', 'b'], imgsz: 320, seed: 0 }), cfg = (await api2.run('run_31aa')).config;
    const rTiny = await api2.createRun({ ...cfg, name: 'tiny-n', dataset_id: ds.id, epochs: 2 }), evs: string[] = [];
    const offT = api2.runEvents(rTiny.id, { epoch: (e) => evs.push(`epoch ${e.epoch}`), status: (s) => evs.push(s.status) });
    vi.advanceTimersByTime(1500 + 2 * 300 * 1000 + 500); offT();
    expect([evs.filter((e) => e.startsWith('epoch')), (await api2.models()).find((x) => x.run_id === rTiny.id)?.classes]).toEqual([['epoch 1', 'epoch 2'], ['a', 'b']]);

    for (const b of (await api.predict({ kind: 'dataset', dataset_id: 'ds_fasteners', image_id: 'img_000000' }, { model_id: 'm_shapes_n', conf: 0 })).boxes) expect(['circle', 'square', 'triangle']).toContain(b.name);
    await expect(mk('error').runs()).rejects.toMatchObject({ code: 'network' });
    const prof = { id: 'x', name: 'x', config: { ...cfg, epochs: 50 }, classes: 3, classNames: ['a', 'b', 'c'], classEase: [1, 1, 1], stepsPerEpoch: 10, epochSeconds: 1, mapMax: 0.7, tau: 8, imgsPerS: 300, createdAt: NOW, startedAt: NOW, device: 'cpu' };
    expect([epochAt(prof, 49).val.map50_95 > epochAt(prof, 2).val.map50_95, stepAt(prof, 499).loss.total < stepAt(prof, 5).loss.total, progressAt(prof, NOW + 25_000).status, progressAt(prof, NOW + 60_000).status]).toEqual([true, true, 'running', 'completed']);
    const oom = mk('oom'), inp = { kind: 'dataset' as const, dataset_id: 'ds_shapes', image_id: '0' };
    await expect(oom.predict(inp, { model_id: 'm_shapes_s' })).rejects.toMatchObject({ status: 507, code: 'gpu_out_of_memory' });
    await expect(oom.predictInPage(inp, { model_id: 'm_shapes_s' })).resolves.toMatchObject({ model_id: 'm_shapes_s' });
    const unp = mk('gpu-unplugged');
    await expect(unp.createRun({ ...(await unp.run('run_c19a')).config, name: 'x', device: 'gpu:1' })).rejects.toMatchObject({ status: 404, code: 'device_not_found' });
    expect([(await unp.system()).gpus.map((g) => g.ordinal), foundWarnings((await mk('short-run').runLogs('run_s5q1')).lines).length]).toEqual([[0], 2]);

    const aq = mk(); expect(await places(aq)).toEqual({ run_q4n2: 1, run_q7c5: 2 });
    const qLogs: string[] = [], offQ = aq.runEvents('run_q7c5', { log: (l) => qLogs.push(l.message) });
    expect((await aq.moveRun('run_q7c5', { action: 'up' })).queue_position).toBe(1); vi.advanceTimersByTime(250); offQ(); expect(qLogs).toHaveLength(1);
    await aq.stopRun('run_7d1e'); vi.advanceTimersByTime(1300); await aq.run('run_q7c5'); vi.advanceTimersByTime(2000);
    expect(await aq.run('run_q7c5')).toMatchObject({ status: 'running' });
    await expect(aq.deleteRun('run_q7c5')).rejects.toMatchObject({ status: 409, code: 'run_active' });
    await aq.deleteRun('run_q4n2'); await expect(aq.run('run_q4n2')).rejects.toMatchObject({ status: 404 });

    const hub = new EventHub<(v: string) => void>(), got: string[] = [];
    const off1 = hub.subscribe('a', (v) => got.push(`1:${v}`)); off1();
    const off2 = hub.subscribe('a', (v) => got.push(`2:${v}`)); off1();
    hub.emit('a', (fn) => fn('ping')); off2(); expect(got).toEqual(['2:ping']);

    const a2 = mk(), { cli, argv } = await a2.runCli('run_c19a');
    expect(await a2.modelEval('m_fast_n')).toMatchObject({ dataset_id: 'ds_fasteners', split: 'val', split_fallback: null, images: 360 });
    expect(await a2.modelEval('m_mini_n')).toMatchObject({ split: 'train', split_fallback: { requested: 'val', reason: 'empty_split' } });
    expect([argv.slice(0, 2), argv.join(' ')]).toEqual([['folo', 'train'], cli]);
    const baseCfg = (await a2.run('run_31aa')).config, ampCfg = { ...baseCfg, name: 'amp', device: 'auto' as const, amp: true };
    await expect(mk('tensor-cores-off').createRun(ampCfg)).rejects.toMatchObject({ status: 501, code: 'not_supported' });
    const restarted = mk('amp-refused'); await expect(restarted.createRun(ampCfg)).rejects.toMatchObject({ status: 501, code: 'not_supported' });
    expect((await restarted.system()).capabilities?.amp.available).toBe(false);
    const t = await a2.throughput(), e = await a2.estimateRun({ ...baseCfg, name: 'e', dataset_id: 'ds_shapes', arch: 'folo-n', epochs: 50, batch: 16, imgsz: 640, amp: false });
    const cpu = await a2.estimateRun({ ...baseCfg, device: 'cpu' });
    expect([t.training[0]!.source, e.source, e.confidence, e.basis.exact, cpu.source, cpu.confidence, cpu.est_peak_vram_bytes]).toEqual(['measured', 'measured', 'high', true, 'reference', 'low', null]);
    expect((await a2.benchmark({})).training).toMatchObject({ arch: 'folo-n', imgsz: 320, source: 'measured', probes: 1 });
    const old = mk('no-throughput');
    await expect(old.estimateRun(baseCfg)).rejects.toBeInstanceOf(ApiError); await expect(old.runCli('run_c19a')).rejects.toMatchObject({ status: 404 });
  });

  it('simulates cloud connections, validation, redaction, 7 lifecycle phases, termination, and logs', async () => {
    const COPYING = 'the run ended on the worker; copying its weights', TERMINATING = 'terminating the instance', api = mk();
    expect((await api.cloudConnections())[0]).toMatchObject({ id: 'cc_4d2a', status: 'ok' });
    const { offers } = await api.cloudOffers('cc_4d2a');
    expect(offers.map((o) => o.price_per_hour ?? 0)).toEqual([...offers.map((o) => o.price_per_hour ?? 0)].sort((a, b) => a - b));
    await expect(mk('cloud-off').cloudConnections()).rejects.toMatchObject({ status: 404 });

    const cn = mk('cloud-none'), err = await cn.connectCloud({ provider: 'runpod', values: { api_key: 'rpa_badkey123' } }).catch((e) => e);
    expect([err.status, err.code, `${err.message} ${err.hint}`.includes('rpa_badkey123')]).toEqual([422, 'cloud_auth_failed', false]);
    for (const url of ['http://127.0.0.1:99999', 'http://user:pass@10.0.0.5:7878', 'ftp://10.0.0.5:7878', 'http://10.0.0.5:7878?q=1'])
      await expect(cn.connectCloud({ provider: 'remote', name: '', values: { url, token: '' } })).rejects.toMatchObject({ status: 400, code: 'invalid_body' });
    expect(await cn.connectCloud({ provider: 'remote', name: '', values: { url: 'http://[::1]:7878/', token: '' } })).toMatchObject({ account: '[::1]:7878', note: null });
    expect((await cn.connectCloud({ provider: 'remote', name: 'Ext', values: { url: 'http://gpu.example.com:7878', token: '' } })).note).toContain('unencrypted');

    const c2 = await api.connectCloud({ provider: 'runpod', values: { api_key: 'rpa_SECRETxyz9' } });
    expect([c2.status, c2.values.api_key, JSON.stringify(await api.cloudConnections()).includes('SECRET')]).toEqual(['ok', '••••xyz9', false]);
    expect((await api.connectCloud({ provider: 'colab', name: 'Ultra', values: { credentials_key: 'ya29.valid_token_9876' } })).provider).toBe('colab');
    expect((await api.connectCloud({ provider: 'gcp', name: 'GCP', values: { project: 'folo-dev', zone: 'us-east1-b', credentials_key: 'ya29.valid_token_9876' } })).provider).toBe('gcp');
    await expect(mk('cloud-trouble').cloudOffers('cc_4d2a')).rejects.toMatchObject({ status: 422, code: 'cloud_auth_failed' });
    await expect(mk('cloud-training').disconnectCloud('cc_4d2a')).rejects.toMatchObject({ status: 409, code: 'connection_in_use' });
    const idleApi = mk(); await idleApi.disconnectCloud('cc_4d2a'); expect(await idleApi.cloudConnections()).toEqual([]);

    const none = RUNPOD_OFFERS.find((o) => o.availability === 'none')!;
    for (const [cfg, e] of [[await cloudConfig(api, { offer_id: none.id }), { status: 409, code: 'cloud_refused' }], [await cloudConfig(api, { max_hours: 0.1 }), { code: 'invalid_config' }], [{ ...(await cloudConfig(api)), device: 'gpu:0' as const }, { code: 'invalid_config' }]] as const)
      await expect(api.createRun(cfg)).rejects.toMatchObject(e);
    expect(await api.estimateRun(await cloudConfig(api))).toMatchObject({ device: 'cloud', device_name: 'RTX 4090', cost: { price_per_hour: 0.69, max_usd: 1.38 } });

    const created = await api.createRun(await cloudConfig(api)), events: RunCloud[] = [];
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
    expect(seen).toEqual([['provisioning', 'queued', 'launching'], ['booting', 'queued', 'starting'], ['syncing', 'queued', 'running'], ['training', 'running', 'running'], ['collecting', 'running', 'running'], ['releasing', 'running', 'terminating'], ['released', 'completed', 'terminated']]);
    vi.setSystemTime(NOW);
    const msgs = (await api.runLogs('run_c3d5', 5000)).lines.map((l) => l.message);
    expect([msgs.indexOf(COPYING) > msgs.findIndex((m) => m.startsWith('epoch 100/100')), msgs.indexOf(TERMINATING) > msgs.indexOf(COPYING)]).toEqual([true, true]);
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

  it('gates world_models, manages world datasets/runs/SSE/eval/export/cloud, and branches interactive sessions non-destructively', async () => {
    const api = mk(), off = mk('no-world');
    expect([(await api.system()).features?.includes(FEATURE_WORLD_MODELS), (await off.system()).features?.includes(FEATURE_WORLD_MODELS), (await api.worldEnvs()).map((e) => e.id)]).toEqual([true, false, ['arena', 'breakout', 'drive']]);
    await expect(off.worldModels()).rejects.toMatchObject({ status: 501, code: 'not_implemented' });

    const ds = await api.createSyntheticWorldDataset({ name: 'test-arena', env: 'arena', episodes: 12, steps: 20, resolution: 64, seed: 7 });
    const page = await api.worldDatasetEpisodes(ds.id, { limit: 10 }), detail = await api.worldEpisode(ds.id, page.episodes[0]!.id);
    expect([ds.episodes, page.total, page.episodes.length, detail.frame_urls.length, (await api.worldFrameUrl(detail.frame_urls[0]!)).startsWith('data:image/')]).toEqual([12, 12, 10, detail.frames, true]);
    await api.deleteWorldDataset(ds.id); expect((await api.worldDatasets()).some((d) => d.id === ds.id)).toBe(false);

    const run = await api.createWorldRun({ dataset_id: 'wds_arena', name: 'arena-test-n', arch: 'folo-world-n', epochs: 12, solver: 'midpoint', denoise_steps: 2 });
    const [metrics, samples] = [await api.worldRunMetrics(run.id), await api.worldRunSamples(run.id)];
    expect([run.status, metrics.steps.length > 0, (await api.worldFrameUrl(samples.samples[0]!.filmstrip_url)).startsWith('data:image/')]).toEqual(['running', true, true]);
    await expect(api.deleteWorldRun(run.id)).rejects.toMatchObject({ status: 409, code: 'world_run_active' });
    const statuses: string[] = [], unsub = api.worldRunEvents(run.id, { status: (s) => statuses.push(s.status) });
    expect((await api.stopWorldRun(run.id)).status).toBe('stopped'); unsub(); expect(statuses).toContain('stopped');
    await api.deleteWorldRun(run.id);

    const fast = await api.createWorldRun({ dataset_id: 'wds_arena', name: 'finish-fast', arch: 'folo-world-n', epochs: 1 });
    expect((await api.worldModels()).find((m) => m.id === fast.model_id)?.name).toBe('finish-fast-best');
    const [conn] = await api.cloudConnections(), offer = (await api.cloudOffers(conn!.id)).offers.find((o) => o.availability !== 'none')!;
    const sota = await api.createWorldRun({ dataset_id: 'wds_arena', name: 'sota-rect', arch: 'folo-world-s', epochs: 20, width: 128, height: 72, memory_channels: 32, bptt_steps: 4, self_forcing_prob: 0.25, terminal_oversample: 4, cache_ram: true, flip_augment: true, vae_id: 'vae_arena_f8', compute: { connection_id: conn!.id, offer_id: offer.id, max_hours: 6 } });
    expect([sota.config, sota.cloud?.offer.id, (await api.createWorldRun({ dataset_id: 'wds_arena', name: 'blank-dev', arch: 'folo-world-n', epochs: 1, device: '', compute: { connection_id: conn!.id, offer_id: offer.id, max_hours: 2 } })).cloud?.offer.id]).toEqual([expect.objectContaining({ width: 128, height: 72, memory_channels: 32, bptt_steps: 4, vae_id: 'vae_arena_f8' }), offer.id, offer.id]);

    const models = await api.worldModels(), report = await api.evalWorldModel(models[0]!.id, { solver: 'heun', denoise_steps: 4, rollout_horizon: 16 });
    expect([(report.psnr_1step ?? 0) > 20, report.rollout.map((h) => h.horizon), (await api.exportWorldModel(models[0]!.id, { format: 'folo-f16' })).format]).toEqual([true, [1, 2, 4, 8, 16], 'folo-f16']);
    await expect(api.exportWorldModel(models[0]!.id, { format: 'onnx' })).rejects.toMatchObject({ status: 501, code: 'not_implemented' });

    const sess = await api.createWorldSession({ model_id: 'wm_arena_s', init: { kind: 'env_seed', env: 'arena', seed: 42 }, solver: 'midpoint', denoise_steps: 2 });
    await api.stepWorldSession(sess.id, { action: 4, steps: 1 });
    const s2 = await api.stepWorldSession(sess.id, { action: 2, steps: 1 }), urlBefore = await api.worldFrameUrl(s2.frame.url!);
    const rollout = await api.rolloutWorldSession(sess.id, { branches: [[1, 1, 1], [3, 3, 3], [4, 4, 4]] }), after = await api.worldSession(sess.id);
    expect([rollout.start_step, rollout.branches.length, after.step, after.frame.index, await api.worldFrameUrl(after.frame.url!), (await api.resetWorldSession(sess.id, { seed: 99 })).step]).toEqual([2, 3, 2, s2.frame.index, urlBefore, 0]);
    await api.deleteWorldSession(sess.id); await expect(api.worldSession(sess.id)).rejects.toBeInstanceOf(ApiError);

    const runSess = await api.createWorldSession({ run_id: 'wrun_drive_done', checkpoint: 'last', init: { kind: 'env_seed', env: 'drive', seed: 3 } });
    expect([runSess.width, runSess.height, runSess.model_id.includes('-last')]).toEqual([128, 72, true]);
    expect((await api.stepWorldSession(runSess.id, { action: [0.1, 0.5] })).frame).toMatchObject({ width: 128, height: 72 });
    for (const b of [{ init: { kind: 'env_seed' as const, env: 'arena' } }, { model_id: 'wm_arena_s', run_id: 'wrun_arena_live', init: { kind: 'env_seed' as const, env: 'arena' } }, { model_id: 'wm_arena_s', checkpoint: 'best' as const, init: { kind: 'env_seed' as const, env: 'arena' } }])
      await expect(api.createWorldSession(b)).rejects.toMatchObject({ status: 400, code: 'invalid_body' });
  });

  it('reconciles vision benchmarks, conditions, CRUD, design agents, entries, external predictions, and self-improvement loops', async () => {
    vi.setSystemTime(Date.parse('2026-11-09T12:00:00Z'));
    const toPreds = (images: BenchImage[], score = 0.9, cond?: string, sev?: number) => images.map((i) => ({ image: i.id, ...(cond ? { condition: cond, severity: sev } : {}), boxes: i.boxes.map((b) => ({ ...b, score })) }));
    const stepUntil = async (done: () => Promise<boolean>, maxSteps = 200) => { for (let t = 0; t < maxSteps && !(await done()); t++) await vi.advanceTimersByTimeAsync(1000); };
    const expectConsistent = (r: BenchResult, benchImages: number, planConditions: number) => {
      const a = r.accuracy, s = r.entry.score!, op = labelOperatingPoint(r.self_labeling.curve);
      expect(a.map50_95).toBeCloseTo(a.per_class.reduce((acc, c) => acc + c.map50_95, 0) / a.per_class.length, 3);
      expect(a.ci95[0] <= a.map50_95 && a.map50_95 <= a.ci95[1] && a.map50 >= a.map50_95 && a.map75 <= a.map50).toBe(true);
      if (r.robustness) {
        for (const c of r.robustness.conditions) { for (const p of c.points) expect(p.retention).toBeCloseTo(retention(p.map50_95, a.map50_95), 3); expect(c.retention).toBeCloseTo(conditionRetention(c.points), 3); }
        expect(r.robustness.retention).toBeCloseTo(robustnessAxis(r.robustness.conditions)!, 3);
      }
      if (r.calibration) expect(r.calibration.ece).toBeCloseTo(expectedCalibrationError(r.calibration.bins), 3);
      if (r.localization.mean_iou !== null) expect(r.localization.mean_iou).toBeCloseTo(histogramMeanIou(r.localization.histogram)!, 3);
      expect([r.self_labeling.threshold, r.self_labeling.readiness, s.axes.map((x) => x.axis)]).toEqual([op.threshold, readiness(r.self_labeling.recall), [...AXES]]);
      for (const x of s.axes) expect(x.weight).toBe(AXIS_WEIGHT[x.axis]);
      expect(s.axes[4]!.value).toBeCloseTo(localizationAxis(r.localization.mean_iou), 3);
      expect(s.total).toBeCloseTo(scoreTotal(s.axes), 1);
      const partial = s.axes.some((x) => x.value === null && (x.axis !== 'robustness' || planConditions > 0)) || r.entry.images < benchImages || (!!r.robustness && r.robustness.conditions.length < planConditions);
      expect([s.partial, r.entry.map50_95]).toEqual([partial, a.map50_95]);
    };

    const api = mk();
    for (const b of await api.benches()) {
      const es = await api.benchEntries(b.id);
      expect(rankEntries(es).map((e) => e.id)).toEqual(es.map((e) => e.id));
      for (const e of es.filter((x) => x.status === 'done')) expectConsistent(await api.benchResult(b.id, e.id), b.images, b.plan.conditions.length);
    }
    const bad = (await api.benchEntryImages('bn_3c90', 'be_f103', { sort: 'worst', limit: 30 })).images.map((i) => i.missed + i.wrong);
    expect(bad).toEqual([...bad].sort((a, b) => b - a));
    await expect(api.benchEntryImages('bn_3c90', 'be_f108')).rejects.toMatchObject({ status: 409, code: 'bench_entry_not_done' });
    await expect(mk('no-bench').benches()).rejects.toMatchObject({ status: 501, code: 'not_implemented' });

    const plain = (await api.benchImages('bn_3c90', { limit: 5 })).images, far = (await api.benchImages('bn_3c90', { limit: 5, condition: 'distance', severity: 5 })).images;
    const im = plain.find((i) => i.boxes.length)!, moved = far.find((i) => i.id === im.id)!.boxes[0]!;
    expect(moved.x2 - moved.x1).toBeCloseTo((im.boxes[0]!.x2 - im.boxes[0]!.x1) * distanceScale(5), 0);
    expect(conditionBoxes(im.boxes, im.width, im.height, 'distance', 1)[0]!.x2 - conditionBoxes(im.boxes, im.width, im.height, 'distance', 1)[0]!.x1).toBeGreaterThan(moved.x2 - moved.x1);
    expect(new Set((await api.benchImages('bn_7a41', { limit: 200 })).images.map((x) => `${x.width}x${x.height}`))).toEqual(expect.objectContaining(new Set(['960x720', '720x960', '1280x720', '1600x520'])));

    const bNew = await api.createBench({ name: 'hard-100', source: { kind: 'dataset', dataset_id: 'ds_shapes_hard', split: 'val' }, max_images: 100 });
    expect([bNew.images, bNew.source_name, bNew.plan.conditions.length, (await api.createBench({ name: 'review', source: { kind: 'label_job', job_id: 'lb_51d0' } })).images]).toEqual([100, 'shapes-hard', 12, 36]);
    for (const [body, err] of [[{ name: 'x', source: { kind: 'dataset' as const, dataset_id: 'ds_nope' } }, { status: 404 }], [{ name: ' ', source: { kind: 'dataset' as const, dataset_id: 'ds_shapes' } }, { code: 'invalid_body' }], [{ name: 'big', source: { kind: 'dataset' as const, dataset_id: 'ds_shapes' }, seed: 2 ** 53 }, { status: 400 }]] as const)
      await expect(api.createBench(body)).rejects.toMatchObject(err);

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
    await vi.advanceTimersByTimeAsync(110_000); expect(await eApi.benchEntry('bn_3c90', me.id)).toMatchObject({ status: 'done', score: { partial: true } });
    const ag = await eApi.startBenchEntry('bn_9f03', { contestant: { kind: 'agent', agent: 'claude' } });
    await vi.advanceTimersByTimeAsync(20_000); expect(await eApi.benchEntry('bn_9f03', ag.id)).toMatchObject({ status: 'done', usage: { calls: 12 } });
    await expect(eApi.startBenchEntry('bn_3c90', { contestant: { kind: 'model', model_id: 'm_coco_s' } })).rejects.toMatchObject({ status: 400, code: 'bench_class_mismatch' });
    expect((await mk('all-agents').startBenchEntry('bn_9f03', { contestant: { kind: 'agent', agent: 'antigravity', model: 'gemini-4-neon-xhigh' } })).contestant).toMatchObject({ effort: 'high' });

    const stopApi = mk();
    expect((await stopApi.stopBenchEntry('bn_3c90', 'be_f108')).status).toBe('stopping');
    await vi.advanceTimersByTimeAsync(1500); expect((await stopApi.benchEntry('bn_3c90', 'be_f108')).status).toBe('stopped');
    await stopApi.deleteBenchEntry('bn_3c90', 'be_f108'); expect((await stopApi.benchEntries('bn_3c90')).some((e) => e.id === 'be_f108')).toBe(false);

    const extApi = mk(), b = await extApi.bench('bn_9f03'), images = (await extApi.benchImages('bn_9f03', { limit: 1000 })).images, preds = toPreds(images, 0.9);
    const inline = await extApi.startBenchEntry('bn_9f03', { name: 'perfect', contestant: { kind: 'external', predictions: preds } });
    expect([inline.status, inline.score!.partial, inline.map50_95! > 0.5]).toEqual(['done', true, true]);
    await expect(extApi.startBenchEntry('bn_9f03', { name: 'gap', contestant: { kind: 'external', predictions: preds.slice(1) } })).rejects.toMatchObject({ code: 'invalid_body' });
    const recs = toPreds(images, 0.8), e = await extApi.startBenchEntry('bn_9f03', { name: 'parts', contestant: { kind: 'external', open: true, predictions: recs.slice(0, 50) } });
    await expect(extApi.sendBenchPredictions('bn_9f03', e.id, recs.slice(40, 60).map((r, k) => (k === 5 ? { ...r, boxes: [] } : r)))).rejects.toMatchObject({ status: 400 });
    setOpenBoxesMax(10);
    try { await expect(extApi.sendBenchPredictions('bn_9f03', e.id, recs.slice(50, 70))).rejects.toMatchObject({ status: 400 }); } finally { setOpenBoxesMax(OPEN_BOXES_MAX); }
    expect((await extApi.sendBenchPredictions('bn_9f03', e.id, recs.slice(50))).progress.done).toBe(200);
    const haze = b.plan.conditions.find((c) => c.condition === 'haze')!;
    await extApi.sendBenchPredictions('bn_9f03', e.id, toPreds(images, 0.8, 'haze', haze.severities[0]!));
    await expect(extApi.finishBenchEntry('bn_9f03', e.id)).rejects.toMatchObject({ status: 400 });
    for (const s of haze.severities.slice(1)) await extApi.sendBenchPredictions('bn_9f03', e.id, toPreds(images, 0.8, 'haze', s));
    expect(await extApi.finishBenchEntry('bn_9f03', e.id)).toMatchObject({ status: 'done', conditions_run: 1, score: { partial: true } });

    const fresh = mk(), idleE = await fresh.startBenchEntry('bn_9f03', { name: 'idle', contestant: { kind: 'external', open: true } });
    await vi.advanceTimersByTimeAsync(31 * 60_000); expect(await fresh.benchEntry('bn_9f03', idleE.id)).toMatchObject({ status: 'failed', error: 'no predictions arrived for 30 minutes' });

    const lApi = mk(), pool = { kind: 'dataset' as const, dataset_id: 'ds_shapes', split: 'train' as const };
    expect((await lApi.benchLoops('bn_5e12')).map((l) => [l.status, l.verdict, l.generations.length])).toEqual([['failed', null, 2], ['done', 'held', 2], ['done', 'improved', 4]]);
    const noConf = await lApi.startBenchLoop('bn_5e12', { teacher: 'm_shapes_e5', pool }); await vi.advanceTimersByTimeAsync(1000);
    expect((await lApi.benchLoop('bn_5e12', noConf.id)).status).toBe('failed');
    const phases: string[] = [], closeL = lApi.benchEvents('bn_5e12', { loop: (l) => phases.push(`${l.generations.length}:${l.phase ?? l.status}`) });
    const l = await lApi.startBenchLoop('bn_5e12', { teacher: 'm_shapes_n', pool, generations: 1 });
    await stepUntil(async () => (await lApi.benchLoop('bn_5e12', l.id)).status !== 'running', 120);
    const doneL = await lApi.benchLoop('bn_5e12', l.id); closeL();
    expect([doneL.status, doneL.verdict !== null, /labeling.*training.*benchmarking.*done/.test(phases.join(' '))]).toEqual(['done', true, true]);
    const g0 = mk('bench-loop-gen0'); await stepUntil(async () => (await g0.benchLoop('bn_3c90', 'bl_g0a1')).generations.length >= 2, 200);
    expect((await g0.benchLoop('bn_3c90', 'bl_g0a1')).phase).toBe('labeling');
    const mkE = (id: string, status: BenchEntry['status'], total: number | null, created: string) => ({ id, status, created, score: total === null ? null : { total, partial: false, axes: [] } }) as unknown as BenchEntry;
    expect(rankEntries([mkE('a', 'running', null, '2026-01-02'), mkE('b', 'done', 50, '2026-01-01'), mkE('c', 'done', 70, '2026-01-01'), mkE('d', 'failed', null, '2026-01-03')]).map((x) => x.id)).toEqual(['c', 'b', 'd', 'a']);
  });

  it('seeds labeling jobs, streams batches, stops, validates edits/revisions, exports datasets, imports, and deduplicates uploads', async () => {
    vi.setSystemTime(Date.parse('2026-11-09T12:00:00Z'));
    const balanced = (j: LabelJob) => j.counts.pending + j.counts.labeled + j.counts.failed === j.counts.images;
    const api = mk(), jobs = await api.labelJobs();
    expect(jobs.map((j) => j.name)).toEqual(['warehouse-bins', 'shapes-sorting', 'fasteners-review', 'parts-bench']);
    for (const j of jobs) expect(balanced(j)).toBe(true);
    await expect(mk('no-labeling').labelJobs()).rejects.toMatchObject({ status: 501, code: 'not_implemented' });

    const seen: { [K in keyof LabelEventMap]?: LabelEventMap[K][] } = {};
    const push = <K extends keyof LabelEventMap>(k: K) => (d: LabelEventMap[K]) => void ((seen[k] ??= []) as LabelEventMap[K][]).push(d);
    const close = api.labelEvents('lb_7c21', { job: push('job'), image: push('image'), log: push('log') });
    expect(await api.startLabeling('lb_7c21', { agent: 'claude' })).toMatchObject({ status: 'running', run: { agent: 'claude', model: 'haiku', total: 40 } });
    await vi.advanceTimersByTimeAsync(11 * BATCH_MS); close();
    const end = await api.labelJob('lb_7c21');
    expect([end.status, end.run!.outcome, end.run!.done + end.run!.failed, seen.log!.length > 1]).toEqual(['idle', 'completed', 40, true]);

    const stopApi = mk(); await stopApi.startLabeling('lb_7c21', { agent: 'claude' }); await vi.advanceTimersByTimeAsync(BATCH_MS);
    expect((await stopApi.stopLabeling('lb_7c21')).status).toBe('stopping');
    await vi.advanceTimersByTimeAsync(1000); expect((await stopApi.labelJob('lb_7c21')).run?.outcome).toBe('stopped');

    for (const body of [{ batch: 0 }, { parallel: 9 }, { model: 'a'.repeat(101) }, { image_ids: ['1', 'nope'] }] as Partial<StartLabeling>[])
      await expect(mk().startLabeling('lb_7c21', { agent: 'claude', ...body })).rejects.toMatchObject({ status: 400, code: 'invalid_body' });
    expect((await mk('all-agents').startLabeling('lb_7c21', { agent: 'antigravity', model: 'gemini-4-neon-xhigh' })).run).toMatchObject({ effort: 'high' });

    const ed = mk(), img = (await ed.labelImages('lb_7c21', { limit: 1 })).images[0]!;
    const original = await ed.labelJob('lb_7c21');
    await ed.updateLabelJob(original.id, { instructions: 'updated', expect: { instructions: original.instructions } });
    await expect(ed.updateLabelJob(original.id, { name: 'stale', instructions: 'old', expect: { instructions: original.instructions } }))
      .rejects.toMatchObject({ status: 409, code: 'label_job_changed' });
    expect(await ed.updateLabelJob(original.id, { name: 'fresh', expect: { name: original.name } }))
      .toMatchObject({ name: 'fresh', instructions: 'updated' });
    expect(await ed.updateLabelImage('lb_7c21', img.id, [{ class: 1, x1: -20, y1: 10, x2: 50, y2: img.height + 40 }])).toMatchObject({ status: 'labeled', source: 'manual', boxes: [{ class: 1, x1: 0, y1: 10, x2: 50, y2: img.height }] });
    const target = (await ed.labelImages('lb_51d0', { limit: 23 })).images[22]!, rev = boxRevision(target.boxes);
    await ed.updateLabelImage('lb_51d0', target.id, [], rev);
    await expect(ed.reviewLabelImage('lb_51d0', target.id, true, rev)).rejects.toMatchObject({ status: 409, code: 'label_boxes_changed' });
    expect(await ed.reviewLabelImage('lb_51d0', target.id, false, boxRevision([]))).toMatchObject({ boxes: [], reviewed: false });

    const ds = await ed.createLabelDataset('lb_51d0', { val_fraction: 0.2 });
    expect([ds.name, ds.splits.train + ds.splits.val, (await ed.createLabelDataset('lb_51d0', {})).name]).toEqual(['fasteners-review', 36, 'fasteners-review-2']);
    const job = await ed.createLabelJob({ name: 'mini', classes: ['bolt', 'nut'] });
    expect([(await ed.importLabelImages(job.id, 'D:/data/fasteners-mini')).added.length, (await ed.importLabelImages(job.id, 'D:/data/fasteners-mini')).skipped.length]).toEqual([24, 24]);

    vi.stubGlobal('createImageBitmap', async () => ({ width: 64, height: 48, close() {} }));
    const file = (name: string, bytes: string) => new File([bytes], name, { type: 'image/jpeg' });
    const up = await ed.createLabelJob({ name: 'up', classes: ['a'] });
    expectTypeOf<Api['addLabelImages']>().returns.toEqualTypeOf<Promise<LabelImagesAdded>>();
    await ed.addLabelImages(up.id, [file('a.jpg', 'AAAA')]);
    const again = await ed.addLabelImages(up.id, [file('copy.jpg', 'AAAA'), file('b.jpg', 'BBBB')]);
    expect([again.added.map((i) => i.file), again.skipped.length]).toEqual([['b.jpg'], 1]);
  });
});

describe('mock temporal label splits', () => {
  const temporal = { split_strategy: 'temporal_blocks' } as const;
  const frame = (id: string, provenance: SplitCandidateImage['provenance']): SplitCandidateImage => ({
    id, file: id, status: 'labeled', reviewed: true, provenance, contentKey: id, dhash: null, lumaGrid: null,
  });

  it('applies explicit validation overrides to both reviewed and unreviewed test hints', () => {
    const reserved = frame('v', { clip: 'a', split_hint: 'test' });
    const unreviewed = { ...frame('u', reserved.provenance), reviewed: false };
    const plan = planMockLabelSplit([frame('t', { clip: 'b' }), reserved, unreviewed], {
      ...temporal, reviewed_only: true, val_clips: [' a ', 'a'],
    });
    expect(plan.val).toEqual([reserved]);
    expect(plan.test).toEqual([]);
    expect(plan.unreviewedReservedTest).toEqual([]);
    expect(plan.summary.warnings).toEqual(["Clip 'a' had split_hint 'test' overridden to 'val' by val_clips."]);
    expect(() => planMockLabelSplit([], { ...temporal, val_clips: [' a '], test_clips: ['a'] })).toThrow(/both val_clips and test_clips/);
  });

  it('protects the last training frame from overlapping validation, even without a timestamp', () => {
    const val = frame('v', { clip: 'a', timestamp_ms: 1000, split_hint: 'val' });
    for (const timestamp_ms of [500, null]) {
      const train = frame('t', { clip: 'a', timestamp_ms });
      const plan = planMockLabelSplit([train, val], { ...temporal, guard_gap_s: 1 });
      expect(plan.train).toEqual([train]);
      expect(plan.val).toEqual([]);
      expect(plan.summary.excluded_guard_gap).toBe(1);
    }
  });

  it('breaks identical temporal and filename ties in input order', () => {
    const frames = ['z', 'a'].map((id) => ({ ...frame(id, { clip: 'a', timestamp_ms: 0, frame_index: 1 }), file: 'same' }));
    const plan = planMockLabelSplit(frames, { ...temporal, val_fraction: 0.5 });
    expect(plan.val.map((im) => im.id)).toEqual(['a']);
  });

  it('retains the full holdout but samples three names when no frame is eligible', () => {
    const files = ['d', 'b', 'a', 'c', 'e'];
    const frames = files.map((id) => ({ ...frame(id, { clip: 'a', split_hint: 'test' }), reviewed: false }));
    const plan = planMockLabelSplit(frames, { ...temporal, reviewed_only: true });
    expect(plan.unreviewedReservedTest).toEqual(files);
    expect(plan.summary).toMatchObject({ eligible_images: 0, excluded_unreviewed: 5, train_images: 0, val_images: 0, test_images: 0 });
    expect(plan.summary.warnings).toEqual([expect.stringContaining('(d, b, a (+2 more))'), expect.stringContaining('All 5 labeled')]);
  });
});
