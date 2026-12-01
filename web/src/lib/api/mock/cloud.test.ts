import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { RunCloud, TrainConfig } from '../types';
import { mergeLogs } from '../live';
import { cloudLog, REMOTE_OFFER, RTX_4090, RUNPOD_OFFERS, trainAt, type CloudTimeline } from './cloud';
import { MockApi, type Scenario } from './index';

const NOW = Date.parse('2026-11-08T14:30:00Z');
const mk = (s: Scenario = 'normal') => new MockApi(s, 0);
const COPYING = 'the run ended on the worker; copying its weights';
const TERMINATING = 'terminating the instance';

beforeEach(() => {
  vi.useFakeTimers();
  vi.setSystemTime(NOW);
});
afterEach(() => vi.useRealTimers());

async function cloudConfig(api: MockApi, extra: Partial<TrainConfig['compute']> = {}): Promise<TrainConfig> {
  return { ...(await api.run('run_31aa')).config, name: 'shapes-cloud', epochs: 10, device: 'auto', compute: { connection_id: 'cc_4d2a', offer_id: RTX_4090.id, max_hours: 2, ...extra } };
}

describe('mock cloud: connections, offers, and validation', () => {
  it('lists offers cheapest first, handles cloud-none/cloud-off/cloud-trouble, secret redaction, and disconnect', async () => {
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

    const c2 = await api.connectCloud({ provider: 'runpod', values: { api_key: 'rpa_SECRETxyz9', worker_base_url: '' } });
    expect(c2).toMatchObject({ name: 'RunPod 2', status: 'ok', values: { api_key: '••••xyz9' } });
    expect(JSON.stringify(await api.cloudConnections())).not.toContain('SECRET');
    const remote = await api.connectCloud({ provider: 'remote', name: 'Lab', values: { url: 'http://gpu-box.example.com:7878', token: 'tok_1234' } });
    expect(remote).toMatchObject({ name: 'Lab', account: 'gpu-box.example.com:7878', note: expect.stringContaining('unencrypted') });
    expect((await api.cloudOffers(remote.id)).offers).toHaveLength(1);

    const trouble = mk('cloud-trouble');
    vi.setSystemTime(NOW + 60_000);
    expect(await trouble.checkCloudConnection('cc_4d2a')).toMatchObject({ status: 'error', error: expect.stringContaining('rejected this API key'), checked: new Date(NOW + 60_000).toISOString() });
    await expect(trouble.cloudOffers('cc_4d2a')).rejects.toMatchObject({ status: 422, code: 'cloud_auth_failed' });
    expect((await trouble.cloudInstances())[0]).toMatchObject({ status: 'terminating', error: expect.stringContaining('rejected this API key'), ended: null });

    await expect(mk('cloud-training').disconnectCloud('cc_4d2a')).rejects.toMatchObject({ status: 409, code: 'connection_in_use', message: expect.stringContaining('folo-run_c7b1-9d03') });
    const idle = mk();
    await idle.disconnectCloud('cc_4d2a');
    expect(await idle.cloudConnections()).toEqual([]);
    await expect(idle.disconnectCloud('cc_4d2a')).rejects.toMatchObject({ code: 'connection_not_found' });
  });
});

describe('mock cloud: run lifecycle, estimates, termination, and logs', () => {
  it('simulates all phases, streams cloud events, tracks cost, estimates, and keeps local slot free', async () => {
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
    ] as const) {
      await expect(api.createRun(cfg)).rejects.toMatchObject(err);
    }

    const est = await api.estimateRun(await cloudConfig(api));
    expect(est).toMatchObject({ device: 'cloud', device_name: 'RTX 4090', source: 'reference', confidence: 'low', cost: { price_per_hour: 0.69, max_usd: 1.38 } });
    expect(est.cost!.est_usd_low).toBeLessThanOrEqual(est.cost!.est_usd);
    expect(est.cost!.est_usd_high).toBeGreaterThanOrEqual(est.cost!.est_usd);
    expect((await api.estimateRun(await cloudConfig(api, { offer_id: none.id }))).cost).toBeDefined();

    // Full 7-phase run + never holds local slot.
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
  });

  it('handles stopping, manual termination (training & collecting), and control-plane log ordering', async () => {
    // Seeded completed run logs.
    const api = mk();
    const msgs = (await api.runLogs('run_c3d5', 5000)).lines.map((l) => l.message);
    const idx = (m: string) => (expect(msgs.filter((x) => x === m), m).toHaveLength(1), msgs.indexOf(m));
    const finalEp = msgs.findIndex((m) => m.startsWith('epoch 100/100'));
    const copied = msgs.findIndex((m) => m.startsWith('copied best.folo and last.folo'));
    expect(finalEp).toBeGreaterThan(idx('upload done; the worker trains'));
    expect(idx(COPYING)).toBeGreaterThan(finalEp);
    expect(idx(COPYING)).toBeLessThan(copied);
    expect(copied).toBeLessThan(idx(TERMINATING));
    expect(idx(TERMINATING)).toBeLessThan(idx('terminated folo-run_c3d5-4c1a'));

    // Stopped before training: releases instance, nothing copied.
    const created = await api.createRun(await cloudConfig(api));
    vi.setSystemTime(NOW + 3000);
    expect((await api.stopRun(created.id)).status).toBe('stopping');
    expect((await api.run(created.id)).cloud!.phase).toBe('releasing');
    vi.setSystemTime(NOW + 6000);
    expect(await api.run(created.id)).toMatchObject({ status: 'stopped', started: null, cloud: { phase: 'released' } });
    const stoppedMsgs = (await api.runLogs(created.id)).lines.map((l) => l.message);
    expect(stoppedMsgs).not.toContain(COPYING);
    expect(stoppedMsgs).toContain(TERMINATING);

    // Terminated by hand while training: cloud_instance_lost + release logged.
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

    // Terminated while collecting: keeps copy line once, before terminating.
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

    // Remote server: no instance to terminate, still copies weights.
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
