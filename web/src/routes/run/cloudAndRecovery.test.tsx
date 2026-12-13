// @vitest-environment happy-dom
// CloudPanel handover phases, instance cost ledger polling, spot preemption recovery detection, and Run cloud SSE integration.
import { flush as flushSync, signal } from 'fw';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { AppendLog } from '$lib/api/appendLog';
import { cloudGpu } from '$lib/cloud';
import type { RunEventHandlers } from '$lib/api/client';
import { hub } from '$lib/api/index';
import { MockApi } from '$lib/api/mock';
import type { CloudInstance, LogLine } from '$lib/api/types';
import RunPage from '../Run';
import CloudPanel, { parseSpotRecovery, SpotRecoveryTracker, type SpotRecoveryRun } from './CloudPanel';
import { makeCloud, makeLog, mountRunView, openRoute, qa, resetSubcase, setupHub, teardownRoute, textOf, until } from './testHelpers';

afterEach(teardownRoute);

const phases = (root: ParentNode) => qa('#cloud .phases li', root).map((li) => `${li.getAttribute('data-state')} ${textOf(li.querySelector('.name'))}`);
const fact = (root: ParentNode, label: string) => textOf(qa('#cloud .facts > div', root).find((d) => textOf(d.querySelector('dt')) === label)?.querySelector('dd'));
const warn = (m: string, level: LogLine['level'] = 'warn') => makeLog(m, level, '2026-11-27T10:00:00Z');
const autoLine = (ep: number, att: number, max: number, extra = '') =>
  warn(`worker preempted or lost (gone); auto-resuming from synced checkpoint weights/last.folo (epoch ${ep}, attempt ${att}/${max}${extra})`);
const tookLine = (id = 'r_worker_2') => warn(`the worker took the run as ${id}`, 'info');
const spotCloud = (extra = {}) => makeCloud({ instance_id: null, phase: 'provisioning', progress: null, synced: new Date(Date.now() - 60_000).toISOString(), ...extra });

async function openCloudRun(api: MockApi, id: string) {
  const { target } = openRoute(`/runs/${id}`, () => <RunPage />, { api, syncHistory: false });
  await until(() => target.querySelector('#cloud .phases'), 'Cloud panel');
  return target;
}

describe('CloudPanel phases, ledger polling, and warnings', () => {
  it('shows phases, transfer progress, facts, released cost, unknown phases, failed/remote steps', () => {
    vi.useFakeTimers({ toFake: ['Date'] });
    vi.setSystemTime(new Date(2026, 10, 9, 12, 0));
    setupHub('normal');

    let { target } = mountRunView(() => <CloudPanel cloud={makeCloud()} provider="RunPod" />);
    expect([
      phases(target), textOf(target.querySelector('#cloud .xfer')), target.querySelector('#cloud [role="progressbar"]')?.getAttribute('aria-valuenow'),
      fact(target, 'Instance'), target.querySelector('#cloud .facts a')?.getAttribute('href'), fact(target, 'Cost'), fact(target, 'Limit'), fact(target, 'Last checkpoint copy'),
    ]).toEqual([
      ['done Provisioning', 'done Booting', 'now Uploading data', 'next Training', 'next Collecting weights', 'next Releasing', 'next Released'],
      '1.2 of 4.8 GiB', '25', 'RTX 4090 · 24.0 GiB · Secure Cloud', '#/settings?section=cloud', '$0.42 so far', '12 h · stop request at 13:00', 'none yet',
    ]);

    for (const [props, check] of [
      [{ cloud: makeCloud({ phase: 'released', progress: null, cost_usd: 1.84 }), provider: 'RunPod' }, (t: HTMLElement) => {
        expect([phases(t).every((p) => p.startsWith('done')), fact(t, 'Cost'), fact(t, 'Limit')]).toEqual([true, '$1.84', '12 h']);
      }],
      [{ cloud: makeCloud({ phase: 'migrating', progress: null, cost_usd: null, instance_id: null }), provider: 'Lab' }, (t: HTMLElement) => {
        expect([phases(t).at(-1), fact(t, 'Cost'), t.querySelector('#cloud .facts a')]).toEqual(['now migrating', 'not billed', null]);
      }],
      [{ cloud: makeCloud({ phase: 'released', progress: null, ended_in: 'syncing' }), provider: 'RunPod', run: { status: 'failed' as const } }, (t: HTMLElement) => {
        expect([phases(t), fact(t, 'Last checkpoint copy')]).toEqual([
          ['done Provisioning', 'done Booting', 'failed Uploading data', 'skipped Training', 'skipped Collecting weights', 'done Releasing', 'done Released'], 'none',
        ]);
      }],
      [{ cloud: makeCloud({ provider: 'remote', instance_id: null, phase: 'training', progress: null, cost_usd: null }), provider: 'Remote FOLO server', provisions: false }, (t: HTMLElement) => {
        expect([phases(t), fact(t, 'GPU'), fact(t, 'Instance')]).toEqual([
          ['done Connecting', 'done Uploading data', 'now Training', 'next Collecting weights', 'next Done'], 'RTX 4090 · 24.0 GiB · Secure Cloud', '',
        ]);
      }],
    ] as const) check(mountRunView(() => <CloudPanel {...props} />).target);
  });

  it('checks followers after the leader is gone and labels paid Colab units', async () => {
    const api = setupHub('normal');
    const cloud = makeCloud({ provider: 'colab', phase: 'released', instance_id: 'leader', cost_usd: null, progress: null });
    const worker = (id: string, status: CloudInstance['status']) => ({ id, run_id: 'group', status, provider: 'colab', cost_usd: null }) as CloudInstance;
    vi.spyOn(api, 'cloudInstances').mockResolvedValue([worker('leader', 'terminated'), worker('peer', 'terminating')]);
    const config = { compute: { connection_id: 'cc', offer_id: 'L4', swarm_size: 2 } };
    const { target } = mountRunView(() => <CloudPanel cloud={cloud} provider="Google Colab" run={{ id: 'group', status: 'completed', config }} />);
    await until(() => target.querySelector('#cloud .warn-line'), 'follower awaiting termination');
    expect(fact(target, 'Cost')).toBe('Colab compute units');
    expect(fact(target, 'GPU swarm')).toMatch(/^2 × /);
    expect(cloudGpu({ config, cloud, device: '2 Colab GPUs (leader: RTX 4090)' })).toBe('2 × RTX 4090');
    expect(phases(target).slice(-2)).toEqual(['now Releasing', 'next Released']);
  });

  it('reads released cost from own ledger entry, shows worker-silent warning, and retries/gates unconfirmed polls', async () => {
    const api = setupHub('normal');
    const inst = (id: string, status: CloudInstance['status'], cost: number, error: string | null = null): CloudInstance =>
      ({ id, status, cost_usd: cost, offer: makeCloud().offer, error }) as CloudInstance;
    const answer = vi.spyOn(api, 'cloudInstances').mockResolvedValue([inst('ci_2', 'terminating', 9.99), inst('ci_1', 'terminated', 1.91)]);
    const cloud = signal(makeCloud({ phase: 'released', progress: null, cost_usd: 1.84, ended_in: 'collecting' }));
    let { target } = mountRunView(() => <CloudPanel cloud={cloud.get()} provider="RunPod" run={{ status: 'completed' }} />);
    await until(() => fact(target, 'Cost') === '$1.91', 'ledger cost');
    expect(target.querySelector('#cloud .warn-line')).toBeNull();

    let answerLater: (v: CloudInstance[]) => void = () => {};
    answer.mockReturnValueOnce(new Promise((r) => (answerLater = r)));
    cloud.set(makeCloud({ phase: 'released', progress: null, cost_usd: 0.5, instance_id: 'ci_3', ended_in: 'collecting' }));
    flushSync();
    expect([fact(target, 'Cost'), target.querySelector('#cloud .warn-line')]).toEqual(['$0.50', null]);
    answerLater([inst('ci_2', 'terminating', 9.99)]);
    await until(() => answer.mock.calls.length >= 2, 'second lookup');
    flushSync();
    expect([fact(target, 'Cost'), target.querySelector('#cloud .warn-line')]).toEqual(['$0.50', null]);

    resetSubcase();
    setupHub('normal');
    vi.useFakeTimers({ toFake: ['Date', 'setInterval', 'clearInterval'] });
    vi.setSystemTime(new Date(2026, 10, 9, 12, 0));
    const synced = new Date(2026, 10, 9, 11, 59, 50).toISOString(), silent = new Date(2026, 10, 9, 11, 59, 55).toISOString();
    ({ target } = mountRunView(() => <CloudPanel cloud={makeCloud({ phase: 'training', progress: null, synced, unanswered_since: silent })} provider="RunPod" />));
    expect([textOf(target.querySelector('#cloud .warn-line')), fact(target, 'Last checkpoint copy')]).toEqual([
      'The worker has not answered since 11:59. FOLO keeps asking; the run may still be training or waiting there.', 'just now',
    ]);
    vi.advanceTimersByTime(90_000); flushSync();
    expect(fact(target, 'Last checkpoint copy')).toBe('2m ago');

    resetSubcase();
    const api2 = setupHub('normal');
    vi.useFakeTimers({ toFake: ['setInterval', 'clearInterval', 'setTimeout', 'clearTimeout'] });
    const spy = vi.spyOn(api2, 'cloudInstances').mockRejectedValue(new Error('down'));
    const releasedCloud = makeCloud({ phase: 'released', progress: null, ended_in: 'collecting' });
    ({ target } = mountRunView(() => <CloudPanel cloud={releasedCloud} provider="RunPod" run={{ status: 'completed' }} />));
    const note = await until(() => target.querySelector('#cloud .warn-line'), 'ledger error note');
    expect(textOf(note)).toBe('Could not check that the instance is terminated. Settings › Cloud');
    spy.mockResolvedValue([inst('ci_1', 'terminated', 1.2)]);
    vi.advanceTimersByTime(30_000);
    await until(() => !target.querySelector('#cloud .warn-line') && fact(target, 'Cost') === '$1.20', 'ledger recovery');

    let calls = 0, releaseSecond!: () => void;
    spy.mockReset().mockImplementation(async () => {
      if (++calls === 2) await new Promise<void>((r) => (releaseSecond = r));
      return [inst('ci_1', 'terminating', 1.2, 'timeout')];
    });
    ({ target } = mountRunView(() => <CloudPanel cloud={releasedCloud} provider="RunPod" run={{ status: 'completed' }} />));
    await until(() => target.querySelector('#cloud .warn-line'), 'unconfirmed warning');
    expect(spy).toHaveBeenCalledTimes(1);
    hub.mode = 'connecting'; flushSync(); vi.advanceTimersByTime(30_000);
    expect(spy).toHaveBeenCalledTimes(1);
    hub.mode = 'mock'; flushSync(); vi.advanceTimersByTime(30_000);
    expect(spy).toHaveBeenCalledTimes(2);
    vi.advanceTimersByTime(30_000);
    expect(spy).toHaveBeenCalledTimes(2);
    releaseSecond();
    await Promise.resolve();
  });
});

describe('parseSpotRecovery & SpotRecoveryTracker', () => {
  it('detects releasing/recovering/resumed, classifies failures/stops, resets across manual resumes, and tracks incrementally', () => {
    const rel = [warn('releasing the preempted instance before resuming on a new worker', 'info')];
    const lines = [...rel, autoLine(12, 1, 3, ' after 5.0s backoff')];
    const manualLogs = [autoLine(4, 1, 1), warn('the worker stopped answering; automatic checkpoint resume exhausted all 1 attempt(s)'), warn('resuming from weights/last.folo', 'info'), warn('launching RTX 4090 at RunPod (30 GB disk)', 'info')];

    for (const [cloudOver, run, logLines, expected, snippets = []] of [
      [{ phase: 'training' }, { status: 'running', error: null }, [warn('launching RTX 4090 at RunPod (30 GB disk)', 'info'), warn('the worker answers: FOLO 0.9.0 training on gpu:0', 'info')], null],
      [{ phase: 'training', instance_id: 'ci_old' }, { status: 'running', error: null }, rel, { kind: 'recovering' }, ['releasing the preempted worker']],
      [{ phase: 'provisioning' }, { status: 'running', error: null }, lines, { kind: 'recovering', attempts: 1, maxAttempts: 3, resumeEpoch: 12, backoffSeconds: 5, badge: 'Spot auto-resume 1/3' }, ['not a permanent failure', 'epoch 12']],
      [{ phase: 'training', instance_id: 'ci_2' }, { status: 'running', error: null }, [...lines, tookLine()], { kind: 'resumed', badge: 'Auto-resumed (1×)' }, ['1 spot preemption']],
      [{ phase: 'training', instance_id: 'ci_3' }, { status: 'running', error: null }, [...lines, autoLine(12, 2, 3), tookLine('r_worker_3')], { kind: 'resumed', attempts: 1, badge: 'Auto-resumed (1×)' }],
      [{ phase: 'released', ended_in: 'booting' }, { status: 'failed', error_code: 'cloud_boot_failed', error: 'boot timeout' }, [autoLine(4, 1, 3)], { kind: 'failed', attempts: 1, badge: 'Spot recovery failed' }, ['attempt 1 of 3 failed', 'Permanent failure']],
      [{ phase: 'released', ended_in: 'syncing' }, { status: 'failed', error_code: 'cloud_sync_failed', error: 'syncing dataset failed' }, [autoLine(4, 1, 3), tookLine(), autoLine(9, 2, 3)], { kind: 'failed', attempts: 2, badge: 'Spot recovery failed' }, ['after 1 earlier recovery']],
      [{ phase: 'released', ended_in: 'training' }, { status: 'failed', error_code: 'cloud_instance_lost', error: 'gone; automatic checkpoint resume exhausted all 3 attempt(s)' }, [], { kind: 'exhausted', attempts: 3, maxAttempts: 3, badge: 'Auto-resume exhausted' }, ['Permanent failure']],
      [{ phase: 'released', ended_in: 'training' }, { status: 'failed', error_code: 'cloud_instance_lost', error: 'no synced checkpoint (weights/last.folo) is available to auto-resume from' }, [], { kind: 'no_checkpoint', badge: 'Preempted · no checkpoint' }, ['no resumable synced checkpoint']],
      [{ phase: 'released', ended_in: 'provisioning' }, { status: 'stopped', error: null }, [autoLine(4, 2, 3), warn('the time limit of 12 h ended the run during preemption recovery', 'info')], { kind: 'stopped', badge: 'Stopped during spot recovery' }, ['attempt 2 of 3']],
      [{ phase: 'provisioning' }, { status: 'running', error: null }, manualLogs, null],
      [{ phase: 'released', ended_in: 'training' }, { status: 'failed', error_code: 'oom', error: 'CUDA out of memory' }, manualLogs, null],
      [{ phase: 'provisioning' }, { status: 'running', error: null, cloud_preemption: { retries: 2, max_retries: 5, recovering: true } }, [], { kind: 'recovering', badge: 'Spot auto-resume 2/5', attempts: 2, maxAttempts: 5 }],
      [{ phase: 'training' }, { status: 'running', error: null, cloud_preemption: { retries: 2, max_retries: 5, recovering: false, preempted_instances: ['ci_1', 'ci_2'] } }, [], { kind: 'resumed', badge: 'Auto-resumed (2×)' }],
      [{ phase: 'released', ended_in: 'training' }, { status: 'failed', error_code: 'cloud_instance_lost', error: 'worker gone; automatic checkpoint resume exhausted all 5 attempt(s)', cloud_preemption: { retries: 5, max_retries: 5, recovering: false } }, [], { kind: 'exhausted', badge: 'Auto-resume exhausted', maxAttempts: 5 }],
      [{ phase: 'training' }, { status: 'running', error: null, cloud_preemption: { retries: 1, max_retries: 1, recovering: true } }, [autoLine(4, 1, 3)], { kind: 'resumed', badge: 'Auto-resumed (1×)' }],
      [{ phase: 'training' }, { status: 'running', error: null, cloud_preemption: { retries: 2, max_retries: 3, recovering: false } }, [autoLine(9, 2, 3), tookLine('r_w3')], { kind: 'resumed', attempts: 2, badge: 'Auto-resumed (2×)' }],
      [{ phase: 'released', ended_in: 'training' }, { status: 'failed', error_code: 'cloud_instance_lost', error: 'the worker was ended before the run finished', cloud_preemption: { retries: 1, max_retries: 1, recovering: false } }, [autoLine(4, 1, 1), tookLine('r_w2')], { kind: 'resumed', badge: 'Auto-resumed (1×)' }],
      [{ phase: 'released', ended_in: 'booting' }, { status: 'failed', error_code: 'cloud_boot_failed', error: 'timeout', cloud_preemption: { retries: 1, max_retries: 3, recovering: false } }, [], { kind: 'failed', badge: 'Spot recovery failed' }],
      [{ phase: 'training' }, { status: 'running', error: null, cloud_preemption: { retries: 0, max_retries: 0, recovering: false } }, [], null],
    ] as [Record<string, unknown>, SpotRecoveryRun, readonly LogLine[], Record<string, unknown> | null, (readonly string[])?][]) {
      const res = parseSpotRecovery(spotCloud(cloudOver), run, logLines);
      if (expected === null) expect(res).toBeNull();
      else { expect(res).toMatchObject(expected); for (const s of snippets) expect(res!.summary).toContain(s); }
    }

    const appendLog = new AppendLog<LogLine>(), tracker = new SpotRecoveryTracker(), cloud = spotCloud({ phase: 'provisioning' }), run = { id: 'r_spot_1', status: 'running' as const, error: null };
    expect(tracker.sync(appendLog, cloud, run)).toBeNull();
    appendLog.push(autoLine(7, 1, 3));
    const first = tracker.sync(appendLog, cloud, run)!;
    expect(first.attempts).toBe(1);
    appendLog.push(warn('step 100 loss 0.42', 'info'));
    expect(tracker.sync(appendLog, cloud, run)).toBe(first);
    appendLog.push(tookLine('r_w2'));
    const trResumed = tracker.sync(appendLog, spotCloud({ phase: 'training', instance_id: 'ci_2' }), run)!;
    expect(trResumed.kind).toBe('resumed');
    appendLog.replace([warn('step 5000 loss 0.12', 'info')]);
    expect(tracker.sync(appendLog, spotCloud({ phase: 'training', instance_id: 'ci_2' }), run)).toBe(trResumed);
    appendLog.replace([warn('launching RTX 4090 at RunPod (30 GB disk)', 'info')]);
    expect(tracker.sync(appendLog, cloud, { id: 'r_spot_2', status: 'running', error: null })).toBeNull();
  });
});

describe('CloudPanel & Run cloud SSE integration', () => {
  it('renders spot recovery badges/policies and drives cloud handover, silent worker, released, and spot SSE states on Run', async () => {
    setupHub('normal');
    for (const [cloudOver, run, logs, kind, badge, snippet, factVal, role] of [
      [{ phase: 'booting' }, { status: 'running', error: null }, [autoLine(12, 1, 3, ' after 5.0s backoff')], 'recovering', 'Spot auto-resume 1/3', 'not a permanent failure', '1 of 3 · epoch 12', null],
      [{ phase: 'released', ended_in: 'booting' }, { status: 'failed', error_code: 'cloud_boot_failed', error: 'boot failed' }, [autoLine(5, 1, 3)], 'failed', 'Spot recovery failed', 'Permanent failure', '1 of 3 · failed', 'alert'],
    ] as const) {
      const rec = parseSpotRecovery(spotCloud(cloudOver), run as SpotRecoveryRun, logs)!;
      const { target } = mountRunView(() => <CloudPanel cloud={spotCloud(cloudOver)} provider="RunPod" run={run as SpotRecoveryRun} recovery={rec} />);
      const lineEl = target.querySelector(`[data-spot-recovery="${kind}"]`)!;
      expect([textOf(target.querySelector(`[data-spot-recovery-badge="${kind}"]`)), textOf(lineEl).includes(snippet), fact(target, 'Spot recoveries')]).toEqual([badge, true, factVal]);
      if (role) expect(lineEl.getAttribute('role')).toBe(role);
    }

    for (const [maxRetries, expected] of [[0, 'Disabled'], [5, 'Up to 5 retries']] as const) {
      const { target } = mountRunView(() => <CloudPanel cloud={spotCloud({ phase: 'training' })} provider="RunPod" run={{ status: 'running' }} preemption={{ retries: 0, max_retries: maxRetries, recovering: false }} />);
      expect(fact(target, 'Spot auto-resume')).toBe(expected);
    }

    resetSubcase();
    const uploadApi = new MockApi('cloud-upload', 0);
    let handlers: RunEventHandlers = {};
    vi.spyOn(uploadApi, 'runEvents').mockImplementation((_id, h) => ((handlers = h), () => {}));
    let target = await openCloudRun(uploadApi, 'run_c9e4');
    const callout = await until(() => target.querySelector('.callout'), 'waiting state');
    expect(textOf(callout.querySelector('.c-title'))).toMatch(/^Uploading data · \d+%$/);
    expect([
      textOf(callout.querySelector('.c-msg')).includes('Loss and throughput appear after the first step'),
      textOf(target.querySelector('#cloud')).includes('460.0 MiB'), target.querySelector('#queue'),
      textOf(callout).includes('queue'), textOf(target.querySelector('.dev.cloud')), phases(target).find((p) => p.startsWith('now')),
    ]).toEqual([true, true, null, false, 'RunPod · RTX 4090', 'now Uploading data']);
    const uploadRun = await uploadApi.run('run_c9e4');
    handlers.cloud?.({ ...uploadRun.cloud!, phase: 'provisioning', progress: null, instance_id: null });
    await until(() => textOf(target.querySelector('.callout .c-title')) === 'Provisioning an RTX 4090 at RunPod', 'provisioning title');
    expect(phases(target).find((p) => p.startsWith('now'))).toBe('now Provisioning');
    handlers.cloud?.({ ...uploadRun.cloud!, phase: 'booting', progress: null });
    await until(() => textOf(target.querySelector('.callout .c-title')) === 'Booting the instance', 'booting title');

    resetSubcase();
    const trainApi = new MockApi('cloud-training', 0);
    handlers = {};
    vi.spyOn(trainApi, 'runEvents').mockImplementation((_id, h) => ((handlers = h), () => {}));
    const liveRun = (await trainApi.runs()).find((r) => r.cloud && r.status === 'running')!;
    target = await openCloudRun(trainApi, liveRun.id);
    const badges = () => qa('.badge', target).map(textOf);
    const summary = () => textOf(target.querySelector('[aria-label="Run summary"]'));
    expect(badges()).not.toContain('Worker not answering');
    handlers.cloud?.({ ...liveRun.cloud!, unanswered_since: new Date().toISOString() });
    await until(() => badges().includes('Worker not answering'), 'badge shown');
    expect([summary().includes('Last throughput'), summary().includes('Awaiting worker'), target.querySelector('.status-row .badge.running.held') !== null]).toEqual([true, true, true]);
    handlers.cloud?.({ ...liveRun.cloud!, unanswered_since: null });
    await until(() => !badges().includes('Worker not answering'), 'badge gone');
    expect([summary().includes('Last throughput'), summary().includes('Awaiting worker'), target.querySelector('.status-row .badge.running.held')]).toEqual([false, false, null]);

    handlers.cloud?.({ ...liveRun.cloud!, phase: 'provisioning', instance_id: null, progress: null });
    handlers.log?.(autoLine(5, 1, 3, ' after 5.0s backoff'));
    await until(() => target.querySelector('[data-spot-recovery="recovering"]'), 'spot recovery UI');
    expect([qa('.status-row .badge', target).map(textOf).includes('Spot auto-resume 1/3'), fact(target, 'Spot recoveries')]).toEqual([true, '1 of 3 · epoch 5']);
    handlers.log?.(tookLine('r_worker_replacement'));
    handlers.cloud?.({ ...liveRun.cloud!, phase: 'training', instance_id: 'ci_replacement' });
    await until(() => target.querySelector('[data-spot-recovery="resumed"]'), 'resumed UI');
    expect([qa('.status-row .badge', target).map(textOf).includes('Spot auto-resume 1/3'), textOf(target.querySelector('[data-spot-recovery-badge="resumed"]'))]).toEqual([false, 'Auto-resumed (1×)']);

    resetSubcase();
    target = await openCloudRun(new MockApi('normal', 0), 'run_c3d5');
    expect([phases(target).every((p) => p.startsWith('done')), /^\$\d+\.\d\d$/.test(fact(target, 'Cost')), target.querySelector('#cloud .warn-line')]).toEqual([true, true, null]);

    resetSubcase();
    target = await openCloudRun(new MockApi('cloud-trouble', 0), 'run_c3d5');
    const warnNote = await until(() => target.querySelector('#cloud .warn-line'), 'unconfirmed termination');
    expect([textOf(warnNote), phases(target).slice(-2), /^\$\d+\.\d\d so far$/.test(fact(target, 'Cost'))]).toEqual([
      'Termination not confirmed: the instance may still be billed. Settings › Cloud', ['now Releasing', 'next Released'], true,
    ]);
  });
});
