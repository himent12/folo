// @vitest-environment happy-dom
// Spot preemption & automatic checkpoint-resume detection, CloudPanel recovery UI, and live Run SSE integration.
import { flush as flushSync } from 'fw';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { AppendLog } from '$lib/api/appendLog';
import type { RunEventHandlers } from '$lib/api/client';
import { hub } from '$lib/api/index';
import { MockApi } from '$lib/api/mock';
import type { LogLine } from '$lib/api/types';
import { parse, router } from '$lib/router';
import RunPage from '../Run';
import CloudPanel from './CloudPanel';
import { parseSpotRecovery, SpotRecoveryTracker, type SpotRecoveryRun } from './cloudRecovery';
import { createDomEnv, makeCloud, makeLog, normText, until } from './testHelpers';

const env = createDomEnv();
const warn = (m: string, level: LogLine['level'] = 'warn') => makeLog(m, level, '2026-11-27T10:00:00Z');
const autoLine = (ep: number, att: number, max: number, extra = '') =>
  warn(`worker preempted or lost (gone); auto-resuming from synced checkpoint weights/last.folo (epoch ${ep}, attempt ${att}/${max}${extra})`);
const tookLine = (id = 'r_worker_2') => warn(`the worker took the run as ${id}`, 'info');
const spotCloud = (extra = {}) => makeCloud({ instance_id: null, phase: 'provisioning', progress: null, synced: new Date(Date.now() - 60_000).toISOString(), ...extra });

beforeEach(() => env.setup({ mock: true }));
afterEach(() => env.teardown());

describe('parseSpotRecovery & SpotRecoveryTracker', () => {
  it('returns null when no preemption or spot recovery occurred', () => {
    expect(
      parseSpotRecovery(spotCloud({ phase: 'training' }), { status: 'running', error: null }, [
        warn('launching RTX 4090 at RunPod (30 GB disk)', 'info'),
        warn('the worker answers: FOLO 0.9.0 training on gpu:0', 'info'),
      ]),
    ).toBeNull();
  });

  it('tracks releasing -> recovering -> resumed and counts only completed worker handoffs', () => {
    const rel = [warn('releasing the preempted instance before resuming on a new worker', 'info')];
    const releasing = parseSpotRecovery(spotCloud({ phase: 'training', instance_id: 'ci_old' }), { status: 'running', error: null }, rel)!;
    expect(releasing.kind).toBe('recovering');
    expect(releasing.summary).toContain('releasing the preempted worker');

    const lines = [...rel, autoLine(12, 1, 3, ' after 5.0s backoff')];
    const recovering = parseSpotRecovery(spotCloud({ phase: 'provisioning' }), { status: 'running', error: null }, lines)!;
    expect(recovering).toMatchObject({ kind: 'recovering', attempts: 1, maxAttempts: 3, resumeEpoch: 12, backoffSeconds: 5, badge: 'Spot auto-resume 1/3' });
    expect(recovering.summary).toContain('not a permanent failure');
    expect(recovering.summary).toContain('epoch 12');

    const resumed = parseSpotRecovery(spotCloud({ phase: 'training', instance_id: 'ci_2' }), { status: 'running', error: null }, [...lines, tookLine()])!;
    expect(resumed).toMatchObject({ kind: 'resumed', badge: 'Auto-resumed (1×)' });
    expect(resumed.summary).toContain('1 spot preemption');

    const multiTry = parseSpotRecovery(spotCloud({ phase: 'training', instance_id: 'ci_3' }), { status: 'running', error: null }, [...lines, autoLine(12, 2, 3), tookLine('r_worker_3')])!;
    expect(multiTry).toMatchObject({ kind: 'resumed', attempts: 1, badge: 'Auto-resumed (1×)' });
  });

  it.each([
    [
      'failed replacement on attempt 1',
      { phase: 'released' as const, ended_in: 'booting' as const },
      { status: 'failed' as const, error_code: 'cloud_boot_failed', error: 'boot timeout' },
      [autoLine(4, 1, 3)],
      { kind: 'failed', attempts: 1, badge: 'Spot recovery failed' },
      ['attempt 1 of 3 failed', 'Permanent failure'],
    ],
    [
      'failed replacement after 1 earlier recovery',
      { phase: 'released' as const, ended_in: 'syncing' as const },
      { status: 'failed' as const, error_code: 'cloud_sync_failed', error: 'syncing dataset failed' },
      [autoLine(4, 1, 3), tookLine(), autoLine(9, 2, 3)],
      { kind: 'failed', attempts: 2, badge: 'Spot recovery failed' },
      ['after 1 earlier recovery'],
    ],
    [
      'exhausted retries',
      { phase: 'released' as const, ended_in: 'training' as const },
      { status: 'failed' as const, error_code: 'cloud_instance_lost', error: 'gone; automatic checkpoint resume exhausted all 3 attempt(s)' },
      [],
      { kind: 'exhausted', attempts: 3, maxAttempts: 3, badge: 'Auto-resume exhausted' },
      ['Permanent failure'],
    ],
    [
      'no synced checkpoint',
      { phase: 'released' as const, ended_in: 'training' as const },
      { status: 'failed' as const, error_code: 'cloud_instance_lost', error: 'no synced checkpoint (weights/last.folo) is available to auto-resume from' },
      [],
      { kind: 'no_checkpoint', badge: 'Preempted · no checkpoint' },
      ['no resumable synced checkpoint'],
    ],
    [
      'stopped during recovery',
      { phase: 'released' as const, ended_in: 'provisioning' as const },
      { status: 'stopped' as const, error: null },
      [autoLine(4, 2, 3), warn('the time limit of 12 h ended the run during preemption recovery', 'info')],
      { kind: 'stopped', badge: 'Stopped during spot recovery' },
      ['attempt 2 of 3'],
    ],
  ])('classifies %s distinctly', (_label, cloudOver, run, logs, expected, snippets) => {
    const res = parseSpotRecovery(spotCloud(cloudOver), run as SpotRecoveryRun, logs)!;
    expect(res).toMatchObject(expected);
    for (const s of snippets) expect(res.summary).toContain(s);
  });

  it('resets prior preemption history across manual-resume boundaries', () => {
    const logs = [
      autoLine(4, 1, 1),
      warn('the worker stopped answering; automatic checkpoint resume exhausted all 1 attempt(s)'),
      warn('resuming from weights/last.folo', 'info'),
      warn('launching RTX 4090 at RunPod (30 GB disk)', 'info'),
    ];
    expect(parseSpotRecovery(spotCloud({ phase: 'provisioning' }), { status: 'running', error: null }, logs)).toBeNull();
    expect(parseSpotRecovery(spotCloud({ phase: 'released', ended_in: 'training' }), { status: 'failed', error_code: 'oom', error: 'CUDA out of memory' }, logs)).toBeNull();
  });

  it('tracks SSE logs incrementally, memoizes unchanged results, preserves truncated tails, and resets on run switch', () => {
    const appendLog = new AppendLog<LogLine>();
    const tracker = new SpotRecoveryTracker();
    const cloud = spotCloud({ phase: 'provisioning' });
    const run = { id: 'r_spot_1', status: 'running' as const, error: null };

    expect(tracker.sync(appendLog, cloud, run)).toBeNull();
    appendLog.push(autoLine(7, 1, 3));
    const first = tracker.sync(appendLog, cloud, run)!;
    expect(first.attempts).toBe(1);

    appendLog.push(warn('step 100 loss 0.42', 'info'));
    expect(tracker.sync(appendLog, cloud, run)).toBe(first);

    appendLog.push(tookLine('r_w2'));
    const resumed = tracker.sync(appendLog, spotCloud({ phase: 'training', instance_id: 'ci_2' }), run)!;
    expect(resumed.kind).toBe('resumed');

    appendLog.replace([warn('step 5000 loss 0.12', 'info')]);
    expect(tracker.sync(appendLog, spotCloud({ phase: 'training', instance_id: 'ci_2' }), run)).toBe(resumed);

    appendLog.replace([warn('launching RTX 4090 at RunPod (30 GB disk)', 'info')]);
    expect(tracker.sync(appendLog, cloud, { id: 'r_spot_2', status: 'running', error: null })).toBeNull();
  });

  it.each([
    ['structured recovering', { phase: 'provisioning' as const }, { status: 'running' as const, error: null, cloud_preemption: { retries: 2, max_retries: 5, recovering: true } }, [], { kind: 'recovering', badge: 'Spot auto-resume 2/5', attempts: 2, maxAttempts: 5 }],
    ['structured resumed', { phase: 'training' as const }, { status: 'running' as const, error: null, cloud_preemption: { retries: 2, max_retries: 5, recovering: false, preempted_instances: ['ci_1', 'ci_2'] } }, [], { kind: 'resumed', badge: 'Auto-resumed (2×)' }],
    ['structured exhausted', { phase: 'released' as const, ended_in: 'training' as const }, { status: 'failed' as const, error_code: 'cloud_instance_lost', error: 'worker gone; automatic checkpoint resume exhausted all 5 attempt(s)', cloud_preemption: { retries: 5, max_retries: 5, recovering: false } }, [], { kind: 'exhausted', badge: 'Auto-resume exhausted', maxAttempts: 5 }],
    ['stale recovering cleared by training phase', { phase: 'training' as const }, { status: 'running' as const, error: null, cloud_preemption: { retries: 1, max_retries: 1, recovering: true } }, [autoLine(4, 1, 3)], { kind: 'resumed', badge: 'Auto-resumed (1×)' }],
    ['truncated tail preserves count', { phase: 'training' as const }, { status: 'running' as const, error: null, cloud_preemption: { retries: 2, max_retries: 3, recovering: false } }, [autoLine(9, 2, 3), tookLine('r_w3')], { kind: 'resumed', attempts: 2, badge: 'Auto-resumed (2×)' }],
    ['manually ended replacement not exhausted', { phase: 'released' as const, ended_in: 'training' as const }, { status: 'failed' as const, error_code: 'cloud_instance_lost', error: 'the worker was ended before the run finished', cloud_preemption: { retries: 1, max_retries: 1, recovering: false } }, [autoLine(4, 1, 1), tookLine('r_w2')], { kind: 'resumed', badge: 'Auto-resumed (1×)' }],
    ['replacement boot failed without logs', { phase: 'released' as const, ended_in: 'booting' as const }, { status: 'failed' as const, error_code: 'cloud_boot_failed', error: 'timeout', cloud_preemption: { retries: 1, max_retries: 3, recovering: false } }, [], { kind: 'failed', badge: 'Spot recovery failed' }],
    ['retries=0 disabled', { phase: 'training' as const }, { status: 'running' as const, error: null, cloud_preemption: { retries: 0, max_retries: 0, recovering: false } }, [], null],
  ])('handles structured cloud_preemption: %s', (_label, cloudOver, run, logs, expected) => {
    const res = parseSpotRecovery(spotCloud(cloudOver), run as SpotRecoveryRun, logs);
    if (expected === null) expect(res).toBeNull();
    else expect(res).toMatchObject(expected);
  });
});

describe('CloudPanel & Run spot preemption recovery UI', () => {
  const fact = (label: string) => normText([...env.target.querySelectorAll('#cloud .facts > div')].find((d) => normText(d.querySelector('dt')) === label)?.querySelector('dd'));

  it('renders recovering and failed badges, alert roles, attempt counters, and configured policy', () => {
    const recovering = parseSpotRecovery(spotCloud({ phase: 'booting' }), { status: 'running', error: null }, [autoLine(12, 1, 3, ' after 5.0s backoff')])!;
    env.mount(() => <CloudPanel cloud={spotCloud({ phase: 'booting' })} provider="RunPod" run={{ status: 'running' }} recovery={recovering} />);
    expect(normText(env.target.querySelector('[data-spot-recovery-badge="recovering"]'))).toBe('Spot auto-resume 1/3');
    expect(normText(env.target.querySelector('[data-spot-recovery="recovering"]'))).toContain('not a permanent failure');
    expect(fact('Spot recoveries')).toBe('1 of 3 · epoch 12');

    const failed = parseSpotRecovery(spotCloud({ phase: 'released', ended_in: 'booting' }), { status: 'failed', error_code: 'cloud_boot_failed', error: 'boot failed' }, [autoLine(5, 1, 3)])!;
    env.mount(() => <CloudPanel cloud={spotCloud({ phase: 'released', ended_in: 'booting' })} provider="RunPod" run={{ status: 'failed', error_code: 'cloud_boot_failed' }} recovery={failed} />);
    expect(normText(env.target.querySelector('[data-spot-recovery-badge="failed"]'))).toBe('Spot recovery failed');
    const lineEl = env.target.querySelector('[data-spot-recovery="failed"]')!;
    expect(lineEl.getAttribute('role')).toBe('alert');
    expect(normText(lineEl)).toContain('Permanent failure');
    expect(fact('Spot recoveries')).toBe('1 of 3 · failed');

    for (const [maxRetries, expected] of [[0, 'Disabled'], [5, 'Up to 5 retries']] as const) {
      env.mount(() => <CloudPanel cloud={spotCloud({ phase: 'training' })} provider="RunPod" run={{ status: 'running' }} preemption={{ retries: 0, max_retries: maxRetries, recovering: false }} />);
      expect(fact('Spot auto-resume')).toBe(expected);
    }
  });

  it('surfaces live SSE spot preemption recovery on the Run page and switches to resumed once replacement takes over', async () => {
    const api = new MockApi('cloud-training', 0);
    let handlers: RunEventHandlers = {};
    vi.spyOn(api, 'runEvents').mockImplementation((_id, h) => ((handlers = h), () => {}));
    const run = (await api.runs()).find((r) => r.cloud && r.status === 'running')!;
    hub.api = api;
    router.route = parse(`#/runs/${run.id}`);
    env.mount(() => <RunPage />);
    await until(() => env.target.querySelector('#cloud .phases'), 'CloudPanel');

    handlers.cloud?.({ ...run.cloud!, phase: 'provisioning', instance_id: null, progress: null });
    handlers.log?.(autoLine(5, 1, 3, ' after 5.0s backoff'));
    await until(() => env.target.querySelector('[data-spot-recovery="recovering"]'), 'spot recovery UI');
    expect([...env.target.querySelectorAll('.status-row .badge')].map(normText)).toContain('Spot auto-resume 1/3');
    expect(fact('Spot recoveries')).toBe('1 of 3 · epoch 5');

    handlers.log?.(tookLine('r_worker_replacement'));
    handlers.cloud?.({ ...run.cloud!, phase: 'training', instance_id: 'ci_replacement' });
    await until(() => env.target.querySelector('[data-spot-recovery="resumed"]'), 'resumed UI');
    expect([...env.target.querySelectorAll('.status-row .badge')].map(normText)).not.toContain('Spot auto-resume 1/3');
    expect(normText(env.target.querySelector('[data-spot-recovery-badge="resumed"]'))).toBe('Auto-resumed (1×)');
  });
});
