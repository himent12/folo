// @vitest-environment happy-dom
// CloudPanel handover phases, instance cost ledger polling, worker-silent warnings, and Run page cloud SSE integration.
import { flush as flushSync, signal } from 'fw';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { RunEventHandlers } from '$lib/api/client';
import { hub } from '$lib/api/index';
import { MockApi } from '$lib/api/mock';
import type { CloudInstance } from '$lib/api/types';
import { parse, router } from '$lib/router';
import Run from '../Run';
import CloudPanel from './CloudPanel';
import { createDomEnv, makeCloud, normText, until } from './testHelpers';

const env = createDomEnv();
const phases = () => [...env.target.querySelectorAll('#cloud .phases li')].map((li) => `${li.getAttribute('data-state')} ${normText(li.querySelector('.name'))}`);
const fact = (label: string) => normText([...env.target.querySelectorAll('#cloud .facts > div')].find((d) => normText(d.querySelector('dt')) === label)?.querySelector('dd'));

beforeEach(() => env.setup({ mock: true }));
afterEach(() => env.teardown());

describe('CloudPanel', () => {
  beforeEach(() => {
    vi.useFakeTimers({ toFake: ['Date'] });
    vi.setSystemTime(new Date(2026, 10, 9, 12, 0));
  });

  it('shows phases, transfer progress, facts, released cost, unknown phases, failed/remote steps', () => {
    env.mount(() => <CloudPanel cloud={makeCloud()} provider="RunPod" />);
    expect(phases()).toEqual(['done Provisioning', 'done Booting', 'now Uploading data', 'next Training', 'next Collecting weights', 'next Releasing', 'next Released']);
    expect(normText(env.target.querySelector('#cloud .xfer'))).toBe('1.2 of 4.8 GiB');
    expect(env.target.querySelector('#cloud [role="progressbar"]')?.getAttribute('aria-valuenow')).toBe('25');
    expect(fact('Instance')).toBe('RTX 4090 · 24.0 GiB · Secure Cloud');
    expect(env.target.querySelector('#cloud .facts a')?.getAttribute('href')).toBe('#/settings?section=cloud');
    expect(fact('Cost')).toBe('$0.42 so far');
    expect(fact('Limit')).toBe('12 h · stops by 13:00');
    expect(fact('Last checkpoint copy')).toBe('none yet');

    env.mount(() => <CloudPanel cloud={makeCloud({ phase: 'released', progress: null, cost_usd: 1.84 })} provider="RunPod" />);
    expect(phases().every((p) => p.startsWith('done'))).toBe(true);
    expect(fact('Cost')).toBe('$1.84');
    expect(fact('Limit')).toBe('12 h');

    env.mount(() => <CloudPanel cloud={makeCloud({ phase: 'migrating', progress: null, cost_usd: null, instance_id: null })} provider="Lab" />);
    expect(phases().at(-1)).toBe('now migrating');
    expect(fact('Cost')).toBe('not billed');
    expect(env.target.querySelector('#cloud .facts a')).toBeNull();

    env.mount(() => <CloudPanel cloud={makeCloud({ phase: 'released', progress: null, ended_in: 'syncing' })} provider="RunPod" run={{ status: 'failed' }} />);
    expect(phases()).toEqual(['done Provisioning', 'done Booting', 'failed Uploading data', 'skipped Training', 'skipped Collecting weights', 'done Releasing', 'done Released']);
    expect(fact('Last checkpoint copy')).toBe('none');

    env.mount(() => <CloudPanel cloud={makeCloud({ provider: 'remote', instance_id: null, phase: 'training', progress: null, cost_usd: null })} provider="Remote FOLO server" provisions={false} />);
    expect(phases()).toEqual(['done Connecting', 'done Uploading data', 'now Training', 'next Collecting weights', 'next Done']);
    expect(fact('GPU')).toBe('RTX 4090 · 24.0 GiB · Secure Cloud');
    expect(fact('Instance')).toBe('');
  });

  it('takes a released run’s cost from its instance, and never another run’s', async () => {
    vi.useRealTimers();
    const inst = (id: string, status: CloudInstance['status'], cost: number): CloudInstance =>
      ({ id, status, cost_usd: cost, offer: makeCloud().offer, error: null }) as CloudInstance;
    const answer = vi.spyOn(hub.api, 'cloudInstances').mockResolvedValue([inst('ci_2', 'terminating', 9.99), inst('ci_1', 'terminated', 1.91)]);
    const cloud = signal(makeCloud({ phase: 'released', progress: null, cost_usd: 1.84, ended_in: 'collecting' }));
    env.mount(() => <CloudPanel cloud={cloud.get()} provider="RunPod" run={{ status: 'completed' }} />);
    await until(() => fact('Cost') === '$1.91', 'ledger cost');
    expect(env.target.querySelector('#cloud .warn-line')).toBeNull();

    let answerLater: (v: CloudInstance[]) => void = () => {};
    answer.mockReturnValueOnce(new Promise((r) => (answerLater = r)));
    cloud.set(makeCloud({ phase: 'released', progress: null, cost_usd: 0.5, instance_id: 'ci_3', ended_in: 'collecting' }));
    flushSync();
    expect(fact('Cost')).toBe('$0.50');
    expect(env.target.querySelector('#cloud .warn-line')).toBeNull();
    answerLater([inst('ci_2', 'terminating', 9.99)]);
    await until(() => answer.mock.calls.length >= 2, 'second lookup');
    flushSync();
    expect(fact('Cost')).toBe('$0.50');
    expect(env.target.querySelector('#cloud .warn-line')).toBeNull();
  });

  it('shows worker-silent warning and advances relative checkpoint copy timestamps', () => {
    vi.useFakeTimers({ toFake: ['Date', 'setInterval', 'clearInterval'] });
    vi.setSystemTime(new Date(2026, 10, 9, 12, 0));
    const synced = new Date(2026, 10, 9, 11, 59, 50).toISOString();
    const silent = new Date(2026, 10, 9, 11, 59, 55).toISOString();
    env.mount(() => <CloudPanel cloud={makeCloud({ phase: 'training', progress: null, synced, unanswered_since: silent })} provider="RunPod" />);
    expect(normText(env.target.querySelector('#cloud .warn-line'))).toBe('The worker has not answered since 11:59. FOLO keeps asking; the run may still be training or waiting there.');
    expect(fact('Last checkpoint copy')).toBe('just now');
    vi.advanceTimersByTime(90_000);
    flushSync();
    expect(fact('Last checkpoint copy')).toBe('2m ago');
  });

  it('retries unreadable ledger and skips unconfirmed polls while connecting or in flight (#309)', async () => {
    vi.useFakeTimers({ toFake: ['setInterval', 'clearInterval', 'setTimeout', 'clearTimeout'] });
    const answer = vi.spyOn(hub.api, 'cloudInstances').mockRejectedValue(new Error('down'));
    const releasedCloud = makeCloud({ phase: 'released', progress: null, ended_in: 'collecting' });
    env.mount(() => <CloudPanel cloud={releasedCloud} provider="RunPod" run={{ status: 'completed' }} />);
    const note = await until(() => env.target.querySelector('#cloud .warn-line'), 'ledger error note');
    expect(normText(note)).toBe('Could not check that the instance is terminated. Settings › Cloud');
    answer.mockResolvedValue([{ id: 'ci_1', status: 'terminated', cost_usd: 1.2, offer: makeCloud().offer, error: null } as CloudInstance]);
    vi.advanceTimersByTime(30_000);
    await until(() => !env.target.querySelector('#cloud .warn-line') && fact('Cost') === '$1.20', 'ledger recovery');

    const prevMode = hub.mode;
    try {
      let calls = 0;
      let releaseSecond!: () => void;
      answer.mockReset().mockImplementation(async () => {
        if (++calls === 2) await new Promise<void>((r) => (releaseSecond = r));
        return [{ id: 'ci_1', status: 'terminating', cost_usd: 1.2, offer: makeCloud().offer, error: 'timeout' } as CloudInstance];
      });
      env.mount(() => <CloudPanel cloud={releasedCloud} provider="RunPod" run={{ status: 'completed' }} />);
      await until(() => env.target.querySelector('#cloud .warn-line'), 'unconfirmed warning');
      expect(answer).toHaveBeenCalledTimes(1);

      hub.mode = 'connecting';
      flushSync();
      vi.advanceTimersByTime(30_000);
      expect(answer).toHaveBeenCalledTimes(1);

      hub.mode = 'mock';
      flushSync();
      vi.advanceTimersByTime(30_000);
      expect(answer).toHaveBeenCalledTimes(2);
      vi.advanceTimersByTime(30_000);
      expect(answer).toHaveBeenCalledTimes(2);
      releaseSecond();
      await Promise.resolve();
    } finally {
      hub.mode = prevMode;
    }
  });
});

describe('Run: a cloud run', () => {
  async function open(api: MockApi, id: string) {
    hub.api = api;
    router.route = parse(`#/runs/${id}`);
    env.mount(() => <Run />);
    await until(() => env.target.querySelector('#cloud .phases'), 'Cloud panel');
  }

  it('titles the waiting state by phase without queue controls and follows live cloud SSE events', async () => {
    const api = new MockApi('cloud-upload', 0);
    let handlers: RunEventHandlers = {};
    vi.spyOn(api, 'runEvents').mockImplementation((_id, h) => ((handlers = h), () => {}));
    await open(api, 'run_c9e4');
    const callout = await until(() => env.target.querySelector('.callout'), 'waiting state');
    expect(normText(callout.querySelector('.c-title'))).toMatch(/^Uploading data · \d+%$/);
    expect(normText(callout.querySelector('.c-msg'))).toMatch(/ of 460\.0 MiB sent\. Training starts once the dataset is there\.$/);
    expect(env.target.querySelector('#queue')).toBeNull();
    expect(normText(callout)).not.toContain('queue');
    expect(normText(env.target.querySelector('.dev.cloud'))).toBe('RunPod · RTX 4090');
    expect(phases().find((p) => p.startsWith('now'))).toBe('now Uploading data');

    const run = await api.run('run_c9e4');
    handlers.cloud?.({ ...run.cloud!, phase: 'provisioning', progress: null, instance_id: null });
    await until(() => normText(env.target.querySelector('.callout .c-title')) === 'Provisioning an RTX 4090 at RunPod', 'provisioning title');
    expect(phases().find((p) => p.startsWith('now'))).toBe('now Provisioning');
    handlers.cloud?.({ ...run.cloud!, phase: 'booting', progress: null });
    await until(() => normText(env.target.querySelector('.callout .c-title')) === 'Booting the instance', 'booting title');
  });

  it('toggles Worker not answering header badge and shows finished released / unconfirmed cloud panels', async () => {
    const api = new MockApi('cloud-training', 0);
    let handlers: RunEventHandlers = {};
    vi.spyOn(api, 'runEvents').mockImplementation((_id, h) => ((handlers = h), () => {}));
    const id = (await api.runs()).find((r) => r.cloud && r.status === 'running')!.id;
    await open(api, id);
    const run = await api.run(id);
    const badges = () => [...env.target.querySelectorAll('.badge')].map(normText);
    expect(badges()).not.toContain('Worker not answering');
    handlers.cloud?.({ ...run.cloud!, unanswered_since: new Date().toISOString() });
    await until(() => badges().includes('Worker not answering'), 'badge shown');
    handlers.cloud?.({ ...run.cloud!, unanswered_since: null });
    await until(() => !badges().includes('Worker not answering'), 'badge gone');

    await open(new MockApi('normal', 0), 'run_c3d5');
    expect(phases().every((p) => p.startsWith('done'))).toBe(true);
    expect(fact('Cost')).toMatch(/^\$\d+\.\d\d$/);
    expect(env.target.querySelector('#cloud .warn-line')).toBeNull();

    await open(new MockApi('cloud-trouble', 0), 'run_c3d5');
    const note = await until(() => env.target.querySelector('#cloud .warn-line'), 'unconfirmed termination');
    expect(normText(note)).toBe('Termination not confirmed: the instance may still be billed. Settings › Cloud');
    expect(phases().slice(-2)).toEqual(['now Releasing', 'next Released']);
    expect(fact('Cost')).toMatch(/^\$\d+\.\d\d so far$/);
  });
});
