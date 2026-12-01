// @vitest-environment happy-dom
// The offline state: a failed request or dropped stream triggers a health probe; while offline it repeats until recovery.
import { flush } from 'fw';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import ConnectionStatus from '$lib/shell/ConnectionStatus';
import Topbar from '$lib/shell/Topbar';
import StatusBadge from '$lib/ui/StatusBadge';
import { CONNECT_TIMEOUT, hub, SLOW_CONNECT } from './index';
import { PROBE_DELAYS, Reach } from './reach';
import { Resource } from './resource';
import { HEALTH, healthy, jsonRes, mountShell, root, saveHub, stubFakeTimeout, teardownApi, tick } from './testHelpers.testing';
import type { Dataset } from './types';

describe('Reach', () => {
  beforeEach(() => vi.useFakeTimers());
  afterEach(teardownApi);

  it('goes offline only when the probe fails too, and back when one answers', async () => {
    let up = true;
    let probes = 0;
    const reach = new Reach();
    reach.reset(async () => { probes++; if (!up) throw new Error('down'); });
    reach.failed();
    await tick();
    expect([reach.offline, probes, reach.back]).toEqual([false, 1, 0]);
    up = false;
    reach.failed();
    reach.failed();
    await tick();
    expect([reach.offline, probes]).toEqual([true, 2]);
    reach.failed();
    await tick(PROBE_DELAYS[0]!);
    expect(probes).toBe(3);
    await tick(PROBE_DELAYS[1]!);
    expect(probes).toBe(4);
    up = true;
    await tick(PROBE_DELAYS[2]!);
    expect([reach.offline, probes, reach.back]).toEqual([false, 5, 1]);
    await tick(60_000);
    expect(probes).toBe(5);
  });

  it('comes back at once when any request answers, and stops probing', async () => {
    let probes = 0;
    const reach = new Reach();
    reach.reset(async () => { probes++; throw new Error('down'); });
    reach.failed();
    await tick();
    expect(reach.offline).toBe(true);
    reach.ok();
    expect([reach.offline, reach.back]).toEqual([false, 1]);
    await tick(60_000);
    expect(probes).toBe(1);
  });

  it('drops a suspicion when anything answers while its probe is out (review R1)', async () => {
    let reject!: (e: Error) => void;
    const reach = new Reach();
    reach.reset(() => new Promise((_, no) => (reject = no)));
    reach.failed();
    reach.ok();
    reject(new Error('timed out'));
    await tick();
    expect([reach.offline, reach.back]).toEqual([false, 0]);
    reach.failed();
    reject(new Error('down'));
    await tick();
    expect(reach.offline).toBe(true);
  });

  it('has nothing to probe without a server (the mock), and a new server forgets the outage', async () => {
    const reach = new Reach();
    reach.failed();
    await tick();
    expect(reach.offline).toBe(false);
    reach.reset(() => Promise.reject(new Error('down')));
    reach.failed();
    await tick();
    expect(reach.offline).toBe(true);
    reach.reset(null);
    expect([reach.offline, reach.back]).toEqual([false, 0]);
  });

  it('says what a suspicion found: up when the probe or any request answers, down when nothing does (stress s1-datasets-8)', async () => {
    let up = true;
    let probes = 0;
    const reach = new Reach();
    expect(await reach.suspect()).toBe(false);
    reach.reset(async () => { probes++; if (!up) throw new Error('down'); });
    const both = Promise.all([reach.suspect(), reach.suspect()]);
    await tick();
    expect([await both, probes, reach.back]).toEqual([[true, true], 1, 0]);
    up = false;
    const down = reach.suspect();
    await tick();
    expect([await down, reach.offline]).toEqual([false, true]);
    expect([await reach.suspect(), probes]).toEqual([false, 2]);
    const signals: AbortSignal[] = [];
    reach.reset((s) => (signals.push(s), new Promise(() => {})));
    const hung = reach.suspect();
    expect([signals.length, signals[0]!.aborted]).toEqual([1, false]);
    reach.ok();
    expect([signals[0]!.aborted, await hung]).toEqual([true, true]);
    reach.failed();
    expect([signals.length, signals[1]!.aborted]).toEqual([2, false]);
    reach.reset(null);
    expect(signals[1]!.aborted).toBe(true);
  });
});

describe('hub.offline with the server', () => {
  beforeEach(() => { saveHub(); vi.useFakeTimers(); });
  afterEach(teardownApi);

  it('stays online when the health probe gets an HTTP error: the server answered (review R2)', async () => {
    let health = 0;
    vi.stubGlobal('fetch', async (url: string) => {
      if (!url.endsWith('/api/health')) throw new TypeError('Failed to fetch');
      if (health++ === 0) return healthy();
      return health === 2 ? jsonRes({ error: { code: 'internal', message: 'boom' } }, 500) : new Response('<html>');
    });
    await hub.connect();
    await expect(hub.api.datasets()).rejects.toThrow();
    await tick();
    expect([health, hub.offline]).toEqual([2, false]);
    await expect(hub.api.datasets()).rejects.toThrow();
    await tick();
    expect([health, hub.offline]).toEqual([3, false]);
  });

  it('turns on when requests stop reaching it, the shell says so, and a failed list refetches by itself when it is back', async () => {
    let up = true;
    let lists = 0;
    vi.stubGlobal('fetch', async (url: string, init?: RequestInit) => {
      if (!up) throw new TypeError('Failed to fetch');
      if (url.endsWith('/api/health')) return healthy();
      if (init?.method === 'HEAD') return new Response(null, { status: 200 });
      return (lists++, jsonRes({ datasets: [] }));
    });
    await hub.connect();
    expect([hub.mode, hub.offline]).toEqual(['live', false]);
    const { el } = mountShell(() => (
      <><ConnectionStatus collapsed={false} /><Topbar onsearch={() => {}} /><StatusBadge run={{ status: 'running' }} plain /><StatusBadge run={{ status: 'completed' }} plain /></>
    ));
    const said = () => [el.querySelector('.conn .label')!.textContent!.trim(), el.querySelector('.topbar [role=status] .long')?.textContent?.trim() ?? ''];
    const held = () => [...el.querySelectorAll('.badge')].map((b) => b.classList.contains('held'));
    expect([said(), held()]).toEqual([['Connected', ''], [false, false]]);
    up = false;
    let r!: Resource<Dataset[]>;
    root(() => { r = new Resource((s) => hub.api.datasets(s)); });
    flush();
    await tick();
    expect(r.error).toBeDefined();
    expect(hub.offline).toBe(true);
    flush();
    expect([said(), held()]).toEqual([['Server offline', "Can't reach folo serve. Retrying…"], [true, false]]);
    up = true;
    await tick(PROBE_DELAYS[0]!);
    flush();
    await tick();
    expect([hub.offline, r.error, r.data, lists]).toEqual([false, undefined, [], 1]);
    expect([said(), held()]).toEqual([['Connected', ''], [false, false]]);
  });

  it('brings Studio back online when a weights download or tag HEAD answers, and flags mid-body download failures', async () => {
    let up = true;
    let breakBody = false;
    let healthProbes = 0;
    vi.stubGlobal('fetch', async (url: string, init?: RequestInit) => {
      if (!up) throw new TypeError('Failed to fetch');
      if (url.endsWith('/api/health')) return (healthProbes++, healthy());
      if (url.endsWith('/api/runs') && init?.method === 'HEAD') return new Response(null, { status: 200 });
      if (url.includes('/weights') && init?.method === 'HEAD') return new Response(null, { status: 200, headers: { etag: '"v1"' } });
      if (url.includes('/weights')) {
        const r = new Response(new Uint8Array([1, 2, 3]), { status: 200 });
        if (breakBody) { up = false; vi.spyOn(r, 'arrayBuffer').mockRejectedValue(new TypeError('network reset')); }
        return r;
      }
      return jsonRes({});
    });
    await hub.connect();
    up = false;
    await expect(hub.api.datasets()).rejects.toThrow();
    await tick();
    expect(hub.offline).toBe(true);
    up = true;
    expect(await hub.api.modelWeightsTag('m1')).toBe('"v1"');
    expect(hub.offline).toBe(false);
    const probesBefore = healthProbes;
    breakBody = true;
    await expect(hub.api.modelWeights('m1')).rejects.toMatchObject({ status: 0, code: 'network' });
    await tick();
    expect(hub.offline).toBe(true);
    up = true;
    await tick(PROBE_DELAYS[0]!);
    expect(hub.offline).toBe(false);
    expect(healthProbes).toBeGreaterThan(probesBefore);
  });

  it('does not self-abort a successful health probe before its response body is read', async () => {
    let up = true;
    const probeSignals: AbortSignal[] = [];
    let [bodyReads, bodyAborts] = [0, 0];
    vi.stubGlobal('fetch', async (url: string, init?: RequestInit) => {
      if (!up) throw new TypeError('Failed to fetch');
      if (url.endsWith('/api/health')) {
        const signal = init?.signal;
        if (signal) probeSignals.push(signal);
        const body = JSON.stringify(HEALTH);
        const r = new Response(body, { status: 200, headers: { 'content-type': 'application/json' } });
        vi.spyOn(r, 'text').mockImplementation(async () => {
          bodyReads++;
          if (signal?.aborted) { bodyAborts++; throw new DOMException('aborted', 'AbortError'); }
          return body;
        });
        return r;
      }
      if (init?.method === 'HEAD') return new Response(null, { status: 200 });
      return jsonRes({ datasets: [] });
    });
    await hub.connect();
    up = false;
    await expect(hub.api.datasets()).rejects.toThrow();
    await tick();
    expect(hub.offline).toBe(true);
    up = true;
    const [before, readsBefore] = [probeSignals.length, bodyReads];
    await tick(PROBE_DELAYS[0]!);
    expect(hub.offline).toBe(false);
    expect(probeSignals.length).toBeGreaterThanOrEqual(before + 1);
    expect(bodyReads).toBeGreaterThan(readsBefore);
    expect([bodyAborts, probeSignals.slice(before).every((s) => !s.aborted)]).toEqual([0, true]);
  });
});

describe('the first connect (v-shell N1, v-models-label N1)', () => {
  beforeEach(() => { saveHub(); vi.useFakeTimers(); });
  afterEach(teardownApi);

  const after = (ms: number, init: RequestInit | undefined, answer: () => Response) =>
    new Promise<Response>((ok, no) => {
      const t = setTimeout(() => ok(answer()), ms);
      init?.signal?.addEventListener('abort', () => { clearTimeout(t); no(new DOMException('aborted', 'AbortError')); });
    });

  it('waits out a slow first answer as offline, never as demo data, and goes live when it comes', async () => {
    let health = 0;
    vi.stubGlobal('fetch', (url: string, init?: RequestInit) =>
      url.endsWith('/api/health') ? (health++, after(SLOW_CONNECT + 4000, init, healthy)) : Promise.reject(new TypeError('Failed to fetch')),
    );
    const { el } = mountShell(() => <ConnectionStatus collapsed={false} />);
    const label = () => el.querySelector('.conn .label')!.textContent!.trim();
    const connected = hub.connect();
    flush();
    expect([hub.mode, hub.offline, label()]).toEqual(['connecting', false, 'Connecting…']);
    await tick(SLOW_CONNECT);
    await connected;
    flush();
    expect([hub.mode, hub.offline, label(), health]).toEqual(['connecting', true, 'Server offline', 1]);
    await tick(4000);
    flush();
    expect([hub.mode, hub.offline, label(), health, hub.api.mock]).toEqual(['live', false, 'Connected', 1, false]);
  });

  it('asks again while nothing answers (or a dev proxy answers 500), and goes live with the first answer', async () => {
    let health = 0;
    vi.stubGlobal('fetch', async (url: string) => {
      if (!url.endsWith('/api/health')) throw new TypeError('Failed to fetch');
      if (++health === 1) throw new TypeError('Failed to fetch');
      return health === 2 ? new Response('', { status: 500 }) : healthy();
    });
    await hub.connect();
    expect([hub.mode, hub.offline, health]).toEqual(['connecting', true, 1]);
    await tick(PROBE_DELAYS[0]!);
    expect([hub.mode, hub.offline, health]).toEqual(['connecting', true, 2]);
    await tick(PROBE_DELAYS[1]!);
    expect([hub.mode, hub.offline, health]).toEqual(['live', false, 3]);
    await tick(60_000);
    expect(health).toBe(3);
  });

  it('gives a check that hangs CONNECT_TIMEOUT, then asks again; a reconnect supersedes the waiting one', async () => {
    let health = 0;
    vi.stubGlobal('fetch', (url: string, init?: RequestInit) => {
      if (init?.method === 'HEAD') return Promise.resolve(new Response(null, { status: 200 }));
      return ++health === 1 ? after(10 * CONNECT_TIMEOUT, init, healthy) : Promise.resolve(healthy());
    });
    stubFakeTimeout();
    const connected = hub.connect();
    await tick(SLOW_CONNECT);
    await connected;
    expect([hub.offline, health]).toEqual([true, 1]);
    await tick(CONNECT_TIMEOUT - SLOW_CONNECT);
    expect([hub.mode, health]).toEqual(['connecting', 1]);
    await tick(PROBE_DELAYS[0]!);
    expect([hub.mode, hub.offline, health]).toEqual(['live', false, 2]);
    vi.restoreAllMocks();

    health = 0;
    let heads = 0;
    vi.stubGlobal('fetch', async (url: string, init?: RequestInit) => {
      if (init?.method === 'HEAD') heads++;
      else if (url.endsWith('/api/health')) health++;
      throw new TypeError('Failed to fetch');
    });
    await hub.connect();
    await hub.connect();
    expect([hub.mode, hub.offline, health]).toEqual(['connecting', true, 2]);
    await tick(PROBE_DELAYS[0]!);
    expect([health, heads]).toEqual([3, 3]);
  });
});
