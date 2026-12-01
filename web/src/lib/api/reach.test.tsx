// @vitest-environment happy-dom
// Server reachability (`Reach`), mid-session access/token checks (`Access`), and initial connect behavior.
import { flush } from 'fw';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import ConnectionStatus from '$lib/shell/ConnectionStatus';
import Topbar from '$lib/shell/Topbar';
import StatusBadge from '$lib/ui/StatusBadge';
import { REFUSES_ACCESS, TOKEN_WALL, type AccessAnswer } from './handshake';
import { CONNECT_TIMEOUT, hub, SLOW_CONNECT } from './index';
import { Access, PROBE_DELAYS, Reach } from './reach';
import { Resource } from './resource';
import { deferred, HEALTH, healthy, jsonRes, mountShell, onTeardown, root, saveHub, stubFakeTimeout, teardownApi, tick, unauthorizedRes } from './testHelpers.testing';
import type { Dataset } from './types';

afterEach(teardownApi);

describe('Reach', () => {
  beforeEach(() => vi.useFakeTimers());

  it('goes offline only when health probe fails, retries on schedule, and recovers on probe or ok()', async () => {
    let [up, probes] = [true, 0];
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

    let p2 = 0;
    const r2 = new Reach();
    r2.reset(async () => { p2++; throw new Error('down'); });
    r2.failed();
    await tick();
    expect(r2.offline).toBe(true);
    r2.ok();
    expect([r2.offline, r2.back]).toEqual([false, 1]);
    await tick(60_000);
    expect(p2).toBe(1);
  });

  it('drops in-flight suspicion on ok(), ignores mock/null reset, and deduplicates/aborts suspect()', async () => {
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
    reach.reset(null);
    expect([reach.offline, reach.back]).toEqual([false, 0]);
    reach.failed();
    await tick();
    expect(reach.offline).toBe(false);

    let [up, probes] = [true, 0];
    const r2 = new Reach();
    expect(await r2.suspect()).toBe(false);
    r2.reset(async () => { probes++; if (!up) throw new Error('down'); });
    const both = Promise.all([r2.suspect(), r2.suspect()]);
    await tick();
    expect([await both, probes, r2.back]).toEqual([[true, true], 1, 0]);
    up = false;
    const down = r2.suspect();
    await tick();
    expect([await down, r2.offline]).toEqual([false, true]);
    expect([await r2.suspect(), probes]).toEqual([false, 2]);
    const signals: AbortSignal[] = [];
    r2.reset((s) => (signals.push(s), new Promise(() => {})));
    const hung = r2.suspect();
    expect([signals.length, signals[0]!.aborted]).toEqual([1, false]);
    r2.ok();
    expect([signals[0]!.aborted, await hung]).toEqual([true, true]);
    r2.failed();
    expect([signals.length, signals[1]!.aborted]).toEqual([2, false]);
    r2.reset(null);
    expect(signals[1]!.aborted).toBe(true);
  });
});

describe('Access', () => {
  beforeEach(() => vi.useFakeTimers());

  const held = () => {
    const asked: ((a: AccessAnswer) => void)[] = [];
    const signals: AbortSignal[] = [];
    const access = new Access();
    access.reset((s) => (signals.push(s), new Promise<AccessAnswer>((answer) => asked.push(answer))));
    return { access, asked, signals };
  };

  it('deduplicates refusals, retries until let in, handles queued #again, and respects 403/null', async () => {
    const { access, asked } = held();
    const seen = access.checks;
    for (let i = 0; i < 20; i++) access.refused(seen);
    expect([asked.length, access.refusal]).toEqual([1, null]);
    asked[0]!(401);
    await tick();
    expect(access.refusal).toBe(401);
    access.refused(access.checks);
    expect(asked.length).toBe(1);
    await tick(PROBE_DELAYS[0]!);
    expect(asked.length).toBe(2);
    asked[1]!(null);
    await tick(PROBE_DELAYS[1]!);
    expect([asked.length, access.refusal]).toEqual([3, 401]);
    asked[2]!('in');
    await tick();
    expect([access.refusal, access.back]).toEqual([null, 1]);
    await tick(60_000);
    expect(asked.length).toBe(3);

    const h2 = held();
    h2.access.refused(h2.access.checks);
    const sent = h2.access.checks;
    h2.access.refused(sent);
    h2.access.refused(sent);
    expect(h2.asked.length).toBe(1);
    h2.asked[0]!('in');
    await tick();
    expect([h2.asked.length, h2.access.refusal]).toEqual([2, null]);
    h2.asked[1]!(401);
    await tick();
    expect([h2.asked.length, h2.access.refusal]).toEqual([2, 401]);

    const h3 = held();
    const before = h3.access.checks;
    h3.access.refused(before);
    h3.access.refused(before);
    h3.asked[0]!('in');
    await tick(60_000);
    expect([h3.asked.length, h3.access.refusal]).toEqual([1, null]);

    const h4 = held();
    h4.access.refused(h4.access.checks);
    h4.asked[0]!(null);
    await tick(60_000);
    expect([h4.asked.length, h4.access.refusal]).toEqual([1, null]);
    h4.access.refused(h4.access.checks);
    h4.asked[1]!(403);
    await tick();
    expect(h4.access.refusal).toBe(403);
    await tick(PROBE_DELAYS[0]!);
    h4.asked[2]!(null);
    await tick();
    expect(h4.access.refusal).toBe(403);
  });

  it('aborts on reset()/recheck() and preserves refusal when a newer refusal queued #again (#382)', async () => {
    const { access, asked, signals } = held();
    access.refused(access.checks);
    expect([signals.length, signals[0]!.aborted]).toEqual([1, false]);
    access.reset(() => new Promise<AccessAnswer>((answer) => asked.push(answer)));
    expect(signals[0]!.aborted).toBe(true);
    access.refused(access.checks);
    expect(asked.length).toBe(2);
    asked[0]!(401);
    await tick();
    expect(access.refusal).toBeNull();
    asked[1]!(403);
    await tick();
    expect(access.refusal).toBe(403);
    access.reset(null);
    await tick(60_000);
    expect([access.refusal, asked.length]).toEqual([null, 2]);

    const h2 = held();
    h2.access.refused(h2.access.checks);
    h2.asked[0]!(401);
    await tick();
    expect(h2.access.refusal).toBe(401);
    await tick(PROBE_DELAYS[0]!);
    expect([h2.signals.length, h2.signals[1]!.aborted]).toEqual([2, false]);
    h2.access.recheck();
    expect([h2.signals[1]!.aborted, h2.signals.length, h2.signals[2]!.aborted]).toEqual([true, 3, false]);
    h2.asked[1]!(401);
    await tick();
    expect(h2.access.refusal).toBe(401);
    h2.asked[2]!('in');
    await tick();
    expect([h2.access.refusal, h2.access.back]).toEqual([null, 1]);

    const h3 = held();
    h3.access.refused(h3.access.checks);
    h3.asked[0]!(401);
    await tick();
    expect([h3.access.refusal, h3.access.back]).toEqual([401, 0]);
    await tick(PROBE_DELAYS[0]!);
    expect(h3.asked.length).toBe(2);
    h3.access.refused(h3.access.checks);
    h3.asked[1]!('in');
    await tick();
    expect([h3.asked.length, h3.access.refusal, h3.access.back]).toEqual([3, 401, 0]);
    h3.asked[2]!(401);
    await tick();
    expect([h3.access.refusal, h3.access.back]).toEqual([401, 0]);
  });
});

describe('hub.offline, first connect, and hub.refused with a live server', () => {
  beforeEach(() => { saveHub(); vi.useFakeTimers(); });

  const sseOk = () => new Response(new ReadableStream({ start: () => {} }), { headers: { 'content-type': 'text/event-stream' } });
  const after = (ms: number, init: RequestInit | undefined, answer: () => Response) =>
    new Promise<Response>((ok, no) => {
      const t = setTimeout(() => ok(answer()), ms);
      init?.signal?.addEventListener('abort', () => { clearTimeout(t); no(new DOMException('aborted', 'AbortError')); });
    });

  function shell() {
    const { el } = mountShell(() => (<><ConnectionStatus collapsed={false} /><Topbar onsearch={() => {}} /></>));
    return () => (flush(), [el.querySelector('.conn .label')!.textContent!.trim(), el.querySelector('.topbar [role=status] .long')?.textContent?.trim() ?? '']);
  }

  function mockServer(extra?: (url: string, init?: RequestInit) => Response | Promise<Response> | null) {
    const s = { up: true, token: true, heads: 0, healths: 0, streamCalls: 0, streamStatus: 200, headStatus: null as number | null };
    vi.stubGlobal('fetch', async (url: string, init?: RequestInit) => {
      const custom = extra?.(url, init);
      if (custom) return custom;
      if (!s.up) throw new TypeError('Failed to fetch');
      if (url.endsWith('/api/health')) return (s.healths++, healthy());
      if (init?.method === 'HEAD') return (s.heads++, new Response(null, { status: s.headStatus ?? (s.token ? 200 : 401) }));
      if (url.endsWith('/events')) {
        s.streamCalls++;
        const st = s.streamStatus !== 200 ? s.streamStatus : s.token ? 200 : 401;
        return st === 200 ? sseOk() : new Response('', { status: st });
      }
      return s.token ? jsonRes({ datasets: [] }) : unauthorizedRes();
    });
    return s;
  }

  it('stays online on HTTP 500/HTML health replies, shows offline banner and auto-refetches Resource on recovery', async () => {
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

    let [up, lists] = [true, 0];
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

  it('tracks weights HEAD/body recovery and never self-aborts a healthy probe before reading its body', async () => {
    let [up, breakBody, healthProbes] = [true, false, 0];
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

    const probeSignals: AbortSignal[] = [];
    let [bodyReads, bodyAborts] = [0, 0];
    up = true;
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
      return init?.method === 'HEAD' ? new Response(null, { status: 200 }) : jsonRes({ datasets: [] });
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

  it('handles slow first connect, 500 dev-proxy retries, CONNECT_TIMEOUT, and superseded connects', async () => {
    let health = 0;
    vi.stubGlobal('fetch', (url: string, init?: RequestInit) =>
      url.endsWith('/api/health') ? (health++, after(SLOW_CONNECT + 4000, init, healthy)) : Promise.reject(new TypeError('Failed to fetch')),
    );
    const { el, unmount } = mountShell(() => <ConnectionStatus collapsed={false} />);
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
    unmount();

    health = 0;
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

    health = 0;
    vi.stubGlobal('fetch', (url: string, init?: RequestInit) => {
      if (init?.method === 'HEAD') return Promise.resolve(new Response(null, { status: 200 }));
      return ++health === 1 ? after(10 * CONNECT_TIMEOUT, init, healthy) : Promise.resolve(healthy());
    });
    const spy = stubFakeTimeout();
    const c2 = hub.connect();
    await tick(SLOW_CONNECT);
    await c2;
    expect([hub.offline, health]).toEqual([true, 1]);
    await tick(CONNECT_TIMEOUT - SLOW_CONNECT);
    expect([hub.mode, health]).toEqual(['connecting', 1]);
    await tick(PROBE_DELAYS[0]!);
    expect([hub.mode, hub.offline, health]).toEqual(['live', false, 2]);
    spy.mockRestore();

    let heads = 0;
    health = 0;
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

  it('surfaces mid-session 401/403 refusals, exports, ignores late 200s, and stays connected when HEAD allows access', async () => {
    const s = mockServer();
    await hub.connect();
    const said = shell();
    expect(said()).toEqual(['Connected', '']);
    const [connected, back] = [s.heads, hub.back];
    s.token = false;
    await Promise.allSettled([hub.api.datasets(), hub.api.datasets(), hub.api.system()]);
    await tick();
    expect([hub.offline, hub.refused, s.heads - connected]).toEqual([true, TOKEN_WALL, 1]);
    expect(said()).toEqual(['Not connected', `${TOKEN_WALL} Retrying…`]);
    await tick(PROBE_DELAYS[0]!);
    expect([hub.refused, s.heads - connected]).toEqual([TOKEN_WALL, 2]);
    s.token = true;
    await tick(PROBE_DELAYS[1]!);
    expect([hub.offline, hub.refused, hub.back - back]).toEqual([false, null, 1]);
    expect(said()).toEqual(['Connected', '']);

    const c2 = s.heads;
    s.token = false;
    await expect(hub.api.f16File('m1')).rejects.toThrow();
    await tick();
    expect([s.heads - c2, hub.refused]).toEqual([1, TOKEN_WALL]);
    s.token = true;
    await tick(PROBE_DELAYS[0]!);

    const [stream, list] = [deferred<void>(), deferred<void>()];
    const sLate = mockServer((url) =>
      url.endsWith('/events') ? stream.promise.then(sseOk)
      : url.endsWith('/api/datasets') && sLate.token ? list.promise.then(() => jsonRes({ datasets: [] })) : null,
    );
    await hub.connect();
    const closeLate = hub.api.runEvents('r1', {});
    onTeardown(closeLate);
    const earlier = hub.api.datasets();
    await tick();
    sLate.token = false;
    await expect(hub.api.system()).rejects.toThrow();
    await tick();
    expect([hub.offline, hub.refused]).toEqual([true, TOKEN_WALL]);
    stream.resolve();
    list.resolve();
    expect(await earlier).toEqual([]);
    await tick();
    expect([hub.offline, hub.refused]).toEqual([true, TOKEN_WALL]);
    closeLate();

    mockServer((url, init) =>
      url.endsWith('/api/health') ? null
      : init?.method === 'HEAD' && hub.mode !== 'live' ? new Response(null, { status: 200 })
      : jsonRes({ error: { code: 'forbidden', message: 'proxy session expired', hint: null } }, 403),
    );
    await hub.connect();
    await expect(hub.api.datasets()).rejects.toThrow('proxy session expired');
    await tick();
    expect(said()).toEqual(['Not connected', `${REFUSES_ACCESS} Retrying…`]);

    const sOne = mockServer((url, init) =>
      url.endsWith('/api/health') || init?.method === 'HEAD' ? null : jsonRes({ error: { code: 'forbidden_origin', message: 'not from this origin', hint: null } }, 403),
    );
    await hub.connect();
    const hBefore = sOne.heads;
    await expect(hub.api.datasets()).rejects.toThrow('not from this origin');
    await tick();
    expect([hub.offline, hub.refused, sOne.heads - hBefore]).toEqual([false, null, 1]);
  });

  it('handles outage/refusal interplay, SSE 401/403, server restart with --token, and immediate SSE wake on recovery', async () => {
    const sSlow = mockServer((_url, init) => (sSlow.up && init?.method === 'HEAD' && hub.mode === 'live' ? new Promise<Response>(() => {}) : null));
    await hub.connect();
    sSlow.up = false;
    await expect(hub.api.datasets()).rejects.toThrow();
    await tick();
    expect(hub.offline).toBe(true);
    sSlow.up = true;
    await tick(PROBE_DELAYS[0]!);
    expect([hub.offline, hub.refused]).toEqual([false, null]);

    const list = deferred<void>();
    const sHeld = mockServer((url) => (url.endsWith('/api/datasets') ? list.promise.then(() => jsonRes({ datasets: [] })) : null));
    await hub.connect();
    const older = hub.api.datasets();
    await tick(1);
    sHeld.up = false;
    await expect(hub.api.system()).rejects.toThrow();
    await tick();
    expect(hub.offline).toBe(true);
    sHeld.up = true;
    list.resolve();
    expect(await older).toEqual([]);
    expect(hub.offline).toBe(false);

    const s = mockServer();
    await hub.connect();
    const healthAfter = s.healths;
    s.streamStatus = s.headStatus = 401;
    const close1 = hub.api.runEvents('r1', {});
    onTeardown(close1);
    await tick();
    expect([hub.offline, hub.refused, s.healths - healthAfter]).toEqual([true, TOKEN_WALL, 0]);
    close1();
    s.headStatus = 200;
    await tick(PROBE_DELAYS[0]!);
    expect([hub.offline, hub.refused]).toEqual([false, null]);
    s.streamStatus = s.headStatus = 403;
    const close2 = hub.api.runEvents('r2', {});
    onTeardown(close2);
    await tick();
    expect([hub.offline, hub.refused, s.healths - healthAfter]).toEqual([true, REFUSES_ACCESS, 0]);
    close2();
    s.streamStatus = 200;
    s.headStatus = null;
    await tick(PROBE_DELAYS[0]!);

    s.token = false;
    await expect(hub.api.datasets()).rejects.toThrow();
    await tick();
    expect([hub.offline, hub.refused]).toEqual([true, TOKEN_WALL]);
    await tick(PROBE_DELAYS[0]! + PROBE_DELAYS[1]!);
    s.up = false;
    await expect(hub.api.datasets()).rejects.toThrow();
    await tick();
    expect([hub.offline, hub.refused]).toEqual([true, null]);
    s.up = s.token = true;
    const headsBefore = s.heads;
    await tick(PROBE_DELAYS[0]!);
    await tick();
    expect([hub.offline, hub.refused]).toEqual([false, null]);
    expect(s.heads).toBeGreaterThan(headsBefore);

    s.up = false;
    await expect(hub.api.datasets()).rejects.toThrow();
    await tick();
    s.up = true;
    s.token = false;
    await tick(PROBE_DELAYS[0]!);
    await tick();
    expect([hub.offline, hub.refused]).toEqual([true, TOKEN_WALL]);
    s.token = true;
    await tick(PROBE_DELAYS[0]!);
    expect([hub.offline, hub.refused]).toEqual([false, null]);

    s.token = false;
    const rec1 = vi.fn();
    const c3 = hub.api.runEvents('r3', { reconnect: rec1 });
    onTeardown(c3);
    await tick();
    expect(hub.refused).toBe(TOKEN_WALL);
    await tick(PROBE_DELAYS[0]!);
    const beforeAuthBack = s.streamCalls;
    s.token = true;
    await tick(PROBE_DELAYS[1]!);
    await tick();
    expect([hub.offline, hub.refused]).toEqual([false, null]);
    expect(s.streamCalls).toBeGreaterThan(beforeAuthBack);
    expect(rec1).toHaveBeenCalledTimes(1);
    c3();

    s.up = false;
    const rec2 = vi.fn();
    const c4 = hub.api.runEvents('r4', { reconnect: rec2 });
    onTeardown(c4);
    await tick();
    expect(hub.offline).toBe(true);
    await tick(1000);
    const beforeReachBack = s.streamCalls;
    s.up = true;
    await tick(1000);
    await tick();
    expect(hub.offline).toBe(false);
    expect(s.streamCalls).toBeGreaterThan(beforeReachBack);
    expect(rec2).toHaveBeenCalledTimes(1);
    c4();
  });
});
