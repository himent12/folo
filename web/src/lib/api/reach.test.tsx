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
import { deferred, healthy, jsonRes, mountShell, onTeardown, root, saveHub, stubFakeTimeout, teardownApi, tick, unauthorizedRes } from './testHelpers.testing';
import type { Dataset } from './types';

afterEach(teardownApi);

describe('Reach & Access', () => {
  beforeEach(() => vi.useFakeTimers());

  it('Reach probes on failure, retries on schedule, recovers on probe or ok(), and deduplicates/aborts suspect()', async () => {
    let [up, probes] = [true, 0];
    const reach = new Reach();
    reach.reset(async () => { probes++; if (!up) throw new Error('down'); });
    reach.failed(); await tick(); expect([reach.offline, probes]).toEqual([false, 1]);
    up = false; reach.failed(); reach.failed(); await tick(); expect([reach.offline, probes]).toEqual([true, 2]);
    await tick(PROBE_DELAYS[0]!); expect(probes).toBe(3);
    up = true; await tick(PROBE_DELAYS[1]!); expect([reach.offline, probes, reach.back]).toEqual([false, 4, 1]);
    await tick(60_000); expect(probes).toBe(4);

    const signals: AbortSignal[] = [];
    reach.reset((s) => (signals.push(s), new Promise(() => {})));
    const hung = reach.suspect();
    expect([signals.length, signals[0]!.aborted]).toEqual([1, false]);
    reach.ok(); expect([signals[0]!.aborted, await hung]).toEqual([true, true]);
    reach.reset(null); reach.failed(); await tick(); expect(reach.offline).toBe(false);
  });

  it('Access deduplicates refusals, retries until allowed, preserves refusal on queued #again, and aborts on recheck/reset', async () => {
    const asked: ((a: AccessAnswer) => void)[] = [], signals: AbortSignal[] = [];
    const access = new Access();
    access.reset((s) => (signals.push(s), new Promise<AccessAnswer>((a) => asked.push(a))));
    const seen = access.checks;
    for (let i = 0; i < 5; i++) access.refused(seen);
    expect([asked.length, access.refusal]).toEqual([1, null]);
    asked[0]!(401); await tick(); expect(access.refusal).toBe(401);
    await tick(PROBE_DELAYS[0]!); expect(asked.length).toBe(2);
    access.refused(access.checks); asked[1]!('in'); await tick();
    expect([asked.length, access.refusal, access.back]).toEqual([3, 401, 0]);
    access.recheck(); expect([signals[2]!.aborted, asked.length]).toEqual([true, 4]);
    asked[3]!('in'); await tick(); expect([access.refusal, access.back]).toEqual([null, 1]);
    access.reset(null); expect(access.refusal).toBeNull();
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

  it('shows offline banner, auto-refetches Resource on recovery, and handles weights HEAD/body failures', async () => {
    let [up, lists, breakBody] = [true, 0, false];
    vi.stubGlobal('fetch', async (url: string, init?: RequestInit) => {
      if (!up) throw new TypeError('Failed to fetch');
      if (url.endsWith('/api/health')) return healthy();
      if (url.endsWith('/api/runs') && init?.method === 'HEAD') return new Response(null, { status: 200 });
      if (url.includes('/weights') && init?.method === 'HEAD') return new Response(null, { status: 200, headers: { etag: '"v1"' } });
      if (url.includes('/weights')) {
        const r = new Response(new Uint8Array([1, 2, 3]), { status: 200 });
        if (breakBody) { up = false; vi.spyOn(r, 'arrayBuffer').mockRejectedValue(new TypeError('network reset')); }
        return r;
      }
      return (lists++, jsonRes({ datasets: [] }));
    });
    await hub.connect();
    const { el } = mountShell(() => (
      <><ConnectionStatus collapsed={false} /><Topbar onsearch={() => {}} /><StatusBadge run={{ status: 'running' }} plain /><StatusBadge run={{ status: 'completed' }} plain /></>
    ));
    const said = () => (flush(), [el.querySelector('.conn .label')!.textContent!.trim(), el.querySelector('.topbar [role=status] .long')?.textContent?.trim() ?? '']);
    const held = () => [...el.querySelectorAll('.badge')].map((b) => b.classList.contains('held'));

    up = false;
    let r!: Resource<Dataset[]>; root(() => { r = new Resource((s) => hub.api.datasets(s)); }); flush(); await tick();
    expect([hub.offline, said(), held()]).toEqual([true, ['Server offline', "Can't reach folo serve. Retrying…"], [true, false]]);
    up = true; await tick(PROBE_DELAYS[0]!); flush(); await tick();
    expect([hub.offline, r.error, r.data, lists, said()]).toEqual([false, undefined, [], 1, ['Connected', '']]);

    // Never self-aborts a healthy probe before its body is read, and stays online on HTTP 500/HTML replies.
    let probeAborted = false;
    vi.stubGlobal('fetch', async (url: string, init?: RequestInit) => {
      if (url.endsWith('/api/health')) {
        const res = new Response(JSON.stringify({ ok: true, version: '0.1.0' }), { status: 200, headers: { 'content-type': 'application/json' } });
        vi.spyOn(res, 'text').mockImplementation(async () => { await Promise.resolve(); probeAborted = Boolean(init?.signal?.aborted); return JSON.stringify({ ok: true, version: '0.1.0' }); });
        return res;
      }
      return new Response('<html>500</html>', { status: 500, headers: { 'content-type': 'text/html' } });
    });
    await expect(hub.api.datasets()).rejects.toMatchObject({ status: 500 });
    await tick(); expect([hub.offline, probeAborted]).toEqual([false, false]);

    // Weights body reset drops offline, and HEAD recovers.
    vi.stubGlobal('fetch', async (url: string, init?: RequestInit) => {
      if (!up) throw new TypeError('Failed to fetch');
      if (url.endsWith('/api/health')) return healthy();
      if (url.includes('/weights') && init?.method === 'HEAD') return new Response(null, { status: 200, headers: { etag: '"v1"' } });
      const res = new Response(new Uint8Array([1, 2, 3]), { status: 200 });
      if (breakBody) { up = false; vi.spyOn(res, 'arrayBuffer').mockRejectedValue(new TypeError('network reset')); }
      return res;
    });
    breakBody = true;
    await expect(hub.api.modelWeights('m1')).rejects.toMatchObject({ status: 0, code: 'network' });
    await tick(); expect(hub.offline).toBe(true);
    up = true; expect(await hub.api.modelWeightsTag('m1')).toBe('"v1"'); expect(hub.offline).toBe(false);
  });

  it('handles slow first connect, 500 dev-proxy retries, and CONNECT_TIMEOUT', async () => {
    let health = 0;
    vi.stubGlobal('fetch', (url: string, init?: RequestInit) =>
      url.endsWith('/api/health') ? (health++, after(SLOW_CONNECT + 4000, init, healthy)) : Promise.reject(new TypeError('Failed to fetch')),
    );
    const { el, unmount } = mountShell(() => <ConnectionStatus collapsed={false} />);
    const label = () => (flush(), el.querySelector('.conn .label')!.textContent!.trim());
    const conn = hub.connect();
    expect([hub.mode, hub.offline, label()]).toEqual(['connecting', false, 'Connecting…']);
    await tick(SLOW_CONNECT); await conn;
    expect([hub.mode, hub.offline, label()]).toEqual(['connecting', true, 'Server offline']);
    await tick(4000); expect([hub.mode, hub.offline, label()]).toEqual(['live', false, 'Connected']);
    unmount();

    health = 0;
    vi.stubGlobal('fetch', (url: string, init?: RequestInit) =>
      init?.method === 'HEAD' ? Promise.resolve(new Response(null, { status: 200 })) : ++health === 1 ? Promise.resolve(new Response('', { status: 500 })) : Promise.resolve(healthy()),
    );
    await hub.connect();
    await tick(PROBE_DELAYS[0]!);
    expect([hub.mode, hub.offline, health]).toEqual(['live', false, 2]);

    health = 0;
    vi.stubGlobal('fetch', (url: string, init?: RequestInit) =>
      init?.method === 'HEAD' ? Promise.resolve(new Response(null, { status: 200 })) : ++health === 1 ? after(10 * CONNECT_TIMEOUT, init, healthy) : Promise.resolve(healthy()),
    );
    const spy = stubFakeTimeout();
    const c2 = hub.connect(); await tick(SLOW_CONNECT); await c2;
    await tick(CONNECT_TIMEOUT - SLOW_CONNECT); await tick(PROBE_DELAYS[0]!);
    expect([hub.mode, hub.offline, health]).toEqual(['live', false, 2]);
    spy.mockRestore();
  });

  it('surfaces mid-session 401/403 refusals, outage/refusal interplay, SSE 401/403, and immediate SSE wake on recovery', async () => {
    const s = mockServer();
    await hub.connect();
    const { el } = mountShell(() => (<><ConnectionStatus collapsed={false} /><Topbar onsearch={() => {}} /></>));
    const said = () => (flush(), [el.querySelector('.conn .label')!.textContent!.trim(), el.querySelector('.topbar [role=status] .long')?.textContent?.trim() ?? '']);

    const connected = s.heads;
    s.token = false;
    await Promise.allSettled([hub.api.datasets(), hub.api.datasets(), hub.api.system()]);
    await tick();
    expect([hub.offline, hub.refused, s.heads - connected, said()]).toEqual([true, TOKEN_WALL, 1, ['Not connected', `${TOKEN_WALL} Retrying…`]]);
    s.token = true; await tick(PROBE_DELAYS[0]!);
    expect([hub.offline, hub.refused, said()]).toEqual([false, null, ['Connected', '']]);

    // SSE 401/403 + immediate wake on auth/network recovery.
    s.streamStatus = s.headStatus = 403;
    const c1 = hub.api.runEvents('r1', {}); onTeardown(c1); await tick();
    expect([hub.offline, hub.refused]).toEqual([true, REFUSES_ACCESS]);
    c1(); s.streamStatus = 200; s.headStatus = null; await tick(PROBE_DELAYS[0]!);
    expect([hub.offline, hub.refused]).toEqual([false, null]);

    // Server restart with --token after outage.
    s.up = false; await expect(hub.api.datasets()).rejects.toThrow(); await tick();
    s.up = true; s.token = false; await tick(PROBE_DELAYS[0]!); await tick();
    expect([hub.offline, hub.refused]).toEqual([true, TOKEN_WALL]);
    const rec = vi.fn(), c2 = hub.api.runEvents('r2', { reconnect: rec }); onTeardown(c2);
    await tick(); const before = s.streamCalls;
    s.token = true; await tick(PROBE_DELAYS[0]!); await tick();
    expect([hub.offline, hub.refused, s.streamCalls > before, rec.mock.calls.length]).toEqual([false, null, true, 1]);
    c2();
  });
});
