// @vitest-environment happy-dom
// First handshake, token wall, Reach/Access recovery, feature/serverMock outages, and `?mock=1` lazy chunk loading.
import { flush } from 'fw';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { prefs } from '$lib/prefs';
import ConnectionStatus from '$lib/shell/ConnectionStatus';
import OfflineNotice from '$lib/shell/OfflineNotice';
import Topbar from '$lib/shell/Topbar';
import StatusBadge from '$lib/ui/StatusBadge';
import ConnectionPanel from '../../routes/settings/ConnectionPanel';
import { ApiError } from './client';
import { accessCheck, earlyTokenWall, isHealth, NOT_FOLO, refusal, REFUSES_ACCESS, TOKEN_WALL, tokenWall, type AccessAnswer } from './handshake';
import { CONNECT_TIMEOUT, hub, SLOW_CONNECT, TOKEN_GRACE } from './index';
import { Access, PROBE_DELAYS, Reach } from './reach';
import { Resource } from './resource';
import { deferred, healthy, jsonRes, mountShell, onTeardown, root, saveHub, stubFakeTimeout, teardownApi, tick, unauthorizedRes } from './testHelpers.testing';
import type { Dataset } from './types';

afterEach(teardownApi);

describe('isHealth, refusal, Reach & Access', () => {
  beforeEach(() => vi.useFakeTimers());

  it("validates FOLO's health payload, classifies refusals, and exercises Reach & Access state machines", async () => {
    expect(isHealth({ status: 'ok', version: '0.1.0', api: 'v1', mock: false })).toBe(true);
    for (const h of [{}, { service: 'other' }, { status: 'ok' }, { status: 'ok', version: 1, mock: false }, null, 'ok', []]) expect(isHealth(h)).toBe(false);
    expect([
      refusal(new TypeError('Failed to fetch')), refusal(new ApiError(0, 'network', 'x')), refusal(new ApiError(502, 'http_502', 'x')),
      refusal(new ApiError(401, 'http_401', 'x')), refusal(new ApiError(404, 'bad_response', 'x')),
    ]).toEqual([null, null, null, 'This server asks for sign-in (401).', NOT_FOLO]);

    let [up, probes] = [true, 0];
    const reach = new Reach();
    reach.reset(async () => { probes++; if (!up) throw new Error('down'); });
    reach.failed(); await tick(); expect([reach.offline, probes]).toEqual([false, 1]);
    up = false; reach.failed(); reach.failed(); await tick(); expect([reach.offline, probes]).toEqual([true, 2]);
    await tick(PROBE_DELAYS[0]!); expect(probes).toBe(3);
    up = true; await tick(PROBE_DELAYS[1]!); expect([reach.offline, probes, reach.back]).toEqual([false, 4, 1]);
    await tick(60_000); expect(probes).toBe(4);
    const rSignals: AbortSignal[] = [];
    reach.reset((s) => (rSignals.push(s), new Promise(() => {})));
    const hung = reach.suspect();
    expect([rSignals.length, rSignals[0]!.aborted]).toEqual([1, false]);
    reach.ok(); expect([rSignals[0]!.aborted, await hung]).toEqual([true, true]);
    reach.reset(null); reach.failed(); await tick(); expect(reach.offline).toBe(false);

    const asked: ((a: AccessAnswer) => void)[] = [], aSignals: AbortSignal[] = [], access = new Access();
    access.reset((s) => (aSignals.push(s), new Promise<AccessAnswer>((a) => asked.push(a))));
    for (let i = 0, seen = access.checks; i < 5; i++) access.refused(seen);
    expect([asked.length, access.refusal]).toEqual([1, null]);
    asked[0]!(401); await tick(); expect(access.refusal).toBe(401);
    await tick(PROBE_DELAYS[0]!); expect(asked.length).toBe(2);
    access.refused(access.checks); asked[1]!('in'); await tick(); expect([asked.length, access.refusal, access.back]).toEqual([3, 401, 0]);
    access.recheck(); expect([aSignals[2]!.aborted, asked.length]).toEqual([true, 4]);
    asked[3]!('in'); await tick(); expect([access.refusal, access.back]).toEqual([null, 1]);
    access.reset(null); expect(access.refusal).toBeNull();
  });
});

describe('handshake, reachability, mid-session refusals, features & ?mock=1 lazy chunk', () => {
  beforeEach(() => { saveHub(); vi.useFakeTimers(); });

  type Answer = (init?: RequestInit) => Response | Promise<Response>;
  const opens = () => new Response(null, { status: 200 });
  const notFolo = () => jsonRes({ service: 'other' });
  const status = (code: number, body: string | null = null) => () => new Response(body, { status: code });
  const after = (ms: number, r: () => Response): Answer => (init) => new Promise((ok, no) => {
    const t = setTimeout(() => ok(r()), ms);
    init?.signal?.addEventListener('abort', () => (clearTimeout(t), no(init.signal!.reason as Error)), { once: true });
  });
  const hang: Answer = (init) => new Promise((_, no) => init?.signal?.addEventListener('abort', () => no(init.signal!.reason as Error)));
  const sseOk = () => new Response(new ReadableStream({ start: () => {} }), { headers: { 'content-type': 'text/event-stream' } });

  function start(answers: Answer[], runs: Answer[] = []) {
    let [health, wall, pending, cancelled] = [0, 0, 0, 0];
    vi.stubGlobal('fetch', async (url: string, init?: RequestInit) => {
      if (url.endsWith('/api/runs') && init?.method === 'HEAD') {
        wall++;
        if (!runs.length) throw new TypeError('Failed to fetch');
        const answer = runs[Math.min(wall - 1, runs.length - 1)]!;
        pending++;
        try {
          return await new Promise<Response>((ok, no) => {
            const sig = init?.signal;
            if (sig?.aborted) return no(sig.reason as Error);
            let out = true;
            const abort = () => { cancelled++; no(sig!.reason as Error); };
            sig?.addEventListener('abort', abort, { once: true });
            const settle = () => { out = false; sig?.removeEventListener('abort', abort); };
            Promise.resolve().then(() => answer(init)).then((r) => { if (out) settle(); ok(r); }, (e: unknown) => { if (out) settle(); no(e); });
          });
        } finally { pending--; }
      }
      if (!url.endsWith('/api/health')) throw new TypeError('Failed to fetch');
      return answers[Math.min(health++, answers.length - 1)]!(init);
    });
    const { el, unmount } = mountShell(() => (<><ConnectionStatus collapsed={false} /><OfflineNotice /><ConnectionPanel /></>));
    const done = hub.connect();
    const said = () => (flush(), {
      mode: hub.mode,
      label: el.querySelector('.conn .label')!.textContent!.trim(),
      notice: el.querySelector('.notice .long')?.textContent?.trim() ?? '',
      short: el.querySelector('.notice .short')?.textContent?.trim() ?? '',
      settings: `${el.querySelector('.s-title')!.textContent!.trim()} | ${el.querySelector('.s-desc')!.textContent!.trim()}`,
    });
    return { said, done, checks: () => health, heads: () => wall, pending: () => pending, cancelled: () => cancelled, unmount };
  }
  const connectTo = async (answers: Answer[], runs: Answer[] = []) => { const c = start(answers, runs); await c.done; flush(); return c; };

  it('refuses non-FOLO payloads, sign-in/401/403 token walls, tracks features, and recovers cleanly', async () => {
    for (const answer of [() => jsonRes({}), notFolo, () => new Response('<html>404</html>', { status: 404, headers: { 'content-type': 'text/html' } })]) {
      const c = await connectTo([answer]);
      expect(c.said()).toMatchObject({ mode: 'connecting', label: 'Not connected', notice: `${NOT_FOLO} Retrying…`, short: 'Wrong URL' });
      expect([hub.offline, hub.refused]).toEqual([true, NOT_FOLO]); c.unmount();
    }
    const okHealth: Answer = () => healthy();
    const cWall = await connectTo([okHealth], [unauthorizedRes, opens]);
    expect(cWall.said()).toMatchObject({ mode: 'connecting', label: 'Not connected', notice: `${TOKEN_WALL} Retrying…`, short: 'Blocked' });
    await tick(PROBE_DELAYS[0]!); expect([cWall.said().mode, hub.refused, hub.offline]).toEqual(['live', null, false]); cWall.unmount();

    const c403 = await connectTo([okHealth], [status(403), status(403), opens]);
    expect([c403.said().notice, hub.refused]).toEqual([`${REFUSES_ACCESS} Retrying…`, REFUSES_ACCESS]);
    await tick(PROBE_DELAYS[0]!); expect(c403.said().mode).toBe('live'); c403.unmount();

    const cRec = await connectTo([status(401, ''), notFolo, okHealth]);
    expect(hub.refused).toBe('This server asks for sign-in (401).');
    await tick(PROBE_DELAYS[0]!); expect(hub.refused).toBe(NOT_FOLO);
    await tick(PROBE_DELAYS[1]!); expect([hub.mode, hub.refused, hub.version]).toEqual(['live', null, '0.1.0']); cRec.unmount();

    const down = () => Promise.reject(new TypeError('Failed to fetch'));
    const cFeat = await connectTo([() => healthy({ features: ['queue_control', 'agent_labeling'] }), down, () => healthy({ features: ['queue_control'] })]);
    expect([hub.features, hub.lacks('agent_labeling')]).toEqual([['queue_control', 'agent_labeling'], false]);
    expect(await hub.suspect()).toBe(false); expect([hub.offline, hub.features]).toEqual([true, null]);
    await tick(PROBE_DELAYS[0]!); expect([hub.offline, hub.lacks('agent_labeling')]).toEqual([false, true]); cFeat.unmount();
  });

  it('handles early token checks, hangs, CONNECT_TIMEOUT, HEAD 405/501 GET fallback, and slow/500 first connects', async () => {
    const [HEALTH_MS, BEFORE, AFTER, SEQ] = [800, 100, 800 + TOKEN_GRACE / 2, 100];
    for (const [early, used] of [
      [(at: number) => after(at, unauthorizedRes), 'wall'], [(at: number) => after(at, opens), 'open'], [(at: number) => after(at, status(500)), null],
    ] as [(at: number) => Answer, 'wall' | 'open' | null][]) {
      const truth = used ?? 'wall';
      const c = start([after(HEALTH_MS, healthy)], [early(used ? BEFORE : AFTER), after(SEQ, truth === 'wall' ? unauthorizedRes : opens)]);
      await tick(HEALTH_MS + TOKEN_GRACE + SEQ); await c.done;
      expect([c.said().mode, hub.refused, c.heads(), c.pending()]).toEqual([truth === 'open' ? 'live' : 'connecting', truth === 'wall' ? TOKEN_WALL : null, used ? 1 : 2, 0]);
      c.unmount();
    }
    const cHang = start([after(HEALTH_MS, healthy)], [hang, after(SEQ, opens)]);
    await tick(HEALTH_MS + TOKEN_GRACE + SEQ); await cHang.done;
    expect([hub.mode, cHang.heads(), cHang.cancelled(), cHang.pending()]).toEqual(['live', 2, 1, 0]); cHang.unmount();

    const spy = stubFakeTimeout();
    const cLate = start([after(CONNECT_TIMEOUT - 100, healthy)], [hang, after(150, opens)]);
    await tick(CONNECT_TIMEOUT + TOKEN_GRACE + 150); await cLate.done;
    expect([hub.mode, hub.offline, hub.refused, cLate.pending()]).toEqual(['connecting', true, null, 0]); cLate.unmount();

    for (const rejectStatus of [405, 501] as const) {
      for (const [getStatus, expectedWall, expectedAccess] of [[200, null, 'in'], [401, 401, 401], [403, 403, 403]] as const) {
        const calls: Array<{ method?: string; cache?: RequestCache }> = []; let cancelled = 0;
        vi.stubGlobal('fetch', async (_url: string, init?: RequestInit) => (
          calls.push({ method: init?.method, cache: init?.cache }),
          init?.method === 'HEAD' ? new Response(null, { status: rejectStatus }) : new Response(new ReadableStream({ cancel() { cancelled++; } }), { status: getStatus })
        ));
        const ctrl = new AbortController();
        expect([await tokenWall('http://folo.test', ctrl.signal), await accessCheck('http://folo.test', ctrl.signal), cancelled]).toEqual([expectedWall, expectedAccess, 2]);
        expect(calls.every((c) => c.cache === 'no-store')).toBe(true);
      }
    }
    vi.stubGlobal('fetch', async () => opens());
    expect(await earlyTokenWall('http://folo.test', new AbortController().signal).answer).toBe(false);

    // Slow first connect, 500 dev-proxy retry, and hung health timeout.
    let health = 0;
    vi.stubGlobal('fetch', (url: string, init?: RequestInit) => url.endsWith('/api/health') ? (health++, after(SLOW_CONNECT + 4000, healthy)(init)) : Promise.reject(new TypeError('Failed to fetch')));
    const { el, unmount } = mountShell(() => <ConnectionStatus collapsed={false} />);
    const label = () => (flush(), el.querySelector('.conn .label')!.textContent!.trim());
    const conn = hub.connect(); expect([hub.mode, hub.offline, label()]).toEqual(['connecting', false, 'Connecting…']);
    await tick(SLOW_CONNECT); await conn; expect([hub.mode, hub.offline, label()]).toEqual(['connecting', true, 'Server offline']);
    await tick(4000); expect([hub.mode, hub.offline, label()]).toEqual(['live', false, 'Connected']); unmount();

    health = 0;
    vi.stubGlobal('fetch', (_u: string, init?: RequestInit) => init?.method === 'HEAD' ? Promise.resolve(opens()) : ++health === 1 ? Promise.resolve(status(500, '')()) : Promise.resolve(healthy()));
    await hub.connect(); await tick(PROBE_DELAYS[0]!); expect([hub.mode, hub.offline, health]).toEqual(['live', false, 2]);

    health = 0;
    vi.stubGlobal('fetch', (_u: string, init?: RequestInit) => init?.method === 'HEAD' ? Promise.resolve(opens()) : ++health === 1 ? after(10 * CONNECT_TIMEOUT, healthy)(init) : Promise.resolve(healthy()));
    const c2 = hub.connect(); await tick(SLOW_CONNECT); await c2;
    await tick(CONNECT_TIMEOUT - SLOW_CONNECT); await tick(PROBE_DELAYS[0]!);
    expect([hub.mode, hub.offline, health]).toEqual(['live', false, 2]); spy.mockRestore();
  });

  it('handles offline banner, Resource recovery, weights/500 probes, mid-session 401/403/SSE wake, and feature/serverMock outages', async () => {
    let [up, lists, breakBody] = [true, 0, false];
    vi.stubGlobal('fetch', async (url: string, init?: RequestInit) => {
      if (!up) throw new TypeError('Failed to fetch');
      if (url.endsWith('/api/health')) return healthy();
      if (url.endsWith('/api/runs') && init?.method === 'HEAD') return opens();
      if (url.includes('/weights') && init?.method === 'HEAD') return new Response(null, { status: 200, headers: { etag: '"v1"' } });
      if (url.includes('/weights')) { const r = new Response(new Uint8Array([1, 2, 3]), { status: 200 }); if (breakBody) { up = false; vi.spyOn(r, 'arrayBuffer').mockRejectedValue(new TypeError('network reset')); } return r; }
      return (lists++, jsonRes({ datasets: [] }));
    });
    await hub.connect();
    const { el, unmount: u1 } = mountShell(() => (<><ConnectionStatus collapsed={false} /><Topbar onsearch={() => {}} /><StatusBadge run={{ status: 'running' }} plain /><StatusBadge run={{ status: 'completed' }} plain /></>));
    const said = (rootEl = el) => (flush(), [rootEl.querySelector('.conn .label')!.textContent!.trim(), rootEl.querySelector('.topbar [role=status] .long')?.textContent?.trim() ?? '']);
    up = false;
    let r!: Resource<Dataset[]>; root(() => { r = new Resource((s) => hub.api.datasets(s)); }); flush(); await tick();
    expect([hub.offline, said(), [...el.querySelectorAll('.badge')].map((b) => b.classList.contains('held'))]).toEqual([true, ['Server offline', "Can't reach folo serve. Retrying…"], [true, false]]);
    up = true; await tick(PROBE_DELAYS[0]!); flush(); await tick();
    expect([hub.offline, r.error, r.data, lists, said()]).toEqual([false, undefined, [], 1, ['Connected', '']]);

    let probeAborted = false;
    vi.stubGlobal('fetch', async (url: string, init?: RequestInit) => {
      if (url.endsWith('/api/health')) {
        const res = jsonRes({ ok: true, version: '0.1.0' });
        vi.spyOn(res, 'text').mockImplementation(async () => (await Promise.resolve(), probeAborted = Boolean(init?.signal?.aborted), JSON.stringify({ ok: true, version: '0.1.0' })));
        return res;
      }
      return new Response('<html>500</html>', { status: 500, headers: { 'content-type': 'text/html' } });
    });
    await expect(hub.api.datasets()).rejects.toMatchObject({ status: 500 });
    await tick(); expect([hub.offline, probeAborted]).toEqual([false, false]);

    vi.stubGlobal('fetch', async (url: string, init?: RequestInit) => {
      if (!up) throw new TypeError('Failed to fetch');
      if (url.endsWith('/api/health')) return healthy();
      if (url.includes('/weights') && init?.method === 'HEAD') return new Response(null, { status: 200, headers: { etag: '"v1"' } });
      const res = new Response(new Uint8Array([1, 2, 3]), { status: 200 });
      if (breakBody) { up = false; vi.spyOn(res, 'arrayBuffer').mockRejectedValue(new TypeError('network reset')); }
      return res;
    });
    breakBody = true; await expect(hub.api.modelWeights('m1')).rejects.toMatchObject({ status: 0, code: 'network' });
    await tick(); expect(hub.offline).toBe(true);
    up = true; expect(await hub.api.modelWeightsTag('m1')).toBe('"v1"'); expect(hub.offline).toBe(false); u1();

    // Mid-session 401/403 refusals, SSE 403, and immediate SSE wake on recovery.
    const s = { up: true, token: true, heads: 0, streamCalls: 0, streamStatus: 200, headStatus: null as number | null };
    vi.stubGlobal('fetch', async (url: string, init?: RequestInit) => {
      if (!s.up) throw new TypeError('Failed to fetch');
      if (url.endsWith('/api/health')) return healthy();
      if (init?.method === 'HEAD') return (s.heads++, new Response(null, { status: s.headStatus ?? (s.token ? 200 : 401) }));
      if (url.endsWith('/events')) { s.streamCalls++; const st = s.streamStatus !== 200 ? s.streamStatus : s.token ? 200 : 401; return st === 200 ? sseOk() : new Response('', { status: st }); }
      return s.token ? jsonRes({ datasets: [] }) : unauthorizedRes();
    });
    await hub.connect();
    const { el: el2, unmount: u2 } = mountShell(() => (<><ConnectionStatus collapsed={false} /><Topbar onsearch={() => {}} /></>));
    const connected = s.heads; s.token = false;
    await Promise.allSettled([hub.api.datasets(), hub.api.datasets(), hub.api.system()]); await tick();
    expect([hub.offline, hub.refused, s.heads - connected, said(el2)]).toEqual([true, TOKEN_WALL, 1, ['Not connected', `${TOKEN_WALL} Retrying…`]]);
    s.token = true; await tick(PROBE_DELAYS[0]!); expect([hub.offline, hub.refused, said(el2)]).toEqual([false, null, ['Connected', '']]);
    s.streamStatus = s.headStatus = 403;
    const c1 = hub.api.runEvents('r1', {}); onTeardown(c1); await tick(); expect([hub.offline, hub.refused]).toEqual([true, REFUSES_ACCESS]);
    c1(); s.streamStatus = 200; s.headStatus = null; await tick(PROBE_DELAYS[0]!); expect([hub.offline, hub.refused]).toEqual([false, null]);
    s.up = false; await expect(hub.api.datasets()).rejects.toThrow(); await tick();
    s.up = true; s.token = false; await tick(PROBE_DELAYS[0]!); await tick(); expect([hub.offline, hub.refused]).toEqual([true, TOKEN_WALL]);
    const rec = vi.fn(), c2 = hub.api.runEvents('r2', { reconnect: rec }); onTeardown(c2);
    await tick(); const before = s.streamCalls; s.token = true; await tick(PROBE_DELAYS[0]!); await tick();
    expect([hub.offline, hub.refused, s.streamCalls > before, rec.mock.calls.length]).toEqual([false, null, true, 1]); c2(); u2();

    // Feature/serverMock 502 recovery and ignoring stale responses from prior server addresses.
    const MOCK = ['queue_control'], REAL = ['queue_control', 'agent_labeling'];
    const all = new Map<string, { up: boolean; mock: boolean; features: readonly string[]; next: (() => Response | Promise<Response>)[] }>();
    const at = (base: string) => (all.has(base) || all.set(base, { up: true, mock: false, features: REAL, next: [] }), all.get(base)!);
    const answers = new Map<string, Promise<Response>>();
    vi.stubGlobal('fetch', async (url: string, init?: RequestInit) => {
      const [base, path] = url.split('/api'), srv = at(base!);
      if (!srv.up) throw new TypeError('Failed to fetch');
      if (path === '/health') return (srv.next.shift() ?? (() => healthy({ mock: srv.mock, features: srv.features })))();
      return init?.method === 'HEAD' ? opens() : answers.get(url) ?? jsonRes({ datasets: [] });
    });
    const srv = at(''); srv.mock = true; srv.features = MOCK;
    await hub.connect(); expect([hub.serverMock, hub.features]).toEqual([true, MOCK]);
    srv.up = false; await expect(hub.api.datasets()).rejects.toThrow(); await tick(); expect([hub.offline, hub.serverMock, hub.features]).toEqual([true, null, null]);
    srv.up = true; srv.mock = false; srv.features = REAL; srv.next.push(() => jsonRes({ error: { code: 'bad_gateway', message: 'x' } }, 502));
    await hub.api.datasets(); await tick(); expect([hub.offline, hub.features]).toEqual([false, null]);
    await tick(PROBE_DELAYS[0]!); expect([hub.serverMock, hub.features]).toEqual([false, REAL]);
    const late = deferred<Response>(); answers.set('/api/datasets', late.promise);
    const old = hub.api.datasets(); prefs.serverUrl = 'http://127.0.0.1:7861'; const b = at('http://127.0.0.1:7861');
    await hub.connect(); b.up = false; await expect(hub.api.datasets()).rejects.toThrow(); await tick();
    late.resolve(jsonRes({ datasets: [] })); await old; await tick(); expect([hub.offline, hub.features]).toEqual([true, null]);
  });

  it('handles ?mock=1 lazy chunk retry, evaluation errors, demoSlow, and superseded connect', async () => {
    const actual = await vi.importActual('./mock');
    let fail: boolean | Error = true, gate: Promise<void> | null = null;
    const load = async () => {
      vi.resetModules(); window.history.replaceState(null, '', '/?mock=1');
      vi.doMock('./mock', async () => { if (gate) await gate; if (fail instanceof Error) throw fail; if (fail) throw new TypeError('Failed to fetch dynamically imported module'); return actual as object; });
      return import('./index');
    };
    try {
      const m1 = await load(); await m1.hub.connect(); expect([m1.hub.mode, m1.hub.offline, m1.hub.demoError]).toEqual(['connecting', true, null]);
      fail = false; await tick(PROBE_DELAYS[0]!); expect([m1.hub.mode, m1.hub.reason]).toEqual(['mock', 'forced']);
      fail = new SyntaxError('Unexpected token <');
      const m2 = await load(); await m2.hub.connect(); expect([m2.hub.mode, m2.hub.offline, m2.hub.demoError !== null, vi.getTimerCount()]).toEqual(['connecting', false, true, 0]);
      const d = deferred<void>(); [gate, fail] = [d.promise, false];
      const m3 = await load(); const c1 = m3.hub.connect(); await tick(m3.SLOW_CONNECT); await c1;
      expect([m3.hub.mode, m3.hub.demoSlow]).toEqual(['connecting', true]);
      d.resolve(); await vi.waitFor(() => expect(m3.hub.mode).toBe('mock')); expect(m3.hub.demoSlow).toBe(false);
    } finally { vi.doUnmock('./mock'); window.history.replaceState(null, '', '/'); }
  });
});
