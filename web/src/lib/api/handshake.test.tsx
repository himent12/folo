// @vitest-environment happy-dom
// First handshake, token wall, feature/serverMock recovery across outages, and `?mock=1` lazy chunk loading.
import { flush } from 'fw';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { prefs } from '$lib/prefs';
import ConnectionStatus from '$lib/shell/ConnectionStatus';
import OfflineNotice from '$lib/shell/OfflineNotice';
import ConnectionPanel from '../../routes/settings/ConnectionPanel';
import { ApiError } from './client';
import { accessCheck, earlyTokenWall, isHealth, NOT_FOLO, refusal, REFUSES_ACCESS, TOKEN_WALL, tokenWall } from './handshake';
import { CONNECT_TIMEOUT, hub, TOKEN_GRACE } from './index';
import { PROBE_DELAYS } from './reach';
import { deferred, healthy, jsonRes, mountShell, saveHub, stubFakeTimeout, teardownApi, tick, unauthorizedRes } from './testHelpers.testing';

describe('isHealth and refusal', () => {
  it("takes FOLO's health payload only and classifies refusal errors", () => {
    expect(isHealth({ status: 'ok', version: '0.1.0', api: 'v1', mock: false })).toBe(true);
    for (const h of [{}, { service: 'other' }, { status: 'ok' }, { status: 'ok', version: 1, mock: false }, null, 'ok', []])
      expect(isHealth(h)).toBe(false);
    expect([
      refusal(new TypeError('Failed to fetch')), refusal(new ApiError(0, 'network', 'x')), refusal(new ApiError(502, 'http_502', 'x')),
      refusal(new ApiError(401, 'http_401', 'x')), refusal(new ApiError(404, 'bad_response', 'x')),
    ]).toEqual([null, null, null, 'This server asks for sign-in (401).', NOT_FOLO]);
  });
});

describe('first handshake and early token check', () => {
  beforeEach(() => { saveHub(); vi.useFakeTimers(); });
  afterEach(teardownApi);

  type Answer = (init?: RequestInit) => Response | Promise<Response>;
  const okHealth: Answer = () => healthy();
  const opens = () => new Response(null, { status: 200 });
  const notFolo = () => jsonRes({ service: 'other' });
  const status = (code: number, body: string | null = null) => () => new Response(body, { status: code });
  const after = (ms: number, r: () => Response): Answer => () => new Promise((ok) => setTimeout(() => ok(r()), ms));
  const hang: Answer = (init) => new Promise((_, no) => init?.signal?.addEventListener('abort', () => no(init.signal!.reason as Error)));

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

  it('refuses non-FOLO payloads, sign-in walls, 401/403 token walls, tracks features, and recovers cleanly', async () => {
    for (const answer of [() => jsonRes({}), notFolo, () => new Response('<html>404</html>', { status: 404, headers: { 'content-type': 'text/html' } })]) {
      const c = await connectTo([answer]);
      expect(c.said()).toMatchObject({ mode: 'connecting', label: 'Not connected', notice: `${NOT_FOLO} Retrying…`, short: 'Wrong URL' });
      expect([hub.offline, hub.refused]).toEqual([true, NOT_FOLO]);
      c.unmount();
    }

    const cWall = await connectTo([okHealth], [unauthorizedRes, opens]);
    expect(cWall.said()).toMatchObject({ mode: 'connecting', label: 'Not connected', notice: `${TOKEN_WALL} Retrying…`, short: 'Blocked' });
    await tick(PROBE_DELAYS[0]!);
    expect([cWall.said().mode, hub.refused, hub.offline]).toEqual(['live', null, false]);
    cWall.unmount();

    const c403 = await connectTo([okHealth], [status(403), status(403), opens]);
    expect([c403.said().notice, hub.refused]).toEqual([`${REFUSES_ACCESS} Retrying…`, REFUSES_ACCESS]);
    await tick(PROBE_DELAYS[0]!); expect(c403.said().mode).toBe('live'); c403.unmount();

    const cRec = await connectTo([status(401, ''), notFolo, okHealth]);
    expect(hub.refused).toBe('This server asks for sign-in (401).');
    await tick(PROBE_DELAYS[0]!); expect(hub.refused).toBe(NOT_FOLO);
    await tick(PROBE_DELAYS[1]!); expect([hub.mode, hub.refused, hub.version]).toEqual(['live', null, '0.1.0']);
    cRec.unmount();

    const down = () => Promise.reject(new TypeError('Failed to fetch'));
    const cFeat = await connectTo([() => healthy({ features: ['queue_control', 'agent_labeling'] }), down, () => healthy({ features: ['queue_control'] })]);
    expect([hub.features, hub.lacks('agent_labeling')]).toEqual([['queue_control', 'agent_labeling'], false]);
    expect(await hub.suspect()).toBe(false);
    expect([hub.offline, hub.features]).toEqual([true, null]);
    await tick(PROBE_DELAYS[0]!); expect([hub.offline, hub.lacks('agent_labeling')]).toEqual([false, true]);
    cFeat.unmount();
  });

  it('handles early token check outcomes, hangs, CONNECT_TIMEOUT, and HEAD 405/501 GET fallback', async () => {
    const [HEALTH_MS, BEFORE, AFTER, SEQ] = [800, 100, 800 + TOKEN_GRACE / 2, 100];
    for (const [early, used] of [
      [(at: number) => after(at, unauthorizedRes), 'wall'],
      [(at: number) => after(at, opens), 'open'],
      [(at: number) => after(at, status(500)), null],
    ] as [(at: number) => Answer, 'wall' | 'open' | null][]) {
      const truth = used ?? 'wall';
      const c = start([after(HEALTH_MS, healthy)], [early(used ? BEFORE : AFTER), after(SEQ, truth === 'wall' ? unauthorizedRes : opens)]);
      await tick(HEALTH_MS + TOKEN_GRACE + SEQ); await c.done;
      expect([c.said().mode, hub.refused, c.heads(), c.pending()]).toEqual([truth === 'open' ? 'live' : 'connecting', truth === 'wall' ? TOKEN_WALL : null, used ? 1 : 2, 0]);
      c.unmount();
    }

    const cHang = start([after(HEALTH_MS, healthy)], [hang, after(SEQ, opens)]);
    await tick(HEALTH_MS + TOKEN_GRACE + SEQ); await cHang.done;
    expect([hub.mode, cHang.heads(), cHang.cancelled(), cHang.pending()]).toEqual(['live', 2, 1, 0]);
    cHang.unmount();

    stubFakeTimeout();
    const cLate = start([after(CONNECT_TIMEOUT - 100, healthy)], [hang, after(150, opens)]);
    await tick(CONNECT_TIMEOUT + TOKEN_GRACE + 150); await cLate.done;
    expect([hub.mode, hub.offline, hub.refused, cLate.pending()]).toEqual(['connecting', true, null, 0]);
    cLate.unmount();

    for (const rejectStatus of [405, 501] as const) {
      for (const [getStatus, expectedWall, expectedAccess] of [[200, null, 'in'], [401, 401, 401], [403, 403, 403]] as const) {
        const calls: Array<{ method?: string; cache?: RequestCache }> = [];
        let cancelled = 0;
        vi.stubGlobal('fetch', async (_url: string, init?: RequestInit) => {
          calls.push({ method: init?.method, cache: init?.cache });
          return init?.method === 'HEAD' ? new Response(null, { status: rejectStatus }) : new Response(new ReadableStream({ cancel() { cancelled++; } }), { status: getStatus });
        });
        const ctrl = new AbortController();
        expect([await tokenWall('http://folo.test', ctrl.signal), await accessCheck('http://folo.test', ctrl.signal), cancelled]).toEqual([expectedWall, expectedAccess, 2]);
        expect(calls.every((c) => c.cache === 'no-store')).toBe(true);
      }
    }
    vi.stubGlobal('fetch', async () => opens());
    expect(await earlyTokenWall('http://folo.test', new AbortController().signal).answer).toBe(false);
  });
});

describe('hub.features, hub.serverMock & ?mock=1 lazy chunk loading', () => {
  beforeEach(() => { saveHub(); vi.useFakeTimers(); });
  afterEach(teardownApi);

  it('re-probes features on 502 recovery, updates serverMock, and ignores stale responses from prior server addresses', async () => {
    const MOCK = ['queue_control'], REAL = ['queue_control', 'agent_labeling'];
    const all = new Map<string, { up: boolean; mock: boolean; features: readonly string[]; next: (() => Response | Promise<Response>)[] }>();
    const at = (base: string) => (all.has(base) || all.set(base, { up: true, mock: false, features: REAL, next: [] }), all.get(base)!);
    const answers = new Map<string, Promise<Response>>();
    vi.stubGlobal('fetch', async (url: string, init?: RequestInit) => {
      const [base, path] = url.split('/api'), s = at(base!);
      if (!s.up) throw new TypeError('Failed to fetch');
      if (path === '/health') return (s.next.shift() ?? (() => healthy({ mock: s.mock, features: s.features })))();
      if (init?.method === 'HEAD') return new Response(null, { status: 200 });
      return answers.get(url) ?? jsonRes({ datasets: [] });
    });

    const s = at(''); s.mock = true; s.features = MOCK;
    await hub.connect(); expect([hub.serverMock, hub.features]).toEqual([true, MOCK]);
    s.up = false; await expect(hub.api.datasets()).rejects.toThrow(); await tick();
    expect([hub.offline, hub.serverMock, hub.features]).toEqual([true, null, null]);
    s.up = true; s.mock = false; s.features = REAL;
    s.next.push(() => jsonRes({ error: { code: 'bad_gateway', message: 'x' } }, 502));
    await hub.api.datasets(); await tick(); expect([hub.offline, hub.features]).toEqual([false, null]);
    await tick(PROBE_DELAYS[0]!); expect([hub.serverMock, hub.features]).toEqual([false, REAL]);

    // Stale response from previous server URL never clears current server's offline state.
    const late = deferred<Response>(); answers.set('/api/datasets', late.promise);
    const old = hub.api.datasets();
    prefs.serverUrl = 'http://127.0.0.1:7861'; const b = at('http://127.0.0.1:7861');
    await hub.connect(); b.up = false; await expect(hub.api.datasets()).rejects.toThrow(); await tick();
    late.resolve(jsonRes({ datasets: [] })); await old; await tick();
    expect([hub.offline, hub.features]).toEqual([true, null]);
  });

  it('handles ?mock=1 lazy chunk retry, evaluation errors, demoSlow, and superseded connect', async () => {
    const actual = await vi.importActual('./mock');
    let fail: boolean | Error = true, gate: Promise<void> | null = null;
    const load = async () => {
      vi.resetModules();
      window.history.replaceState(null, '', '/?mock=1');
      vi.doMock('./mock', async () => {
        if (gate) await gate;
        if (fail instanceof Error) throw fail;
        if (fail) throw new TypeError('Failed to fetch dynamically imported module');
        return actual as object;
      });
      return import('./index');
    };
    try {
      const m1 = await load();
      await m1.hub.connect(); expect([m1.hub.mode, m1.hub.offline, m1.hub.demoError]).toEqual(['connecting', true, null]);
      fail = false; await tick(PROBE_DELAYS[0]!); expect([m1.hub.mode, m1.hub.reason]).toEqual(['mock', 'forced']);

      fail = new SyntaxError('Unexpected token <');
      const m2 = await load();
      await m2.hub.connect(); expect([m2.hub.mode, m2.hub.offline, m2.hub.demoError !== null, vi.getTimerCount()]).toEqual(['connecting', false, true, 0]);

      const d = deferred<void>(); [gate, fail] = [d.promise, false];
      const m3 = await load();
      const c1 = m3.hub.connect(); await tick(m3.SLOW_CONNECT); await c1;
      expect([m3.hub.mode, m3.hub.demoSlow]).toEqual(['connecting', true]);
      d.resolve(); await vi.waitFor(() => expect(m3.hub.mode).toBe('mock'));
      expect(m3.hub.demoSlow).toBe(false);
    } finally {
      vi.doUnmock('./mock');
      window.history.replaceState(null, '', '/');
    }
  });
});
