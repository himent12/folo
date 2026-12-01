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
    expect(isHealth({ status: 'ok', version: '0.1.0', mock: true })).toBe(true);
    for (const h of [{}, { service: 'other' }, { status: 'ok' }, { status: 'ok', version: 1, mock: false }, null, 'ok', []])
      expect(isHealth(h)).toBe(false);

    expect(refusal(new TypeError('Failed to fetch'))).toBeNull();
    expect(refusal(new ApiError(0, 'network', 'x'))).toBeNull();
    expect(refusal(new ApiError(500, 'http_500', 'x'))).toBeNull();
    expect(refusal(new ApiError(502, 'http_502', 'x'))).toBeNull();
    expect(refusal(new ApiError(401, 'http_401', 'x'))).toBe('This server asks for sign-in (401).');
    expect(refusal(new ApiError(404, 'bad_response', 'x'))).toBe(NOT_FOLO);
    expect(refusal(new ApiError(500, 'bad_response', 'x'))).toBe(NOT_FOLO);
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
  const resetAfter = (ms: number): Answer => () => new Promise((_, no) => setTimeout(() => no(new TypeError('Failed to fetch')), ms));
  const hang: Answer = (init) => new Promise((_, no) => init?.signal?.addEventListener('abort', () => no(init.signal!.reason as Error)));

  function start(answers: Answer[], runs: Answer[] = []) {
    let [health, wall, pending, cancelled, abortedAfter] = [0, 0, 0, 0, 0];
    const afterAnswer = (signal: AbortSignal | null | undefined) => signal?.addEventListener('abort', () => abortedAfter++, { once: true });
    vi.stubGlobal('fetch', async (url: string, init?: RequestInit) => {
      if (url.endsWith('/api/runs') && init?.method === 'HEAD') {
        wall++;
        if (!runs.length) throw new TypeError('Failed to fetch');
        const answer = runs[Math.min(wall - 1, runs.length - 1)]!;
        pending++;
        try {
          return await new Promise<Response>((ok, no) => {
            const signal = init?.signal;
            if (signal?.aborted) return no(signal.reason as Error);
            let out = true;
            const abort = () => { cancelled++; no(signal!.reason as Error); };
            signal?.addEventListener('abort', abort, { once: true });
            const settle = () => { out = false; signal?.removeEventListener('abort', abort); afterAnswer(signal); };
            Promise.resolve().then(() => answer(init)).then((r) => { if (out) settle(); ok(r); }, (e: unknown) => { if (out) settle(); no(e); });
          });
        } finally { pending--; }
      }
      if (!url.endsWith('/api/health')) throw new TypeError('Failed to fetch');
      const r = await answers[Math.min(health++, answers.length - 1)]!(init);
      afterAnswer(init?.signal);
      return r;
    });
    const { el, unmount } = mountShell(() => (<><ConnectionStatus collapsed={false} /><OfflineNotice /><ConnectionPanel /></>));
    const done = hub.connect();
    const said = () => (flush(), {
      mode: hub.mode,
      label: el.querySelector('.conn .label')!.textContent!.trim(),
      footer: el.querySelector('.conn .sr-only')!.textContent!.trim(),
      notice: el.querySelector('.notice .long')?.textContent?.trim() ?? '',
      short: el.querySelector('.notice .short')?.textContent?.trim() ?? '',
      settings: `${el.querySelector('.s-title')!.textContent!.trim()} | ${el.querySelector('.s-desc')!.textContent!.trim()}`,
    });
    return { said, done, checks: () => health, heads: () => wall, pending: () => pending, cancelled: () => cancelled, abortedAfter: () => abortedAfter, unmount };
  }

  const connectTo = async (answers: Answer[], runs: Answer[] = []) => {
    const c = start(answers, runs);
    await c.done;
    flush();
    return c;
  };
  const end = (c: ReturnType<typeof start>) => {
    const s = c.said();
    return { mode: s.mode, label: s.label, notice: s.notice, refused: hub.refused, offline: hub.offline };
  };
  const ends = {
    wall: { mode: 'connecting', label: 'Not connected', notice: `${TOKEN_WALL} Retrying…`, refused: TOKEN_WALL, offline: true },
    open: { mode: 'live', label: 'Connected', notice: '', refused: null, offline: false },
  } as const;

  it('refuses non-FOLO payloads, sign-in walls, 401/403 token walls, and goes live on valid health', async () => {
    for (const answer of [() => jsonRes({}), notFolo, () => new Response('<!doctype html><title>404 Not Found</title>', { status: 404, headers: { 'content-type': 'text/html' } })]) {
      const c = await connectTo([answer]);
      const url = hub.serverUrl;
      expect(c.said()).toEqual({ mode: 'connecting', label: 'Not connected', footer: `${url}: ${NOT_FOLO} Retrying…`, notice: `${NOT_FOLO} Retrying…`, short: 'Not connected', settings: `Not connected | ${url}: ${NOT_FOLO} Retrying…` });
      expect([hub.offline, hub.reason, c.checks()]).toEqual([true, null, 1]);
      await tick(PROBE_DELAYS[0]!);
      expect([hub.mode, hub.refused, c.checks()]).toEqual(['connecting', NOT_FOLO, 2]);
      c.unmount();
    }

    const c401 = await connectTo([status(401, '')]);
    const s401 = c401.said();
    expect([s401.mode, s401.label, s401.notice, s401.short]).toEqual(['connecting', 'Not connected', 'This server asks for sign-in (401). Retrying…', 'Not connected']);
    expect(s401.settings).toContain('This server asks for sign-in (401).');
    c401.unmount();

    const cWall = await connectTo([okHealth], [unauthorizedRes, opens]);
    const url = hub.serverUrl;
    expect(cWall.said()).toEqual({ mode: 'connecting', label: 'Not connected', footer: `${url}: ${TOKEN_WALL} Retrying…`, notice: `${TOKEN_WALL} Retrying…`, short: 'Not connected', settings: `Not connected | ${url}: ${TOKEN_WALL} Retrying…` });
    expect(hub.offline).toBe(true);
    await tick(PROBE_DELAYS[0]!);
    expect([cWall.said().mode, cWall.said().label, hub.refused, hub.offline]).toEqual(['live', 'Connected', null, false]);
    cWall.unmount();

    const c403 = await connectTo([okHealth], [status(403), status(403), opens]);
    expect([c403.said().mode, c403.said().label, c403.said().notice, hub.refused, hub.offline]).toEqual(['connecting', 'Not connected', `${REFUSES_ACCESS} Retrying…`, REFUSES_ACCESS, true]);
    await tick(PROBE_DELAYS[0]!);
    expect([c403.said().mode, c403.said().label, hub.refused, hub.offline]).toEqual(['live', 'Connected', null, false]);
    c403.unmount();

    const cRec = await connectTo([status(401, ''), notFolo, okHealth]);
    expect(hub.refused).toBe('This server asks for sign-in (401).');
    await tick(PROBE_DELAYS[0]!);
    expect([hub.mode, hub.refused]).toEqual(['connecting', NOT_FOLO]);
    await tick(PROBE_DELAYS[1]!);
    const sRec = cRec.said();
    expect([sRec.mode, sRec.label, sRec.notice, hub.refused, hub.offline, hub.version]).toEqual(['live', 'Connected', '', null, false, '0.1.0']);
    cRec.unmount();

    const cDown = await connectTo([() => { throw new TypeError('Failed to fetch'); }]);
    const sDown = cDown.said();
    expect([sDown.label, sDown.notice, sDown.short, hub.refused]).toEqual(['Server offline', "Can't reach folo serve. Retrying…", 'Offline', null]);
  });

  it('cancels retry timer on superseded connect and tracks health features across outages', async () => {
    const cSup = start([() => Promise.reject(new TypeError('Failed to fetch'))]);
    await cSup.done;
    expect(vi.getTimerCount()).toBe(1);
    await hub.connect();
    expect(vi.getTimerCount()).toBe(1);
    cSup.unmount();

    const listing = (features: string[]) => () => healthy({ features });
    const down = () => Promise.reject(new TypeError('Failed to fetch'));
    const cFeat = await connectTo([listing(['queue_control', 'agent_labeling']), down, listing(['queue_control'])]);
    expect([hub.mode, hub.features, hub.lacks('agent_labeling')]).toEqual(['live', ['queue_control', 'agent_labeling'], false]);
    expect(await hub.suspect()).toBe(false);
    expect([hub.offline, hub.features, hub.lacks('agent_labeling')]).toEqual([true, null, false]);
    await tick(PROBE_DELAYS[0]!);
    expect([hub.offline, hub.features, hub.lacks('agent_labeling'), cFeat.checks()]).toEqual([false, ['queue_control'], true, 4]);
    await tick(60_000);
    expect(cFeat.checks()).toBe(4);
    cFeat.unmount();

    await connectTo([okHealth]);
    expect([hub.mode, hub.features, hub.lacks('agent_labeling')]).toEqual(['live', null, false]);
  });

  it('handles all early token check outcomes before/after health, hangs, timeouts, and non-FOLO cancellations', async () => {
    const [HEALTH_MS, BEFORE, AFTER, SEQ] = [800, 100, 800 + TOKEN_GRACE / 2, 100];
    const outcomes: [(at: number) => Answer, 'wall' | 'open' | null][] = [
      [(at) => after(at, unauthorizedRes), 'wall'],
      [(at) => after(at, opens), 'open'],
      [(at) => after(at, status(403)), null],
      [(at) => after(at, status(404, 'not found')), null],
      [(at) => after(at, status(500)), null],
      [(at) => after(at, () => jsonRes({ error: { code: 'internal', message: 'x', hint: null } }, 500)), null],
      [(at) => after(at, status(502)), null],
      [(at) => after(at, status(503)), null],
      [(at) => after(at, status(504)), null],
      [(at) => resetAfter(at), null],
    ];
    for (const [early, used] of outcomes) {
      for (const at of [BEFORE, AFTER]) {
        for (const truth of used ? [used] : (['wall', 'open'] as const)) {
          const c = start([after(HEALTH_MS, healthy)], [early(at), after(SEQ, truth === 'wall' ? unauthorizedRes : opens)]);
          await tick(HEALTH_MS + TOKEN_GRACE + SEQ);
          await c.done;
          expect(end(c)).toEqual(ends[truth]);
          expect([c.heads(), c.pending(), c.abortedAfter()]).toEqual([used ? 1 : 2, 0, 0]);
          c.unmount();
        }
      }
    }

    for (const truth of ['wall', 'open'] as const) {
      const cHang = start([after(HEALTH_MS, healthy)], [hang, after(SEQ, truth === 'wall' ? unauthorizedRes : opens)]);
      await tick(HEALTH_MS + TOKEN_GRACE - 1);
      expect([hub.mode, hub.offline, cHang.heads(), cHang.pending()]).toEqual(['connecting', false, 1, 1]);
      await tick(1);
      expect([cHang.heads(), cHang.pending()]).toEqual([2, 1]);
      await tick(SEQ);
      await cHang.done;
      expect(end(cHang)).toEqual(ends[truth]);
      expect([cHang.pending(), cHang.cancelled(), cHang.abortedAfter()]).toEqual([0, 1, 0]);
      cHang.unmount();

      for (const early of [after(BEFORE, truth === 'wall' ? unauthorizedRes : opens), after(AFTER, status(403))]) {
        const cLeave = start([after(HEALTH_MS, healthy)], [early, after(SEQ, truth === 'wall' ? unauthorizedRes : opens)]);
        await tick(HEALTH_MS + TOKEN_GRACE + SEQ);
        await cLeave.done;
        await tick();
        expect(end(cLeave)).toEqual(ends[truth]);
        expect([cLeave.pending(), cLeave.cancelled(), cLeave.abortedAfter()]).toEqual([0, 0, 0]);
        cLeave.unmount();
      }
    }

    for (const runs of [[unauthorizedRes], [after(300, unauthorizedRes)]]) {
      const cNf = await connectTo([notFolo], runs);
      await tick(300);
      expect(cNf.said()).toMatchObject({ mode: 'connecting', label: 'Not connected', notice: `${NOT_FOLO} Retrying…` });
      expect([hub.refused, cNf.pending()]).toEqual([NOT_FOLO, 0]);
      cNf.unmount();
    }

    for (const health of [() => Promise.reject(new TypeError('Failed to fetch')), notFolo]) {
      const cCan = start([health], [hang]);
      await cCan.done;
      await tick();
      expect([hub.mode, cCan.heads(), cCan.pending()]).toEqual(['connecting', 1, 0]);
      await tick(PROBE_DELAYS[0]!);
      expect([cCan.checks(), cCan.heads(), cCan.pending()]).toEqual([2, 2, 0]);
      await tick(PROBE_DELAYS[1]!);
      expect([cCan.checks(), cCan.heads(), cCan.pending()]).toEqual([3, 3, 0]);
      cCan.unmount();
    }
  });

  it('respects CONNECT_TIMEOUT budget and falls back to GET with cache:no-store when HEAD returns 405/501', async () => {
    stubFakeTimeout();
    const offline = { mode: 'connecting', label: 'Server offline', notice: "Can't reach folo serve. Retrying…", refused: null, offline: true };
    for (const [before, seq] of [[100, 40], [300, 150]] as const) {
      for (const truth of ['wall', 'open'] as const) {
        const c = start([after(CONNECT_TIMEOUT - before, healthy)], [hang, after(seq, truth === 'wall' ? unauthorizedRes : opens)]);
        await tick(CONNECT_TIMEOUT - before + TOKEN_GRACE + seq);
        await c.done;
        expect(end(c)).toEqual(ends[truth]);
        expect([c.heads(), c.pending()]).toEqual([2, 0]);
        c.unmount();
      }
    }
    const cLate = start([after(CONNECT_TIMEOUT - 100, healthy)], [hang, after(150, opens)]);
    await tick(CONNECT_TIMEOUT + TOKEN_GRACE + 150);
    await cLate.done;
    expect(end(cLate)).toEqual(offline);
    expect([cLate.heads(), cLate.pending()]).toEqual([2, 0]);
    cLate.unmount();

    for (const rejectStatus of [405, 501] as const) {
      for (const [getStatus, expectedWall, expectedAccess] of [[200, null, 'in'], [401, 401, 401], [403, 403, 403]] as const) {
        const calls: Array<{ method?: string; cache?: RequestCache }> = [];
        let cancelled = 0;
        vi.stubGlobal('fetch', async (_url: string, init?: RequestInit) => {
          calls.push({ method: init?.method, cache: init?.cache });
          if (init?.method === 'HEAD') return new Response(null, { status: rejectStatus });
          return new Response(new ReadableStream({ cancel() { cancelled++; } }), { status: getStatus });
        });
        const ctrl = new AbortController();
        expect(await tokenWall('http://folo.test', ctrl.signal)).toBe(expectedWall);
        expect(await accessCheck('http://folo.test', ctrl.signal)).toBe(expectedAccess);
        expect(calls).toEqual([{ method: 'HEAD', cache: 'no-store' }, { method: 'GET', cache: 'no-store' }, { method: 'HEAD', cache: 'no-store' }, { method: 'GET', cache: 'no-store' }]);
        expect(cancelled).toBe(2);
      }
    }
    const earlyInits: RequestInit[] = [];
    vi.stubGlobal('fetch', async (_url: string, init?: RequestInit) => (init && earlyInits.push(init), opens()));
    expect(await earlyTokenWall('http://folo.test', new AbortController().signal).answer).toBe(false);
    expect(earlyInits[0]?.cache).toBe('no-store');
  });
});

describe('hub.features and hub.serverMock across outages and address switches', () => {
  const MOCK = ['queue_control'];
  const REAL = ['queue_control', 'agent_labeling'];
  beforeEach(() => { saveHub(); vi.useFakeTimers(); });
  afterEach(teardownApi);

  function servers() {
    const all = new Map<string, { up: boolean; features: readonly string[]; next: (() => Response | Promise<Response>)[]; healths: number }>();
    const at = (base: string) => (all.has(base) || all.set(base, { up: true, features: REAL, next: [], healths: 0 }), all.get(base)!);
    const answers = new Map<string, Promise<Response>>();
    vi.stubGlobal('fetch', async (url: string, init?: RequestInit) => {
      const [base, path] = url.split('/api');
      const s = at(base!);
      if (!s.up) throw new TypeError('Failed to fetch');
      if (path === '/health') return (s.healths++, (s.next.shift() ?? (() => healthy({ features: s.features })))());
      if (init?.method === 'HEAD') return new Response(null, { status: 200 });
      return answers.get(url) ?? jsonRes({ datasets: [] });
    });
    return { at, answers };
  }
  const outage = async () => { await expect(hub.api.datasets()).rejects.toThrow(); await tick(); expect(hub.offline).toBe(true); };

  it('re-probes features on 502 recovery, tracks held health answers, and updates serverMock', async () => {
    const s = servers().at('');
    s.features = MOCK;
    await hub.connect();
    expect([hub.features, hub.lacks('agent_labeling')]).toEqual([MOCK, true]);
    s.up = false;
    await outage();
    expect([hub.features, hub.lacks('agent_labeling')]).toEqual([null, false]);
    s.up = true;
    s.features = REAL;
    s.next.push(() => jsonRes({ error: { code: 'bad_gateway', message: 'x' } }, 502));
    const before = s.healths;
    await hub.api.datasets();
    await tick();
    expect([hub.offline, hub.features, hub.lacks('agent_labeling'), s.healths - before]).toEqual([false, null, false, 1]);
    await tick(PROBE_DELAYS[0]!);
    expect([hub.features, hub.lacks('agent_labeling'), s.healths - before]).toEqual([REAL, false, 2]);
    await tick(60_000);
    expect(s.healths - before).toBe(2);

    s.up = false;
    await outage();
    s.up = true;
    s.features = MOCK;
    const answer = deferred<Response>();
    s.next.push(() => answer.promise);
    await hub.api.datasets();
    await tick();
    expect([hub.offline, hub.features]).toEqual([false, null]);
    answer.resolve(healthy({ features: MOCK }));
    await tick();
    expect([hub.features, hub.lacks('agent_labeling')]).toEqual([MOCK, true]);
  });

  it('tracks hub.serverMock across mock->real restart and reconnects', async () => {
    const s = servers().at('');
    s.next.push(() => healthy({ mock: true, features: MOCK }));
    await hub.connect();
    expect(hub.serverMock).toBe(true);
    s.up = false;
    await outage();
    expect(hub.serverMock).toBeNull();
    s.up = true;
    const h = deferred<Response>();
    s.next.push(() => h.promise);
    await hub.api.datasets();
    await tick();
    expect([hub.offline, hub.serverMock]).toEqual([false, null]);
    h.resolve(healthy({ features: REAL }));
    await tick();
    expect(hub.serverMock).toBe(false);

    let mock = true;
    vi.stubGlobal('fetch', async (url: string, init?: RequestInit) =>
      url.endsWith('/api/health') ? healthy({ mock, features: MOCK }) : init?.method === 'HEAD' ? new Response(null, { status: 200 }) : jsonRes({ datasets: [] }),
    );
    await hub.connect();
    expect(hub.serverMock).toBe(true);
    mock = false;
    const again = hub.connect();
    expect(hub.serverMock).toBeNull();
    await again;
    expect(hub.serverMock).toBe(false);
  });

  it('ignores stale responses from prior server addresses and late probes, and recovers on probe headers', async () => {
    const net = servers();
    await hub.connect();
    const late = deferred<Response>();
    net.answers.set('/api/datasets', late.promise);
    const old = hub.api.datasets();
    prefs.serverUrl = 'http://127.0.0.1:7861';
    const b = net.at('http://127.0.0.1:7861');
    await hub.connect();
    expect([hub.mode, hub.offline, hub.features]).toEqual(['live', false, REAL]);
    b.up = false;
    await outage();
    late.resolve(jsonRes({ datasets: [] }));
    await old;
    await tick();
    expect([hub.offline, hub.features]).toEqual([true, null]);
    b.up = true;
    b.features = MOCK;
    await tick(PROBE_DELAYS[0]!);
    expect([hub.offline, hub.features]).toEqual([false, MOCK]);

    prefs.serverUrl = '';
    const s = servers().at('');
    s.features = MOCK;
    await hub.connect();
    s.up = false;
    await outage();
    s.up = true;
    s.features = REAL;
    const probe = deferred<Response>();
    s.next.push(() => probe.promise);
    await tick(PROBE_DELAYS[0]!);
    expect(hub.offline).toBe(true);
    await hub.api.datasets();
    await tick();
    expect([hub.offline, hub.features, hub.lacks('agent_labeling')]).toEqual([false, REAL, false]);
    probe.resolve(healthy({ features: MOCK }));
    await tick(60_000);
    expect([hub.offline, hub.features, hub.lacks('agent_labeling')]).toEqual([false, REAL, false]);

    s.up = false;
    await outage();
    s.up = true;
    let endBody!: () => void;
    const body = new ReadableStream<Uint8Array>({ start: (c) => void (endBody = () => (c.enqueue(new TextEncoder().encode('{}')), c.close())) });
    s.next.push(() => new Response(body, { status: 200, headers: { 'content-type': 'application/json' } }));
    await tick(PROBE_DELAYS[0]!);
    expect([hub.offline, hub.features]).toEqual([false, REAL]);
    endBody();
    await tick();
    expect([hub.offline, hub.features]).toEqual([false, REAL]);
  });
});

describe('?mock=1 lazy chunk loading', () => {
  let loads = 0;
  let fail: boolean | Error | { raw: unknown } = true;
  let gate: Promise<void> | null = null;
  let actual: unknown;

  beforeEach(async () => {
    actual ??= await vi.importActual('./mock');
    vi.useFakeTimers();
    vi.resetModules();
    window.history.replaceState(null, '', '/?mock=1');
    [loads, fail, gate] = [0, true, null];
    vi.doMock('./mock', async () => {
      loads++;
      if (gate) await gate;
      if (fail instanceof Error) throw fail;
      if (typeof fail === 'object' && fail !== null && 'raw' in fail) throw fail.raw;
      if (fail) throw new TypeError('Failed to fetch dynamically imported module');
      return actual as object;
    });
  });
  afterEach(() => {
    vi.doUnmock('./mock');
    vi.useRealTimers();
    window.history.replaceState(null, '', '/');
  });

  it('retries failed fetches, cancels superseded retry timers, and recovers when chunk loads', async () => {
    const { hub: h } = await import('./index');
    await h.connect();
    expect([h.mode, h.offline, h.demoError]).toEqual(['connecting', true, null]);
    const one = vi.getTimerCount();
    await h.connect();
    expect(vi.getTimerCount()).toBe(one);
    fail = false;
    const before = loads;
    await tick(PROBE_DELAYS[0]!);
    expect([loads - before, h.mode, h.offline, h.reason, h.demoError]).toEqual([1, 'mock', false, 'forced', null]);
  });

  it('surfaces evaluation errors without retrying', async () => {
    const boom = new SyntaxError('Unexpected token <');
    fail = boom;
    const { hub: h } = await import('./index');
    await h.connect();
    expect([h.mode, h.offline, h.demoSlow]).toEqual(['connecting', false, false]);
    const err = h.demoError as (Error & { cause?: unknown }) | null;
    expect(err === boom || err?.cause === boom).toBe(true);
    const before = loads;
    expect(vi.getTimerCount()).toBe(0);
    await tick(PROBE_DELAYS[0]! * 3);
    expect(loads).toBe(before);
  });

  it('normalizes null/undefined evaluation rejections so demoError is never swallowed', async () => {
    fail = { raw: null };
    const { hub: h } = await import('./index');
    await h.connect();
    expect([h.mode, h.offline, h.demoError !== null, vi.getTimerCount()]).toEqual(['connecting', false, true, 0]);
  });

  it('marks demoSlow on slow initial load and recovers once it finishes', async () => {
    const d = deferred<void>();
    [gate, fail] = [d.promise, false];
    const { hub: h, SLOW_CONNECT } = await import('./index');
    const conn = h.connect();
    expect(h.demoSlow).toBe(false);
    await tick(SLOW_CONNECT);
    await conn;
    expect([h.mode, h.offline, h.demoSlow, h.demoError]).toEqual(['connecting', false, true, null]);
    d.resolve();
    await vi.waitFor(() => expect(h.mode).toBe('mock'));
    expect([h.offline, h.demoSlow, h.demoError, h.reason]).toEqual([false, false, null, 'forced']);
  });

  it('marks demoSlow when a retry after a failed fetch stalls, and clears it on recovery', async () => {
    const { hub: h, SLOW_CONNECT } = await import('./index');
    await h.connect();
    expect([h.mode, h.offline, h.demoSlow]).toEqual(['connecting', true, false]);
    const d = deferred<void>();
    [gate, fail] = [d.promise, false];
    await tick(PROBE_DELAYS[0]!);
    await tick(SLOW_CONNECT);
    expect([h.mode, h.offline, h.demoSlow, h.demoError]).toEqual(['connecting', true, true, null]);
    d.resolve();
    await vi.waitFor(() => expect(h.mode).toBe('mock'));
    expect([h.offline, h.demoSlow, h.demoError]).toEqual([false, false, null]);
  });

  it('settles a superseded connect() immediately when loadMock() is hanging', async () => {
    const d = deferred<void>();
    [gate, fail] = [d.promise, false];
    const { hub: h } = await import('./index');
    let firstSettled = false;
    const first = h.connect().then(() => { firstSettled = true; });
    const second = h.connect();
    await first;
    expect(firstSettled).toBe(true);
    d.resolve();
    await second;
    await vi.waitFor(() => expect(h.mode).toBe('mock'));
  });
});
