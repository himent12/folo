// @vitest-environment happy-dom
// The first handshake: Studio goes live only on FOLO's health payload and passing token check.
import { flush } from 'fw';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import ConnectionStatus from '$lib/shell/ConnectionStatus';
import OfflineNotice from '$lib/shell/OfflineNotice';
import ConnectionPanel from '../../routes/settings/ConnectionPanel';
import { ApiError } from './client';
import { accessCheck, earlyTokenWall, isHealth, NOT_FOLO, refusal, REFUSES_ACCESS, TOKEN_WALL, tokenWall } from './handshake';
import { CONNECT_TIMEOUT, hub, TOKEN_GRACE } from './index';
import { PROBE_DELAYS } from './reach';
import { healthy, jsonRes, mountShell, saveHub, stubFakeTimeout, teardownApi, tick, unauthorizedRes } from './testHelpers.testing';

describe('isHealth and refusal', () => {
  it("takes FOLO's health payload only", () => {
    expect(isHealth({ status: 'ok', version: '0.1.0', api: 'v1', mock: false })).toBe(true);
    expect(isHealth({ status: 'ok', version: '0.1.0', mock: true })).toBe(true);
    for (const h of [{}, { service: 'other' }, { status: 'ok' }, { status: 'ok', version: 1, mock: false }, null, 'ok', []]) {
      expect(isHealth(h)).toBe(false);
    }
  });

  it('says what an answer that is not usable was, and nothing for no answer', () => {
    expect(refusal(new TypeError('Failed to fetch'))).toBeNull();
    expect(refusal(new ApiError(0, 'network', 'x'))).toBeNull();
    expect(refusal(new ApiError(500, 'http_500', 'x'))).toBeNull();
    expect(refusal(new ApiError(502, 'http_502', 'x'))).toBeNull();
    expect(refusal(new ApiError(401, 'http_401', 'x'))).toBe('This server asks for sign-in (401).');
    expect(refusal(new ApiError(404, 'bad_response', 'x'))).toBe(NOT_FOLO);
    expect(refusal(new ApiError(500, 'bad_response', 'x'))).toBe(NOT_FOLO);
  });
});

describe('the first handshake with an address that answers', () => {
  beforeEach(() => { saveHub(); vi.useFakeTimers(); });
  afterEach(teardownApi);

  type Answer = (init?: RequestInit) => Response | Promise<Response>;
  const okHealth: Answer = () => healthy();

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
        } finally {
          pending--;
        }
      }
      if (!url.endsWith('/api/health')) throw new TypeError('Failed to fetch');
      const r = await answers[Math.min(health++, answers.length - 1)]!(init);
      afterAnswer(init?.signal);
      return r;
    });
    const { el, unmount } = mountShell(() => (<><ConnectionStatus collapsed={false} /><OfflineNotice /><ConnectionPanel /></>));
    const done = hub.connect();
    const said = () => {
      flush();
      return {
        mode: hub.mode,
        label: el.querySelector('.conn .label')!.textContent!.trim(),
        footer: el.querySelector('.conn .sr-only')!.textContent!.trim(),
        notice: el.querySelector('.notice .long')?.textContent?.trim() ?? '',
        short: el.querySelector('.notice .short')?.textContent?.trim() ?? '',
        settings: `${el.querySelector('.s-title')!.textContent!.trim()} | ${el.querySelector('.s-desc')!.textContent!.trim()}`,
      };
    };
    return { said, done, checks: () => health, heads: () => wall, pending: () => pending, cancelled: () => cancelled, abortedAfter: () => abortedAfter, unmount };
  }

  async function connectTo(answers: Answer[], runs: Answer[] = []) {
    const c = start(answers, runs);
    await c.done;
    flush();
    return c;
  }

  for (const [what, answer] of [
    ['an empty object', () => jsonRes({})],
    ['another service', () => jsonRes({ service: 'other' })],
    ['a 404 page', () => new Response('<!doctype html><title>404 Not Found</title>', { status: 404, headers: { 'content-type': 'text/html' } })],
  ] as const) {
    it(`does not go live on ${what}, says so, and keeps asking`, async () => {
      const c = await connectTo([answer]);
      const url = hub.serverUrl;
      expect(c.said()).toEqual({ mode: 'connecting', label: 'Not connected', footer: `${url}: ${NOT_FOLO} Retrying…`, notice: `${NOT_FOLO} Retrying…`, short: 'Not connected', settings: `Not connected | ${url}: ${NOT_FOLO} Retrying…` });
      expect([hub.offline, hub.reason, c.checks()]).toEqual([true, null, 1]);
      await tick(PROBE_DELAYS[0]!);
      expect([hub.mode, hub.refused, c.checks()]).toEqual(['connecting', NOT_FOLO, 2]);
    });
  }

  it('says a sign-in wall in front of the server is one', async () => {
    const c = await connectTo([() => new Response('', { status: 401 })]);
    const said = c.said();
    expect([said.mode, said.label, said.notice, said.short]).toEqual(['connecting', 'Not connected', 'This server asks for sign-in (401). Retrying…', 'Not connected']);
    expect(said.settings).toContain('This server asks for sign-in (401).');
  });

  it('does not go live on a server that answers its health but wants a token, and goes live once it does not', async () => {
    const c = await connectTo([okHealth], [unauthorizedRes, () => new Response(null, { status: 200 })]);
    const url = hub.serverUrl;
    expect(c.said()).toEqual({ mode: 'connecting', label: 'Not connected', footer: `${url}: ${TOKEN_WALL} Retrying…`, notice: `${TOKEN_WALL} Retrying…`, short: 'Not connected', settings: `Not connected | ${url}: ${TOKEN_WALL} Retrying…` });
    expect(hub.offline).toBe(true);
    await tick(PROBE_DELAYS[0]!);
    const said = c.said();
    expect([said.mode, said.label, hub.refused, hub.offline]).toEqual(['live', 'Connected', null, false]);
  });

  it('does not go live when post-health HEAD /api/runs answers 403, says access is refused, and goes live once it answers 200', async () => {
    const forbidden = () => new Response(null, { status: 403 });
    const c = await connectTo([okHealth], [forbidden, forbidden, () => new Response(null, { status: 200 })]);
    const said = c.said();
    expect([said.mode, said.label, said.notice, hub.refused, hub.offline]).toEqual(['connecting', 'Not connected', `${REFUSES_ACCESS} Retrying…`, REFUSES_ACCESS, true]);
    await tick(PROBE_DELAYS[0]!);
    const next = c.said();
    expect([next.mode, next.label, hub.refused, hub.offline]).toEqual(['live', 'Connected', null, false]);
  });

  it('cancels the retry backoff timer when a newer connect supersedes an unreachable connect', async () => {
    const c = start([() => Promise.reject(new TypeError('Failed to fetch'))]);
    await c.done;
    expect(vi.getTimerCount()).toBe(1);
    await hub.connect();
    expect(vi.getTimerCount()).toBe(1);
  });

  it('goes live with a real payload after two failures, and forgets what it said', async () => {
    const c = await connectTo([() => new Response('', { status: 401 }), () => jsonRes({ service: 'other' }), okHealth]);
    expect(hub.refused).toBe('This server asks for sign-in (401).');
    await tick(PROBE_DELAYS[0]!);
    expect([hub.mode, hub.refused]).toEqual(['connecting', NOT_FOLO]);
    await tick(PROBE_DELAYS[1]!);
    const said = c.said();
    expect([said.mode, said.label, said.notice, hub.refused, hub.offline, hub.version]).toEqual(['live', 'Connected', '', null, false, '0.1.0']);
  });

  it('keeps the features its health lists, forgets them in an outage, and asks them again when it is back', async () => {
    const listing = (features: string[]) => () => healthy({ features });
    const down = () => Promise.reject(new TypeError('Failed to fetch'));
    const c = await connectTo([listing(['queue_control', 'agent_labeling']), down, listing(['queue_control'])]);
    expect([hub.mode, hub.features, hub.lacks('agent_labeling')]).toEqual(['live', ['queue_control', 'agent_labeling'], false]);
    expect(await hub.suspect()).toBe(false);
    expect([hub.offline, hub.features, hub.lacks('agent_labeling')]).toEqual([true, null, false]);
    await tick(PROBE_DELAYS[0]!);
    expect([hub.offline, hub.features, hub.lacks('agent_labeling'), c.checks()]).toEqual([false, ['queue_control'], true, 4]);
    await tick(60_000);
    expect(c.checks()).toBe(4);
  });

  it('knows no features from a server whose health lists none, and so lacks none', async () => {
    await connectTo([okHealth]);
    expect([hub.mode, hub.features, hub.lacks('agent_labeling')]).toEqual(['live', null, false]);
  });

  it('says nothing came back when nothing answers, as before', async () => {
    const c = await connectTo([() => { throw new TypeError('Failed to fetch'); }]);
    const said = c.said();
    expect([said.label, said.notice, said.short, hub.refused]).toEqual(['Server offline', "Can't reach folo serve. Retrying…", 'Offline', null]);
  });

  const after = (ms: number, r: () => Response): Answer => () => new Promise((ok) => setTimeout(() => ok(r()), ms));
  const resetAfter = (ms: number): Answer => () => new Promise((_, no) => setTimeout(() => no(new TypeError('Failed to fetch')), ms));
  const hang: Answer = (init) => new Promise((_, no) => init?.signal?.addEventListener('abort', () => no(init.signal!.reason as Error)));
  const opens = () => new Response(null, { status: 200 });
  const notFolo = () => jsonRes({ service: 'other' });
  const status = (code: number, body: string | null = null) => () => new Response(body, { status: code });

  const [HEALTH, BEFORE, AFTER, SEQ] = [800, 100, 800 + TOKEN_GRACE / 2, 100];
  const outcomes: [string, (at: number) => Answer, 'wall' | 'open' | null][] = [
    ['401', (at) => after(at, unauthorizedRes), 'wall'],
    ['200', (at) => after(at, opens), 'open'],
    ['403', (at) => after(at, status(403)), null],
    ['404', (at) => after(at, status(404, 'not found')), null],
    ['an empty 500 (the dev proxy)', (at) => after(at, status(500)), null],
    ['a 500 with a body', (at) => after(at, () => jsonRes({ error: { code: 'internal', message: 'x', hint: null } }, 500)), null],
    ['502', (at) => after(at, status(502)), null],
    ['503', (at) => after(at, status(503)), null],
    ['504', (at) => after(at, status(504)), null],
    ['a reset connection', (at) => resetAfter(at), null],
  ];
  const ends = {
    wall: { mode: 'connecting', label: 'Not connected', notice: `${TOKEN_WALL} Retrying…`, refused: TOKEN_WALL, offline: true },
    open: { mode: 'live', label: 'Connected', notice: '', refused: null, offline: false },
  } as const;
  const end = (c: ReturnType<typeof start>) => {
    const s = c.said();
    return { mode: s.mode, label: s.label, notice: s.notice, refused: hub.refused, offline: hub.offline };
  };

  for (const [what, early, used] of outcomes) {
    for (const [when, at] of [['before', BEFORE], ['after', AFTER]] as const) {
      for (const truth of used ? [used] : (['wall', 'open'] as const)) {
        it(`early token check: ${what} ${when} the health, the server ${truth === 'wall' ? 'walled' : 'open'}: as the check after the health alone`, async () => {
          const c = start([after(HEALTH, healthy)], [early(at), after(SEQ, truth === 'wall' ? unauthorizedRes : opens)]);
          await tick(HEALTH + TOKEN_GRACE + SEQ);
          await c.done;
          expect(end(c)).toEqual(ends[truth]);
          expect([c.heads(), c.pending(), c.abortedAfter()]).toEqual([used ? 1 : 2, 0, 0]);
        });
      }
    }
  }

  for (const truth of ['wall', 'open'] as const) {
    it(`early token check that hangs, the server ${truth === 'wall' ? 'walled' : 'open'}: cancelled after the grace, asked again`, async () => {
      const c = start([after(HEALTH, healthy)], [hang, after(SEQ, truth === 'wall' ? unauthorizedRes : opens)]);
      await tick(HEALTH + TOKEN_GRACE - 1);
      expect([hub.mode, hub.offline, c.heads(), c.pending()]).toEqual(['connecting', false, 1, 1]);
      await tick(1);
      expect([c.heads(), c.pending()]).toEqual([2, 1]);
      await tick(SEQ);
      await c.done;
      expect(end(c)).toEqual(ends[truth]);
      expect([c.pending(), c.cancelled(), c.abortedAfter()]).toEqual([0, 1, 0]);
    });

    it(`leaves an early token check that answered alone, the server ${truth === 'wall' ? 'walled' : 'open'}`, async () => {
      for (const early of [after(BEFORE, truth === 'wall' ? unauthorizedRes : opens), after(AFTER, status(403))]) {
        const c = start([after(HEALTH, healthy)], [early, after(SEQ, truth === 'wall' ? unauthorizedRes : opens)]);
        await tick(HEALTH + TOKEN_GRACE + SEQ);
        await c.done;
        await tick();
        expect(end(c)).toEqual(ends[truth]);
        expect([c.pending(), c.cancelled(), c.abortedAfter()]).toEqual([0, 0, 0]);
        c.unmount();
      }
    });
  }

  describe('at the connect timeout', () => {
    beforeEach(() => stubFakeTimeout());
    const offline = { mode: 'connecting', label: 'Server offline', notice: "Can't reach folo serve. Retrying…", refused: null, offline: true };
    for (const [before, seq] of [[100, 40], [300, 150]] as const) {
      for (const truth of ['wall', 'open'] as const) {
        it(`health ${before} ms before the timeout, the early token check stalled, the check after the health in ${seq} ms, the server ${truth === 'wall' ? 'walled' : 'open'}: as the check after the health alone`, async () => {
          const c = start([after(CONNECT_TIMEOUT - before, healthy)], [hang, after(seq, truth === 'wall' ? unauthorizedRes : opens)]);
          await tick(CONNECT_TIMEOUT - before + TOKEN_GRACE + seq);
          await c.done;
          expect(end(c)).toEqual(ends[truth]);
          expect([c.heads(), c.pending()]).toEqual([2, 0]);
        });
      }
    }
    it('a check after the health that takes longer than it had with `main` still times out', async () => {
      const c = start([after(CONNECT_TIMEOUT - 100, healthy)], [hang, after(150, opens)]);
      await tick(CONNECT_TIMEOUT + TOKEN_GRACE + 150);
      await c.done;
      expect(end(c)).toEqual(offline);
      expect([c.heads(), c.pending()]).toEqual([2, 0]);
    });
  });

  for (const [what, runs] of [['before', [unauthorizedRes]], ['after', [after(300, unauthorizedRes)]]] as const) {
    it(`says an address that is not FOLO is not, when its token check answers 401 ${what} the health`, async () => {
      const c = await connectTo([notFolo], [...runs]);
      await tick(300);
      expect(c.said()).toMatchObject({ mode: 'connecting', label: 'Not connected', notice: `${NOT_FOLO} Retrying…` });
      expect([hub.refused, c.pending()]).toEqual([NOT_FOLO, 0]);
    });
  }

  for (const [what, health] of [
    ['nothing answers the health check', () => Promise.reject(new TypeError('Failed to fetch'))],
    ['the health answer is not FOLO', notFolo],
  ] as const) {
    it(`cancels a token check that hangs when ${what}, before the next check`, async () => {
      const c = start([health], [hang]);
      await c.done;
      await tick();
      expect([hub.mode, c.heads(), c.pending()]).toEqual(['connecting', 1, 0]);
      await tick(PROBE_DELAYS[0]!);
      expect([c.checks(), c.heads(), c.pending()]).toEqual([2, 2, 0]);
      await tick(PROBE_DELAYS[1]!);
      expect([c.checks(), c.heads(), c.pending()]).toEqual([3, 3, 0]);
    });
  }

  it('sends cache: no-store on auth probes and falls back to GET when a proxy rejects HEAD with 405 or 501 (#382)', async () => {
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
    vi.stubGlobal('fetch', async (_url: string, init?: RequestInit) => (init && earlyInits.push(init), new Response(null, { status: 200 })));
    expect(await earlyTokenWall('http://folo.test', new AbortController().signal).answer).toBe(false);
    expect(earlyInits[0]?.cache).toBe('no-store');
  });
});
