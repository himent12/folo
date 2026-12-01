// @vitest-environment happy-dom
// Whether the server in use still lets Studio in (#323): only the token check changes it, a request's 401/403 only asks for one.
import { flush } from 'fw';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import ConnectionStatus from '$lib/shell/ConnectionStatus';
import Topbar from '$lib/shell/Topbar';
import { Access } from './access';
import { REFUSES_ACCESS, TOKEN_WALL, type AccessAnswer } from './handshake';
import { hub } from './index';
import { PROBE_DELAYS } from './reach';
import { deferred, healthy, jsonRes, mountShell, onTeardown, saveHub, teardownApi, tick, unauthorizedRes } from './testHelpers.testing';

function held() {
  const asked: ((a: AccessAnswer) => void)[] = [];
  const signals: AbortSignal[] = [];
  const access = new Access();
  access.reset((s) => (signals.push(s), new Promise<AccessAnswer>((answer) => asked.push(answer))));
  return { access, asked, signals };
}

describe('Access', () => {
  beforeEach(() => vi.useFakeTimers());
  afterEach(teardownApi);

  it('asks one check for many refusals; refused only when it says so, checked again until let in', async () => {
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
  });

  it('round 1 #2: a refusal sent after the check out started gets exactly one more check, which decides', async () => {
    const { access, asked } = held();
    access.refused(access.checks);
    const sent = access.checks;
    access.refused(sent);
    access.refused(sent);
    expect(asked.length).toBe(1);
    asked[0]!('in');
    await tick();
    expect([asked.length, access.refusal]).toEqual([2, null]);
    asked[1]!(401);
    await tick();
    expect([asked.length, access.refusal]).toEqual([2, 401]);
  });

  it('a refusal of a request sent before the check out started adds nothing: that check answers for it', async () => {
    const { access, asked } = held();
    const before = access.checks;
    access.refused(before);
    access.refused(before);
    asked[0]!('in');
    await tick(60_000);
    expect([asked.length, access.refusal]).toEqual([1, null]);
  });

  it('round 1 #3: a 403 is a refusal; a check that cannot tell never is, nor lets Studio in', async () => {
    const { access, asked } = held();
    access.refused(access.checks);
    asked[0]!(null);
    await tick(60_000);
    expect([asked.length, access.refusal]).toEqual([1, null]);
    access.refused(access.checks);
    asked[1]!(403);
    await tick();
    expect(access.refusal).toBe(403);
    await tick(PROBE_DELAYS[0]!);
    asked[2]!(null);
    await tick();
    expect(access.refusal).toBe(403);
  });

  it('only the latest check started may change the state: a new server drops the check out', async () => {
    const { access, asked } = held();
    access.refused(access.checks);
    access.reset(() => new Promise<AccessAnswer>((answer) => asked.push(answer)));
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
  });

  it('aborts an in-flight accessCheck signal immediately on reset()', () => {
    const { access, signals } = held();
    access.refused(access.checks);
    expect([signals.length, signals[0]!.aborted]).toEqual([1, false]);
    access.reset(null);
    expect(signals[0]!.aborted).toBe(true);
  });

  it('recheck() supersedes an in-flight pre-outage check and clears refusal as soon as the fresh check lets Studio in', async () => {
    const { access, asked, signals } = held();
    access.refused(access.checks);
    asked[0]!(401);
    await tick();
    expect(access.refusal).toBe(401);
    await tick(PROBE_DELAYS[0]!);
    expect([signals.length, signals[1]!.aborted]).toEqual([2, false]);
    access.recheck();
    expect([signals[1]!.aborted, signals.length, signals[2]!.aborted]).toEqual([true, 3, false]);
    asked[1]!(401);
    await tick();
    expect(access.refusal).toBe(401);
    asked[2]!('in');
    await tick();
    expect([access.refusal, access.back]).toEqual([null, 1]);
  });

  it('does not clear refusal or bump back on an in answer when a newer refusal queued #again (#382)', async () => {
    const { access, asked } = held();
    access.refused(access.checks);
    asked[0]!(401);
    await tick();
    expect([access.refusal, access.back]).toEqual([401, 0]);
    await tick(PROBE_DELAYS[0]!);
    expect(asked.length).toBe(2);
    access.refused(access.checks);
    asked[1]!('in');
    await tick();
    expect([asked.length, access.refusal, access.back]).toEqual([3, 401, 0]);
    asked[2]!(401);
    await tick();
    expect([access.refusal, access.back]).toEqual([401, 0]);
  });
});

describe('hub.refused with the server', () => {
  beforeEach(() => { saveHub(); vi.useFakeTimers(); });
  afterEach(teardownApi);

  const sseOk = () => new Response(new ReadableStream({ start: () => {} }), { headers: { 'content-type': 'text/event-stream' } });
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

  it('says so when the server stops letting Studio in mid-session, in the words of a fresh visit, and comes back by itself (#323)', async () => {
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
  });

  it('round 1 #1: an event stream that opens late, or a 200 to a request sent earlier, does not undo a refusal', async () => {
    const [stream, list] = [deferred<void>(), deferred<void>()];
    const s = mockServer((url) =>
      url.endsWith('/events') ? stream.promise.then(sseOk)
      : url.endsWith('/api/datasets') && s.token ? list.promise.then(() => jsonRes({ datasets: [] })) : null,
    );
    await hub.connect();
    onTeardown(hub.api.runEvents('r1', {}));
    const earlier = hub.api.datasets();
    await tick();
    s.token = false;
    await expect(hub.api.system()).rejects.toThrow();
    await tick();
    expect([hub.offline, hub.refused]).toEqual([true, TOKEN_WALL]);
    stream.resolve();
    list.resolve();
    expect(await earlier).toEqual([]);
    await tick();
    expect([hub.offline, hub.refused]).toEqual([true, TOKEN_WALL]);
  });

  it('round 1 #3: a proxy that answers 403 past an open health is said as a refusal, not as Connected', async () => {
    mockServer((url, init) =>
      url.endsWith('/api/health') ? null
      : init?.method === 'HEAD' && hub.mode !== 'live' ? new Response(null, { status: 200 })
      : jsonRes({ error: { code: 'forbidden', message: 'proxy session expired', hint: null } }, 403),
    );
    await hub.connect();
    const said = shell();
    await expect(hub.api.datasets()).rejects.toThrow('proxy session expired');
    await tick();
    expect(said()).toEqual(['Not connected', `${REFUSES_ACCESS} Retrying…`]);
  });

  it('round 1 #6: a refused export starts the check too', async () => {
    const s = mockServer();
    await hub.connect();
    const connected = s.heads;
    s.token = false;
    await expect(hub.api.f16File('m1')).rejects.toThrow();
    await tick();
    expect([s.heads - connected, hub.refused]).toEqual([1, TOKEN_WALL]);
  });

  it('stays connected when one request is refused but the server still lets Studio in', async () => {
    const s = mockServer((url, init) =>
      url.endsWith('/api/health') || init?.method === 'HEAD' ? null : jsonRes({ error: { code: 'forbidden_origin', message: 'not from this origin', hint: null } }, 403),
    );
    await hub.connect();
    const connected = s.heads;
    await expect(hub.api.datasets()).rejects.toThrow('not from this origin');
    await tick();
    expect([hub.offline, hub.refused, s.heads - connected]).toEqual([false, null, 1]);
  });

  it('round 1 #4: a server back after a stop is Connected on its first health, however slow its token check', async () => {
    const s = mockServer((_url, init) => (s.up && init?.method === 'HEAD' && hub.mode === 'live' ? new Promise<Response>(() => {}) : null));
    await hub.connect();
    s.up = false;
    await expect(hub.api.datasets()).rejects.toThrow();
    await tick();
    expect(hub.offline).toBe(true);
    s.up = true;
    await tick(PROBE_DELAYS[0]!);
    expect([hub.offline, hub.refused]).toEqual([false, null]);
  });

  it('round 1 #5: a request held through an outage that answers from the recovered server brings Studio back at once', async () => {
    const list = deferred<void>();
    const s = mockServer((url) => (url.endsWith('/api/datasets') ? list.promise.then(() => jsonRes({ datasets: [] })) : null));
    await hub.connect();
    const older = hub.api.datasets();
    await tick(1);
    s.up = false;
    await expect(hub.api.system()).rejects.toThrow();
    await tick();
    expect(hub.offline).toBe(true);
    s.up = true;
    list.resolve();
    expect(await older).toEqual([]);
    expect(hub.offline).toBe(false);
  });

  it('surfaces a 401 or 403 on an SSE stream as hub.refused without false health-outage probing', async () => {
    const s = mockServer();
    await hub.connect();
    const healthAfterConnect = s.healths;
    s.streamStatus = s.headStatus = 401;
    const close = hub.api.runEvents('r1', {});
    onTeardown(close);
    await tick();
    expect([hub.offline, hub.refused, s.healths - healthAfterConnect]).toEqual([true, TOKEN_WALL, 0]);
    close();
    s.headStatus = 200;
    await tick(PROBE_DELAYS[0]!);
    expect([hub.offline, hub.refused]).toEqual([false, null]);
    s.streamStatus = s.headStatus = 403;
    const close2 = hub.api.runEvents('r2', {});
    onTeardown(close2);
    await tick();
    expect([hub.offline, hub.refused, s.healths - healthAfterConnect]).toEqual([true, REFUSES_ACCESS, 0]);
    close2();
  });

  it('rechecks access immediately when recovering from a server outage while refused', async () => {
    const s = mockServer();
    await hub.connect();
    s.token = false;
    await expect(hub.api.datasets()).rejects.toThrow();
    await tick();
    expect([hub.offline, hub.refused]).toEqual([true, TOKEN_WALL]);
    await tick(PROBE_DELAYS[0]! + PROBE_DELAYS[1]!);
    expect(hub.refused).toBe(TOKEN_WALL);
    s.up = false;
    await expect(hub.api.datasets()).rejects.toThrow();
    await tick();
    expect([hub.offline, hub.refused]).toEqual([true, null]);
    s.up = s.token = true;
    const headsBeforeRecovery = s.heads;
    await tick(PROBE_DELAYS[0]!);
    await tick();
    expect([hub.offline, hub.refused]).toEqual([false, null]);
    expect(s.heads).toBeGreaterThan(headsBeforeRecovery);
  });

  it('catches a server that restarted with --token during an outage as soon as health recovers (#382)', async () => {
    const s = mockServer();
    await hub.connect();
    expect([hub.offline, hub.refused]).toEqual([false, null]);
    s.up = false;
    await expect(hub.api.datasets()).rejects.toThrow();
    await tick();
    expect([hub.offline, hub.refused]).toEqual([true, null]);
    s.up = true;
    s.token = false;
    await tick(PROBE_DELAYS[0]!);
    await tick();
    expect([hub.offline, hub.refused]).toEqual([true, TOKEN_WALL]);
    s.token = true;
    await tick(PROBE_DELAYS[0]!);
    expect([hub.offline, hub.refused]).toEqual([false, null]);
  });

  it('immediately wakes open SSE streams out of long backoff when outage or 401 refusal recovers', async () => {
    const s = mockServer();
    await hub.connect();
    s.token = false;
    const reconnect = vi.fn();
    const close = hub.api.runEvents('r1', { reconnect });
    onTeardown(close);
    await tick();
    expect(hub.refused).toBe(TOKEN_WALL);
    await tick(PROBE_DELAYS[0]!);
    expect(hub.refused).toBe(TOKEN_WALL);
    const beforeAuthBack = s.streamCalls;
    s.token = true;
    await tick(PROBE_DELAYS[1]!);
    await tick();
    expect([hub.offline, hub.refused]).toEqual([false, null]);
    expect(s.streamCalls).toBeGreaterThan(beforeAuthBack);
    expect(reconnect).toHaveBeenCalledTimes(1);
    close();

    s.up = false;
    const reconnect2 = vi.fn();
    const close2 = hub.api.runEvents('r2', { reconnect: reconnect2 });
    onTeardown(close2);
    await tick();
    expect(hub.offline).toBe(true);
    await tick(1000);
    const beforeReachBack = s.streamCalls;
    s.up = true;
    await tick(1000);
    await tick();
    expect(hub.offline).toBe(false);
    expect(s.streamCalls).toBeGreaterThan(beforeReachBack);
    expect(reconnect2).toHaveBeenCalledTimes(1);
    close2();
  });
});
