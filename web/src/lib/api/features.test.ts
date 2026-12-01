// @vitest-environment happy-dom
// `hub.features` and `hub.serverMock` across outages and server address changes (#324, #341, #382, #389).
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { prefs } from '$lib/prefs';
import { hub } from './index';
import { PROBE_DELAYS } from './reach';
import { deferred, healthy, jsonRes, saveHub, teardownApi, tick } from './testHelpers.testing';

const MOCK = ['queue_control'];
const REAL = ['queue_control', 'agent_labeling'];

function servers() {
  const all = new Map<string, { up: boolean; features: readonly string[]; next: (() => Response | Promise<Response>)[]; healths: number }>();
  const at = (base: string) => {
    if (!all.has(base)) all.set(base, { up: true, features: REAL, next: [], healths: 0 });
    return all.get(base)!;
  };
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

describe('hub.features over an outage', () => {
  beforeEach(() => { saveHub(); vi.useFakeTimers(); });
  afterEach(teardownApi);

  async function outage() {
    await expect(hub.api.datasets()).rejects.toThrow();
    await tick();
    expect(hub.offline).toBe(true);
  }

  it('finding 1: restarted with labeling, its first health after the outage a 502: unknown, then asked again until known', async () => {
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
  });

  it('serverMock (review of #389, round 2): a mock server restarted at the address as a real one can resume', async () => {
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
  });

  it('finding 1, the other way: restarted without labeling, its health held: unknown until it answers, then lacking', async () => {
    const s = servers().at('');
    await hub.connect();
    expect([hub.features, hub.lacks('agent_labeling')]).toEqual([REAL, false]);
    s.up = false;
    await outage();
    expect(hub.features).toBeNull();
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

  it('finding 2: a late answer from the address before changes nothing about the one in use', async () => {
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
  });

  it("round 3, finding 1: a probe's late answer after the hub's ask has set the features changes nothing", async () => {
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
  });

  it("round 3, finding 2: back when the probe's headers come in, its body still held (as on main)", async () => {
    const s = servers().at('');
    await hub.connect();
    s.up = false;
    await outage();
    s.up = true;
    let end!: () => void;
    const body = new ReadableStream<Uint8Array>({ start: (c) => void (end = () => (c.enqueue(new TextEncoder().encode('{}')), c.close())) });
    s.next.push(() => new Response(body, { status: 200, headers: { 'content-type': 'application/json' } }));
    await tick(PROBE_DELAYS[0]!);
    expect([hub.offline, hub.features]).toEqual([false, REAL]);
    end();
    await tick();
    expect([hub.offline, hub.features]).toEqual([false, REAL]);
  });
});

describe('hub.serverMock (issue #382: Resume on folo serve --mock)', () => {
  beforeEach(() => { saveHub(); vi.useFakeTimers(); });
  afterEach(teardownApi);

  it("is the connect's health answer's `mock`, and unknown while a connect has not answered", async () => {
    let mock = true;
    vi.stubGlobal('fetch', async (url: string, init?: RequestInit) => {
      if (url.endsWith('/api/health')) return healthy({ mock, features: MOCK });
      return init?.method === 'HEAD' ? new Response(null, { status: 200 }) : jsonRes({ datasets: [] });
    });
    await hub.connect();
    expect(hub.serverMock).toBe(true);
    mock = false;
    const again = hub.connect();
    expect(hub.serverMock).toBeNull();
    await again;
    expect(hub.serverMock).toBe(false);
  });
});
