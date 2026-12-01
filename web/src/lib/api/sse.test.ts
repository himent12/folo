import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { LABEL_EVENTS, openEventStream, RUN_EVENTS, sseParser, STREAM_SILENCE_MS } from './sse';
import { onTeardown, teardownApi, tick } from './testHelpers.testing';
import type { LabelEventMap, RunEventMap } from './types';

class Conn {
  static all: Conn[] = [];
  aborted = false;
  #resolve!: (r: Response) => void;
  #reject!: (e: unknown) => void;
  #body: ReadableStreamDefaultController<Uint8Array> | null = null;
  readonly answer = new Promise<Response>((resolve, reject) => ((this.#resolve = resolve), (this.#reject = reject)));
  constructor(readonly url: string, readonly init: RequestInit) {
    Conn.all.push(this);
    init.signal?.addEventListener('abort', () => {
      this.aborted = true;
      const e = new DOMException('aborted', 'AbortError');
      this.#reject(e);
      try { this.#body?.error(e); } catch {}
    });
  }
  open(status = 200, type = 'text/event-stream') {
    const body = new ReadableStream<Uint8Array>({ start: (c) => void (this.#body = c) });
    this.#resolve(new Response(body, { status, headers: { 'content-type': type } }));
  }
  fail() { this.#reject(new TypeError('Failed to fetch')); }
  bytes(text: string) { try { this.#body?.enqueue(new TextEncoder().encode(text)); } catch {} }
  send(name: string, data: unknown) { this.bytes(`event: ${name}\ndata: ${typeof data === 'string' ? data : JSON.stringify(data)}\n\n`); }
  end() { this.#body?.close(); }
}

const settle = async () => { for (let i = 0; i < 5; i++) await new Promise((r) => setImmediate(r)); };
const openStream = <M>(...args: Parameters<typeof openEventStream<M>>) => {
  const close = openEventStream<M>(...args);
  onTeardown(close);
  return close;
};

beforeEach(() => {
  Conn.all = [];
  vi.stubGlobal('fetch', (url: string, init: RequestInit) => new Conn(url, init).answer);
  vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'Date'] });
});
afterEach(teardownApi);

describe('sseParser', () => {
  it('joins events split across chunks, any line ending, and skips comments', () => {
    const got: string[] = [];
    const feed = sseParser((name, data) => got.push(`${name}=${data}`));
    feed(': keep-alive\n\nevent: st');
    feed('atus\r\ndata: {"a":1}\r');
    feed('\n\r\ndata: x\ndata: y\n\n');
    feed('event: log\nid: 3\nretry: 10\ndata:no-space\n');
    expect(got).toEqual(['status={"a":1}', 'message=x\ny']);
    feed('\n');
    expect(got.at(-1)).toBe('log=no-space');
  });
});

describe('openEventStream', () => {
  it("delivers a run stream's queue and cloud events (servers with queue_control and cloud send them), and closes", async () => {
    const [queue, status, cloud] = [vi.fn(), vi.fn(), vi.fn()];
    const close = openStream<RunEventMap>('/api/runs/r/events', RUN_EVENTS, { queue, status, cloud });
    const c = Conn.all[0]!;
    expect(new Headers(c.init.headers).get('accept')).toBe('text/event-stream');
    c.open();
    await settle();
    c.send('queue', { position: 2, waiting: 3 } satisfies RunEventMap['queue']);
    c.bytes(': keep-alive\n\n');
    c.send('status', { status: 'queued', error: null });
    const state = { connection_id: 'cc_1', provider: 'runpod', phase: 'syncing', progress: { done_bytes: 1, total_bytes: 4 } };
    c.send('cloud', state);
    await settle();
    expect(queue).toHaveBeenCalledWith({ position: 2, waiting: 3 });
    expect(status).toHaveBeenCalledOnce();
    expect(cloud).toHaveBeenCalledWith(state);
    close();
    expect(c.aborted).toBe(true);
  });

  it("delivers a labeling job's events by name and ignores names it was not given", async () => {
    const got: string[] = [];
    openStream<LabelEventMap>('/api/label/jobs/j/events', LABEL_EVENTS, {
      job: (j) => got.push(`job ${j.id}`),
      image: (i) => got.push(`image ${i.id} ${i.status}`),
      removed: (r) => got.push(`removed ${r.id}`),
      reload: () => got.push('reload'),
      log: (l) => got.push(`log ${l.message}`),
    });
    const c = Conn.all[0]!;
    expect(c.url).toBe('/api/label/jobs/j/events');
    c.open();
    await settle();
    c.send('job', { id: 'lb_1' });
    c.send('image', { id: '7', status: 'labeling' });
    c.send('removed', { id: '7' });
    c.send('reload', {});
    c.send('log', { t: '', level: 'info', message: 'call 1' });
    c.send('later', { id: 'x' });
    await settle();
    expect(got).toEqual(['job lb_1', 'image 7 labeling', 'removed 7', 'reload', 'log call 1']);
  });

  it('skips a payload that is not JSON and keeps listening', async () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    const log = vi.fn();
    openStream<LabelEventMap>('/e', LABEL_EVENTS, { log });
    Conn.all[0]!.open();
    await settle();
    Conn.all[0]!.send('log', '{');
    Conn.all[0]!.send('log', { message: 'ok' });
    await settle();
    expect(warn).toHaveBeenCalledOnce();
    expect(log).toHaveBeenCalledWith({ message: 'ok' });
  });

  it('reopens a stream refused, failed or ended, with backoff, and asks for a resync once it is back', async () => {
    const states: string[] = [];
    const reconnect = vi.fn();
    const close = openStream<RunEventMap>('/e', RUN_EVENTS, { connection: (s) => states.push(s), reconnect }, { delay: (a) => 100 * (a + 1) });
    Conn.all[0]!.open(404, 'application/json');
    await settle();
    expect(states).toEqual(['reconnecting']);
    await tick(99);
    expect(Conn.all).toHaveLength(1);
    await tick(1);
    expect(Conn.all).toHaveLength(2);
    Conn.all[1]!.fail();
    await settle();
    await tick(199);
    expect(Conn.all).toHaveLength(2);
    await tick(1);
    Conn.all[2]!.open(200, 'text/html');
    await settle();
    await tick(300);
    Conn.all[3]!.open();
    await settle();
    expect(states).toEqual(['reconnecting', 'reconnecting', 'reconnecting', 'open']);
    expect(reconnect).toHaveBeenCalledOnce();
    Conn.all[3]!.end();
    await settle();
    await tick(100);
    expect(Conn.all).toHaveLength(5);
    Conn.all[4]!.open(500, 'application/json');
    await settle();
    close();
    await tick(1000);
    expect(Conn.all).toHaveLength(5);
  });

  it('drops a stream that passes no byte for three keep-alives, reopens it and asks for a resync', async () => {
    const states: string[] = [];
    const [reconnect, status] = [vi.fn(), vi.fn()];
    openStream<RunEventMap>('/e', RUN_EVENTS, { connection: (s) => states.push(s), reconnect, status }, { delay: () => 1000 });
    const c = Conn.all[0]!;
    c.open();
    await settle();
    c.send('status', { status: 'running', error: null });
    await settle();
    for (let i = 0; i < 8; i++) { await tick(15_000); c.bytes(': keep-alive\n\n'); await settle(); }
    expect([c.aborted, states]).toEqual([false, ['open']]);
    await tick(STREAM_SILENCE_MS - 1);
    expect(c.aborted).toBe(false);
    await tick(1);
    expect([c.aborted, states]).toEqual([true, ['open', 'reconnecting']]);
    await tick(1000);
    expect(Conn.all).toHaveLength(2);
    Conn.all[1]!.open();
    await settle();
    expect(states).toEqual(['open', 'reconnecting', 'open']);
    expect(reconnect).toHaveBeenCalledOnce();
    c.send('status', { status: 'failed', error: 'late' });
    await settle();
    expect(status).toHaveBeenCalledOnce();
  });

  it('gives up on a request that never answers after the same silence', async () => {
    const states: string[] = [];
    openStream<RunEventMap>('/e', RUN_EVENTS, { connection: (s) => states.push(s) }, { delay: () => 1000 });
    await tick(STREAM_SILENCE_MS);
    await settle();
    expect([Conn.all[0]!.aborted, states]).toEqual([true, ['reconnecting']]);
    await tick(1000);
    expect(Conn.all).toHaveLength(2);
  });

  it('reconnects immediately on window online and tab visibility return without waiting out long backoff', async () => {
    const listeners = new Map<string, Set<() => void>>();
    const add = (k: string, fn: () => void) => { if (!listeners.has(k)) listeners.set(k, new Set()); listeners.get(k)!.add(fn); };
    const del = (k: string, fn: () => void) => listeners.get(k)?.delete(fn);
    let visibility: DocumentVisibilityState = 'hidden';
    vi.stubGlobal('window', { addEventListener: (ev: string, fn: () => void) => add(`w:${ev}`, fn), removeEventListener: (ev: string, fn: () => void) => del(`w:${ev}`, fn) });
    vi.stubGlobal('document', { get visibilityState() { return visibility; }, addEventListener: (ev: string, fn: () => void) => add(`d:${ev}`, fn), removeEventListener: (ev: string, fn: () => void) => del(`d:${ev}`, fn) });
    const reconnect = vi.fn();
    const close = openStream<RunEventMap>('/e', RUN_EVENTS, { reconnect }, { delay: () => 15_000 });
    Conn.all[0]!.fail();
    await settle();
    expect(Conn.all).toHaveLength(1);
    for (const fn of listeners.get('w:online') ?? []) fn();
    await settle();
    expect(Conn.all).toHaveLength(2);
    Conn.all[1]!.fail();
    await settle();
    visibility = 'visible';
    for (const fn of listeners.get('d:visibilitychange') ?? []) fn();
    await settle();
    expect(Conn.all).toHaveLength(3);
    Conn.all[2]!.open();
    await settle();
    expect(reconnect).toHaveBeenCalledOnce();
    vi.setSystemTime(Date.now() + STREAM_SILENCE_MS + 5_000);
    for (const fn of listeners.get('d:visibilitychange') ?? []) fn();
    await settle();
    expect([Conn.all[2]!.aborted, Conn.all.length]).toEqual([true, 4]);
    Conn.all[3]!.open();
    await settle();
    expect(reconnect).toHaveBeenCalledTimes(2);
    close();
    expect([listeners.get('w:online')?.size ?? 0, listeners.get('d:visibilitychange')?.size ?? 0]).toEqual([0, 0]);
  });

  it('does not flag reachability failed on non-outage HTTP errors (404, 501), while 500/503 still do', async () => {
    const [ok, failed] = [vi.fn(), vi.fn()];
    openStream<RunEventMap>('/e', RUN_EVENTS, {}, { delay: () => 100 }, STREAM_SILENCE_MS, { reach: { ok, failed } });
    Conn.all[0]!.open(404, 'application/json');
    await settle();
    expect([ok.mock.calls.length, failed.mock.calls.length]).toEqual([1, 0]);
    await tick(100);
    Conn.all[1]!.open(501, 'application/json');
    await settle();
    expect([ok.mock.calls.length, failed.mock.calls.length]).toEqual([2, 0]);
    await tick(100);
    Conn.all[2]!.open(500, 'text/plain');
    await settle();
    expect(failed).toHaveBeenCalledTimes(1);
    await tick(100);
    Conn.all[3]!.open(503, 'text/plain');
    await settle();
    expect(failed).toHaveBeenCalledTimes(2);
  });

  it('wakes immediately from long backoff via watch.onRecover and unsubscribes on close', async () => {
    const subs = new Set<() => void>();
    const reconnect = vi.fn();
    const close = openStream<RunEventMap>('/e', RUN_EVENTS, { reconnect }, { delay: () => 15_000 }, STREAM_SILENCE_MS, {
      onRecover: (fn) => (subs.add(fn), () => void subs.delete(fn)),
    });
    expect(subs.size).toBe(1);
    Conn.all[0]!.fail();
    await settle();
    expect(Conn.all).toHaveLength(1);
    for (const fn of subs) fn();
    await settle();
    expect(Conn.all).toHaveLength(2);
    Conn.all[1]!.open();
    await settle();
    expect(reconnect).toHaveBeenCalledOnce();
    close();
    expect(subs.size).toBe(0);
  });
});
