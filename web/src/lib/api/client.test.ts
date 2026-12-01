import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { AppendLog } from './appendLog';
import {
  ApiError, attachmentName, f16FileName, HttpApi, LABEL_EVENTS, onnxFileName, openEventStream, RUN_EVENTS,
  sseParser, STREAM_SILENCE_MS, type Api,
} from './client';
import { fromModelEval, reduceConfusion } from './evaluation';
import { asOf, etaText } from './freshness';
import { mapHistory, MAX_RUNS } from './metricsCache';
import { MockApi } from './mock';
import { etaSettled, progressText, runProgress, stepsPerEpoch, trainingSeconds } from './progress';
import { applyQueueMove, hasFeature, ordinal, withQueueMove } from './queue';
import { jsonRes, onTeardown, stubFetchCalls, teardownApi, tick } from './testHelpers.testing';
import type { LabelEventMap, LabelImagesAdded, LabelJob, Run, RunEventMap, Step } from './types';
import { chunkFiles, mergeAdded, UploadIncomplete } from './upload';

afterEach(teardownApi);

describe('HttpApi.predict', () => {
  const stub = () => stubFetchCalls(() => jsonRes({ model_id: 'm', image: { width: 1, height: 1 }, boxes: [], timing: {}, device: 'cpu' }));

  it('sends conf, iou and max_det for dataset images (JSON)', async () => {
    const calls = stub();
    await new HttpApi('').predict({ kind: 'dataset', dataset_id: 'ds', image_id: 'img_1' }, { model_id: 'm', conf: 0.01, iou: 1, max_det: 1000 });
    expect([calls[0]!.url, JSON.parse(String(calls[0]!.init.body))]).toEqual(['/api/predict', { model_id: 'm', dataset_id: 'ds', image_id: 'img_1', conf: 0.01, iou: 1, max_det: 1000 }]);
  });

  it('sends conf, iou and max_det for uploads (multipart)', async () => {
    const calls = stub();
    await new HttpApi('').predict({ kind: 'file', file: new Blob(['x'], { type: 'image/png' }) }, { model_id: 'm', conf: 0.01, iou: 1, max_det: 1000 });
    const fd = calls[0]!.init.body as FormData;
    expect([fd.get('model_id'), fd.get('conf'), fd.get('iou'), fd.get('max_det')]).toEqual(['m', '0.01', '1', '1000']);
  });
});

describe('HttpApi: response shape validation', () => {
  const answer = (body: string) => vi.stubGlobal('fetch', async () => new Response(body, { status: 200, headers: { 'content-type': 'application/json' } }));

  it('rejects malformed list answers and accepts valid lists', async () => {
    const api = new HttpApi('');
    for (const body of ['{}', '{"runs":null}', '{"runs":{"a":1}}', '{"runs":"run_1"}', '', '[]']) {
      answer(body);
      await expect(api.runs()).rejects.toMatchObject({ code: 'bad_response', request: 'GET /api/runs' });
    }
    answer('{"benchmarks":[{"id":"b1"}]}');
    expect(await api.benches()).toEqual([{ id: 'b1' }]);
    answer('{"jobs":[]}');
    expect(await api.labelJobs()).toEqual([]);
  });

  it('rejects malformed page/offer shapes and passes valid ones whole', async () => {
    const api = new HttpApi('');
    const cases: [() => Promise<unknown>, string[], [string, unknown]][] = [
      [() => api.cloudOffers('cx_1'), ['{"offers":null,"fetched":"t"}', '{"fetched":"t"}', '[]', ''], ['{"offers":[],"fetched":"t"}', { offers: [], fetched: 't' }]],
      [() => api.datasetImages('ds_1', {}), ['{"total":12}', '{"total":12,"images":null}', '{"images":[]}', '{"total":"12","images":[]}', ''], ['{"total":3,"images":[{"id":"i"}]}', { total: 3, images: [{ id: 'i' }] }]],
      [() => api.benchImages('b_1'), ['{"total":12}', '{"images":{}}', ''], ['{"total":1,"images":[{"id":"i"}]}', { total: 1, images: [{ id: 'i' }] }]],
      [() => api.benchEntryImages('b_1', 'e_1'), ['{"total":12}', '{"images":[],"total":null}', ''], ['{"total":0,"images":[]}', { total: 0, images: [] }]],
      [() => api.labelImages('lj_1'), ['{"images":[{"id":"i"}]}', '{"images":[],"total":"1000"}', '{"total":3}', '{"total":3,"images":{}}', ''], ['{"total":1001,"images":[{"id":"i"}]}', { total: 1001, images: [{ id: 'i' }] }]],
    ];
    for (const [read, bad, [okBody, okVal]] of cases) {
      for (const body of bad) {
        answer(body);
        await expect(read()).rejects.toMatchObject({ code: 'bad_response' });
      }
      answer(okBody);
      expect(await read()).toEqual(okVal);
    }
  });
});

describe('HttpApi: queue, ONNX, and cloud endpoints', () => {
  it('moves runs via POST /queue and surfaces 409 run_not_queued', async () => {
    const calls = stubFetchCalls(() => jsonRes({ id: 'run_1', queue_position: 1 }));
    const r = await new HttpApi('').moveRun('run_1', { action: 'start' });
    expect([r.queue_position, calls[0]!.url, calls[0]!.init.method, JSON.parse(String(calls[0]!.init.body))]).toEqual([1, '/api/runs/run_1/queue', 'POST', { action: 'start' }]);

    stubFetchCalls(() => jsonRes({ error: { code: 'run_not_queued', message: 'run is running', hint: null } }, 409));
    await expect(new HttpApi('').moveRun('run_1', { action: 'up' })).rejects.toMatchObject({ status: 409, code: 'run_not_queued' });
  });

  it('downloads ONNX and f16 weights with query switches and server file names', async () => {
    let calls = stubFetchCalls(() => new Response(new Uint8Array(4), { status: 200, headers: { 'content-disposition': 'attachment; filename="fasteners-n-best-f16.onnx"' } }));
    const onnx = await new HttpApi('http://h').onnxFile('m_1', { decode: true, dynamic: false, half: true });
    expect([calls[0]!.url, onnx.name, onnx.size]).toEqual(['http://h/api/models/m_1/weights?format=onnx&decode=true&half=true', 'fasteners-n-best-f16.onnx', 4]);

    calls = stubFetchCalls(() => new Response(new Uint8Array(6), { status: 200, headers: { 'content-disposition': 'attachment; filename="fasteners-n-best-f16.folo"' } }));
    const f16 = await new HttpApi('http://h').f16File('m_1');
    expect([calls[0]!.url, f16.name, f16.size]).toEqual(['http://h/api/models/m_1/weights?format=f16', 'fasteners-n-best-f16.folo', 6]);

    expect(f16FileName('fasteners n/best')).toBe('fasteners_n_best-f16.folo');
    expect(onnxFileName('fasteners n/best', false)).toBe('fasteners_n_best.onnx');
    expect(onnxFileName('shapes-s-best', true)).toBe('shapes-s-best-f16.onnx');
    expect(onnxFileName('shapes-s-best', false, true)).toBe('shapes-s-best-decoded.onnx');
    expect(onnxFileName('shapes-s-best', true, true)).toBe('shapes-s-best-decoded-f16.onnx');
    expect([attachmentName('attachment; filename="a.onnx"'), attachmentName(null)]).toEqual(['a.onnx', null]);
  });

  it('handles cloud list unwrapping, refresh flag, connection lifecycle, and 422 credential errors', async () => {
    let calls = stubFetchCalls((url) =>
      url.endsWith('/providers') ? jsonRes({ providers: [{ id: 'runpod' }] }) : url.includes('/offers') ? jsonRes({ offers: [], fetched: 't' }) : jsonRes({ connections: [], instances: [] }),
    );
    const api = new HttpApi('');
    expect([await api.cloudProviders(), await api.cloudConnections(), await api.cloudInstances()]).toEqual([[{ id: 'runpod' }], [], []]);
    await api.cloudOffers('cc 1');
    await api.cloudOffers('cc 1', undefined, true);
    expect(calls.map((c) => c.url)).toEqual(['/api/cloud/providers', '/api/cloud/connections', '/api/cloud/instances', '/api/cloud/connections/cc%201/offers', '/api/cloud/connections/cc%201/offers?refresh=true']);

    calls = stubFetchCalls((url) => (url.endsWith('/connections/cc_1') ? new Response(null, { status: 204 }) : jsonRes({ id: 'x' })));
    await api.connectCloud({ provider: 'runpod', name: '', values: { api_key: 'rpa_x' } });
    await api.checkCloudConnection('cc_1');
    await api.disconnectCloud('cc_1');
    await api.terminateCloudInstance('ci_1');
    expect(calls.map((c) => `${c.init.method} ${c.url}`)).toEqual(['POST /api/cloud/connections', 'POST /api/cloud/connections/cc_1/check', 'DELETE /api/cloud/connections/cc_1', 'DELETE /api/cloud/instances/ci_1']);
    expect(JSON.parse(String(calls[0]!.init.body))).toEqual({ provider: 'runpod', name: '', values: { api_key: 'rpa_x' } });

    stubFetchCalls(() => jsonRes({ error: { code: 'cloud_auth_failed', message: 'RunPod rejected the API key', hint: null } }, 422));
    await expect(api.connectCloud({ provider: 'runpod', values: { api_key: 'bad' } })).rejects.toMatchObject({ status: 422, code: 'cloud_auth_failed', message: 'RunPod rejected the API key' });
  });
});

describe('ArchHydrator model fallback', () => {
  const baseModel = { id: 'm_1', name: 'demo', arch: 'folo-n', run_id: 'r_1' };

  it('probes /api/runs/{run_id}/cli and hydrates folo2-n when /api/models/{id} returns 503', async () => {
    const calls = stubFetchCalls((url) => {
      if (url === '/api/models') return jsonRes({ models: [baseModel] });
      if (url === '/api/models/m_1') return jsonRes({ error: { code: 'http_503', message: 'busy' } }, 503);
      if (url === '/api/runs/r_1/cli') return jsonRes({ argv: ['folo', 'train', '--model', 'folo2-n'] });
      throw new Error(`unexpected url: ${url}`);
    });
    const list = await new HttpApi('').models();
    expect(list[0]!.arch).toBe('folo2-n');
    expect(calls.map((c) => c.url)).toEqual(['/api/models', '/api/models/m_1', '/api/runs/r_1/cli']);
  });

  it('does not permanently mark a model hydrated when /api/models/{id} failed with 503', async () => {
    let modelAttempt = 0;
    const calls = stubFetchCalls((url) => {
      if (url === '/api/models') return jsonRes({ models: [baseModel] });
      if (url === '/api/models/m_1') {
        if (++modelAttempt === 1) return jsonRes({ error: { code: 'http_503', message: 'busy' } }, 503);
        return Response.json(baseModel, { status: 200, headers: { 'x-folo-arch': 'folo2-n' } });
      }
      if (url === '/api/runs/r_1/cli') return jsonRes({ argv: ['folo', 'train', '--model', 'folo-n'] });
      throw new Error(`unexpected url: ${url}`);
    });
    const api = new HttpApi('');
    expect((await api.models())[0]!.arch).toBe('folo-n');
    expect((await api.models())[0]!.arch).toBe('folo2-n');
    expect(calls.map((c) => c.url)).toEqual(['/api/models', '/api/models/m_1', '/api/runs/r_1/cli', '/api/models', '/api/models/m_1']);
  });
});

describe('upload chunking & HttpApi.addLabelImages', () => {
  const MiB = 2 ** 20;
  const sized = (...mib: number[]) => mib.map((m, i) => ({ name: `f${i}`, size: m * MiB }));

  it('chunks files by bytes, by count, and preserves oversized single files', () => {
    expect(chunkFiles(sized(20, 20, 20, 5, 30), 48 * MiB, 50).map((p) => p.map((f) => f.name))).toEqual([['f0', 'f1'], ['f2', 'f3'], ['f4']]);
    expect(chunkFiles(Array.from({ length: 120 }, (_, i) => ({ name: `f${i}`, size: 1000 }))).map((p) => p.length)).toEqual([50, 50, 20]);
    expect(chunkFiles(sized(1, 70, 1), 48 * MiB, 50).map((p) => p.map((f) => f.name))).toEqual([['f0'], ['f1'], ['f2']]);
    expect(chunkFiles([])).toEqual([]);
  });

  it('merges added/skipped lists and takes the final job snapshot', () => {
    const job = (n: number) => ({ id: 'j', counts: { images: n } }) as LabelJob;
    const a = { added: [{ id: '1' }], skipped: [{ file: 'x.txt', reason: 'not an image' }], job: job(1) } as LabelImagesAdded;
    const b = { added: [{ id: '2' }, { id: '3' }], skipped: [], job: job(3) } as unknown as LabelImagesAdded;
    expect(mergeAdded([a, b])).toEqual({ added: [{ id: '1' }, { id: '2' }, { id: '3' }], skipped: [{ file: 'x.txt', reason: 'not an image' }], job: job(3) });
    expect(mergeAdded([])).toBeNull();
  });

  it('posts multipart chunks with progress, preserves partial progress on later failure, and rethrows first failure directly', async () => {
    const files = Array.from({ length: 60 }, (_, i) => new File(['x'], `${i}.jpg`, { type: 'image/jpeg' }));
    const bodies: FormData[] = [];
    vi.stubGlobal('fetch', async (url: string, init: RequestInit) => {
      expect(url).toBe('/api/label/jobs/lb_1/images');
      const fd = init.body as FormData;
      bodies.push(fd);
      return jsonRes({ added: fd.getAll('image').map((f, i) => ({ id: `${bodies.length}-${i}`, file: (f as File).name })), skipped: [], job: { id: 'lb_1', counts: { images: bodies.length } } }, 201);
    });
    const progress: number[] = [];
    const r = await new HttpApi('').addLabelImages('lb_1', files, (p) => progress.push(p.sent));
    expect([bodies.map((b) => b.getAll('image').length), progress, r.added.length, r.job.counts.images]).toEqual([[50, 10], [50, 60], 60, 2]);

    let n = 0;
    vi.stubGlobal('fetch', async (_url: string, init: RequestInit) => {
      if (++n === 2) return jsonRes({ error: { code: 'payload_too_large', message: 'the request is too large' } }, 413);
      return jsonRes({ added: (init.body as FormData).getAll('image').map((f, i) => ({ id: `${i}`, file: (f as File).name })), skipped: [{ file: 'x.txt', reason: 'not a readable image' }], job: { id: 'lb_1' } }, 201);
    });
    const e = await new HttpApi('').addLabelImages('lb_1', files).catch((x: unknown) => x);
    expect(e).toBeInstanceOf(UploadIncomplete);
    const inc = e as UploadIncomplete;
    expect([inc.added.added.length, inc.added.skipped, inc.unsent, inc.cause instanceof ApiError]).toEqual([50, [{ file: 'x.txt', reason: 'not a readable image' }], 10, true]);
    expect(inc.message).toMatch(/too large/);

    vi.stubGlobal('fetch', async () => jsonRes({ error: { code: 'label_job_not_found', message: 'no job' } }, 404));
    expect(await new HttpApi('').addLabelImages('lb_1', [new File(['x'], 'a.jpg')]).catch((x: unknown) => x)).toBeInstanceOf(ApiError);
  });
});

describe('SSE parser & openEventStream', () => {
  class Conn {
    static all: Conn[] = [];
    aborted = false;
    #resolve!: (r: Response) => void;
    #reject!: (e: unknown) => void;
    #body: ReadableStreamDefaultController<Uint8Array> | null = null;
    readonly answer = new Promise<Response>((res, rej) => ((this.#resolve = res), (this.#reject = rej)));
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

  it('sseParser joins split chunks, any line ending, and skips comments', () => {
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

  it('delivers run and label events by name, skips bad JSON, ignores unknown names, and closes', async () => {
    const [queue, status, cloud] = [vi.fn(), vi.fn(), vi.fn()];
    const closeRun = openStream<RunEventMap>('/api/runs/r/events', RUN_EVENTS, { queue, status, cloud });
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
    closeRun();
    expect(c.aborted).toBe(true);

    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    const got: string[] = [];
    openStream<LabelEventMap>('/api/label/jobs/j/events', LABEL_EVENTS, {
      job: (j) => got.push(`job ${j.id}`), image: (i) => got.push(`image ${i.id} ${i.status}`),
      removed: (r) => got.push(`removed ${r.id}`), reload: () => got.push('reload'), log: (l) => got.push(`log ${l.message}`),
    });
    const lc = Conn.all[1]!;
    expect(lc.url).toBe('/api/label/jobs/j/events');
    lc.open();
    await settle();
    lc.send('job', { id: 'lb_1' });
    lc.send('image', { id: '7', status: 'labeling' });
    lc.send('removed', { id: '7' });
    lc.send('reload', {});
    lc.send('log', '{');
    lc.send('log', { t: '', level: 'info', message: 'call 1' });
    lc.send('later', { id: 'x' });
    await settle();
    expect(warn).toHaveBeenCalledOnce();
    expect(got).toEqual(['job lb_1', 'image 7 labeling', 'removed 7', 'reload', 'log call 1']);
  });

  it('reopens refused/failed/ended streams with backoff and resyncs on reconnect', async () => {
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

  it('drops silent streams and unanswered handshakes after STREAM_SILENCE_MS', async () => {
    const states: string[] = [];
    const [reconnect, status] = [vi.fn(), vi.fn()];
    const close1 = openStream<RunEventMap>('/e', RUN_EVENTS, { connection: (s) => states.push(s), reconnect, status }, { delay: () => 1000 });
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
    close1();

    const s2: string[] = [];
    const n0 = Conn.all.length;
    openStream<RunEventMap>('/e2', RUN_EVENTS, { connection: (s) => s2.push(s) }, { delay: () => 1000 });
    await tick(STREAM_SILENCE_MS);
    await settle();
    expect([Conn.all[n0]!.aborted, s2]).toEqual([true, ['reconnecting']]);
    await tick(1000);
    expect(Conn.all).toHaveLength(n0 + 2);
  });

  it('wakes immediately on window online, tab visibility return, and watch.onRecover, and tracks reachability', async () => {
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

    const [ok, failed] = [vi.fn(), vi.fn()];
    const base = Conn.all.length;
    const closeReach = openStream<RunEventMap>('/r', RUN_EVENTS, {}, { delay: () => 100 }, STREAM_SILENCE_MS, { reach: { ok, failed } });
    Conn.all[base]!.open(404, 'application/json');
    await settle();
    expect([ok.mock.calls.length, failed.mock.calls.length]).toEqual([1, 0]);
    await tick(100);
    Conn.all[base + 1]!.open(501, 'application/json');
    await settle();
    expect([ok.mock.calls.length, failed.mock.calls.length]).toEqual([2, 0]);
    await tick(100);
    Conn.all[base + 2]!.open(500, 'text/plain');
    await settle();
    expect(failed).toHaveBeenCalledTimes(1);
    await tick(100);
    Conn.all[base + 3]!.open(503, 'text/plain');
    await settle();
    expect(failed).toHaveBeenCalledTimes(2);
    closeReach();

    const subs = new Set<() => void>();
    const rec2 = vi.fn();
    const base2 = Conn.all.length;
    const closeRec = openStream<RunEventMap>('/rec', RUN_EVENTS, { reconnect: rec2 }, { delay: () => 15_000 }, STREAM_SILENCE_MS, { onRecover: (fn) => (subs.add(fn), () => void subs.delete(fn)) });
    expect(subs.size).toBe(1);
    Conn.all[base2]!.fail();
    await settle();
    expect(Conn.all).toHaveLength(base2 + 1);
    for (const fn of subs) fn();
    await settle();
    expect(Conn.all).toHaveLength(base2 + 2);
    Conn.all[base2 + 1]!.open();
    await settle();
    expect(rec2).toHaveBeenCalledOnce();
    closeRec();
    expect(subs.size).toBe(0);
  });
});

describe('AppendLog, evaluation, freshness, progress, queue, and mapHistory helpers', () => {
  it('AppendLog tracks cursors across appends, in-place replace, full reset, trimFront, and batched trimTo', () => {
    const log = new AppendLog<number>();
    let r = log.read(null);
    expect(r).toMatchObject({ reset: true, added: [], dropped: 0 });
    log.push(1, 2);
    log.items.push(3);
    r = log.read(r.cursor);
    expect(r).toMatchObject({ reset: false, added: [1, 2, 3], dropped: 0 });
    const items = log.items;
    log.replace([...items, 4]);
    expect(log.items).toBe(items);
    r = log.read(r.cursor);
    expect(r).toMatchObject({ reset: false, added: [4] });
    log.replace([1, 2]);
    r = log.read(r.cursor);
    expect(r).toMatchObject({ reset: true, added: [1, 2] });
    expect(log.read(r.cursor).added).toEqual([]);

    const log2 = new AppendLog<number>();
    log2.push(1, 2, 3, 4);
    const c = log2.read(null).cursor;
    log2.push(5);
    log2.trimFront(2);
    expect(log2.items).toEqual([3, 4, 5]);
    expect(log2.read(c)).toMatchObject({ reset: false, added: [5], dropped: 2 });
    const behind = log2.read(null).cursor;
    log2.push(6, 7, 8, 9);
    log2.trimFront(5);
    expect(log2.read(behind)).toMatchObject({ reset: true, added: [8, 9] });
    log2.trimFront(10);
    expect([log2.items, log2.read(null).cursor.start]).toEqual([[], 9]);

    const log3 = new AppendLog<number>();
    for (let i = 0; i < 10; i++) log3.push(i);
    const c3 = log3.read(null).cursor;
    for (let i = 10; i < 14; i++) { log3.push(i); expect(log3.trimTo(10, 5)).toBe(0); }
    expect(log3.length).toBe(14);
    log3.push(14);
    expect(log3.trimTo(10, 5)).toBe(5);
    expect(log3.items).toEqual([5, 6, 7, 8, 9, 10, 11, 12, 13, 14]);
    expect(log3.read(c3)).toMatchObject({ reset: false, added: [10, 11, 12, 13, 14], dropped: 5 });
  });

  it('validates 101-point PR envelopes, confusion padding, sparse classes, and reduceConfusion totals', async () => {
    vi.useFakeTimers();
    vi.setSystemTime(Date.parse('2026-11-08T14:30:00Z'));
    const api = new MockApi('normal', 0);
    const e = await api.modelEval('m_fast_n');
    const n = (await api.model('m_fast_n')).classes.length;
    expect(e.pr).toHaveLength(n);
    for (const c of e.pr) {
      expect([c.recall.length, c.precision.length]).toEqual([101, 101]);
      for (let i = 1; i < 101; i++) expect(c.precision[i]!).toBeLessThanOrEqual(c.precision[i - 1]!);
      expect(c.ap50).toBeCloseTo(c.precision.reduce((a, b) => a + b, 0) / 101, 3);
      expect(e.per_class[c.class]!.map50).toBe(c.ap50);
    }
    expect([e.confusion.length, e.confusion[n]![n]]).toEqual([n + 1, 0]);
    const shapesEval = await api.modelEval('m_shapes_n');
    const ev = fromModelEval(shapesEval);
    expect([ev.curves.length, ev.mean.length, ev.perClass[0]!.instances]).toEqual([3, 101, ev.confusion[0]!.reduce((a, b) => a + b, 0)]);
    const sparse = fromModelEval({ ...shapesEval, pr: [shapesEval.pr[0]!, shapesEval.pr[2]!], per_class: [shapesEval.per_class[0]!, shapesEval.per_class[2]!] });
    expect([sparse.curves[0]!.map((p) => p.y), sparse.curves[1], sparse.curves[2]!.map((p) => p.y)]).toEqual([shapesEval.pr[0]!.precision, [], shapesEval.pr[2]!.precision]);
    expect(sparse.mean[0]!.y).toBeCloseTo((shapesEval.pr[0]!.precision[0]! + shapesEval.pr[2]!.precision[0]!) / 2, 9);
    const red = reduceConfusion([[50, 30, 20, 5], [1, 40, 0, 2], [2, 0, 60, 3], [4, 6, 7, 0]], [0]);
    expect(red).toEqual([[50, 50, 5], [3, 100, 5], [4, 13, 0]]);
    expect(red[0]!.reduce((a, b) => a + b, 0)).toBe(105);
  });

  it('formats freshness/ETA, computes run progress/steps/trainingSeconds, and reorders queues', () => {
    const NOW = Date.parse('2026-11-09T12:00:00Z');
    expect([asOf(NOW - 10_000, NOW), asOf(NOW - 120_000, NOW)]).toEqual(['seconds ago', '2m ago']);
    expect([etaText(420, null, NOW), etaText(420, NOW - 120_000, NOW), etaText(null, NOW - 120_000, NOW)]).toEqual(['7m left', '~7m left, as of 2m ago', '—']);

    const step = (s: number, epoch: number) => ({ step: s, epoch }) as Step;
    expect(runProgress({ step: 6, epoch: 1, epochs: 3, steps_per_epoch: 12, status: 'running' })).toBeCloseTo(6 / 36);
    expect(runProgress({ step: 5, epoch: 1, epochs: 3, steps_per_epoch: 0, status: 'running' })).toBe(0);
    expect(runProgress({ step: 30, epoch: 3, epochs: 3, steps_per_epoch: 0, status: 'running' })).toBeCloseTo(2 / 3);
    expect(runProgress({ step: 0, epoch: 3, epochs: 3, steps_per_epoch: 0, status: 'completed' })).toBe(1);
    expect(runProgress({ step: 40, epoch: 3, epochs: 3, steps_per_epoch: 12, status: 'running' })).toBe(1);
    expect(stepsPerEpoch({ steps_per_epoch: 12 }, [step(1, 1), step(2, 2)])).toBe(12);
    expect(stepsPerEpoch({ steps_per_epoch: 0 }, [1, 2, 3, 4, 5].map((n) => step(n, n <= 3 ? 1 : 2)))).toBe(3);
    expect([stepsPerEpoch({ steps_per_epoch: 0 }, [step(1, 1), step(2, 1)]), stepsPerEpoch({ steps_per_epoch: 0 })]).toEqual([0, 0]);
    const at = (s: number) => progressText({ step: s, epoch: 38, epochs: 100, steps_per_epoch: 120, status: 'running' });
    expect([at(4500), at(4548), at(4560), progressText({ step: 12000, epoch: 100, epochs: 100, steps_per_epoch: 120, status: 'completed' })]).toEqual(['37%', '37%', '38%', '100%']);
    const run = { status: 'running' as const, epochs: 5, steps_per_epoch: 12 };
    expect([
      etaSettled({ ...run, epoch: 0, step: 0 }), etaSettled({ ...run, epoch: 1, step: 11 }), etaSettled({ ...run, epoch: 1, step: 12 }),
      etaSettled({ ...run, epoch: 2, step: 13 }), etaSettled({ ...run, steps_per_epoch: 0, epoch: 1, step: 30 }),
      etaSettled({ ...run, epochs: 1, epoch: 1, step: 5 }), etaSettled({ ...run, epochs: 1, epoch: 1, step: 6 }),
    ]).toEqual([false, false, true, true, false, false, true]);
    expect(trainingSeconds({ started: '2026-11-11T10:00:00Z', finished: '2026-11-11T10:01:30Z' })).toBe(90);
    expect(trainingSeconds({ started: '2026-11-11T10:00:00Z', finished: null }, Date.parse('2026-11-11T10:00:10Z'))).toBe(10);
    expect(trainingSeconds({ started: null, finished: null })).toBeNull();
    const paused = { started: '2026-11-10T18:00:00Z', finished: '2026-11-11T08:30:00Z', paused_s: 14 * 3600 };
    expect([trainingSeconds(paused), trainingSeconds({ ...paused, finished: null }, Date.parse('2026-11-11T08:20:00Z'))]).toEqual([30 * 60, 20 * 60]);

    const q = ['a', 'b', 'c', 'd'];
    expect([
      applyQueueMove(q, 'c', { action: 'top' }), applyQueueMove(q, 'b', { action: 'bottom' }), applyQueueMove(q, 'c', { action: 'up' }),
      applyQueueMove(q, 'b', { action: 'down' }), applyQueueMove(q, 'd', { position: 2 }), applyQueueMove(q, 'd', { action: 'start' }),
      applyQueueMove(q, 'a', { action: 'up' }), applyQueueMove(q, 'd', { action: 'down' }), applyQueueMove(q, 'a', { position: 99 }), applyQueueMove(q, 'x', { action: 'top' }),
    ]).toEqual([['c', 'a', 'b', 'd'], ['a', 'c', 'd', 'b'], ['a', 'c', 'b', 'd'], ['a', 'c', 'b', 'd'], ['a', 'd', 'b', 'c'], ['d', 'a', 'b', 'c'], q, q, ['b', 'c', 'd', 'a'], null]);
    const list = [({ id: 'live', queue_position: null }) as Run, ({ id: 'b', queue_position: 2 }) as Run, ({ id: 'a', queue_position: 1 }) as Run, ({ id: 'done', queue_position: null }) as Run];
    expect([withQueueMove(list, 'b', { action: 'start' }).map((r) => [r.id, r.queue_position]), list[1]!.queue_position]).toEqual([[['live', null], ['b', 1], ['a', 2], ['done', null]], 2]);
    expect([1, 2, 3, 4, 11, 12, 13, 21, 22, 23, 101].map(ordinal)).toEqual(['1st', '2nd', '3rd', '4th', '11th', '12th', '13th', '21st', '22nd', '23rd', '101st']);
    expect([hasFeature({ features: ['queue_control'] } as never, 'queue_control'), hasFeature({} as never, 'queue_control'), hasFeature(undefined, 'weights_onnx')]).toEqual([true, false, false]);
  });

  it('mapHistory caches finished runs, replaces active entries in place, evicts LRU past MAX_RUNS, and retries failures', async () => {
    const fakeApi = () => { const runMetrics = vi.fn(async (_id: string) => ({ steps: [], epochs: [{ val: { map50_95: 0.5 } }] })); return { api: { runMetrics } as unknown as Api, runMetrics }; };
    const run = (i: number, status = 'completed', epoch = 3) => ({ id: `run_${i}`, status, epoch }) as unknown as Run;

    const { api: a1, runMetrics: m1 } = fakeApi();
    const runs = Array.from({ length: 304 }, (_, i) => run(i));
    for (let visit = 0; visit < 3; visit++) await Promise.all(runs.map((r) => mapHistory(a1, r)));
    expect(m1).toHaveBeenCalledTimes(304);

    const { api: a2, runMetrics: m2 } = fakeApi();
    await Promise.all(Array.from({ length: MAX_RUNS - 1 }, (_, i) => mapHistory(a2, run(i))));
    for (let e = 1; e <= 10; e++) { await mapHistory(a2, run(-1, 'running', e)); await mapHistory(a2, run(-1, 'running', e)); }
    await mapHistory(a2, run(-1, 'completed', 10));
    await mapHistory(a2, run(-1, 'completed', 10));
    expect(m2).toHaveBeenCalledTimes(MAX_RUNS - 1 + 11);
    m2.mockClear();
    await mapHistory(a2, run(0));
    expect(m2).not.toHaveBeenCalled();

    const { api: a3, runMetrics: m3 } = fakeApi();
    await mapHistory(a3, run(0));
    for (let i = 1; i < MAX_RUNS; i++) void mapHistory(a3, run(i));
    await mapHistory(a3, run(0));
    await mapHistory(a3, run(MAX_RUNS));
    m3.mockClear();
    await mapHistory(a3, run(0));
    expect(m3).not.toHaveBeenCalled();
    await mapHistory(a3, run(1));
    expect(m3).toHaveBeenCalledTimes(1);

    const { api: a4, runMetrics: m4 } = fakeApi();
    m4.mockRejectedValueOnce(new Error('offline'));
    await expect(mapHistory(a4, run(7))).rejects.toThrow('offline');
    await expect(mapHistory(a4, run(7))).resolves.toEqual([0.5]);
    expect(m4).toHaveBeenCalledTimes(2);
  });
});
