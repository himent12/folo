import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { AppendLog } from './appendLog';
import { ApiError, attachmentName, f16FileName, HttpApi, LABEL_EVENTS, onnxFileName, openEventStream, RUN_EVENTS, sseParser, STREAM_SILENCE_MS, type Api } from './client';
import { fromModelEval, reduceConfusion } from './evaluation';
import { asOf, etaText } from './freshness';
import { mapHistory, MAX_RUNS } from './metricsCache';
import { MockApi } from './mock';
import { etaSettled, progressText, runProgress, stepsPerEpoch, trainingSeconds } from './progress';
import { applyQueueMove, hasFeature, ordinal, withQueueMove } from './queue';
import { jsonRes, onTeardown, stubFetchCalls, teardownApi, tick } from './testHelpers.testing';
import type { LabelEventMap, LabelImagesAdded, LabelJob, Run, RunEventMap, Step, UploadImageMeta } from './types';
import { chunkFiles, chunkFilesWithMeta, matchChunkMeta, mergeAdded, resolveUploadMeta, sliceChunkMeta, UPLOAD_CHUNK_META_BYTES, UPLOAD_MAX_BOXES_PER_IMAGE, UploadIncomplete } from './upload';

afterEach(teardownApi);

describe('HttpApi endpoints, validation, ArchHydrator & upload chunking', () => {
  it('sends predict/queue/weights/cloud payloads, validates list/page shapes, hydrates arch, and chunks uploads', async () => {
    let calls = stubFetchCalls(() => jsonRes({ model_id: 'm', image: { width: 1, height: 1 }, boxes: [], timing: {}, device: 'cpu' }));
    const api = new HttpApi('');
    await api.predict({ kind: 'dataset', dataset_id: 'ds', image_id: 'img_1' }, { model_id: 'm', conf: 0.01, iou: 1, max_det: 1000 });
    expect([calls[0]!.url, JSON.parse(String(calls[0]!.init.body))]).toEqual(['/api/predict', { model_id: 'm', dataset_id: 'ds', image_id: 'img_1', conf: 0.01, iou: 1, max_det: 1000 }]);
    await api.predict({ kind: 'file', file: new Blob(['x'], { type: 'image/png' }) }, { model_id: 'm', conf: 0.01, iou: 1, max_det: 1000 });
    const fd = calls[1]!.init.body as FormData;
    expect([fd.get('model_id'), fd.get('conf'), fd.get('iou'), fd.get('max_det')]).toEqual(['m', '0.01', '1', '1000']);

    const answer = (body: string) => vi.stubGlobal('fetch', async () => new Response(body, { status: 200, headers: { 'content-type': 'application/json' } }));
    for (const body of ['{}', '{"runs":null}', '[]', '']) { answer(body); await expect(api.runs()).rejects.toMatchObject({ code: 'bad_response' }); }
    for (const [read, bad, ok] of [
      [() => api.cloudOffers('cx_1'), '{"offers":null}', '{"offers":[],"fetched":"t"}'],
      [() => api.datasetImages('ds_1', {}), '{"total":12}', '{"total":1,"images":[{"id":"i"}]}'],
      [() => api.benchImages('b_1'), '{"images":{}}', '{"total":1,"images":[{"id":"i"}]}'],
      [() => api.benchEntryImages('b_1', 'e_1'), '{"total":null,"images":[]}', '{"total":0,"images":[]}'],
      [() => api.labelImages('lj_1'), '{"images":[],"total":"1"}', '{"total":1,"images":[{"id":"i"}]}'],
    ] as [() => Promise<unknown>, string, string][]) { answer(bad); await expect(read()).rejects.toMatchObject({ code: 'bad_response' }); answer(ok); await expect(read()).resolves.toBeTruthy(); }

    calls = stubFetchCalls(() => jsonRes({ id: 'run_1', queue_position: 1 }));
    expect([(await new HttpApi('').moveRun('run_1', { action: 'start' })).queue_position, calls[0]!.url, calls[0]!.init.method]).toEqual([1, '/api/runs/run_1/queue', 'POST']);
    stubFetchCalls(() => jsonRes({ error: { code: 'run_not_queued', message: 'run is running', hint: null } }, 409));
    await expect(new HttpApi('').moveRun('run_1', { action: 'up' })).rejects.toMatchObject({ status: 409, code: 'run_not_queued' });

    calls = stubFetchCalls(() => new Response(new Uint8Array(4), { status: 200, headers: { 'content-disposition': 'attachment; filename="m-f16.onnx"' } }));
    const onnx = await new HttpApi('http://h').onnxFile('m_1', { decode: true, dynamic: false, half: true });
    expect([calls[0]!.url, onnx.name, onnx.size, f16FileName('fasteners n/best'), onnxFileName('s', true, true), attachmentName('attachment; filename="a.onnx"'), attachmentName(null)])
      .toEqual(['http://h/api/models/m_1/weights?format=onnx&decode=true&half=true', 'm-f16.onnx', 4, 'fasteners_n_best-f16.folo', 's-decoded-f16.onnx', 'a.onnx', null]);

    calls = stubFetchCalls((url) => (url.endsWith('/connections/cc_1') ? new Response(null, { status: 204 }) : url.includes('/offers') ? jsonRes({ offers: [], fetched: 't' }) : jsonRes({ providers: [], connections: [], instances: [] })));
    await api.cloudProviders(); await api.cloudOffers('cc 1', undefined, true); await api.connectCloud({ provider: 'runpod', values: { api_key: 'k' } }); await api.disconnectCloud('cc_1');
    expect(calls.map((c) => `${c.init.method ?? 'GET'} ${c.url}`)).toEqual(['GET /api/cloud/providers', 'GET /api/cloud/connections/cc%201/offers?refresh=true', 'POST /api/cloud/connections', 'DELETE /api/cloud/connections/cc_1']);

    const baseModel = { id: 'm_1', name: 'demo', arch: 'folo-n', run_id: 'r_1' };
    stubFetchCalls((url) => (url === '/api/models' ? jsonRes({ models: [baseModel] }) : url === '/api/models/m_1' ? jsonRes({ error: { code: 'http_503', message: 'busy' } }, 503) : url === '/api/runs/r_1/cli' ? jsonRes({ argv: ['folo', 'train', '--model', 'folo2-n'] }) : (() => { throw new Error(url); })()));
    expect((await new HttpApi('').models())[0]!.arch).toBe('folo2-n');
    let attempt = 0;
    stubFetchCalls((url) => (url === '/api/models' ? jsonRes({ models: [baseModel] }) : url === '/api/models/m_1' ? (++attempt === 1 ? jsonRes({ error: { code: 'http_503', message: 'busy' } }, 503) : Response.json(baseModel, { headers: { 'x-folo-arch': 'folo2-n' } })) : url === '/api/runs/r_1/cli' ? jsonRes({ argv: ['folo', 'train', '--model', 'folo-n'] }) : (() => { throw new Error(url); })()));
    const hyd = new HttpApi(''); expect([(await hyd.models())[0]!.arch, (await hyd.models())[0]!.arch]).toEqual(['folo-n', 'folo2-n']);

    const MiB = 2 ** 20, sized = (...mib: number[]) => mib.map((m, i) => ({ name: `f${i}`, size: m * MiB }));
    expect([chunkFiles(sized(20, 20, 20, 5, 30), 48 * MiB, 50).map((p) => p.map((f) => f.name)), chunkFiles(sized(1, 70, 1), 48 * MiB, 50).map((p) => p.map((f) => f.name))]).toEqual([[['f0', 'f1'], ['f2', 'f3'], ['f4']], [['f0'], ['f1'], ['f2']]]);
    const job = (n: number) => ({ id: 'j', counts: { images: n } }) as LabelJob;
    expect(mergeAdded([{ added: [{ id: '1' }], skipped: [{ file: 'x.txt', reason: 'bad' }], job: job(1) } as LabelImagesAdded, { added: [{ id: '2' }], skipped: [], job: job(2) } as unknown as LabelImagesAdded]))
      .toEqual({ added: [{ id: '1' }, { id: '2' }], skipped: [{ file: 'x.txt', reason: 'bad' }], job: job(2) });
    const files = Array.from({ length: 60 }, (_, i) => new File(['x'], `${i}.jpg`, { type: 'image/jpeg' }));
    let n = 0; const prog: string[] = [];
    vi.stubGlobal('fetch', async (_url: string, init: RequestInit) => (++n === 2 ? jsonRes({ error: { code: 'payload_too_large', message: 'too large' } }, 413) : jsonRes({ added: (init.body as FormData).getAll('image').map((f, i) => ({ id: `${i}`, file: (f as File).name })), skipped: [], job: { id: 'lb_1', counts: { images: 50 } } }, 201)));
    const err = await new HttpApi('').addLabelImages('lb_1', files, (p) => prog.push(`${p.sent}/${p.total}`)).catch((x: unknown) => x);
    expect([err instanceof UploadIncomplete, (err as UploadIncomplete).added.added.length, (err as UploadIncomplete).unsent, prog]).toEqual([true, 50, 10, ['50/60']]);
    vi.stubGlobal('fetch', async () => jsonRes({ error: { code: 'payload_too_large', message: 'first' } }, 413));
    const firstErr = await new HttpApi('').addLabelImages('lb_1', files.slice(0, 2)).catch((x: unknown) => x);
    expect([firstErr instanceof ApiError, firstErr instanceof UploadIncomplete]).toEqual([true, false]);
  });

  it('forwards reviewed filter, matches per-chunk upload meta without unmatched entries, and calls previewLabelDataset', async () => {
    const api = new HttpApi('');

    // labelImages forwards `reviewed` query param and previewLabelDataset posts to /dataset/preview.
    const calls = stubFetchCalls((url) =>
      url.includes('/dataset/preview')
        ? jsonRes({
          strategy: 'temporal_blocks', reviewed_only: true, total_images: 10, eligible_images: 8,
          train_images: 5, val_images: 2, test_images: 1, excluded_unreviewed: 2, excluded_unlabeled: 0,
          excluded_guard_gap: 0, excluded_near_duplicates: 0, train_clips: ['a.mp4'], val_clips: ['b.mp4'], test_clips: ['c.mp4'], warnings: [],
        })
        : jsonRes({ total: 0, images: [] }),
    );
    await api.labelImages('lb_1', { status: 'labeled', reviewed: false, limit: 25 });
    const preview = await api.previewLabelDataset('lb_1', { reviewed_only: true, split_strategy: 'temporal_blocks', guard_gap_s: 15, dedup_dhash_distance: 6, dedup_local_luma: true });
    expect(calls[0]!.url).toBe('/api/label/jobs/lb_1/images?status=labeled&reviewed=false&limit=25');
    expect(calls[1]!.url).toBe('/api/label/jobs/lb_1/dataset/preview');
    expect(JSON.parse(String(calls[1]!.init.body))).toEqual({ reviewed_only: true, split_strategy: 'temporal_blocks', guard_gap_s: 15, dedup_dhash_distance: 6, dedup_local_luma: true });
    expect(preview.test_images).toBe(1);

    // Multi-chunk addLabelImages(..., meta): named verbatim matching sends only each chunk's matched entries.
    const files = Array.from({ length: 55 }, (_, i) => new File(['x'], `frame_${i}.jpg`, { type: 'image/jpeg' }));
    const namedMeta: UploadImageMeta[] = files.map((f, i) => ({ file: f.name, provenance: { clip: 'g.mp4', frame_index: i }, boxes: [] }));
    const metaPayloads: UploadImageMeta[][] = [];
    vi.stubGlobal('fetch', async (_url: string, init: RequestInit) => {
      const fd = init.body as FormData;
      const raw = fd.get('meta');
      if (typeof raw === 'string') metaPayloads.push(JSON.parse(raw) as UploadImageMeta[]);
      return jsonRes({ added: fd.getAll('image').map((f, i) => ({ id: `${i}`, file: (f as File).name })), skipped: [], job: { id: 'lb_1', counts: { images: 55 } } }, 201);
    });
    await api.addLabelImages('lb_1', files, undefined, namedMeta);
    expect(metaPayloads.map((m) => m.length)).toEqual([50, 5]);
    expect(metaPayloads[0]![0]!.file).toBe('frame_0.jpg');
    expect(metaPayloads[0]![49]!.file).toBe('frame_49.jpg');
    expect(metaPayloads[1]![0]!.file).toBe('frame_50.jpg');
    expect(metaPayloads[1]![4]!.file).toBe('frame_54.jpg');

    // Positional slicing (entries omit `file`) resolves across the full list and slices per chunk.
    const posMeta: UploadImageMeta[] = Array.from({ length: 55 }, (_, i) => ({ provenance: { clip: 'p.mp4', frame_index: i } }));
    const posResolved = resolveUploadMeta(files, posMeta);
    expect(sliceChunkMeta(files.slice(50), 50, posResolved)?.map((m) => m.provenance?.frame_index)).toEqual([50, 51, 52, 53, 54]);
    expect(() => resolveUploadMeta(files.slice(0, 3), posMeta.slice(0, 2))).toThrow(/meta has 2 entries for 3 uploaded images/);
    expect(() => resolveUploadMeta(files.slice(0, 2), [{ file: 'frame_0.jpg' }, { provenance: { clip: 'p.mp4' } }])).toThrow(/either all specify `file` or all omit `file`/);

    // Cross-chunk exact priority: `nested/exact.jpg` in chunk 0 must NOT steal `{ file: 'exact.jpg' }` from chunk 1!
    const crossChunkFiles = [
      new File(['x'], 'nested/exact.jpg', { type: 'image/jpeg' }),
      ...Array.from({ length: 49 }, (_, i) => new File(['x'], `pad_${i}.jpg`, { type: 'image/jpeg' })),
      new File(['x'], 'exact.jpg', { type: 'image/jpeg' }),
      new File(['x'], 'clips/unique_a.jpg', { type: 'image/jpeg' }),
    ];
    const crossPayloads: (UploadImageMeta[] | null)[] = [];
    vi.stubGlobal('fetch', async (_url: string, init: RequestInit) => {
      const fd = init.body as FormData;
      const raw = fd.get('meta');
      crossPayloads.push(typeof raw === 'string' ? JSON.parse(raw) as UploadImageMeta[] : null);
      return jsonRes({ added: fd.getAll('image').map((f, i) => ({ id: `${i}`, file: (f as File).name })), skipped: [], job: { id: 'lb_1', counts: { images: 52 } } }, 201);
    });
    await api.addLabelImages('lb_1', crossChunkFiles, undefined, [
      { file: 'exact.jpg', provenance: { clip: 'top.mp4' } },
      { file: 'unique_a.jpg', provenance: { clip: 'a.mp4' } },
    ]);
    // Chunk 0 has zero matched entries -> omits `meta`; chunk 1 rewrites basename match `file` to actual upload name!
    expect(crossPayloads[0]).toBeNull();
    expect(crossPayloads[1]?.map((m) => [m.file, m.provenance?.clip])).toEqual([
      ['exact.jpg', 'top.mp4'],
      ['clips/unique_a.jpg', 'a.mp4'],
    ]);

    // Rust basename direction: upload path `clips/unique_a.jpg` matches meta `unique_a.jpg`, NOT the reverse.
    expect(() => resolveUploadMeta([{ name: 'unique_a.jpg' }], [{ file: 'clips/unique_a.jpg' }])).toThrow(/was not in the uploaded images/);
    expect(() => resolveUploadMeta([{ name: 'd1/dup.jpg' }, { name: 'd2/dup.jpg' }], [{ file: 'dup.jpg' }])).toThrow(/matches multiple uploaded images/);
    expect(() => resolveUploadMeta([{ name: 'dup.jpg' }, { name: 'dup.jpg' }], [{ file: 'dup.jpg' }])).toThrow(/share file name/);
    // Exact verbatim match MUST win over an earlier nested file sharing the same basename.
    expect(matchChunkMeta([{ name: 'nested/exact.jpg' }, { name: 'exact.jpg' }], [{ file: 'exact.jpg', provenance: { clip: 'top.mp4' } }])
      .map((m) => m?.provenance?.clip ?? null)).toEqual([null, 'top.mp4']);

    // Dense metadata on tiny images splits chunks strictly under the UTF-8 meta byte cap and total box cap.
    const enc = new TextEncoder();
    const denseFiles = Array.from({ length: 4 }, (_, i) => new File(['x'], `d_${i}.jpg`, { type: 'image/jpeg' }));
    const denseBoxes = Array.from({ length: 800 }, (_, b) => ({ class: 0, x1: b, y1: 0, x2: b + 1, y2: 1 }));
    const denseMeta: UploadImageMeta[] = denseFiles.map((f) => ({
      file: f.name,
      boxes: denseBoxes,
      provenance: { clip: '日本語クリップ.mp4' },
    }));
    const denseResolved = resolveUploadMeta(denseFiles, denseMeta);
    const byMetaBytes = chunkFilesWithMeta(denseFiles, denseResolved, { maxMetaBytes: 75_000, maxMetaBoxes: 50_000 });
    expect(byMetaBytes.length).toBeGreaterThan(1);
    let offset = 0;
    for (const ch of byMetaBytes) {
      const serialized = JSON.stringify(sliceChunkMeta(ch, offset, denseResolved));
      expect(enc.encode(serialized).byteLength).toBeLessThanOrEqual(75_000);
      offset += ch.length;
    }
    const byMetaBoxes = chunkFilesWithMeta(denseFiles, denseResolved, { maxMetaBytes: UPLOAD_CHUNK_META_BYTES, maxMetaBoxes: 1_200 });
    expect(byMetaBoxes.map((c) => c.length)).toEqual([1, 1, 1, 1]);

    // End-to-end addLabelImages splits a server-valid batch (<= 1,000 boxes/image, < 50,000 total) on the 4 MiB UTF-8 `meta` byte cap.
    const validDenseBoxes = Array.from({ length: 900 }, () => ({
      class: 0, x1: 100.123456789123, y1: 200.123456789123, x2: 300.123456789123, y2: 400.123456789123,
    }));
    const bigMetaFiles = Array.from({ length: 48 }, (_, i) => new File(['x'], `dense_${i}.jpg`, { type: 'image/jpeg' }));
    const bigMeta: UploadImageMeta[] = bigMetaFiles.map((f) => ({ file: f.name, boxes: validDenseBoxes }));
    const sentMetaSizes: number[] = [];
    vi.stubGlobal('fetch', async (_url: string, init: RequestInit) => {
      const fd = init.body as FormData;
      const raw = fd.get('meta');
      if (typeof raw === 'string') sentMetaSizes.push(enc.encode(raw).byteLength);
      return jsonRes({ added: fd.getAll('image').map((f, i) => ({ id: `${i}`, file: (f as File).name })), skipped: [], job: { id: 'lb_1', counts: { images: 48 } } }, 201);
    });
    await api.addLabelImages('lb_1', bigMetaFiles, undefined, bigMeta);
    expect(sentMetaSizes.length).toBeGreaterThan(1);
    expect(sentMetaSizes.reduce((a, b) => a + b, 0)).toBeGreaterThan(UPLOAD_CHUNK_META_BYTES);
    for (const sz of sentMetaSizes) expect(sz).toBeLessThanOrEqual(UPLOAD_CHUNK_META_BYTES);

    // Preflight rejects un-sendable single entries (> 1,000 boxes or > 4 MiB meta) BEFORE chunk 0 is ever sent!
    let fetchCalls = 0;
    vi.stubGlobal('fetch', async () => { fetchCalls++; return jsonRes({}, 201); });
    const tooManyBoxes = Array.from({ length: UPLOAD_MAX_BOXES_PER_IMAGE + 1 }, () => ({ class: 0, x1: 0, y1: 0, x2: 2, y2: 2 }));
    await expect(api.addLabelImages('lb_1', [
      new File(['x'], 'ok_first.jpg', { type: 'image/jpeg' }),
      new File(['x'], 'bad_second.jpg', { type: 'image/jpeg' }),
    ], undefined, [
      { file: 'ok_first.jpg', boxes: [] },
      { file: 'bad_second.jpg', boxes: tooManyBoxes },
    ])).rejects.toThrow(/at most 1000 boxes/);
    expect(fetchCalls).toBe(0);

    await expect(api.addLabelImages('lb_1', [
      new File(['x'], 'ok_first.jpg', { type: 'image/jpeg' }),
      new File(['x'], 'huge_meta.jpg', { type: 'image/jpeg' }),
    ], undefined, [
      { file: 'ok_first.jpg', boxes: [] },
      { file: 'huge_meta.jpg', boxes: [], provenance: { clip: 'c.mp4', detail: 'x'.repeat(UPLOAD_CHUNK_META_BYTES) } },
    ])).rejects.toThrow(/exceeds the 4194304-byte limit/);
    expect(fetchCalls).toBe(0);
  });
});

describe('SSE parser & openEventStream', () => {
  class Conn {
    static all: Conn[] = [];
    aborted = false; #resolve!: (r: Response) => void; #reject!: (e: unknown) => void; #body: ReadableStreamDefaultController<Uint8Array> | null = null;
    readonly answer = new Promise<Response>((res, rej) => ((this.#resolve = res), (this.#reject = rej)));
    constructor(readonly url: string, readonly init: RequestInit) {
      Conn.all.push(this);
      init.signal?.addEventListener('abort', () => { this.aborted = true; const e = new DOMException('aborted', 'AbortError'); this.#reject(e); try { this.#body?.error(e); } catch {} });
    }
    open(status = 200, type = 'text/event-stream') { this.#resolve(new Response(new ReadableStream<Uint8Array>({ start: (c) => void (this.#body = c) }), { status, headers: { 'content-type': type } })); }
    fail() { this.#reject(new TypeError('Failed to fetch')); }
    bytes(text: string) { try { this.#body?.enqueue(new TextEncoder().encode(text)); } catch {} }
    send(name: string, data: unknown) { this.bytes(`event: ${name}\ndata: ${typeof data === 'string' ? data : JSON.stringify(data)}\n\n`); }
    end() { this.#body?.close(); }
  }
  const settle = async () => { for (let i = 0; i < 4; i++) await new Promise((r) => setImmediate(r)); };
  const openStream = <M>(...args: Parameters<typeof openEventStream<M>>) => { const c = openEventStream<M>(...args); onTeardown(c); return c; };
  beforeEach(() => { Conn.all = []; vi.stubGlobal('fetch', (url: string, init: RequestInit) => new Conn(url, init).answer); vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'Date'] }); });

  it('parses split chunks/CRLF, delivers typed events, reconnects with backoff, drops silent streams, and wakes on recovery', async () => {
    const got: string[] = [], feed = sseParser((name, data) => got.push(`${name}=${data}`));
    feed(': keep-alive\n\nevent: st'); feed('atus\r\ndata: {"a":1}\r\n\r\ndata: x\ndata: y\n\n');
    expect(got).toEqual(['status={"a":1}', 'message=x\ny']);

    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {}), seen: string[] = [];
    const closeL = openStream<LabelEventMap>('/api/label/jobs/j/events', LABEL_EVENTS, { job: (j) => seen.push(`job ${j.id}`), log: (l) => seen.push(`log ${l.message}`) });
    Conn.all[0]!.open(); await settle();
    Conn.all[0]!.send('job', { id: 'lb_1' }); Conn.all[0]!.send('log', '{'); Conn.all[0]!.send('log', { t: '', level: 'info', message: 'ok' }); Conn.all[0]!.send('unknown', {});
    await settle(); expect([seen, warn.mock.calls.length]).toEqual([['job lb_1', 'log ok'], 1]); closeL(); expect(Conn.all[0]!.aborted).toBe(true);

    const states: string[] = [], reconnect = vi.fn(), base = Conn.all.length;
    const closeR = openStream<RunEventMap>('/e', RUN_EVENTS, { connection: (s) => states.push(s), reconnect }, { delay: (a) => 100 * (a + 1) });
    Conn.all[base]!.open(404, 'application/json'); await settle(); await tick(100);
    Conn.all[base + 1]!.fail(); await settle(); await tick(200);
    Conn.all[base + 2]!.open(); await settle(); expect([states, reconnect.mock.calls.length]).toEqual([['reconnecting', 'reconnecting', 'open'], 1]);
    await tick(STREAM_SILENCE_MS - 1_000); Conn.all[base + 2]!.bytes(': keep-alive\n\n'); await settle();
    await tick(STREAM_SILENCE_MS - 1_000); expect(Conn.all[base + 2]!.aborted).toBe(false);
    await tick(1_000); await settle(); expect(Conn.all[base + 2]!.aborted).toBe(true); closeR();

    const bh = Conn.all.length, closeH = openStream<RunEventMap>('/hung', RUN_EVENTS, {}, { delay: () => 15_000 });
    await tick(STREAM_SILENCE_MS); await settle(); expect(Conn.all[bh]!.aborted).toBe(true); closeH();

    const listeners = new Map<string, Set<() => void>>(), addL = (k: string, fn: () => void) => { (listeners.get(k) ?? listeners.set(k, new Set()).get(k)!).add(fn); }, delL = (k: string, fn: () => void) => listeners.get(k)?.delete(fn);
    let visibility: DocumentVisibilityState = 'hidden';
    vi.stubGlobal('window', { addEventListener: (ev: string, fn: () => void) => addL(`w:${ev}`, fn), removeEventListener: (ev: string, fn: () => void) => delL(`w:${ev}`, fn) });
    vi.stubGlobal('document', { get visibilityState() { return visibility; }, addEventListener: (ev: string, fn: () => void) => addL(`d:${ev}`, fn), removeEventListener: (ev: string, fn: () => void) => delL(`d:${ev}`, fn) });
    const subs = new Set<() => void>(), ok = vi.fn(), failed = vi.fn(), rec2 = vi.fn(), b2 = Conn.all.length;
    const closeW = openStream<RunEventMap>('/r', RUN_EVENTS, { reconnect: rec2 }, { delay: () => 15_000 }, STREAM_SILENCE_MS, { reach: { ok, failed }, onRecover: (fn) => (subs.add(fn), () => void subs.delete(fn)) });
    Conn.all[b2]!.open(503, 'text/plain'); await settle(); expect(failed).toHaveBeenCalledTimes(1);
    for (const fn of subs) fn(); await settle(); Conn.all[b2 + 1]!.open(); await settle(); expect([rec2.mock.calls.length, ok.mock.calls.length]).toEqual([1, 1]);
    Conn.all[b2 + 1]!.end(); await settle(); for (const fn of listeners.get('w:online') ?? []) fn(); await settle(); expect(Conn.all.length).toBe(b2 + 3);
    Conn.all[b2 + 2]!.open(); await settle(); vi.setSystemTime(Date.now() + STREAM_SILENCE_MS + 1_000); visibility = 'visible';
    for (const fn of listeners.get('d:visibilitychange') ?? []) fn(); await settle(); expect(Conn.all[b2 + 2]!.aborted).toBe(true);
    closeW(); expect([subs.size, listeners.get('w:online')?.size ?? 0, listeners.get('d:visibilitychange')?.size ?? 0]).toEqual([0, 0, 0]);
  });
});

describe('AppendLog, evaluation, freshness, progress, queue & mapHistory', () => {
  it('validates AppendLog, PR envelopes, confusion reduction, freshness, progress, queue moves, and mapHistory LRU', async () => {
    const log = new AppendLog<number>(); let r = log.read(null);
    log.push(1, 2, 3); r = log.read(r.cursor); expect(r).toMatchObject({ reset: false, added: [1, 2, 3] });
    const ref = log.items; log.replace([...ref, 4]); expect([log.items === ref, log.read(r.cursor).added]).toEqual([true, [4]]);
    log.trimFront(2); expect(log.items).toEqual([3, 4]);
    const log3 = new AppendLog<number>(); for (let i = 0; i < 14; i++) log3.push(i);
    expect(log3.trimTo(10, 5)).toBe(0); log3.push(14); expect([log3.trimTo(10, 5), log3.length]).toEqual([5, 10]);

    vi.useFakeTimers(); vi.setSystemTime(Date.parse('2026-11-08T14:30:00Z'));
    const e = await new MockApi('normal', 0).modelEval('m_shapes_n'), ev = fromModelEval(e), sparse = fromModelEval({ ...e, pr: [e.pr[0]!, e.pr[2]!], per_class: [e.per_class[0]!, e.per_class[2]!] });
    expect([e.pr.length, e.pr[0]!.recall.length, e.confusion.length, ev.mean.length, sparse.curves[1], sparse.mean[0]!.y, reduceConfusion([[50, 30, 20, 5], [1, 40, 0, 2], [2, 0, 60, 3], [4, 6, 7, 0]], [0])]).toEqual([
      3, 101, 4, 101, [], (e.pr[0]!.precision[0]! + e.pr[2]!.precision[0]!) / 2, [[50, 50, 5], [3, 100, 5], [4, 13, 0]],
    ]);

    const NOW = Date.parse('2026-11-09T12:00:00Z'), q = ['a', 'b', 'c', 'd'];
    expect([
      asOf(NOW - 10_000, NOW), etaText(420, NOW - 120_000, NOW), etaText(null, NOW, NOW),
      runProgress({ step: 6, epoch: 1, epochs: 3, steps_per_epoch: 12, status: 'running' }),
      stepsPerEpoch({ steps_per_epoch: 0 }, [1, 2, 3, 4].map((s) => ({ step: s, epoch: s <= 3 ? 1 : 2 }) as Step)),
      progressText({ step: 4548, epoch: 38, epochs: 100, steps_per_epoch: 120, status: 'running' }),
      etaSettled({ status: 'running', epochs: 5, steps_per_epoch: 12, epoch: 1, step: 12 }),
      trainingSeconds({ started: '2026-11-10T18:00:00Z', finished: '2026-11-11T08:30:00Z', paused_s: 14 * 3600 }),
      applyQueueMove(q, 'c', { action: 'top' }), applyQueueMove(q, 'b', { action: 'bottom' }), applyQueueMove(q, 'd', { position: 2 }), applyQueueMove(q, 'x', { action: 'top' }),
      withQueueMove([{ id: 'b', queue_position: 2 } as Run, { id: 'a', queue_position: 1 } as Run], 'b', { action: 'start' }).map((x) => [x.id, x.queue_position]),
      [1, 2, 3, 11, 21].map(ordinal), hasFeature({ features: ['queue_control'] } as never, 'queue_control'), hasFeature(undefined, 'weights_onnx'),
    ]).toEqual([
      'seconds ago', '~7m left, as of 2m ago', '—', 6 / 36, 3, '37%', true, 30 * 60,
      ['c', 'a', 'b', 'd'], ['a', 'c', 'd', 'b'], ['a', 'd', 'b', 'c'], null, [['b', 1], ['a', 2]], ['1st', '2nd', '3rd', '11th', '21st'], true, false,
    ]);

    const runMetrics = vi.fn(async () => ({ steps: [], epochs: [{ val: { map50_95: 0.5 } }] })), mApi = { runMetrics } as unknown as Api;
    const run = (i: number) => ({ id: `run_${i}`, status: 'completed', epoch: 3 }) as unknown as Run;
    await mapHistory(mApi, run(0)); for (let i = 1; i < MAX_RUNS; i++) void mapHistory(mApi, run(i));
    await mapHistory(mApi, run(0)); await mapHistory(mApi, run(MAX_RUNS));
    runMetrics.mockClear(); await mapHistory(mApi, run(0)); expect(runMetrics).not.toHaveBeenCalled();
    await mapHistory(mApi, run(1)); expect(runMetrics).toHaveBeenCalledTimes(1);
    runMetrics.mockRejectedValueOnce(new Error('offline'));
    await expect(mapHistory(mApi, run(9999))).rejects.toThrow('offline');
    await expect(mapHistory(mApi, run(9999))).resolves.toEqual([0.5]);
  });
});
