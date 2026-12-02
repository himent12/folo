// Consolidated vision benchmark unit tests: external validation/upload, worker parsing, frame fit, matching, plan, and scoring.
import { describe, expect, it, vi } from 'vitest';
import { ApiError } from '../api/client';
import { MockApi } from '../api/mock/index';
import { catalog } from '../api/mock/benchCatalog';
import type { BenchEntry, BenchLabelPoint, BenchPlan, BenchPrediction } from '../api/types';
import { dominantAspect } from '$lib/ui/TileGrid';
import { checkPredictions, estimateBytes, ExternalSendError, PART_BYTES, parsePredictions, partsOf, recordBytes, sendExternal, type ExternalSender, type PredictionContext } from './external';
import { isAbortError, parseExternalPredictionsFile, type ExternalParseWorker } from './externalParse';
import { createExternalWorkerHandler, dispatchExternalWorkerMessage, type ExternalWorkerRequest, type ExternalWorkerResponse } from './externalWorker';
import { containFit, edgeRoom, insetFit, placeBox } from './frame';
import { iou, matchImage } from './match';
import { clonePlan, defaultPlan, diffPlans, planError, planPasses, samePlan, setWeight, toggleCondition, toggleSeverity, weightError } from './plan';
import { axisScores, axisShares, conditionRetention, expectedCalibrationError, histogramMeanIou, labelOperatingPoint, localizationAxis, readiness, retention, robustnessAxis, scoreTotal } from './score';

const extPlan: BenchPlan = { conditions: [{ condition: 'haze', severities: [1, 3], weight: 1 }, { condition: 'jpeg', severities: [5], weight: 1 }] };
const ctx: PredictionContext = { imageIds: ['1', '2'], classes: 3, plan: extPlan, catalog: ['haze', 'jpeg', 'low_light'], names: { haze: 'Haze', jpeg: 'JPEG compression', low_light: 'Low light' } };
const box = { class: 0, score: 0.9, x1: 1, y1: 2, x2: 30, y2: 40 };
const clean = [{ image: '1', boxes: [box] }, { image: '2', boxes: [] }];
const rec = (image: string, condition: string | null, severity: number | null, n: number): BenchPrediction => ({
  image, ...(condition ? { condition, severity } : {}), boxes: Array.from({ length: n }, () => ({ ...box })),
});

class FakeWorker implements ExternalParseWorker {
  readonly posted: ExternalWorkerRequest[] = [];
  readonly responses: ExternalWorkerResponse[] = [];
  terminated = false;
  readonly listeners = { message: new Set<(ev: MessageEvent<ExternalWorkerResponse>) => void>(), error: new Set<(ev: Event) => void>(), messageerror: new Set<(ev: Event) => void>() };
  onPost?: (req: ExternalWorkerRequest, worker: FakeWorker) => void;
  postMessage(message: ExternalWorkerRequest) { this.posted.push(message); this.onPost?.(message, this); }
  terminate() { this.terminated = true; }
  addEventListener(type: 'message' | 'error' | 'messageerror', listener: (ev: never) => void) { (this.listeners[type] as Set<unknown>).add(listener); }
  removeEventListener(type: 'message' | 'error' | 'messageerror', listener: (ev: never) => void) { (this.listeners[type] as Set<unknown>).delete(listener); }
  emitMessage(data: ExternalWorkerResponse) { this.responses.push(data); for (const fn of [...this.listeners.message]) fn({ data } as MessageEvent<ExternalWorkerResponse>); }
  emitError(type: 'error' | 'messageerror' = 'error') { const ev = new Event(type, { cancelable: true }); for (const fn of [...this.listeners[type]]) fn(ev); return ev; }
}

function attachRealHandler(worker: FakeWorker, only?: ExternalWorkerRequest['type']) {
  const handler = createExternalWorkerHandler();
  worker.onPost = (req, w) => { if (!only || req.type === only) void dispatchExternalWorkerMessage({ postMessage: (res) => w.emitMessage(res) }, handler, req); };
  return worker;
}

describe('external predictions validation & multipart upload', () => {
  it('parses, validates server-parity rules, deduplicates repeats with f32/score semantics, and checks part limits', () => {
    expect([parsePredictions('{"predictions":[{"image":"1","boxes":[]}]}'), parsePredictions('[]')]).toEqual([{ records: [{ image: '1', boxes: [] }] }, { records: [] }]);
    expect([parsePredictions('{"boxes":[]}'), parsePredictions('{nope')]).toEqual([{ error: expect.stringMatching(/"predictions" array/) }, { error: expect.stringMatching(/^The file is not JSON/) }]);

    const r = checkPredictions(clean, ctx);
    expect(r.ok && r.summary).toEqual({ images: 2, conditions: [], missing: ['haze', 'jpeg'], boxes: 1, scores: true });
    const withHaze = [...clean, ...['1', '2'].flatMap((image) => [1, 3].map((severity) => ({ image, condition: 'haze', severity, boxes: [] })))];
    const h = checkPredictions(withHaze, ctx);
    expect(h.ok && [h.summary.conditions, h.summary.missing]).toEqual([['haze'], ['jpeg']]);
    expect(checkPredictions([{ image: '1', boxes: [{ class: 1, x1: 0, y1: 0, x2: 5, y2: 5 }] }, { image: '2', boxes: [] }], ctx)).toMatchObject({ ok: true, summary: { scores: false } });
    expect(checkPredictions(clean, { ...ctx, imageIds: null })).toMatchObject({ ok: true, summary: { images: 2 } });

    const err = (records: unknown[]) => { const res = checkPredictions(records, ctx); return res.ok ? null : res.error; };
    const cases: Array<[unknown[], RegExp | null]> = [
      [[], /no records/],
      [[...clean, { image: '9', boxes: [] }], /^Record 3: the benchmark has no image "9"/],
      [[{ image: '1', boxes: [{ ...box, class: 3 }] }], /^Record 1: box 1: "class" must be a class index from 0 to 2/],
      [[{ image: '1', boxes: [{ ...box, score: 2 }] }], /"score" must be between 0 and 1/],
      [[{ image: '1', boxes: [{ class: 0, x1: 'a' }] }], /must be numbers/],
      [[{ image: '1', boxes: [{ ...box, x2: 1e39 }] }], /must be numbers/],
      [[{ image: '1', boxes: [{ ...box, x1: box.x2 + 1 }] }], /^Record 1: box 1: "x2" or "y2" is less than "x1" or "y1".*not x, y, width, height/],
      [[{ image: '1', boxes: [{ ...box, y1: box.y2 + 1 }] }], /is less than/],
      [[{ image: '1', boxes: [{ ...box, x2: box.x1 }] }, clean[1]], null],
      [[{ image: '1' }], /"boxes" must be an array/],
      [[...clean, { image: '1', boxes: [] }], /^Record 3: image "1" is answered twice/],
      [[...clean, { image: '1', condition: 'rain', severity: 1, boxes: [] }], /unknown condition "rain"/],
      [[...clean, { image: '1', condition: 'low_light', severity: 1, boxes: [] }], /Low light is not in this benchmark's plan/],
      [[...clean, { image: '1', condition: 'haze', severity: 2, boxes: [] }], /Haze runs at severities 1, 3, not 2/],
      [[...clean, { image: '1', condition: 'haze', boxes: [] }], /needs a "severity"/],
      [[{ image: '1', severity: 2, boxes: [] }], /"severity" without a "condition"/],
      [[clean[0]], /Image "2" has no record without a condition/],
      [[...clean, { image: '1', condition: 'haze', severity: 1, boxes: [] }], /Haze is answered in part: image "1" at severity 3 is missing|image "2" at severity 1 is missing/],
    ];
    for (const [records, expected] of cases) expected === null ? expect(err(records)).toBeNull() : expect(err(records)).toMatch(expected);

    const dup = checkPredictions([...clean, { ...clean[0]!, boxes: [{ ...box }] }], ctx);
    expect(dup.ok && [dup.summary, dup.predictions.length]).toEqual([{ images: 2, conditions: [], missing: ['haze', 'jpeg'], boxes: 1, scores: true }, 2]);
    expect(checkPredictions([...clean, { image: '1', boxes: [{ ...box, x2: 31 }] }], ctx)).toMatchObject({ ok: false, error: expect.stringMatching(/^Record 3: image "1" is answered twice/) });
    const same = (b: Record<string, unknown>, c: PredictionContext = ctx) => checkPredictions([...clean, { image: '1', boxes: [b] }], c).ok;
    const { class: cls, score, ...corners } = box;
    expect([same({ ...corners, score, class: cls }), same({ ...box, note: 'mine' }), same({ ...box, x1: box.x1 + 1e-9 })]).toEqual([true, true, true]);
    expect(checkPredictions([{ image: '1', boxes: [{ ...box, score: 1 }] }, clean[1], { image: '1', boxes: [{ class: cls, ...corners }] }], ctx).ok).toBe(true);
    expect([same({ ...box, score: 0.5 }), same({ ...box, score: 0.5 }, { ...ctx, scored: false })]).toEqual([false, true]);
    expect(checkPredictions([{ image: '1', boxes: [{ ...box, x1: 0 }] }, clean[1], { image: '1', boxes: [{ ...box, x1: -0 }] }], ctx).ok).toBe(false);
    expect(checkPredictions([rec('1', null, null, 1001), clean[1]], ctx)).toMatchObject({ ok: false, error: expect.stringMatching(/^Record 1: 1,001 boxes/) });
    const seen = new Set<string>();
    expect(checkPredictions([clean[0]], ctx, { part: true, seen }).ok).toBe(true);
    expect(checkPredictions([clean[1], clean[0]], ctx, { part: true, seen: new Set(seen) })).toMatchObject({ ok: false, error: expect.stringMatching(/^Record 2: image "1" is answered twice/) });
    expect(checkPredictions([{ image: '1', condition: 'haze', severity: 1, boxes: [] }], ctx, { part: true, seen: new Set() }).ok).toBe(true);
  });

  it('partitions passes in plan order and uploads with retries, lost finish, abort reasons, and cleanup', async () => {
    const all = [...['2', '1'].map((i) => rec(i, 'jpeg', 5, 3)), ...['1', '2'].map((i) => rec(i, null, null, 3)), ...['1', '2'].flatMap((i) => [3, 1].map((s) => rec(i, 'haze', s, 3)))];
    const body = { name: 'big', scored: true, predictions: all, plan: extPlan };

    const parts = partsOf(all, extPlan, 10_000_000);
    expect(parts.map((p) => p.map((r) => `${r.condition ?? '-'}${r.severity ?? ''}:${r.image}`))).toEqual([['-:1', '-:2'], ['haze1:1', 'haze1:2'], ['haze3:1', 'haze3:2'], ['jpeg5:2', 'jpeg5:1']]);
    expect([parts.flat().length, new Set(parts.flat())]).toEqual([all.length, new Set(all)]);
    const big = Array.from({ length: 50 }, (_, k) => rec(String(k + 1), null, null, 40));
    const limit = 32 + recordBytes(big[0]!) * 7 + 10;
    const split = partsOf(big, extPlan, limit);
    expect(split.map((p) => p.length)).toEqual([7, 7, 7, 7, 7, 7, 7, 1]);
    for (const p of split) expect(estimateBytes(p)).toBeLessThanOrEqual(limit);
    expect([partsOf([rec('1', null, null, 1000)], extPlan, 100).map((p) => p.length), partsOf([], extPlan)]).toEqual([[1], []]);
    for (const r of all) expect(recordBytes(r)).toBeGreaterThan(JSON.stringify(r).length);
    const rp = partsOf(Array.from({ length: 300 }, (_, k) => rec(String(k), null, null, 300)), extPlan);
    expect(rp.length).toBeGreaterThan(1);
    for (const p of rp) expect(estimateBytes(p)).toBeLessThanOrEqual(PART_BYTES);

    function fake(o: { failPart?: number; dropPart?: number[]; failFinish?: boolean; dropFinish?: boolean; hangPart?: number; failStop?: boolean; failRemove?: boolean } = {}) {
      const calls: string[] = [];
      const entry = (status: BenchEntry['status']) => ({ id: 'be_x', status }) as BenchEntry;
      let n = 0, held: BenchEntry['status'] = 'running';
      const net = () => new ApiError(0, 'network', 'Cannot reach the FOLO server.');
      const api: ExternalSender = {
        start: async (b) => {
          const ext = b.contestant as { open?: boolean; predictions?: unknown[] };
          calls.push(`start open=${ext.open ?? false} records=${ext.predictions?.length}`);
          return entry(b.contestant.kind === 'external' && ext.open ? 'running' : 'done');
        },
        send: async (_, ps) => {
          calls.push(`send ${ps.length}`);
          if (++n === o.hangPart) return new Promise<BenchEntry>(() => {});
          if (n === o.failPart) throw new ApiError(400, 'invalid_body', 'Record 1: the benchmark has no image "9".');
          if (o.dropPart?.includes(n)) throw net();
          return entry('running');
        },
        finish: async () => {
          calls.push('finish');
          if (o.failFinish) throw new ApiError(400, 'invalid_body', 'Image "2" has no record without a condition.');
          if (held !== 'running') throw new ApiError(409, 'bench_entry_not_open', `big is not an open external entry (it is ${held}).`);
          held = 'done';
          if (o.dropFinish) throw net();
          return entry('done');
        },
        get: async () => (calls.push('get'), entry(held)),
        stop: async () => {
          calls.push('stop');
          if (o.failStop) throw net();
          if (held !== 'running') throw new ApiError(409, 'bench_entry_not_active', 'big has ended.');
          return entry('stopped');
        },
        remove: async () => { calls.push('remove'); if (o.failRemove) throw net(); },
      };
      return { api, calls };
    }
    const send200 = (api: ExternalSender, onProg: (p: { sent: number }) => void = () => {}, signal?: AbortSignal) => sendExternal(api, body, onProg, signal, 200);

    const small = fake();
    expect([(await sendExternal(small.api, body)).status, small.calls]).toEqual(['done', [`start open=false records=${all.length}`]]);

    const large = fake(), seenProg: number[] = [];
    expect((await send200(large.api, (p) => seenProg.push(p.sent))).status).toBe('done');
    expect([large.calls[0], large.calls.at(-1), seenProg[0], seenProg.at(-1)]).toEqual(['start open=true records=0', 'finish', 0, all.length]);
    expect(large.calls.filter((c) => c.startsWith('send')).length).toBeGreaterThanOrEqual(4);
    expect(seenProg).toEqual([...seenProg].sort((a, b) => a - b));

    const part = fake({ failPart: 2 });
    await expect(send200(part.api)).rejects.toMatchObject({ message: expect.stringMatching(/no image "9"/), left: null });
    expect([part.calls.slice(-2), part.calls.includes('finish'), part.calls.filter((c) => c.startsWith('send')).length]).toEqual([['stop', 'remove'], false, 2]);

    const fin = fake({ failFinish: true });
    await expect(send200(fin.api)).rejects.toThrow(/has no record/);
    expect(fin.calls.slice(-3)).toEqual(['finish', 'stop', 'remove']);

    const hang = fake({ hangPart: 2 }), ctl = new AbortController();
    await expect(send200(hang.api, (s) => s.sent > 0 && ctl.abort(), ctl.signal)).rejects.toMatchObject({ name: 'AbortError', left: null });
    expect(hang.calls.slice(-2)).toEqual(['stop', 'remove']);

    const e1 = (await send200(fake({ failPart: 1, failStop: true }).api).catch((e: unknown) => e)) as ExternalSendError;
    expect(e1).toBeInstanceOf(ExternalSendError);
    expect([e1.left, e1.cause]).toEqual([expect.stringMatching(/“big”.*stop and delete it/), expect.objectContaining({ code: 'invalid_body' })]);
    const e2 = (await send200(fake({ failPart: 1, failRemove: true }).api).catch((e: unknown) => e)) as ExternalSendError;
    expect(e2.left).toMatch(/“big” \(stopped\).*: delete it/);

    const lost = fake({ dropFinish: true });
    expect([(await send200(lost.api)).status, lost.calls.includes('stop'), lost.calls.includes('remove')]).toEqual(['done', false, false]);

    const once = fake({ dropPart: [2] });
    expect([(await send200(once.api)).status, once.calls.filter((c) => c.startsWith('send')).length]).toEqual(['done', partsOf(all, extPlan, 200).length + 1]);

    const twice = fake({ dropPart: [2, 3] });
    await expect(send200(twice.api)).rejects.toMatchObject({ cause: { code: 'network' }, left: null });
    expect(twice.calls.slice(-2)).toEqual(['stop', 'remove']);

    // Custom abort reasons before, during single-request, and during multipart upload.
    const reason = 'User stopped exporting';
    const pre = new AbortController(); pre.abort(reason);
    const preFake = fake();
    await expect(sendExternal(preFake.api, body, () => {}, pre.signal)).rejects.toBe(reason);
    expect(preFake.calls).toEqual([]);

    const singleCtl = new AbortController(), singleFake = fake(), realStart = singleFake.api.start;
    singleFake.api.start = async (b) => { const entry = await realStart(b); singleCtl.abort(reason); return entry; };
    await expect(sendExternal(singleFake.api, body, () => {}, singleCtl.signal)).rejects.toMatchObject({ cause: reason, message: reason, left: null });
    expect(singleFake.calls.at(-1)).toBe('remove');

    const multiCtl = new AbortController(), multiFake = fake({ hangPart: 2 });
    await expect(send200(multiFake.api, (s) => s.sent > 0 && multiCtl.abort(reason), multiCtl.signal)).rejects.toMatchObject({ cause: reason, message: reason, left: null });
    expect(multiFake.calls.slice(-2)).toEqual(['stop', 'remove']);
  });
});

describe('worker-offloaded external prediction parsing', () => {
  const validJson = JSON.stringify(clean);
  const invalidJson = JSON.stringify({ predictions: [{ image: '1', boxes: [{ class: 9, score: 0.5, x1: 0, y1: 0, x2: 10, y2: 10 }] }] });
  const parseFile = (file: File, opts: Parameters<typeof parseExternalPredictionsFile>[2] = {}) => parseExternalPredictionsFile(file, ctx, opts);
  const makeSender = (id = 'be_1') => {
    const calls: string[] = [], sentParts: number[] = [];
    const running = { id, status: 'running' } as BenchEntry, done = { id, status: 'done' } as BenchEntry;
    const sender: ExternalSender = {
      start: async () => (calls.push('start'), running), send: async (_id, ps) => (calls.push('send'), sentParts.push(ps.length), running),
      finish: async () => (calls.push('finish'), done), get: async () => done, stop: async () => (calls.push('stop'), running), remove: async () => void calls.push('remove'),
    };
    return { sender, calls, sentParts };
  };

  it('streams bounded parts from worker handler, handles dispose/abort/read/transport errors, and falls back to main thread', async () => {
    const handler = createExternalWorkerHandler();
    const okRes = await handler({ type: 'parse', id: 1, file: new File([validJson], 'ok.json'), ctx, maxPartBytes: 200 });
    expect(okRes).toEqual({ type: 'parsed', id: 1, ok: true, summary: { images: 2, conditions: [], missing: ['haze', 'jpeg'], boxes: 1, scores: true }, totalRecords: 2, partsCount: 2 });
    expect('predictions' in okRes).toBe(false);
    const [p0, p1] = [await handler({ type: 'get-part', id: 2, index: 0 }), await handler({ type: 'get-part', id: 3, index: 1 })];
    expect([p0.type === 'predictions' && p0.predictions.length, p1.type === 'predictions' && p1.predictions.length]).toEqual([1, 1]);
    const badRes = await handler({ type: 'parse', id: 4, file: new File([invalidJson], 'bad.json'), ctx });
    expect(badRes.type === 'parsed' && !badRes.ok && badRes.error).toMatch(/^Record 1: box 1/);
    const broken = new File(['{}'], 'broken.json');
    vi.spyOn(broken, 'text').mockRejectedValue(new Error('disk error'));
    expect(await handler({ type: 'parse', id: 5, file: broken, ctx })).toEqual({ type: 'error', id: 5, kind: 'read' });

    const replies: ExternalWorkerResponse[] = [];
    let first = true;
    await dispatchExternalWorkerMessage(
      { postMessage(res) { if (first) { first = false; throw new RangeError('Maximum call stack size exceeded'); } replies.push(res); } },
      handler, { type: 'parse', id: 7, file: new File([validJson], 'ok.json'), ctx },
    );
    expect(replies).toEqual([{ type: 'error', id: 7, kind: 'transport', message: 'Maximum call stack size exceeded' }]);

    // Session streaming + dispose.
    const worker = attachRealHandler(new FakeWorker());
    const res = await parseFile(new File([validJson], 'preds.json', { type: 'application/json' }), { createWorker: () => worker, maxPartBytes: 200 });
    expect(res.ok).toBe(true);
    if (res.ok) {
      expect(res.session).toMatchObject({ summary: { images: 2, conditions: [], missing: ['haze', 'jpeg'], boxes: 1, scores: true }, total: 2, partsCount: 2 });
      expect([worker.responses[0]?.type, 'predictions' in (worker.responses[0] ?? {}), worker.terminated]).toEqual(['parsed', false, false]);
      const { sender, sentParts } = makeSender();
      expect([(await sendExternal(sender, { name: 'ext', scored: true, source: res.session, plan: extPlan })).status, sentParts]).toEqual(['done', [1, 1]]);
      res.session.dispose();
      expect(worker.terminated).toBe(true);
      await expect(res.session.getPart(0)).rejects.toThrow(/closed/);
    }

    // Dispose during in-flight getPart cleans up open entry.
    const w2 = attachRealHandler(new FakeWorker(), 'parse');
    const r2 = await parseFile(new File([validJson], 'preds.json'), { createWorker: () => w2, maxPartBytes: 200 });
    expect(r2.ok).toBe(true);
    if (r2.ok) {
      const { sender, calls } = makeSender('be_unmount');
      const sending = sendExternal(sender, { name: 'ext', scored: true, source: r2.session, plan: extPlan });
      await new Promise((r) => setTimeout(r, 0));
      expect(w2.posted.some((r) => r.type === 'get-part')).toBe(true);
      r2.session.dispose();
      await expect(sending).rejects.toThrow(/closed/);
      expect([w2.terminated, calls]).toEqual([true, ['start', 'stop', 'remove']]);
    }

    // Validation failure, abort during parse, pre-aborted & custom reason.
    const badWorker = attachRealHandler(new FakeWorker());
    expect([(await parseFile(new File([invalidJson], 'bad.json'), { createWorker: () => badWorker })).ok, badWorker.terminated]).toEqual([false, true]);
    const wAbort = new FakeWorker(), ctl = new AbortController();
    const pAbort = parseFile(new File([validJson], 'huge.json'), { signal: ctl.signal, createWorker: () => wAbort });
    expect([wAbort.posted.length, wAbort.terminated]).toEqual([1, false]);
    ctl.abort();
    await expect(pAbort).rejects.toSatisfy(isAbortError);
    expect([wAbort.terminated, wAbort.listeners.message.size]).toEqual([true, 0]);
    wAbort.emitMessage({ type: 'error', id: 1, kind: 'read' });
    const createWorker = vi.fn(() => new FakeWorker());
    await expect(parseFile(new File([validJson], 'preds.json'), { signal: ctl.signal, createWorker })).rejects.toSatisfy(isAbortError);
    expect(createWorker).not.toHaveBeenCalled();
    const reasonCtl = new AbortController(); reasonCtl.abort('User stopped parsing');
    await expect(parseFile(new File([validJson], 'preds.json'), { signal: reasonCtl.signal, createWorker })).rejects.toSatisfy(isAbortError);

    // Fallbacks & read errors.
    const file = new File([validJson], 'preds.json');
    let errorEv: Event | undefined;
    const errorWorker = new FakeWorker(), transportWorker = new FakeWorker();
    errorWorker.onPost = (_req, w) => queueMicrotask(() => (errorEv = w.emitError('error')));
    transportWorker.onPost = (req, w) => queueMicrotask(() => w.emitMessage({ type: 'error', id: req.id, kind: 'transport', message: 'clone failed' }));
    for (const cw of [() => null, () => { throw new Error('CSP blocked worker'); }, () => errorWorker, () => transportWorker])
      expect((await parseFile(file, { createWorker: cw, yieldOnFallback: false })).ok).toBe(true);
    expect([errorWorker.terminated, errorEv?.defaultPrevented, transportWorker.terminated]).toEqual([true, true, true]);

    const readErrWorker = new FakeWorker();
    readErrWorker.onPost = (req, w) => queueMicrotask(() => w.emitMessage({ type: 'error', id: req.id, kind: 'read' }));
    const unread = new File([validJson], 'unreadable.json'), textSpy = vi.spyOn(unread, 'text');
    expect(await parseFile(unread, { createWorker: () => readErrWorker })).toEqual({ ok: false, error: 'The file could not be read.' });
    expect([textSpy.mock.calls.length, readErrWorker.terminated]).toEqual([0, true]);

    const abortedIo = new File(['{}'], 'aborted-io.json');
    vi.spyOn(abortedIo, 'text').mockRejectedValue(new DOMException('read aborted', 'AbortError'));
    expect(await parseFile(abortedIo, { signal: new AbortController().signal, createWorker: () => null, yieldOnFallback: false })).toEqual({ ok: false, error: 'The file could not be read.' });

    let rejectRead!: (err: unknown) => void;
    const slow = new File(['{}'], 'slow.json');
    vi.spyOn(slow, 'text').mockImplementation(() => new Promise<string>((_res, rej) => (rejectRead = rej)));
    const slowCtl = new AbortController();
    const slowP = parseFile(slow, { signal: slowCtl.signal, createWorker: () => null, yieldOnFallback: false });
    slowCtl.abort();
    await expect(slowP).rejects.toSatisfy(isAbortError);
    rejectRead(new Error('late disk failure'));
    await new Promise((r) => setTimeout(r, 0));
  });
});

describe('frame fit, matching, plan, and score definitions', () => {
  it('computes containFit, placeBox, dominantAspect, and edgeRoom', () => {
    const checkFit = (cw: number, ch: number, w: number, h: number) => {
      const f = containFit(cw, ch, w, h)!, img = placeBox(f, { x1: 0, y1: 0, x2: w, y2: h });
      expect(img.left).toBeGreaterThanOrEqual(-1e-9); expect(img.top).toBeGreaterThanOrEqual(-1e-9);
      expect(img.left + img.width).toBeLessThanOrEqual(cw + 1e-9); expect(img.top + img.height).toBeLessThanOrEqual(ch + 1e-9);
      expect(Math.max(img.width / cw, img.height / ch)).toBeCloseTo(1, 9);
      expect(img.left).toBeCloseTo(cw - img.left - img.width, 9); expect(img.top).toBeCloseTo(ch - img.top - img.height, 9);
      expect(img.width / img.height).toBeCloseTo(w / h, 9);
      const b = placeBox(f, { x1: w * 0.25, y1: h * 0.5, x2: w * 0.75, y2: h });
      expect(b.left).toBeCloseTo(img.left + img.width * 0.25, 9); expect(b.top).toBeCloseTo(img.top + img.height * 0.5, 9);
      expect(b.left + b.width).toBeCloseTo(img.left + img.width * 0.75, 9); expect(b.top + b.height).toBeCloseTo(img.top + img.height, 9);
      return img;
    };
    const land = checkFit(216, 162, 640, 427); expect(land.width).toBeCloseTo(216, 9); expect(land.top).toBeGreaterThan(0);
    const port = checkFit(216, 162, 427, 640); expect(port.height).toBeCloseTo(162, 9); expect(port.left).toBeGreaterThan(50);
    expect(checkFit(216, 162, 1600, 520).width).toBeCloseTo(216, 9);
    const own = checkFit(640, 427, 640, 427); expect([own.left, own.top]).toEqual([0, 0]);
    checkFit(358, 358, 960, 640); checkFit(358, 358, 720, 1280);
    expect([containFit(0, 100, 640, 480), containFit(100, 100, 0, 480)]).toEqual([null, null]);
    expect(dominantAspect([{ width: 427, height: 640 }, { width: 640, height: 427 }, { width: 640, height: 480 }, { width: 640, height: 427 }, { width: 640, height: 427 }, { width: 480, height: 640 }])).toBeCloseTo(1.5, 2);
    expect(dominantAspect([{ width: 1600, height: 520 }])).toBeCloseTo(16 / 9, 9);
    expect(dominantAspect([])).toBeCloseTo(4 / 3, 9);

    const inside = (r: ReturnType<typeof placeBox>, cw: number, ch: number, reach: number) =>
      r.left >= reach - 1e-9 && r.top >= reach - 1e-9 && r.left + r.width <= cw - reach + 1e-9 && r.top + r.height <= ch - reach + 1e-9;
    const f = containFit(216, 162, 640, 480)!, whole = { x1: 0, y1: 0, x2: 640, y2: 480, reach: 2 };
    expect([edgeRoom(f, 216, 162, [whole]), inside(placeBox(insetFit(216, 162, 640, 480, 2)!, whole), 216, 162, 2)]).toEqual([2, true]);
    const sliver = { x1: 638, y1: 100, x2: 640, y2: 200, reach: 2 }, wrong = { x1: 0, y1: 0, x2: 50, y2: 50, reach: 5 };
    expect(edgeRoom(f, 216, 162, [sliver, wrong])).toBe(5);
    const h = insetFit(216, 162, 640, 480, 5)!;
    expect([inside(placeBox(h, sliver), 216, 162, 2), inside(placeBox(h, wrong), 216, 162, 5)]).toEqual([true, true]);
    expect([edgeRoom(f, 216, 162, [{ x1: 64, y1: 48, x2: 320, y2: 240, reach: 5 }]), insetFit(216, 162, 640, 480, 0)]).toEqual([0, f]);
    const band = containFit(216, 162, 640, 427)!;
    expect([edgeRoom(band, 216, 162, [{ x1: 100, y1: 0, x2: 200, y2: 50, reach: 2 }]), edgeRoom(band, 216, 162, [{ x1: 0, y1: 100, x2: 50, y2: 200, reach: 2 }])]).toEqual([0, 2]);
  });

  it('matches detections greedily at IoU >= 0.5 and agrees with MockApi counts', async () => {
    const b = (c: number, x1: number, y1: number, x2: number, y2: number, score?: number) => ({ class: c, x1, y1, x2, y2, ...(score === undefined ? {} : { score }) });
    expect(iou(b(0, 0, 0, 10, 10), b(0, 0, 0, 10, 10))).toBe(1);
    expect(iou(b(0, 0, 0, 10, 10), b(0, 5, 0, 15, 10))).toBeCloseTo(50 / 150);
    expect(iou(b(0, 0, 0, 10, 10), b(0, 20, 20, 30, 30))).toBe(0);
    const m = matchImage([b(0, 0, 0, 10, 10), b(1, 50, 50, 60, 60), b(0, 100, 100, 110, 110)], [b(0, 1, 0, 11, 10, 0.4), b(0, 0, 0, 10, 10, 0.9), b(0, 50, 50, 60, 60, 0.8), b(0, 100, 100, 104, 104, 0.7)]);
    expect([m.detections.map((d) => d.truth), m.found, m.missed, m.wrong]).toEqual([[null, 0, null, null], [1, null, null], 2, 3]);
    const tie = matchImage([b(0, 0, 0, 10, 10), b(0, 5, 0, 15, 10)], [b(0, 0, 0, 15, 10, 0.9), b(0, 0, 0, 10, 10, 0.8)]);
    expect([tie.detections.map((d) => d.truth), tie.missed, tie.wrong]).toEqual([[1, 0], 0, 0]);

    const api = new MockApi('normal', 0);
    for (const [bid, eid] of [['bn_3c90', 'be_f101'], ['bn_3c90', 'be_f104'], ['bn_7a41', 'be_p201']] as const) {
      for (const im of (await api.benchEntryImages(bid, eid, { limit: 1000 })).images) {
        const res = matchImage(im.image.boxes, im.detections);
        expect([res.missed, res.wrong]).toEqual([im.missed, im.wrong]);
      }
    }
  });

  it('validates, edits, compares, and diffs plans and computes all benchmark score definitions', () => {
    const cat = catalog();
    const mkPlan = (conditions: BenchPlan['conditions']): BenchPlan => ({ conditions, rationale: null, designed_by: null });
    expect([planError(cat.default_plan, cat.conditions), planError(mkPlan([]), cat.conditions)]).toEqual([null, null]);
    for (const [conds, re] of [
      [[{ condition: 'rain', severities: [1], weight: 1 }], /unknown condition "rain"/i],
      [[{ condition: 'haze', severities: [1], weight: 1 }, { condition: 'haze', severities: [2], weight: 1 }], /Haze is in the plan twice/],
      [[{ condition: 'haze', severities: [], weight: 1 }], /at least one severity/],
      [[{ condition: 'haze', severities: [3, 1], weight: 1 }], /ascending/],
      [[{ condition: 'haze', severities: [6], weight: 1 }], /1 to 5/],
      [[{ condition: 'haze', severities: [1], weight: 0 }], /weight/],
      [[{ condition: 'haze', severities: [1], weight: 10.5 }], /at most 10/],
    ] as Array<[BenchPlan['conditions'], RegExp]>) expect(planError(mkPlan(conds), cat.conditions)).toMatch(re);
    expect([Boolean(weightError(0)), weightError(10)]).toEqual([true, null]);

    const tuned = setWeight(toggleSeverity(defaultPlan(cat), 'haze', 2), 'haze', 3);
    const off = toggleCondition(tuned, 'haze', false, cat);
    expect(off.conditions.some((c) => c.condition === 'haze')).toBe(false);
    const back = toggleCondition(off, 'haze', true, cat, tuned);
    expect(back.conditions.find((c) => c.condition === 'haze')).toMatchObject({ severities: [1, 2, 3, 5], weight: 3 });
    expect(back.conditions.map((c) => c.condition)).toEqual(cat.conditions.map((c) => c.id));
    expect(toggleCondition(mkPlan([]), 'jpeg', true, cat).conditions).toEqual([{ condition: 'jpeg', severities: [1, 3, 5], weight: 1, why: null }]);
    const one = mkPlan([{ condition: 'haze', severities: [3], weight: 1 }]);
    expect([toggleSeverity(one, 'haze', 3), toggleSeverity(one, 'haze', 1).conditions[0]!.severities, planPasses(cat.default_plan)]).toEqual([one, [1, 3], 36]);
    expect([
      samePlan(cat.default_plan, clonePlan(cat.default_plan)), samePlan(cat.default_plan, setWeight(cat.default_plan, 'haze', 2)),
      samePlan(cat.default_plan, { ...cat.default_plan, rationale: 'why' }), samePlan(setWeight(cat.default_plan, 'haze', 2.00000001), setWeight(cat.default_plan, 'haze', 2)),
      samePlan(setWeight(cat.default_plan, 'haze', 2.001), setWeight(cat.default_plan, 'haze', 2)), samePlan({ ...cat.default_plan, rationale: '  ' }, { ...cat.default_plan, rationale: null }),
    ]).toEqual([true, false, false, true, false, true]);
    const d = diffPlans(
      mkPlan([{ condition: 'low_light', severities: [1, 3, 5], weight: 1 }, { condition: 'haze', severities: [1, 3, 5], weight: 1 }, { condition: 'jpeg', severities: [1, 3, 5], weight: 1 }]),
      mkPlan([{ condition: 'low_light', severities: [1, 3, 5], weight: 1 }, { condition: 'haze', severities: [2, 3, 4, 5], weight: 3, why: 'murky' }, { condition: 'color_cast', severities: [1, 2, 3, 4, 5], weight: 3, why: 'green' }]),
      cat.conditions,
    );
    expect([d.added.map((c) => c.condition), d.removed.map((c) => c.condition), d.changed.map((c) => [c.condition, c.parts]), d.kept.map((c) => c.condition)]).toEqual([
      ['color_cast'], ['jpeg'], [['haze', ['severities', 'weight']]], ['low_light'],
    ]);

    expect([retention(0.3, 0.6), retention(0.7, 0.6), retention(0.2, 0)]).toEqual([0.5, 1, 0]);
    expect(conditionRetention([{ retention: 1 }, { retention: 0.5 }, { retention: 0.3 }])).toBeCloseTo(0.6, 9);
    expect(robustnessAxis([{ weight: 3, retention: 0.5 }, { weight: 1, retention: 0.9 }])).toBeCloseTo(0.6, 9);
    expect(robustnessAxis([])).toBeNull();
    expect(expectedCalibrationError([{ lo: 0, hi: 0.1, count: 0, confidence: null, precision: null }, { lo: 0.5, hi: 0.6, count: 30, confidence: 0.55, precision: 0.45 }, { lo: 0.9, hi: 1, count: 10, confidence: 0.95, precision: 0.95 }])).toBeCloseTo(0.075, 9);
    expect([expectedCalibrationError([]), localizationAxis(0.75), localizationAxis(null), histogramMeanIou(new Array(10).fill(0))]).toEqual([0, 0.5, 0, null]);
    expect(histogramMeanIou([0, 0, 0, 0, 0, 2, 2, 0, 0, 0])).toBeCloseTo(0.8, 9);
    const pt = (confidence: number, precision: number | null, recall: number, labels: number): BenchLabelPoint => ({ confidence, precision, recall, labels });
    const curve = [pt(0, 0.5, 0.9, 100), pt(0.3, 0.88, 0.7, 60), pt(0.4, 0.92, 0.6, 50), pt(0.5, 0.97, 0.4, 30), pt(1, null, 0, 0)];
    expect(labelOperatingPoint(curve)).toEqual({ threshold: 0.4, point: curve[2] });
    expect(labelOperatingPoint([pt(0, 0.5, 0.9, 1), pt(1, null, 0, 0)])).toEqual({ threshold: null, point: null });
    expect([labelOperatingPoint([pt(1, 0.93, 0.7, 40)]).threshold, labelOperatingPoint([pt(1, 0.93, 0.7, 40)]).point?.recall, labelOperatingPoint([pt(1, 0.85, 0.7, 40)]).point]).toEqual([null, 0.7, null]);
    expect([readiness(0.5), readiness(0.25), readiness(0.249)]).toEqual(['ready', 'partial', 'not_ready']);
    expect(scoreTotal(axisScores({ accuracy: 0.6, robustness: 0.8, self_labeling: 0.5, calibration: 0.95, localization: 0.6 }))).toBeCloseTo(100 * (0.35 * 0.6 + 0.25 * 0.8 + 0.2 * 0.5 + 0.1 * 0.95 + 0.1 * 0.6), 9);
    const agent = axisScores({ accuracy: 0.4, robustness: null, self_labeling: 0.7, calibration: null, localization: 0.45 });
    expect(scoreTotal(agent)).toBeCloseTo((100 * (0.35 * 0.4 + 0.2 * 0.7 + 0.1 * 0.45)) / 0.65, 9);
    expect(axisShares(agent).robustness).toBe(0);
    expect(axisShares(agent).accuracy).toBeCloseTo(0.35 / 0.65, 9);
  });
});
