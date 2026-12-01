// Unit tests for worker-offloaded external benchmark predictions parsing, bounded part streaming, fallback, and cancellation.
import { describe, expect, it, vi } from 'vitest';
import type { BenchEntry, BenchPlan } from '../api/types';
import { sendExternal, type ExternalSender, type PredictionContext } from './external';
import { isAbortError, parseExternalPredictionsFile, type ExternalParseWorker } from './externalParse';
import { createExternalWorkerHandler, dispatchExternalWorkerMessage, type ExternalWorkerRequest, type ExternalWorkerResponse } from './externalWorker';

const plan: BenchPlan = { conditions: [{ condition: 'haze', severities: [1, 3], weight: 1 }, { condition: 'jpeg', severities: [5], weight: 1 }] };
const ctx: PredictionContext = { imageIds: ['1', '2'], classes: 3, plan, catalog: ['haze', 'jpeg', 'low_light'], names: { haze: 'Haze', jpeg: 'JPEG compression', low_light: 'Low light' } };
const validJson = JSON.stringify([{ image: '1', boxes: [{ class: 0, score: 0.9, x1: 1, y1: 2, x2: 30, y2: 40 }] }, { image: '2', boxes: [] }]);
const invalidJson = JSON.stringify({ predictions: [{ image: '1', boxes: [{ class: 9, score: 0.5, x1: 0, y1: 0, x2: 10, y2: 10 }] }] });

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
  emitMessage(data: ExternalWorkerResponse) {
    this.responses.push(data);
    for (const fn of [...this.listeners.message]) fn({ data } as MessageEvent<ExternalWorkerResponse>);
  }
  emitError(type: 'error' | 'messageerror' = 'error') {
    const ev = new Event(type, { cancelable: true });
    for (const fn of [...this.listeners[type]]) fn(ev);
    return ev;
  }
}

const parseFile = (file: File, opts: Parameters<typeof parseExternalPredictionsFile>[2] = {}) => parseExternalPredictionsFile(file, ctx, opts);

function attachRealHandler(worker: FakeWorker, only?: ExternalWorkerRequest['type']) {
  const handler = createExternalWorkerHandler();
  worker.onPost = (req, w) => {
    if (!only || req.type === only) void dispatchExternalWorkerMessage({ postMessage: (res) => w.emitMessage(res) }, handler, req);
  };
  return worker;
}

function makeSender(id = 'be_1') {
  const calls: string[] = [];
  const sentParts: number[] = [];
  const running = { id, status: 'running' } as BenchEntry;
  const done = { id, status: 'done' } as BenchEntry;
  const sender: ExternalSender = {
    start: async () => (calls.push('start'), running),
    send: async (_id, ps) => (calls.push('send'), sentParts.push(ps.length), running),
    finish: async () => (calls.push('finish'), done),
    get: async () => done,
    stop: async () => (calls.push('stop'), running),
    remove: async () => void calls.push('remove'),
  };
  return { sender, calls, sentParts };
}

describe('createExternalWorkerHandler and dispatchExternalWorkerMessage', () => {
  it('returns only summary metadata on parse, serves bounded parts on demand, and reports read/transport errors', async () => {
    const handler = createExternalWorkerHandler();
    const okRes = await handler({ type: 'parse', id: 1, file: new File([validJson], 'ok.json'), ctx, maxPartBytes: 200 });
    expect(okRes).toEqual({
      type: 'parsed', id: 1, ok: true, summary: { images: 2, conditions: [], missing: ['haze', 'jpeg'], boxes: 1, scores: true }, totalRecords: 2, partsCount: 2,
    });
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
      {
        postMessage(res) {
          if (first) {
            first = false;
            throw new RangeError('Maximum call stack size exceeded');
          }
          replies.push(res);
        },
      },
      handler,
      { type: 'parse', id: 7, file: new File([validJson], 'ok.json'), ctx },
    );
    expect(replies).toEqual([{ type: 'error', id: 7, kind: 'transport', message: 'Maximum call stack size exceeded' }]);
  });
});

describe('parseExternalPredictionsFile', () => {
  it('keeps validated predictions in the worker, streams bounded parts via sendExternal, and terminates on dispose', async () => {
    const worker = attachRealHandler(new FakeWorker());
    const res = await parseFile(new File([validJson], 'preds.json', { type: 'application/json' }), { createWorker: () => worker, maxPartBytes: 200 });
    expect(res.ok).toBe(true);
    if (!res.ok) return;
    expect(res.session).toMatchObject({ summary: { images: 2, conditions: [], missing: ['haze', 'jpeg'], boxes: 1, scores: true }, total: 2, partsCount: 2 });
    expect([worker.responses[0]?.type, 'predictions' in (worker.responses[0] ?? {}), worker.terminated]).toEqual(['parsed', false, false]);

    const { sender, sentParts } = makeSender();
    expect((await sendExternal(sender, { name: 'ext', scored: true, source: res.session, plan })).status).toBe('done');
    expect(sentParts).toEqual([1, 1]);

    res.session.dispose();
    expect(worker.terminated).toBe(true);
    await expect(res.session.getPart(0)).rejects.toThrow(/closed/);
  });

  it('rejects an in-flight getPart request when dispose() is called so sendExternal cleans up the open entry', async () => {
    const worker = attachRealHandler(new FakeWorker(), 'parse');
    const res = await parseFile(new File([validJson], 'preds.json'), { createWorker: () => worker, maxPartBytes: 200 });
    expect(res.ok).toBe(true);
    if (!res.ok) return;

    const { sender, calls } = makeSender('be_unmount');
    const sending = sendExternal(sender, { name: 'ext', scored: true, source: res.session, plan });
    await new Promise((r) => setTimeout(r, 0));
    expect(worker.posted.some((r) => r.type === 'get-part')).toBe(true);

    res.session.dispose();
    await expect(sending).rejects.toThrow(/closed/);
    expect([worker.terminated, calls]).toEqual([true, ['start', 'stop', 'remove']]);
  });

  it('terminates immediately on validation failure, abort during parse, and skips spawning on pre-aborted signal', async () => {
    const badWorker = attachRealHandler(new FakeWorker());
    expect((await parseFile(new File([invalidJson], 'bad.json'), { createWorker: () => badWorker })).ok).toBe(false);
    expect(badWorker.terminated).toBe(true);

    const w = new FakeWorker();
    const ctl = new AbortController();
    const p = parseFile(new File([validJson], 'huge.json'), { signal: ctl.signal, createWorker: () => w });
    expect([w.posted.length, w.terminated]).toEqual([1, false]);
    ctl.abort();
    await expect(p).rejects.toSatisfy(isAbortError);
    expect([w.terminated, w.listeners.message.size]).toEqual([true, 0]);
    w.emitMessage({ type: 'error', id: 1, kind: 'read' });

    const createWorker = vi.fn(() => new FakeWorker());
    await expect(parseFile(new File([validJson], 'preds.json'), { signal: ctl.signal, createWorker })).rejects.toSatisfy(isAbortError);
    expect(createWorker).not.toHaveBeenCalled();

    const reasonCtl = new AbortController();
    reasonCtl.abort('User stopped parsing');
    await expect(parseFile(new File([validJson], 'preds.json'), { signal: reasonCtl.signal, createWorker })).rejects.toSatisfy(isAbortError);
  });

  it('falls back to main thread when Workers are unavailable, throw, emit error, or reply with transport error', async () => {
    const file = new File([validJson], 'preds.json');
    let errorEv: Event | undefined;
    const errorWorker = new FakeWorker();
    errorWorker.onPost = (_req, w) => queueMicrotask(() => (errorEv = w.emitError('error')));
    const transportWorker = new FakeWorker();
    transportWorker.onPost = (req, w) => queueMicrotask(() => w.emitMessage({ type: 'error', id: req.id, kind: 'transport', message: 'clone failed' }));

    for (const createWorker of [() => null, () => { throw new Error('CSP blocked worker'); }, () => errorWorker, () => transportWorker]) {
      expect((await parseFile(file, { createWorker, yieldOnFallback: false })).ok).toBe(true);
    }
    expect([errorWorker.terminated, errorEv?.defaultPrevented, transportWorker.terminated]).toEqual([true, true, true]);
  });

  it('handles worker read errors without fallback, genuine File.text() AbortError, and cancelled fallback reads', async () => {
    const worker = new FakeWorker();
    worker.onPost = (req, w) => queueMicrotask(() => w.emitMessage({ type: 'error', id: req.id, kind: 'read' }));
    const unread = new File([validJson], 'unreadable.json');
    const textSpy = vi.spyOn(unread, 'text');
    expect(await parseFile(unread, { createWorker: () => worker })).toEqual({ ok: false, error: 'The file could not be read.' });
    expect([textSpy.mock.calls.length, worker.terminated]).toEqual([0, true]);

    const abortedIo = new File(['{}'], 'aborted-io.json');
    vi.spyOn(abortedIo, 'text').mockRejectedValue(new DOMException('read aborted', 'AbortError'));
    expect(await parseFile(abortedIo, { signal: new AbortController().signal, createWorker: () => null, yieldOnFallback: false })).toEqual({ ok: false, error: 'The file could not be read.' });

    let rejectRead!: (err: unknown) => void;
    const slow = new File(['{}'], 'slow.json');
    vi.spyOn(slow, 'text').mockImplementation(() => new Promise<string>((_res, rej) => (rejectRead = rej)));
    const ctl = new AbortController();
    const p = parseFile(slow, { signal: ctl.signal, createWorker: () => null, yieldOnFallback: false });
    ctl.abort();
    await expect(p).rejects.toSatisfy(isAbortError);
    rejectRead(new Error('late disk failure'));
    await new Promise((r) => setTimeout(r, 0));
  });
});
