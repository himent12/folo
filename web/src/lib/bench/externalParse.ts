// Worker-offloaded external prediction JSON reading, validation, and bounded part streaming with main-thread fallback.
import type { BenchPrediction } from '../api/types';
import { abortError, PART_BYTES, parseAndCheckPredictions, partitionPredictions, raceAbort, type ExternalPartSource, type PredictionContext, type PredictionSummary } from './external';
import type { ExternalWorkerRequest, ExternalWorkerResponse } from './externalWorker';

export { raceAbort };
export interface ExternalParseWorker {
  postMessage(message: ExternalWorkerRequest): void; terminate(): void;
  addEventListener(type: 'message', listener: (ev: MessageEvent<ExternalWorkerResponse>) => void): void;
  addEventListener(type: 'error' | 'messageerror', listener: (ev: Event) => void): void;
  removeEventListener(type: 'message', listener: (ev: MessageEvent<ExternalWorkerResponse>) => void): void;
  removeEventListener(type: 'error' | 'messageerror', listener: (ev: Event) => void): void;
}
export interface ExternalPredictionSession extends ExternalPartSource { readonly summary: PredictionSummary; dispose(): void }
export type ExternalParseResult = { ok: true; session: ExternalPredictionSession } | { ok: false; error: string };
export interface ParseExternalOptions { signal?: AbortSignal; createWorker?: () => ExternalParseWorker | null; yieldOnFallback?: boolean; maxPartBytes?: number }

const READ_ERR = 'The file could not be read.';
const parseErr = (msg?: string) => (msg ? `The file could not be parsed: ${msg}.` : READ_ERR);
export const isAbortError = (err: unknown): boolean => err instanceof Error && err.name === 'AbortError';

function yieldPaint(signal?: AbortSignal): Promise<void> {
  if (signal?.aborted) return Promise.reject(abortError(signal));
  return new Promise<void>((resolve, reject) => {
    let timer: ReturnType<typeof setTimeout> | undefined, raf: number | undefined;
    const done = () => (signal?.removeEventListener('abort', onAbort), resolve());
    const onAbort = () => {
      if (raf !== undefined && typeof cancelAnimationFrame === 'function') cancelAnimationFrame(raf);
      if (timer !== undefined) clearTimeout(timer);
      reject(abortError(signal!));
    };
    signal?.addEventListener('abort', onAbort, { once: true });
    if (typeof requestAnimationFrame === 'function') raf = requestAnimationFrame(() => ((raf = undefined), (timer = setTimeout(done, 0))));
    else timer = setTimeout(done, 0);
  });
}

const defaultCreateWorker = (): ExternalParseWorker | null =>
  typeof Worker === 'undefined' ? null : (new Worker(new URL('./externalWorker.ts', import.meta.url), { type: 'module' }) as unknown as ExternalParseWorker);

function sendWorkerRequest(worker: ExternalParseWorker, req: ExternalWorkerRequest, signal?: AbortSignal, terminateOnAbort = false): Promise<ExternalWorkerResponse> {
  if (signal?.aborted) { if (terminateOnAbort) worker.terminate(); return Promise.reject(abortError(signal)); }
  return new Promise<ExternalWorkerResponse>((resolve, reject) => {
    let settled = false;
    const cleanup = () => {
      worker.removeEventListener('message', onMessage); worker.removeEventListener('error', onError);
      worker.removeEventListener('messageerror', onError); signal?.removeEventListener('abort', onAbort);
    };
    const settle = (fn: () => void) => { if (!settled) ((settled = true), cleanup(), fn()); };
    const transportErr = () => settle(() => resolve({ type: 'error', id: req.id, kind: 'transport' }));
    const onAbort = () => settle(() => { if (terminateOnAbort) worker.terminate(); reject(abortError(signal!)); });
    const onError = (ev: Event) => { ev.preventDefault?.(); if (signal?.aborted) onAbort(); else transportErr(); };
    const onMessage = (ev: MessageEvent<ExternalWorkerResponse>) => {
      const res = ev.data;
      if (!res || typeof res !== 'object') return transportErr();
      if (res.id === req.id) settle(() => resolve(res));
    };
    worker.addEventListener('message', onMessage); worker.addEventListener('error', onError);
    worker.addEventListener('messageerror', onError); signal?.addEventListener('abort', onAbort, { once: true });
    try { worker.postMessage(req); } catch { transportErr(); }
  });
}

function createWorkerSession(worker: ExternalParseWorker, summary: PredictionSummary, total: number, partsCount: number): ExternalPredictionSession {
  let disposed = false, nextReqId = 2;
  const disposeCtl = new AbortController();
  const fetchList = async (req: ExternalWorkerRequest, signal?: AbortSignal): Promise<BenchPrediction[]> => {
    if (disposed) throw new Error('The predictions file session was closed.');
    const res = await sendWorkerRequest(worker, req, signal ? AbortSignal.any([signal, disposeCtl.signal]) : disposeCtl.signal);
    if (res.type === 'predictions') return res.predictions;
    throw new Error(res.type === 'error' && res.message ? res.message : 'Could not read predictions from worker.');
  };
  return {
    summary, total, partsCount,
    getPredictions: (signal) => fetchList({ type: 'get-all', id: nextReqId++ }, signal),
    getPart: (index, signal) => fetchList({ type: 'get-part', id: nextReqId++, index }, signal),
    dispose() { if (!disposed) ((disposed = true), disposeCtl.abort(new Error('The predictions file session was closed.')), worker.terminate()); },
  };
}

function createMemorySession(predictions: BenchPrediction[], summary: PredictionSummary, ctx: PredictionContext, maxPartBytes: number): ExternalPredictionSession {
  let { small, parts } = partitionPredictions(predictions, ctx.plan, maxPartBytes);
  const check = (signal?: AbortSignal) => { if (signal?.aborted) throw abortError(signal); };
  return {
    summary, total: predictions.length, partsCount: parts?.length ?? 0,
    getPredictions: async (signal) => { check(signal); if (!small) throw new Error('The predictions file session was closed.'); return small; },
    getPart: async (index, signal) => { check(signal); const part = parts?.[index]; if (!part) throw new Error('The predictions file session was closed.'); return part; },
    dispose: () => { small = null; parts = null; },
  };
}

/** Reads, parses, and validates an external predictions file in a Web Worker (with main-thread fallback and abort support). */
export async function parseExternalPredictionsFile(file: File, ctx: PredictionContext, options: ParseExternalOptions = {}): Promise<ExternalParseResult> {
  const { signal, createWorker = defaultCreateWorker, yieldOnFallback = true, maxPartBytes = PART_BYTES } = options;
  if (signal?.aborted) throw abortError(signal);
  let worker: ExternalParseWorker | null = null;
  try { worker = createWorker(); } catch { worker = null; }
  if (worker) {
    if (signal?.aborted) { worker.terminate(); throw abortError(signal); }
    let res: ExternalWorkerResponse;
    try { res = await sendWorkerRequest(worker, { type: 'parse', id: 1, file, ctx, maxPartBytes }, signal, true); }
    catch (err) { worker.terminate(); throw err; }
    if (res.type === 'parsed') {
      if (!res.ok) { worker.terminate(); return { ok: false, error: res.error }; }
      return { ok: true, session: createWorkerSession(worker, res.summary, res.totalRecords, res.partsCount) };
    }
    worker.terminate();
    if (res.type === 'error' && (res.kind === 'read' || res.kind === 'parse'))
      return { ok: false, error: res.kind === 'read' ? READ_ERR : parseErr(res.message) };
    if (signal?.aborted) throw abortError(signal);
  }
  if (yieldOnFallback) await yieldPaint(signal);
  if (signal?.aborted) throw abortError(signal);
  let text: string;
  try { text = await raceAbort(file.text(), signal); }
  catch { if (signal?.aborted) throw abortError(signal); return { ok: false, error: READ_ERR }; }
  if (signal?.aborted) throw abortError(signal);
  try {
    const check = parseAndCheckPredictions(text, ctx);
    return check.ok ? { ok: true, session: createMemorySession(check.predictions, check.summary, ctx, maxPartBytes) } : { ok: false, error: check.error };
  } catch (err) {
    return { ok: false, error: parseErr(err instanceof Error ? err.message : String(err)) };
  }
}
