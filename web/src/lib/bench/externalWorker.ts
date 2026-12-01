// Web Worker parsing and validating external benchmark predictions off the UI thread and serving bounded parts.
import type { BenchPrediction } from '../api/types';
import { PART_BYTES, parseAndCheckPredictions, partitionPredictions, type PredictionContext, type PredictionSummary } from './external';

/** Request sent from the main thread to the external predictions parser worker. */
export type ExternalWorkerRequest =
  | { type: 'parse'; id: number; file: File; ctx: PredictionContext; maxPartBytes?: number }
  | { type: 'get-all'; id: number }
  | { type: 'get-part'; id: number; index: number };

/** Response sent back from the external predictions parser worker. */
export type ExternalWorkerResponse =
  | { type: 'parsed'; id: number; ok: true; summary: PredictionSummary; totalRecords: number; partsCount: number }
  | { type: 'parsed'; id: number; ok: false; error: string }
  | { type: 'predictions'; id: number; predictions: BenchPrediction[] }
  | { type: 'error'; id: number; kind: 'read' | 'parse' | 'transport' | 'state'; message?: string };

/** Minimal worker global scope interface used to send responses back to the main thread. */
export interface ExternalWorkerScope {
  addEventListener(type: 'message', listener: (ev: MessageEvent<ExternalWorkerRequest>) => void): void;
  postMessage(message: ExternalWorkerResponse): void;
}

const errMsg = (err: unknown) => (err instanceof Error ? err.message : String(err));

/** Creates a stateful message handler for one worker instance that retains validated predictions and streams parts. */
export function createExternalWorkerHandler(): (req: ExternalWorkerRequest) => Promise<ExternalWorkerResponse> {
  let storedSmall: BenchPrediction[] | null = null;
  let storedParts: BenchPrediction[][] | null = null;

  return async (req: ExternalWorkerRequest): Promise<ExternalWorkerResponse> => {
    if (req.type === 'parse') {
      storedSmall = null;
      storedParts = null;
      let text: string;
      try { text = await req.file.text(); } catch { return { type: 'error', id: req.id, kind: 'read' }; }
      try {
        const check = parseAndCheckPredictions(text, req.ctx);
        if (!check.ok) return { type: 'parsed', id: req.id, ok: false, error: check.error };
        const { small, parts } = partitionPredictions(check.predictions, req.ctx.plan, req.maxPartBytes ?? PART_BYTES);
        storedSmall = small;
        storedParts = parts;
        return { type: 'parsed', id: req.id, ok: true, summary: check.summary, totalRecords: check.predictions.length, partsCount: parts?.length ?? 0 };
      } catch (err) {
        return { type: 'error', id: req.id, kind: 'parse', message: errMsg(err) };
      }
    }
    if (req.type === 'get-all') {
      return storedSmall ? { type: 'predictions', id: req.id, predictions: storedSmall } : { type: 'error', id: req.id, kind: 'state', message: 'Validated predictions are not available.' };
    }
    if (req.type === 'get-part') {
      const part = storedParts?.[req.index];
      return part ? { type: 'predictions', id: req.id, predictions: part } : { type: 'error', id: req.id, kind: 'state', message: `Prediction part ${req.index} is not available.` };
    }
    return { type: 'error', id: (req as { id?: number }).id ?? 0, kind: 'state', message: 'Unknown worker request.' };
  };
}

/** Runs one worker request and posts the reply safely, falling back to a transport error reply if `postMessage` throws. */
export async function dispatchExternalWorkerMessage(
  scope: Pick<ExternalWorkerScope, 'postMessage'>,
  handler: (req: ExternalWorkerRequest) => Promise<ExternalWorkerResponse>,
  req: ExternalWorkerRequest,
): Promise<void> {
  let res: ExternalWorkerResponse;
  try { res = await handler(req); } catch (err) { res = { type: 'error', id: req.id, kind: 'parse', message: errMsg(err) }; }
  try { scope.postMessage(res); }
  catch (err) {
    try { scope.postMessage({ type: 'error', id: req.id, kind: 'transport', message: errMsg(err) }); } catch { /* channel closed */ }
  }
}

if (typeof document === 'undefined' && typeof self !== 'undefined' && typeof self.postMessage === 'function') {
  const scope = self as unknown as ExternalWorkerScope;
  const handler = createExternalWorkerHandler();
  scope.addEventListener('message', (ev) => void dispatchExternalWorkerMessage(scope, handler, ev.data));
}
