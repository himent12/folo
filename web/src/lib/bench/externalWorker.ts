// Web Worker parsing and validating external benchmark predictions off the UI thread and serving bounded parts.
import type { BenchPrediction } from '../api/types';
import { PART_BYTES, parseAndCheckPredictions, partitionPredictions, type PredictionContext, type PredictionSummary } from './external';

export type ExternalWorkerRequest =
  | { type: 'parse'; id: number; file: File; ctx: PredictionContext; maxPartBytes?: number }
  | { type: 'get-all'; id: number }
  | { type: 'get-part'; id: number; index: number };
export type ExternalWorkerResponse =
  | { type: 'parsed'; id: number; ok: true; summary: PredictionSummary; totalRecords: number; partsCount: number }
  | { type: 'parsed'; id: number; ok: false; error: string }
  | { type: 'predictions'; id: number; predictions: BenchPrediction[] }
  | { type: 'error'; id: number; kind: 'read' | 'parse' | 'transport' | 'state'; message?: string };
export interface ExternalWorkerScope {
  addEventListener(type: 'message', listener: (ev: MessageEvent<ExternalWorkerRequest>) => void): void;
  postMessage(message: ExternalWorkerResponse): void;
}

const errMsg = (err: unknown) => (err instanceof Error ? err.message : String(err));
const errRes = (id: number, kind: 'read' | 'parse' | 'transport' | 'state', message?: string): ExternalWorkerResponse =>
  message === undefined ? { type: 'error', id, kind } : { type: 'error', id, kind, message };

export function createExternalWorkerHandler(): (req: ExternalWorkerRequest) => Promise<ExternalWorkerResponse> {
  let storedSmall: BenchPrediction[] | null = null, storedParts: BenchPrediction[][] | null = null;
  return async (req: ExternalWorkerRequest): Promise<ExternalWorkerResponse> => {
    if (req.type === 'parse') {
      storedSmall = storedParts = null;
      let text: string;
      try { text = await req.file.text(); } catch { return errRes(req.id, 'read'); }
      try {
        const check = parseAndCheckPredictions(text, req.ctx);
        if (!check.ok) return { type: 'parsed', id: req.id, ok: false, error: check.error };
        const { small, parts } = partitionPredictions(check.predictions, req.ctx.plan, req.maxPartBytes ?? PART_BYTES);
        storedSmall = small; storedParts = parts;
        return { type: 'parsed', id: req.id, ok: true, summary: check.summary, totalRecords: check.predictions.length, partsCount: parts?.length ?? 0 };
      } catch (err) { return errRes(req.id, 'parse', errMsg(err)); }
    }
    if (req.type === 'get-all') return storedSmall ? { type: 'predictions', id: req.id, predictions: storedSmall } : errRes(req.id, 'state', 'Validated predictions are not available.');
    if (req.type === 'get-part') {
      const part = storedParts?.[req.index];
      return part ? { type: 'predictions', id: req.id, predictions: part } : errRes(req.id, 'state', `Prediction part ${req.index} is not available.`);
    }
    return errRes((req as { id?: number }).id ?? 0, 'state', 'Unknown worker request.');
  };
}

export async function dispatchExternalWorkerMessage(
  scope: Pick<ExternalWorkerScope, 'postMessage'>,
  handler: (req: ExternalWorkerRequest) => Promise<ExternalWorkerResponse>,
  req: ExternalWorkerRequest,
): Promise<void> {
  let res: ExternalWorkerResponse;
  try { res = await handler(req); } catch (err) { res = errRes(req.id, 'parse', errMsg(err)); }
  try { scope.postMessage(res); } catch (err) { try { scope.postMessage(errRes(req.id, 'transport', errMsg(err))); } catch { /* closed */ } }
}

if (typeof document === 'undefined' && typeof self !== 'undefined' && typeof self.postMessage === 'function') {
  const scope = self as unknown as ExternalWorkerScope, handler = createExternalWorkerHandler();
  scope.addEventListener('message', (ev) => void dispatchExternalWorkerMessage(scope, handler, ev.data));
}
