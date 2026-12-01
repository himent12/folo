// External benchmark prediction validation (server-parity rules) and multi-part chunked upload.
import { ApiError } from '../api/client';
import type { BenchEntry, BenchPlan, BenchPrediction, StartBenchEntry } from '../api/types';
import { MAX_SEVERITY } from './rules';

/** Maximum boxes allowed per prediction record (server rule). */
export const MAX_BOXES_PER_RECORD = 1000;

/** Summary of a validated external predictions file. */
export interface PredictionSummary {
  images: number;
  conditions: string[];
  missing: string[];
  boxes: number;
  scores: boolean;
}

export type PredictionCheck = { ok: true; predictions: BenchPrediction[]; summary: PredictionSummary } | { ok: false; error: string };

/** Benchmark metadata used to validate external prediction records. */
export interface PredictionContext {
  imageIds: readonly string[] | null;
  classes: number;
  plan: BenchPlan;
  catalog: readonly string[];
  names?: Record<string, string>;
  scored?: boolean;
}

/** Unique key for one (image, condition, severity) prediction slot. */
export const predictionKey = (image: string, condition: string | null | undefined, severity: number | null | undefined) => `${image}|${condition ?? ''}|${severity ?? ''}`;

const num = (n: number) => n.toLocaleString('en-US');
const isObj = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v);
const isNum = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v);
const f32 = (v: unknown) => {
  if (typeof v !== 'number') return `${JSON.stringify(v)}`;
  const f = Math.fround(v);
  return Object.is(f, -0) ? '-0' : String(f);
};

/** Canonical f32 box fingerprint matching server duplicate-record comparison (`crates/folo-server/src/bench/external.rs`). */
export function boxesKey(boxes: unknown, scored = true): string {
  if (!Array.isArray(boxes)) return `${JSON.stringify(boxes)}`;
  return boxes.map((b) => (isObj(b) ? [b.class, scored ? (b.score === undefined ? 1 : b.score) : 0, b.x1, b.y1, b.x2, b.y2].map(f32).join(',') : JSON.stringify(b))).join(';');
}

/** Parses predictions JSON (`{ "predictions": [...] }` or bare array). */
export function parsePredictions(text: string): { records: unknown[] } | { error: string } {
  let json: unknown;
  try {
    json = JSON.parse(text);
  } catch (e) {
    return { error: `The file is not JSON: ${e instanceof Error ? e.message.replace(/^JSON\.parse: /, '') : 'it does not parse'}.` };
  }
  if (Array.isArray(json)) return { records: json };
  if (isObj(json) && Array.isArray(json.predictions)) return { records: json.predictions };
  return { error: 'Expected an object with a "predictions" array, or an array of records.' };
}

/** Parses a predictions JSON string and validates every record against `ctx`. */
export function parseAndCheckPredictions(text: string, ctx: PredictionContext): PredictionCheck {
  const parsed = parsePredictions(text);
  return 'error' in parsed ? { ok: false, error: parsed.error } : checkPredictions(parsed.records, ctx);
}

/**
 * Validates prediction records against `ctx`, returning the first rule violation or deduplicated records + summary.
 * With `part`, `seen` tracks `(image, condition, severity)` keys across parts and is mutated in place as records are
 * checked; because a rejected part can still add earlier keys to `seen`, callers that retry a corrected part should
 * pass a copy of `seen`.
 */
export function checkPredictions(records: readonly unknown[], ctx: PredictionContext, o: { part?: boolean; seen?: Set<string> } = {}): PredictionCheck {
  const name = (id: string) => ctx.names?.[id] ?? id;
  const at = (i: number, msg: string): PredictionCheck => ({ ok: false, error: `Record ${i + 1}: ${msg}` });
  if (!records.length && !o.part) return { ok: false, error: 'The file has no records.' };
  const known = ctx.imageIds ? new Set(ctx.imageIds) : null;
  const planned = new Map(ctx.plan.conditions.map((c) => [c.condition, c.severities]));
  const seen = o.seen ?? new Set<string>();
  const here = new Map<string, string>();
  const under = new Map<string, Map<number, Set<string>>>();
  const clean = new Set<string>();
  const out: BenchPrediction[] = [];
  let boxes = 0, scores = false;

  for (let i = 0; i < records.length; i++) {
    const r = records[i];
    if (!isObj(r)) return at(i, 'is not an object.');
    if (typeof r.image !== 'string' || !r.image) return at(i, '"image" must be an image id (a string).');
    if (known && !known.has(r.image)) return at(i, `the benchmark has no image "${r.image}".`);
    const cond = r.condition ?? null, sev = r.severity ?? null;
    if (cond !== null && typeof cond !== 'string') return at(i, '"condition" must be a condition id or null.');
    if (cond === null && sev !== null) return at(i, '"severity" without a "condition".');
    if (cond !== null) {
      if (!ctx.catalog.includes(cond)) return at(i, `unknown condition "${cond}".`);
      if (!planned.has(cond)) return at(i, `${name(cond)} is not in this benchmark's plan.`);
      if (sev === null) return at(i, `${name(cond)} needs a "severity".`);
      if (typeof sev !== 'number' || !Number.isInteger(sev) || sev < 1 || sev > MAX_SEVERITY) return at(i, `"severity" must be a whole number from 1 to ${MAX_SEVERITY}.`);
      if (!planned.get(cond)!.includes(sev)) return at(i, `${name(cond)} runs at severities ${planned.get(cond)!.join(', ')}, not ${sev}.`);
    }
    const key = predictionKey(r.image, cond as string | null, sev as number | null);
    const content = boxesKey(r.boxes, ctx.scored ?? true);
    if (here.get(key) === content) continue;
    here.set(key, content);
    if (seen.has(key)) return at(i, `image "${r.image}"${cond ? ` under ${name(cond)} ${sev}` : ''} is answered twice.`);
    seen.add(key);
    if (!Array.isArray(r.boxes)) return at(i, '"boxes" must be an array (empty when nothing was found).');
    if (r.boxes.length > MAX_BOXES_PER_RECORD) return at(i, `${num(r.boxes.length)} boxes: one record carries at most ${num(MAX_BOXES_PER_RECORD)}.`);
    for (let k = 0; k < r.boxes.length; k++) {
      const b: unknown = r.boxes[k];
      if (!isObj(b)) return at(i, `box ${k + 1} is not an object.`);
      if (!isNum(b.class) || !Number.isInteger(b.class) || b.class < 0 || b.class >= ctx.classes)
        return at(i, `box ${k + 1}: "class" must be a class index from 0 to ${ctx.classes - 1}.`);
      if (![b.x1, b.y1, b.x2, b.y2].every((v) => isNum(v) && Number.isFinite(Math.fround(v))))
        return at(i, `box ${k + 1}: "x1", "y1", "x2" and "y2" must be numbers (pixels).`);
      if (Math.fround(b.x2 as number) < Math.fround(b.x1 as number) || Math.fround(b.y2 as number) < Math.fround(b.y1 as number))
        return at(i, `box ${k + 1}: "x2" or "y2" is less than "x1" or "y1". A box is its corners in pixels, top-left (x1, y1) and bottom-right (x2, y2), not x, y, width, height.`);
      if (b.score !== undefined) {
        if (!isNum(b.score) || b.score < 0 || b.score > 1) return at(i, `box ${k + 1}: "score" must be between 0 and 1.`);
        scores = true;
      }
    }
    boxes += r.boxes.length;
    if (cond === null) clean.add(r.image);
    else {
      const m = under.get(cond) ?? (under.set(cond, new Map()), under.get(cond)!);
      const s = m.get(sev as number) ?? (m.set(sev as number, new Set()), m.get(sev as number)!);
      s.add(r.image);
    }
    out.push(r as unknown as BenchPrediction);
  }
  if (o.part) return { ok: true, predictions: out, summary: { images: clean.size, conditions: [...under.keys()], missing: [], boxes, scores } };

  const images = ctx.imageIds ?? [...clean];
  const missingImage = images.find((id) => !clean.has(id));
  if (missingImage !== undefined) {
    const n = images.filter((id) => !clean.has(id)).length;
    return { ok: false, error: `Image "${missingImage}" has no record without a condition${n > 1 ? ` (and ${n - 1} more)` : ''}: every unchanged image must be answered, with empty "boxes" when nothing was found.` };
  }
  for (const [cond, bySev] of under) {
    for (const s of planned.get(cond)!) {
      const gap = images.find((id) => !bySev.get(s)?.has(id));
      if (gap !== undefined)
        return { ok: false, error: `${name(cond)} is answered in part: image "${gap}" at severity ${s} is missing. A condition is answered for every image at every planned severity, or left out.` };
    }
  }
  const plannedIds = ctx.plan.conditions.map((c) => c.condition);
  return {
    ok: true,
    predictions: out,
    summary: { images: images.length, conditions: plannedIds.filter((c) => under.has(c)), missing: plannedIds.filter((c) => !under.has(c)), boxes, scores },
  };
}

/** Threshold above which external predictions upload in bounded parts (each part stays under this cap). */
export const PART_BYTES = 8 * 1024 * 1024;

/** Conservative upper-bound JSON byte estimate for one prediction record. */
export const recordBytes = (p: BenchPrediction) => 48 + p.image.length + (p.condition ? p.condition.length + 16 : 0) + p.boxes.length * 112;

/** Conservative upper-bound JSON byte estimate for a list of records. */
export const estimateBytes = (ps: readonly BenchPrediction[]) => ps.reduce((n, p) => n + recordBytes(p), 32);

/** Groups records by pass in plan order and splits passes exceeding `maxBytes` into non-empty parts. */
export function partsOf(predictions: readonly BenchPrediction[], plan: BenchPlan, maxBytes = PART_BYTES): BenchPrediction[][] {
  const order = new Map<string, number>([['|', 0]]);
  for (const c of plan.conditions) for (const s of c.severities) order.set(`${c.condition}|${s}`, order.size);
  const passes = new Map<string, BenchPrediction[]>();
  for (const p of predictions) {
    const k = `${p.condition ?? ''}|${p.condition ? (p.severity ?? '') : ''}`;
    (passes.get(k) ?? (passes.set(k, []), passes.get(k)!)).push(p);
  }
  const out: BenchPrediction[][] = [];
  for (const k of [...passes.keys()].sort((a, b) => (order.get(a) ?? order.size) - (order.get(b) ?? order.size) || a.localeCompare(b))) {
    let part: BenchPrediction[] = [], size = 32;
    for (const p of passes.get(k)!) {
      const b = recordBytes(p);
      if (part.length && size + b > maxBytes) ((out.push(part)), (part = []), (size = 32));
      part.push(p);
      size += b;
    }
    if (part.length) out.push(part);
  }
  return out;
}

/** Partitions validated predictions into either a single small array or bounded parts under `maxBytes`. */
export function partitionPredictions(predictions: BenchPrediction[], plan: BenchPlan, maxBytes = PART_BYTES) {
  return estimateBytes(predictions) > maxBytes ? { small: null, parts: partsOf(predictions, plan, maxBytes) } : { small: predictions, parts: null };
}

/** Converts an aborted signal into an `Error` (preserving `Error` reasons, else `DOMException(..., 'AbortError')`). */
export const abortError = (signal: AbortSignal): Error =>
  signal.reason instanceof Error ? signal.reason : new DOMException('Aborted', 'AbortError');

const stopReason = (signal: AbortSignal): unknown => signal.reason ?? new DOMException('Stopped', 'AbortError');

/** Races `p` against `signal` without leaving an unhandled rejection if `p` settles after abort. */
export function raceAbort<T>(p: Promise<T>, signal?: AbortSignal, onAbortReason: (signal: AbortSignal) => unknown = abortError): Promise<T> {
  if (!signal) return p;
  if (signal.aborted) {
    p.catch(() => {});
    return Promise.reject(onAbortReason(signal));
  }
  return new Promise<T>((resolve, reject) => {
    const onAbort = () => reject(onAbortReason(signal));
    signal.addEventListener('abort', onAbort, { once: true });
    p.then((v) => (signal.removeEventListener('abort', onAbort), resolve(v)), (e) => (signal.removeEventListener('abort', onAbort), reject(e)));
  });
}

/** API callbacks required by `sendExternal`. */
export interface ExternalSender {
  start: (body: StartBenchEntry) => Promise<BenchEntry>;
  send: (entryId: string, predictions: BenchPrediction[]) => Promise<BenchEntry>;
  finish: (entryId: string) => Promise<BenchEntry>;
  get: (entryId: string) => Promise<BenchEntry>;
  stop: (entryId: string) => Promise<unknown>;
  remove: (entryId: string) => Promise<unknown>;
}

/** Progress callback payload during `sendExternal`. */
export interface SendProgress { sent: number; total: number; entry: BenchEntry | null }

/** Error thrown when `sendExternal` fails after creating an entry, with any leftover cleanup note in `left`. */
export class ExternalSendError extends Error {
  constructor(override readonly cause: unknown, readonly left: string | null) {
    super(cause instanceof Error ? cause.message : String(cause));
    this.name = cause instanceof Error ? cause.name : 'ExternalSendError';
  }
}

const retryable = (e: unknown) => !(e instanceof ApiError) || e.status === 0 || e.status >= 500;

/** Streamable source of already-validated predictions (Worker or memory) for `sendExternal`. */
export interface ExternalPartSource {
  total: number;
  partsCount: number;
  getPredictions: (signal?: AbortSignal) => Promise<BenchPrediction[]>;
  getPart: (index: number, signal?: AbortSignal) => Promise<BenchPrediction[]>;
}

/** Input to `sendExternal`: in-memory predictions or a lazy `ExternalPartSource`. */
export type SendExternalInput =
  | { name: string; scored: boolean; predictions: BenchPrediction[]; plan: BenchPlan }
  | { name: string; scored: boolean; source: ExternalPartSource; plan: BenchPlan };

/** Sends an external entry in one request (when <= `maxBytes`) or as a multi-part open entry with idempotent retries and cleanup. */
export async function sendExternal(
  api: ExternalSender,
  o: SendExternalInput,
  progress: (p: SendProgress) => void = () => {},
  signal?: AbortSignal,
  maxBytes = PART_BYTES,
): Promise<BenchEntry> {
  const source: ExternalPartSource = 'source' in o ? o.source : (() => {
    const { parts } = partitionPredictions(o.predictions, o.plan, maxBytes);
    return { total: o.predictions.length, partsCount: parts?.length ?? 0, getPredictions: async () => o.predictions, getPart: async (i: number) => parts![i]! };
  })();
  const { total } = source;
  if (source.partsCount === 0) {
    const predictions = await raceAbort(source.getPredictions(signal), signal, stopReason);
    const entry = await api.start({ name: o.name, contestant: { kind: 'external', scored: o.scored, predictions } });
    if (signal?.aborted) {
      let left: string | null = null;
      try { await api.remove(entry.id); } catch { left = `an entry “${o.name}” is still on the leaderboard: delete it there.`; }
      throw new ExternalSendError(stopReason(signal), left);
    }
    progress({ sent: total, total, entry });
    return entry;
  }

  let entry = await api.start({ name: o.name, contestant: { kind: 'external', scored: o.scored, open: true, predictions: [] } });
  let sent = 0;
  progress({ sent, total, entry });
  const once = async <T>(call: () => Promise<T>): Promise<T> => {
    try { return await raceAbort(call(), signal, stopReason); }
    catch (e) { if (signal?.aborted || !retryable(e)) throw e; return await raceAbort(call(), signal, stopReason); }
  };
  try {
    for (let i = 0; i < source.partsCount; i++) {
      const part = await raceAbort(source.getPart(i, signal), signal, stopReason);
      entry = await once(() => api.send(entry.id, part));
      progress({ sent: (sent += part.length), total, entry });
    }
    let tries = 0;
    return await once(async () => {
      try { return await api.finish(entry.id); }
      catch (err) {
        if (tries++ === 0 || !(err instanceof ApiError && err.code === 'bench_entry_not_open')) throw err;
        const now = await api.get(entry.id);
        if (now.status !== 'done') throw err;
        return now;
      }
    });
  } catch (e) {
    const name = `an unfinished entry “${o.name}”`;
    let left: string | null = null;
    try {
      await api.stop(entry.id);
      try { await api.remove(entry.id); } catch { left = `${name} (stopped) is still on the leaderboard: delete it there.`; }
    } catch { left = `${name} is still on the leaderboard: stop and delete it there.`; }
    throw new ExternalSendError(e, left);
  }
}
