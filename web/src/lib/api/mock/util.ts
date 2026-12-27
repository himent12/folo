// Shared mock-only primitives (time, math, ids, pagination, box/IoU helpers, canvas encoding, URL cache, EventHub).
import { iou } from '../../bench/match';
import { ApiError } from '../client';
import type { Box, LabelAgentId, LabelUsage } from '../types';
import { hash, range, rng } from './rng';

export const SEC = 1000, MIN = 60 * SEC, HOUR = 60 * MIN, DAY = 24 * HOUR;
export const clamp = (x: number, lo = 0, hi = 1) => Math.max(lo, Math.min(hi, x));
export const round = (x: number, d: number) => Math.round(x * 10 ** d) / 10 ** d;
export const r1 = (x: number) => Math.round(x * 10) / 10;
export const r2 = (x: number) => Math.round(x * 100) / 100;
export const r3 = (x: number) => Math.round(x * 1000) / 1000;
export const r4 = (x: number) => Math.round(x * 1e4) / 1e4;
export const r6 = (x: number) => Math.round(x * 1e6) / 1e6;
export const mean = (xs: readonly number[]) => (xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : 0);
export const iso = (ms: number) => new Date(ms).toISOString();
export const isoOrNull = (ms: number | null) => (ms === null ? null : new Date(ms).toISOString());
export const hex = (n: number, len = 4) => (n >>> 0).toString(16).padStart(len, '0').slice(-len);
export const shortId = (prefix: string, seed: string) => `${prefix}_${hex(hash(seed))}`;
export const plural = (k: number, word: string) => (k === 1 ? word : word === 'box' ? 'boxes' : `${word}s`);
export const normPath = (p: string) => p.trim().replace(/\\/g, '/').replace(/\/+$/, '').toLowerCase();
export const sleep = (ms: number) => new Promise<void>((r) => setTimeout(r, ms));
export const byCreatedDesc = <T extends { created: string }>(a: T, b: T) => b.created.localeCompare(a.created);
export const badBody = (msg: string, hint?: string) => new ApiError(400, 'invalid_body', msg, hint);
export const badConfig = (msg: string) => new ApiError(400, 'invalid_config', msg);
export const conflict = (code: string, msg: string, hint?: string) => new ApiError(409, code, msg, hint);
export const notImpl = (msg: string, hint?: string) => new ApiError(501, 'not_implemented', msg, hint);
export const netErr = () => new ApiError(0, 'network', 'Cannot reach the FOLO server.', 'Is folo serve running? Check the server URL in Settings.');
export function checkInt(val: number, lo: number, hi: number, msg: string, err = badBody): void {
  if (!Number.isInteger(val) || val < lo || val > hi) throw err(msg);
}
export function mustFind<T>(items: readonly T[], pred: (x: T) => boolean, code: string, msg: string, hint?: string): T {
  const hit = items.find(pred);
  if (!hit) throw new ApiError(404, code, msg, hint);
  return hit;
}
export function memoWeak<K extends object, V>(make: (k: K) => V): (k: K) => V {
  const cache = new WeakMap<K, V>();
  return (k) => { const hit = cache.get(k); if (hit !== undefined) return hit; const v = make(k); cache.set(k, v); return v; };
}
export const pageSlice = <T>(items: readonly T[], offset?: number, limit?: number, maxLimit = 1000): T[] => {
  const off = Math.max(0, offset ?? 0);
  return items.slice(off, off + Math.max(0, Math.min(maxLimit, limit ?? 100)));
};
export const sliceLogs = <T>(lines: readonly T[], limit: number): T[] => lines.slice(-Math.max(1, Math.min(5000, Math.floor(limit))));

export function seededOrder(length: number, seed: number): number[] {
  const r = rng(seed), order = Array.from({ length }, (_, i) => i);
  for (let i = order.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [order[i], order[j]] = [order[j]!, order[i]!]; }
  return order;
}

const CLAUDE_PRICE: Record<string, [number, number]> = { sonnet: [3, 15], haiku: [1, 5], opus: [15, 75] };
export function claudeCost(agent: LabelAgentId, model: string | null, input: number, cached: number, output: number): number | null {
  const p = agent === 'claude' ? CLAUDE_PRICE[model ?? 'haiku'] : undefined;
  return p ? round(((input - cached) * p[0] + cached * p[0] * 0.1 + output * p[1]) / 1e6, 6) : null;
}

const REASONING_TOKENS: Record<string, number> = { low: 0, medium: 260, high: 820 };
export function agentCallUsage(
  agent: LabelAgentId, model: string | null, effort: string, calls: number, images: number, boxes: number,
  promptLen: number, salt: string, jitterMod: number, cachedCalls = calls - 1,
): LabelUsage {
  const fixed = agent === 'claude' ? 420 + Math.round(promptLen / 4) : agent === 'antigravity' ? 1_200 + Math.round(promptLen / 4) : 10_200;
  const input = calls * fixed + images * 1012 + (hash(salt) % jitterMod);
  const cached = cachedCalls > 0 ? Math.round(cachedCalls * fixed * 0.86) : 0;
  const output = calls * 48 + boxes * 23 + (REASONING_TOKENS[effort] ?? 0) * images;
  return { calls, input_tokens: input, cached_input_tokens: cached, output_tokens: output, cost_usd: claudeCost(agent, model, input, cached, output) };
}

export type Scored = Box & { score: number };
export { iou };

export function matchDetections(truths: readonly Box[], preds: readonly Box[]): { right: number; ious: number; matched: number } {
  const used = new Set<Box>();
  let [right, ious] = [0, 0];
  for (const d of preds) {
    let hit: Box | null = null, best = 0.5;
    for (const t of truths) { if (t.class === d.class && !used.has(t)) { const v = iou(t, d); if (v >= best) { best = v; hit = t; } } }
    if (hit) { used.add(hit); right++; ious += best; }
  }
  return { right, ious, matched: used.size };
}

export interface DecodedBmp24 { width: number; height: number; rgb: Uint8Array; }

/** Decodes an uncompressed 24-bit BMP buffer (`image/bmp`) into interleaved RGB pixels, returning `null` for non-BMP bytes. */
export function decodeBmp24(bytes: Uint8Array): DecodedBmp24 | null {
  if (bytes.length < 54 || bytes[0] !== 0x42 || bytes[1] !== 0x4d) return null;
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const pixelOffset = view.getUint32(10, true);
  const headerSize = view.getUint32(14, true);
  const width = view.getInt32(18, true);
  const heightSigned = view.getInt32(22, true);
  const planes = view.getUint16(26, true);
  const bpp = view.getUint16(28, true);
  const compression = view.getUint32(30, true);
  const height = Math.abs(heightSigned);
  if (headerSize < 40 || width <= 0 || height <= 0 || planes !== 1 || bpp !== 24 || compression !== 0) return null;
  const rowStride = Math.ceil((width * 3) / 4) * 4;
  if (pixelOffset < 54 || bytes.length < pixelOffset + rowStride * height) return null;
  const rgb = new Uint8Array(width * height * 3);
  const topDown = heightSigned < 0;
  for (let y = 0; y < height; y++) {
    const srcY = topDown ? y : height - 1 - y;
    const srcRow = pixelOffset + srcY * rowStride;
    const dstRow = y * width * 3;
    for (let x = 0; x < width; x++) {
      const s = srcRow + x * 3;
      const d = dstRow + x * 3;
      rgb[d] = bytes[s + 2]!;
      rgb[d + 1] = bytes[s + 1]!;
      rgb[d + 2] = bytes[s]!;
    }
  }
  return { width, height, rgb };
}

export async function imageSize(file: Blob): Promise<{ width: number; height: number }> {
  try {
    const bmp = await createImageBitmap(file);
    const out = { width: bmp.width, height: bmp.height };
    bmp.close();
    return out;
  } catch {
    const parsed = decodeBmp24(new Uint8Array(await file.arrayBuffer()));
    if (parsed) return { width: parsed.width, height: parsed.height };
    throw new ApiError(400, 'bad_image', 'That file is not an image FOLO can decode.', 'Use a JPEG, PNG, BMP or WebP.');
  }
}

/** Best-effort RGBA pixel decode for browser mock uploads (returns `null` when 2D canvas / bitmap decoding is unavailable). */
export async function tryDecodeRgba(file: Blob): Promise<{ width: number; height: number; rgba: Uint8ClampedArray } | null> {
  if (typeof createImageBitmap !== 'function') return null;
  if (typeof OffscreenCanvas === 'undefined' && typeof document === 'undefined') return null;
  try {
    const bmp = await createImageBitmap(file);
    try {
      const { width, height } = bmp;
      if (!(width > 0 && height > 0)) return null;
      const { ctx } = makeCanvas(width, height);
      ctx.drawImage(bmp, 0, 0);
      return { width, height, rgba: ctx.getImageData(0, 0, width, height).data };
    } finally { bmp.close(); }
  } catch {
    return null;
  }
}

function clampBox<T extends Scored>(b: T, W: number, H: number): T {
  const [x1, x2, y1, y2] = [clamp(b.x1, 0, W), clamp(b.x2, 0, W), clamp(b.y1, 0, H), clamp(b.y2, 0, H)];
  return { ...b, x1: r1(Math.min(x1, x2)), y1: r1(Math.min(y1, y2)), x2: r1(Math.max(x1, x2)), y2: r1(Math.max(y1, y2)), score: r4(b.score) };
}

export function predictBoxes(truth: Box[], W: number, H: number, quality: number, seed: number, classes: number): Scored[] {
  const [r, q, out] = [rng(seed), clamp(quality), [] as Scored[]];
  for (const t of truth) {
    if (r() > 0.25 + 0.75 * Math.min(1, q * 1.25)) continue;
    const [w, h, j] = [t.x2 - t.x1, t.y2 - t.y1, (1 - q) * 0.22];
    const d = () => (r() - 0.5) * 2 * j;
    const [nx1, ny1, nx2, ny2] = [t.x1 + w * d(), t.y1 + h * d(), t.x2 + w * d(), t.y2 + h * d()];
    const cls = r() < (1 - q) * 0.25 ? Math.floor(r() * classes) : t.class;
    out.push(clampBox({ class: cls, x1: nx1, y1: ny1, x2: nx2, y2: ny2, score: Math.min(0.99, 0.3 + 0.62 * q + (r() - 0.5) * 0.3) }, W, H));
  }
  const fps = Math.round((1 - q) * 4 * r() + r() * 1.5);
  for (let i = 0; i < fps; i++) {
    const w = range(r, W * 0.04, W * 0.2), h = w * range(r, 0.6, 1.5), x1 = range(r, 0, W - w), y1 = range(r, 0, H - h);
    out.push(clampBox({ class: Math.floor(r() * classes), x1, y1, x2: x1 + w, y2: y1 + h, score: range(r, 0.04, 0.42) }, W, H));
  }
  return out.sort((a, b) => b.score - a.score);
}

export function withDuplicates(boxes: Scored[], W: number, H: number, seed: number): Scored[] {
  const [r, out] = [rng(seed), [...boxes]];
  for (const b of boxes) {
    if (b.score < 0.3 || r() > 0.55) continue;
    const [w, h, j] = [b.x2 - b.x1, b.y2 - b.y1, () => (r() - 0.5) * 0.08];
    out.push(clampBox({ ...b, x1: b.x1 + w * j(), y1: b.y1 + h * j(), x2: b.x2 + w * j(), y2: b.y2 + h * j(), score: b.score * range(r, 0.45, 0.8) }, W, H));
  }
  return out.sort((a, b) => b.score - a.score);
}

export function inventBoxes(W: number, H: number, seed: number, classes: number): Scored[] {
  const r = rng(seed), n = 3 + Math.floor(r() * 6), out: Scored[] = [];
  for (let i = 0; i < n; i++) {
    const [w, h] = [range(r, W * 0.08, W * 0.35), range(r, H * 0.1, H * 0.45)];
    const [x1, y1] = [range(r, 0, W - w), range(r, 0, H - h)];
    out.push(clampBox({ class: Math.floor(r() * Math.min(classes, 12)), x1, y1, x2: x1 + w, y2: y1 + h, score: i < 3 ? range(r, 0.55, 0.96) : range(r, 0.05, 0.5) }, W, H));
  }
  return out.sort((a, b) => b.score - a.score);
}

type Canvas2D = HTMLCanvasElement | OffscreenCanvas;
export type Ctx2D = CanvasRenderingContext2D | OffscreenCanvasRenderingContext2D;
export function makeCanvas(w: number, h: number): { canvas: Canvas2D; ctx: Ctx2D } {
  const canvas = typeof OffscreenCanvas !== 'undefined' ? new OffscreenCanvas(w, h) : Object.assign(document.createElement('canvas'), { width: w, height: h });
  return { canvas, ctx: canvas.getContext('2d') as Ctx2D };
}
export const encodeJpeg = (canvas: Canvas2D, quality: number): Promise<Blob> =>
  'convertToBlob' in canvas ? canvas.convertToBlob({ type: 'image/jpeg', quality })
    : new Promise((resolve, reject) => canvas.toBlob((b) => (b ? resolve(b) : reject(new Error('toBlob failed'))), 'image/jpeg', quality));

type CachedUrl = { url: Promise<string>; viewers?: (AbortSignal | undefined)[] };

export class UrlCache {
  #map = new Map<string, CachedUrl>();
  constructor(private readonly max = 0) {}
  /** Share in-flight renders. A queued render is needed while any caller still wants the image. */
  get(
    key: string,
    make: (wanted: () => boolean, drop: () => void) => Promise<Blob>,
    signal?: AbortSignal,
  ): Promise<string> {
    if (signal?.aborted) return Promise.reject(new DOMException('Aborted', 'AbortError'));
    const hit = this.#map.get(key);
    if (hit) {
      hit.viewers?.push(signal);
      if (this.max > 0) { this.#map.delete(key); this.#map.set(key, hit); }
      return hit.url;
    }
    const viewers: CachedUrl['viewers'] = signal ? [signal] : undefined;
    const entry: CachedUrl = { url: undefined!, viewers };
    const drop = () => { if (this.#map.get(key) === entry) this.#map.delete(key); };
    const url = make(() => !viewers || viewers.some((s) => !s?.aborted), drop).then((b) => URL.createObjectURL(b));
    entry.url = url;
    this.#map.set(key, entry);
    url.then(() => { entry.viewers = undefined; }, drop);
    if (this.max > 0 && this.#map.size > this.max) {
      const [oldKey, old] = this.#map.entries().next().value as [string, CachedUrl];
      this.#map.delete(oldKey);
      void old.url.then((u) => setTimeout(() => URL.revokeObjectURL(u), 30_000), () => {});
    }
    return url;
  }
}

export class EventHub<H> {
  #subs = new Map<string, Set<H>>();
  subscribe(id: string, h: H): () => void {
    let set = this.#subs.get(id);
    if (!set) this.#subs.set(id, (set = new Set()));
    set.add(h);
    let closed = false;
    return () => { if (!closed) { closed = true; set.delete(h); if (set.size === 0 && this.#subs.get(id) === set) this.#subs.delete(id); } };
  }
  emit(id: string, fn: (h: H) => void) { for (const h of this.#subs.get(id) ?? []) fn(h); }
}
