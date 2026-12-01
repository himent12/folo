// Shared primitives for the in-browser mock: time, rounding, ids, pagination, box prediction/IoU, canvas encoding, and event/URL helpers.

import { ApiError } from '../client';
import type { Box, LabelAgentId, LabelUsage } from '../types';
import { hash, range, rng } from './rng';

export const SEC = 1000;
export const MIN = 60 * SEC;
export const HOUR = 60 * MIN;
export const DAY = 24 * HOUR;

export const clamp = (x: number, lo = 0, hi = 1) => Math.max(lo, Math.min(hi, x));
export const round = (x: number, d: number) => {
  const k = 10 ** d;
  return Math.round(x * k) / k;
};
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

export function pageSlice<T>(items: readonly T[], offset?: number, limit?: number, maxLimit = 1000): T[] {
  const off = Math.max(0, offset ?? 0);
  const lim = Math.max(0, Math.min(maxLimit, limit ?? 100));
  return items.slice(off, off + lim);
}

export const sliceLogs = <T>(lines: readonly T[], limit: number): T[] => lines.slice(-Math.max(1, Math.min(5000, Math.floor(limit))));

/** Fisher-Yates seeded permutation of `0..length-1`. */
export function seededOrder(length: number, seed: number): number[] {
  const r = rng(seed);
  const order = Array.from({ length }, (_, i) => i);
  for (let i = order.length - 1; i > 0; i--) {
    const j = Math.floor(r() * (i + 1));
    [order[i], order[j]] = [order[j]!, order[i]!];
  }
  return order;
}

/** Claude Code list prices per million tokens [input, output]; other agents report no cost. */
export const CLAUDE_PRICE: Record<string, [number, number]> = { sonnet: [3, 15], haiku: [1, 5], opus: [15, 75] };

export function claudeCost(agent: LabelAgentId, model: string | null, input: number, cached: number, output: number): number | null {
  const p = agent === 'claude' ? CLAUDE_PRICE[model ?? 'haiku'] : undefined;
  return p ? round(((input - cached) * p[0] + cached * p[0] * 0.1 + output * p[1]) / 1e6, 6) : null;
}

const REASONING_TOKENS: Record<string, number> = { low: 0, medium: 260, high: 820 };

/** Token and cost usage for mock labeling or benchmark agent calls. */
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

// ---------- boxes, IoU & predictions ----------

export type Scored = Box & { score: number };

export function iou(a: Box, b: Box): number {
  const ix = Math.max(0, Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1));
  const iy = Math.max(0, Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1));
  const inter = ix * iy;
  const ua = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter;
  return ua > 0 ? inter / ua : 0;
}

/** Greedy per-class matching at IoU >= 0.5 (predictions already sorted by descending score). */
export function matchDetections(truths: readonly Box[], preds: readonly Box[]): { right: number; ious: number; matched: number } {
  const used = new Set<Box>();
  let right = 0;
  let ious = 0;
  for (const d of preds) {
    let hit: Box | null = null;
    let best = 0.5;
    for (const t of truths) {
      if (t.class !== d.class || used.has(t)) continue;
      const v = iou(t, d);
      if (v >= best) {
        best = v;
        hit = t;
      }
    }
    if (hit) {
      used.add(hit);
      right++;
      ious += best;
    }
  }
  return { right, ious, matched: used.size };
}

export async function imageSize(file: Blob): Promise<{ width: number; height: number }> {
  try {
    const bmp = await createImageBitmap(file);
    const out = { width: bmp.width, height: bmp.height };
    bmp.close();
    return out;
  } catch {
    throw new ApiError(400, 'bad_image', 'That file is not an image FOLO can decode.', 'Use a JPEG, PNG, BMP or WebP.');
  }
}

function clampBox<T extends Scored>(b: T, W: number, H: number): T {
  const x1 = clamp(b.x1, 0, W);
  const x2 = clamp(b.x2, 0, W);
  const y1 = clamp(b.y1, 0, H);
  const y2 = clamp(b.y2, 0, H);
  return { ...b, x1: r1(Math.min(x1, x2)), y1: r1(Math.min(y1, y2)), x2: r1(Math.max(x1, x2)), y2: r1(Math.max(y1, y2)), score: r4(b.score) };
}

/** Predictions for an image with known ground truth: misses, jitter, confusions and low-score false positives. */
export function predictBoxes(truth: Box[], W: number, H: number, quality: number, seed: number, classes: number): Scored[] {
  const r = rng(seed);
  const q = clamp(quality);
  const out: Scored[] = [];
  for (const t of truth) {
    if (r() > 0.25 + 0.75 * Math.min(1, q * 1.25)) continue;
    const w = t.x2 - t.x1;
    const h = t.y2 - t.y1;
    const j = (1 - q) * 0.22;
    const nx1 = t.x1 + w * j * (r() - 0.5) * 2;
    const ny1 = t.y1 + h * j * (r() - 0.5) * 2;
    const nx2 = t.x2 + w * j * (r() - 0.5) * 2;
    const ny2 = t.y2 + h * j * (r() - 0.5) * 2;
    const cls = r() < (1 - q) * 0.25 ? Math.floor(r() * classes) : t.class;
    out.push(clampBox({ class: cls, x1: nx1, y1: ny1, x2: nx2, y2: ny2, score: Math.min(0.99, 0.3 + 0.62 * q + (r() - 0.5) * 0.3) }, W, H));
  }
  const fps = Math.round((1 - q) * 4 * r() + r() * 1.5);
  for (let i = 0; i < fps; i++) {
    const w = range(r, W * 0.04, W * 0.2);
    const h = w * range(r, 0.6, 1.5);
    const x1 = range(r, 0, W - w);
    const y1 = range(r, 0, H - h);
    out.push(clampBox({ class: Math.floor(r() * classes), x1, y1, x2: x1 + w, y2: y1 + h, score: range(r, 0.04, 0.42) }, W, H));
  }
  return out.sort((a, b) => b.score - a.score);
}

/** Adds lower-scored, slightly shifted copies of some boxes (IoU ≈ 0.75–0.9 with the original). */
export function withDuplicates(boxes: Scored[], W: number, H: number, seed: number): Scored[] {
  const r = rng(seed);
  const out = [...boxes];
  for (const b of boxes) {
    if (b.score < 0.3 || r() > 0.55) continue;
    const w = b.x2 - b.x1;
    const h = b.y2 - b.y1;
    const j = () => (r() - 0.5) * 0.08;
    out.push(clampBox({ ...b, x1: b.x1 + w * j(), y1: b.y1 + h * j(), x2: b.x2 + w * j(), y2: b.y2 + h * j(), score: b.score * range(r, 0.45, 0.8) }, W, H));
  }
  return out.sort((a, b) => b.score - a.score);
}

/** Plausible boxes for an uploaded image the mock knows nothing about. */
export function inventBoxes(W: number, H: number, seed: number, classes: number): Scored[] {
  const r = rng(seed);
  const n = 3 + Math.floor(r() * 6);
  const out: Scored[] = [];
  for (let i = 0; i < n; i++) {
    const w = range(r, W * 0.08, W * 0.35);
    const h = range(r, H * 0.1, H * 0.45);
    const x1 = range(r, 0, W - w);
    const y1 = range(r, 0, H - h);
    out.push(clampBox({ class: Math.floor(r() * Math.min(classes, 12)), x1, y1, x2: x1 + w, y2: y1 + h, score: i < 3 ? range(r, 0.55, 0.96) : range(r, 0.05, 0.5) }, W, H));
  }
  return out.sort((a, b) => b.score - a.score);
}

// ---------- canvas, blob URL cache & event hub ----------

export type Canvas2D = HTMLCanvasElement | OffscreenCanvas;
export type Ctx2D = CanvasRenderingContext2D | OffscreenCanvasRenderingContext2D;

export function makeCanvas(w: number, h: number): { canvas: Canvas2D; ctx: Ctx2D } {
  if (typeof OffscreenCanvas !== 'undefined') {
    const canvas = new OffscreenCanvas(w, h);
    return { canvas, ctx: canvas.getContext('2d') as OffscreenCanvasRenderingContext2D };
  }
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  return { canvas, ctx: canvas.getContext('2d') as CanvasRenderingContext2D };
}

export function encodeJpeg(canvas: Canvas2D, quality: number): Promise<Blob> {
  if ('convertToBlob' in canvas) return canvas.convertToBlob({ type: 'image/jpeg', quality });
  return new Promise((resolve, reject) => canvas.toBlob((b) => (b ? resolve(b) : reject(new Error('toBlob failed'))), 'image/jpeg', quality));
}

/** Bounded LRU cache of object URLs; evicted entries are revoked after a 30 s grace window. */
export class UrlCache {
  #map = new Map<string, Promise<string>>();
  constructor(private readonly max = 0) {}

  get(key: string, make: () => Promise<Blob>): Promise<string> {
    const hit = this.#map.get(key);
    if (hit) {
      if (this.max > 0) {
        this.#map.delete(key);
        this.#map.set(key, hit);
      }
      return hit;
    }
    const p = make().then((b) => URL.createObjectURL(b));
    this.#map.set(key, p);
    p.catch(() => {
      if (this.#map.get(key) === p) this.#map.delete(key);
    });
    if (this.max > 0 && this.#map.size > this.max) {
      const [oldKey, old] = this.#map.entries().next().value as [string, Promise<string>];
      this.#map.delete(oldKey);
      void old.then((u) => setTimeout(() => URL.revokeObjectURL(u), 30_000), () => {});
    }
    return p;
  }
}

/** Per-resource event subscriber registry used by mock SSE streams. */
export class EventHub<H> {
  #subs = new Map<string, Set<H>>();

  subscribe(id: string, h: H): () => void {
    let set = this.#subs.get(id);
    if (!set) this.#subs.set(id, (set = new Set()));
    set.add(h);
    let closed = false;
    return () => {
      if (closed) return;
      closed = true;
      set.delete(h);
      if (set.size === 0 && this.#subs.get(id) === set) this.#subs.delete(id);
    };
  }

  emit(id: string, fn: (h: H) => void) {
    for (const h of this.#subs.get(id) ?? []) fn(h);
  }
}
