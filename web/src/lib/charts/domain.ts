// Fitted y domains and tick spacing for charts: 3–5 nice ticks, stable per epoch, consistent across plot widths.

export interface Fit {
  domain: [number, number];
  /** Tick values inside the domain (niceDomain ends on top; unitDomain's top may sit slightly above). */
  ticks: number[];
  /** Decimals of the domain's tick step, kept consistent even when a short plot thins ticks. */
  decimals: number;
}

const MIN_GAP = 32;
/** Maximum linear y ticks drawn on a chart. */
export const MAX_TICKS = 5;
const MIN_TICKS = 3;
const MANTISSAS = [1, 2, 2.5, 5];
const UNIT_STEPS = [0.001, 0.002, 0.0025, 0.005, 0.01, 0.02, 0.025, 0.05, 0.1, 0.2, 0.25, 0.5];
const THIN = [1, 2, 5];

/** Below this top a 0–1 metric's axis is zoomed in and carries `UNIT_ZOOM_NOTE`. */
export const UNIT_ZOOM_BELOW = 0.25;
/** Y-axis caption of a zoomed 0–1 axis. */
export const UNIT_ZOOM_NOTE = 'Zoomed in · full scale 0–1';
/** Zoom thresholds and height for near-perfect precision-recall plots (`prDomain`). */
export const PR_ZOOM = { below: 0.95, above: 0.9, floor: 0.8, plotPx: 200 } as const;
/** Vertical headroom (px) reserved above the highest line end for direct labels. */
export const LABEL_ROW_PX = 24;
/** Share of comparison values a fitted floor may leave below it (`unitFitDomain`). */
export const FIT_BELOW = 0.3;
/** Maximum labels drawn on a log axis (1-2-5 values sit unevenly). */
export const MAX_LOG_TICKS = 6;

const FIT_HEADROOM = 0.02;
const FIT_MIN_FLOOR = 0.3;

/** Decimals a tick step needs: 0.25 -> 2, 0.2 -> 1, 5 -> 0. */
export function stepDecimals(step: number): number {
  if (!(step > 0) || !Number.isFinite(step)) return 0;
  const first = Math.max(0, -Math.floor(Math.log10(step)));
  for (let d = first; d <= first + 8; d++) {
    const x = step * 10 ** d;
    if (Math.abs(x - Math.round(x)) < 1e-6 * Math.max(1, Math.abs(x))) return d;
  }
  return first + 8;
}

function candidates(span: number): number[] {
  const e = Math.floor(Math.log10(span / MAX_TICKS)) - 1;
  const out: number[] = [];
  for (let k = e; k <= e + 2; k++) for (const m of MANTISSAS) out.push(+(m * 10 ** k).toPrecision(6));
  return out;
}

function thinTicks(all: number[], step: number, span: number, plotPx: number): number[] {
  const n = all.length;
  const every = THIN.find((k) => k < n && (plotPx * step * k) / span >= MIN_GAP);
  return every ? all.filter((_, k) => k % every === 0) : [all[0]!, all[n - 1]!];
}

function log125(lo: number, hi: number): number[] {
  if (!(lo > 0) || !Number.isFinite(hi) || !(hi >= lo)) return [];
  const out: number[] = [];
  for (let e = Math.floor(Math.log10(lo)); e <= Math.ceil(Math.log10(hi)); e++)
    for (const m of [1, 2, 5]) {
      const v = +(m * 10 ** e).toPrecision(6);
      if (v >= lo * (1 - 1e-9) && v <= hi * (1 + 1e-9)) out.push(v);
    }
  return out;
}

/** Zoomed [0.8, 1] PR axis when every curve stays above 0.9 before recall 0.95; else null. */
export function prDomain(curves: readonly (readonly { x: number; y: number }[])[]): Fit | null {
  let any = false;
  for (const c of curves)
    for (const p of c) {
      if (!(p.x < PR_ZOOM.below)) continue;
      if (!(p.y > PR_ZOOM.above)) return null;
      any = true;
    }
  return any ? { domain: [PR_ZOOM.floor, 1], ticks: [0.8, 0.85, 0.9, 0.95, 1], decimals: 2 } : null;
}

/** Top of a 0–1 axis: max + 5% headroom rounded up to 1/5 of its decade, capped at 1. */
export function unitTop(max: number): number {
  if (!Number.isFinite(max) || max <= 0) return 1;
  const h = max * 1.05;
  const q = 10 ** Math.floor(Math.log10(h)) / 5;
  return Math.min(1, +(Math.ceil(h / q - 1e-9) * q).toPrecision(6));
}

/** Raises `max` so the highest end leaves a label row (`LABEL_ROW_PX`) under the plot top. */
export function withLabelRow(max: number, plotPx: number): number {
  return !Number.isFinite(max) || max <= 0 || plotPx <= LABEL_ROW_PX * 2 ? max : max / (1 - LABEL_ROW_PX / plotPx);
}

/** Whether a fitted 0–1 axis is zoomed in (top below `UNIT_ZOOM_BELOW`). */
export const unitZoomed = (fit: Fit | null | undefined) => !!fit && fit.domain[1] < UNIT_ZOOM_BELOW - 1e-9;

/** Fitted 0–1 metric domain from 0 to `unitTop(max)` with 3–5 nice ticks thinned for short plots. */
export function unitDomain(max: number, plotPx: number): Fit {
  const top = unitTop(max);
  let best: { step: number; n: number } | null = null;
  for (const step of UNIT_STEPS) {
    const n = Math.floor(top / step + 1e-9) + 1;
    if (n >= MIN_TICKS && n <= MAX_TICKS && (!best || (n - 1) * step > (best.n - 1) * best.step + 1e-9)) best = { step, n };
  }
  if (!best) return { domain: [0, top], ticks: [0, top], decimals: stepDecimals(top) };
  const d = stepDecimals(best.step);
  const all = Array.from({ length: best.n }, (_, k) => +(k * best.step).toFixed(d));
  return { domain: [0, top], ticks: thinTicks(all, best.step, top, plotPx), decimals: d };
}

const floorGrid = (step: number) => (stepDecimals(step / 2) <= Math.max(2, stepDecimals(step)) ? step / 2 : step);

/** Fitted Compare 0–1 axis hugging the 30th-percentile floor (never above any line end) and max. */
export function unitFitDomain(values: readonly number[], ends: readonly number[], max: number, plotPx: number, labelRow = false): Fit {
  const fromZero = () => unitDomain(labelRow ? withLabelRow(max, plotPx) : max, plotPx);
  const sorted = values.filter(Number.isFinite).sort((a, b) => a - b);
  if (!sorted.length || !(max > 0)) return fromZero();
  let low = sorted[Math.floor(FIT_BELOW * (sorted.length - 1))]!;
  let endTop = -Infinity;
  for (const e of ends)
    if (Number.isFinite(e)) {
      low = Math.min(low, e);
      endTop = Math.max(endTop, e);
    }
  const r = labelRow && plotPx > LABEL_ROW_PX * 2 ? LABEL_ROW_PX / plotPx : 0;
  const h = FIT_HEADROOM;
  const want = low - (max - low) * h;
  if (!(want > max * FIT_MIN_FLOOR) || !(max > low)) return fromZero();
  type C = { step: number; lo: number; hi: number; n: number };
  let best: C | null = null;
  const onTick = (x: C) => Math.abs(x.lo / x.step - Math.round(x.lo / x.step)) < 1e-6;
  for (const step of UNIT_STEPS) {
    const grid = floorGrid(step);
    const half = step / 2;
    const lo = Math.floor(want / grid + 1e-9) * grid;
    const need = Math.max((max - h * lo) / (1 - h), r ? (endTop - r * lo) / (1 - r) : -Infinity);
    const hi = Math.min(1, Math.ceil(need / half - 1e-9) * half);
    const n = Math.floor(hi / step + 1e-9) - Math.ceil(lo / step - 1e-9) + 1;
    if (n < MIN_TICKS || n > MAX_TICKS) continue;
    const c = { step, lo, hi, n };
    const diff = best ? c.hi - c.lo - (best.hi - best.lo) : -1;
    if (!best || diff < -1e-9 || (Math.abs(diff) <= 1e-9 && (onTick(c) > onTick(best) || (onTick(c) === onTick(best) && step > best.step)))) best = c;
  }
  if (!best || best.lo < best.hi * FIT_MIN_FLOOR) return fromZero();
  const { step, n } = best;
  const d = stepDecimals(step);
  const lo = +best.lo.toFixed(stepDecimals(floorGrid(step)));
  const hi = +best.hi.toFixed(stepDecimals(step / 2));
  const first = Math.ceil(lo / step - 1e-9);
  const all = Array.from({ length: n }, (_, k) => +((first + k) * step).toFixed(d));
  return { domain: [lo, hi], ticks: thinTicks(all, step, hi - lo, plotPx), decimals: d };
}

/** Qualifier note for a fitted non-zero floor ("y from 0.40"), or null when starting at 0. */
export function fitFloorNote(fit: Fit | null | undefined, decimals = 2): string | null {
  const v = fitFloor(fit, decimals);
  return v === null ? null : `y from ${v}`;
}

/** Formatted fitted non-zero floor, or null when starting at 0. */
export function fitFloor(fit: Fit | null | undefined, decimals = 2): string | null {
  if (!fit || !(fit.domain[0] > 0)) return null;
  return fit.domain[0].toFixed(Math.max(decimals, fit.decimals, stepDecimals(fit.domain[0])));
}

/** Linear extent widened to 3–5 whole tick steps so the plot starts and ends on a gridline. */
export function niceDomain(lo: number, hi: number): Fit {
  if (!Number.isFinite(lo) || !Number.isFinite(hi)) return { domain: [0, 1], ticks: [0, 0.25, 0.5, 0.75, 1], decimals: 2 };
  if (hi <= lo) {
    const bump = Math.abs(lo) || 1;
    hi = Number.isFinite(lo + bump) ? lo + bump : lo;
  }
  const span = hi - lo;
  if (!(span > 0) || !Number.isFinite(span)) return { domain: [lo, hi], ticks: lo === hi ? [lo] : [lo, hi], decimals: 0 };
  type C = { a: number; b: number; step: number };
  let best: C | null = null;
  let loose: C | null = null;
  const width = (c: C) => (c.b - c.a) * c.step;
  for (const step of candidates(span)) {
    const a = Math.floor(lo / step + 1e-9);
    const b = Math.ceil(hi / step - 1e-9);
    const n = b - a + 1;
    if (n > MAX_TICKS || n < 2) continue;
    const c = { a, b, step };
    if (n >= MIN_TICKS && (!best || width(c) < width(best) - 1e-12)) best = c;
    if (!loose || width(c) < width(loose) - 1e-12) loose = c;
  }
  const f = best ?? loose;
  if (!f) return { domain: [lo, hi], ticks: [lo, hi], decimals: stepDecimals(span) };
  const d = stepDecimals(f.step);
  const t = Array.from({ length: f.b - f.a + 1 }, (_, k) => +((f.a + k) * f.step).toFixed(d));
  return { domain: [t[0]!, t[t.length - 1]!], ticks: t, decimals: d };
}

/** Ticks inside a fixed domain: smallest nice step yielding 3 to `max` (at most 5) ticks. */
export function capTicks(lo: number, hi: number, max = MAX_TICKS): number[] {
  if (!Number.isFinite(lo) || !Number.isFinite(hi)) return [];
  if (!(hi > lo)) return [lo];
  let fallback: number[] = [];
  for (const step of candidates(hi - lo)) {
    const d = stepDecimals(step);
    const t: number[] = [];
    for (let k = Math.ceil(lo / step - 1e-9); k * step <= hi + step * 1e-9; k++) t.push(+(k * step).toFixed(d));
    if (t.length <= max && t.length >= Math.min(MIN_TICKS, max)) return t;
    if (t.length <= max && t.length > fallback.length) fallback = t;
  }
  return fallback.length ? fallback : [lo, hi];
}

/** Log ticks: 1-2-5 values up to `MAX_LOG_TICKS`, else outer endpoints plus decades. */
export function logTicks(lo: number, hi: number): number[] {
  const all = log125(lo, hi);
  if (all.length <= MAX_LOG_TICKS) return all;
  const decades = all.filter((v) => Math.abs(Math.log10(v) - Math.round(Math.log10(v))) < 1e-6);
  const ends = (inner: number[]) => [...new Set([all[0]!, ...inner, all[all.length - 1]!])].sort((a, b) => a - b);
  let t = ends(decades);
  for (let k = 2; t.length > MAX_LOG_TICKS; k++) t = ends(decades.filter((_, i) => i % k === 0));
  return t;
}

/** Unlabelled 1-2-5 minor gridlines omitted by `logTicks`. */
export function logMinors(lo: number, hi: number): number[] {
  const labelled = new Set(logTicks(lo, hi));
  return labelled.size ? log125(lo, hi).filter((v) => !labelled.has(v)) : [];
}

/** Log domain snapped to the outer 1-2-5 values around [lo, hi]. */
export function logDomain(lo: number, hi: number): [number, number] {
  if (!Number.isFinite(lo) || !Number.isFinite(hi) || !(lo > 0) || !(hi > 0)) return [0.1, 1];
  const [min, max] = lo <= hi ? [lo, hi] : [hi, lo];
  const eMin = 10 ** Math.floor(Math.log10(min));
  const eMax = 10 ** Math.floor(Math.log10(max));
  const a = [5, 2, 1].map((m) => m * eMin).find((c) => c <= min * (1 + 1e-9)) ?? eMin;
  const b = [1, 2, 5, 10].map((m) => m * eMax).find((c) => c >= max * (1 - 1e-9)) ?? 10 * eMax;
  return b > a ? [a, b] : [a, a * 2];
}

export interface Held<T> {
  key: string;
  value: T;
}

/** Holds a fitted domain until `key` changes, widening immediately if new data exceeds it. */
export function holdDomain<T extends { domain: [number, number] }>(prev: Held<T> | null, key: string, next: T): Held<T> {
  if (!prev || prev.key !== key) return { key, value: next };
  const [a, b] = prev.value.domain;
  return next.domain[0] < a || next.domain[1] > b ? { key, value: next } : prev;
}
