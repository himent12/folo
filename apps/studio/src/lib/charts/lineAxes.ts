// Line-chart series types/ink/paint-order/end-marks, incremental grown-series downsampling, memoised SVG paths, axis extents, ticks, margins, and end-label layout.
import { area as d3area, curveLinear, curveMonotoneX, line as d3line } from 'd3-shape';
import { downsample, ticks as niceTicks, type Pt } from './downsample';
import { capTicks, logTicks, MAX_TICKS, stepDecimals } from './domain';
import { KEY_W, LABEL_GAP, labelWidth, leaderOf, type memoPlaceEndLabels } from './endLabels';

const BITS = 5, BLOCK = 1 << BITS;
const continues = (points: readonly Pt[], n: number, first: Pt | undefined, last: Pt | undefined) =>
  points.length >= n && (n === 0 || (points[0] === first && points[n - 1] === last));
const drawn = (p: Pt, positive: boolean) => Number.isFinite(p.x) && Number.isFinite(p.y) && (!positive || p.y > 0);
interface Buckets { n: number; to: Int32Array; min: Int32Array; max: Int32Array }
const newBuckets = (n: number): Buckets => ({ n, to: new Int32Array(n), min: new Int32Array(n), max: new Int32Array(n) });

class Blocks {
  #n = 0; readonly lo: number[] = []; readonly hi: number[] = []; readonly min: number[] = []; readonly max: number[] = [];
  extend(points: readonly Pt[], positive: boolean): void {
    for (let i = this.#n; i < points.length; ) {
      const b = i >> BITS, end = Math.min(points.length, (b + 1) << BITS);
      let lo = this.lo[b] ?? Infinity, hi = this.hi[b] ?? -Infinity, min = this.min[b] ?? -1, max = this.max[b] ?? -1;
      for (; i < end; i++) { const p = points[i]!; if (!drawn(p, positive)) continue; if (p.y < lo) { lo = p.y; min = i; } if (p.y > hi) { hi = p.y; max = i; } }
      this.lo[b] = lo; this.hi[b] = hi; this.min[b] = min; this.max[b] = max;
    }
    this.#n = points.length;
  }
}

class Extrema {
  readonly #positive: boolean; #n = 0; #first: Pt | undefined; #last: Pt | undefined;
  #gaps: number[] = []; #end = -1; #buckets: Buckets | null = null; #blocks: Blocks | null = null;
  constructor(positive: boolean) { this.#positive = positive; }
  #read(points: readonly Pt[], n: number): Buckets {
    const positive = this.#positive, out = newBuckets(n), gaps: number[] = [], total = points.length, size = total / n;
    let last = -1;
    for (let b = 0, i = 0; b < n; b++) {
      const end = b === n - 1 ? total : Math.floor((b + 1) * size);
      let min = -1, max = -1, lo = Infinity, hi = -Infinity;
      for (; i < end; i++) {
        const p = points[i]!; if (!drawn(p, positive)) { gaps.push(i); continue; }
        if (p.y < lo) { lo = p.y; min = i; } if (p.y > hi) { hi = p.y; max = i; } last = i;
      }
      out.to[b] = end; out.min[b] = min; out.max[b] = max;
    }
    this.#gaps = gaps; this.#end = last; this.#blocks = null; return out;
  }
  #update(points: readonly Pt[], n: number): Buckets {
    const positive = this.#positive, total = points.length, size = total / n, known = this.#buckets?.n === n, out = known ? this.#buckets! : newBuckets(n);
    let blocks = this.#blocks; blocks?.extend(points, positive);
    for (let i = this.#n; i < total; i++) if (drawn(points[i]!, positive)) this.#end = i; else this.#gaps.push(i);
    for (let b = 0, start = 0, knownStart = 0; b < n; b++) {
      const end = b === n - 1 ? total : Math.floor((b + 1) * size), knownEnd = out.to[b]!;
      let min = out.min[b]!, max = out.max[b]!, i = knownEnd;
      if (!known || start < knownStart || start > knownEnd || end < knownEnd || (min >= 0 && (min < start || max < start))) { min = max = -1; i = start; }
      let lo = min < 0 ? Infinity : points[min]!.y, hi = max < 0 ? -Infinity : points[max]!.y;
      while (i < end) {
        if ((i & (BLOCK - 1)) === 0 && i + BLOCK <= end) {
          const k = i >> BITS;
          if (!blocks) (blocks = this.#blocks = new Blocks()).extend(points, positive);
          if (blocks.lo[k]! < lo) { lo = blocks.lo[k]!; min = blocks.min[k]!; }
          if (blocks.hi[k]! > hi) { hi = blocks.hi[k]!; max = blocks.max[k]!; }
          i += BLOCK; continue;
        }
        const p = points[i]!;
        if (drawn(p, positive)) { if (p.y < lo) { lo = p.y; min = i; } if (p.y > hi) { hi = p.y; max = i; } }
        i++;
      }
      knownStart = knownEnd; start = out.to[b] = end; out.min[b] = min; out.max[b] = max;
    }
    return out;
  }
  #gapBefore(i: number): number {
    const g = this.#gaps; let lo = 0, hi = g.length;
    while (lo < hi) { const mid = (lo + hi) >> 1; if (g[mid]! < i) lo = mid + 1; else hi = mid; }
    return lo > 0 ? g[lo - 1]! : -1;
  }
  sample(points: Pt[], buckets: number): Pt[] {
    if (points.length <= buckets * 2 || buckets < 2) return points;
    const grew = this.#n > 0 && continues(points, this.#n, this.#first, this.#last);
    const { min: mins, max: maxs } = (this.#buckets = grew ? this.#update(points, buckets) : this.#read(points, buckets));
    this.#n = points.length; this.#first = points[0]; this.#last = points[this.#n - 1];
    const out: Pt[] = []; let emittedGap = -1;
    const emit = (i: number) => { const prev = this.#gapBefore(i); if (out.length && prev !== emittedGap) out.push(points[prev]!); out.push(points[i]!); emittedGap = prev; };
    for (let b = 0; b < buckets; b++) { const min = mins[b]!, max = maxs[b]!; if (min < 0) continue; if (max < min) emit(max); emit(min); if (max > min) emit(max); }
    if (this.#end >= 0 && out.at(-1) !== points[this.#end]) emit(this.#end);
    return out;
  }
}

interface Grown { extrema: [Extrema?, Extrema?]; n: number; first: Pt | undefined; last: Pt | undefined; finiteX: boolean }
const grown = new WeakMap<Pt[], Grown>();
const summaryOf = (points: Pt[]): Grown => { let g = grown.get(points); if (!g) grown.set(points, (g = { extrema: [], n: 0, first: undefined, last: undefined, finiteX: true })); return g; };
/** Incremental `downsample` for append-only point lists, breaking on non-finite (or non-positive on log) points. */
export const sampleGrown = (points: Pt[], buckets: number, positive: boolean): Pt[] =>
  (summaryOf(points).extrema[positive ? 1 : 0] ??= new Extrema(positive)).sample(points, buckets);
/** Whether every x of an append-only point list is finite. */
export function finiteXGrown(points: Pt[]): boolean {
  const g = summaryOf(points);
  if (!continues(points, g.n, g.first, g.last)) (g.n = 0, g.finiteX = true);
  for (let i = g.n; g.finiteX && i < points.length; i++) g.finiteX = Number.isFinite(points[i]!.x);
  g.n = points.length; g.first = points[0]; g.last = points[g.n - 1];
  return g.finiteX;
}

const FRACTIONS = Array.from({ length: 1000 }, (_, i) => (i ? `.${String(i).padStart(3, '0').replace(/0+$/, '')}` : ''));
/** Formats `v` to at most three decimals matching `String(Math.round(v * 1000) / 1000)`. */
export function coordText(v: number): string {
  const r = Math.round(v * 1000);
  if (!(r > -2147483648 && r < 2147483648)) return String(r / 1000);
  const a = r < 0 ? -r : r, whole = (a / 1000) | 0, text = whole + FRACTIONS[a - whole * 1000]!;
  return r < 0 ? `-${text}` : text;
}
/** d3-compatible straight-segment SVG path string with gap breaks and single-point closing caps. */
export function linePath(points: readonly Pt[], defined: (p: Pt) => boolean, x: (v: number) => number, y: (v: number) => number): string | null {
  let d = '', run = 0;
  for (let i = 0; i < points.length; i++) {
    const p = points[i]!;
    if (!defined(p)) { if (run === 1) d += 'Z'; run = 0; continue; }
    d += (run++ ? 'L' : 'M') + coordText(x(p.x)) + ',' + coordText(y(p.y));
  }
  return (run === 1 ? `${d}Z` : d) || null;
}

interface Margin { top: number; right: number; bottom: number; left: number }
/** Scale mapping data values to SVG pixel coordinates. */
export type Scale = (v: number) => number;
type EndKind = 'live' | 'stopped' | 'failed' | undefined;
type Pattern = 'dash' | 'dot' | 'dashdot';
export interface Series {
  id: string; label: string; color: string; points: Pt[];
  dashed?: boolean; pattern?: Pattern; area?: boolean; thin?: boolean; ghost?: boolean;
  context?: boolean; emphasis?: boolean; front?: boolean; endLabel?: string | false;
  end?: 'live' | 'stopped' | 'failed'; lower?: Pt[]; rev?: number; bounds?: { lo: number; hi: number }; grows?: boolean;
}
export interface Marker { x: number; y: number; label: string; quiet?: boolean; pulse?: number; focus?: number }
export interface XMark { x: number; label: string }
export interface Future { x: number; label?: string }
interface EndAt { id: string; end: EndKind; x: number; y: number; r: number }
interface Layered { points: readonly { x: number }[]; ghost?: boolean; context?: boolean; emphasis?: boolean; front?: boolean; dashed?: boolean; pattern?: Pattern; end?: 'live' | 'stopped' | 'failed' }

const LEAD = 14, GUTTER_MAX = 196;
export const MERGE_PX = 2, BEST_R = 5.25, LIVE_GROW = 1, LIVE_INK = 'var(--accent-line)';
const SERIES_TOKEN = /^var\(--chart-(?:fill-)?([1-6])\)$/, SERIES_HUE = /^var\(--chart-(?:(?:fill-|text-)?[1-6]|context)\)$/;
const PATTERNS = { dash: [6, 3], dot: [0.01, 4.5], dashdot: [7, 3, 0.01, 3] } as const;
const SWATCH = { dash: [3, 4], dot: [0.01, 4.5], dashdot: [4, 3.5, 0.01, 3.5] } as const;

/** Returns `--chart-text-N` for a series colour token, or `color` unchanged. */
export const seriesText = (color: string): string => { const m = SERIES_TOKEN.exec(color.trim()); return m ? `var(--chart-text-${m[1]})` : color; };
/** Back-to-front paint order: context/ghost, ordinary (solid -> patterned -> ended, shorter last), front, emphasised. */
export function paintOrder<T>(items: readonly T[], of: (t: T) => Layered): T[] {
  const layer = (s: Layered) => s.ghost || s.context ? 0 : s.emphasis ? 6 : s.front ? 5 : 1 + (s.pattern || s.dashed ? 1 : 0) + (s.end === 'failed' || s.end === 'stopped' ? 2 : 0);
  const endX = (s: Layered) => s.points.at(-1)?.x ?? -Infinity;
  return items.map((t, i) => ({ t, i, s: of(t), l: layer(of(t)) })).sort((a, b) => a.l - b.l || (a.l >= 1 && a.l <= 4 ? endX(b.s) - endX(a.s) : 0) || a.i - b.i).map((o) => o.t);
}
/** For each marker (px), returns the nearest end-mark id within `within` px edge-to-edge, else null. */
export function mergedEnds(markers: readonly { x: number; y: number }[], ends: readonly EndAt[], within = MERGE_PX): (string | null)[] {
  return markers.map((m) => {
    let best: string | null = null, d = within;
    for (const e of ends) { const k = Math.hypot(e.x - m.x, e.y - m.y) - BEST_R - e.r; if (k < d) (d = k, best = e.id); }
    return best;
  });
}
/** End-mark ink: lime when live, danger red for failed ink lines, otherwise the line's own hue. */
export const endMarkInk = (end: EndKind, line: string): string => end === 'live' ? LIVE_INK : end === 'failed' && !SERIES_HUE.test(line.trim()) ? 'var(--danger-text)' : line;
const endText = (s: Series) => (s.ghost || s.context || s.endLabel === false ? null : (s.endLabel ?? s.label));
const endShown = (s: Series) => { const t = endText(s); if (t === null) return null; const name = t.length > 18 ? `${t.slice(0, 17)}…` : t; return s.end ? `${name} · ${s.end}` : name; };
export const patternOf = (s: { pattern?: Pattern; dashed?: boolean }) => s.pattern ?? (s.dashed ? 'dash' : null);
/** Series ink: patterned series use their 4.5:1 text token so dashes/dots stay legible in light themes. */
export const inkOf = (s: { color: string; pattern?: Pattern; dashed?: boolean }) => (patternOf(s) ? seriesText(s.color) : s.color);
/** SVG `stroke-dasharray` for a series, optionally scaled by `k` when highlighted. */
export const dashOf = (s: { pattern?: Pattern; dashed?: boolean }, k = 1): string | undefined => { const p = patternOf(s); return p ? (k === 1 ? PATTERNS[p].join(' ') : PATTERNS[p].map((v) => +(v * k).toFixed(3)).join(' ')) : undefined; };
export const swatchDash = (s: Series) => { const p = patternOf(s); return p ? SWATCH[p].join(' ') : undefined; };
/** Last finite y value in `s`, or null. */
export const latest = (s: Series) => { for (let i = s.points.length - 1; i >= 0; i--) if (Number.isFinite(s.points[i]!.y)) return s.points[i]!.y; return null; };

/** Per-series summary (latest, min, max) for screen-reader tables, using O(1) `s.bounds` when present. */
export function seriesSummary(keyed: Series[]) {
  return keyed.map((s) => {
    const last = latest(s);
    if (s.bounds) return { s, last, lo: Number.isFinite(s.bounds.lo) ? s.bounds.lo : null, hi: Number.isFinite(s.bounds.hi) ? s.bounds.hi : null };
    let lo = Infinity, hi = -Infinity;
    for (const p of s.points) if (Number.isFinite(p.y)) (p.y < lo && (lo = p.y), p.y > hi && (hi = p.y));
    return { s, last, lo: Number.isFinite(lo) ? lo : null, hi: Number.isFinite(hi) ? hi : null };
  });
}
/** Stroke width (px) matching LineChart's `.line` modifiers. */
export function strokeWidth(s: Series, receding: boolean, highlight: string | null, light: boolean): number {
  if (s.ghost || s.context || s.thin) return 1;
  const p = patternOf(s);
  if (receding && s.id === highlight) return p === 'dot' ? 3.5 : 3;
  if (receding) return p === 'dot' ? 1.75 : 1;
  if (s.emphasis || (highlight !== null && s.id === highlight)) return p === 'dot' ? 3.25 : 2.75;
  return p === 'dot' ? 2.25 : p ? (light ? 2 : 1.5) : 1.75;
}

const okLinear = (p: Pt) => Number.isFinite(p.x) && Number.isFinite(p.y), okLog = (p: Pt) => okLinear(p) && p.y > 0;
const sampleOf = (s: Series, buckets: number, yLog: boolean): Pt[] =>
  s.grows ? sampleGrown(s.points, buckets, yLog) : downsample(s.points, buckets, yLog ? okLog : okLinear);

/** Builds downsampled line/area/band SVG path strings for each visible series. */
export function pathsOf(visible: Series[], curve: 'linear' | 'monotone', width: number, margin: Margin, height: number, x: Scale, y: Scale, yLog: boolean, sample = sampleOf) {
  const c = curve === 'monotone' ? curveMonotoneX : curveLinear, buckets = Math.max(32, Math.floor((width - margin.left - margin.right) / 1.5)), ok = yLog ? okLog : okLinear;
  const ln = d3line<Pt>().defined(ok).x((p) => x(p.x)).y((p) => y(p.y)).curve(c);
  const ar = d3area<Pt>().defined(ok).x((p) => x(p.x)).y0(height - margin.bottom).y1((p) => y(p.y)).curve(c);
  return visible.map((s) => {
    if (s.lower) {
      const lo = s.lower, zipped = s.points.map((p, i) => ({ x: p.x, y: p.y, y0: lo[i]?.y ?? p.y }));
      const band = d3area<{ x: number; y: number; y0: number }>().defined((p) => Number.isFinite(p.x) && Number.isFinite(p.y) && Number.isFinite(p.y0) && (!yLog || (p.y > 0 && p.y0 > 0))).x((p) => x(p.x)).y0((p) => y(p.y0)).y1((p) => y(p.y)).curve(c);
      return { s, d: '', a: '', b: band(zipped) ?? '' };
    }
    const pts = sample(s, buckets, yLog), sampled = curve === 'linear' && pts !== s.points ? pts : undefined;
    return { s, d: (curve === 'linear' ? linePath(pts, ok, x, y) : ln(pts)) ?? '', a: s.area ? (ar(pts) ?? '') : '', b: '', sampled };
  });
}

function samePoints(a: readonly Pt[] | undefined, b: readonly Pt[] | undefined): boolean {
  if (a === b) return true;
  if (!a || !b || a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (!Object.is(a[i]!.x, b[i]!.x) || !Object.is(a[i]!.y, b[i]!.y)) return false;
  return true;
}
type PointStamp = { arr: Pt[] | undefined; len: number; first: Pt | undefined; last: Pt | undefined };
const stampOf = (arr: Pt[] | undefined): PointStamp => ({ arr, len: arr?.length ?? 0, first: arr?.[0], last: arr?.[arr.length - 1] });
const sameStamped = (cur: Pt[] | undefined, prev: PointStamp) =>
  !(prev.arr && (prev.arr.length !== prev.len || prev.arr[0] !== prev.first || prev.arr[prev.arr.length - 1] !== prev.last)) && (cur === prev.arr || samePoints(cur, prev.arr));

/** Per-series memoised `pathsOf` with `{ stats: { built, reused } }` telemetry. A new scale alone keeps the sampled points of a series with `grows` or `rev`. */
export function memoPathsOf() {
  type Paths = ReturnType<typeof pathsOf>;
  type Entry = { points: PointStamp; lower: PointStamp; rev: number | undefined; area: boolean; out: Paths[number] };
  type Sampled = { points: PointStamp; rev: number | undefined; buckets: number; yLog: boolean; out: Pt[] };
  let geo: unknown[] = [], cache = new Map<string, Entry>(), samples = new Map<string, Sampled>();
  const stats = { built: 0, reused: 0 };
  const sample = (s: Series, buckets: number, yLog: boolean): Pt[] => {
    if (!s.grows && s.rev === undefined) return sampleOf(s, buckets, yLog);
    const hit = samples.get(s.id);
    if (hit && hit.buckets === buckets && hit.yLog === yLog && hit.rev === s.rev && hit.points.arr === s.points && sameStamped(s.points, hit.points)) return hit.out;
    const out = sampleOf(s, buckets, yLog); samples.set(s.id, { points: stampOf(s.points), rev: s.rev, buckets, yLog, out }); return out;
  };
  function paths(visible: Series[], curve: 'linear' | 'monotone', width: number, margin: Margin, height: number, x: Scale, y: Scale, yLog: boolean): Paths {
    const key = [curve, width, margin.top, margin.right, margin.bottom, margin.left, height, x, y, yLog];
    if (key.length !== geo.length || key.some((v, i) => v !== geo[i])) (cache = new Map(), geo = key);
    const next = new Map<string, Entry>();
    const out = visible.map((s) => {
      const hit = cache.get(s.id), reused = hit && !!s.area === hit.area && hit.rev === s.rev && sameStamped(s.points, hit.points) && sameStamped(s.lower, hit.lower);
      const o = reused ? (stats.reused++, { ...hit.out, s }) : (stats.built++, pathsOf([s], curve, width, margin, height, x, y, yLog, sample)[0]!);
      next.set(s.id, { points: stampOf(s.points), lower: stampOf(s.lower), rev: s.rev, area: !!s.area, out: o });
      return o;
    });
    cache = next;
    for (const id of samples.keys()) if (!next.has(id)) samples.delete(id);
    return out;
  }
  return Object.assign(paths, { stats });
}

/** Matches each best marker to a nearby end mark so overlapping marks render as one concentric ring. */
export function mergesOf(endDots: boolean, hasData: boolean, markers: Marker[], keyed: Series[], x: Scale, y: Scale, xExtent: [number, number]): (string | null)[] {
  if (!endDots || !hasData) return markers.map(() => null);
  const ends = keyed.flatMap((s) => { const p = s.points[s.points.length - 1], py = p && Number.isFinite(p.y) ? y(p.y) : NaN; return p && Number.isFinite(py) ? [{ id: s.id, end: s.end, x: x(p.x), y: py, r: (s.end === 'live' ? 3 + LIVE_GROW : 3) + 0.75 }] : []; });
  return mergedEnds(markers.map((m) => { const my = m.x >= xExtent[0] && m.x <= xExtent[1] && Number.isFinite(m.y) ? y(m.y) : NaN; return Number.isFinite(my) ? { x: x(m.x), y: my } : { x: -1e9, y: -1e9 }; }), ends);
}
/** X extent from explicit domain or finite series bounds. */
export function xExtentOf(xDomain: [number, number] | undefined, visible: Series[]): [number, number] {
  if (xDomain && Number.isFinite(xDomain[0]) && Number.isFinite(xDomain[1])) return xDomain;
  let lo = Infinity, hi = -Infinity;
  for (const s of visible) for (const p of s.points) if (Number.isFinite(p.x)) (p.x < lo && (lo = p.x), p.x > hi && (hi = p.x));
  return !Number.isFinite(lo) ? [0, 1] : lo === hi ? [lo - 1, hi + 1] : [lo, hi];
}
/** Y extent from explicit domain or padded finite values (positive-only on log scale). */
export function yExtentOf(yDomain: [number, number] | undefined, visible: Series[], yLog: boolean): [number, number] {
  if (yDomain) return yDomain;
  let lo = Infinity, hi = -Infinity;
  for (const s of visible) for (const p of s.points) if (Number.isFinite(p.x) && Number.isFinite(p.y) && (!yLog || p.y > 0)) (p.y < lo && (lo = p.y), p.y > hi && (hi = p.y));
  if (!Number.isFinite(lo)) return yLog ? [0.1, 1] : [0, 1];
  if (yLog) return [lo * 0.9, hi * 1.1];
  const pad = (hi - lo) * 0.08 || Math.abs(hi) * 0.1 || 1;
  return [lo >= 0 && lo - pad < 0 ? 0 : lo - pad, hi + pad];
}
/** Y ticks within `yExtent` (explicit, log 1-2-5, or capped linear nice steps). */
export const yTicksOf = (yTickProp: number[] | undefined, yExtent: [number, number], yLog: boolean, yTicks: number): number[] =>
  yTickProp ? yTickProp.filter((t) => t >= yExtent[0] - 1e-9 && t <= yExtent[1] + 1e-9) : yLog ? logTicks(yExtent[0], yExtent[1]) : capTicks(yExtent[0], yExtent[1], Math.min(yTicks, MAX_TICKS));
/** Default y tick formatter derived from explicit decimals, log precision, or tick step. */
export function yFormatOf(yFormatProp: ((y: number) => string) | undefined, yLog: boolean, yTickValues: number[], yDecimals: number | undefined): (v: number) => string {
  if (yFormatProp) return yFormatProp;
  if (yLog) return (v: number) => String(+v.toPrecision(3));
  const step = yTickValues.length > 1 ? Math.abs(yTickValues[1]! - yTickValues[0]!) : 1, d = Math.min(6, yDecimals ?? stepDecimals(step));
  return (v: number) => v.toFixed(d);
}
/** Plot margins accounting for y ticks, captions, header band, and direct end-label gutter. */
export function marginOf(yTickValues: number[], yFormat: (v: number) => string, xExtent: [number, number], series: Series[], textWidth: (t: string) => number, showEnds: boolean, yLabel: string | undefined, capInPlot: boolean, band: boolean, xLabel: string | undefined): Margin {
  const longest = Math.max(...yTickValues.map((v) => yFormat(v).length), 1);
  const widest = Math.max(0, ...series.map((s) => { const t = endShown(s); return t === null ? 0 : textWidth(t) + ((s.points.at(-1)?.x ?? Infinity) < xExtent[1] ? KEY_W : 0); }));
  return { top: (yLabel && !capInPlot) || band ? 24 : 8, right: 12 + (showEnds ? Math.min(GUTTER_MAX, widest + 6) + LEAD - 6 : 0), bottom: xLabel ? 36 : 22, left: Math.ceil(longest * 7) + 14 };
}
/** True when a linear y-axis caption fits inside the headroom above the highest y tick. */
export function capInPlotOf(yLabel: string | undefined, band: boolean, yLog: boolean, yTickValues: number[], yExtent: [number, number], height: number, xLabel: string | undefined): boolean {
  if (!yLabel || band || yLog || !yTickValues.length) return false;
  const span = yExtent[1] - yExtent[0];
  return span > 0 && ((yExtent[1] - Math.max(...yTickValues)) / span) * (height - 8 - (xLabel ? 36 : 22)) >= 16;
}
/** X ticks: integer steps when `xInteger` fits, else nice ticks landing on fixed domains when possible. */
export function xTicksOf(width: number, xTicks: number, xExtent: [number, number], xInteger: boolean, xDomain: [number, number] | undefined): number[] {
  const want = Math.max(2, Math.min(xTicks, Math.floor(width / 70))), [lo, hi] = xExtent;
  if (xInteger && hi - lo <= want) { const out: number[] = []; for (let v = Math.ceil(lo); v <= Math.floor(hi); v++) out.push(v); if (out.length >= 2) return out; }
  if (xDomain) for (let c = want; c >= 2; c--) { const t = niceTicks(lo, hi, c); if (t[t.length - 1] === hi) return t; }
  return niceTicks(lo, hi, want);
}
const bandClearOfMark = (x0: number, w: number, mark: { tx: number; anchor: string; label: string } | null) => {
  if (!mark) return true;
  const mw = labelWidth(mark.label), m0 = mark.anchor === 'end' ? mark.tx - mw : mark.tx;
  return x0 + w + 6 <= m0 || m0 + mw + 6 <= x0;
};
const anchorX = (px: number, w: number, end: number) => { const before = px + 4 + w > end; return { tx: before ? px - 4 : px + 4, anchor: (before ? 'end' : 'start') as 'start' | 'end', before }; };
/** X phase mark geometry (e.g. "mosaic off") when strictly inside `xExtent`. */
export function markOf(xMark: XMark | undefined, xExtent: [number, number], x: Scale, width: number, margin: Margin) {
  if (!xMark || !(xMark.x > xExtent[0] && xMark.x < xExtent[1])) return null;
  const px = x(xMark.x), end = width - margin.right, { tx, anchor } = anchorX(px, labelWidth(xMark.label), end);
  return { px, end, label: xMark.label, tx, anchor };
}
/** X event annotation geometry (e.g. failed epoch), dropping inside the plot top if it would collide with `mark`. */
export function eventOf(xEvent: XMark | undefined, mark: { tx: number; anchor: string; label: string } | null, xExtent: [number, number], x: Scale, width: number, margin: Margin) {
  if (!xEvent || !(xEvent.x > xExtent[0] && xEvent.x <= xExtent[1])) return null;
  const px = x(xEvent.x), w = labelWidth(xEvent.label), { tx, anchor, before } = anchorX(px, w, width - margin.right);
  return { px, label: xEvent.label, tx, anchor, ty: bandClearOfMark(before ? tx - w : tx, w, mark) ? margin.top - 8 : margin.top + 14 };
}
/** Untrained future region geometry and ETA label position. */
export function futureOf(future: Future | undefined, mark: { tx: number; anchor: string; label: string } | null, xExtent: [number, number], x: Scale, width: number, margin: Margin, height: number) {
  if (!future || !(future.x < xExtent[1])) return null;
  const end = width - margin.right, px = Math.max(margin.left, x(Math.max(xExtent[0], future.x)));
  if (px >= end) return null;
  const label = future.label ?? '', w = label ? labelWidth(label) : 0, tx = Math.max(margin.left, Math.min(px + 6, end - w - 4));
  return { px, end, top: margin.top, bottom: height - margin.bottom, label, tx, ty: !label || bandClearOfMark(tx, w, mark) ? margin.top - 8 : margin.top + 14 };
}
/** Leader start radius (px) just outside a series' end mark (and merged best ring, if any). */
export function endRadius(id: string, endDots: boolean, receding: boolean, highlight: string | null, visible: Series[], merges: (string | null)[]): number {
  if (!endDots) return 3;
  const r = receding && id === highlight ? 4 : 3, mark = visible.find((s) => s.id === id)?.end === 'live' ? r + LIVE_GROW : r;
  return (merges.includes(id) ? mark + 3.75 : mark) + 2;
}
/** Places direct end labels against the target y scale (`yTo`) via `placeEnds`. */
export function placedEndsOf(showEnds: boolean, visible: Series[], x: Scale, yTo: Scale, textWidth: (t: string) => number, highlight: string | null, margin: Margin, width: number, height: number, placeEnds: ReturnType<typeof memoPlaceEndLabels>, linearPaths?: ReturnType<typeof pathsOf>) {
  if (!showEnds) return [];
  const points = visible.flatMap((s, curve) => {
    if (endText(s) === null) return [];
    const p = s.points[s.points.length - 1], py = p && Number.isFinite(p.y) ? yTo(p.y) : NaN, label = endShown(s)!;
    return p && Number.isFinite(py) ? [{ id: s.id, label, x: x(p.x), y: py, curve, w: textWidth(label) }] : [];
  }).sort((a, b) => Number(b.id === highlight) - Number(a.id === highlight) || a.x - b.x);
  const curves = visible.map((s, i) => {
    const projected: (Pt & { move: boolean })[] = []; let move = false;
    for (const p of linearPaths?.[i]?.sampled ?? s.points) {
      const py = Number.isFinite(p.y) ? yTo(p.y) : NaN;
      if (!Number.isFinite(py) || !Number.isFinite(p.x)) { move = !!linearPaths && !s.lower; continue; }
      projected.push({ x: x(p.x), y: py, move }); move = false;
    }
    return projected;
  });
  return placeEnds(points, curves, { x0: margin.left, y0: margin.top, x1: width - 2, y1: height - margin.bottom }, 2, width - margin.right, { gap: LABEL_GAP, lead: LEAD });
}
/** Decorates placed end labels with eased y positions, swatch keys, text inks, and leaders. */
export function endsOf(visible: Series[], placedEnds: ReturnType<typeof placedEndsOf>, y: Scale, receding: boolean, highlight: string | null, endR: (id: string) => number) {
  const byId = new Map(visible.map((s) => [s.id, s]));
  return placedEnds.map((p) => {
    const s = byId.get(p.id), rawAy = s ? y(s.points[s.points.length - 1]?.y ?? NaN) : p.ay, ay = Number.isFinite(rawAy) ? rawAy : p.ay;
    const e = { ...p, y: p.y + ay - p.ay, ay }, dim = receding && e.id !== highlight, base = s?.color ?? 'var(--text-secondary)';
    return { ...e, key: e.detached && s ? s : null, tx: e.detached && s ? e.x + KEY_W : e.x, color: dim ? 'var(--text-tertiary)' : base, text: dim ? 'var(--text-tertiary)' : seriesText(base), lead: leaderOf(e, endR(e.id)) };
  });
}
