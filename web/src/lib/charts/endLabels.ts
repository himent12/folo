// Direct end-label placement (near ends, gutter column, bounded obstacle search) and shared canvas text width measurement.

export interface EndPoint { id: string; label: string; x: number; y: number; curve?: number; w?: number; }
export interface Placed { id: string; label: string; x: number; y: number; ax: number; ay: number; w: number; detached?: boolean; more?: string[]; }
export interface PlaceOptions { gap?: number; lead?: number; clear?: number; }

/** Minimum clear space between two in-plot end labels (px). */
export const LABEL_GAP = 12;
/** Label box height (px) for 12 px label text. */
export const LABEL_H = 16;
/** Minimum plot width (px) that renders direct end labels. */
export const END_LABELS_MIN = 560;
/** Minimum clear space between a label box and another series' curve (px). */
export const CLEAR = 6;
/** Vertical slot pitch in the gutter column (px). */
export const GUTTER_SLOT = 16;
/** Swatch prefix width (px) for keyed (`detached`) gutter labels. */
export const KEY_W = 18;
/** Id of the folded "+N more" entry when a gutter column exceeds plot height. */
export const MORE_ID = '…more';
/** Maximum reach (px) for near-end placement before falling back to `lastResort`. */
export const MAX_REACH = 64;

const [H, BESIDE, COL, CELL, NEAR, SPOTS, TRIES] = [LABEL_H, 8, 16, 2, 96, 6000, 400];

/** Number of gutter-column label slots that fit inside `px` vertical pixels. */
export const columnCapacity = (px: number) => (px < LABEL_H ? 0 : Math.floor((px - LABEL_H) / GUTTER_SLOT + 1e-9) + 1);
/** Approximate 12 px label width (px) when canvas measurement is unavailable. */
export const labelWidth = (text: string) => text.length * 6.8 + 4;

/** Leader segment from outside the end marker (`r` px) to the label's nearest edge, or null if beside/detached. */
export function leaderOf(p: Placed, r = 5): { x1: number; y1: number; x2: number; y2: number } | null {
  if (p.detached) return null;
  const nx = Math.min(Math.max(p.ax, p.x - 3), p.x + p.w + 3);
  const ny = Math.min(Math.max(p.ay, p.y - H / 2 - 2), p.y + H / 2 + 2);
  const d = Math.hypot(nx - p.ax, ny - p.ay);
  return d <= BESIDE ? null : { x1: p.ax + ((nx - p.ax) / d) * r, y1: p.ay + ((ny - p.ay) / d) * r, x2: nx, y2: ny };
}

/** Whether a placed label needs a leader line to its end marker. */
export const needsLeader = (p: Placed) => leaderOf(p) !== null;

interface Box { x0: number; y0: number; x1: number; y1: number; }
type Pt = { x: number; y: number };
const expand = (b: Box, m: number): Box => ({ x0: b.x0 - m, y0: b.y0 - m, x1: b.x1 + m, y1: b.y1 + m });
const overlaps = (a: Box, b: Box) => a.x0 < b.x1 && b.x0 < a.x1 && a.y0 < b.y1 && b.y0 < a.y1;

/** Liang–Barsky segment-box intersection test. */
function segmentHits(a: Pt, b: Pt, r: Box): boolean {
  const dx = b.x - a.x, dy = b.y - a.y;
  let t0 = 0, t1 = 1;
  for (let s = 0; s < 4; s++) {
    const p = s === 0 ? -dx : s === 1 ? dx : s === 2 ? -dy : dy;
    const q = s === 0 ? a.x - r.x0 : s === 1 ? r.x1 - a.x : s === 2 ? a.y - r.y0 : r.y1 - a.y;
    if (p === 0) { if (q < 0) return false; }
    else {
      const t = q / p;
      if (p < 0) t0 = Math.max(t0, t); else t1 = Math.min(t1, t);
      if (t0 > t1) return false;
    }
  }
  return true;
}

function segmentsCross(a: Pt, b: Pt, c: Pt, d: Pt): boolean {
  const o = (p: Pt, q: Pt, r: Pt) => Math.sign((q.x - p.x) * (r.y - p.y) - (q.y - p.y) * (r.x - p.x));
  return o(a, b, c) !== o(a, b, d) && o(c, d, a) !== o(c, d, b);
}

/** X-bucketed segment index with lazy summed-area table for fast O(1) rejection in `lastResort`. */
class Obstacles {
  private readonly n: number;
  private readonly segs: (number[] | undefined)[][];
  private readonly lo: Float64Array[];
  private readonly hi: Float64Array[];
  private sat?: { x0: number; y0: number; w: number; h: number; sum: Uint32Array };

  constructor(private readonly curves: readonly (readonly Pt[])[], private readonly x0: number, x1: number) {
    this.n = Math.max(1, Math.ceil((x1 - x0) / COL) + 1);
    this.segs = curves.map(() => []);
    this.lo = curves.map(() => new Float64Array(this.n).fill(Infinity));
    this.hi = curves.map(() => new Float64Array(this.n).fill(-Infinity));
    curves.forEach((c, k) => {
      const segs = this.segs[k]!, lo = this.lo[k]!, hi = this.hi[k]!;
      for (let i = 1; i < c.length; i++) {
        const a = c[i - 1]!, b = c[i]!, ax = Math.min(a.x, b.x), bx = Math.max(a.x, b.x);
        const yAt = (x: number) => (b.x === a.x ? NaN : a.y + ((x - a.x) / (b.x - a.x)) * (b.y - a.y));
        for (let j = this.col(ax); j <= this.col(bx); j++) {
          (segs[j] ??= []).push(i);
          const edge = j === 0 || j === this.n - 1;
          const y0 = edge ? NaN : yAt(Math.max(ax, this.x0 + j * COL));
          const y1 = edge ? NaN : yAt(Math.min(bx, this.x0 + (j + 1) * COL));
          const nan = Number.isNaN(y0 + y1);
          lo[j] = Math.min(lo[j]!, (nan ? Math.min(a.y, b.y) : Math.min(y0, y1)) - 1e-6);
          hi[j] = Math.max(hi[j]!, (nan ? Math.max(a.y, b.y) : Math.max(y0, y1)) + 1e-6);
        }
      }
    });
  }

  private col(x: number): number { return Math.min(this.n - 1, Math.max(0, Math.floor((x - this.x0) / COL))); }

  surelyHit(g: Box, area: Box): boolean {
    const t = (this.sat ??= this.table(area));
    const cx0 = Math.max(0, Math.ceil((g.x0 + 1e-6 - t.x0) / CELL)), cy0 = Math.max(0, Math.ceil((g.y0 + 1e-6 - t.y0) / CELL));
    const cx1 = Math.min(t.w, Math.floor((g.x1 - 1e-6 - t.x0) / CELL)), cy1 = Math.min(t.h, Math.floor((g.y1 - 1e-6 - t.y0) / CELL));
    if (cx1 <= cx0 || cy1 <= cy0) return false;
    const W = t.w + 1;
    return t.sum[cy1 * W + cx1]! - t.sum[cy0 * W + cx1]! - t.sum[cy1 * W + cx0]! + t.sum[cy0 * W + cx0]! > 0;
  }

  private table(area: Box) {
    const w = Math.max(1, Math.ceil((area.x1 - area.x0) / CELL)), h = Math.max(1, Math.ceil((area.y1 - area.y0) / CELL)), W = w + 1;
    const sum = new Uint32Array(W * (h + 1));
    for (const c of this.curves)
      for (let i = 1; i < c.length; i++) {
        const a = c[i - 1]!, b = c[i]!, steps = Math.ceil(Math.hypot(b.x - a.x, b.y - a.y));
        for (let s = 0; s <= steps; s++) {
          const f = steps ? s / steps : 0;
          const cx = Math.floor((a.x + (b.x - a.x) * f - area.x0) / CELL), cy = Math.floor((a.y + (b.y - a.y) * f - area.y0) / CELL);
          if (cx >= 0 && cx < w && cy >= 0 && cy < h) sum[(cy + 1) * W + cx + 1]!++;
        }
      }
    for (let y = 1; y <= h; y++)
      for (let x = 1; x <= w; x++) sum[y * W + x]! += sum[(y - 1) * W + x]! + sum[y * W + x - 1]! - sum[(y - 1) * W + x - 1]!;
    return { x0: area.x0, y0: area.y0, w, h, sum };
  }

  private scan(k: number, x0: number, x1: number, y0: number, y1: number, test: (a: Pt, b: Pt) => boolean): boolean {
    const c = this.curves[k]!, segs = this.segs[k]!, lo = this.lo[k]!, hi = this.hi[k]!;
    for (let j = this.col(x0), z = this.col(x1); j <= z; j++) {
      if (hi[j]! < y0 || lo[j]! > y1) continue;
      for (const i of segs[j]!) if (test(c[i - 1]!, c[i]!)) return true;
    }
    return false;
  }

  hitsBox(k: number, g: Box): boolean { return this.scan(k, g.x0, g.x1, g.y0, g.y1, (a, b) => segmentHits(a, b, g)); }
  crosses(k: number, a: Pt, b: Pt): boolean {
    return this.scan(k, Math.min(a.x, b.x), Math.max(a.x, b.x), Math.min(a.y, b.y), Math.max(a.y, b.y), (u, v) => segmentsCross(u, v, a, b));
  }
}

/** Places direct end labels in priority rounds (near ends, gutter column, or bounded obstacle search). */
export function placeEndLabels(
  ends: readonly EndPoint[],
  curves: readonly (readonly Pt[])[],
  bounds: Box,
  pad = 2,
  gutter?: number,
  opts: PlaceOptions = {},
): Placed[] {
  const gap = Math.max(opts.gap ?? LABEL_GAP, LABEL_GAP), clear = Math.max(opts.clear ?? CLEAR, pad);
  const taken: Box[] = [], spots = new Map<number, Box>(), placed = new Map<number, Placed>();
  let moreEntry: Placed | undefined;
  const obstacles = new Obstacles(curves, bounds.x0 - clear - COL, bounds.x1 + clear + COL), area = expand(bounds, pad);

  const inBounds = (b: Box) => b.x0 >= bounds.x0 && b.x1 <= bounds.x1 && b.y0 >= bounds.y0 && b.y1 <= bounds.y1;
  const ownOf = (e: EndPoint) => {
    if (e.curve !== undefined) return e.curve;
    const k = curves.findIndex((c) => { const p = c[c.length - 1]; return !!p && Math.abs(p.x - e.x) < 0.5 && Math.abs(p.y - e.y) < 0.5; });
    return k < 0 ? undefined : k;
  };
  const fits = (b: Box, e: EndPoint, overOwn = false) => {
    if (!inBounds(b) || taken.some((t) => overlaps(t, expand(b, gap)))) return false;
    const own = ownOf(e);
    const lead = leaderOf({ id: e.id, label: e.label, x: b.x0, y: (b.y0 + b.y1) / 2, ax: e.x, ay: e.y, w: b.x1 - b.x0 });
    if (lead && gutter !== undefined && b.x0 < gutter) return false;
    for (let k = 0; k < curves.length; k++) {
      if (k === own && overOwn) continue;
      const m = k === own || (gutter !== undefined && b.x0 >= gutter) ? pad : clear;
      if (obstacles.hitsBox(k, expand(b, m))) return false;
      if (lead && k !== own && obstacles.crosses(k, { x: lead.x1, y: lead.y1 }, { x: lead.x2, y: lead.y2 })) return false;
    }
    return true;
  };
  const ring = (e: EndPoint, w: number, level: number): Box[] => {
    const d = level * (H + 2);
    const out: Box[] = level ? [] : [{ x0: e.x + 6, y0: e.y - H / 2, x1: e.x + 6 + w, y1: e.y + H / 2 }];
    for (const x0 of [e.x + 4, e.x - 4 - w, e.x - w / 2])
      out.push({ x0, y0: e.y - 6 - H - d, x1: x0 + w, y1: e.y - 6 - d }, { x0, y0: e.y + 6 + d, x1: x0 + w, y1: e.y + 6 + H + d });
    return out;
  };
  const toColumn = (e: EndPoint) => gutter !== undefined && e.x >= gutter - 1;
  const take = (i: number, spot: Box, detached = false) => {
    const e = ends[i]!;
    taken.push(spot);
    spots.set(i, spot);
    const p: Placed = { id: e.id, label: e.label, x: spot.x0, y: (spot.y0 + spot.y1) / 2, ax: e.x, ay: e.y, w: spot.x1 - spot.x0 };
    placed.set(i, detached ? { ...p, detached } : p);
  };
  const run = (round: (e: EndPoint, w: number) => Box | undefined) =>
    ends.forEach((e, i) => { if (!placed.has(i)) { const spot = round(e, e.w ?? labelWidth(e.label)); if (spot) take(i, spot); } });

  for (let k = 0; k < (gutter === undefined ? 5 : 1); k++) run((e, w) => (toColumn(e) ? undefined : ring(e, w, k).find((b) => fits(b, e))));
  run((e, w) => (ownOf(e) === undefined || toColumn(e) ? undefined : ring(e, w, 0).find((b) => fits(b, e, true))));

  if (gutter !== undefined) {
    stack(gutter);
    const out = ends.flatMap((_, i) => placed.get(i) ?? []);
    return moreEntry ? [...out, moreEntry] : out;
  }

  run((e, w) => {
    const x0 = Math.max(bounds.x0, Math.min(bounds.x1 - w, e.x + 6));
    if (x0 - e.x > MAX_REACH) return undefined;
    for (let d = 0; d <= Math.min(MAX_REACH, bounds.y1 - bounds.y0); d += 2)
      for (const y of d ? [e.y - d, e.y + d] : [e.y]) {
        const b = { x0, y0: y - H / 2, x1: x0 + w, y1: y + H / 2 };
        if (fits(b, e)) return b;
      }
    return undefined;
  });
  run(lastResort);
  return ends.flatMap((_, i) => placed.get(i) ?? []);

  function clearOf(b: Box, e: EndPoint): boolean {
    if (!inBounds(b) || taken.some((t) => overlaps(t, expand(b, gap))) || obstacles.surelyHit(expand(b, pad), area)) return false;
    const own = ownOf(e);
    for (let k = 0; k < curves.length; k++) if (obstacles.hitsBox(k, expand(b, k === own ? pad : clear))) return false;
    return true;
  }

  function lastResort(e: EndPoint, w: number): Box | undefined {
    const own = ownOf(e);
    let best: { b: Box; crossed: number } | undefined, tries = 0, left = SPOTS;
    for (const [step, near] of [[4, true], [8, false]] as const) {
      const cols = Math.max(0, Math.floor((bounds.x1 - w - bounds.x0) / step) + 1);
      const rows = Math.max(0, Math.floor((bounds.y1 - bounds.y0 - H) / step) + 1);
      const c0 = near ? Math.max(0, Math.ceil((e.x - w - NEAR - bounds.x0) / step)) : 0;
      const c1 = near ? Math.min(cols, Math.floor((e.x + NEAR - bounds.x0) / step) + 1) : cols;
      const at = new Uint32Array(Math.max(0, rows * (c1 - c0))), dist = new Uint32Array(at.length);
      let n = 0, far = 0;
      for (let r = 0; r < rows; r++) {
        const cy = bounds.y0 + H / 2 + r * step, dy = Math.max(cy - H / 2 - e.y, 0, e.y - cy - H / 2);
        if (near && dy > NEAR) continue;
        for (let c = c0; c < c1; c++) {
          const x0 = bounds.x0 + c * step, d = Math.hypot(Math.max(x0 - e.x, 0, e.x - x0 - w), dy);
          if (d <= NEAR !== near) continue;
          at[n] = r * cols + c;
          dist[n] = Math.round(d * 16);
          far = Math.max(far, dist[n++]!);
        }
      }
      const starts = new Uint32Array(far + 2), order = new Uint32Array(n);
      for (let i = 0; i < n; i++) starts[dist[i]! + 1]!++;
      for (let d = 1; d < starts.length; d++) starts[d]! += starts[d - 1]!;
      for (let i = 0; i < n; i++) order[starts[dist[i]!]!++] = at[i]!;
      for (const k of order) {
        if (left-- <= 0) return best?.b;
        const x0 = bounds.x0 + (k % cols) * step, cy = bounds.y0 + H / 2 + Math.floor(k / cols) * step;
        const b = { x0, y0: cy - H / 2, x1: x0 + w, y1: cy + H / 2 };
        if (!clearOf(b, e)) continue;
        const lead = leaderOf({ id: e.id, label: e.label, x: b.x0, y: cy, ax: e.x, ay: e.y, w });
        let crossed = 0;
        if (lead) {
          const a = { x: lead.x1, y: lead.y1 }, z = { x: lead.x2, y: lead.y2 };
          for (let j = 0; j < curves.length; j++) if (j !== own && obstacles.crosses(j, a, z)) crossed++;
        }
        if (!best || crossed < best.crossed) best = { b, crossed };
        if (best.crossed === 0 || ++tries >= TRIES) return best.b;
      }
    }
    return best?.b;
  }

  function stack(x: number) {
    const members = new Set(ends.map((_, i) => i).filter((i) => !placed.has(i)));
    if (!members.size) return;
    const lo = bounds.y0 + H / 2, hi = bounds.y1 - H / 2, cap = columnCapacity(bounds.y1 - bounds.y0);
    const edge = (i: number) => i >= 0 && ends[i]!.x >= x - 1;
    const width = (i: number) => (i < 0 ? labelWidth(`+${members.size} more`) : (ends[i]!.w ?? labelWidth(ends[i]!.label)) + (edge(i) ? 0 : KEY_W));
    for (;;) {
      const byPriority = [...members].sort((a, b) => a - b);
      const kept = byPriority.length > cap ? byPriority.slice(0, Math.max(0, cap - 1)) : byPriority;
      const folded = byPriority.slice(kept.length);
      const yOf = (i: number) => (i < 0 ? hi : ends[i]!.y);
      const order = [...kept].sort((a, b) => yOf(a) - yOf(b) || a - b);
      if (folded.length && cap > 0) order.push(-1);
      type Group = { items: number[]; sum: number };
      const top = (g: Group) => Math.max(lo, Math.min(Math.max(g.sum / g.items.length - ((g.items.length - 1) * GUTTER_SLOT) / 2, lo), hi - (g.items.length - 1) * GUTTER_SLOT));
      const groups: Group[] = [];
      for (const i of order) {
        groups.push({ items: [i], sum: Math.min(Math.max(yOf(i), lo), hi) });
        while (groups.length > 1) {
          const b = groups[groups.length - 1]!, a = groups[groups.length - 2]!;
          if (top(a) + a.items.length * GUTTER_SLOT <= top(b) + 1e-9) break;
          groups.splice(groups.length - 2, 2, { items: [...a.items, ...b.items], sum: a.sum + b.sum });
        }
      }
      const ys = new Map<number, number>();
      for (const g of groups) g.items.forEach((i, k) => ys.set(i, top(g) + k * GUTTER_SLOT));
      const near = (i: number) => leaderOf({ id: '', label: '', x: x + 6, y: ys.get(i)!, ax: ends[i]!.x, ay: ends[i]!.y, w: width(i) }) === null;
      const lead = [...ys.keys()].some((i) => edge(i) && !near(i));
      const x0 = Math.max(x, Math.min(x + (lead ? (opts.lead ?? 6) : 6), bounds.x1 - Math.max(...[...ys.keys()].map(width))));
      const boxes = new Map<number, Box>();
      for (const [i, y] of ys) boxes.set(i, { x0, y0: y - H / 2, x1: x0 + width(i), y1: y + H / 2 });
      const clash = [...placed.keys()].filter((i) => [...boxes.values()].some((c) => overlaps(expand(spots.get(i)!, gap), c)));
      if (clash.length) {
        for (const i of clash) (taken.splice(taken.indexOf(spots.get(i)!), 1), spots.delete(i), placed.delete(i), members.add(i));
        continue;
      }
      for (const [i, b] of boxes) {
        if (i >= 0) { take(i, b, !edge(i)); continue; }
        const y = (b.y0 + b.y1) / 2;
        taken.push(b);
        moreEntry = { id: MORE_ID, label: `+${folded.length} more`, x: b.x0, y, ax: b.x0, ay: y, w: b.x1 - b.x0, detached: true, more: folded.map((k) => ends[k]!.id) };
      }
      return;
    }
  }
}

/** Value-memoised `placeEndLabels` (one per chart). */
export function memoPlaceEndLabels(): typeof placeEndLabels {
  let last: { args: Parameters<typeof placeEndLabels>; out: Placed[] } | undefined;
  const samePt = (a: Pt, b: Pt) => a.x === b.x && a.y === b.y;
  const sameEnd = (a: EndPoint, b: EndPoint) => a.id === b.id && a.label === b.label && a.x === b.x && a.y === b.y && a.curve === b.curve && a.w === b.w;
  const sameList = <T>(a: readonly T[], b: readonly T[], eq: (p: T, q: T) => boolean) => a === b || (a.length === b.length && a.every((v, i) => eq(v, b[i]!)));
  const same = (a: Parameters<typeof placeEndLabels>, b: Parameters<typeof placeEndLabels>) =>
    sameList(a[0], b[0], sameEnd) && sameList(a[1], b[1], (p, q) => sameList(p, q, samePt)) &&
    a[2].x0 === b[2].x0 && a[2].y0 === b[2].y0 && a[2].x1 === b[2].x1 && a[2].y1 === b[2].y1 &&
    a[3] === b[3] && a[4] === b[4] && a[5]?.gap === b[5]?.gap && a[5]?.lead === b[5]?.lead && a[5]?.clear === b[5]?.clear;
  return (...args) => (last && same(last.args, args) ? last.out : (last = { args, out: placeEndLabels(...args) }).out);
}

// Shared canvas text-width measurement with bounded per-font caching.
const MAX_CACHE = 512;
let sharedCtx: CanvasRenderingContext2D | null | undefined;
let cachedTheme: string | undefined;
let fontsBound = false;
const fontByWeight: Partial<Record<'semibold' | 'regular', string>> = {};
const widthsByFont = new Map<string, Map<string, number>>();
const clearWidths = () => widthsByFont.clear();

function getCtx(): CanvasRenderingContext2D | null {
  if (sharedCtx === undefined) {
    try { sharedCtx = document.createElement('canvas').getContext('2d'); } catch { sharedCtx = null; }
  }
  return sharedCtx;
}

function resolveFont(weight: 'semibold' | 'regular'): string {
  const root = document.documentElement;
  const theme = `${root.dataset.theme ?? ''}|${root.dataset.themeId ?? ''}|${root.style.cssText}`;
  if (theme !== cachedTheme) (cachedTheme = theme, (fontByWeight.semibold = fontByWeight.regular = undefined));
  let font = fontByWeight[weight];
  if (!font) {
    const cs = getComputedStyle(root);
    const wt = weight === 'regular' ? cs.getPropertyValue('--weight-regular').trim() || 400 : cs.getPropertyValue('--weight-semibold').trim() || 600;
    font = fontByWeight[weight] = `${wt} ${cs.getPropertyValue('--type-sm-size').trim()} ${cs.getPropertyValue('--font-sans')}`;
  }
  return font;
}

/** Resets shared canvas, font, and width caches (tests). */
export function resetTextMeasurerCache() {
  if (fontsBound && typeof document !== 'undefined') document.fonts?.removeEventListener?.('loadingdone', clearWidths);
  fontsBound = false;
  sharedCtx = cachedTheme = fontByWeight.semibold = fontByWeight.regular = undefined;
  widthsByFont.clear();
}

/** Measures 12 px label widths as drawn (`semibold` includes the 4 px halo; `regular` is for legends). */
export function textMeasurer(weight: 'semibold' | 'regular' = 'semibold'): (t: string) => number {
  return (t: string): number => {
    const ctx = getCtx();
    if (!ctx) return labelWidth(t);
    if (!fontsBound && typeof document !== 'undefined') {
      fontsBound = true;
      document.fonts?.addEventListener?.('loadingdone', clearWidths);
      void document.fonts?.ready?.then(clearWidths, () => {});
    }
    let font: string;
    try { font = resolveFont(weight); } catch { return labelWidth(t); }
    const key = `${weight}|${font}`;
    let cache = widthsByFont.get(key);
    if (!cache) widthsByFont.set(key, (cache = new Map()));
    const hit = cache.get(t);
    if (hit !== undefined) return hit;
    if (ctx.font !== font) ctx.font = font;
    const w = ctx.measureText(t).width;
    if (!w) return labelWidth(t);
    const measured = Math.ceil(w) + (weight === 'regular' ? 0 : 4);
    if (cache.size >= MAX_CACHE) cache.clear();
    cache.set(t, measured);
    return measured;
  };
}
