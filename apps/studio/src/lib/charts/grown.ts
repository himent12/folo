// Running summaries of point lists that only grow (a live run's step series), so a chart reads their new points and not all of them again.
import type { Pt } from './downsample';

const BITS = 5, BLOCK = 1 << BITS;

/** Whether `points` still starts with the `n` points read before: the same list, not a shorter or replaced one. */
const continues = (points: readonly Pt[], n: number, first: Pt | undefined, last: Pt | undefined) =>
  points.length >= n && (n === 0 || (points[0] === first && points[n - 1] === last));
/** Whether a line has a point here, and not a break. */
const drawn = (p: Pt, positive: boolean) => Number.isFinite(p.x) && Number.isFinite(p.y) && (!positive || p.y > 0);

/** Per bucket of a sample: where it ends, and its lowest and highest drawn point (-1: none). */
interface Buckets { n: number; to: Int32Array; min: Int32Array; max: Int32Array }
const newBuckets = (n: number): Buckets => ({ n, to: new Int32Array(n), min: new Int32Array(n), max: new Int32Array(n) });

/** The lowest and highest drawn point of every 32 points, to look a range up by. */
class Blocks {
  #n = 0; readonly lo: number[] = []; readonly hi: number[] = []; readonly min: number[] = []; readonly max: number[] = [];
  extend(points: readonly Pt[], positive: boolean): void {
    for (let i = this.#n; i < points.length; ) {
      const b = i >> BITS, end = Math.min(points.length, (b + 1) << BITS);
      let lo = this.lo[b] ?? Infinity, hi = this.hi[b] ?? -Infinity, min = this.min[b] ?? -1, max = this.max[b] ?? -1;
      for (; i < end; i++) {
        const p = points[i]!;
        if (!drawn(p, positive)) continue;
        if (p.y < lo) { lo = p.y; min = i; }
        if (p.y > hi) { hi = p.y; max = i; }
      }
      this.lo[b] = lo; this.hi[b] = hi; this.min[b] = min; this.max[b] = max;
    }
    this.#n = points.length;
  }
}

/** The extrema of one list, for a line that breaks at a point that is not finite or, if `positive`, not above 0. */
class Extrema {
  readonly #positive: boolean;
  #n = 0; #first: Pt | undefined; #last: Pt | undefined;
  // Every break, the last drawn point, the buckets of the last sample, and the blocks once a range had to be looked up.
  #gaps: number[] = []; #end = -1; #buckets: Buckets | null = null; #blocks: Blocks | null = null;
  constructor(positive: boolean) { this.#positive = positive; }

  /** Reads every point once, as `downsample` does. */
  #read(points: readonly Pt[], n: number): Buckets {
    const positive = this.#positive, out = newBuckets(n), gaps: number[] = [], total = points.length, size = total / n;
    let last = -1;
    for (let b = 0, i = 0; b < n; b++) {
      const end = b === n - 1 ? total : Math.floor((b + 1) * size);
      let min = -1, max = -1, lo = Infinity, hi = -Infinity;
      for (; i < end; i++) {
        const p = points[i]!;
        if (!drawn(p, positive)) { gaps.push(i); continue; }
        if (p.y < lo) { lo = p.y; min = i; }
        if (p.y > hi) { hi = p.y; max = i; }
        last = i;
      }
      out.to[b] = end; out.min[b] = min; out.max[b] = max;
    }
    this.#gaps = gaps; this.#end = last; this.#blocks = null;
    return out;
  }

  /**
   * The buckets of a list that grew. The range of a bucket then only moves right, a little at a time: it keeps its
   * extrema unless one of them fell out.
   */
  #update(points: readonly Pt[], n: number): Buckets {
    const positive = this.#positive, total = points.length, size = total / n, known = this.#buckets?.n === n, out = known ? this.#buckets! : newBuckets(n);
    let blocks = this.#blocks;
    blocks?.extend(points, positive);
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
          i += BLOCK;
          continue;
        }
        const p = points[i]!;
        if (drawn(p, positive)) {
          if (p.y < lo) { lo = p.y; min = i; }
          if (p.y > hi) { hi = p.y; max = i; }
        }
        i++;
      }
      knownStart = knownEnd; start = out.to[b] = end; out.min[b] = min; out.max[b] = max;
    }
    return out;
  }

  /** The last gap before point `i`, or -1. */
  #gapBefore(i: number): number {
    const g = this.#gaps;
    let lo = 0, hi = g.length;
    while (lo < hi) { const mid = (lo + hi) >> 1; if (g[mid]! < i) lo = mid + 1; else hi = mid; }
    return lo > 0 ? g[lo - 1]! : -1;
  }

  /** The points `downsample(points, buckets, defined)` keeps, for a `defined` that is this index's test. */
  sample(points: Pt[], buckets: number): Pt[] {
    if (points.length <= buckets * 2 || buckets < 2) return points;
    const grew = this.#n > 0 && continues(points, this.#n, this.#first, this.#last);
    const { min: mins, max: maxs } = (this.#buckets = grew ? this.#update(points, buckets) : this.#read(points, buckets));
    this.#n = points.length; this.#first = points[0]; this.#last = points[this.#n - 1];

    const out: Pt[] = [];
    let emittedGap = -1;
    const emit = (i: number) => {
      const before = this.#gapBefore(i);
      if (out.length && before !== emittedGap) out.push(points[before]!);
      out.push(points[i]!);
      emittedGap = before;
    };
    for (let b = 0; b < buckets; b++) {
      const min = mins[b]!, max = maxs[b]!;
      if (min < 0) continue;
      if (max < min) emit(max);
      emit(min);
      if (max > min) emit(max);
    }
    if (this.#end >= 0 && out.at(-1) !== points[this.#end]) emit(this.#end);
    return out;
  }
}

interface Grown { extrema: [Extrema?, Extrema?]; n: number; first: Pt | undefined; last: Pt | undefined; finiteX: boolean }
// Keyed by the list itself: every chart that draws it shares one summary, which goes when the list does.
const grown = new WeakMap<Pt[], Grown>();
const summaryOf = (points: Pt[]): Grown => {
  let g = grown.get(points);
  if (!g) grown.set(points, (g = { extrema: [], n: 0, first: undefined, last: undefined, finiteX: true }));
  return g;
};

/**
 * `downsample` for a line over points that only grow, with a break at every point that is not finite (or, for a log
 * axis, not positive). Gives the same points, and after the first time reads little more than the new ones.
 */
export function sampleGrown(points: Pt[], buckets: number, positive: boolean): Pt[] {
  const g = summaryOf(points);
  return (g.extrema[positive ? 1 : 0] ??= new Extrema(positive)).sample(points, buckets);
}

/** Whether every x of points that only grow is finite. */
export function finiteXGrown(points: Pt[]): boolean {
  const g = summaryOf(points);
  if (!continues(points, g.n, g.first, g.last)) (g.n = 0, g.finiteX = true);
  for (let i = g.n; g.finiteX && i < points.length; i++) g.finiteX = Number.isFinite(points[i]!.x);
  g.n = points.length; g.first = points[0]; g.last = points[g.n - 1];
  return g.finiteX;
}
