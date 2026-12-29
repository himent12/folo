// Point helpers shared by charts: min/max downsampling, EMA smoothing, binary nearest search, linear ticks.
export interface Pt { x: number; y: number; }

const finite = (p: Pt) => Number.isFinite(p.x) && Number.isFinite(p.y);

/**
 * Keep at most two extrema per bucket and the final valid point. For SVG paths,
 * pass the renderer's defined test to also retain one separator between runs.
 */
export function downsample(points: Pt[], buckets: number, defined?: (p: Pt) => boolean): Pt[] {
  if (points.length <= buckets * 2 || buckets < 2) return points;
  const out: Pt[] = [], size = points.length / buckets, valid = defined ?? finite;
  // Identify each run by the last gap before it. A bucket can straddle many
  // gaps, but only breaks between retained vertices need to reach the path.
  let gap = -1, emittedGap = -1, last = -1, lastGap = -1;
  function emit(i: number, before: number) {
    if (defined && out.length && before !== emittedGap) out.push(points[before]!);
    out.push(points[i]!);
    emittedGap = before;
  }
  for (let b = 0; b < buckets; b++) {
    const start = Math.floor(b * size), end = b === buckets - 1 ? points.length : Math.floor((b + 1) * size);
    let min = -1, max = -1, minGap = -1, maxGap = -1;
    let lo = Infinity, hi = -Infinity;
    for (let i = start; i < end; i++) {
      const p = points[i]!;
      if (!valid(p)) {
        gap = i;
        continue;
      }
      if (p.y < lo) { lo = p.y; min = i; minGap = gap; }
      if (p.y > hi) { hi = p.y; max = i; maxGap = gap; }
      last = i;
      lastGap = gap;
    }
    if (min < 0) continue;
    if (max < min) emit(max, maxGap);
    emit(min, minGap);
    if (max > min) emit(max, maxGap);
  }
  if (last >= 0 && out.at(-1) !== points[last]) emit(last, lastGap);
  return out;
}

/** Bias-corrected exponential moving average (TensorBoard-style), `alpha` in [0, 1). */
export function smooth(points: Pt[], alpha: number): Pt[] {
  if (alpha <= 0) return points;
  let avg = 0, n = 0;
  return points.map((p) => {
    if (!Number.isFinite(p.y)) return p;
    avg = alpha * avg + (1 - alpha) * p.y;
    return { x: p.x, y: avg / (1 - alpha ** ++n) };
  });
}

/** Index of the point with x closest to `x` (points sorted by x), or -1 if empty. */
export function nearest(points: Pt[], x: number): number {
  let lo = 0, hi = points.length - 1;
  if (hi < 0) return -1;
  while (lo < hi) { const mid = (lo + hi) >> 1; if (points[mid]!.x < x) lo = mid + 1; else hi = mid; }
  return lo > 0 && Math.abs(points[lo - 1]!.x - x) <= Math.abs(points[lo]!.x - x) ? lo - 1 : lo;
}

/** Nice tick values for a linear domain. */
export function ticks(min: number, max: number, count: number): number[] {
  if (!(max > min)) return [min];
  const raw = (max - min) / Math.max(1, count), pow = 10 ** Math.floor(Math.log10(raw)), err = raw / pow;
  const step = pow * (err >= 7.5 ? 10 : err >= 3.5 ? 5 : err >= 1.5 ? 2 : 1), decimals = Math.max(0, -Math.floor(Math.log10(step))), out: number[] = [];
  for (let k = Math.ceil(min / step - 1e-9); k * step <= max + step * 1e-9; k++) out.push(+(k * step).toFixed(decimals));
  return out;
}
