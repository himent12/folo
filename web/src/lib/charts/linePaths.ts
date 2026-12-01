// Line-chart SVG path generation (with per-series memoisation) and best-marker merge detection.
import { area as d3area, curveLinear, curveMonotoneX, line as d3line } from 'd3-shape';
import { downsample, type Pt } from './downsample';
import { LIVE_GROW, mergedEnds } from './endMarks';
import type { Margin, Scale } from './lineAxes';
import type { Marker, Series } from './lineSeries';

/** Builds downsampled line/area/band SVG path strings for each visible series. */
export function pathsOf(visible: Series[], curve: 'linear' | 'monotone', width: number, margin: Margin, height: number, x: Scale, y: Scale, yLog: boolean) {
  const c = curve === 'monotone' ? curveMonotoneX : curveLinear;
  const buckets = Math.max(32, Math.floor((width - margin.left - margin.right) / 1.5));
  const ok = (p: Pt) => Number.isFinite(p.x) && Number.isFinite(p.y) && (!yLog || p.y > 0);
  const ln = d3line<Pt>().defined(ok).x((p) => x(p.x)).y((p) => y(p.y)).curve(c);
  const ar = d3area<Pt>().defined(ok).x((p) => x(p.x)).y0(height - margin.bottom).y1((p) => y(p.y)).curve(c);
  return visible.map((s) => {
    if (s.lower) {
      const lo = s.lower;
      const zipped = s.points.map((p, i) => ({ x: p.x, y: p.y, y0: lo[i]?.y ?? p.y }));
      const band = d3area<{ x: number; y: number; y0: number }>()
        .defined((p) => Number.isFinite(p.x) && Number.isFinite(p.y) && Number.isFinite(p.y0) && (!yLog || (p.y > 0 && p.y0 > 0)))
        .x((p) => x(p.x)).y0((p) => y(p.y0)).y1((p) => y(p.y)).curve(c);
      return { s, d: '', a: '', b: band(zipped) ?? '' };
    }
    const pts = downsample(s.points, buckets);
    return { s, d: ln(pts) ?? '', a: s.area ? (ar(pts) ?? '') : '', b: '' };
  });
}

/** Value equality for point arrays (`Object.is` per coordinate). */
export function samePoints(a: readonly Pt[] | undefined, b: readonly Pt[] | undefined): boolean {
  if (a === b) return true;
  if (!a || !b || a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (!Object.is(a[i]!.x, b[i]!.x) || !Object.is(a[i]!.y, b[i]!.y)) return false;
  return true;
}

type PointStamp = { arr: Pt[] | undefined; len: number; first: Pt | undefined; last: Pt | undefined };
const stampOf = (arr: Pt[] | undefined): PointStamp => ({ arr, len: arr?.length ?? 0, first: arr?.[0], last: arr?.[arr.length - 1] });
const sameStamped = (cur: Pt[] | undefined, prev: PointStamp) =>
  !(prev.arr && (prev.arr.length !== prev.len || prev.arr[0] !== prev.first || prev.arr[prev.arr.length - 1] !== prev.last)) &&
  (cur === prev.arr || samePoints(cur, prev.arr));

/** Per-series memoised `pathsOf` with `{ stats: { built, reused } }` telemetry. */
export function memoPathsOf() {
  type Paths = ReturnType<typeof pathsOf>;
  type Entry = { points: PointStamp; lower: PointStamp; rev: number | undefined; area: boolean; out: Paths[number] };
  let geo: unknown[] = [];
  let cache = new Map<string, Entry>();
  const stats = { built: 0, reused: 0 };
  function paths(visible: Series[], curve: 'linear' | 'monotone', width: number, margin: Margin, height: number, x: Scale, y: Scale, yLog: boolean): Paths {
    const key = [curve, width, margin.top, margin.right, margin.bottom, margin.left, height, x, y, yLog];
    if (key.length !== geo.length || key.some((v, i) => v !== geo[i])) {
      cache = new Map();
      geo = key;
    }
    const next = new Map<string, Entry>();
    const out = visible.map((s) => {
      const hit = cache.get(s.id);
      if (hit && !!s.area === hit.area && hit.rev === s.rev && sameStamped(s.points, hit.points) && sameStamped(s.lower, hit.lower)) {
        stats.reused++;
        const o = { ...hit.out, s };
        next.set(s.id, { points: stampOf(s.points), lower: stampOf(s.lower), rev: s.rev, area: !!s.area, out: o });
        return o;
      }
      stats.built++;
      const o = pathsOf([s], curve, width, margin, height, x, y, yLog)[0]!;
      next.set(s.id, { points: stampOf(s.points), lower: stampOf(s.lower), rev: s.rev, area: !!s.area, out: o });
      return o;
    });
    cache = next;
    return out;
  }
  return Object.assign(paths, { stats });
}

/** Matches each best marker to a nearby end mark so overlapping marks render as one concentric ring. */
export function mergesOf(endDots: boolean, hasData: boolean, markers: Marker[], keyed: Series[], x: Scale, y: Scale, xExtent: [number, number]): (string | null)[] {
  if (!endDots || !hasData) return markers.map(() => null);
  const ends = keyed.flatMap((s) => {
    const p = s.points[s.points.length - 1];
    const py = p && Number.isFinite(p.y) ? y(p.y) : NaN;
    return p && Number.isFinite(py) ? [{ id: s.id, end: s.end, x: x(p.x), y: py, r: (s.end === 'live' ? 3 + LIVE_GROW : 3) + 0.75 }] : [];
  });
  return mergedEnds(
    markers.map((m) => {
      const my = m.x >= xExtent[0] && m.x <= xExtent[1] && Number.isFinite(m.y) ? y(m.y) : NaN;
      return Number.isFinite(my) ? { x: x(m.x), y: my } : { x: -1e9, y: -1e9 };
    }),
    ends,
  );
}
