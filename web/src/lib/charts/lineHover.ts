// Line-chart pointer hover readout, nearest-line picking, and narrow-plot cursor x pill.
import { nearest, type Pt } from './downsample';
import type { Scale } from './lineAxes';
import type { Series } from './lineSeries';

/** Computes the cursor readout rows, x position, and title for `cursor`, or null when outside data. */
export function hoverOf(
  cursor: number | null | undefined,
  hasData: boolean,
  xExtent: [number, number],
  keyed: Series[],
  xTitle: ((x: number) => string) | undefined,
  xFormat: (x: number) => string,
  x: Scale,
) {
  if (cursor == null || !Number.isFinite(cursor) || !hasData || cursor < xExtent[0] || cursor > xExtent[1]) return null;
  const rows: { s: Series; p: Pt }[] = [];
  for (const s of keyed) {
    const pts = s.points;
    const first = pts[0];
    const last = pts[pts.length - 1];
    if (!first || !last || !Number.isFinite(first.x) || !Number.isFinite(last.x)) continue;
    const tol = pts.length > 1 ? (last.x - first.x) / (pts.length - 1) / 2 : 0.5;
    if (cursor < first.x - tol || cursor > last.x + tol) continue;
    const p = pts[nearest(pts, cursor)];
    if (p && Number.isFinite(p.x) && Number.isFinite(p.y)) rows.push({ s, p });
  }
  if (!rows.length) return null;
  const ref = rows.reduce((a, b) => (Math.abs(b.p.x - cursor) < Math.abs(a.p.x - cursor) ? b : a));
  const px = x(ref.p.x);
  if (!Number.isFinite(px)) return null;
  const fmt = (v: number) => (xTitle ? xTitle(v) : xFormat(v));
  const title = fmt(ref.p.x);
  return { rows: rows.map((r) => ({ ...r, at: fmt(r.p.x) === title ? null : fmt(r.p.x) })), px, xv: ref.p.x, title };
}

/** Returns the pickable series id whose drawn polyline passes closest to `(px, py)` within `r` px. */
export function pickNearest(
  pick: ((s: Series) => boolean) | undefined,
  inPlot: (px: number) => boolean,
  visible: Series[],
  x: Scale,
  y: Scale,
  px: number,
  py: number,
  r: number,
): string | null {
  if (!pick || !inPlot(px)) return null;
  let best: string | null = null;
  let bd = r;
  for (const s of visible) {
    if (!pick(s)) continue;
    const pts = s.points;
    let prevX = NaN;
    let prevY = NaN;
    for (let i = 0; i < pts.length; i++) {
      const b = pts[i]!;
      const bx = Number.isFinite(b.x) && Number.isFinite(b.y) ? x(b.x) : NaN;
      const by = Number.isFinite(bx) ? y(b.y) : NaN;
      if (!Number.isFinite(bx) || !Number.isFinite(by)) {
        prevX = prevY = NaN;
        continue;
      }
      if (!Number.isFinite(prevX)) {
        const next = pts[i + 1];
        const nextOk = !!next && Number.isFinite(next.x) && Number.isFinite(next.y) && Number.isFinite(x(next.x)) && Number.isFinite(y(next.y));
        if (!nextOk) {
          const d = Math.hypot(px - bx, py - by);
          if (d < bd) {
            bd = d;
            best = s.id;
          }
        }
      } else if (Math.max(prevX, bx) >= px - bd && Math.min(prevX, bx) <= px + bd) {
        const dx = bx - prevX;
        const dy = by - prevY;
        const t = dx || dy ? Math.min(1, Math.max(0, ((px - prevX) * dx + (py - prevY) * dy) / (dx * dx + dy * dy))) : 0;
        const d = Math.hypot(px - (prevX + t * dx), py - (prevY + t * dy));
        if (d < bd) {
          bd = d;
          best = s.id;
        }
      }
      prevX = bx;
      prevY = by;
    }
  }
  return best;
}

/** Narrow-plot cursor x pill geometry clamped inside `[0, width]`. */
export function pillOf(compact: boolean, hover: { title: string; px: number } | null, width: number) {
  if (!compact || !hover) return null;
  const w = Math.ceil(hover.title.length * 6.8) + 12;
  return { w, cx: Math.min(width - w / 2 - 1, Math.max(w / 2 + 1, hover.px)), text: hover.title };
}
