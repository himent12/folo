// Line-chart axis extents, ticks, margins, x-marks/events/future placement, and direct end-label layout.
import { ticks as niceTicks } from './downsample';
import { capTicks, logTicks, MAX_TICKS, stepDecimals } from './domain';
import { KEY_W, LABEL_GAP, labelWidth, leaderOf, type memoPlaceEndLabels } from './endLabels';
import { LIVE_GROW } from './endMarks';
import { seriesText } from './ink';
import { endShown, endText, type Future, type Series, type XMark } from './lineSeries';

/** Plot margins (px) around the data area for ticks, captions, and the end-label gutter. */
export interface Margin {
  top: number;
  right: number;
  bottom: number;
  left: number;
}

/** Scale mapping data values to SVG pixel coordinates. */
export type Scale = (v: number) => number;

/** Horizontal leader offset (px) when gutter labels fan out. */
export const LEAD = 14;
/** Maximum gutter width (px) reserved for direct end labels. */
export const GUTTER_MAX = 196;

/** X extent from explicit domain or finite series bounds. */
export function xExtentOf(xDomain: [number, number] | undefined, visible: Series[]): [number, number] {
  if (xDomain && Number.isFinite(xDomain[0]) && Number.isFinite(xDomain[1])) return xDomain;
  let lo = Infinity;
  let hi = -Infinity;
  for (const s of visible)
    for (const p of s.points) {
      if (!Number.isFinite(p.x)) continue;
      if (p.x < lo) lo = p.x;
      if (p.x > hi) hi = p.x;
    }
  return !Number.isFinite(lo) ? [0, 1] : lo === hi ? [lo - 1, hi + 1] : [lo, hi];
}

/** Y extent from explicit domain or padded finite values (positive-only on log scale). */
export function yExtentOf(yDomain: [number, number] | undefined, visible: Series[], yLog: boolean): [number, number] {
  if (yDomain) return yDomain;
  let lo = Infinity;
  let hi = -Infinity;
  for (const s of visible)
    for (const p of s.points) {
      if (!Number.isFinite(p.x) || !Number.isFinite(p.y) || (yLog && p.y <= 0)) continue;
      if (p.y < lo) lo = p.y;
      if (p.y > hi) hi = p.y;
    }
  if (!Number.isFinite(lo)) return yLog ? [0.1, 1] : [0, 1];
  if (yLog) return [lo * 0.9, hi * 1.1];
  const pad = (hi - lo) * 0.08 || Math.abs(hi) * 0.1 || 1;
  return [lo >= 0 && lo - pad < 0 ? 0 : lo - pad, hi + pad];
}

/** Y ticks within `yExtent` (explicit, log 1-2-5, or capped linear nice steps). */
export function yTicksOf(yTickProp: number[] | undefined, yExtent: [number, number], yLog: boolean, yTicks: number): number[] {
  if (yTickProp) return yTickProp.filter((t) => t >= yExtent[0] - 1e-9 && t <= yExtent[1] + 1e-9);
  return yLog ? logTicks(yExtent[0], yExtent[1]) : capTicks(yExtent[0], yExtent[1], Math.min(yTicks, MAX_TICKS));
}

/** Default y tick formatter derived from explicit decimals, log precision, or tick step. */
export function yFormatOf(yFormatProp: ((y: number) => string) | undefined, yLog: boolean, yTickValues: number[], yDecimals: number | undefined): (v: number) => string {
  if (yFormatProp) return yFormatProp;
  if (yLog) return (v: number) => String(+v.toPrecision(3));
  const step = yTickValues.length > 1 ? Math.abs(yTickValues[1]! - yTickValues[0]!) : 1;
  const d = Math.min(6, yDecimals ?? stepDecimals(step));
  return (v: number) => v.toFixed(d);
}

/** Plot margins accounting for y ticks, captions, header band, and direct end-label gutter. */
export function marginOf(
  yTickValues: number[],
  yFormat: (v: number) => string,
  xExtent: [number, number],
  series: Series[],
  textWidth: (t: string) => number,
  showEnds: boolean,
  yLabel: string | undefined,
  capInPlot: boolean,
  band: boolean,
  xLabel: string | undefined,
): Margin {
  const longest = Math.max(...yTickValues.map((v) => yFormat(v).length), 1);
  const widest = Math.max(
    0,
    ...series.map((s) => {
      const t = endShown(s);
      return t === null ? 0 : textWidth(t) + ((s.points.at(-1)?.x ?? Infinity) < xExtent[1] ? KEY_W : 0);
    }),
  );
  const labelW = showEnds ? Math.min(GUTTER_MAX, widest + 6) + LEAD - 6 : 0;
  return { top: (yLabel && !capInPlot) || band ? 24 : 8, right: 12 + labelW, bottom: xLabel ? 36 : 22, left: Math.ceil(longest * 7) + 14 };
}

/** True when a linear y-axis caption fits inside the headroom above the highest y tick. */
export function capInPlotOf(
  yLabel: string | undefined,
  band: boolean,
  yLog: boolean,
  yTickValues: number[],
  yExtent: [number, number],
  height: number,
  xLabel: string | undefined,
): boolean {
  if (!yLabel || band || yLog || !yTickValues.length) return false;
  const span = yExtent[1] - yExtent[0];
  return span > 0 && ((yExtent[1] - Math.max(...yTickValues)) / span) * (height - 8 - (xLabel ? 36 : 22)) >= 16;
}

/** X ticks: integer steps when `xInteger` fits, else nice ticks landing on fixed domains when possible. */
export function xTicksOf(width: number, xTicks: number, xExtent: [number, number], xInteger: boolean, xDomain: [number, number] | undefined): number[] {
  const want = Math.max(2, Math.min(xTicks, Math.floor(width / 70)));
  const [lo, hi] = xExtent;
  if (xInteger && hi - lo <= want) {
    const out: number[] = [];
    for (let v = Math.ceil(lo); v <= Math.floor(hi); v++) out.push(v);
    if (out.length >= 2) return out;
  }
  if (xDomain) {
    for (let c = want; c >= 2; c--) {
      const t = niceTicks(lo, hi, c);
      if (t[t.length - 1] === hi) return t;
    }
  }
  return niceTicks(lo, hi, want);
}

const bandClearOfMark = (x0: number, w: number, mark: { tx: number; anchor: string; label: string } | null) => {
  if (!mark) return true;
  const mw = labelWidth(mark.label);
  const m0 = mark.anchor === 'end' ? mark.tx - mw : mark.tx;
  return x0 + w + 6 <= m0 || m0 + mw + 6 <= x0;
};

/** X phase mark geometry (e.g. "mosaic off") when strictly inside `xExtent`. */
export function markOf(xMark: XMark | undefined, xExtent: [number, number], x: Scale, width: number, margin: Margin) {
  if (!xMark || !(xMark.x > xExtent[0] && xMark.x < xExtent[1])) return null;
  const px = x(xMark.x);
  const end = width - margin.right;
  const before = px + 4 + labelWidth(xMark.label) > end;
  return { px, end, label: xMark.label, tx: before ? px - 4 : px + 4, anchor: before ? 'end' : 'start' };
}

/** X event annotation geometry (e.g. failed epoch), dropping inside the plot top if it would collide with `mark`. */
export function eventOf(
  xEvent: XMark | undefined,
  mark: { tx: number; anchor: string; label: string } | null,
  xExtent: [number, number],
  x: Scale,
  width: number,
  margin: Margin,
) {
  if (!xEvent || !(xEvent.x > xExtent[0] && xEvent.x <= xExtent[1])) return null;
  const px = x(xEvent.x);
  const w = labelWidth(xEvent.label);
  const before = px + 4 + w > width - margin.right;
  const tx = before ? px - 4 : px + 4;
  const inBand = bandClearOfMark(before ? tx - w : tx, w, mark);
  return { px, label: xEvent.label, tx, anchor: before ? 'end' : 'start', ty: inBand ? margin.top - 8 : margin.top + 14 };
}

/** Untrained future region geometry and ETA label position. */
export function futureOf(
  future: Future | undefined,
  mark: { tx: number; anchor: string; label: string } | null,
  xExtent: [number, number],
  x: Scale,
  width: number,
  margin: Margin,
  height: number,
) {
  if (!future || !(future.x < xExtent[1])) return null;
  const end = width - margin.right;
  const px = Math.max(margin.left, x(Math.max(xExtent[0], future.x)));
  if (px >= end) return null;
  const label = future.label ?? '';
  const w = label ? labelWidth(label) : 0;
  const tx = Math.max(margin.left, Math.min(px + 6, end - w - 4));
  const inBand = !label || bandClearOfMark(tx, w, mark);
  return { px, end, top: margin.top, bottom: height - margin.bottom, label, tx, ty: inBand ? margin.top - 8 : margin.top + 14 };
}

/** Leader start radius (px) just outside a series' end mark (and merged best ring, if any). */
export function endRadius(id: string, endDots: boolean, receding: boolean, highlight: string | null, visible: Series[], merges: (string | null)[]): number {
  if (!endDots) return 3;
  const r = receding && id === highlight ? 4 : 3;
  const mark = visible.find((s) => s.id === id)?.end === 'live' ? r + LIVE_GROW : r;
  return (merges.includes(id) ? mark + 3.75 : mark) + 2;
}

/** Places direct end labels against the target y scale (`yTo`) via `placeEnds`. */
export function placedEndsOf(
  showEnds: boolean,
  visible: Series[],
  x: Scale,
  yTo: Scale,
  textWidth: (t: string) => number,
  highlight: string | null,
  margin: Margin,
  width: number,
  height: number,
  placeEnds: ReturnType<typeof memoPlaceEndLabels>,
) {
  if (!showEnds) return [];
  const points = visible
    .flatMap((s, curve) => {
      if (endText(s) === null) return [];
      const p = s.points[s.points.length - 1];
      const py = p && Number.isFinite(p.y) ? yTo(p.y) : NaN;
      const label = endShown(s)!;
      return p && Number.isFinite(py) ? [{ id: s.id, label, x: x(p.x), y: py, curve, w: textWidth(label) }] : [];
    })
    .sort((a, b) => Number(b.id === highlight) - Number(a.id === highlight) || a.x - b.x);
  const curves = visible.map((s) =>
    s.points.flatMap((p) => {
      if (!Number.isFinite(p.y)) return [];
      const py = yTo(p.y);
      return Number.isFinite(py) ? [{ x: x(p.x), y: py }] : [];
    }),
  );
  return placeEnds(points, curves, { x0: margin.left, y0: margin.top, x1: width - 2, y1: height - margin.bottom }, 2, width - margin.right, { gap: LABEL_GAP, lead: LEAD });
}

/** Decorates placed end labels with eased y positions, swatch keys, text inks, and leaders. */
export function endsOf(visible: Series[], placedEnds: ReturnType<typeof placedEndsOf>, y: Scale, receding: boolean, highlight: string | null, endR: (id: string) => number) {
  const byId = new Map(visible.map((s) => [s.id, s]));
  return placedEnds.map((p) => {
    const s = byId.get(p.id);
    const rawAy = s ? y(s.points[s.points.length - 1]?.y ?? NaN) : p.ay;
    const ay = Number.isFinite(rawAy) ? rawAy : p.ay;
    const e = { ...p, y: p.y + ay - p.ay, ay };
    const dim = receding && e.id !== highlight;
    const base = s?.color ?? 'var(--text-secondary)';
    return {
      ...e,
      key: e.detached && s ? s : null,
      tx: e.detached && s ? e.x + KEY_W : e.x,
      color: dim ? 'var(--text-tertiary)' : base,
      text: dim ? 'var(--text-tertiary)' : seriesText(base),
      lead: leaderOf(e, endR(e.id)),
    };
  });
}
