// Line-chart series types and stroke/ink/label/summary helpers.
import type { Pt } from './downsample';
import { seriesText } from './ink';

export interface Series {
  id: string;
  label: string;
  color: string;
  points: Pt[];
  dashed?: boolean;
  pattern?: 'dash' | 'dot' | 'dashdot';
  area?: boolean;
  thin?: boolean;
  ghost?: boolean;
  context?: boolean;
  emphasis?: boolean;
  front?: boolean;
  endLabel?: string | false;
  end?: 'live' | 'stopped' | 'failed';
  lower?: Pt[];
  rev?: number;
  bounds?: { lo: number; hi: number };
}

/** Best-epoch ring marker with optional one-shot pulse and completion-focus animations. */
export interface Marker {
  x: number;
  y: number;
  label: string;
  quiet?: boolean;
  pulse?: number;
  focus?: number;
}

/** Phase-change or event annotation on the x axis. */
export interface XMark {
  x: number;
  label: string;
}

/** Shaded untrained future region on a live run's planned x axis. */
export interface Future {
  x: number;
  label?: string;
}

/** Direct end label text for a series, or null when suppressed. */
export const endText = (s: Series) => (s.ghost || s.context || s.endLabel === false ? null : (s.endLabel ?? s.label));

/** Formatted end label (name truncated to 18 chars plus full status suffix). */
export const endShown = (s: Series) => {
  const t = endText(s);
  if (t === null) return null;
  const name = t.length > 18 ? `${t.slice(0, 17)}…` : t;
  return s.end ? `${name} · ${s.end}` : name;
};

const PATTERNS = { dash: [6, 3], dot: [0.01, 4.5], dashdot: [7, 3, 0.01, 3] } as const;
const SWATCH = { dash: [3, 4], dot: [0.01, 4.5], dashdot: [4, 3.5, 0.01, 3.5] } as const;

export const patternOf = (s: Series) => s.pattern ?? (s.dashed ? 'dash' : null);
/** Series ink: patterned series use their 4.5:1 text token so dashes/dots stay legible in light themes. */
export const inkOf = (s: Series) => (patternOf(s) ? seriesText(s.color) : s.color);
/** SVG `stroke-dasharray` for a series, optionally scaled by `k` when highlighted. */
export const dashOf = (s: Series, k = 1): string | undefined => {
  const p = patternOf(s);
  return p ? PATTERNS[p].map((v) => +(v * k).toFixed(3)).join(' ') : undefined;
};
export const swatchDash = (s: Series) => {
  const p = patternOf(s);
  return p ? SWATCH[p].join(' ') : undefined;
};

/** Last finite y value in `s`, or null. */
export const latest = (s: Series) => {
  for (let i = s.points.length - 1; i >= 0; i--) if (Number.isFinite(s.points[i]!.y)) return s.points[i]!.y;
  return null;
};

/** Per-series summary (latest, min, max) for screen-reader tables, using O(1) `s.bounds` when present. */
export function seriesSummary(keyed: Series[]) {
  return keyed.map((s) => {
    const last = latest(s);
    if (s.bounds) return { s, last, lo: Number.isFinite(s.bounds.lo) ? s.bounds.lo : null, hi: Number.isFinite(s.bounds.hi) ? s.bounds.hi : null };
    let lo = Infinity;
    let hi = -Infinity;
    for (const p of s.points) {
      if (!Number.isFinite(p.y)) continue;
      if (p.y < lo) lo = p.y;
      if (p.y > hi) hi = p.y;
    }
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
