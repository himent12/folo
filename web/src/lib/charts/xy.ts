// Types and screen-reader speech formatter for XYChart.

/** Point of an `XYSeries`; optional `lo`/`hi` draw y-interval whiskers. */
export interface XYPoint {
  x: number;
  y: number | null;
  lo?: number;
  hi?: number;
  r?: number;
  hollow?: boolean;
}

export interface XYSeries {
  id: string;
  label: string;
  color: string;
  points: XYPoint[];
  line?: boolean;
  dots?: boolean;
  pattern?: 'dash' | 'dot';
  thin?: boolean;
}

/** Reference line on an XY plot: horizontal (`y`), vertical (`x`), or `diagonal` (y = x). */
export type XYRef =
  | { axis: 'y'; value: number; label?: string; below?: boolean }
  | { axis: 'x'; value: number; label?: string }
  | { axis: 'diagonal'; label?: string };

/** Labelled ring annotation on an XY plot. */
export interface XYMark {
  x: number;
  y: number;
  label: string;
  side?: 'left' | 'right' | 'above' | 'below';
}

/** Count-bar strip rendered under the XY plot on the same x scale. */
export interface XYStrip {
  items: { x0: number; x1: number; v: number }[];
  unit: string;
}

/** Text announced by the live region at cursor stop `c`. */
export function spokenAt(
  c: number,
  o: {
    series: readonly XYSeries[];
    table: { head: readonly string[]; rows: readonly (readonly string[])[] };
    xFormat: (v: number) => string;
    yFormat: (v: number) => string;
    xLabel?: string;
    speak?: (x: number) => string;
  },
): string {
  if (o.speak) return o.speak(c);
  const row = o.table.rows.find((r) => r[0] === o.xFormat(c));
  if (row) return row.map((cell, k) => (k ? `${o.table.head[k]} ${cell}` : cell)).join(', ');
  const parts = o.series.flatMap((s) => {
    const p = s.points.find((q) => Math.abs(q.x - c) < 1e-9 && q.y !== null && Number.isFinite(q.y));
    return p ? [`${s.label} ${o.yFormat(p.y!)}`] : [];
  });
  return `${o.xLabel ?? o.table.head[0] ?? 'At'} ${+c.toFixed(4)}${parts.length ? `: ${parts.join(', ')}` : ''}`;
}
