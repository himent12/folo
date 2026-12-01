// Back-to-front paint order for line chart series: context/ghost, ordinary (solid -> patterned -> ended, shorter last), front, emphasised.

export interface Layered {
  points: readonly { x: number }[];
  ghost?: boolean;
  context?: boolean;
  emphasis?: boolean;
  front?: boolean;
  dashed?: boolean;
  pattern?: 'dash' | 'dot' | 'dashdot';
  end?: 'live' | 'stopped' | 'failed';
}

const layer = (s: Layered) =>
  s.ghost || s.context ? 0 : s.emphasis ? 6 : s.front ? 5 : 1 + (s.pattern || s.dashed ? 1 : 0) + (s.end === 'failed' || s.end === 'stopped' ? 2 : 0);
const endX = (s: Layered) => s.points[s.points.length - 1]?.x ?? -Infinity;

/** Returns `items` sorted back-to-front in paint order; ties preserve input order. */
export function paintOrder<T>(items: readonly T[], of: (t: T) => Layered): T[] {
  return items
    .map((t, i) => ({ t, i, s: of(t), l: layer(of(t)) }))
    .sort((a, b) => a.l - b.l || (a.l >= 1 && a.l <= 4 ? endX(b.s) - endX(a.s) : 0) || a.i - b.i)
    .map((o) => o.t);
}
