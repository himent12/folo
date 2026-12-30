// The SVG path of a straight-segment line, in the text d3-shape writes for it.
import type { Pt } from './downsample';

/** `.001` to `.999` without their trailing zeros, and nothing for a whole number. */
const FRACTIONS = Array.from({ length: 1000 }, (_, i) => (i ? `.${String(i).padStart(3, '0').replace(/0+$/, '')}` : ''));

/** `v` to three decimals at most: `String(Math.round(v * 1000) / 1000)`, without printing a fraction digit by digit. */
export function coordText(v: number): string {
  const r = Math.round(v * 1000);
  if (!(r > -2147483648 && r < 2147483648)) return String(r / 1000);
  const a = r < 0 ? -r : r, whole = (a / 1000) | 0, text = whole + FRACTIONS[a - whole * 1000]!;
  return r < 0 ? `-${text}` : text;
}

/** d3's `line().defined(defined).x(…).y(…).curve(curveLinear)(points)`: a new run after every gap, and a run of one point closed so its cap shows. */
export function linePath(points: readonly Pt[], defined: (p: Pt) => boolean, x: (v: number) => number, y: (v: number) => number): string | null {
  let d = '', run = 0;
  for (let i = 0; i < points.length; i++) {
    const p = points[i]!;
    if (!defined(p)) { if (run === 1) d += 'Z'; run = 0; continue; }
    d += (run++ ? 'L' : 'M') + coordText(x(p.x)) + ',' + coordText(y(p.y));
  }
  return (run === 1 ? `${d}Z` : d) || null;
}
