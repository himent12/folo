// Decorative trend sparkline for tables and tiles (direct linear SVG paths, zero d3 imports).
import { computed, css, defaults } from 'fw';

export interface SparklineProps {
  values: number[];
  width?: number;
  height?: number;
  color?: string;
  domain?: [number, number];
  fill?: boolean;
  length?: number;
  endColor?: string;
}

const fmt = (n: number) => Number(n.toFixed(2));

/** Direct SVG polyline and closed area paths for a sparkline. */
export function sparklinePaths(values: readonly number[], width: number, height: number, domain?: [number, number], length?: number) {
  let min = Infinity;
  let max = -Infinity;
  let finiteCount = 0;
  for (const v of values) {
    if (!Number.isFinite(v)) continue;
    finiteCount++;
    if (v < min) min = v;
    if (v > max) max = v;
  }
  if (finiteCount < 2) return null;
  const lo = domain?.[0] ?? min;
  const hi = domain?.[1] ?? max;
  const xSpan = Math.max(1, Math.max(length ?? values.length, values.length) - 1);
  const ySpan = hi === lo ? 1 : hi - lo;
  const xOf = (i: number) => fmt(1 + (i / xSpan) * (width - 4));
  const yOf = (v: number) => fmt(height - 2 - ((v - lo) / ySpan) * (height - 4));

  const lineParts: string[] = [];
  const areaParts: string[] = [];
  let run: [number, number][] = [];
  let last: [number, number] = [0, 0];
  const flushRun = () => {
    if (!run.length) return;
    const seg = `M${run[0]![0]},${run[0]![1]}${run.slice(1).map(([px, py]) => `L${px},${py}`).join('')}`;
    lineParts.push(seg);
    if (run.length >= 2) areaParts.push(`${seg}L${run[run.length - 1]![0]},${height}L${run[0]![0]},${height}Z`);
    run = [];
  };
  for (let i = 0; i < values.length; i++) {
    const v = values[i]!;
    if (!Number.isFinite(v)) {
      flushRun();
      continue;
    }
    run.push((last = [xOf(i), yOf(v)]));
  }
  flushRun();
  return { d: lineParts.join(''), a: areaParts.join(''), last };
}

/** Compact SVG sparkline with optional area fill and end dot. */
export default function Sparkline(props: SparklineProps) {
  const p = defaults(props, { width: 80, height: 24, color: 'var(--chart-1)', fill: true });
  const geo = computed(() => sparklinePaths(p.values, p.width, p.height, p.domain, p.length));
  return (
    <svg class="spark" width={p.width} height={p.height} viewBox={`0 0 ${p.width} ${p.height}`} aria-hidden="true">
      {geo.get() ? (
        <>
          {p.fill && geo.get()!.a ? <path class="a" d={geo.get()!.a} style:fill={p.color} /> : null}
          <path class="l" d={geo.get()!.d} style:stroke={p.color} />
          <circle cx={geo.get()!.last[0]} cy={geo.get()!.last[1]} r="2" style:fill={p.endColor ?? p.color} />
        </>
      ) : (
        <line x1="1" x2={p.width - 1} y1={p.height / 2} y2={p.height / 2} class="none" />
      )}
    </svg>
  );
}

css`
  .spark { display: block; overflow: visible; flex-shrink: 0; }
  .l { fill: none; stroke-width: 1.5; stroke-linejoin: round; stroke-linecap: round; }
  .a { opacity: calc(var(--chart-area-opacity) / var(--chart-area-opacity-default) * 0.12); }
  .none { stroke: var(--line-default); stroke-dasharray: 2 3; }
`;
