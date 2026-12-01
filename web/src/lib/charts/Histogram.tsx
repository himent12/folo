// Evenly spaced category-bar histogram with hover/touch-pin/keyboard readout, optional threshold marker, and pure geometry helpers.
import { scaleLinear } from 'd3-scale';
import { computed, css, defaults, effect, Index, signal } from 'fw';
import { ticks as niceTicks } from './downsample';
import { stepCursorKey, usePlotPointer } from './pin';

/** Spaces `n` category bars evenly from `x0` to `x1` (px). */
export const categoryBars = (n: number, x0: number, x1: number): { x: number; w: number }[] => {
  const w = n > 0 ? Math.max(0, x1 - x0) / n : 0;
  return Array.from({ length: n }, (_, i) => ({ x: x0 + i * w, w }));
};

/** Maps value `v` to pixel x on a category axis, clamped to the first and last bar. */
export function edgeX(edges: readonly number[], bars: readonly { x: number; w: number }[], v: number): number {
  const n = bars.length;
  if (!n) return 0;
  if (v <= (edges[0] ?? 0)) return bars[0]!.x;
  for (let i = 0; i < n; i++) {
    const lo = edges[i] ?? 0;
    const hi = edges[i + 1] ?? lo;
    if (v < hi) return bars[i]!.x + ((v - lo) / Math.max(1e-12, hi - lo)) * bars[i]!.w;
  }
  const last = bars[n - 1]!;
  return last.x + last.w;
}

/** Returns the bin index under pixel `px` (or nearest within half a bar width across gaps), else null. */
export function binAt(bars: readonly { x: number; w: number }[], px: number): number | null {
  let best: number | null = null;
  let dist = Infinity;
  bars.forEach((b, i) => {
    const d = px < b.x ? b.x - px : px > b.x + b.w ? px - (b.x + b.w) : 0;
    if (d < dist && d <= Math.max(2, b.w / 2)) {
      dist = d;
      best = i;
    }
  });
  return best;
}

export interface HistogramProps {
  edges: number[];
  counts: number[];
  height?: number;
  color?: string;
  hoverColor?: string;
  binLabel?: (lo: number, hi: number, i: number) => string;
  tickLabel?: (lo: number, hi: number, i: number) => string;
  label: string;
  unit?: string;
  marker?: { x: number; label: string };
  yLabel?: string;
}

/** Interactive SVG histogram with inline readout row, touch pinning, keyboard stepping, and SR data table. */
export default function Histogram(props: HistogramProps) {
  const p = defaults(props, { height: 160, color: 'var(--chart-2)', unit: 'boxes' });
  const width = signal(0);
  const hovered = signal<number | null>(null);
  const safeCount = (c: number) => (Number.isFinite(c) && c > 0 ? c : 0);
  const m = computed(() => ({ top: p.yLabel ? 24 : 8, right: 4, bottom: 20, left: 36 }));
  const max = computed(() => Math.max(1e-9, ...p.counts.map(safeCount)));
  const y = computed(() => scaleLinear().domain([0, max.get()]).nice(4).range([p.height - m.get().bottom, m.get().top]));
  const yt = computed(() => niceTicks(0, y.get().domain()[1] ?? max.get(), 3));
  const bars = computed(() => categoryBars(p.counts.length, m.get().left, width.get() - m.get().right));
  const bw = computed(() => bars.get()[0]?.w ?? 0);
  const name = (i: number) => (p.binLabel ? p.binLabel(p.edges[i] ?? 0, p.edges[i + 1] ?? 0, i) : `${p.edges[i]}–${p.edges[i + 1]}`);
  const tickName = (i: number) => (p.tickLabel ? p.tickLabel(p.edges[i] ?? 0, p.edges[i + 1] ?? 0, i) : name(i));
  const total = computed(() => p.counts.reduce((a, b) => a + safeCount(b), 0));
  const firstBin = computed(() => Math.max(0, p.counts.findIndex((c) => safeCount(c) > 0)));
  const shareOf = (c: number) => (total.get() ? ((safeCount(c) / total.get()) * 100).toFixed(1) : '0');
  const activeHovered = computed(() => {
    const h = hovered.get();
    return h !== null && h >= 0 && h < p.counts.length ? h : null;
  });
  const readout = computed(() => {
    const h = activeHovered.get();
    return h === null ? '' : `${name(h)}: ${safeCount(p.counts[h] ?? 0).toLocaleString('en-US')} ${p.unit}, ${shareOf(p.counts[h] ?? 0)}%`;
  });
  const labelEvery = computed(() => (bw.get() > 34 ? 1 : Math.ceil(34 / Math.max(bw.get(), 1))));

  const geo = computed(() => {
    const mm = m.get();
    const yy = y.get();
    const bs = bars.get();
    const every = labelEvery.get();
    return p.counts.map((raw, i) => {
      const c = safeCount(raw);
      const h = Math.max(c > 0 ? 2 : 0, p.height - mm.bottom - yy(c));
      const b = bs[i] ?? { x: mm.left, w: 0 };
      const gap = Math.min(2, b.w / 6);
      const r = Math.min(2, Math.max(0, (b.w - 2 * gap) / 2));
      return {
        d: `M${b.x + gap},${p.height - mm.bottom} v${-Math.max(0, h - r)} q0,-${r} ${r},-${r} h${Math.max(0, b.w - 2 * gap - 2 * r)} q${r},0 ${r},${r} v${Math.max(0, h - r)} z`,
        tick: i % every === 0 ? { x: b.x + b.w / 2, text: tickName(i) } : null,
      };
    });
  });

  const ptr = usePlotPointer({
    size: () => ({ w: width.peek(), h: p.height }),
    pinnedPx: () => {
      const h = hovered.peek();
      const at = h !== null ? bars.peek()[h] : undefined;
      return at ? at.x + at.w / 2 : null;
    },
    onClear: () => hovered.set(null),
    onPin(px) {
      const i = binAt(bars.peek(), px);
      if (i === null) return false;
      hovered.set(i);
      return true;
    },
    onMove(px, py) {
      const mm = m.peek();
      hovered.set(py >= mm.top && py <= p.height - mm.bottom ? binAt(bars.peek(), px) : null);
    },
    onLeave: () => hovered.set(null),
  });

  effect(() => {
    void width.get();
    void p.height;
    ptr.rectCache.clear();
  });
  effect(() => {
    const n = p.counts.length;
    const h = hovered.peek();
    if (h !== null && h >= n) {
      hovered.set(null);
      ptr.pinned.set(false);
    }
  });

  function onkeydown(e: KeyboardEvent) {
    const cur = hovered.peek();
    const res = stepCursorKey(e, { count: p.counts.length, current: cur, first: firstBin.peek(), shiftStep: 5, active: cur !== null || ptr.pinned.peek() });
    if (res === null) return;
    if (res === 'clear') {
      hovered.set(null);
      ptr.pinned.set(false);
    } else hovered.set(res);
  }

  const tickFmt = (v: number) => (v !== 0 && (y.get().domain()[1] ?? 0) >= 1000 ? `${+(v / 1000).toFixed(1)}k` : String(+v.toFixed(2)));
  const markerX = () => Math.round(edgeX(p.edges, bars.get(), p.marker!.x)) + 0.5;

  return (
    <>
      <p class="readout num" class:at={activeHovered.get() !== null} aria-hidden="true">
        {activeHovered.get() !== null ? (
          <>
            <span class="t">{name(activeHovered.get()!)}</span>
            <span class="v">{`${safeCount(p.counts[activeHovered.get()!] ?? 0).toLocaleString('en-US')} ${p.unit}`}</span>
            <span class="p">{`${shareOf(p.counts[activeHovered.get()!] ?? 0)}%`}</span>
          </>
        ) : (
          <span class="v">{`${total.get().toLocaleString('en-US')} ${p.unit}`}</span>
        )}
      </p>
      <div class="hist" bind:clientWidth={width} style:height={`${p.height}px`}>
        {width.get() > 0 ? (
          <svg
            ref={ptr.svgEl}
            width={width.get()}
            height={p.height}
            role="group"
            aria-roledescription="chart"
            aria-label={`${p.label}. Focus and use the arrow keys to read each bin.`}
            tabindex={p.counts.length > 0 ? 0 : -1}
            {...ptr.handlers}
            onkeydown={onkeydown}
            onfocus={() => p.counts.length > 0 && hovered.set((h) => (h !== null && h < p.counts.length ? h : firstBin.peek()))}
            onblur={() => !ptr.pinned.peek() && hovered.set(null)}
          >
            {p.yLabel ? <text class="y-label" x="0" y="8" dy="0.32em" text-anchor="start">{p.yLabel}</text> : null}
            <Index each={yt.get()}>
              {(t) => (
                <>
                  <line class="grid" x1={m.get().left} x2={width.get() - m.get().right} y1={y.get()(t())} y2={y.get()(t())} />
                  <text class="tick" x={m.get().left - 8} y={y.get()(t())} dy="0.32em" text-anchor="end">{tickFmt(t())}</text>
                </>
              )}
            </Index>
            <Index each={geo.get()}>
              {(g, i) => (
                <>
                  <path class="bar" class:dim={!p.hoverColor && activeHovered.get() !== null && activeHovered.get() !== i} style:fill={p.hoverColor && activeHovered.get() === i ? p.hoverColor : p.color} d={g().d} />
                  {g().tick ? <text class="tick" x={g().tick!.x} y={p.height - 6} text-anchor="middle">{g().tick!.text}</text> : null}
                </>
              )}
            </Index>
            {p.marker && bars.get().length > 0 && Number.isFinite(p.marker.x) ? (
              <>
                <line class="marker" x1={markerX()} x2={markerX()} y1={m.get().top} y2={p.height - m.get().bottom} />
                <text class="marker-label" x={markerX() - 4} y={m.get().top + 8} text-anchor="end">{p.marker.label}</text>
              </>
            ) : null}
            <line class="axis" x1={m.get().left} x2={width.get() - m.get().right} y1={p.height - m.get().bottom} y2={p.height - m.get().bottom} />
          </svg>
        ) : null}
      </div>
      <p class="sr-only" aria-live="polite">{readout.get()}</p>
      <div class="sr-only">
        <table>
          <caption>{p.label}</caption>
          <thead><tr><th scope="col">Bin</th><th scope="col">{p.unit}</th><th scope="col">Share</th></tr></thead>
          <tbody>
            <Index each={p.counts}>
              {(c, i) => <tr><th scope="row">{name(i)}</th><td>{safeCount(c()).toLocaleString('en-US')}</td><td>{`${shareOf(c())}%`}</td></tr>}
            </Index>
          </tbody>
        </table>
      </div>
    </>
  );
}

css`
  .hist { position: relative; width: 100%; }
  svg { display: block; overflow: visible; border-radius: var(--radius-sm); touch-action: pan-y; user-select: none; }
  .readout { display: flex; align-items: baseline; gap: var(--space-2); height: 20px; margin-bottom: var(--space-2); overflow: hidden; white-space: nowrap; font-size: var(--type-sm-size); line-height: 20px; }
  .readout .t { color: var(--text-tertiary); }
  .readout.at .t { color: var(--text-secondary); }
  .readout .v { color: var(--text-primary); }
  .readout .p { color: var(--text-secondary); }
  .y-label { fill: var(--text-tertiary); font-size: var(--type-sm-size); }
  .grid { stroke: var(--chart-grid); shape-rendering: crispEdges; }
  .axis { stroke: var(--chart-axis); shape-rendering: crispEdges; }
  .tick {
    fill: var(--chart-label);
    font-size: var(--type-xs-size); /* small: chart tick */
    font-variant-numeric: tabular-nums;
  }
  .marker { stroke: var(--text-secondary); stroke-dasharray: 3 3; shape-rendering: crispEdges; }
  .marker-label { fill: var(--text-secondary); font-size: var(--type-sm-size); font-variant-numeric: tabular-nums; }
  .bar { transition: opacity var(--dur-fast) var(--ease-standard), fill var(--dur-fast) var(--ease-standard); }
  .bar.dim { opacity: 0.45; }
`;
