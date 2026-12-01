// Benchmark XY plot: lines, dots, interval whiskers, bands, reference lines, labelled marks, count strip, and synced cursor readout.
import { scaleLinear } from 'd3-scale';
import { bindable, computed, css, defaults, effect, For, Index, signal } from 'fw';
import { useReadingHint } from './hint';
import { seriesText } from './ink';
import { sameMargin, sameNums, samePair, stepCursorKey, usePlotPointer } from './pin';
import { spokenAt, type XYMark, type XYPoint, type XYRef, type XYSeries, type XYStrip } from './xy';

export interface XYChartProps {
  label: string;
  series: XYSeries[];
  xDomain: [number, number];
  yDomain: [number, number];
  xTicks: number[];
  yTicks: number[];
  xFormat?: (v: number) => string;
  yFormat?: (v: number) => string;
  xLabel?: string;
  yLabel?: string;
  height?: number;
  refs?: XYRef[];
  band?: { lo: number; hi: number; label: string } | null;
  marks?: XYMark[];
  strip?: XYStrip | null;
  stops?: number[];
  cursor?: number | null;
  highlight?: string | null;
  readout: (cursor: () => number | null, hint: () => string | null) => JSX.Element;
  table: { caption: string; head: string[]; rows: string[][] };
  speak?: (x: number) => string;
}

const STRIP_H = 28;
const DASH = { dash: '6 3', dot: '0.01 4.5' } as const;
const fmt = (v: number) => String(v);

/** Interactive SVG XY chart with whiskers, reference bands/lines, count strip, and touch/keyboard cursor. */
export default function XYChart(props: XYChartProps) {
  const p = defaults(props, { xFormat: fmt, yFormat: fmt, height: 240, refs: [] as XYRef[], band: null, marks: [] as XYMark[], strip: null, highlight: null });
  const cursor = bindable(props, 'cursor', null);
  const width = signal(0);
  const readoutH = signal(0);
  const xDom = computed(() => p.xDomain, { equals: samePair });
  const yDom = computed(() => p.yDomain, { equals: samePair });
  const stops = computed(
    () =>
      (p.stops
        ? p.stops.filter(Number.isFinite)
        : [...new Set(p.series.flatMap((s) => s.points.filter((q) => Number.isFinite(q.x) && q.y !== null && Number.isFinite(q.y)).map((q) => q.x)))]
      ).sort((a, b) => a - b),
    { equals: sameNums },
  );
  const hasStops = computed(() => stops.get().length > 0);
  const m = computed(() => {
    const stripPeak = p.strip ? Math.max(0, ...p.strip.items.map((i) => (Number.isFinite(i.v) && i.v > 0 ? i.v : 0))) : 0;
    const longest = Math.max(1, ...p.yTicks.map((t) => p.yFormat(t).length), p.strip ? String(stripPeak).length : 0);
    return { top: p.yLabel ? 24 : 10, right: 14, bottom: 22 + (p.xLabel ? 16 : 0) + (p.strip ? STRIP_H + 12 : 0), left: Math.ceil(longest * 7) + 14 };
  }, { equals: sameMargin });
  const plotBottom = computed(() => p.height - m.get().bottom);
  const x = computed(() => scaleLinear().domain(xDom.get()).range([m.get().left, Math.max(m.get().left + 1, width.get() - m.get().right)]));
  const y = computed(() => scaleLinear().domain(yDom.get()).range([plotBottom.get(), m.get().top]));
  const clampY = (v: number) => Math.max(yDom.get()[0], Math.min(yDom.get()[1], v));
  const inkOf = (s: XYSeries) => (s.pattern ? seriesText(s.color) : s.color);
  const activeHighlight = computed(() => (p.highlight !== null && p.series.some((t) => t.id === p.highlight) ? p.highlight : null));
  const receded = (s: XYSeries) => activeHighlight.get() !== null && s.id !== activeHighlight.get();

  const pathCache = new Map<string, { points: readonly XYPoint[]; d: string }>();
  let pathScaleKey = '';
  const paths = computed(() => {
    const xx = x.get();
    const yy = y.get();
    const [yLo, yHi] = yDom.get();
    const [xLo, xHi] = xDom.get();
    const mg = m.get();
    const key = `${xLo},${xHi}|${yLo},${yHi}|${width.get()}|${p.height}|${mg.left},${mg.right},${mg.top},${mg.bottom}`;
    if (key !== pathScaleKey) {
      pathScaleKey = key;
      pathCache.clear();
    }
    const out = new Map<string, string>();
    const seen = new Set<string>();
    for (const s of p.series) {
      seen.add(s.id);
      const cached = pathCache.get(s.id);
      if (cached && cached.points === s.points) {
        out.set(s.id, cached.d);
        continue;
      }
      let d = '';
      let pen = false;
      for (const q of s.points) {
        if (!Number.isFinite(q.x) || q.y === null || !Number.isFinite(q.y)) { pen = false; continue; }
        d += `${pen ? 'L' : 'M'}${xx(q.x).toFixed(1)} ${yy(Math.max(yLo, Math.min(yHi, q.y))).toFixed(1)}`;
        pen = true;
      }
      pathCache.set(s.id, { points: s.points, d });
      out.set(s.id, d);
    }
    for (const id of pathCache.keys()) if (!seen.has(id)) pathCache.delete(id);
    return out;
  });

  const ordered = computed(() => [...p.series].sort((a, b) => Number(a.id === p.highlight) - Number(b.id === p.highlight) || Number(!!a.pattern) - Number(!!b.pattern)));
  const stripMax = computed(() => (p.strip ? Math.max(1, ...p.strip.items.map((i) => (Number.isFinite(i.v) && i.v > 0 ? i.v : 0))) : 1));
  const nearestStop = (px: number) => {
    const st = stops.peek();
    const xx = x.peek();
    if (!st.length) return null;
    return st.reduce((best, s) => (Math.abs(xx(s) - px) < Math.abs(xx(best) - px) ? s : best));
  };

  const spoken = signal('');
  const inPlot = (px: number) => px >= m.peek().left - 8 && px <= width.peek() - m.peek().right + 8;
  const ptr = usePlotPointer({
    size: () => ({ w: width.peek(), h: p.height }),
    pinnedPx: () => (cursor.peek() !== null ? x.peek()(cursor.peek()!) : null),
    onBeforePointer: () => spoken.set(''),
    onClear: () => { spoken.set(''); cursor.set(null); },
    onPin(px) {
      if (!inPlot(px)) return false;
      const next = nearestStop(px);
      if (next === null) return false;
      cursor.set(next);
      readingHint.clearTap();
      return true;
    },
    onMove: (px, py) => cursor.set(inPlot(px) && py >= 0 && py <= p.height ? nearestStop(px) : null),
    onLeave: () => cursor.set(null),
  });
  const readingHint = useReadingHint(ptr.svgEl, () => hasStops.get(), () => cursor.get() !== null);

  effect(() => { void width.get(); void p.height; void readoutH.get(); ptr.rectCache.clear(); });
  effect(() => {
    const c = cursor.get();
    if (c === null) { spoken.set(''); ptr.pinned.set(false); }
    else if (!stops.get().includes(c)) { spoken.set(''); ptr.pinned.set(false); cursor.set(null); }
  });

  function onkeydown(e: KeyboardEvent) {
    const st = stops.peek();
    const c = cursor.peek();
    const idx = c === null ? -1 : st.indexOf(c);
    const res = stepCursorKey(e, { count: st.length, current: idx < 0 ? null : idx, shiftStep: 10, active: c !== null || ptr.pinned.peek() });
    if (res === null) return;
    if (res === 'clear') { cursor.set(null); ptr.pinned.set(false); spoken.set(''); return; }
    cursor.set(st[res]!);
    spoken.set(spokenAt(st[res]!, { series: p.series, table: p.table, xFormat: p.xFormat, yFormat: p.yFormat, xLabel: p.xLabel, speak: p.speak }));
  }

  const at = (s: XYSeries, v: number) => s.points.find((q) => q.x === v && Number.isFinite(q.x) && q.y !== null && Number.isFinite(q.y));
  const markPos = (k: XYMark) => {
    const px = x.get()(k.x);
    const py = y.get()(clampY(k.y));
    const side = k.side ?? 'right';
    const [dx, dy, anchor] = side === 'left' ? [-9, 0, 'end'] : side === 'above' ? [0, -12, 'middle'] : side === 'below' ? [0, 15, 'middle'] : [9, 0, 'start'];
    return { px, py, tx: px + dx, ty: py + dy, anchor: anchor as 'start' | 'middle' | 'end' };
  };
  const refGeo = (r: XYRef) => {
    const mg = m.get();
    const right = width.get() - mg.right;
    if (r.axis === 'diagonal') {
      const lo = Math.max(xDom.get()[0], yDom.get()[0]);
      const hi = Math.min(xDom.get()[1], yDom.get()[1]);
      return { x1: x.get()(lo), y1: y.get()(lo), x2: x.get()(hi), y2: y.get()(hi), tx: x.get()(hi) - 4, ty: y.get()(hi) + 14, anchor: 'end' as const };
    }
    if (r.axis === 'y') {
      const py = y.get()(r.value);
      return { x1: mg.left, y1: py, x2: right, y2: py, tx: right - 2, ty: py + (r.below ? 15 : -5), anchor: 'end' as const };
    }
    const px = x.get()(r.value);
    return { x1: px, y1: mg.top, x2: px, y2: plotBottom.get(), tx: px + 5, ty: plotBottom.get() - 6, anchor: undefined };
  };
  const stripBase = () => plotBottom.get() + 12 + STRIP_H;

  return (
    <div class="xy">
      <div class="readout num" bind:clientHeight={readoutH} aria-hidden="true">{p.readout(() => cursor.get(), () => readingHint.text.get())}</div>
      <p class="sr-only" aria-live="polite">{spoken.get()}</p>
      <div class="sr-only">
        <table>
          <caption>{p.table.caption}</caption>
          <thead><tr><Index each={p.table.head}>{(h) => <th scope="col">{h()}</th>}</Index></tr></thead>
          <tbody><Index each={p.table.rows}>{(r) => <tr><Index each={r()}>{(c, k) => <>{k === 0 ? <th scope="row">{c()}</th> : <td>{c()}</td>}</>}</Index></tr>}</Index></tbody>
        </table>
      </div>
      <div class="plot" bind:clientWidth={width} style:height={`${p.height}px`}>
        {width.get() > 0 ? (
          <svg
            ref={ptr.svgEl}
            width={width.get()}
            height={p.height}
            role="group"
            aria-roledescription="chart"
            aria-label={hasStops.get() ? `${p.label}. Focus and use the arrow keys to read it point by point.` : p.label}
            tabindex={hasStops.get() ? 0 : -1}
            {...ptr.handlers}
            onkeydown={onkeydown}
            onfocus={readingHint.onfocus}
            onblur={() => { spoken.set(''); readingHint.clearFocus(); if (!ptr.pinned.peek()) cursor.set(null); }}
          >
            {p.band ? <rect class="band" x={m.get().left} width={Math.max(0, width.get() - m.get().right - m.get().left)} y={y.get()(clampY(p.band.hi))} height={Math.max(1, y.get()(clampY(p.band.lo)) - y.get()(clampY(p.band.hi)))} /> : null}
            <g class="grid"><Index each={p.yTicks}>{(t) => <line x1={m.get().left} x2={width.get() - m.get().right} y1={y.get()(t())} y2={y.get()(t())} />}</Index></g>
            <line class="axis" x1={m.get().left} x2={width.get() - m.get().right} y1={plotBottom.get()} y2={plotBottom.get()} />
            <g class="ticks">
              <Index each={p.yTicks}>{(t) => <text x={m.get().left - 8} y={y.get()(t())} dy="0.32em" text-anchor="end">{p.yFormat(t())}</text>}</Index>
              <Index each={p.xTicks}>{(t) => <text x={x.get()(t())} y={p.height - (p.xLabel ? 20 : 4)} text-anchor="middle">{p.xFormat(t())}</text>}</Index>
              {p.xLabel ? <text class="axis-name" x={(m.get().left + width.get() - m.get().right) / 2} y={p.height - 2} text-anchor="middle">{p.xLabel}</text> : null}
              {p.yLabel ? <text class="axis-name" x="0" y="8" dy="0.32em" text-anchor="start">{p.yLabel}</text> : null}
            </g>
            {p.band ? <text class="band-label" x={width.get() - m.get().right - 6} y={y.get()(clampY(p.band.lo)) - 6} text-anchor="end">{p.band.label}</text> : null}
            <Index each={p.refs}>
              {(r) => {
                const g = () => refGeo(r());
                return (
                  <>
                    <line class="ref" x1={g().x1} y1={g().y1} x2={g().x2} y2={g().y2} />
                    {r().label ? <text class="ref-label" x={g().tx} y={g().ty} text-anchor={g().anchor}>{r().label}</text> : null}
                  </>
                );
              }}
            </Index>
            {p.strip ? (
              <>
                <line class="strip-base" x1={m.get().left} x2={width.get() - m.get().right} y1={stripBase()} y2={stripBase()} />
                <text class="tick-t" x={m.get().left - 8} y={plotBottom.get() + 12} dy="0.7em" text-anchor="end">{stripMax.get()}</text>
                <Index each={p.strip.items}>
                  {(it) => {
                    const v = () => (Number.isFinite(it().v) && it().v > 0 ? it().v : 0);
                    const h = () => (v() > 0 ? Math.max(1, (v() / stripMax.get()) * STRIP_H) : 0);
                    return <rect class="strip-bar" class:on={cursor.get() !== null && cursor.get()! >= it().x0 && cursor.get()! < it().x1 + 1e-9} x={x.get()(it().x0) + 1} width={Math.max(0, x.get()(it().x1) - x.get()(it().x0) - 2)} y={stripBase() - h()} height={h()} rx="1" />;
                  }}
                </Index>
              </>
            ) : null}
            <g class="data">
              <For each={ordered.get()} key={(s) => s.id}>
                {(s) => (
                  <>
                    {s().line !== false ? (
                      <path class="line" class:thin={s().thin} class:context={receded(s())} class:hl={p.highlight === s().id} class:dotted={s().pattern === 'dot'} d={paths.get().get(s().id)} style:stroke={receded(s()) ? undefined : inkOf(s())} style:stroke-dasharray={s().pattern ? DASH[s().pattern!] : undefined} />
                    ) : null}
                    <Index each={s().points}>
                      {(q) => {
                        const valid = () => Number.isFinite(q().x) && q().y !== null && Number.isFinite(q().y!);
                        const px = () => x.get()(q().x);
                        const lo = () => y.get()(clampY(Number.isFinite(q().lo) ? q().lo! : q().y!));
                        const hi = () => y.get()(clampY(Number.isFinite(q().hi) ? q().hi! : q().y!));
                        const col = () => (receded(s()) ? 'var(--chart-context)' : inkOf(s()));
                        return (
                          <>
                            {valid() && (Number.isFinite(q().lo) || Number.isFinite(q().hi)) ? (
                              <g class="whisker" class:context={receded(s())} style:stroke={receded(s()) ? undefined : inkOf(s())}>
                                <line x1={px()} x2={px()} y1={lo()} y2={hi()} />
                                <line x1={px() - 4} x2={px() + 4} y1={lo()} y2={lo()} />
                                <line x1={px() - 4} x2={px() + 4} y1={hi()} y2={hi()} />
                              </g>
                            ) : null}
                            {valid() && (s().dots || q().lo !== undefined || q().r !== undefined || q().hollow) ? (
                              <circle class="pt" class:hollow={q().hollow} cx={px()} cy={y.get()(clampY(q().y!))} r={q().r ?? 3.5} style:fill={q().hollow ? undefined : col()} style:stroke={q().hollow ? col() : undefined} />
                            ) : null}
                          </>
                        );
                      }}
                    </Index>
                  </>
                )}
              </For>
            </g>
            <Index each={p.marks}>
              {(k) => {
                const q = () => markPos(k());
                return <g class="mark"><circle class="ring" cx={q().px} cy={q().py} r="5" /><text x={q().tx} y={q().ty} dy="0.32em" text-anchor={q().anchor}>{k().label}</text></g>;
              }}
            </Index>
            {cursor.get() !== null ? (
              <>
                <line class="cursor" class:pinned={ptr.pinned.get()} x1={x.get()(cursor.get()!)} x2={x.get()(cursor.get()!)} y1={m.get().top} y2={plotBottom.get()} />
                <For each={p.series} key={(s) => s.id}>
                  {(s) => {
                    const q = () => (cursor.get() === null ? undefined : at(s(), cursor.get()!));
                    return <>{q() && q()!.y !== null ? <circle class="dot" cx={x.get()(q()!.x)} cy={y.get()(clampY(q()!.y!))} r="4" style:fill={receded(s()) ? 'var(--chart-context)' : inkOf(s())} /> : null}</>;
                  }}
                </For>
              </>
            ) : null}
          </svg>
        ) : null}
      </div>
    </div>
  );
}

css`
  .xy { display: flex; flex-direction: column; gap: var(--space-2); min-width: 0; }
  .readout { display: flex; flex-wrap: wrap; align-items: center; column-gap: var(--space-1); min-height: 20px; font-size: var(--type-sm-size); line-height: 20px; color: var(--text-secondary); }
  .plot { position: relative; width: 100%; }
  svg { display: block; overflow: visible; touch-action: pan-y; user-select: none; }
  .grid line { stroke: var(--chart-grid); stroke-width: 1; shape-rendering: crispEdges; }
  .axis, .strip-base { stroke: var(--chart-axis); shape-rendering: crispEdges; }
  .ticks text, .tick-t {
    fill: var(--chart-label);
    font-size: var(--type-xs-size); /* small: chart tick */
    font-variant-numeric: tabular-nums;
  }
  .ticks .axis-name { fill: var(--text-tertiary); font-size: var(--type-sm-size); }
  .band { fill: var(--bg-active); }
  .band-label, .ref-label { fill: var(--text-tertiary); font-size: var(--type-sm-size); paint-order: stroke; stroke: var(--bg-panel); stroke-width: 3px; }
  .band-label { stroke: none; }
  .ref { stroke: var(--text-tertiary); stroke-width: 1; stroke-dasharray: 4 3; }
  .strip-bar { fill: var(--text-tertiary); opacity: 0.55; }
  .strip-bar.on { opacity: 1; }
  .line { fill: none; stroke-width: 1.75; stroke-linejoin: round; stroke-linecap: round; }
  .line.thin { stroke-width: 1; }
  .line.dotted { stroke-width: 2.25; }
  .line.hl { stroke-width: 2.75; }
  .line.context { stroke: var(--chart-context); stroke-width: 1; }
  .whisker line { stroke-width: 1.5; stroke-linecap: round; }
  .whisker.context { stroke: var(--chart-context); }
  .pt { stroke: var(--bg-panel); stroke-width: 1.5; }
  .pt.hollow { fill: var(--bg-panel); stroke-width: 1.5; }
  .mark .ring { fill: none; stroke: var(--text-primary); stroke-width: 1.5; }
  .mark text { fill: var(--text-secondary); font-size: var(--type-sm-size); font-variant-numeric: tabular-nums; paint-order: stroke; stroke: var(--bg-panel); stroke-width: 3px; }
  .cursor { stroke: var(--chart-cursor); stroke-width: 1; stroke-dasharray: 2 2; shape-rendering: crispEdges; }
  .cursor.pinned { stroke-dasharray: none; }
  .dot { stroke: var(--bg-panel); stroke-width: 2; }
`;
