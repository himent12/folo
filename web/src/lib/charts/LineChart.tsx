// Line chart for run, compare, and model screens: linear/log y scale, ticks, markers, hover/touch/keyboard cursor, direct end labels, and legend.
import { scaleLinear, scaleLog } from 'd3-scale';
import { bindable, computed, createUniqueId, css, cubicOut, defaults, effect, For, onCleanup, signal, tick, Tween, untrack } from 'fw';
import { prefs } from '$lib/prefs';
import { motion } from '$lib/ui/motion';
import { nearest } from './downsample';
import { logMinors, MAX_TICKS } from './domain';
import { END_LABELS_MIN, memoPlaceEndLabels } from './endLabels';
import { useReadingHint } from './hint';
import { paintOrder } from './layers';
import { capInPlotOf, endRadius, endsOf, eventOf, futureOf, marginOf, markOf, placedEndsOf, xExtentOf, xTicksOf, yExtentOf, yFormatOf, yTicksOf, type Scale } from './lineAxes';
import { hoverOf, pickNearest, pillOf } from './lineHover';
import { memoPathsOf, mergesOf } from './linePaths';
import { dashOf, inkOf, patternOf, seriesSummary, strokeWidth, type Future, type Marker, type Series, type XMark } from './lineSeries';
import { sameMargin, samePair, stepCursorKey, usePlotPointer } from './pin';
import { textMeasurer } from './textWidth';
import ChartLegend, { ChartTooltip } from './ChartLegend';
import LineEnds, { LineLiveBeats } from './LineEnds';

export type { Future, Marker, Series, XMark };

export interface LineChartProps {
  series: Series[];
  height?: number;
  xDomain?: [number, number];
  yDomain?: [number, number];
  yLog?: boolean;
  yTickValues?: number[];
  yDecimals?: number;
  curve?: 'linear' | 'monotone';
  xFormat?: (x: number) => string;
  yFormat?: (y: number) => string;
  valueFormat?: (y: number) => string;
  xTitle?: (x: number) => string;
  markers?: Marker[];
  xMark?: XMark;
  xEvent?: XMark;
  future?: Future;
  band?: boolean;
  well?: boolean;
  legendBest?: string;
  legend?: boolean;
  yTicks?: number;
  xTicks?: number;
  xInteger?: boolean;
  cursor?: number | null;
  label: string;
  empty?: string | (() => JSX.Element);
  endLabels?: boolean;
  xLabel?: string;
  yLabel?: string;
  legendNote?: string;
  tooltip?: boolean;
  highlight?: string | null;
  recede?: boolean;
  endDots?: boolean;
  hint?: string | null;
  pick?: (s: Series) => boolean;
  picked?: string | null;
  onpick?: (id: string) => void;
}

/** Interactive SVG line chart with linear/log y scaling, easing domains, direct end labels, and synced cursor readout. */
export default function LineChart(props: LineChartProps) {
  const p = defaults(props, {
    height: 200,
    yLog: false,
    curve: 'linear',
    markers: [],
    legend: true,
    yTicks: MAX_TICKS,
    xTicks: 6,
    xInteger: false,
    empty: 'No data yet',
    endLabels: false,
    tooltip: false,
    highlight: null,
    recede: false,
    endDots: false,
    well: true,
  });
  const cursor = bindable(props, 'cursor', null);
  const hint = bindable(props, 'hint', null);
  const picked = bindable(props, 'picked', null);
  const pulseBase = untrack(() => Math.max(0, ...p.markers.map((m) => m.pulse ?? 0)));
  const focusBase = untrack(() => Math.max(0, ...p.markers.map((m) => m.focus ?? 0)));
  const uid = createUniqueId();
  const width = signal(0);

  const visible = computed(() => p.series.filter((s) => s.points.length > 0));
  const hasData = computed(() => visible.get().length > 0);
  const xExtent = computed(() => xExtentOf(p.xDomain, visible.get()), { equals: samePair });
  const yExtent = computed(() => yExtentOf(p.yDomain, visible.get(), p.yLog), { equals: samePair });
  const yTickValues = computed(() => yTicksOf(p.yTickValues, yExtent.get(), p.yLog, p.yTicks));
  const yMinor = computed(() => (p.yLog && !p.yTickValues ? logMinors(yExtent.get()[0], yExtent.get()[1]) : []));
  const yFormat = computed(() => yFormatOf(p.yFormat, p.yLog, yTickValues.get(), p.yDecimals));
  const fmtValue = computed(() => p.valueFormat ?? p.yFormat ?? ((v: number) => String(+v.toFixed(3))));
  const textWidth = textMeasurer();
  const showEnds = computed(() => p.endLabels && width.get() >= END_LABELS_MIN);
  const band = computed(() => !!p.band || !!p.xMark || !!p.xEvent || !!p.future?.label);
  const capInPlot = computed(() => capInPlotOf(p.yLabel, band.get(), p.yLog, yTickValues.get(), yExtent.get(), p.height, p.xLabel));
  const margin = computed(
    () => marginOf(yTickValues.get(), yFormat.get(), xExtent.get(), p.series, textWidth, showEnds.get(), p.yLabel, capInPlot.get(), band.get(), p.xLabel),
    { equals: sameMargin },
  );

  const x = computed(() => scaleLinear().domain(xExtent.get()).range([margin.get().left, Math.max(margin.get().left + 1, width.get() - margin.get().right)]));
  const yEase = new Tween<[number, number]>(untrack(() => yExtent.get()), { easing: cubicOut });
  let eased = untrack(() => ({ d: yExtent.get(), log: p.yLog }));
  effect(() => {
    const d = yExtent.get();
    const log = p.yLog;
    if (samePair(d, eased.d) && log === eased.log) return;
    eased = { d, log };
    untrack(() => void yEase.set(d, { duration: log ? 0 : motion(240) }));
  });
  const yShown = computed(() => (p.yLog ? yExtent.get() : yEase.current));
  const yScale = (d: [number, number]) => (p.yLog ? scaleLog().domain(d) : scaleLinear().domain(d)).range([p.height - margin.get().bottom, margin.get().top]);
  const y = computed<Scale>(() => yScale(yShown.get()));
  const yTo = computed<Scale>(() => yScale(yExtent.get()));
  const xFormat = computed(() => p.xFormat ?? ((v: number) => (xExtent.get()[1] - xExtent.get()[0] < 5 ? String(+v.toFixed(1)) : String(Math.round(v)))));
  const xTickValues = computed(() => xTicksOf(width.get(), p.xTicks, xExtent.get(), p.xInteger, p.xDomain));

  const pathsOf = memoPathsOf();
  const paths = computed(() => pathsOf(visible.get(), p.curve, width.get(), margin.get(), p.height, x.get(), y.get(), p.yLog));
  const placeEnds = memoPlaceEndLabels();
  const placedEnds = computed(() => placedEndsOf(showEnds.get(), visible.get(), x.get(), yTo.get(), textWidth, p.highlight, margin.get(), width.get(), p.height, placeEnds));
  const endR = (id: string) => endRadius(id, p.endDots, receding.get(), p.highlight, visible.get(), merges.get());
  const ends = computed(() => endsOf(visible.get(), placedEnds.get(), y.get(), receding.get(), p.highlight, endR));
  const mark = computed(() => markOf(p.xMark, xExtent.get(), x.get(), width.get(), margin.get()));
  const future = computed(() => futureOf(p.future, mark.get(), xExtent.get(), x.get(), width.get(), margin.get(), p.height));
  const event = computed(() => eventOf(p.xEvent, mark.get(), xExtent.get(), x.get(), width.get(), margin.get()));

  const keyed = computed(() => visible.get().filter((s) => !s.ghost && !s.context && !s.lower));
  const finiteKeyed = computed(() =>
    keyed.get().map((s) => (s.points.every((pt) => Number.isFinite(pt.x) && Number.isFinite(pt.y)) ? s : { ...s, points: s.points.filter((pt) => Number.isFinite(pt.x) && Number.isFinite(pt.y)) })),
  );
  const longestFinite = computed(() => finiteKeyed.get().reduce<Series['points']>((m, s) => (s.points.length > m.length ? s.points : m), []));
  const hover = computed(() => hoverOf(cursor.get(), hasData.get(), xExtent.get(), finiteKeyed.get(), p.xTitle, xFormat.get(), x.get()));

  const spoken = signal('');
  let speakSeq = 0;
  onCleanup(() => speakSeq++);
  const quiet = () => {
    speakSeq++;
    spoken.set('');
  };
  const inPlot = (px: number) => px >= margin.peek().left - 4 && px <= width.peek() - margin.peek().right + 4;
  const pickAt = (px: number, py: number, r: number) => pickNearest(p.pick, inPlot, visible.peek(), x.peek(), y.peek(), px, py, r);

  const ptr = usePlotPointer({
    size: () => ({ w: width.peek(), h: p.height }),
    pinnedPx: () => hover.peek()?.px ?? null,
    onBeforePointer: quiet,
    onClear: () => {
      quiet();
      cursor.set(null);
    },
    onPin(px) {
      if (!inPlot(px)) return false;
      const m = margin.peek();
      const next = x.peek().invert(Math.min(width.peek() - m.right, Math.max(m.left, px)));
      if (hoverOf(next, hasData.peek(), xExtent.peek(), finiteKeyed.peek(), p.xTitle, xFormat.peek(), x.peek()) === null) return false;
      cursor.set(next);
      readingHint.clearTap();
      return true;
    },
    onMove(px, py) {
      cursor.set(inPlot(px) ? x.peek().invert(px) : null);
      if (props.pick) picked.set(pickAt(px, py, 10));
    },
    onLeave() {
      cursor.set(null);
      picked.set(null);
    },
    onClick(e) {
      const id = picked.peek();
      if (id !== null && e.button === 0) {
        ptr.rectCache.clear();
        p.onpick?.(id);
      }
    },
    onTouchUp(px, py, isPinned) {
      picked.set(isPinned ? pickAt(px, py, 20) : null);
    },
  });

  const readingHint = useReadingHint(ptr.svgEl, () => hasData.get(), () => hover.get() !== null);
  effect(() => hint.set(readingHint.text.get()));
  const hasHover = computed(() => hover.get() !== null);
  effect(() => {
    void width.get();
    void p.height;
    void p.highlight;
    void picked.get();
    void hasHover.get();
    void readingHint.text.get();
    ptr.rectCache.clear();
  });
  effect(() => {
    if (cursor.get() === null) {
      quiet();
      ptr.pinned.set(false);
      picked.set(null);
    } else if (hover.get() === null) {
      ptr.pinned.set(false);
    }
  });

  const compact = computed(() => width.get() > 0 && width.get() < 480);
  const pill = computed(() => pillOf(compact.get(), hover.get(), width.get()));
  const summary = computed(() => seriesSummary(keyed.get()));

  function onkeydown(e: KeyboardEvent) {
    const pts = longestFinite.peek();
    const c = cursor.peek();
    const res = stepCursorKey(e, { count: pts.length, current: c === null ? null : nearest(pts, c), shiftStep: 10, active: c !== null || ptr.pinned.peek() });
    if (res === null) return;
    if (res === 'clear') {
      quiet();
      cursor.set(null);
      ptr.pinned.set(false);
      picked.set(null);
      return;
    }
    cursor.set(pts[res]!.x);
    const seq = ++speakSeq;
    void tick().then(() => {
      if (seq !== speakSeq) return;
      const h = hover.peek();
      const fmt = fmtValue.peek();
      spoken.set(h ? `${h.title}: ${h.rows.map((r) => `${r.s.label} ${fmt(r.p.y)}`).join(', ')}` : '');
    });
  }

  const light = computed(() => prefs.resolvedTheme === 'light');
  const receding = computed(() => p.recede && p.highlight !== null && visible.get().some((s) => s.id === p.highlight));
  const contextual = (s: Series) => !!s.context || (receding.get() && s.id !== p.highlight && !s.ghost);
  const widthOf = (s: Series) => strokeWidth(s, receding.get(), p.highlight, light.get());
  const lifted = <T,>(items: T[], id: (t: T) => string): T[] =>
    p.highlight === null ? items : [...items.filter((t) => id(t) !== p.highlight), ...items.filter((t) => id(t) === p.highlight)];
  const merges = computed(() => mergesOf(p.endDots, hasData.get(), p.markers, keyed.get(), x.get(), y.get(), xExtent.get()));
  const mergedInto = (id: string): Marker | null => {
    const i = merges.get().indexOf(id);
    return i < 0 ? null : (p.markers[i] ?? null);
  };
  const tipWidth = signal(160);
  const tipLeft = computed(() => {
    const h = hover.get();
    return h ? h.px + 12 + tipWidth.get() > width.get() - 4 : false;
  });
  const bands = computed(() => paths.get().filter((q) => q.b));
  const lines = computed(() => lifted(paintOrder(paths.get().filter((q) => !q.b), (q) => q.s), (q) => q.s.id));

  return (
    <div class="chart" class:well={p.well}>
      {p.legend && keyed.get().length > 0 ? (
        <ChartLegend
          hintText={readingHint.text.get()}
          hover={hover.get()}
          compact={compact.get()}
          legendNote={p.legendNote}
          best={p.legendBest}
          keyed={keyed.get()}
          fmtValue={fmtValue.get()}
          width={width.get()}
        />
      ) : null}

      <p class="sr-only" aria-live="polite">{spoken.get()}</p>
      {keyed.get().length ? (
        <div class="sr-only">
          <table>
            <caption>{`${p.label}: summary by series. Focus the chart and use the arrow keys to read values point by point.`}</caption>
            <thead><tr><th scope="col">Series</th><th scope="col">Latest</th><th scope="col">Minimum</th><th scope="col">Maximum</th></tr></thead>
            <tbody>
              <For each={summary.get()} key={(row) => row.s.id}>
                {(row) => (
                  <tr>
                    <th scope="row">{row().s.label}</th>
                    <td>{row().last === null ? '—' : fmtValue.get()(row().last!)}</td>
                    <td>{row().lo === null ? '—' : fmtValue.get()(row().lo!)}</td>
                    <td>{row().hi === null ? '—' : fmtValue.get()(row().hi!)}</td>
                  </tr>
                )}
              </For>
            </tbody>
          </table>
        </div>
      ) : null}

      <div class="plot" bind:clientWidth={width} style:height={`${p.height}px`}>
        {width.get() > 0 ? (
          <>
            <svg
              ref={ptr.svgEl}
              class:picking={picked.get() !== null && !!p.onpick}
              width={width.get()}
              height={p.height}
              role="group"
              aria-roledescription="chart"
              aria-label={p.label}
              tabindex={hasData.get() ? 0 : -1}
              {...ptr.handlers}
              onkeydown={onkeydown}
              onfocus={readingHint.onfocus}
              onblur={() => {
                quiet();
                readingHint.clearFocus();
                if (!ptr.pinned.peek()) cursor.set(null);
              }}
            >
              {p.well ? (
                <rect class="well" x={margin.get().left} y={margin.get().top} width={Math.max(0, width.get() - margin.get().right - margin.get().left)} height={Math.max(0, p.height - margin.get().bottom - margin.get().top)} />
              ) : null}
              {future.get() ? (
                <>
                  <rect class="future" x={future.get()!.px} y={future.get()!.top} width={future.get()!.end - future.get()!.px} height={Math.max(0, future.get()!.bottom - future.get()!.top)} />
                  <line class="future-rule" x1={future.get()!.px} x2={future.get()!.px} y1={future.get()!.top} y2={future.get()!.bottom} />
                </>
              ) : null}
              <g class="grid">
                <For each={yMinor.get()} key={(t) => t}>
                  {(t) => <line class="minor" x1={margin.get().left} x2={width.get() - margin.get().right} y1={y.get()(t())} y2={y.get()(t())} />}
                </For>
                <For each={yTickValues.get()} key={(t) => t}>
                  {(t) => <line x1={margin.get().left} x2={width.get() - margin.get().right} y1={y.get()(t())} y2={y.get()(t())} />}
                </For>
              </g>
              <line class="axis" x1={margin.get().left} x2={width.get() - margin.get().right} y1={p.height - margin.get().bottom} y2={p.height - margin.get().bottom} />
              {mark.get() ? (
                <>
                  <defs>
                    <pattern id={`${uid}-hatch`} width="4" height="4" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
                      <line class="hatch" x1="0" y1="0" x2="0" y2="4" />
                    </pattern>
                  </defs>
                  <rect x={mark.get()!.px} y={p.height - margin.get().bottom - 6} width={Math.max(0, mark.get()!.end - mark.get()!.px)} height="6" fill={`url(#${uid}-hatch)`} />
                  <line class="mark-line" x1={mark.get()!.px} x2={mark.get()!.px} y1={margin.get().top - 4} y2={p.height - margin.get().bottom} />
                  <text class="mark-label" x={mark.get()!.tx} y={margin.get().top - 8} text-anchor={mark.get()!.anchor as 'start' | 'end'}>{mark.get()!.label}</text>
                </>
              ) : null}
              {event.get() ? (
                <>
                  <line class="mark-line" x1={event.get()!.px} x2={event.get()!.px} y1={margin.get().top - 4} y2={p.height - margin.get().bottom} />
                  <text class="mark-label" x={event.get()!.tx} y={event.get()!.ty} text-anchor={event.get()!.anchor as 'start' | 'end'}>{event.get()!.label}</text>
                </>
              ) : null}
              {future.get()?.label ? <text class="mark-label" x={future.get()!.tx} y={future.get()!.ty}>{future.get()!.label}</text> : null}
              <g class="ticks">
                <For each={yTickValues.get()} key={(t) => t}>
                  {(t) => <text x={margin.get().left - 8} y={y.get()(t())} dy="0.32em" text-anchor="end">{yFormat.get()(t())}</text>}
                </For>
                <For each={xTickValues.get()} key={(t) => t}>
                  {(t) => <text x={x.get()(t())} y={p.height - margin.get().bottom + 16} text-anchor="middle">{xFormat.get()(t())}</text>}
                </For>
                {p.xLabel ? <text class="x-label" x={(margin.get().left + width.get() - margin.get().right) / 2} y={p.height - 4} text-anchor="middle">{p.xLabel}</text> : null}
                {p.yLabel ? (
                  <text class="x-label" x="0" y={capInPlot.get() && yTickValues.get().length > 0 ? y.get()(Math.max(...yTickValues.get())) - 14 : 10} dy="0.32em" text-anchor="start">
                    {p.yLabel}
                  </text>
                ) : null}
              </g>

              {hasData.get() ? (
                <>
                  <defs>
                    <For each={paths.get()} key={(q) => q.s.id}>
                      {(q) => (
                        <>
                          {q().a ? (
                            <linearGradient id={`${uid}-${q().s.id}`} x1="0" x2="0" y1="0" y2="1">
                              <stop offset="0" class="area-top" style:stop-color={q().s.color} />
                              <stop offset="1" style:stop-color={q().s.color} stop-opacity="0" />
                            </linearGradient>
                          ) : null}
                        </>
                      )}
                    </For>
                    <clipPath id={`${uid}-plot`}>
                      <rect x="0" y="0" width={width.get()} height={Math.max(0, p.height - margin.get().bottom + 1)} />
                    </clipPath>
                  </defs>
                  <g clip-path={`url(#${uid}-plot)`}>
                    <For each={bands.get()} key={(q) => q.s.id}>{(q) => <path class="band" d={q().b} style:fill={q().s.color} />}</For>
                    <For each={lines.get()} key={(q) => q.s.id}>
                      {(q) => {
                        const s = () => q().s;
                        const hl = () => s().id === p.highlight;
                        return (
                          <>
                            {q().a ? <path class="area" d={q().a} fill={`url(#${uid}-${s().id})`} /> : null}
                            {(patternOf(s()) || (receding.get() && hl())) && !s().ghost && !contextual(s()) ? (
                              <path class="halo" d={q().d} style:stroke-width={`${widthOf(s()) + 3}px`} style:stroke-dasharray={dashOf(s(), hl() ? 1.4 : 1)} />
                            ) : null}
                            <path
                              class="line"
                              class:dashed={s().dashed || s().pattern === 'dash' || s().pattern === 'dashdot'}
                              class:dotted={s().pattern === 'dot'}
                              class:thin={s().thin}
                              class:ghost={s().ghost}
                              class:context={contextual(s())}
                              class:emphasis={s().emphasis || (p.highlight !== null && hl())}
                              d={q().d}
                              style:stroke={contextual(s()) ? undefined : inkOf(s())}
                              style:stroke-width={receding.get() && !s().ghost && !s().context ? `${widthOf(s())}px` : undefined}
                              style:stroke-dasharray={dashOf(s(), hl() ? 1.4 : 1)}
                            />
                          </>
                        );
                      }}
                    </For>
                  </g>
                  <LineEnds
                    endDots={p.endDots}
                    keyed={keyed.get()}
                    receding={receding.get()}
                    highlight={p.highlight}
                    contextual={contextual}
                    mergedInto={mergedInto}
                    lifted={lifted}
                    x={x.get()}
                    y={y.get()}
                    pulseBase={pulseBase}
                    focusBase={focusBase}
                    showEnds={showEnds.get()}
                    ends={ends.get()}
                    markers={p.markers}
                    merges={merges.get()}
                    xExtent={xExtent.get()}
                    width={width.get()}
                    margin={margin.get()}
                  />
                  {hover.get() ? (
                    <>
                      <line class="cursor" class:pinned={ptr.pinned.get()} x1={hover.get()!.px} x2={hover.get()!.px} y1={margin.get().top} y2={p.height - margin.get().bottom} />
                      <For each={hover.get()!.rows} key={(r) => r.s.id}>
                        {(r) => (
                          <>
                            {Number.isFinite(r().p.y) && (!p.yLog || r().p.y > 0) && r().p.y >= yShown.get()[0] - 1e-9 ? (
                              <circle class="dot" cx={x.get()(r().p.x)} cy={y.get()(r().p.y)} r="3.5" style:fill={contextual(r().s) ? 'var(--chart-context)' : r().s.color} />
                            ) : null}
                          </>
                        )}
                      </For>
                      {pill.get() ? (
                        <g class="pill" transform={`translate(${pill.get()!.cx},${p.height - margin.get().bottom + 4})`}>
                          <rect x={-pill.get()!.w / 2} y="0" width={pill.get()!.w} height="16" rx="3" />
                          <text y="8" dy="0.32em" text-anchor="middle">{pill.get()!.text}</text>
                        </g>
                      ) : null}
                    </>
                  ) : null}
                </>
              ) : null}
            </svg>

            {hasData.get() ? (
              <LineLiveBeats endDots={p.endDots} keyed={keyed.get()} receding={receding.get()} highlight={p.highlight} x={x.get()} y={y.get()} width={width.get()} height={p.height} />
            ) : null}
            {!hasData.get() ? <p class="empty"><span>{p.empty}</span></p> : null}
            {hover.get() && p.tooltip ? <ChartTooltip hover={hover.get()!} tipLeft={tipLeft.get()} bind:tipWidth={tipWidth} fmtValue={fmtValue.get()} /> : null}
          </>
        ) : null}
      </div>
    </div>
  );
}

css`
  .chart { --plot-bg: var(--bg-panel); display: flex; flex-direction: column; gap: var(--space-2); min-width: 0; }
  .chart.well { --plot-bg: var(--bg-inset); }
  .well { fill: var(--bg-inset); }
  .future { fill: var(--bg-hover); }
  .future-rule { stroke: var(--line-default); stroke-width: 1; shape-rendering: crispEdges; }
  .ticks .x-label { fill: var(--text-tertiary); font-size: var(--type-sm-size); }
  .plot { position: relative; width: 100%; }
  svg { display: block; overflow: visible; touch-action: pan-y; user-select: none; }
  svg.picking { cursor: pointer; }
  .grid line { stroke: var(--chart-grid); stroke-width: 1; shape-rendering: crispEdges; }
  .grid line.minor { stroke-dasharray: 2 3; }
  .axis { stroke: var(--chart-axis); shape-rendering: crispEdges; }
  .mark-line { stroke: var(--chart-axis); stroke-width: 1; shape-rendering: crispEdges; }
  .hatch { stroke: var(--line-strong); stroke-width: 1.5; }
  .mark-label { fill: var(--text-tertiary); font-size: var(--type-sm-size); }
  .ticks text {
    fill: var(--chart-label);
    font-size: var(--type-xs-size); /* small: chart tick */
    font-variant-numeric: tabular-nums;
  }
  .line { fill: none; stroke-width: 1.75; stroke-linejoin: round; stroke-linecap: round; transition: stroke-width var(--dur-fast) var(--ease-standard); }
  .line.dashed { stroke-width: 1.5; }
  :global([data-theme='light']) .line.dashed:not(.thin) { stroke-width: 2; }
  .line.dotted { stroke-width: 2.25; }
  .line.thin { stroke-width: 1; }
  .line.emphasis { stroke-width: 2.75; }
  .line.dotted.emphasis { stroke-width: 3.25; }
  .halo { fill: none; stroke: var(--plot-bg); stroke-linejoin: round; stroke-linecap: round; }
  .line.ghost { stroke-width: 1; opacity: 0.28; }
  .line.context { stroke: var(--chart-context); stroke-width: 1; }
  .band { stroke: none; opacity: 0.16; }
  .area { stroke: none; }
  .area-top { stop-opacity: calc(var(--chart-area-opacity) / var(--chart-area-opacity-default) * 0.08); }
  .cursor { stroke: var(--chart-cursor); stroke-width: 1; stroke-dasharray: 2 2; shape-rendering: crispEdges; }
  .cursor.pinned { stroke-dasharray: none; }
  .dot { stroke: var(--plot-bg); stroke-width: 2; }
  .pill rect { fill: var(--bg-overlay); stroke: var(--line-default); }
  .pill text { fill: var(--text-primary); font-size: var(--type-sm-size); font-variant-numeric: tabular-nums; }
  .empty { position: absolute; inset: 0 var(--space-4) 24px 40px; display: grid; place-items: center; text-align: center; color: var(--text-tertiary); font-size: var(--type-sm-size); }
  .empty span { padding: 0 var(--space-2); background: var(--plot-bg); }
`;
