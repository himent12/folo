// Line chart for run, compare, and model screens: linear/log y scale, ticks, markers, hover/touch/keyboard cursor, direct end labels, live beats, and legend.
import { scaleLinear, scaleLog } from 'd3-scale';
import { bindable, computed, createUniqueId, css, cubicOut, defaults, effect, For, Key, MediaQuery, onCleanup, signal, tick, Tween, untrack } from 'fw';
import { media } from '$lib/design/tokens';
import { prefs } from '$lib/prefs';
import { motion } from '$lib/ui/motion';
import { nearest, type Pt } from './downsample';
import { logMinors, MAX_TICKS } from './domain';
import { END_LABELS_MIN, memoPlaceEndLabels, MORE_ID, textMeasurer } from './endLabels';
import {
  capInPlotOf, dashOf, endMarkInk, endRadius, endsOf, eventOf, futureOf, inkOf, latest, LIVE_GROW, marginOf,
  markOf, memoPathsOf, mergesOf, paintOrder, patternOf, placedEndsOf, seriesSummary, strokeWidth, swatchDash,
  xExtentOf, xTicksOf, yExtentOf, yFormatOf, yTicksOf,
  type Future, type Marker, type Scale, type Series, type XMark,
} from './lineAxes';
import { hoverOf, pickNearest, pillOf } from './lineHover';
import { sameMargin, samePair, stepCursorKey, usePlotPointer, useReadingHint } from './pin';

export type { Future, Marker, Series, XMark };

/** Columns for `n` legend items when at most `fit` fit on one line (fewest, most-even rows). */
export const legendColumns = (n: number, fit: number): number => Math.ceil(n / Math.ceil(n / Math.max(1, fit)));

const bracketsPath = (h: number) => {
  const k = 3.5;
  return `M${-h} ${-h + k}V${-h}H${-h + k}M${h - k} ${-h}H${h}V${-h + k}M${h} ${h - k}V${h}H${h - k}M${-h + k} ${h}H${-h}V${h - k}`;
};

function SeriesSwatch(props: { s: Series }) {
  return (
    <svg class="swatch" width="14" height="6" viewBox="0 0 14 6" aria-hidden="true">
      <line x1="1" x2="13" y1="3" y2="3" style:stroke={inkOf(props.s)} style:stroke-dasharray={swatchDash(props.s)} />
    </svg>
  );
}

function BestRing(props: { r: number; m: Marker; pulseBase: number; focusBase: number }) {
  return (
    <>
      {props.m.pulse && props.m.pulse > props.pulseBase ? <Key when={props.m.pulse}><circle class="pulse" r={props.r} /></Key> : null}
      <circle class="ring" r={props.r} />
      {props.m.focus && props.m.focus > props.focusBase ? <Key when={props.m.focus}><path class="focus" d={bracketsPath(props.r + 4)} /></Key> : null}
    </>
  );
}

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
    height: 200, yLog: false, curve: 'linear', markers: [], legend: true, yTicks: MAX_TICKS,
    xTicks: 6, xInteger: false, empty: 'No data yet', endLabels: false, tooltip: false,
    highlight: null, recede: false, endDots: false, well: true,
  });
  const cursor = bindable(props, 'cursor', null);
  const hint = bindable(props, 'hint', null);
  const picked = bindable(props, 'picked', null);
  const pulseBase = untrack(() => Math.max(0, ...p.markers.map((m) => m.pulse ?? 0)));
  const focusBase = untrack(() => Math.max(0, ...p.markers.map((m) => m.focus ?? 0)));
  const uid = createUniqueId();
  const width = signal(0);
  const phone = new MediaQuery(media.phone, false);

  const visible = computed(() => p.series.filter((s) => s.points.length > 0));
  const hasData = computed(() => visible.get().length > 0);
  const xExtent = computed(() => xExtentOf(p.xDomain, visible.get()), { equals: samePair });
  const yExtent = computed(() => yExtentOf(p.yDomain, visible.get(), p.yLog), { equals: samePair });
  const yTickValues = computed(() => yTicksOf(p.yTickValues, yExtent.get(), p.yLog, p.yTicks));
  const yMinor = computed(() => (p.yLog && !p.yTickValues ? logMinors(yExtent.get()[0], yExtent.get()[1]) : []));
  const yFormat = computed(() => yFormatOf(p.yFormat, p.yLog, yTickValues.get(), p.yDecimals));
  const fmtValue = computed(() => p.valueFormat ?? p.yFormat ?? ((v: number) => String(+v.toFixed(3))));
  const textWidth = textMeasurer();
  const legendMeasure = textMeasurer('regular');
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
    const d = yExtent.get(), log = p.yLog;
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
  const longestFinite = computed(() => finiteKeyed.get().reduce<Pt[]>((m, s) => (s.points.length > m.length ? s.points : m), []));
  const hover = computed(() => hoverOf(cursor.get(), hasData.get(), xExtent.get(), finiteKeyed.get(), p.xTitle, xFormat.get(), x.get()));

  const spoken = signal('');
  let speakSeq = 0;
  onCleanup(() => speakSeq++);
  const quiet = () => { speakSeq++; spoken.set(''); };
  const inPlot = (px: number) => px >= margin.peek().left - 4 && px <= width.peek() - margin.peek().right + 4;
  const pickAt = (px: number, py: number, r: number) => pickNearest(p.pick, inPlot, visible.peek(), x.peek(), y.peek(), px, py, r);

  const ptr = usePlotPointer({
    size: () => ({ w: width.peek(), h: p.height }),
    pinnedPx: () => hover.peek()?.px ?? null,
    onBeforePointer: quiet,
    onClear: () => { quiet(); cursor.set(null); },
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
    onLeave: () => { cursor.set(null); picked.set(null); },
    onClick(e) {
      const id = picked.peek();
      if (id !== null && e.button === 0) (ptr.rectCache.clear(), p.onpick?.(id));
    },
    onTouchUp: (px, py, isPinned) => picked.set(isPinned ? pickAt(px, py, 20) : null),
  });

  const readingHint = useReadingHint(ptr.svgEl, () => hasData.get(), () => hover.get() !== null);
  effect(() => hint.set(readingHint.text.get()));
  const hasHover = computed(() => hover.get() !== null);
  effect(() => {
    void width.get(); void p.height; void p.highlight; void picked.get(); void hasHover.get(); void readingHint.text.get();
    ptr.rectCache.clear();
  });
  effect(() => {
    if (cursor.get() === null) (quiet(), ptr.pinned.set(false), picked.set(null));
    else if (hover.get() === null) ptr.pinned.set(false);
  });

  // Leave the shared epoch readout in a single-series legend when it fits beside the value.
  // Multi-series panels and narrow touch views use the axis pill instead.
  const compact = computed(() => {
    const w = width.get();
    if (w <= 0 || w >= 480) return false;
    const entries = keyed.get();
    if (phone.current || !p.legendNote || entries.length !== 1 || p.legendBest) return true;
    const only = entries[0]!, v = latest(only);
    const item = 26 + legendMeasure(only.label) + legendMeasure(v == null ? '—' : fmtValue.get()(v));
    return item + Math.max(96, legendMeasure(p.legendNote)) + 12 > w;
  });
  const pill = computed(() => pillOf(compact.get(), hover.get(), width.get()));
  const summary = computed(() => seriesSummary(keyed.get()));
  const restNote = computed(() => (compact.get() && !phone.current ? undefined : p.legendNote));
  const legendCols = computed(() => {
    const w = width.get();
    if (w <= 0) return null;
    const fmt = fmtValue.get();
    const items = keyed.get().map((s) => { const v = latest(s); return 26 + legendMeasure(s.label) + legendMeasure(v == null ? '—' : fmt(v)); });
    if (p.legendBest) items.push(22 + legendMeasure('best') + legendMeasure(p.legendBest));
    if (!items.length) return null;
    const note = restNote.get() ? legendMeasure(restNote.get()!) + 12 : 0;
    if (items.reduce((a, b) => a + b, 0) + 12 * (items.length - 1) + note <= w) return null;
    return legendColumns(items.length, Math.floor((w + 12) / (Math.max(...items) + 12)));
  });

  function onkeydown(e: KeyboardEvent) {
    const pts = longestFinite.peek(), c = cursor.peek();
    const res = stepCursorKey(e, { count: pts.length, current: c === null ? null : nearest(pts, c), shiftStep: 10, active: c !== null || ptr.pinned.peek() });
    if (res === null) return;
    if (res === 'clear') return (quiet(), cursor.set(null), ptr.pinned.set(false), picked.set(null));
    cursor.set(pts[res]!.x);
    const seq = ++speakSeq;
    void tick().then(() => {
      if (seq !== speakSeq) return;
      const h = hover.peek(), fmt = fmtValue.peek();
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
  const mergedInto = (id: string): Marker | null => { const i = merges.get().indexOf(id); return i < 0 ? null : (p.markers[i] ?? null); };
  const tipWidth = signal(160);
  const tipLeft = computed(() => { const h = hover.get(); return h ? h.px + 12 + tipWidth.get() > width.get() - 4 : false; });
  const bands = computed(() => paths.get().filter((q) => q.b));
  const lines = computed(() => lifted(paintOrder(paths.get().filter((q) => !q.b), (q) => q.s), (q) => q.s.id));
  const liveSeries = computed(() => (p.endDots ? keyed.get().filter((s) => s.end === 'live') : []));

  return (
    <div class="chart" class:well={p.well}>
      {p.legend && keyed.get().length > 0 ? (
        <ul class="legend" class:wrapped={legendCols.get() !== null} style={{ '--legend-cols': legendCols.get() ?? undefined }} aria-hidden="true">
          {readingHint.text.get() ? (
            <li class="note hint">{readingHint.text.get()}</li>
          ) : hover.get() && !compact.get() ? (
            <li class="note at">{hover.get()!.title}</li>
          ) : restNote.get() && !hover.get() ? (
            <li class="note">{restNote.get()}</li>
          ) : null}
          <For each={keyed.get()} key={(s) => s.id}>
            {(s) => {
              const v = () => (hover.get() ? hover.get()!.rows.find((r) => r.s.id === s().id)?.p.y : latest(s()));
              return (
                <li>
                  <SeriesSwatch s={s()} />
                  <span class="name">{s().label}</span>
                  <span class="val">{v() == null ? '—' : fmtValue.get()(v()!)}</span>
                </li>
              );
            }}
          </For>
          {p.legendBest ? (
            <li class="best">
              <svg class="ring" width="10" height="10" viewBox="0 0 10 10" aria-hidden="true"><circle cx="5" cy="5" r="3.75" /></svg>
              <span class="name">best</span>
              <span class="val">{p.legendBest}</span>
            </li>
          ) : null}
        </ul>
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
              onblur={() => { quiet(); readingHint.clearFocus(); if (!ptr.pinned.peek()) cursor.set(null); }}
            >
              {p.well ? <rect class="well" x={margin.get().left} y={margin.get().top} width={Math.max(0, width.get() - margin.get().right - margin.get().left)} height={Math.max(0, p.height - margin.get().bottom - margin.get().top)} /> : null}
              {future.get() ? (
                <>
                  <rect class="future" x={future.get()!.px} y={future.get()!.top} width={future.get()!.end - future.get()!.px} height={Math.max(0, future.get()!.bottom - future.get()!.top)} />
                  <line class="future-rule" x1={future.get()!.px} x2={future.get()!.px} y1={future.get()!.top} y2={future.get()!.bottom} />
                </>
              ) : null}
              <g class="grid">
                <For each={yMinor.get()} key={(t) => t}>{(t) => <line class="minor" x1={margin.get().left} x2={width.get() - margin.get().right} y1={y.get()(t())} y2={y.get()(t())} />}</For>
                <For each={yTickValues.get()} key={(t) => t}>{(t) => <line x1={margin.get().left} x2={width.get() - margin.get().right} y1={y.get()(t())} y2={y.get()(t())} />}</For>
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
                <For each={yTickValues.get()} key={(t) => t}>{(t) => <text x={margin.get().left - 8} y={y.get()(t())} dy="0.32em" text-anchor="end">{yFormat.get()(t())}</text>}</For>
                <For each={xTickValues.get()} key={(t) => t}>{(t) => <text x={x.get()(t())} y={p.height - margin.get().bottom + 16} text-anchor="middle">{xFormat.get()(t())}</text>}</For>
                {p.xLabel ? <text class="x-label" x={(margin.get().left + width.get() - margin.get().right) / 2} y={p.height - 4} text-anchor="middle">{p.xLabel}</text> : null}
                {p.yLabel ? <text class="x-label" x="0" y={capInPlot.get() && yTickValues.get().length > 0 ? y.get()(Math.max(...yTickValues.get())) - 14 : 10} dy="0.32em" text-anchor="start">{p.yLabel}</text> : null}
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
                    <clipPath id={`${uid}-plot`}><rect x="0" y="0" width={width.get()} height={Math.max(0, p.height - margin.get().bottom + 1)} /></clipPath>
                  </defs>
                  <g clip-path={`url(#${uid}-plot)`}>
                    <For each={bands.get()} key={(q) => q.s.id}>{(q) => <path class="band" d={q().b} style:fill={q().s.color} />}</For>
                    <For each={lines.get()} key={(q) => q.s.id}>
                      {(q) => {
                        const s = () => q().s, hl = () => s().id === p.highlight;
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
                  {p.endDots ? (
                    <For each={lifted(paintOrder(keyed.get(), (s) => s), (s) => s.id)} key={(s) => s.id}>
                      {(s) => {
                        const pt = () => s().points[s().points.length - 1];
                        const r = () => (receding.get() && s().id === p.highlight ? 4 : 3);
                        const ink = () => (contextual(s()) ? 'var(--chart-context)' : inkOf(s()));
                        const best = () => mergedInto(s().id);
                        const px = () => x.get()(pt()!.x), py = () => y.get()(pt()!.y);
                        const ringR = () => (s().end === 'live' ? r() + LIVE_GROW : r()) + 3;
                        return (
                          <>
                            {pt() && Number.isFinite(pt()!.x) && Number.isFinite(pt()!.y) && Number.isFinite(px()) && Number.isFinite(py()) ? (
                              <>
                                {best() ? <g class="marker" data-merged={s().id} transform={`translate(${px()},${py()})`}><BestRing r={ringR()} m={best()!} pulseBase={pulseBase} focusBase={focusBase} /></g> : null}
                                {s().end === 'failed' ? (
                                  <path class="end-x" d={`M${px() - r()} ${py() - r()}l${2 * r()} ${2 * r()}m0 ${-2 * r()}l${-2 * r()} ${2 * r()}`} style:stroke={endMarkInk(s().end, ink())} />
                                ) : s().end === 'stopped' ? (
                                  <rect class="end-dot" x={px() - r()} y={py() - r()} width={2 * r()} height={2 * r()} style:fill={ink()} />
                                ) : s().end === 'live' ? (
                                  <circle class="end-dot end-live" cx={px()} cy={py()} r={r() + LIVE_GROW} style:fill={endMarkInk(s().end, ink())} />
                                ) : (
                                  <circle class="end-dot" cx={px()} cy={py()} r={r()} style:fill={ink()} />
                                )}
                              </>
                            ) : null}
                          </>
                        );
                      }}
                    </For>
                  ) : null}
                  {showEnds.get() ? (
                    <>
                      <For each={ends.get()} key={(e) => e.id}>{(e) => <>{e().lead ? <line class="leader" x1={e().lead!.x1} y1={e().lead!.y1} x2={e().lead!.x2} y2={e().lead!.y2} style:stroke={e().color} /> : null}</>}</For>
                      <For each={ends.get()} key={(e) => e.id}>
                        {(e) => (
                          <>
                            {e().key ? <line class="end-key" x1={e().x + 1} x2={e().x + 13} y1={e().y} y2={e().y} style:stroke={receding.get() && e().id !== p.highlight ? 'var(--chart-context)' : inkOf(e().key!)} style:stroke-dasharray={swatchDash(e().key!)} /> : null}
                            <text class="end-label" class:hl={e().id === p.highlight} class:more={e().id === MORE_ID} x={e().tx} y={e().y} dy="0.32em" style:fill={e().text}>{e().label}</text>
                          </>
                        )}
                      </For>
                    </>
                  ) : null}
                  <For each={p.markers} key={(m) => m.label + m.x}>
                    {(m, i) => {
                      const at = () => x.get()(m().x), my = () => y.get()(m().y);
                      const right = () => at() > width.get() - margin.get().right - 40, left = () => at() < margin.get().left + 40;
                      return (
                        <>
                          {m().x >= xExtent.get()[0] && m().x <= xExtent.get()[1] && Number.isFinite(at()) && Number.isFinite(my()) && merges.get()[i()] == null ? (
                            <g class="marker" transform={`translate(${at()},${my()})`}>
                              <BestRing r={4.5} m={m()} pulseBase={pulseBase} focusBase={focusBase} />
                              {!m().quiet ? <text y="-10" text-anchor={right() ? 'end' : left() ? 'start' : 'middle'} dx={right() ? 6 : left() ? -6 : 0}>{m().label}</text> : null}
                            </g>
                          ) : null}
                        </>
                      );
                    }}
                  </For>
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

            {hasData.get() && liveSeries.get().length > 0 ? (
              <div class="end-beat-layer" aria-hidden="true">
                <For each={liveSeries.get()} key={(s) => s.id}>
                  {(s) => {
                    const pt = () => s().points[s().points.length - 1];
                    const d = () => 2 * ((receding.get() && s().id === p.highlight ? 4 : 3) + LIVE_GROW) + 1.5;
                    const px = () => x.get()(pt()!.x), py = () => y.get()(pt()!.y);
                    return (
                      <>
                        {pt() && Number.isFinite(pt()!.x) && Number.isFinite(pt()!.y) && Number.isFinite(px()) && Number.isFinite(py()) && px() >= 0 && px() <= width.get() && py() >= 0 && py() <= p.height ? (
                          <span class="end-beat-wrap" style:transform={`translate(${px()}px, ${py()}px)`}>
                            <span class="end-beat" style:width={`${d()}px`} style:height={`${d()}px`} style:margin-left={`${-d() / 2}px`} style:margin-top={`${-d() / 2}px`} />
                          </span>
                        ) : null}
                      </>
                    );
                  }}
                </For>
              </div>
            ) : null}
            {!hasData.get() ? <p class="empty"><span>{p.empty}</span></p> : null}
            {hover.get() && p.tooltip ? (
              <div class="tip" class:left={tipLeft.get()} style={{ '--x': `${hover.get()!.px}px` }} role="presentation" bind:clientWidth={tipWidth}>
                <p class="tip-title">{hover.get()!.title}</p>
                <For each={hover.get()!.rows} key={(r) => r.s.id}>
                  {(r) => (
                    <p class="tip-row">
                      <SeriesSwatch s={r().s} />
                      <span class="name">{r().s.label}{r().at ? <span class="at">{r().at}</span> : null}</span>
                      <span class="val">{fmtValue.get()(r().p.y)}</span>
                    </p>
                  )}
                </For>
              </div>
            ) : null}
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
  .plot > svg { display: block; overflow: visible; touch-action: pan-y; user-select: none; }
  .plot > svg.picking { cursor: pointer; }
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
  .line { fill: none; stroke-width: 2; stroke-linejoin: round; stroke-linecap: round; transition: stroke-width var(--dur-fast) var(--ease-standard); }
  .line.dashed { stroke-width: 1.75; }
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
  .area-top { stop-opacity: calc(var(--chart-area-opacity) / var(--chart-area-opacity-default) * 0.16); }
  .cursor { stroke: var(--chart-cursor); stroke-width: 1; stroke-dasharray: 2 2; shape-rendering: crispEdges; }
  .cursor.pinned { stroke-dasharray: none; }
  .dot { stroke: var(--plot-bg); stroke-width: 2; }
  .pill rect { fill: var(--bg-overlay); stroke: var(--line-default); }
  .pill text { fill: var(--text-primary); font-size: var(--type-sm-size); font-variant-numeric: tabular-nums; }
  .empty { position: absolute; inset: 0 var(--space-4) 24px 40px; display: grid; place-items: center; text-align: center; color: var(--text-tertiary); font-size: var(--type-sm-size); }
  .empty span { padding: 0 var(--space-2); background: var(--plot-bg); }
  .end-dot { stroke: var(--plot-bg, var(--bg-panel)); stroke-width: 1.5; }
  .end-x { fill: none; stroke-width: 2; stroke-linecap: round; filter: drop-shadow(0 0 1px var(--plot-bg, var(--bg-panel))); }
  .end-beat-layer { position: absolute; inset: 0; pointer-events: none; }
  .end-beat-wrap { position: absolute; top: 0; left: 0; width: 0; height: 0; pointer-events: none; }
  .end-beat { display: block; box-sizing: border-box; border-radius: 50%; border: 1.5px solid var(--accent-line); opacity: 0; will-change: transform, opacity; animation: end-beat 2.4s var(--ease-out) infinite; }
  @keyframes end-beat { 0% { opacity: 0.55; transform: scale(1); } 33%, 100% { opacity: 0; transform: scale(2.2); } }
  @media (prefers-reduced-motion: reduce) { .end-beat-layer, .end-beat { display: none; animation: none; will-change: auto; } }
  .end-label { font-size: var(--type-sm-size); font-weight: var(--weight-medium); paint-order: stroke; stroke: var(--plot-bg, var(--bg-panel)); stroke-width: 3px; }
  .end-label.hl { font-weight: var(--weight-semibold); }
  .end-label.more { fill: var(--text-tertiary); font-weight: var(--weight-regular); }
  .end-key { stroke-width: 2; stroke-linecap: round; }
  .leader { stroke-width: 1; stroke-linecap: round; }
  .marker .ring { fill: none; stroke: var(--text-primary); stroke-width: 1.5; }
  .marker:not([data-merged]) .ring { fill: var(--plot-bg, var(--bg-panel)); }
  .marker .pulse { fill: none; stroke: var(--text-primary); stroke-width: 1.5; opacity: 0; transform-origin: 0 0; animation: best-pulse var(--dur-chart) var(--ease-out); }
  @keyframes best-pulse { from { opacity: 0.9; transform: scale(1); } to { opacity: 0; transform: scale(2.4); } }
  .marker .focus { fill: none; stroke: var(--accent-line); stroke-width: 1.5; stroke-linecap: square; opacity: 0; transform-origin: 0 0; animation: best-focus 1s var(--ease-out); }
  @keyframes best-focus { 0% { opacity: 0; transform: scale(1.8); } 20%, 70% { opacity: 1; transform: scale(1); } 100% { opacity: 0; transform: scale(1); } }
  @media (prefers-reduced-motion: reduce) { .marker .pulse, .marker .focus { display: none; } }
  .marker text { fill: var(--text-secondary); font-size: var(--type-sm-size); font-variant-numeric: tabular-nums; paint-order: stroke; stroke: var(--plot-bg, var(--bg-panel)); stroke-width: 3px; }
  .swatch { display: block; flex-shrink: 0; overflow: visible; touch-action: pan-y; }
  .swatch line { stroke-width: 2; stroke-linecap: round; }
  .legend { display: flex; flex-wrap: wrap; gap: var(--space-1) var(--space-3); font-size: var(--type-sm-size); line-height: var(--type-sm-line); }
  .legend.wrapped { display: grid; grid-template-columns: repeat(var(--legend-cols), max-content); }
  .legend.wrapped .note { grid-column: 1 / -1; }
  .legend li { display: inline-flex; align-items: center; gap: 6px; white-space: nowrap; }
  .legend .note { min-width: min(6.5em, 100%); color: var(--text-tertiary); font-variant-numeric: tabular-nums; }
  .legend .note.at { color: var(--text-secondary); }
  .legend .note.hint { min-width: 0; color: var(--text-secondary); }
  .name { color: var(--text-secondary); }
  .ring circle { fill: none; stroke: var(--text-primary); stroke-width: 1.5; }
  .val { color: var(--text-primary); font-variant-numeric: tabular-nums; }
  .tip { position: absolute; top: 0; left: var(--x); transform: translateX(12px); min-width: 140px; padding: 6px 8px; border-radius: var(--radius-md); background: var(--bg-overlay); box-shadow: var(--shadow-md); pointer-events: none; font-size: var(--type-sm-size); line-height: var(--type-sm-line); z-index: 2; white-space: nowrap; }
  .tip.left { transform: translateX(calc(-100% - 12px)); }
  .tip-title { color: var(--text-tertiary); margin-bottom: 2px; font-variant-numeric: tabular-nums; }
  .tip-row { display: flex; align-items: center; gap: 6px; }
  .tip-row .at { margin-left: 6px; color: var(--text-tertiary); font-variant-numeric: tabular-nums; font-size: var(--type-sm-size); }
  .tip-row .name { flex: 1; }
  .tip-row .val { padding-left: var(--space-3); }
`;
