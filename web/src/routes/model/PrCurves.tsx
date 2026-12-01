// Precision-recall curves with the per-class table as their legend and inline class tracer chips.
import ArrowLeft from '$icons/arrow-left';
import ArrowRight from '$icons/arrow-right';
import ChevronDown from '$icons/chevron-down';
import Plus from '$icons/plus';
import Search from '$icons/search';
import X from '$icons/x';
import { bindable, computed, createUniqueId, css, defaults, effect, For, MediaQuery, signal, untrack } from 'fw';
import type { Evaluation } from '$lib/api/evaluation';
import { prDomain, PR_ZOOM, UNIT_ZOOM_NOTE } from '$lib/charts/domain';
import LineChart, { type Series } from '$lib/charts/LineChart';
import { classInk, classStroke } from '$lib/design/classInk';
import { media } from '$lib/design/tokens';
import { imagesOf } from '$lib/evaluated';
import { metric, num } from '$lib/format';
import Input from '$lib/ui/Input';
import Segmented from '$lib/ui/Segmented';
import { classMetrics, matchesClass, prContext, prEnvelope, trimPrTail } from './pr';

export interface PrCurvesProps {
  classes: readonly string[];
  ev: Evaluation;
  map50: number | null;
  view?: 'all' | 'curves' | 'classes';
  onviewcurve?: (cls: number) => void;
  onback?: () => void;
  fill?: boolean;
  selected?: number[];
  hovered?: number | null;
  allCurves?: boolean;
  modeInHeader?: boolean;
}

const PLOT_H = 300;
const PHONE_PLOT_H = 190;
const AXES_H = 24 + 36;
const COLS_NARROW = 4;
const ROWS_MAX = 16;
const SIDE_MIN = 1100;
const classOf = (id: string | null) => (id !== null && id.startsWith('c') ? Number(id.slice(1)) : null);

export default function PrCurves(props: PrCurvesProps) {
  const p = defaults(props, { view: 'all', fill: false, modeInHeader: false });
  const selected = bindable(props, 'selected', []);
  const hovered = bindable(props, 'hovered', null);
  const allCurves = bindable(props, 'allCurves', false);
  const plotH = signal(0);

  const phoneQuery = new MediaQuery(media.phone, false);
  const narrow = () => phoneQuery.current;
  const width = signal(0);
  const side = () => p.view === 'all' && width.get() >= SIDE_MIN;

  const many = computed(() => p.classes.length > 10);
  const order = computed(() => {
    const m = many.get();
    return [...p.ev.perClass].sort((a, b) => (m ? b.instances - a.instances : b.ap50 - a.ap50));
  });

  const toggle = (i: number) => {
    const s = selected.peek();
    selected.set(s.includes(i) ? s.filter((x) => x !== i) : [...s, i]);
  };
  const opened = signal<number[]>([]);
  const disclose = (i: number) => opened.set((o) => (o.includes(i) ? o.filter((x) => x !== i) : [...o, i]));
  function viewCurve(i: number) {
    if (!selected.peek().includes(i)) selected.set([...selected.peek(), i]);
    p.onviewcurve?.(i);
  }
  const lit = computed(() => {
    const h = hovered.get();
    const s = selected.get();
    return h !== null && !s.includes(h) ? [...s, h] : s;
  });

  const name = (i: number) => p.classes[i] ?? `class ${i}`;
  const trimmed = computed(() => p.classes.map((_, i) => trimPrTail(p.ev.curves[i] ?? [])));
  const trimmedMean = computed(() => trimPrTail(p.ev.mean));
  const banded = computed(() => many.get() && !allCurves.get());
  const envelope = computed(() => (many.get() ? prEnvelope(trimmed.get()) : null));
  const series = computed<Series[]>(() => {
    const env = envelope.get();
    const l = lit.get();
    return [
      ...(banded.get() && env
        ? [{ id: 'band', label: 'P10–P90 of classes', color: 'var(--text-tertiary)', points: env.upper, lower: env.lower }]
        : p.classes
            .map((_, i) => i)
            .filter((i) => !l.includes(i))
            .map((i) => ({ id: `c${i}`, label: name(i), color: 'var(--chart-context)', context: true, points: trimmed.get()[i]! }))),
      { id: 'mean', label: 'All classes', color: 'var(--text-primary)', points: trimmedMean.get(), emphasis: true },
      ...l.map((i) => ({ id: `c${i}`, label: name(i), color: classStroke(i), points: trimmed.get()[i]!, emphasis: true })),
    ];
  });

  const zoom = computed(() => prDomain(trimmed.get()));
  const plotPx = computed(() => (narrow() ? PHONE_PLOT_H : zoom.get() ? PR_ZOOM.plotPx : PLOT_H));

  const cursor = signal<number | null>(null);
  const picked = signal<string | null>(null);
  let pickedLit = false;
  effect(() => {
    const c = classOf(picked.get());
    untrack(() => {
      if (c !== null || (hovered.get() !== null && pickedLit)) hovered.set(c);
      pickedLit = c !== null;
    });
  });
  const tapped = signal<number | null>(null);
  function onplotup(e: PointerEvent) {
    if (e.pointerType !== 'mouse') queueMicrotask(() => tapped.set(classOf(picked.peek())));
  }
  const traceTapped = () => {
    const t = tapped.peek();
    if (t !== null && !selected.peek().includes(t)) selected.set([...selected.peek(), t]);
    tapped.set(null);
  };
  function at(pts: { x: number; y: number }[]): string {
    const c = cursor.get();
    if (c === null || !pts.length || c > pts[pts.length - 1]!.x + 1e-9) return '—';
    let best = pts[0]!;
    for (const pt of pts) if (Math.abs(pt.x - c) < Math.abs(best.x - c)) best = pt;
    return metric(best.y);
  }

  const meanAp = computed(() => p.map50 ?? p.ev.perClass.reduce((a, c) => a + c.ap50, 0) / Math.max(1, p.ev.perClass.length));
  const apOf = computed(() => new Map(p.ev.perClass.map((c) => [c.class, c.ap50])));

  const uid = createUniqueId();
  const tracing = signal(false);
  const tracerQuery = signal('');
  const tracerList = computed(() => {
    const s = selected.get();
    const q = tracerQuery.get();
    const rest = order.get().map((c) => c.class).filter((i) => !s.includes(i) && matchesClass(name(i), q));
    return [...s, ...(many.get() && !q ? rest.slice(0, 12) : rest)];
  });

  const query = signal('');
  const all = signal(false);
  const listed = computed(() => {
    const q = query.get();
    return order.get().filter((c) => matchesClass(name(c.class), q));
  });
  const rows = computed(() => (all.get() || query.get() || side() ? listed.get() : listed.get().slice(0, ROWS_MAX)));

  const curvesMode = { get: () => (allCurves.get() ? 'all' : 'band') as 'all' | 'band', set: (v: 'all' | 'band') => allCurves.set(v === 'all') };
  const n = () => selected.get().length;
  const traceButton = (cls: string) => (
    <button type="button" class={cls} aria-expanded={tracing.get()} aria-controls={`${uid}-trace`} onclick={() => tracing.set(!tracing.get())}>
      {n() ? <>{n()} {n() === 1 ? 'class' : 'classes'} traced</> : <><Plus size={14} aria-hidden="true" />Trace a class</>}
      <span class="chev" class:open={tracing.get()} aria-hidden="true"><ChevronDown size={14} /></span>
    </button>
  );

  return (
    <div class="pr" class:side={side()} bind:clientWidth={width}>
      <div class="part" class:off={p.view === 'classes'}>
        {p.view === 'curves' && narrow() ? (
          <div class="tools bar">
            <p class="pick num" aria-live="polite">
              {traceButton('view trace')}
              {p.onback ? <button type="button" class="view back" onclick={p.onback}><ArrowLeft size={14} aria-hidden="true" />Back to Classes</button> : null}
              {n() ? <button type="button" class="clear" onclick={() => selected.set([])}>Clear</button> : null}
            </p>
            {many.get() && p.modeInHeader ? (
              <span class="bar-mode">
                <Segmented size="sm" label="Curves shown" bind:value={curvesMode} options={[{ value: 'band', label: 'Band' }, { value: 'all', label: 'All curves' }]} />
              </span>
            ) : null}
          </div>
        ) : null}
        <div class="legend" class:reading={cursor.get() !== null}>
          {cursor.get() === null ? (
            <span class="what">AP50 <span class="what-sub">area under each curve</span></span>
          ) : (
            <span class="what at num"><span class="cur" aria-hidden="true"></span>Precision at recall {cursor.get()!.toFixed(2)}</span>
          )}
          <span class="item">
            <span class="line mean" aria-hidden="true"></span>
            All classes <span class="num">{cursor.get() === null ? metric(meanAp.get()) : at(trimmedMean.get())}</span>
          </span>
          <For each={lit.get()} key={(i) => i}>
            {(i) => (
              <span class="item">
                <span class="line" style:background={classStroke(i())} aria-hidden="true"></span>
                {name(i())} <span class="num">{cursor.get() === null ? metric(apOf.get().get(i())) : at(trimmed.get()[i()] ?? [])}</span>
              </span>
            )}
          </For>
          {tapped.get() !== null && !selected.get().includes(tapped.get()!) ? (
            <button type="button" class="clear trace-pick" onclick={traceTapped}><Plus size={14} aria-hidden="true" />Trace {name(tapped.get()!)}</button>
          ) : classOf(picked.get()) !== null ? (
            <span class="hint">Click to {selected.get().includes(classOf(picked.get())!) ? 'stop tracing' : 'trace'}</span>
          ) : null}
          {banded.get() ? (
            <span class="item band-key"><span class="swatch-band" aria-hidden="true"></span>10th–90th percentile of classes</span>
          ) : null}
          {p.view !== 'classes' && !narrow() ? (
            <>
              {traceButton('view trace mode')}
              {n() ? <button type="button" class="clear" onclick={() => selected.set([])}>Clear</button> : null}
            </>
          ) : null}
          {many.get() && !p.modeInHeader ? (
            <button type="button" class="clear mode" aria-pressed={allCurves.get()} onclick={() => allCurves.set(!allCurves.get())}>
              {allCurves.get() ? 'Show band' : 'All curves'}
            </button>
          ) : null}
        </div>
        {p.view !== 'classes' ? (
          <div class="tracer" id={`${uid}-trace`} role="group" aria-label="Classes to trace" hidden={!tracing.get()}>
            {many.get() ? (
              <div class="filter">
                <Input bind:value={tracerQuery} icon={Search} size="sm" type="search" placeholder="Find a class" aria-label="Find a class to trace" />
              </div>
            ) : null}
            <div class="t-chips">
              <For each={tracerList.get()} key={(i) => i}>
                {(i) => {
                  const on = () => selected.get().includes(i());
                  return (
                    <button
                      type="button"
                      class="t-chip"
                      aria-pressed={on()}
                      aria-label={on() ? `Stop tracing ${name(i())}` : `Trace ${name(i())}`}
                      style={{ '--c': classStroke(i()) }}
                      onclick={() => toggle(i())}
                    >
                      <span class="t-key" aria-hidden="true"></span>
                      <span class="t-name">{name(i())}</span>
                      {on() ? <X size={14} aria-hidden="true" /> : null}
                    </button>
                  );
                }}
              </For>
              {!tracerList.get().length ? <span class="hint">No class matches “{tracerQuery.get()}”</span> : null}
            </div>
          </div>
        ) : null}
        <div class="plot" class:fill={p.fill} bind:clientHeight={plotH} onpointerup={onplotup}>
          <LineChart
            series={series.get()}
            height={p.fill && !narrow() ? Math.max(plotPx.get() + AXES_H, plotH.get() - 24) : plotPx.get() + AXES_H}
            xDomain={[0, 1]}
            yDomain={zoom.get()?.domain ?? [0, 1]}
            yTickValues={zoom.get()?.ticks}
            yDecimals={zoom.get()?.decimals}
            pick={(s) => s.id.startsWith('c')}
            bind:picked={picked}
            onpick={(id) => toggle(classOf(id)!)}
            xFormat={(x) => x.toFixed(1)}
            valueFormat={(y) => y.toFixed(3)}
            xTicks={6}
            yTicks={5}
            xLabel="Recall"
            yLabel={zoom.get() ? `Precision · ${UNIT_ZOOM_NOTE}` : 'Precision'}
            legend={false}
            bind:cursor={cursor}
            empty="No correct detections yet: precision is 0 at every recall."
            label={`Precision-recall curves at IoU 0.5 for ${p.classes.length} classes and the mean over all classes`}
          />
        </div>
      </div>

      <div class="part legend-t" class:off={p.view === 'curves'}>
        <div class="t-in">
          <div class="tools" class:bar={narrow() && !!p.onviewcurve && n() > 0}>
            {many.get() ? (
              <div class="filter">
                <Input bind:value={query} icon={Search} size="sm" type="search" placeholder="Find a class" aria-label="Find a class" />
              </div>
            ) : null}
            <p class="pick num" aria-live="polite">
              {n() ? (
                <>
                  <span>{n()} {n() === 1 ? 'class' : 'classes'} traced</span>
                  {p.onviewcurve ? (
                    <button type="button" class="view to-curve" onclick={() => viewCurve(selected.peek()[selected.peek().length - 1]!)}>
                      {n() === 1 ? 'View curve' : 'View curves'}<ArrowRight size={14} aria-hidden="true" />
                    </button>
                  ) : null}
                  <button type="button" class="clear" onclick={() => selected.set([])}>Clear</button>
                </>
              ) : (
                <span class="hint">{narrow() ? 'Tap a class to trace its curve, the arrow for its details' : side() ? 'Hover a class to see its curve, click to trace it' : 'Select classes to trace their curves'}</span>
              )}
            </p>
          </div>
          <div class="scroll">
            <table class="table dense" class:fixed={narrow() || side()}>
              {narrow() ? (
                <colgroup><col /><col class="c-ap" /><col class="c-ap95" /><col class="c-inst" /></colgroup>
              ) : side() ? (
                <colgroup><col /><col class="s-ap" /><col class="s-ap95" /><col class="s-p" /><col class="s-r" /><col class="s-inst" /></colgroup>
              ) : null}
              <thead>
                <tr>
                  <th scope="col" class="cls-h" style:width={narrow() || side() ? undefined : '224px'}>Class</th>
                  <th scope="col" class="r" style:width={narrow() || side() ? undefined : '96px'}>AP50</th>
                  <th scope="col" class="r" style:width={narrow() || side() ? undefined : '96px'}>AP50-95</th>
                  <th scope="col" class="r hide-sm" style:width={narrow() || side() ? undefined : '96px'}>Precision</th>
                  <th scope="col" class="r hide-sm" style:width={narrow() || side() ? undefined : '96px'}>Recall</th>
                  <th scope="col" class="r" style:width={narrow() || side() ? undefined : '96px'}>Instances</th>
                  {!narrow() && !side() ? <th class="rest" aria-hidden="true"></th> : null}
                </tr>
              </thead>
              <tbody>
                <For
                  each={rows.get()}
                  key={(c) => c.class}
                  fallback={<tr><td colspan={narrow() ? COLS_NARROW : side() ? 6 : 7} class="none">No class matches “{query.get().trim()}”</td></tr>}
                >
                  {(c) => {
                    const on = () => selected.get().includes(c().class);
                    const open = () => narrow() && opened.get().includes(c().class);
                    return (
                      <>
                        <tr
                          class="link"
                          class:on={on()}
                          class:hot={hovered.get() === c().class}
                          onpointerenter={() => hovered.set(c().class)}
                          onpointerleave={() => hovered.set(null)}
                          onclick={() => toggle(c().class)}
                        >
                          <td>
                            <div class="cls-cell">
                              <button
                                type="button"
                                class="cls"
                                data-cls={c().class}
                                aria-pressed={on()}
                                aria-label={`Trace ${name(c().class)}`}
                                onclick={(e) => (e.stopPropagation(), toggle(c().class))}
                                onfocus={() => hovered.set(c().class)}
                                onblur={() => hovered.set(null)}
                              >
                                <span class="sw" style:background={classInk(c().class)} aria-hidden="true"></span>
                                <span class="truncate">{name(c().class)}</span>
                              </button>
                              {narrow() ? (
                                <button
                                  type="button"
                                  class="disc"
                                  data-cls={c().class}
                                  aria-expanded={open()}
                                  aria-controls={`pr-detail-${c().class}`}
                                  aria-label={`${name(c().class)} details`}
                                  onclick={(e) => (e.stopPropagation(), disclose(c().class))}
                                >
                                  <span class="chev" class:open={open()} aria-hidden="true"><ChevronDown size={14} /></span>
                                </button>
                              ) : null}
                            </div>
                          </td>
                          <td class="r">{metric(c().ap50)}</td>
                          <td class="r muted">{metric(c().ap50_95)}</td>
                          <td class="r hide-sm muted">{metric(c().precision)}</td>
                          <td class="r hide-sm muted">{metric(c().recall)}</td>
                          <td class="r muted">{num(c().instances)}</td>
                          {!narrow() && !side() ? <td class="rest" aria-hidden="true"></td> : null}
                        </tr>
                        {open() ? (
                          <tr class="detail" class:on={on()} id={`pr-detail-${c().class}`}>
                            <td colspan={COLS_NARROW}>
                              <dl>
                                <For each={classMetrics(c())} key={(d) => d.label}>
                                  {(d) => <div><dt>{d().label}</dt><dd class="num">{d().value}</dd></div>}
                                </For>
                              </dl>
                              <p class="ctx">{prContext(p.ev.bestF1Conf)}</p>
                            </td>
                          </tr>
                        ) : null}
                      </>
                    );
                  }}
                </For>
              </tbody>
            </table>
          </div>
          {!query.get() && !side() && listed.get().length > ROWS_MAX ? (
            <button type="button" class="more" aria-expanded={all.get()} onclick={() => all.set(!all.get())}>
              {all.get() ? `Show the first ${ROWS_MAX}` : `Show all ${listed.get().length}`}
            </button>
          ) : null}
          <p class="foot">
            Evaluated on {imagesOf(p.ev.source, p.ev.images)} at IoU 0.50. Precision and recall {prContext(p.ev.bestF1Conf, false)}; instances are ground-truth boxes per class.
          </p>
        </div>
      </div>
    </div>
  );
}

css`
  .pr { flex: 1; display: flex; flex-direction: column; min-width: 0; }
  .part, .t-in { display: contents; }
  .part.off { display: none; }
  .pr.side { display: grid; grid-template-columns: minmax(0, 7fr) minmax(0, 5fr); }
  .side > .part { display: flex; flex-direction: column; min-width: 0; }
  .side > .legend-t { position: relative; border-left: 1px solid var(--line-subtle); }
  .side .t-in { position: absolute; inset: 0; display: flex; flex-direction: column; }
  .side .scroll { flex: 1; min-height: 0; overflow-y: auto; overscroll-behavior: contain; }
  .side .scroll thead th { position: sticky; top: 0; z-index: 1; background: var(--bg-panel); }
  .side .cls { max-width: 100%; }
  .side .fixed { table-layout: fixed; }
  .s-ap { width: 56px; }
  .s-ap95 { width: 72px; }
  .s-p { width: 76px; }
  .s-r { width: 60px; }
  .s-inst { width: 84px; }
  .side .scroll :is(th, td):not(:first-child) { padding-left: var(--space-2); }
  .side .scroll :is(th, td):not(:last-child) { padding-right: var(--space-2); }
  .swatch-band { width: 14px; height: 8px; border-radius: 2px; background: var(--text-tertiary); opacity: 0.35; }
  .mode { margin-left: auto; }
  .trace-pick { display: inline-flex; align-items: center; gap: var(--space-1); color: var(--text-primary); }
  .what { display: inline-flex; align-items: center; gap: var(--space-2); min-width: 13em; color: var(--text-secondary); }
  .what-sub, .hint { color: var(--text-tertiary); }
  .what.at, .item .num { color: var(--text-primary); }
  .cur { width: 1px; height: 12px; background: repeating-linear-gradient(to bottom, var(--chart-cursor) 0 2px, transparent 2px 4px); flex-shrink: 0; }
  .legend {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: var(--space-1) var(--space-4);
    min-height: 24px;
    padding: 0 var(--space-4);
    font-size: var(--type-sm-size);
    line-height: var(--type-sm-line);
    color: var(--text-secondary);
  }
  .item { display: inline-flex; align-items: center; gap: var(--space-2); white-space: nowrap; }
  .line { width: 12px; height: 2px; border-radius: 1px; flex-shrink: 0; }
  .line.mean { background: var(--text-primary); }
  .clear { height: 20px; padding: 0 var(--space-2); border-radius: var(--radius-sm); color: var(--text-secondary); }
  .clear:hover, .disc:hover { color: var(--text-primary); background: var(--bg-hover); }
  .tracer { display: grid; gap: var(--space-2); padding: 0 var(--space-4) var(--space-2); }
  .tracer[hidden] { display: none; }
  .t-chips { display: flex; flex-wrap: wrap; gap: var(--space-2); }
  .t-chip {
    display: inline-flex;
    align-items: center;
    gap: var(--space-1-5);
    min-height: 32px;
    max-width: 100%;
    padding: 0 var(--space-3);
    border: 1px solid var(--line-default);
    border-radius: var(--radius-md);
    font-size: var(--type-sm-size);
    color: var(--text-secondary);
  }
  .t-chip[aria-pressed='true'] { padding-right: var(--space-2); background: var(--bg-active); border-color: transparent; color: var(--text-primary); }
  .t-chip :global(svg) { flex-shrink: 0; color: var(--text-tertiary); }
  .t-key { flex-shrink: 0; width: 10px; height: 10px; border: 2px solid var(--text-tertiary); border-radius: 50%; }
  .t-chip[aria-pressed='true'] .t-key { border-color: var(--c); background: var(--c); }
  .t-name { overflow-wrap: anywhere; text-align: left; }
  .tracer .hint { font-size: var(--type-sm-size); }
  .plot { padding: var(--space-2) var(--space-4) var(--space-4); }
  .plot.fill { flex: 1; position: relative; min-height: 384px; }
  .plot.fill > :global(*) { position: absolute; inset: var(--space-2) var(--space-4) var(--space-4); }
  .plot :global(path.line) { stroke-width: 1; }
  .plot :global(path.line.emphasis) { stroke-width: 2; }
  .tools { display: flex; align-items: center; flex-wrap: wrap; gap: var(--space-2) var(--space-4); padding: 0 var(--space-4) var(--space-2); }
  .tools.bar {
    position: sticky;
    top: var(--pick-bottom, var(--size-topbar));
    z-index: 1;
    flex-wrap: nowrap;
    justify-content: space-between;
    background: var(--bg-panel);
  }
  .bar-mode { display: flex; flex-shrink: 0; }
  .tools.bar .pick { flex: 1; flex-wrap: wrap; min-width: 0; }
  .filter { width: 240px; max-width: 100%; }
  .tracer .filter { width: 100%; }
  .pick { display: flex; align-items: center; gap: var(--space-2); min-height: 28px; font-size: var(--type-sm-size); color: var(--text-secondary); }
  .scroll { overflow-x: auto; border-top: 1px solid var(--line-subtle); }
  tr.hot { background: var(--bg-hover); }
  tr.on:not(.detail) { background: var(--bg-active); }
  tr.on.hot { background: linear-gradient(var(--bg-hover), var(--bg-hover)), var(--bg-active); }
  tr.on td:first-child { box-shadow: var(--select-bar); }
  .cls-h { padding-left: calc(var(--space-4) + var(--space-4)); }
  .rest { padding: 0; }
  .cls-cell { display: flex; align-items: center; min-width: 0; }
  .cls { display: flex; align-items: center; gap: var(--space-2); min-width: 0; max-width: 200px; text-align: left; }
  .cls:focus-visible { outline-offset: 2px; }
  .disc { display: grid; place-items: center; flex-shrink: 0; width: 28px; height: 28px; margin-left: auto; border-radius: var(--radius-sm); color: var(--text-tertiary); }
  .view {
    display: inline-flex;
    align-items: center;
    gap: var(--space-1);
    min-height: 28px;
    margin-top: var(--space-2);
    font-size: var(--type-sm-size);
    font-weight: var(--weight-medium);
    color: var(--text-primary);
  }
  .view.to-curve, .view.trace, .view.back { margin-top: 0; }
  .view:hover { text-decoration: underline; text-underline-offset: 3px; text-decoration-color: var(--line-strong); }
  .chev { display: inline-flex; transition: transform var(--dur-fast) var(--ease-standard); }
  .chev.open { transform: rotate(180deg); }
  tr.detail td {
    height: auto;
    padding: var(--space-2) var(--space-4) var(--space-3) calc(var(--space-4) + var(--space-4));
    background: var(--bg-raised);
    box-shadow: inset 0 1px 0 var(--line-subtle);
  }
  tr.detail.on td { box-shadow: var(--select-bar), inset 0 1px 0 var(--line-subtle); }
  .detail dl { display: grid; grid-template-columns: repeat(2, max-content); gap: var(--space-2) var(--space-8); }
  .ctx { margin-top: var(--space-1); font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-tertiary); }
  .detail dt { font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-tertiary); }
  .detail dd { font-size: var(--type-base-size); line-height: var(--type-base-line); color: var(--text-primary); }
  .sw { width: 8px; height: 8px; border-radius: 2px; flex-shrink: 0; }
  .none { text-align: center; color: var(--text-tertiary); }
  .more {
    display: block;
    width: 100%;
    height: var(--control-lg);
    border-top: 1px solid var(--line-subtle);
    font-size: var(--type-sm-size);
    font-weight: var(--weight-medium);
    color: var(--text-secondary);
    transition: background-color var(--dur-fast) var(--ease-standard), color var(--dur-fast) var(--ease-standard);
  }
  .more:hover { background: var(--bg-hover); color: var(--text-primary); }
  .more:focus-visible { outline-offset: -2px; }
  .foot { margin-top: auto; padding: var(--space-3) var(--space-4); border-top: 1px solid var(--line-subtle); font-size: var(--type-sm-size); color: var(--text-tertiary); }
  @media (hover: hover) {
    .t-chip:hover { border-color: var(--line-strong); color: var(--text-primary); }
  }
  @media (pointer: coarse) {
    .more, .clear, tbody td { height: 44px; }
    .cls, .t-chip { min-height: 44px; }
    .disc { width: 44px; height: 44px; margin-right: calc(var(--space-3) * -1); }
    .view { min-height: 44px; margin-top: 0; }
  }
  @media (max-width: 767px) {
    .cls { flex: 1; max-width: none; }
    .fixed { table-layout: fixed; }
    .c-ap { width: 64px; }
    .c-ap95 { width: 80px; }
    .c-inst { width: 88px; }
  }
`;
