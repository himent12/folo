// Line-end marks (dots, stopped squares, failed crosses, live dots), direct labels with leaders, best markers, and compositor-only live heartbeat rings.
import { computed, css, For, Key } from 'fw';
import { MORE_ID, type Placed } from './endLabels';
import { endMarkInk, LIVE_GROW } from './endMarks';
import { paintOrder } from './layers';
import { inkOf, swatchDash, type Marker, type Series } from './lineSeries';

export type EndLabel = Placed & { key: Series | null; tx: number; color: string; text: string; lead: { x1: number; y1: number; x2: number; y2: number } | null };

export interface LineEndsProps {
  endDots: boolean;
  keyed: Series[];
  receding: boolean;
  highlight: string | null;
  contextual: (s: Series) => boolean;
  mergedInto: (id: string) => Marker | null;
  lifted: (items: Series[], id: (s: Series) => string) => Series[];
  x: (v: number) => number;
  y: (v: number) => number;
  pulseBase: number;
  focusBase: number;
  showEnds: boolean;
  ends: EndLabel[];
  markers: Marker[];
  merges: (string | null)[];
  xExtent: [number, number];
  width: number;
  margin: { top: number; right: number; bottom: number; left: number };
}

const bracketsPath = (h: number) => {
  const k = 3.5;
  return `M${-h} ${-h + k}V${-h}H${-h + k}M${h - k} ${-h}H${h}V${-h + k}M${h} ${h - k}V${h}H${h - k}M${-h + k} ${h}H${-h}V${h - k}`;
};

function BestRing(props: { r: number; m: Marker; pulseBase: number; focusBase: number }) {
  return (
    <>
      {props.m.pulse && props.m.pulse > props.pulseBase ? (
        <Key when={props.m.pulse}><circle class="pulse" r={props.r} /></Key>
      ) : null}
      <circle class="ring" r={props.r} />
      {props.m.focus && props.m.focus > props.focusBase ? (
        <Key when={props.m.focus}><path class="focus" d={bracketsPath(props.r + 4)} /></Key>
      ) : null}
    </>
  );
}

/** Renders line end marks, direct labels/leaders, and best markers inside the chart SVG. */
export default function LineEnds(props: LineEndsProps) {
  return (
    <>
      {props.endDots ? (
        <For each={props.lifted(paintOrder(props.keyed, (s) => s), (s) => s.id)} key={(s) => s.id}>
          {(s) => {
            const p = () => s().points[s().points.length - 1];
            const r = () => (props.receding && s().id === props.highlight ? 4 : 3);
            const ink = () => (props.contextual(s()) ? 'var(--chart-context)' : inkOf(s()));
            const best = () => props.mergedInto(s().id);
            const px = () => props.x(p()!.x);
            const py = () => props.y(p()!.y);
            const ringR = () => (s().end === 'live' ? r() + LIVE_GROW : r()) + 3;
            return (
              <>
                {p() && Number.isFinite(p()!.x) && Number.isFinite(p()!.y) && Number.isFinite(px()) && Number.isFinite(py()) ? (
                  <>
                    {best() ? <g class="marker" data-merged={s().id} transform={`translate(${px()},${py()})`}><BestRing r={ringR()} m={best()!} pulseBase={props.pulseBase} focusBase={props.focusBase} /></g> : null}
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

      {props.showEnds ? (
        <>
          <For each={props.ends} key={(e) => e.id}>
            {(e) => <>{e().lead ? <line class="leader" x1={e().lead!.x1} y1={e().lead!.y1} x2={e().lead!.x2} y2={e().lead!.y2} style:stroke={e().color} /> : null}</>}
          </For>
          <For each={props.ends} key={(e) => e.id}>
            {(e) => (
              <>
                {e().key ? (
                  <line class="end-key" x1={e().x + 1} x2={e().x + 13} y1={e().y} y2={e().y} style:stroke={props.receding && e().id !== props.highlight ? 'var(--chart-context)' : inkOf(e().key!)} style:stroke-dasharray={swatchDash(e().key!)} />
                ) : null}
                <text class="end-label" class:hl={e().id === props.highlight} class:more={e().id === MORE_ID} x={e().tx} y={e().y} dy="0.32em" style:fill={e().text}>{e().label}</text>
              </>
            )}
          </For>
        </>
      ) : null}

      <For each={props.markers} key={(m) => m.label + m.x}>
        {(m, i) => {
          const at = () => props.x(m().x);
          const my = () => props.y(m().y);
          const right = () => at() > props.width - props.margin.right - 40;
          const left = () => at() < props.margin.left + 40;
          return (
            <>
              {m().x >= props.xExtent[0] && m().x <= props.xExtent[1] && Number.isFinite(at()) && Number.isFinite(my()) && props.merges[i()] == null ? (
                <g class="marker" transform={`translate(${at()},${my()})`}>
                  <BestRing r={4.5} m={m()} pulseBase={props.pulseBase} focusBase={props.focusBase} />
                  {!m().quiet ? <text y="-10" text-anchor={right() ? 'end' : left() ? 'start' : 'middle'} dx={right() ? 6 : left() ? -6 : 0}>{m().label}</text> : null}
                </g>
              ) : null}
            </>
          );
        }}
      </For>
    </>
  );
}

export interface LineLiveBeatsProps {
  endDots: boolean;
  keyed: Series[];
  receding: boolean;
  highlight: string | null;
  x: (v: number) => number;
  y: (v: number) => number;
  width: number;
  height: number;
}

/** Compositor-only HTML overlay for live end-mark heartbeat rings (avoids per-frame SVG layouts). */
export function LineLiveBeats(props: LineLiveBeatsProps) {
  const live = computed(() => (props.endDots ? props.keyed.filter((s) => s.end === 'live') : []));
  return (
    <>
      {live.get().length > 0 ? (
        <div class="end-beat-layer" aria-hidden="true">
          <For each={live.get()} key={(s) => s.id}>
            {(s) => {
              const p = () => s().points[s().points.length - 1];
              const d = () => 2 * ((props.receding && s().id === props.highlight ? 4 : 3) + LIVE_GROW) + 1.5;
              const px = () => props.x(p()!.x);
              const py = () => props.y(p()!.y);
              return (
                <>
                  {p() && Number.isFinite(p()!.x) && Number.isFinite(p()!.y) && Number.isFinite(px()) && Number.isFinite(py()) && px() >= 0 && px() <= props.width && py() >= 0 && py() <= props.height ? (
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
    </>
  );
}

css`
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
`;
