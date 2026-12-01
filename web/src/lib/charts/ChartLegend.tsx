// Line chart legend readout, floating cursor tooltip, and series line swatch.
import { bindable, computed, css, For, MediaQuery } from 'fw';
import { media } from '$lib/design/tokens';
import type { Pt } from './downsample';
import { inkOf, latest, swatchDash, type Series } from './lineSeries';
import { textMeasurer } from './textWidth';

const GAP = 12;
const INNER = 6;
const SWATCH = 14;
const RING = 10;

/** Columns for `n` legend items when at most `fit` fit on one line (fewest, most-even rows). */
export const legendColumns = (n: number, fit: number): number => Math.ceil(n / Math.ceil(n / Math.max(1, fit)));

/** 12 px line swatch in a series' ink and dash pattern. */
export function SeriesSwatch(props: { s: Series }) {
  return (
    <svg class="swatch" width="14" height="6" viewBox="0 0 14 6" aria-hidden="true">
      <line x1="1" x2="13" y1="3" y2="3" style:stroke={inkOf(props.s)} style:stroke-dasharray={swatchDash(props.s)} />
    </svg>
  );
}

export interface ChartLegendProps {
  hintText: string | null;
  hover: { rows: { s: Series; p: Pt; at: string | null }[]; title: string } | null;
  compact: boolean;
  legendNote: string | undefined;
  keyed: Series[];
  fmtValue: (y: number) => string;
  best?: string;
  width?: number;
}

/** Line chart legend and live cursor readout, wrapping whole items into even grid rows when needed. */
export default function ChartLegend(props: ChartLegendProps) {
  const measure = textMeasurer('regular');
  const phone = new MediaQuery(media.phone, false);
  const restNote = computed(() => (props.compact && !phone.current ? undefined : props.legendNote));
  const cols = computed(() => {
    const w = props.width ?? 0;
    if (w <= 0) return null;
    const fmt = props.fmtValue;
    const items = props.keyed.map((s) => {
      const v = latest(s);
      return SWATCH + INNER + measure(s.label) + INNER + measure(v == null ? '—' : fmt(v));
    });
    if (props.best) items.push(RING + INNER + measure('best') + INNER + measure(props.best));
    if (!items.length) return null;
    const note = restNote.get() ? measure(restNote.get()!) + GAP : 0;
    if (items.reduce((a, b) => a + b, 0) + GAP * (items.length - 1) + note <= w) return null;
    return legendColumns(items.length, Math.floor((w + GAP) / (Math.max(...items) + GAP)));
  });

  return (
    <ul class="legend" class:wrapped={cols.get() !== null} style={{ '--legend-cols': cols.get() ?? undefined }} aria-hidden="true">
      {props.hintText ? (
        <li class="note hint">{props.hintText}</li>
      ) : props.hover && !props.compact ? (
        <li class="note at">{props.hover.title}</li>
      ) : restNote.get() && !props.hover ? (
        <li class="note">{restNote.get()}</li>
      ) : null}
      <For each={props.keyed} key={(s) => s.id}>
        {(s) => {
          const v = () => (props.hover ? props.hover.rows.find((r) => r.s.id === s().id)?.p.y : latest(s()));
          return (
            <li>
              <SeriesSwatch s={s()} />
              <span class="name">{s().label}</span>
              <span class="val">{v() == null ? '—' : props.fmtValue(v()!)}</span>
            </li>
          );
        }}
      </For>
      {props.best ? (
        <li class="best">
          <svg class="ring" width="10" height="10" viewBox="0 0 10 10" aria-hidden="true">
            <circle cx="5" cy="5" r="3.75" />
          </svg>
          <span class="name">best</span>
          <span class="val">{props.best}</span>
        </li>
      ) : null}
    </ul>
  );
}

export interface ChartTooltipProps {
  hover: { rows: { s: Series; p: Pt; at: string | null }[]; px: number; title: string };
  tipLeft: boolean;
  tipWidth?: number;
  fmtValue: (y: number) => string;
}

/** Floating cursor tooltip showing the x title and each series' swatch, label, and value. */
export function ChartTooltip(props: ChartTooltipProps) {
  const tipWidth = bindable(props, 'tipWidth');
  return (
    <div class="tip" class:left={props.tipLeft} style={{ '--x': `${props.hover.px}px` }} role="presentation" bind:clientWidth={tipWidth}>
      <p class="tip-title">{props.hover.title}</p>
      <For each={props.hover.rows} key={(r) => r.s.id}>
        {(r) => (
          <p class="tip-row">
            <SeriesSwatch s={r().s} />
            <span class="name">
              {r().s.label}
              {r().at ? <span class="at">{r().at}</span> : null}
            </span>
            <span class="val">{props.fmtValue(r().p.y)}</span>
          </p>
        )}
      </For>
    </div>
  );
}

css`
  .swatch { flex-shrink: 0; overflow: visible; }
  .swatch line { stroke-width: 2; stroke-linecap: round; }
  svg { display: block; overflow: visible; touch-action: pan-y; }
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
