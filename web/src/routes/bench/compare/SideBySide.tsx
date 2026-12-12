// Side-by-side comparison table/stacked list and aligned dot-plot rows for BenchCompare.
import Check from '$icons/check';
import Copy from '$icons/copy';
import Download from '$icons/download';
import { computed, createUniqueId, css, For, Index, signal } from 'fw';
import type { BenchEntry } from '$lib/api/types';
import { capTicks } from '$lib/charts/domain';
import { num } from '$lib/format';
import Button from '$lib/ui/Button';
import NoValue from '$lib/ui/NoValue';
import Panel from '$lib/ui/Panel';
import Select from '$lib/ui/Select';
import { along, diffAsPrinted, dotOffsets } from '../charts';
import CompareCli from './CompareCli';
import type { Row } from './state';

export interface SideBySideProps {
  benchId?: string;
  shown: BenchEntry[];
  rows: Row[];
  old: boolean[];
  labelOf: (e: BenchEntry) => string;
  best: (key: string, values: (number | null)[], d: number) => Set<number>;
  makeBaseline: (eid: string) => void;
  keyMark: (eid: string) => JSX.Element;
  color: (eid: string) => string;
  onCopyMarkdown?: () => void;
  onDownloadCsv?: () => void;
  copiedMd?: boolean;
  exportDisabled?: boolean;
}

export default function SideBySide(props: SideBySideProps) {
  const baseId = `${createUniqueId()}-base`;
  const baselineOptions = computed(() => props.shown.map((e) => ({ value: e.id, label: props.labelOf(e) })));
  let tableEl: HTMLTableElement | undefined;
  const diffOf = (row: () => Row, v: () => number, i: number) =>
    props.old[i] || props.old[0] || (row().key === 'accuracy' && (!props.shown[i]?.scored || !props.shown[0]?.scored))
      ? null : diffAsPrinted(v(), row().values[0] ?? null, row().d);

  function swapBaseline(eid: string) {
    props.makeBaseline(eid);
    queueMicrotask(() => {
      if (document.activeElement && document.activeElement !== document.body && tableEl?.contains(document.activeElement)) return;
      (tableEl?.querySelector<HTMLButtonElement>('button.swap') ?? tableEl)?.focus();
    });
  }
  const showExport = computed(() => props.shown.length >= 2 && !!(props.onCopyMarkdown || props.onDownloadCsv));
  // Keep scores from different benchmark versions off a shared visual scale.
  const comparable = computed(() => !props.old.some(Boolean));
  const scoreBar = (entry: () => BenchEntry | undefined) => (
    <span class="score-track" aria-hidden="true">
      <span style:width={`${Math.max(0, Math.min(100, entry()?.score?.total ?? 0))}%`} style:background={entry() ? props.color(entry()!.id) : undefined} />
    </span>
  );

  return (
    <Panel
      title="Side by side" meta="change from baseline" pad="none"
      actions={showExport.get() ? () => (
        <span class="sbs-export-actions" data-compare-export-actions>
          {props.onCopyMarkdown ? <Button size="sm" variant="ghost" icon={props.copiedMd ? Check : Copy} disabled={props.exportDisabled} data-compare-copy-md onclick={props.onCopyMarkdown}>{props.copiedMd ? 'Copied' : 'Copy Markdown'}</Button> : null}
          {props.onDownloadCsv ? <Button size="sm" variant="ghost" icon={Download} disabled={props.exportDisabled} data-compare-download-csv onclick={props.onDownloadCsv} aria-label="Download CSV"><span class="csv-label">Download </span>CSV</Button> : null}
        </span>
      ) : undefined}
    >
      <div class="scroll">
        <table ref={(el) => (tableEl = el)} tabindex={-1} class="table cmp" aria-label="Scores and axes side by side">
          <thead>
            <tr>
              <th scope="col" class="lead m-col"><span class="sr-only">Measure</span></th>
              <For each={props.shown} key={(e) => e.id}>
                {(e, i) => (
                  <th scope="col" class="r e-col">
                    <span class="eh">{props.keyMark(e().id)}<span class="eh-n">{props.labelOf(e())}</span></span>{' '}
                    <span class="role">{i() === 0 ? 'Baseline' : <button type="button" class="swap" aria-label={`Make baseline: ${props.labelOf(e())}`} onclick={() => swapBaseline(e().id)}>Make baseline</button>}</span>
                  </th>
                )}
              </For>
            </tr>
          </thead>
          <tbody>
            <For each={props.rows} key={(r) => r.key}>
              {(row) => {
                const b = computed(() => props.best(row().key, row().values, row().d));
                return (
                  <tr class:total={row().key === 'score'}>
                    <th scope="row" class="lead">{row().label}</th>
                    <Index each={row().values}>
                      {(v, i) => (
                        <td class="r num" class:top={b.get().has(i)}>
                          {v() === null ? <NoValue label="not measured" /> : (
                            <>
                              {b.get().has(i) ? <span class="best">best</span> : null}
                              {row().fmt(v()!)}{' '}
                              {i > 0 && diffOf(row, v as () => number, i) ? <span class="dd">{diffOf(row, v as () => number, i)}</span> : null}
                              {row().key === 'score' && comparable.get() ? scoreBar(() => props.shown[i]) : null}
                            </>
                          )}
                        </td>
                      )}
                    </Index>
                  </tr>
                );
              }}
            </For>
          </tbody>
        </table>
      </div>
      {props.shown.length >= 2 ? (
        <div class="sbs-base">
          <label class="sbs-base-lbl" for={baseId}>Baseline</label>
          <Select id={baseId} size="sm" value={props.shown[0]!.id} options={baselineOptions.get()} onchange={(eid) => eid && eid !== props.shown[0]?.id && props.makeBaseline(eid)} />
        </div>
      ) : null}
      <ul class="sbs" aria-label="Scores and axes, entry by entry">
        <For each={props.rows} key={(r) => r.key}>
          {(row) => {
            const b = computed(() => props.best(row().key, row().values, row().d));
            return (
              <li class:total={row().key === 'score'}>
                <span class="sbs-h">{row().label}</span>{' '}
                <span class="sbs-g">
                  <For each={props.shown} key={(e) => e.id}>
                    {(e, i) => {
                      const v = () => row().values[i()] ?? null;
                      return (
                        <span class="sbs-v" class:top={b.get().has(i())}>
                          <span class="sbs-n">{props.keyMark(e().id)}<span>{props.labelOf(e())}</span></span>{' '}
                          <span class="num">
                            {v() === null ? <NoValue label="not measured" /> : (
                              <>
                                {row().fmt(v()!)}
                                <span class="sbs-notes">
                                  {i() > 0 ? (diffOf(row, v as () => number, i()) ? <span class="dd">{diffOf(row, v as () => number, i())}</span> : null) : <span class="dd">baseline</span>}
                                  {b.get().has(i()) ? <span class="dd">best</span> : null}
                                </span>
                              </>
                            )}
                          </span>
                          {row().key === 'score' && comparable.get() && v() !== null ? scoreBar(e) : null}
                        </span>
                      );
                    }}
                  </For>
                </span>
              </li>
            );
          }}
        </For>
      </ul>
      {props.benchId && props.shown.length >= 2 ? <CompareCli benchId={props.benchId} shown={props.shown} old={props.old} labelOf={props.labelOf} /> : null}
    </Panel>
  );
}

export interface DotKey { id: string; name: string; color: string; shape: 'circle' | 'square' | 'diamond' | 'triangle'; }
export interface DotRow { key: string; name: string; values: (number | null)[]; note?: string; graded?: (number | null)[]; truths?: number; }
export interface DotRowsProps {
  rows: DotRow[];
  inline?: boolean;
  keys: DotKey[];
  domain: [number, number];
  format: (v: number) => string;
  tickFormat?: (v: number) => string;
  label: string;
  highlight?: string | null;
  sub?: (key: string) => string;
}

const dotShape = (k: () => DotKey) => (
  <>
    {k().shape === 'circle' ? <circle r="4.5" style:fill={k().color} />
      : k().shape === 'square' ? <rect x="-4" y="-4" width="8" height="8" style:fill={k().color} />
      : k().shape === 'diamond' ? <path d="M0 -5.5 L5.5 0 L0 5.5 L-5.5 0 Z" style:fill={k().color} />
      : <path d="M0 -5 L5 4.5 L-5 4.5 Z" style:fill={k().color} />}
  </>
);

/** Aligned dot plot: one row per condition or class, one shaped mark per compared entry on a shared scale. */
export function DotRows(props: DotRowsProps) {
  const highlight = () => props.highlight ?? null;
  const trackWidth = signal(0);
  const pointed = signal<string | null>(null), spoken = signal('');
  // Generate a single evenly spaced set for grid and labels at the available width.
  const ticks = computed(() => capTicks(props.domain[0], props.domain[1], Math.max(2, Math.min(5, 1 + Math.floor(trackWidth.get() / 32)))));
  const pos = (v: number) => `${(along(props.domain, v) * 100).toFixed(2)}%`;
  const read = computed(() => props.rows.find((r) => r.key === pointed.get()));
  const hasCoverage = computed(() => props.rows.some((r) => !!r.graded));
  const legendHeight = signal(0);
  let listEl: HTMLUListElement | undefined;
  let lastPointer: [number, number] | undefined;

  function inspect(e: PointerEvent, row: DotRow) {
    if (props.inline || e.pointerType === 'touch') return;
    if (lastPointer?.[0] === e.clientX && lastPointer[1] === e.clientY) return;
    lastPointer = [e.clientX, e.clientY];
    pointed.set(row.key);
  }

  function coverage(row: DotRow | undefined, i: number) {
    const n = row?.graded?.[i];
    return n == null ? '' : `${num(n)}${row?.truths != null && row.truths > n ? ` of ${num(row.truths)}` : ''} graded`;
  }

  function readRow(row: DotRow) {
    pointed.set(row.key);
    // Put handheld values with the chosen mark, and reveal the entire row above the fixed dock.
    if (props.inline) queueMicrotask(() => {
      if (pointed.peek() === row.key) listEl?.querySelector('.row.on')?.scrollIntoView?.({ block: 'nearest' });
    });
    spoken.set([row.name, ...props.keys.map((k, i) => [k.name, row.values[i] == null ? 'not run' : props.format(row.values[i]!), coverage(row, i)].filter(Boolean).join(' '))].join(', '));
  }

  function onkeydown(e: KeyboardEvent) {
    const rows = props.rows;
    if (!rows.length) return;
    const i = rows.findIndex((r) => r.key === pointed.peek());
    let j = i;
    if (e.key === 'ArrowDown') j = Math.min(rows.length - 1, i + 1);
    else if (e.key === 'ArrowUp') j = i < 0 ? 0 : Math.max(0, i - 1);
    else if (e.key === 'Home') j = 0;
    else if (e.key === 'End') j = rows.length - 1;
    else if (e.key === 'Escape') { if (i >= 0) e.preventDefault(); pointed.set(null); spoken.set(''); return; }
    else return;
    e.preventDefault();
    readRow(rows[j]!);
    if (!props.inline) listEl?.children[j]?.scrollIntoView?.({ block: 'nearest' });
  }

  const order = computed(() => { const h = highlight(); return props.keys.map((k, i) => ({ k, i })).sort((a, b) => Number(a.k.id === h) - Number(b.k.id === h)); });
  const readText = (i: number) => (!read.get() ? '' : read.get()!.values[i] === null ? 'not run' : props.format(read.get()!.values[i]!));
  const tickText = (t: number) => (props.tickFormat ?? props.format)(t);
  const inlineReadout = () => (
    <p class="readout num" aria-hidden="true">
      {read.get() ? (
        <>
          <span class="t">{read.get()?.name}</span>
          <For each={props.keys} key={(k) => k.id}>
            {(k, i) => (
              <span class="rv">
                <svg class="g" width="12" height="12" viewBox="-6 -6 12 12" aria-hidden="true">{dotShape(k)}</svg>
                <span class="entry">{k().name}</span>
                {read.get()?.graded ? <span class="sample">{coverage(read.get(), i())}</span> : null}
                <span class="score">{readText(i())}</span>
              </span>
            )}
          </For>
        </>
      ) : <span class="t">Tap or point at a row to read its values.</span>}
    </p>
  );

  return (
    <div class="dots" role="group" aria-roledescription="chart" aria-label={`${props.label}. Focus and use the up and down arrow keys to read each row.`} tabindex={0} onkeydown={onkeydown} onblur={() => pointed.set(null)}>
      {props.inline ? (
        <div class="legend" aria-hidden="true">
          <For each={props.keys} key={(k) => k.id}>
            {(k) => <span class="rv"><svg class="g" width="12" height="12" viewBox="-6 -6 12 12">{dotShape(k)}</svg>{k().name}</span>}
          </For>
        </div>
      ) : (
        <div class="readout readings" bind:offsetHeight={legendHeight} style={{ '--entries': props.keys.length }} aria-hidden="true">
          <span class="t">{read.get()?.name ?? 'Point to a row or use ↑ ↓'}</span>
          <For each={props.keys} key={(k) => k.id}>
            {(k, i) => (
              <div class="rv">
                <svg class="g" width="12" height="12" viewBox="-6 -6 12 12">{dotShape(k)}</svg>
                <span class="entry">{k().name}</span>
                <span class="num score">{read.get() ? readText(i()) : '—'}</span>
                {hasCoverage.get() ? <span class="num sample">{coverage(read.get(), i())}</span> : null}
              </div>
            )}
          </For>
        </div>
      )}
      <div class="row axis" aria-hidden="true">
        <span />
        <span class="scale" bind:clientWidth={trackWidth}><For each={ticks.get()} key={(t) => t}>{(t) => <span class="tk num" style:left={pos(t())}>{tickText(t())}</span>}</For></span>
      </div>
      <ul ref={(el) => (listEl = el)} style={{ '--legend-h': props.inline ? '0px' : `${legendHeight.get()}px` }}>
        <For each={props.rows} key={(r) => r.key}>
          {(r) => {
            const offset = computed(() => dotOffsets(props.domain, r().values, trackWidth.get()));
            return <li
              class="row" class:on={pointed.get() === r().key}
              onpointermove={(e) => inspect(e, r())}
              onclick={() => readRow(r())}
            >
              <span class="name"><span class="nm">{r().name}</span>{props.sub ? <span class="sub">{props.sub(r().key)}</span> : null}</span>
              <span class="track" style:height={`${Math.max(28, ...offset.get().map((v) => 2 * Math.abs(v) + 16))}px`}>
                <For each={ticks.get()} key={(t) => t}>{(t) => <span class="grid" style:left={pos(t())} />}</For>
                <For each={order.get()} key={(o) => o.k.id}>
                  {(o) => {
                    const v = () => r().values[o().i] ?? null;
                    return <>{v() !== null ? <svg class="m" class:dim={highlight() !== null && highlight() !== o().k.id} style:left={pos(v()!)} style:transform={`translateY(${offset.get()[o().i] ?? 0}px)`} width="12" height="12" viewBox="-6 -6 12 12" aria-hidden="true">{dotShape(() => o().k)}</svg> : null}</>;
                  }}
                </For>
              </span>
              {props.inline && pointed.get() === r().key ? inlineReadout() : null}
            </li>;
          }}
        </For>
      </ul>
      <p class="sr-only" aria-live="polite">{spoken.get()}</p>
      {props.inline && !read.get() ? inlineReadout() : null}
    </div>
  );
}

css`
  .scroll { overflow-x: auto; }
  .cmp { table-layout: fixed; }
  .m-col { width: 200px; }
  .cmp thead th { height: auto; padding-top: var(--space-2); padding-bottom: var(--space-2); vertical-align: bottom; }
  .eh { display: inline-flex; align-items: center; justify-content: flex-end; gap: var(--space-2); max-width: 100%; color: var(--text-primary); font-weight: var(--weight-medium); white-space: normal; }
  .eh-n { overflow-wrap: anywhere; text-align: right; }
  .role { display: block; font-weight: var(--weight-regular); color: var(--text-tertiary); }
  .swap { color: var(--text-secondary); text-decoration: underline; text-decoration-color: var(--line-strong); text-underline-offset: 3px; }
  .cmp tbody th.lead { font-size: var(--type-base-size); line-height: var(--type-base-line); color: var(--text-primary); }
  .cmp tbody tr:last-child th { border-bottom: 0; }
  .cmp tr.total :is(th, td), .top { font-weight: var(--weight-semibold); }
  .cmp tr.total td, .sbs .total .num { font-size: var(--type-lg-size); font-weight: var(--weight-semibold); }
  .cmp tr.total td { padding: var(--space-3); vertical-align: bottom; }
  .score-track { display: block; height: 6px; margin-top: var(--space-2); overflow: hidden; border-radius: var(--radius-full); background: var(--bg-active); }
  .score-track > span { display: block; height: 100%; border-radius: inherit; }
  .best { margin-right: var(--space-2); font-size: var(--type-sm-size); font-weight: var(--weight-regular); color: var(--text-tertiary); }
  .dd { display: inline-block; min-width: 4.5em; margin-left: var(--space-2); font-size: var(--type-sm-size); font-weight: var(--weight-regular); color: var(--text-tertiary); text-align: right; }
  .sbs-export-actions { display: inline-flex; flex-wrap: wrap; align-items: center; gap: var(--space-2); }
  .sbs, .sbs-base { display: none; }
  .dots { display: grid; min-width: 0; }
  .legend { display: flex; flex-wrap: wrap; gap: var(--space-2) var(--space-4); margin-bottom: var(--space-3); padding-inline: var(--space-2); font-size: var(--type-sm-size); line-height: var(--type-sm-line); overflow-wrap: anywhere; }
  .dots .row { display: grid; grid-template-columns: minmax(120px, 200px) minmax(0, 1fr); align-items: center; gap: var(--space-4); min-height: 32px; padding: 0 var(--space-2); border-radius: var(--radius-sm); }
  .dots li.row { border-top: 1px solid var(--line-subtle); border-radius: 0; }
  .dots li.row.on { background: var(--bg-hover); }
  .dots .row.axis { min-height: 20px; }
  .dots .name { display: grid; min-width: 0; }
  .dots .nm, .dots .t { overflow-wrap: anywhere; }
  .dots .sub { font-size: var(--type-sm-size); line-height: 14px; color: var(--text-tertiary); }
  .dots .scale, .dots .track { position: relative; display: block; margin: 0 8px; }
  .dots .scale { height: 16px; }
  .dots .track { height: 28px; }
  .dots .tk { position: absolute; top: 0; transform: translateX(-50%); color: var(--chart-label); /* small: chart tick */ font-size: var(--type-xs-size); }
  .dots .grid { position: absolute; top: 2px; bottom: 2px; width: 1px; background: var(--chart-grid); }
  .dots .m { position: absolute; top: 50%; margin: -6px 0 0 -6px; overflow: visible; }
  .dots .m :global(:is(circle, rect, path)) { stroke: var(--bg-panel); stroke-width: 1.5; }
  .dots .m.dim { opacity: 0.35; }
  .dots .readout { display: flex; flex-wrap: wrap; align-items: center; gap: var(--space-1) var(--space-4); min-height: 32px; padding: var(--space-2) var(--space-2) 0; font-size: var(--type-sm-size); line-height: var(--type-sm-line); border-top: 1px solid var(--line-subtle); }
  .dots .t { color: var(--text-secondary); }
  .dots .rv { display: inline-flex; align-items: center; gap: 6px; color: var(--text-primary); }
  .dots .g { flex-shrink: 0; }
  .dots .readings { display: grid; grid-template-columns: minmax(96px, 140px) repeat(var(--entries), minmax(0, 1fr)); position: sticky; top: var(--size-topbar); z-index: 2; padding-block: var(--space-2); margin-bottom: var(--space-2); border-top: none; border-bottom: 1px solid var(--line-subtle); background: var(--bg-panel); }
  .readings .t { font-weight: var(--weight-medium); }
  .readings .rv { display: grid; grid-template-columns: 12px minmax(0, 1fr); gap: 0 var(--space-1-5); align-content: start; align-self: stretch; }
  .readings .entry { overflow-wrap: anywhere; }
  .readings .score, .readings .sample { grid-column: 2; min-height: var(--type-sm-line); }
  .readings .score { font-weight: var(--weight-semibold); font-size: var(--type-md-size); line-height: var(--type-md-line); }
  .readings .sample { color: var(--text-secondary); }
  .dots:has(.readings) li { scroll-margin-top: calc(var(--legend-h) + var(--space-2)); }
  @media (max-width: 1279px) { .cmp .dd { display: block; min-width: 0; margin-left: 0; } }
  @media (max-width: 767px) {
    .sbs-export-actions :global(.btn) { --h: 44px; padding: 0 var(--space-2); }
    .csv-label { display: none; }
    .scroll:has(.cmp) { display: none; }
    .sbs-base { display: flex; align-items: center; gap: var(--space-3); padding: var(--space-3) var(--space-4); border-bottom: 1px solid var(--line-subtle); }
    .sbs-base-lbl { flex-shrink: 0; font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); }
    .sbs-base :global(.select) { flex: 1; }
    .sbs { display: grid; }
    .sbs li { display: grid; gap: var(--space-2); padding: var(--space-3) var(--space-4); border-top: 1px solid var(--line-subtle); }
    .sbs li:first-child { border-top: 0; }
    .sbs-h { font-weight: var(--weight-medium); }
    .sbs-g { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: var(--space-2) var(--space-4); }
    .sbs-v { display: grid; grid-template-rows: 1fr auto; min-width: 0; row-gap: var(--space-1); }
    .sbs-n { display: flex; align-items: baseline; gap: var(--space-2); min-width: 0; font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); overflow-wrap: anywhere; }
    .sbs-v .score-track { margin-top: var(--space-1); }
    .sbs-notes { display: flex; gap: var(--space-2); min-height: var(--type-sm-line); line-height: var(--type-sm-line); }
    .sbs-v .dd { margin: 0; min-width: 0; }
    .dots .row { grid-template-columns: minmax(84px, 112px) minmax(0, 1fr); gap: var(--space-2); }
    .dots li.row { min-height: 44px; }
    .dots li.on { padding-block: var(--space-2); }
    .dots .row .readout { display: grid; grid-column: 1 / -1; padding: 0; border-top: none; min-height: 0; }
    .dots .row .rv { display: grid; grid-template-columns: 12px minmax(0, 1fr) auto; gap: 0 var(--space-2); }
    .dots .row .entry { overflow-wrap: anywhere; }
    .dots .row .sample { grid-column: 2; color: var(--text-secondary); }
    .dots .row .score { grid-column: 3; grid-row: 1; font-weight: var(--weight-medium); }
    .dots .row .readout .t { display: none; }
  }
`;
