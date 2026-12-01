// Side-by-side comparison table (desktop/tablet) and stacked entry list (phones) for BenchCompare.
import Check from '$icons/check';
import Copy from '$icons/copy';
import Download from '$icons/download';
import { computed, createUniqueId, css, For, Index } from 'fw';
import type { BenchEntry } from '$lib/api/types';
import Button from '$lib/ui/Button';
import NoValue from '$lib/ui/NoValue';
import Panel from '$lib/ui/Panel';
import Select from '$lib/ui/Select';
import { diffAsPrinted } from '../charts';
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
    props.old[i] || props.old[0] ? null : diffAsPrinted(v(), row().values[0] ?? null, row().d);

  function swapBaseline(eid: string) {
    props.makeBaseline(eid);
    queueMicrotask(() => {
      if (document.activeElement && document.activeElement !== document.body && tableEl?.contains(document.activeElement)) return;
      (tableEl?.querySelector<HTMLButtonElement>('button.swap') ?? tableEl)?.focus();
    });
  }

  const showExport = computed(() => props.shown.length >= 2 && !!(props.onCopyMarkdown || props.onDownloadCsv));

  return (
    <Panel
      title="Side by side"
      meta="against the first, the baseline"
      pad="none"
      actions={
        showExport.get()
          ? () => (
              <span class="sbs-export-actions" data-compare-export-actions>
                {props.onCopyMarkdown ? (
                  <Button size="sm" variant="ghost" icon={props.copiedMd ? Check : Copy} disabled={props.exportDisabled} data-compare-copy-md onclick={props.onCopyMarkdown}>
                    {props.copiedMd ? 'Copied' : 'Copy Markdown'}
                  </Button>
                ) : null}
                {props.onDownloadCsv ? (
                  <Button size="sm" variant="ghost" icon={Download} disabled={props.exportDisabled} data-compare-download-csv onclick={props.onDownloadCsv}>
                    Download CSV
                  </Button>
                ) : null}
              </span>
            )
          : undefined
      }
    >
      <div class="scroll">
        <table ref={(el) => (tableEl = el)} tabindex={-1} class="table cmp" aria-label="Scores and axes side by side">
          <thead>
            <tr>
              <th scope="col" class="lead m-col"><span class="sr-only">Measure</span></th>
              <For each={props.shown} key={(e) => e.id}>
                {(e, i) => (
                  <th scope="col" class="r e-col">
                    <span class="eh">{props.keyMark(e().id)}<span class="eh-n">{e().name}</span></span>{' '}
                    <span class="role">
                      {i() === 0 ? 'Baseline' : (
                        <button type="button" class="swap" aria-label={`Make baseline: ${props.labelOf(e())}`} onclick={() => swapBaseline(e().id)}>
                          Make baseline
                        </button>
                      )}
                    </span>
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
              <li>
                <span class="sbs-h">{row().label}</span>{' '}
                <span class="sbs-g">
                  <For each={props.shown} key={(e) => e.id}>
                    {(e, i) => {
                      const v = () => row().values[i()] ?? null;
                      return (
                        <span class="sbs-v" class:top={b.get().has(i())}>
                          <span class="sbs-n">{props.keyMark(e().id)}<span class="truncate">{e().name}</span></span>{' '}
                          <span class="num">
                            {v() === null ? <NoValue label="not measured" /> : (
                              <>
                                {row().fmt(v()!)}
                                {i() > 0
                                  ? (diffOf(row, v as () => number, i()) ? <span class="dd">{diffOf(row, v as () => number, i())}</span> : null)
                                  : <span class="dd">baseline</span>}
                                {b.get().has(i()) ? <span class="dd">best</span> : null}
                              </>
                            )}
                          </span>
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
  .cmp tr.total :is(th, td) { font-weight: var(--weight-semibold); }
  .top { font-weight: var(--weight-semibold); }
  .best { margin-right: var(--space-2); font-size: var(--type-sm-size); font-weight: var(--weight-regular); color: var(--text-tertiary); }
  .dd { display: inline-block; min-width: 4.5em; margin-left: var(--space-2); font-size: var(--type-sm-size); font-weight: var(--weight-regular); color: var(--text-tertiary); text-align: right; }
  .sbs-export-actions { display: inline-flex; flex-wrap: wrap; align-items: center; gap: var(--space-2); }
  .sbs, .sbs-base { display: none; }
  @media (max-width: 1279px) {
    .cmp .dd { display: block; min-width: 0; margin-left: 0; }
  }
  @media (max-width: 767px) {
    .sbs-export-actions :global(.btn) { --h: 44px; padding: 0 var(--space-3); }
    .scroll:has(.cmp) { display: none; }
    .sbs-base { display: flex; align-items: center; gap: var(--space-3); padding: var(--space-3) var(--space-4); border-bottom: 1px solid var(--line-subtle); }
    .sbs-base-lbl { flex-shrink: 0; font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); }
    .sbs-base :global(.select) { flex: 1; }
    .sbs { display: grid; }
    .sbs li { display: grid; gap: var(--space-2); padding: var(--space-3) var(--space-4); border-top: 1px solid var(--line-subtle); }
    .sbs li:first-child { border-top: 0; }
    .sbs-h { font-weight: var(--weight-medium); }
    .sbs-g { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: var(--space-2) var(--space-4); }
    .sbs-v { display: grid; min-width: 0; }
    .sbs-n { display: flex; align-items: center; gap: var(--space-2); min-width: 0; font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); }
    .sbs-v .dd { min-width: 0; }
  }
`;
