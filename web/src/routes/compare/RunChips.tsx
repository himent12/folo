// Run legend chips for Compare runs: color key, readout value, lineage, open/retry/remove actions, and phone Edit trigger.
import ArrowUpRight from '$icons/arrow-up-right';
import RotateCw from '$icons/rotate-cw';
import X from '$icons/x';
import { bindable, css, For } from 'fw';
import type { Run } from '$lib/api/types';
import { runEnd } from '$lib/charts/runAxis';
import { metric } from '$lib/format';
import { FROM_SCRATCH } from '$lib/lineage';
import { href } from '$lib/router';
import Ident from '$lib/ui/Ident';
import { keyPrefs } from '$lib/ui/keyPrefs';

export interface RunChipsProps {
  hint: string | null;
  readoutAt: string;
  managing?: boolean;
  chosen: Run[];
  valueOf: (id: string) => number | null;
  startOf: (r: Run) => string | null;
  pinned?: string | null;
  hovered?: string | null;
  fill: (id: string) => string;
  SLOT_PATTERN: readonly (undefined | 'dash' | 'dot')[];
  slotOf: (id: string) => number;
  ids: string[];
  setIds: (next: string[]) => void;
  narrow: boolean;
  MAX: number;
  candidates: Run[];
  adder: JSX.Element;
  metricErrorOf?: (id: string) => unknown;
  retryingOf?: (id: string) => boolean;
  onRetryMetric?: (id: string) => void;
}

export default function RunChips(props: RunChipsProps) {
  const managing = bindable(props, 'managing', false);
  const pinned = bindable(props, 'pinned', null);
  const hovered = bindable(props, 'hovered', null);

  return (
    <div class="chips" role="group" aria-label="Runs being compared">
      <div class="chips-head">
        <span class="at num" class:hint={!!props.hint} aria-hidden="true">{props.hint ?? props.readoutAt}</span>{' '}
        <button type="button" class="manage" aria-haspopup="dialog" aria-expanded={managing.get()} onclick={() => managing.set(true)}>
          Edit
        </button>
      </div>
      <For each={props.chosen} key={(r) => r.id}>
        {(r, i) => {
          const v = () => props.valueOf(r().id);
          const from = () => props.startOf(r());
          const end = () => runEnd(r().status);
          const failed = () => props.metricErrorOf?.(r().id) !== undefined;
          const retrying = () => !!props.retryingOf?.(r().id);
          return (
            <span
              class="chip"
              class:pinned={pinned.get() === r().id}
              style={{ '--c': props.fill(r().id) }}
              onpointerenter={() => hovered.set(r().id)}
              onpointerleave={() => hovered.set(null)}
              onfocusin={() => hovered.set(r().id)}
              onfocusout={() => hovered.set(null)}
            >
              <button
                type="button"
                class="key"
                aria-pressed={pinned.get() === r().id}
                aria-keyshortcuts={keyPrefs.singleKeys && props.chosen.length >= 2 ? String(i() + 1) : undefined}
                title={pinned.get() === r().id ? 'Let the line fall back' : 'Keep this line in front'}
                onclick={() => pinned.set(pinned.peek() === r().id ? null : r().id)}
              >
                <i aria-hidden="true" data-pattern={props.SLOT_PATTERN[props.slotOf(r().id)]}></i>
                <span class="nm">{r().name}</span>
              </button>{' '}
              <span class="v num">
                {v() === null ? '—' : metric(v())}
                {failed() || end() ? (
                  <span class="st"><span class="sep">{' · '}</span>{failed() ? 'metrics failed' : end()}</span>
                ) : null}
              </span>{' '}
              <span class="from" class:tuned={!!from()} title={from() ? `Fine-tuned from ${from()}` : FROM_SCRATCH} data-fact>
                {from() ? <>From <Ident value={from()!} class="src" /></> : FROM_SCRATCH}
              </span>{' '}
              <span class="acts">
                <a class="open" href={href(`/runs/${r().id}`)} aria-label={`Open ${r().name}`} title="Open run">
                  <ArrowUpRight size={12} />
                </a>{' '}
                {failed() && props.onRetryMetric ? (
                  <>
                    <button
                      type="button"
                      class="rm"
                      aria-label={`Retry metrics for ${r().name}`}
                      title="Retry metrics"
                      disabled={retrying()}
                      onclick={() => props.onRetryMetric?.(r().id)}
                    >
                      <RotateCw size={12} />
                    </button>{' '}
                  </>
                ) : null}
                <button class="rm" aria-label={`Remove ${r().name}`} onclick={() => props.setIds(props.ids.filter((id) => id !== r().id))}>
                  <X size={12} />
                </button>
              </span>
            </span>
          );
        }}
      </For>
      {!props.narrow && props.ids.length < props.MAX && props.candidates.length ? props.adder : null}
    </div>
  );
}

css`
  .chips { display: grid; grid-template-columns: repeat(auto-fill, minmax(232px, 1fr)); gap: var(--space-2); align-items: stretch; }
  .chips-head { grid-column: 1 / -1; display: flex; align-items: center; justify-content: space-between; gap: var(--space-3); }
  .at { font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-tertiary); }
  .at.hint { color: var(--text-secondary); }
  .chip {
    position: relative;
    display: grid;
    grid-template-columns: minmax(0, 1fr) auto auto;
    grid-template-rows: auto auto;
    column-gap: var(--space-1);
    min-width: 0;
    padding: var(--space-1) var(--space-1) var(--space-1) var(--space-3);
    border-radius: var(--radius-md);
    background: var(--bg-panel);
    border: 1px solid var(--line-default);
    transition: border-color var(--dur-fast) var(--ease-standard), background-color var(--dur-fast) var(--ease-standard);
  }
  .chip:hover { border-color: var(--line-strong); }
  .chip.pinned { background: var(--bg-active); }
  .chip.pinned::before { content: ''; position: absolute; left: -1px; top: -1px; bottom: -1px; width: 2px; border-radius: var(--radius-md) 0 0 var(--radius-md); background: var(--text-primary); }
  .key {
    grid-column: 1;
    grid-row: 1 / 3;
    position: relative;
    display: flex;
    align-items: flex-start;
    gap: var(--space-2);
    padding: var(--space-1);
    margin-left: calc(-1 * var(--space-1));
    border-radius: var(--radius-sm);
    min-width: 0;
    text-align: left;
  }
  .key:hover { background: var(--bg-hover); }
  .chip i { flex-shrink: 0; width: 16px; height: 4px; border-radius: 2px; background: var(--c); box-shadow: inset 0 0 0 1px var(--chart-swatch-edge); }
  .key i { margin-top: 8px; }
  i[data-pattern='dash'] { mask-image: repeating-linear-gradient(90deg, #000 0 5px, transparent 5px 7px); border-radius: 0; }
  i[data-pattern='dot'] { mask-image: repeating-linear-gradient(90deg, #000 0 3px, transparent 3px 5px); border-radius: 0; }
  .nm { font-weight: var(--weight-medium); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .chip .v {
    grid-column: 2;
    grid-row: 1;
    align-self: start;
    padding: var(--space-1) var(--space-1) 0 0;
    min-width: 3.2em;
    color: var(--text-primary);
    font-weight: var(--weight-medium);
    font-variant-numeric: tabular-nums;
    text-align: right;
    white-space: nowrap;
  }
  .chip .st { font-size: var(--type-sm-size); font-weight: var(--weight-regular); color: var(--text-tertiary); }
  .from {
    grid-column: 1 / 3;
    grid-row: 2;
    align-self: end;
    position: relative;
    min-width: 0;
    padding: 0 var(--space-1) var(--space-1) var(--space-6);
    pointer-events: none;
    font-size: var(--type-sm-size);
    line-height: var(--type-sm-line);
    color: var(--text-tertiary);
  }
  .from.tuned { color: var(--text-secondary); }
  .from :global(.ident) { font-size: var(--type-sm-size); overflow-wrap: normal; word-break: normal; }
  .acts { grid-column: 3; grid-row: 1 / 3; display: grid; align-content: center; }
  .open, .chip .rm { display: grid; place-items: center; width: 24px; height: 24px; border-radius: var(--radius-sm); color: var(--text-tertiary); }
  .open:hover, .chip .rm:hover { background: var(--bg-hover); color: var(--text-primary); }
  .manage { display: none; }
  @media (min-width: 768px) and (max-width: 1279px) {
    .chips { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  }
  @media (pointer: coarse) {
    .chip .rm { position: relative; }
    .chip .rm::after { content: ''; position: absolute; inset: -8px; }
  }
  @media (max-width: 767px) {
    .chips { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 0 var(--space-2); }
    .chips-head { min-height: 32px; }
    .manage {
      display: inline-flex;
      align-items: center;
      height: 32px;
      padding: 0 var(--space-2);
      margin-right: calc(-1 * var(--space-2));
      border-radius: var(--radius-sm);
      font-size: var(--type-sm-size);
      color: var(--text-secondary);
    }
    .manage:hover { color: var(--text-primary); }
    .chips .chip {
      display: block;
      min-height: 32px;
      padding: var(--space-1-5) var(--space-2) var(--space-1-5) calc(var(--space-2) + 18px);
      text-indent: -18px;
      border: 0;
      background: none;
      font-size: var(--type-sm-size);
      line-height: var(--type-sm-line);
    }
    .chips .chip.pinned { background: var(--bg-active); }
    .chips .chip.pinned::before { top: 0; bottom: 0; left: 0; }
    .chips .chip .key { display: inline; position: static; margin: 0 var(--space-1) 0 0; padding: 0; font: inherit; }
    .chips .chip .key:hover { background: none; }
    .chips .chip .key::after { content: ''; position: absolute; inset: 0; border-radius: var(--radius-md); }
    .chips .chip .key:focus-visible { outline: none; }
    .chips .chip .key:focus-visible::after { outline: 2px solid var(--focus); outline-offset: -2px; }
    .chips .chip .key i { display: inline-block; width: 12px; margin: 0 6px 0 0; vertical-align: middle; }
    .chips .nm { white-space: normal; overflow: visible; overflow-wrap: break-word; }
    .chips .chip .v { display: inline-block; min-width: 0; margin: 0; padding: 0; text-align: left; text-indent: 0; white-space: nowrap; pointer-events: none; }
    .chips .chip .from, .chips .chip .acts { display: none; }
  }
  @media (max-width: 767px) and (pointer: coarse) {
    .chips-head, .manage { min-height: 44px; }
  }
`;
