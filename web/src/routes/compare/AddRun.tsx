// Native run picker dressed as a secondary button to add a run to Compare runs.
import Plus from '$icons/plus';
import { css, For } from 'fw';
import type { Run } from '$lib/api/types';
import { statusWord } from '$lib/ui/StatusBadge';

export interface AddRunProps {
  candidates: Run[];
  ids: string[];
  setIds: (next: string[]) => void;
}

export default function AddRun(props: AddRunProps) {
  return (
    <label class="add">
      <Plus size={14} strokeWidth={1.75} aria-hidden="true" />
      <span aria-hidden="true">Add run…</span>
      <select
        aria-label="Add a run to the comparison"
        onchange={(e) => {
          const el = e.currentTarget as HTMLSelectElement;
          if (el.value) props.setIds([...props.ids, el.value]);
          el.value = '';
        }}
      >
        <option value="">Add run…</option>
        <For each={props.candidates} key={(c) => c.id}>
          {(c) => <option value={c().id}>{c().name} · {statusWord(c())}</option>}
        </For>
      </select>
    </label>
  );
}

css`
  .add {
    position: relative;
    display: inline-flex;
    align-items: center;
    align-self: center;
    justify-self: start;
    gap: var(--space-1-5);
    height: var(--control-md);
    padding: 0 var(--space-3);
    border-radius: var(--radius-md);
    border: 1px solid var(--line-default);
    background: var(--bg-raised);
    box-shadow: var(--shadow-sm);
    color: var(--text-primary);
    font-weight: var(--weight-medium);
    transition: background-color var(--dur-fast) var(--ease-standard), border-color var(--dur-fast) var(--ease-standard);
  }
  .add:hover { border-color: var(--line-strong); background: color-mix(in srgb, var(--bg-raised), var(--text-primary) 4%); }
  .add select { position: absolute; inset: 0; width: 100%; opacity: 0; cursor: pointer; }
  @media (pointer: coarse) {
    .add { min-height: 44px; }
    .add select { font-size: var(--type-lg-size); }
  }
  .add:has(select:focus-visible) { outline: 2px solid var(--focus); outline-offset: 2px; }
  .add select:focus-visible { outline: none; }
  .add option { background: var(--bg-overlay); }
`;
