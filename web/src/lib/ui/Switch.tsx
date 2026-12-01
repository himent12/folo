/** Labelled on/off switch linking its hint and any enclosing Field description via `aria-describedby`. */
import { bindable, computed, createUniqueId, css, defaults } from 'fw';
import { describedBy, getField } from './field';

export interface SwitchProps {
  checked?: boolean;
  label: string;
  hint?: string;
  onchange?: (v: boolean) => void;
  /** Disables the switch; pair with `describedby` pointing at the explanation. */
  disabled?: boolean;
  id?: string;
  describedby?: string;
}

export default function Switch(props: SwitchProps) {
  const uid = createUniqueId();
  const p = defaults(props, { disabled: false });
  const checked = bindable(props, 'checked', false);
  const field = getField();
  const base = computed(() => p.id ?? `switch-${uid}`);

  return (
    <label class="switch" class:disabled={p.disabled}>
      <span class="text">
        <span class="label" id={`${base.get()}-label`}>{p.label}</span>
        {p.hint ? <span class="hint" id={`${base.get()}-desc`}>{p.hint}</span> : null}
      </span>
      <input
        type="checkbox"
        role="switch"
        id={p.id}
        disabled={p.disabled}
        aria-labelledby={`${base.get()}-label`}
        aria-describedby={describedBy(p.describedby, p.hint && `${base.get()}-desc`, field?.describedby)}
        bind:checked={checked}
        onchange={() => p.onchange?.(checked.get())}
      />
      <span class="track" aria-hidden="true"><span class="thumb"></span></span>
    </label>
  );
}

css`
  .switch { display: flex; align-items: center; gap: var(--space-3); cursor: pointer; position: relative; }
  .text { flex: 1; display: grid; gap: 2px; }
  .label { color: var(--text-primary); }
  .hint { max-inline-size: var(--measure); font-size: var(--type-sm-size); color: var(--text-tertiary); }
  input { position: absolute; opacity: 0; width: 1px; height: 1px; }
  .track {
    flex-shrink: 0; position: relative; width: 30px; height: 18px; border-radius: 999px;
    background: var(--bg-active); box-shadow: inset 0 0 0 1px var(--line-control);
    transition: background-color var(--dur-fast) var(--ease-standard);
  }
  .thumb {
    position: absolute; top: 2px; left: 2px; width: 14px; height: 14px; border-radius: 50%; background: var(--text-secondary);
    transition: transform var(--dur-base) var(--ease-out), background-color var(--dur-fast) var(--ease-standard);
  }
  input:checked + .track { background: var(--text-primary); box-shadow: none; }
  input:checked + .track .thumb { transform: translateX(12px); background: var(--text-inverse); }
  .disabled { cursor: not-allowed; }
  .disabled .label { color: var(--text-disabled); }
  .disabled .thumb { background: var(--text-disabled); }
  input:focus-visible + .track { outline: 2px solid var(--focus); outline-offset: 2px; }
`;
