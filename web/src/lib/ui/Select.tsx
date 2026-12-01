/** Styled native `<select>` with optional option groups and a concise closed-state `short` label. */
import ChevronDown from '$icons/chevron-down';
import { bindable, computed, css, defaults, For, Index } from 'fw';
import { describedBy, getField } from './field';

export interface SelectOption<T extends string> {
  value: T;
  label: string;
  disabled?: boolean;
  /** Consecutive options sharing `group` render inside an `<optgroup>`. */
  group?: string;
  /** Option tooltip text. */
  title?: string;
  /** Compact text displayed while closed; the open menu keeps `label`. */
  short?: string;
}

export interface SelectProps<T extends string> {
  value: T;
  options: SelectOption<T>[];
  id?: string;
  size?: 'sm' | 'md';
  /** Accessible name when no `<label for>` is linked. */
  label?: string;
  onchange?: (v: T) => void;
  disabled?: boolean;
  invalid?: boolean;
  /** Extra `aria-describedby` ids merged with any enclosing Field. */
  describedby?: string;
}

export default function Select<T extends string>(props: SelectProps<T>) {
  const p = defaults(props, { size: 'md', disabled: false, invalid: false });
  const value = bindable(props, 'value');
  const field = getField();
  const shown = computed(() => p.options.find((o) => o.value === value.get())?.short);
  const runs = computed(() =>
    p.options.reduce<{ group?: string; options: SelectOption<T>[] }[]>((out, o) => {
      const last = out.at(-1);
      if (last && last.group === o.group) last.options.push(o);
      else out.push({ group: o.group, options: [o] });
      return out;
    }, []),
  );

  const list = (r: () => { options: SelectOption<T>[] }) => (
    <For each={r().options} key={(o) => o.value}>
      {(o) => <option value={o().value} disabled={o().disabled} title={o().title}>{o().label}</option>}
    </For>
  );

  return (
    <div class={`select ${p.size}`} class:closed-short={shown.get() !== undefined}>
      <select
        id={p.id}
        bind:value={value}
        aria-label={p.label}
        disabled={p.disabled}
        aria-invalid={p.invalid || field?.invalid || undefined}
        aria-describedby={describedBy(p.describedby, field?.describedby)}
        onchange={() => p.onchange?.(value.get())}
      >
        <Index each={runs.get()}>{(r) => <>{r().group ? <optgroup label={r().group}>{list(r)}</optgroup> : list(r)}</>}</Index>
      </select>
      {shown.get() !== undefined ? <span class="shown" aria-hidden="true">{shown.get()}</span> : null}
      <span class="chev" aria-hidden="true"><ChevronDown size={14} strokeWidth={1.75} /></span>
    </div>
  );
}

css`
  .select { position: relative; display: flex; min-width: 0; }
  select {
    -webkit-appearance: none; appearance: none; width: 100%; height: var(--control-md); padding: 0 28px 0 12px;
    border-radius: var(--radius-md); background: var(--bg-raised); border: 1px solid var(--line-control);
    color: var(--text-primary); cursor: pointer; transition: border-color var(--dur-fast) var(--ease-standard); text-overflow: ellipsis;
  }
  .sm select { height: var(--control-sm); padding: 0 28px 0 8px; border-radius: var(--radius-sm); font-size: var(--type-sm-size); }
  select:hover { border-color: var(--line-control-hover); }
  select:disabled { opacity: 0.5; cursor: not-allowed; }
  option { background: var(--bg-overlay); color: var(--text-primary); }
  .closed-short select { color: transparent; }
  .shown {
    position: absolute; inset: 0 28px 0 12px; padding-inline-start: 1px; overflow: hidden; color: var(--text-primary);
    line-height: var(--control-md); white-space: nowrap; text-overflow: ellipsis; pointer-events: none;
  }
  .select:has(select:disabled) .shown { opacity: 0.5; }
  .sm .shown { inset-inline-start: 8px; font-size: var(--type-sm-size); line-height: var(--control-sm); }
  @media (pointer: coarse) {
    .shown, .sm .shown { line-height: 44px; font-size: var(--type-lg-size); }
  }
  .chev { position: absolute; right: 8px; top: 50%; transform: translateY(-50%); display: flex; color: var(--text-tertiary); pointer-events: none; }
  .sm .chev { right: 6px; }
  @media (pointer: coarse) {
    select, .sm select { height: 44px; font-size: var(--type-lg-size); }
  }
`;
