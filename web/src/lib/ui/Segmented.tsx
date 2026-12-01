/** Segmented radio-group control with roving keyboard navigation and accessible disabled option reasons. */
import { bindable, computed, createUniqueId, css, defaults, Dynamic, For } from 'fw';
import { describedBy, getField } from './field';
import { rovingKey, rovingTarget } from './internal';
import { tooltip } from './tooltip';
import type { IconType } from './types';

export interface SegmentedOption<T extends string> {
  value: T;
  label: string;
  icon?: IconType;
  /** Extra text after the label (e.g. count). */
  meta?: string;
  /** Shown but not selectable. */
  disabled?: boolean;
  /** Reason a disabled option is off (tooltip and `aria-describedby`). */
  tip?: string;
}

export interface SegmentedProps<T extends string> {
  options: SegmentedOption<T>[];
  value: T;
  label: string;
  size?: 'sm' | 'md';
  iconOnly?: boolean;
  onchange?: (v: T) => void;
  id?: string;
  /** Marks the radio group invalid (pair with a Field error and `describedby`). */
  invalid?: boolean;
  /** Extra `aria-describedby` ids merged with any enclosing Field. */
  describedby?: string;
  /** Disables the whole group while preserving layout space. */
  disabled?: boolean;
}

export default function Segmented<T extends string>(props: SegmentedProps<T>) {
  const p = defaults(props, { size: 'md', iconOnly: false, invalid: false, disabled: false });
  const value = bindable(props, 'value');
  const field = getField();
  const uid = createUniqueId();
  let root!: HTMLDivElement;

  const tabTarget = computed(() => rovingTarget(p.options, value.get(), p.disabled));
  function select(v: T) {
    if (p.disabled) return;
    value.set(v);
    p.onchange?.(v);
  }
  const onkeydown = (e: KeyboardEvent) => !p.disabled && rovingKey(e, root, '[role="radio"]', p.options, value.get(), select, true);

  const option = (o: () => SegmentedOption<T>, on: () => boolean, idx: () => number) => (
    <button
      type="button"
      role="radio"
      aria-checked={on()}
      tabindex={idx() === tabTarget.get() ? 0 : -1}
      class:on={on()}
      class:icon-only={p.iconOnly && !!o().icon}
      disabled={p.disabled || o().disabled}
      aria-describedby={o().disabled && o().tip ? `${uid}-${o().value}-why` : undefined}
      onclick={() => select(o().value)}
      aria-label={p.iconOnly ? o().label : undefined}
      title={p.iconOnly ? o().label : undefined}
    >
      {o().icon ? <Dynamic component={o().icon} size={14} strokeWidth={1.75} aria-hidden="true" /> : null}
      {!p.iconOnly || !o().icon ? <span>{o().label}</span> : null}
      {o().meta ? <span class="meta">{o().meta}</span> : null}
    </button>
  );

  return (
    <div
      class={`seg ${p.size}`}
      id={p.id}
      role="radiogroup"
      aria-label={p.label}
      aria-invalid={p.invalid || field?.invalid || undefined}
      aria-describedby={describedBy(p.describedby, field?.describedby)}
      aria-disabled={p.disabled || undefined}
      ref={(el) => (root = el)}
      onkeydown={onkeydown}
      tabindex={-1}
    >
      <For each={p.options} key={(o) => o.value}>
        {(o, idx) => {
          const on = () => o().value === value.get();
          return (
            <>
              {o().disabled && o().tip ? (
                <>
                  <span class="tip" use:tooltip={o().tip}>{option(o, on, idx)}</span>
                  <span class="sr-only" id={`${uid}-${o().value}-why`}>{o().tip}</span>
                </>
              ) : (
                option(o, on, idx)
              )}
            </>
          );
        }}
      </For>
    </div>
  );
}

css`
  .seg {
    display: inline-flex; gap: 2px; padding: 2px; border-radius: var(--radius-md); background: var(--bg-inset);
    border: 1px solid var(--seg-edge, var(--line-control)); max-width: 100%; justify-self: start; overflow-x: auto; scrollbar-width: none;
  }
  .seg:focus { outline: none; }
  button {
    display: inline-flex; align-items: center; justify-content: center; gap: 6px;
    height: calc(var(--control-md) - 6px); padding: 0 var(--space-3); border-radius: var(--radius-sm);
    border: 1px solid transparent; color: var(--text-secondary); font-size: var(--type-sm-size);
    line-height: var(--type-sm-line); font-weight: var(--weight-regular); white-space: nowrap;
    transition: background-color var(--dur-fast) var(--ease-standard), border-color var(--dur-fast) var(--ease-standard), color var(--dur-fast) var(--ease-standard);
  }
  .sm button { height: calc(var(--control-sm) - 6px); padding: 0 8px; }
  button.icon-only { width: calc(var(--control-md) - 6px); padding: 0; }
  .sm button.icon-only { width: calc(var(--control-sm) - 6px); }
  button:hover:not(:disabled, .on) { color: var(--text-primary); background: var(--bg-hover); }
  .tip { display: inline-flex; cursor: not-allowed; }
  .tip > button { pointer-events: none; }
  button:disabled, [aria-disabled='true'] button.on { color: var(--text-disabled); }
  button.on { background: var(--bg-raised); border-color: var(--line-control); color: var(--text-primary); font-weight: var(--weight-medium); }
  .meta { color: var(--text-tertiary); font-weight: var(--weight-regular); font-variant-numeric: tabular-nums; }
  button:focus-visible { outline-offset: 0; }
  @media (pointer: coarse) {
    button, .sm button { height: 44px; min-width: 44px; padding: 0 12px; }
    button.icon-only, .sm button.icon-only { width: 44px; }
  }
`;
