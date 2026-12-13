/** Underline tablist with WAI-ARIA roving keyboard navigation. */
import { bindable, computed, css, defaults, For } from 'fw';
import { rovingKey, rovingTarget } from './internal';

export interface Tab<T extends string> { value: T; label: string; meta?: string; }
export interface TabsProps<T extends string> { tabs: Tab<T>[]; value: T; label: string; onchange?: (v: T) => void; idPrefix?: string; }

export default function Tabs<T extends string>(props: TabsProps<T>) {
  const p = defaults(props, { idPrefix: 'tab' }), value = bindable(props, 'value');
  let root!: HTMLDivElement;
  const tabTarget = computed(() => rovingTarget(p.tabs, value.get()));
  const select = (v: T) => { value.set(v); p.onchange?.(v); };
  const onkeydown = (e: KeyboardEvent) => rovingKey(e, root, '[role=tab]', p.tabs, value.get(), select);

  return (
    <div class="tabs" class:many={p.tabs.length >= 5} role="tablist" aria-label={p.label} ref={(el) => (root = el)} onkeydown={onkeydown} tabindex={-1}>
      <For each={p.tabs} key={(t) => t.value}>
        {(t, idx) => {
          const on = () => t().value === value.get();
          return (
            <button type="button" role="tab" id={`${p.idPrefix}-${t().value}`} aria-selected={on()} aria-controls={`${p.idPrefix}-panel`} tabindex={idx() === tabTarget.get() ? 0 : -1} class:on={on()} onclick={() => select(t().value)}>
              {t().label}
              {t().meta ? <span class="meta">{t().meta}</span> : null}
            </button>
          );
        }}
      </For>
    </div>
  );
}

css`
  .tabs { display: flex; width: 100%; min-width: 0; gap: var(--space-4); border-bottom: 1px solid var(--line-subtle); overflow-x: auto; scrollbar-width: none; }
  .tabs:focus { outline: none; }
  button { position: relative; display: inline-flex; align-items: center; gap: 6px; height: 36px; color: var(--text-secondary); font-weight: var(--weight-medium); white-space: nowrap; transition: color var(--dur-fast) var(--ease-standard); }
  button::after { content: ''; position: absolute; left: 0; right: 0; bottom: 0; height: 2px; border-radius: 2px 2px 0 0; background: var(--accent-line); transform: scaleX(0); transition: transform var(--dur-base) var(--ease-out); }
  button:hover, button.on { color: var(--text-primary); }
  button.on::after { transform: scaleX(1); }
  @media (pointer: coarse) { button { height: 44px; } }
  .meta { color: var(--text-tertiary); font-weight: var(--weight-regular); font-variant-numeric: tabular-nums; }
  button:focus-visible { outline-offset: -2px; }
  @media (max-width: 767px) {
    .tabs.many { flex-wrap: wrap; gap: 0 var(--space-1); justify-content: space-between; }
    .many .meta { display: none; }
    .many button { min-width: 44px; justify-content: center; }
  }
`;
