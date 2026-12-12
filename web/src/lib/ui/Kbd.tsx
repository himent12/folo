/** Renders a keyboard shortcut string (e.g. `"Mod+K"`) as platform-formatted key caps. */
import { computed, css, defaults, Index } from 'fw';
import { formatKeys } from '$lib/keys';

export interface KbdProps {
  keys: string;
  subtle?: boolean;
  /** Outlined dashed style for disabled shortcuts. */
  off?: boolean;
}

export default function Kbd(props: KbdProps) {
  const p = defaults(props, { subtle: false, off: false });
  const parts = computed(() => formatKeys(p.keys));
  return (
    <span class="kbd" class:subtle={p.subtle} class:off={p.off} aria-label={parts.get().join(' ')}>
      <Index each={parts.get()}>{(k, i) => <>{i ? ' ' : null}<kbd>{k()}</kbd></>}</Index>
    </span>
  );
}

css`
  .kbd { display: inline-flex; gap: 2px; white-space: nowrap; }
  kbd {
    display: inline-grid; place-items: center; min-width: 20px; height: 20px; padding: 0 4px;
    border-radius: var(--radius-xs); border: 1px solid var(--line-default); border-bottom-color: var(--line-strong);
    background: var(--bg-raised); color: var(--text-secondary);
    font-family: var(--font-sans); font-size: var(--type-sm-size); line-height: 1; font-weight: var(--weight-medium);
  }
  .off kbd { background: transparent; border-style: dashed; border-color: var(--line-strong); color: var(--text-tertiary); font-weight: var(--weight-regular); }
  .subtle kbd { background: transparent; border-color: var(--line-subtle); color: var(--text-tertiary); }
`;
