/** Phone-only underline section switcher for routes grouped under one phone tab (`nav.ts` `tabUnder`). */
import { css, For } from 'fw';
import { href } from '$lib/router';

export interface PhoneSectionsProps {
  items: { label: string; path: string; current: boolean }[];
  label: string;
}

export default function PhoneSections(props: PhoneSectionsProps) {
  return (
    <nav class="sections" aria-label={props.label}>
      <For each={props.items} key={(it) => it.path}>
        {(it) => <a href={href(it().path)} class:on={it().current} aria-current={it().current ? 'page' : undefined}>{it().label}</a>}
      </For>
    </nav>
  );
}

css`
  .sections { display: none; }
  @media (max-width: 767px) {
    .sections { display: flex; gap: var(--space-4); margin-top: calc(-1 * var(--space-2)); border-bottom: 1px solid var(--line-subtle); }
    a { position: relative; display: inline-flex; align-items: center; height: 44px; color: var(--text-secondary); font-weight: var(--weight-medium); }
    a.on { color: var(--text-primary); }
    a.on::after { content: ''; position: absolute; left: 0; right: 0; bottom: -1px; height: 2px; border-radius: 1px; background: var(--text-primary); }
  }
`;
