// Phone-only underline section switcher for routes grouped under one phone tab (`nav.ts` `tabUnder`).
import { computed, css, For } from 'fw';
import { FEATURE_WORLD_MODELS, RL_FEATURE } from '$lib/api/types';
import { href } from '$lib/router';
import { mainNav } from './nav';

export default function PhoneSections(props: { items: { label: string; path: string; current: boolean }[]; label: string }) {
  return (
    <nav class="sections" aria-label={props.label}>
      <For each={props.items} key={(it) => it.path}>
        {(it) => <a href={href(it().path)} class:on={it().current} aria-current={it().current ? 'page' : undefined}>{it().label}</a>}
      </For>
    </nav>
  );
}

/** The phone's Playground tab also hosts World Models and RL when the server offers them. */
export function PlaygroundSections(props: { current: 'playground' | 'world' | 'rl'; features?: readonly string[] | null }) {
  const items = computed(() => mainNav
    .filter((n) => n.id === 'playground' || n.id === props.current ||
      (n.id === 'world' && props.features?.includes(FEATURE_WORLD_MODELS)) ||
      (n.id === 'rl' && props.features?.includes(RL_FEATURE)))
    .map((n) => ({ label: n.label, path: n.path, current: n.id === props.current })));
  return <>{items.get().length > 1 ? <PhoneSections label="Playground sections" items={items.get()} /> : null}</>;
}

css`
  .sections { display: none; }
  @media (max-width: 767px) {
    .sections { display: flex; gap: var(--space-4); margin-top: calc(-1 * var(--space-2)); border-bottom: 1px solid var(--line-subtle); }
    a { position: relative; display: inline-flex; align-items: center; justify-content: center; min-width: 44px; height: 44px; color: var(--text-secondary); font-weight: var(--weight-medium); }
    a.on { color: var(--text-primary); }
    a.on::after { content: ''; position: absolute; left: 0; right: 0; bottom: -1px; height: 2px; border-radius: 1px; background: var(--text-primary); }
  }
`;
