// Fixed bottom phone tab bar covering the five primary sections of `tabNav`.
import { computed, css, Dynamic, For } from 'fw';
import { href, router, section } from '$lib/router';
import { mainNav, tabNav, tabOf } from './nav';
import { activeRuns, runsBadgeText } from './runList';

export default function TabBar() {
  const destination = computed(() => mainNav.find((n) => n.id === section(router.route.name)));
  const current = computed(() => tabOf(section(router.route.name)));
  return (
    <nav class="tabbar" aria-label="Main" data-tip-chrome>
      <For each={tabNav} key={(n) => n.id}>
        {(n) => {
          const active = () => current.get() === n().id, runs = () => n().id === 'runs' && runsBadgeText() !== '';
          const label = () => {
            if (runs()) return `${n().label}, ${runsBadgeText()}`;
            if (active() && destination.get()?.tabUnder) return `${n().label}, current section ${destination.get()!.label}`;
            return undefined;
          };
          return (
            <a href={href(n().path)} class:active={active()} aria-current={router.route.name === n().id ? 'page' : active() ? 'location' : undefined} aria-label={label()}>
              <span class="icon">
                <Dynamic component={n().icon} size={20} strokeWidth={1.75} aria-hidden="true" />
                {n().id === 'runs' && activeRuns().live ? <span class="live-dot" aria-hidden="true"></span> : null}
              </span>
              <span>{n().label}</span>
            </a>
          );
        }}
      </For>
    </nav>
  );
}

css`
  .tabbar { display: none; }
  @media (max-width: 767px) {
    .tabbar { position: fixed; left: 0; right: 0; bottom: 0; z-index: var(--z-sidebar); display: grid; grid-template-columns: repeat(5, 1fr); height: calc(var(--tabbar-h) + env(safe-area-inset-bottom)); padding: var(--space-1) var(--space-1) calc(var(--space-1) + env(safe-area-inset-bottom)); background: color-mix(in srgb, var(--bg-panel) 95%, transparent); backdrop-filter: blur(16px) saturate(1.4); border-top: 1px solid var(--line-default); }
    :global(:root[data-dock]) .tabbar { display: none; }
    a { display: flex; flex-direction: column; align-items: center; gap: 2px; padding: var(--space-1-5) 0 var(--space-1); border-radius: var(--radius-md); color: var(--text-tertiary); font-size: var(--type-sm-size); line-height: var(--type-sm-line); font-weight: var(--weight-medium); }
    .icon { position: relative; display: inline-flex; }
    .live-dot { position: absolute; top: -1px; right: -4px; width: 8px; height: 8px; border-radius: 50%; background: var(--accent-line); box-shadow: 0 0 0 2px var(--bg-app); }
    a.active { background: var(--accent-muted); color: var(--accent-text); }
  }
`;
