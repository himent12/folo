/** Framed surface panel with optional header band, actions, phone InfoRegion slot, and body padding. */
import { createUniqueId, css, defaults, Dynamic } from 'fw';
import InfoRegion from './InfoRegion';
import { provideInfoSlot } from './infoSlot';

export interface PanelProps { title?: string; meta?: string; actions?: JSX.Element; children?: JSX.Element; pad?: 'none' | 'sm' | 'md'; divided?: boolean; class?: string; id?: string; as?: 'h2' | 'h3'; }

export default function Panel(props: PanelProps) {
  const p = defaults(props, { pad: 'md', divided: false, class: '', as: 'h2' });
  const info = provideInfoSlot(`${createUniqueId()}-info`);
  return (
    <section class={`panel pad-${p.pad} ${p.class}`} aria-labelledby={p.title && p.id ? `${p.id}-title` : undefined} id={p.id}>
      {p.title || p.actions ? (
        <>
          <header>
            {p.title ? <Dynamic component={p.as} class="title" id={p.id ? `${p.id}-title` : undefined}>{p.title}{p.meta ? <span class="meta">{p.meta}</span> : null}</Dynamic> : null}
            {p.actions ? <div class="actions">{p.actions}</div> : null}
          </header>
          {p.actions ? <InfoRegion slot={info} /> : null}
        </>
      ) : null}
      {p.children ? <div class="body">{p.children}</div> : null}
    </section>
  );
}

css`
  .panel { background: var(--bg-panel); border: 1px solid var(--line-panel); border-radius: var(--radius-lg); min-width: 0; display: flex; flex-direction: column; }
  :global([data-theme='light']) .panel { box-shadow: var(--shadow-sm); }
  header { display: flex; align-items: center; gap: var(--space-3); min-height: 44px; padding: var(--space-1) var(--space-3) var(--space-1) var(--space-4); border-bottom: 1px solid var(--line-subtle); }
  .title { flex: 1; min-width: 0; display: flex; align-items: baseline; gap: var(--space-2); font-size: var(--type-md-size); line-height: var(--type-md-line); letter-spacing: var(--type-md-tracking); font-weight: var(--weight-semibold); color: var(--text-primary); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .meta { font-size: var(--type-sm-size); letter-spacing: 0; color: var(--text-tertiary); font-weight: var(--weight-regular); font-variant-numeric: tabular-nums; }
  .actions { display: flex; align-items: center; gap: var(--space-1); flex-shrink: 0; }
  @media (max-width: 767px) { header { flex-wrap: wrap; row-gap: var(--space-2); } .title { flex: 1 0 auto; max-width: 100%; } .actions { flex-wrap: wrap; margin-left: auto; max-width: 100%; } }
  .body { flex: 1; min-height: 0; display: flex; flex-direction: column; }
  /* Round flush list edges without clipping focus rings, sticky headers or menus inside the panel. */
  .pad-none > .body:first-child > :global(:first-child) { border-start-start-radius: calc(var(--radius-lg) - 1px); border-start-end-radius: calc(var(--radius-lg) - 1px); }
  .pad-none > .body:last-child > :global(:last-child) { border-end-start-radius: calc(var(--radius-lg) - 1px); border-end-end-radius: calc(var(--radius-lg) - 1px); }
  .pad-md .body { padding: 0 var(--space-4) var(--space-4); }
  .pad-md header ~ .body, .pad-md > .body:first-child { padding-top: var(--space-4); }
  .pad-sm .body { padding: 0 var(--space-3) var(--space-3); }
  .pad-sm header ~ .body, .pad-sm > .body:first-child { padding-top: var(--space-3); }
`;
