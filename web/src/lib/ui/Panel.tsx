/** Framed surface panel with optional header band, actions, phone InfoRegion slot, and body padding. */
import { createUniqueId, css, defaults, Dynamic } from 'fw';
import InfoRegion from './InfoRegion';
import { provideInfoSlot } from './infoSlot';

export interface PanelProps {
  title?: string;
  /** Qualifier after the title (count, unit, hint). */
  meta?: string;
  actions?: JSX.Element;
  children?: JSX.Element;
  /** Inner body padding size. */
  pad?: 'none' | 'sm' | 'md';
  /** Retained for caller compatibility; headers always draw a bottom hairline. */
  divided?: boolean;
  class?: string;
  id?: string;
  /** Heading element level for the title. */
  as?: 'h2' | 'h3';
}

export default function Panel(props: PanelProps) {
  const p = defaults(props, { pad: 'md', divided: false, class: '', as: 'h2' });
  const info = provideInfoSlot(`${createUniqueId()}-info`);

  return (
    <section class={`panel pad-${p.pad} ${p.class}`} aria-labelledby={p.title && p.id ? `${p.id}-title` : undefined} id={p.id}>
      {p.title || p.actions ? (
        <>
          <header>
            {p.title ? (
              <Dynamic component={p.as} class="title" id={p.id ? `${p.id}-title` : undefined}>
                {p.title}
                {p.meta ? <span class="meta">{p.meta}</span> : null}
              </Dynamic>
            ) : null}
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
  :global([data-theme='dark']) .panel { box-shadow: inset 0 1px 0 #ffffff06; }
  header {
    display: flex; align-items: center; gap: var(--space-3); min-height: var(--control-xl);
    padding: var(--space-1) var(--space-3) var(--space-1) var(--space-4); border-bottom: 1px solid var(--line-subtle);
  }
  .title {
    flex: 1; min-width: 0; display: flex; align-items: baseline; gap: var(--space-2);
    font-size: var(--type-base-size); line-height: var(--type-base-line); letter-spacing: var(--type-base-tracking);
    font-weight: var(--weight-medium); color: var(--text-primary); white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  }
  .meta { font-size: var(--type-sm-size); letter-spacing: 0; color: var(--text-tertiary); font-weight: var(--weight-regular); font-variant-numeric: tabular-nums; }
  .actions { display: flex; align-items: center; gap: var(--space-1); flex-shrink: 0; }
  @media (max-width: 767px) {
    header { flex-wrap: wrap; row-gap: var(--space-2); }
    .title { flex: 1 0 auto; max-width: 100%; }
    .actions { flex-wrap: wrap; margin-left: auto; }
  }
  .body { flex: 1; min-height: 0; display: flex; flex-direction: column; }
  .pad-md .body { padding: 0 var(--space-4) var(--space-4); }
  .pad-md header ~ .body, .pad-md > .body:first-child { padding-top: var(--space-4); }
  .pad-sm .body { padding: 0 var(--space-3) var(--space-3); }
  .pad-sm header ~ .body, .pad-sm > .body:first-child { padding-top: var(--space-3); }
`;
