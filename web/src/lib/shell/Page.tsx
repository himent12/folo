/** Standard Studio page frame: title row (title, badge, meta line, actions / phone `more` menu) above body content. */
import { computed, css, defaults, For } from 'fw';
import Button from '$lib/ui/Button';
import Menu, { type MenuItem } from '$lib/ui/Menu';

let entered = false;

export interface PageProps {
  title: string;
  /** Meta line under the title. */
  sub?: JSX.Element;
  /** Phone single-line meta replacement for `sub`. */
  subPhone?: JSX.Element;
  /** Primary/inline header actions. */
  actions?: JSX.Element;
  /** Secondary actions rendered as buttons on wide screens and folded into a `⋯` menu on phones. */
  more?: MenuItem[];
  /** Accessible name of the phone `⋯` menu. */
  moreLabel?: string;
  /** Optional content above the title. */
  lead?: JSX.Element;
  /** Status badge rendered inline after the title. */
  badge?: JSX.Element;
  children: JSX.Element;
  wide?: boolean;
  narrow?: boolean;
  inlineActions?: boolean;
}

export default function Page(props: PageProps) {
  const p = defaults(props, { more: [] as MenuItem[], moreLabel: 'More actions', wide: false, narrow: false, inlineActions: false });
  const hasActions = computed(() => !!p.actions || p.more.length > 0);
  const bare = computed(() => !p.sub && !p.subPhone && !hasActions.get() && !p.lead && !p.badge);
  const enter = !entered;
  entered = true;

  return (
    <div class="page" class:wide={p.wide} class:narrow={p.narrow} class:enter={enter}>
      <header class:inline={p.inlineActions} class:one-row={!!p.subPhone} class:bare={bare.get()}>
        <div class="titles">
          {p.lead ? <div class="lead">{p.lead}</div> : null}
          <div class="title-line">
            <h1 tabindex={-1} data-route-focus>{p.title}</h1>
            {p.badge ? <span class="badge-slot">{p.badge}</span> : null}
          </div>
          {p.sub ? <div class="sub" class:wide-only={!!p.subPhone}>{p.sub}</div> : null}
          {p.subPhone ? <div class="sub phone-only">{p.subPhone}</div> : null}
        </div>
        {hasActions.get() ? (
          <div class="actions">
            {p.more.length ? (
              <For each={p.more} key={(it) => it.label}>
                {(it) => (
                  <span class="more-wide">
                    <Button icon={it().icon} href={it().href} onclick={it().onclick} variant={it().danger ? 'danger' : 'secondary'}>{it().label}</Button>
                  </span>
                )}
              </For>
            ) : null}
            {p.actions}
            {p.more.length ? <span class="more-phone"><Menu label={p.moreLabel} items={p.more} /></span> : null}
          </div>
        ) : null}
      </header>
      {p.children}
    </div>
  );
}

css`
  .page { width: 100%; max-width: calc(var(--size-content-max) + 2 * var(--space-6)); margin: 0 auto; padding: var(--space-6) var(--space-6) var(--space-12); display: flex; flex-direction: column; gap: var(--space-5); }
  .page.enter { animation: in var(--dur-slow) var(--ease-out); }
  .page.wide { max-width: none; }
  header { display: grid; grid-template-columns: minmax(min(40%, 240px), 1fr) auto; grid-auto-flow: row dense; align-items: center; column-gap: var(--space-4); row-gap: var(--space-1); }
  .titles { display: contents; }
  .lead, .sub { grid-column: 1 / -1; }
  .title-line { grid-column: 1; display: flex; align-items: center; flex-wrap: wrap; gap: var(--space-1) var(--space-3); min-width: 0; }
  .badge-slot { display: flex; align-items: center; flex-wrap: wrap; gap: var(--space-2); }
  .lead { display: flex; align-items: center; gap: var(--space-2); margin-bottom: 2px; }
  h1 { font-size: var(--type-xl-size); line-height: var(--type-xl-line); letter-spacing: var(--type-xl-tracking); font-weight: var(--type-xl-weight); overflow-wrap: anywhere; }
  h1:focus-visible { outline: none; }
  .sub { display: flex; align-items: center; flex-wrap: wrap; gap: var(--space-1) var(--space-3); min-width: 0; font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); }
  .actions { grid-column: 2; display: flex; align-items: center; justify-content: flex-end; gap: var(--space-2); flex-wrap: nowrap; min-width: 0; }
  @media (min-width: 768px) and (pointer: fine) {
    .actions :global(.btn:not(.sm)) { --h: var(--control-lg); }
  }
  .actions:empty { display: none; }
  .more-wide { display: contents; }
  .more-phone, .phone-only { display: none; }
  @keyframes in {
    from { opacity: 0; }
  }
  @media (max-width: 767px) {
    .page { padding: var(--space-4) var(--space-4) var(--space-8); gap: var(--space-4); }
    header { display: flex; align-items: flex-start; justify-content: space-between; gap: var(--space-4); flex-wrap: wrap; }
    .titles { display: grid; gap: var(--space-1); min-width: 0; }
    .actions { justify-content: flex-start; }
    .more-wide { display: none; }
    .more-phone { display: contents; }
    header.inline { flex-wrap: nowrap; }
    header.inline .actions { flex-wrap: nowrap; flex-shrink: 0; }
    .lead { flex-wrap: wrap; row-gap: var(--space-1); }
    header.one-row { flex-wrap: nowrap; align-items: center; }
    header.one-row .titles { flex: 1; }
    header.one-row .actions { flex-wrap: nowrap; flex-shrink: 0; }
    .wide-only { display: none; }
    .sub.phone-only { display: block; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
    header.bare, header.bare .titles { display: contents; }
    h1 { position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%); white-space: nowrap; }
  }
`;
