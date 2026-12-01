// Status/outcome banner: icon, title, cause or facts, optional second `also` line, actions, and details disclosure.
import { createUniqueId, css, Dynamic, signal } from 'fw';
import Meta from '$lib/ui/Meta';
import type { IconType } from '$lib/ui/types';

type Tone = 'success' | 'warning' | 'danger' | 'neutral';

export interface CalloutProps {
  tone: Tone;
  icon: IconType;
  title: string;
  role?: 'status' | 'alert' | 'note';
  label?: string;
  stack?: boolean;
  brief?: boolean;
  runIn?: boolean;
  children?: JSX.Element;
  facts?: JSX.Element;
  actions?: JSX.Element;
  more?: JSX.Element;
  moreLabel?: string;
  also?: { icon: IconType; tone: Tone; title: string; msg?: string };
}

export default function Callout(props: CalloutProps) {
  const uid = createUniqueId();
  const open = signal(false);

  return (
    <div
      class={`callout ${props.tone}`}
      class:stack={props.stack ?? false}
      class:brief={props.brief ?? false}
      class:run-in={props.runIn ?? false}
      class:two={!!props.also}
      role={props.role ?? 'status'}
      aria-label={props.label}
    >
      <Dynamic component={props.icon} size={16} aria-hidden="true" />
      {props.facts ? (
        <p class="c-text facts">
          <Meta>
            <span class="c-title">{props.title}</span>
            {props.facts}
          </Meta>
        </p>
      ) : (
        <p class="c-text">
          <span class="c-title">{props.title}</span>
          {props.children ? <span class="c-msg">{props.children}</span> : null}
        </p>
      )}
      {props.also ? (
        <>
          <span class={`c-also-mark ${props.also.tone}`} aria-hidden="true">
            <Dynamic component={props.also.icon} size={16} />
          </span>
          <p class={`c-text c-also ${props.also.tone}`}>
            <span class="c-title">{props.also.title}</span>
            {props.also.msg ? <span class="c-msg">{props.also.msg}</span> : null}
          </p>
        </>
      ) : null}
      {props.actions || props.more ? (
        <div class="c-acts cta-row cta-stack">
          {props.actions}
          {props.more ? (
            <button type="button" class="c-more" aria-expanded={open.get()} aria-controls={`${uid}-more`} onclick={() => open.set(!open.peek())}>
              {props.moreLabel ?? 'Details'}
            </button>
          ) : null}
        </div>
      ) : null}
      {props.more ? (
        <div class="c-detail" id={`${uid}-more`} hidden={!open.get()}>
          {props.more}
        </div>
      ) : null}
    </div>
  );
}

css`
  .callout {
    display: grid;
    grid-template-columns: auto minmax(0, 1fr) auto;
    align-items: center;
    gap: var(--space-2) var(--space-3);
    min-height: 44px;
    padding: var(--space-2) var(--space-2) var(--space-2) var(--space-4);
    background: var(--bg-panel);
    border: 1px solid var(--line-panel);
    border-radius: var(--radius-lg);
  }
  .callout > :global(svg) { flex-shrink: 0; }
  .c-also-mark { display: inline-flex; color: var(--text-tertiary); }
  .neutral > :global(svg) { color: var(--text-tertiary); }
  .danger > :global(svg), .c-also-mark.danger { color: var(--danger-text); }
  .warning > :global(svg), .c-also-mark.warning { color: var(--warning-text); }
  .success > :global(svg), .c-also-mark.success { color: var(--success-text); }
  .callout.danger { border-left-color: var(--danger-solid); box-shadow: inset 1px 0 0 var(--danger-solid); }
  .callout.warning { border-left-color: var(--warning-solid); box-shadow: inset 1px 0 0 var(--warning-solid); }
  .two .c-acts { grid-column: 3; grid-row: 1 / span 2; }
  .two .c-detail { grid-row: 3; }
  .c-text { min-width: 0; color: var(--text-secondary); text-wrap: pretty; }
  .c-title { margin-right: var(--space-2); font-weight: var(--weight-medium); color: var(--text-primary); }
  .c-msg :global(.num), .facts :global(.num) { color: var(--text-primary); }
  .facts .c-title { margin-right: 0; }
  .c-acts { display: flex; align-items: center; justify-content: flex-end; gap: var(--space-2); }
  .c-acts:not(:has(*)) { display: none; }
  .c-more {
    display: inline-flex;
    align-items: center;
    gap: var(--space-1);
    height: var(--control-md);
    padding: 0 var(--space-2);
    border-radius: var(--radius-md);
    font-size: var(--type-sm-size);
    color: var(--text-secondary);
    white-space: nowrap;
  }
  .c-more::before {
    content: '';
    width: 5px;
    height: 5px;
    margin: 0 4px 2px 2px;
    border-right: 1.5px solid currentColor;
    border-bottom: 1.5px solid currentColor;
    transform: rotate(45deg);
    transition: transform var(--dur-fast) var(--ease-standard);
  }
  .c-more[aria-expanded='true']::before { margin-bottom: -2px; transform: rotate(-135deg); }
  @media (hover: hover) {
    .c-more:hover { background: var(--bg-hover); color: var(--text-primary); }
  }
  .c-detail {
    grid-column: 2 / -1;
    min-width: 0;
    padding-bottom: var(--space-2);
    font-size: var(--type-sm-size);
    line-height: var(--type-sm-line);
    color: var(--text-secondary);
  }
  .c-detail[hidden] { display: none; }
  .c-detail :global(p:not(.d-head)) { max-inline-size: var(--measure); }
  @media (pointer: coarse) {
    .c-more { min-height: 44px; }
  }
  @media (max-width: 1023px) {
    .callout { grid-template-columns: auto minmax(0, 1fr); align-items: start; }
    .callout > :global(svg), .c-also-mark { margin-top: 2px; }
    .c-acts { margin-top: var(--space-1); grid-column: 2; justify-content: flex-start; flex-wrap: wrap; }
    .c-detail, .two .c-acts, .two .c-detail { grid-column: 2; grid-row: auto; }
  }
  @media (max-width: 767px) {
    .callout { padding: var(--space-3); }
    .c-msg { display: block; margin-top: 2px; font-size: var(--type-sm-size); line-height: var(--type-sm-line); }
    .run-in .c-msg { display: inline; font-size: inherit; line-height: inherit; }
    .c-acts:has(> :global(.btn)), .stack .c-detail { grid-column: 1 / -1; }
    .two .c-acts { grid-column: 2; }
    .brief .c-msg, .brief .facts :global(.ui-meta > :not(:first-child)) { display: none; }
  }
`;
