/** Dot-separated metadata line that wraps whole items without trailing dots (single-line on desktop with `line`). */
import { css } from 'fw';

export interface MetaProps {
  children: JSX.Element;
  line?: boolean;
  class?: string;
  title?: string;
}

export default function Meta(props: MetaProps) {
  return (
    <span class={`ui-meta ${props.class ?? ''}`} class:line={props.line ?? false} title={props.title}>
      {props.children}
    </span>
  );
}

css`
  .ui-meta { display: flex; flex-wrap: wrap; align-items: baseline; row-gap: var(--space-1); min-width: 0; margin-left: -20px; clip-path: inset(-8px -8px -8px 16px); }
  .ui-meta > :global(*) { min-width: 0; white-space: nowrap; }
  .ui-meta > :global(*)::before {
    content: '·'; display: inline-block; flex: none; width: 20px; text-align: center;
    font-family: var(--font-sans); font-weight: var(--weight-regular); color: var(--text-tertiary); text-decoration: none;
  }
  :global(.ui-meta) .ui-meta.line { display: inline-flex; max-width: calc(100% - 20px); vertical-align: top; }
  @media (min-width: 768px) {
    :global(.ui-meta) .ui-meta.line { display: inline-block; }
    .ui-meta.line { display: block; margin-left: 0; clip-path: none; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
    .ui-meta.line > :global(*:first-child)::before { content: none; }
  }
`;
