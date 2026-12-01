/** Inline empty state with optional corner-framed icon mark, title, backtick-aware description, and actions. */
import { css, Dynamic } from 'fw';
import CodeText from './CodeText';
import type { IconType } from './types';

export interface EmptyStateProps {
  icon?: IconType;
  title: string;
  description?: string;
  actions?: JSX.Element;
}

export default function EmptyState(props: EmptyStateProps) {
  return (
    <div class="empty" class:bare={!props.icon}>
      {props.icon ? (
        <div class="mark" aria-hidden="true">
          <span class="corner tl"></span>
          <span class="corner tr"></span>
          <span class="corner bl"></span>
          <span class="corner br"></span>
          <Dynamic component={props.icon} size={14} strokeWidth={1.75} />
        </div>
      ) : null}
      <p class="title">{props.title}</p>
      {props.description ? <p class="desc"><CodeText text={props.description!} /></p> : null}
      {props.actions ? <div class="actions">{props.actions}</div> : null}
    </div>
  );
}

css`
  .empty { display: grid; grid-template-columns: 24px minmax(0, 1fr); column-gap: var(--space-3); align-items: center; padding: var(--space-5) var(--space-4); }
  .empty.bare { grid-template-columns: minmax(0, 1fr); }
  .empty > :not(.mark) { grid-column: -2; }
  :global(.page) > .empty { padding: var(--space-1) 0; }
  :global(.pad-md > .body) > .empty, :global(.pad-sm > .body) > .empty { padding: var(--space-1) 0; }
  .mark { position: relative; display: grid; place-items: center; width: 24px; height: 24px; color: var(--text-tertiary); }
  .corner { position: absolute; width: 6px; height: 6px; border: 0 solid var(--line-strong); }
  .tl { top: 0; left: 0; border-top-width: 1.5px; border-left-width: 1.5px; border-top-left-radius: 2px; }
  .tr { top: 0; right: 0; border-top-width: 1.5px; border-right-width: 1.5px; border-top-right-radius: 2px; }
  .bl { bottom: 0; left: 0; border-bottom-width: 1.5px; border-left-width: 1.5px; border-bottom-left-radius: 2px; }
  .br { bottom: 0; right: 0; border-bottom-width: 1.5px; border-right-width: 1.5px; border-bottom-right-radius: 2px; }
  .title { font-weight: var(--weight-medium); color: var(--text-primary); }
  .desc { max-inline-size: var(--measure); color: var(--text-secondary); }
  .actions { display: flex; flex-wrap: wrap; gap: var(--space-2); margin-top: var(--space-3); }
`;
