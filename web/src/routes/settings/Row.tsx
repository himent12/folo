/** One Settings row: name + description on the left, control or fact on the right, optional full-width `below`. */
import { css } from 'fw';

export interface RowProps {
  name: JSX.Element;
  desc?: JSX.Element;
  /** The control, or the fact the row states. */
  control?: JSX.Element;
  /** Align to the name's baseline (facts) instead of vertical center (controls). */
  fact?: boolean;
  below?: JSX.Element;
  /** Input id when the name should render as a `<label>`. */
  for?: string;
  /** Description element id for `aria-describedby`. */
  descId?: string;
  class?: string;
}

export default function Row(props: RowProps) {
  return (
    <div class={`s-row ${props.class ?? ''}`} class:fact={!!props.fact}>
      <div class="s-text">
        {props.for ? <label class="s-name" for={props.for}>{props.name}</label> : <p class="s-name">{props.name}</p>}
        {props.desc ? <p class="s-desc" id={props.descId}>{props.desc}</p> : null}
      </div>
      {props.control ? <div class="s-ctl">{props.control}</div> : null}
      {props.below ? <div class="s-below">{props.below}</div> : null}
    </div>
  );
}

css`
  :global(.s-row) { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: var(--space-2) var(--space-6); min-height: 56px; padding: var(--space-2) var(--space-4); }
  :global(.s-row) + :global(.s-row),
  :global(.s-row) + :global(.s-rows),
  :global(.s-rows) + :global(.s-row),
  :global(.s-rows) > :global(*) + :global(*) { border-top: 1px solid var(--line-subtle); }
  :global(.s-row.fact) { align-items: baseline; }
  .s-text { flex: 1 1 240px; min-width: 0; display: grid; gap: 2px; }
  .s-name { font-weight: var(--weight-medium); color: var(--text-primary); }
  .s-desc { font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-tertiary); }
  .s-ctl { flex-shrink: 0; display: flex; align-items: center; justify-content: flex-end; gap: var(--space-2); min-width: 0; max-width: 100%; }
  .s-below { flex: 1 0 100%; min-width: 0; }
`;
