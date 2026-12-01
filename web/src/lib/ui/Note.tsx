/** Tertiary qualifier note following a value after a real breakable space. */
import { css } from 'fw';

export interface NoteProps {
  text: string;
  fact?: boolean;
}

export default function Note(props: NoteProps) {
  return (
    <>
      {' '}
      <span class="ui-note" data-fact={props.fact ? '' : undefined}>{props.text}</span>
    </>
  );
}

css`
  .ui-note { white-space: nowrap; font-family: var(--font-sans); font-size: var(--type-sm-size); font-weight: var(--weight-regular); color: var(--text-tertiary); }
`;
