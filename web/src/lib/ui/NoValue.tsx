/** Missing-value em dash in tertiary ink with an accessible screen-reader label. */
import { css } from 'fw';

export interface NoValueProps {
  label?: string;
}

export default function NoValue(props: NoValueProps) {
  return (
    <span class="no-value">
      <span aria-hidden="true">—</span>
      <span class="sr-only">{props.label ?? 'no score yet'}</span>
    </span>
  );
}

css`
  .no-value { color: var(--text-tertiary); font-weight: var(--weight-regular); }
`;
