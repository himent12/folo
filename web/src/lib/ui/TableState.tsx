/** Full-width table body row framing an inline EmptyState or ErrorState. */
import { css } from 'fw';

export interface TableStateProps {
  cols: number;
  children: JSX.Element;
}

export default function TableState(props: TableStateProps) {
  return (
    <tr class="state">
      <td colspan={props.cols}><div class="frame">{props.children}</div></td>
    </tr>
  );
}

css`
  .state td { height: auto; padding: 0; white-space: normal; font-weight: var(--weight-regular); color: var(--text-secondary); box-shadow: none; }
  .state:hover { background: none; }
  .frame { padding: var(--space-4); }
  .state .frame > :global(*) { padding: 0; }
  @media (max-width: 767px) { .frame { padding: var(--space-3) var(--space-4); } }
`;
