/** Decorative top grab bar for phone bottom sheets (`ui/sheetDrag`). */
import { css } from 'fw';

export default function SheetHandle() {
  return <span class="sheet-handle" aria-hidden="true"></span>;
}

css`
  .sheet-handle { position: absolute; top: var(--space-2); left: 50%; width: 36px; height: 4px; transform: translateX(-50%); border-radius: var(--radius-full); background: var(--line-strong); pointer-events: none; }
`;
