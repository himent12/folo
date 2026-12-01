// Keyboard roving focus for list tables (`use:rowNav`): J/K, arrows, Home/End, Enter, optional X toggle, and session resume.
import { isTyping } from '$lib/keys';
import { on } from './internal';
import { keyPrefs } from './keyPrefs';

export interface RowNavOptions {
  /** Handler for `X` on a focused row (e.g. compare selection). */
  toggle?: (row: HTMLElement) => void;
}

const isRowVisible = (r: HTMLElement) => !r.hidden && r.style.display !== 'none' && (!r.checkVisibility || r.checkVisibility());

/** Visible `[data-row]` elements inside a visible container. */
export function navRows(root: HTMLElement): HTMLElement[] {
  if (root.checkVisibility && !root.checkVisibility()) return [];
  const out: HTMLElement[] = [];
  for (const r of root.querySelectorAll<HTMLElement>('[data-row]')) if (isRowVisible(r)) out.push(r);
  return out;
}

function stepVisibleRow(root: HTMLElement, from: HTMLElement, move: number | 'first' | 'last'): HTMLElement | undefined {
  if (root.checkVisibility && !root.checkVisibility()) return undefined;
  const list = root.querySelectorAll<HTMLElement>('[data-row]');
  const n = list.length;
  if (!n) return undefined;
  const firstVis = () => { for (let i = 0; i < n; i++) if (isRowVisible(list[i]!)) return list[i]; };
  if (move === 'first') return firstVis();
  if (move === 'last') { for (let i = n - 1; i >= 0; i--) if (isRowVisible(list[i]!)) return list[i]; return undefined; }
  let idx = -1;
  for (let i = 0; i < n; i++) if (list[i] === from) { idx = i; break; }
  if (idx < 0) return firstVis();
  const dir = move > 0 ? 1 : -1;
  for (let i = idx + dir; i >= 0 && i < n; i += dir) if (isRowVisible(list[i]!)) return list[i];
  return isRowVisible(from) ? from : undefined;
}

const hasRowNode = (nodes: NodeList) =>
  Array.from(nodes).some((n) => n.nodeType === 1 && ((n as Element).hasAttribute('data-row') || !!(n as Element).querySelector('[data-row]')));

/** Assigns tabindex=0 to `keep` (if in `rows`) or the first row, and -1 to the rest. */
export function settleTabStop(rows: HTMLElement[], keep?: HTMLElement | null): HTMLElement | undefined {
  const stop = keep && rows.includes(keep) ? keep : rows[0];
  for (const r of rows) r.tabIndex = r === stop ? 0 : -1;
  return stop;
}

/** Row `delta` steps from `from` (clamped), or `'first'` / `'last'`. */
export function stepRow(rows: HTMLElement[], from: HTMLElement | null, delta: number | 'first' | 'last'): HTMLElement | undefined {
  if (!rows.length) return undefined;
  if (delta === 'first') return rows[0];
  if (delta === 'last') return rows[rows.length - 1];
  const i = from ? rows.indexOf(from) : -1;
  return rows[i < 0 ? 0 : Math.min(rows.length - 1, Math.max(0, i + delta))];
}

const MOVES: Record<string, number | 'first' | 'last'> = { j: 1, ArrowDown: 1, k: -1, ArrowUp: -1, Home: 'first', End: 'last' };
const LETTERS = new Set(['j', 'k', 'x']);
const lastRow = new Map<string, string>();
const listKey = (root: HTMLElement) => `${location.hash.split('?')[0]}|${root.getAttribute('aria-label') ?? ''}`;

/** Clears remembered list row positions (for tests). */
export const forgetRows = () => lastRow.clear();

/** Action (`use:rowNav`) wiring roving row navigation onto a table or list container. */
export function rowNav(root: HTMLElement, opts: RowNavOptions = {}) {
  let options = opts;
  let current: HTMLElement | null = null;
  let resumed = false;
  const list = listKey(root);
  const remember = (row: HTMLElement) => {
    resumed = true;
    if (row.dataset.id === undefined) lastRow.delete(list);
    else lastRow.set(list, row.dataset.id);
  };
  const activate = (row: HTMLElement, rows?: HTMLElement[]) => {
    const prev = current;
    current = row;
    if (rows) settleTabStop(rows, row);
    else if (prev && prev !== row && root.contains(prev) && prev.tabIndex === 0) (prev.tabIndex = -1), (row.tabIndex = 0);
    else settleTabStop(navRows(root), row);
  };
  const settle = () => {
    const rows = navRows(root);
    const was = resumed ? undefined : lastRow.get(list);
    current = settleTabStop(rows, (was === undefined ? undefined : rows.find((r) => r.dataset.id === was)) ?? current) ?? null;
  };
  const focusRow = (row: HTMLElement | undefined, rows?: HTMLElement[]) => {
    if (!row) return;
    remember(row);
    activate(row, rows);
    row.focus();
    row.scrollIntoView?.({ block: 'nearest' });
  };
  const closestRow = (t: EventTarget | null) => {
    const row = (t as HTMLElement | null)?.closest<HTMLElement>('[data-row]');
    return row && root.contains(row) ? row : null;
  };
  const hasOpenPopover = () => {
    if (document.querySelector('.info-pop.open')) return true;
    try { return !!document.querySelector('[popover]:not([role="tooltip"]):popover-open'); } catch { return false; }
  };

  const observer = typeof MutationObserver === 'undefined' ? null : new MutationObserver((records) => {
    if (records.some((r) => hasRowNode(r.addedNodes) || hasRowNode(r.removedNodes))) settle();
  });
  observer?.observe(root, { childList: true, subtree: true });
  const off = [
    on<KeyboardEvent>(root, 'keydown', (e) => {
      if (e.defaultPrevented || e.metaKey || e.ctrlKey || e.altKey) return;
      const row = closestRow(e.target);
      if (!row || row !== e.target) return;
      const key = e.key.length === 1 ? e.key.toLowerCase() : e.key;
      if (LETTERS.has(key) && !keyPrefs.singleKeys) return;
      const move = MOVES[key];
      if (move !== undefined) (e.preventDefault(), focusRow(stepVisibleRow(root, row, move)));
      else if (e.key === 'Enter') (e.preventDefault(), row.click());
      else if (key === 'x' && options.toggle) (e.preventDefault(), options.toggle(row));
    }),
    on<FocusEvent>(root, 'focusin', (e) => {
      const row = closestRow(e.target);
      if (!row) return;
      remember(row);
      if (row !== current || row.tabIndex !== 0) activate(row);
    }),
    on<MouseEvent>(root, 'click', (e) => { const row = closestRow(e.target); if (row) remember(row); }),
    on<KeyboardEvent>(window, 'keydown', (e) => {
      if (e.defaultPrevented || e.metaKey || e.ctrlKey || e.altKey || isTyping(e)) return;
      if (!keyPrefs.singleKeys || document.querySelector('dialog[open], [role="menu"], .g-chord') || hasOpenPopover()) return;
      const k = e.key.toLowerCase();
      if (k !== 'j' && k !== 'k') return;
      const active = document.activeElement;
      if (active && active !== document.body && !(active instanceof HTMLElement && active.matches('main, h1, [data-route-focus]'))) return;
      const rows = navRows(root);
      if (!rows.length) return;
      e.preventDefault();
      focusRow(current && rows.includes(current) ? current : rows[0], rows);
    }),
  ];
  settle();

  return {
    update(next: RowNavOptions = {}) { options = next; },
    destroy() { observer?.disconnect(); off.forEach((f) => f()); },
  };
}
