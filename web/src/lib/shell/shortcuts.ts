// Global keyboard shortcuts, G-chord navigation state, detail-page Escape back paths, and reference list.
import { signal } from 'fw';
import { isCompositionKey, isTyping } from '$lib/keys';
import { router } from '$lib/router';
import { hasOpenPopover as hasOpenPopoverBase } from '$lib/ui/internal';
import { keyPrefs } from '$lib/ui/keyPrefs';
import { mainNav, settingsNav } from './nav';
import { sidebar } from './sidebarState';

interface ShortcutHandlers { palette: () => void; shortcuts: () => void; gChord?: () => void; escape?: () => boolean }

export const G_CHORD_MS = 1200, gChord = signal(false), TOUCH_ONLY = '(hover: none) and (pointer: coarse)';
const SHOW_SHORTCUTS = 'folo:shortcuts';
export const showShortcuts = () => void window.dispatchEvent(new Event(SHOW_SHORTCUTS));
export const touchOnly = () => typeof matchMedia !== 'undefined' && matchMedia(TOUCH_ONLY).matches;

const MODIFIER_KEYS = new Set(['Shift', 'Control', 'Alt', 'Meta']);
const ALL_NAV = [...mainNav, settingsNav];
type ScRow = [keys: string, label: string, single?: 0 | 1, also?: string];
const grp = (group: string, rows: ScRow[]) =>
  rows.map(([keys, label, single, also]) => ({ keys, label, group, ...(single ? { single: true } : {}), ...(also ? { also } : {}) }));

/** Reference catalog of all Studio shortcuts shown in `ShortcutsDialog`. */
export const shortcutList: { keys: string; also?: string; label: string; group: string; single?: boolean }[] = [
  ...grp('General', [
    ['Mod+K', 'Command palette'],
    ['?', 'Keyboard shortcuts', 1],
    ['[', 'Collapse or expand the sidebar', 1],
    ['N', 'New training run', 1],
    ['Mod+Enter', 'Start the run (New run)'],
  ]),
  ...grp('Navigation', [
    ...ALL_NAV.map((n): ScRow => [n.keys, `Go to ${n.label}`, 1]),
    ['Escape', 'Back to the list (detail pages)', 1],
  ]),
  ...grp('Lists', [
    ['J K', 'Next / previous row', 1, 'ArrowDown ArrowUp'],
    ['Enter', 'Open the row'],
    ['X', 'Select the run to compare (Runs)', 1],
  ]),
  ...grp('Charts', [
    ['ArrowLeft ArrowRight', 'Move the chart cursor (focused chart)'],
    ['B', 'Make the next run, model or entry the baseline (Compare)', 1],
    ['1–4', 'Pin or unpin a run or entry (Compare)', 1],
    ['Escape', 'Unpin the highlighted run or entry (Compare)', 1],
    ['ArrowLeft ArrowRight', "Move through the confusion matrix's cells, paging its columns (focused matrix)"],
    ['Home End', 'First / last column of the confusion matrix (focused matrix)'],
    ['Space', "Trace or untrace a run's line (Compare's chips)"],
    ['Space', "Trace or untrace a class's curve (Model's per class)"],
  ]),
  ...grp('Datasets', [
    ['J K', 'Next / previous image (inspector)'],
    ['+ -', 'Zoom in / out (inspector)'],
    ['0', 'Fit image (inspector)'],
    ['B', 'Show or hide boxes (inspector)'],
    ['J K', 'Next / previous image (labeling editor)'],
    ['U', 'Next unlabeled image (labeling editor)'],
    ['1–9', "Set the active drawing or selected box's class (labeling editor)"],
    ['D', 'Duplicate the selected box (labeling editor)'],
    ['P', 'Copy boxes from the previous labeled image (labeling editor)'],
    ['Delete', 'Delete the selected box (labeling editor)', 0, 'Backspace'],
    ['ArrowLeft ArrowRight ArrowUp ArrowDown', 'Move the selected box a pixel, with Shift ten (labeling editor)'],
    ['Alt ArrowLeft ArrowRight ArrowUp ArrowDown', 'Resize the selected box from its bottom-right corner, with Shift by ten pixels (labeling editor)'],
    ['Mod+Z', 'Undo an edit of the boxes (labeling editor)'],
    ['Mod+Shift+Z', 'Redo it (labeling editor)', 0, 'Mod+Y'],
    ['Escape', 'Drop the selection, then close (labeling editor)'],
  ]),
];

/** Parent list path that Escape returns to from a detail route, or null. */
export function backPath(route: { name: string; params?: Record<string, string> }): string | null {
  const bench = `/benchmarks/${encodeURIComponent(route.params?.id ?? '')}`;
  const map: Record<string, string> = {
    run: '/runs', 'run-compare': '/runs', model: '/models', 'model-compare': '/models', dataset: '/datasets',
    'label-job': '/datasets/label', 'label-video': '/datasets/label', benchmark: '/benchmarks',
    'bench-entry': bench, 'bench-compare': bench, 'bench-loop': `${bench}?tab=loops`,
  };
  return Object.hasOwn(map, route.name) ? map[route.name]! : null;
}

const atRest = (el: Element | null) => !el || el === document.body || (el instanceof HTMLElement && (el.id === 'content' || el.hasAttribute('data-route-focus')));

/** True when an info popover or native HTML popover is currently open. */
export const hasOpenPopover = (): boolean => hasOpenPopoverBase(false);

/** Installs global Studio keyboard shortcuts and returns a cleanup callback. */
export function installShortcuts(h: ShortcutHandlers): () => void {
  let pendingG = 0, chordTimer: ReturnType<typeof setTimeout> | undefined;
  const clearChord = () => {
    if (chordTimer !== undefined) (clearTimeout(chordTimer), (chordTimer = undefined));
    pendingG = 0;
    if (gChord.peek()) gChord.set(false);
  };

  const onkeydown = (e: KeyboardEvent) => {
    if (isCompositionKey(e)) { if (pendingG) clearChord(); return; }
    if ((e.metaKey || e.ctrlKey) && !e.altKey && e.key.toLowerCase() === 'k') {
      if (document.querySelector('dialog[open]:not(.palette):not(.shortcuts)')) return;
      clearChord(); e.preventDefault();
      return void h.palette();
    }
    if (MODIFIER_KEYS.has(e.key)) return;
    if (e.defaultPrevented || e.metaKey || e.ctrlKey || e.altKey || isTyping(e) || document.querySelector('dialog[open]')) {
      if (pendingG) clearChord();
      return;
    }
    if (!pendingG && !e.repeat && e.key === 'Escape' && h.escape?.()) return void e.preventDefault();
    if (!keyPrefs.singleKeys) { if (pendingG) clearChord(); return; }
    if (e.repeat) return;

    const k = e.key.toLowerCase();
    if (pendingG) {
      const live = Date.now() - pendingG < G_CHORD_MS;
      clearChord();
      if (live) {
        if (e.key === 'Escape') return void e.preventDefault();
        const target = ALL_NAV.find((n) => n.keys === `G ${k.toUpperCase()}`);
        if (target) (e.preventDefault(), router.go(target.path));
        return;
      }
      if (e.key === 'Escape' && h.escape?.()) return void e.preventDefault();
    }
    if (k === 'g' && !e.shiftKey) {
      pendingG = Date.now(); gChord.set(true);
      clearTimeout(chordTimer); chordTimer = setTimeout(clearChord, G_CHORD_MS);
      return void h.gChord?.();
    }
    if (e.key === 'Escape') {
      const back = backPath(router.route);
      if (back && atRest(document.activeElement) && !hasOpenPopover() && !document.querySelector('[aria-expanded="true"][aria-haspopup]')) (e.preventDefault(), router.go(back));
    } else if (e.key === '?') { if (!touchOnly()) (e.preventDefault(), h.shortcuts()); }
    else if (e.key === '[' && sidebar.visible) (e.preventDefault(), sidebar.toggle());
    else if (k === 'n') (e.preventDefault(), router.go('/runs/new'));
  };

  const onshow = () => !touchOnly() && h.shortcuts();
  const pairs: [string, EventListener][] = [['keydown', onkeydown as EventListener], ['blur', clearChord], [SHOW_SHORTCUTS, onshow]];
  for (const [ev, fn] of pairs) window.addEventListener(ev, fn);
  return () => { clearChord(); for (const [ev, fn] of pairs) window.removeEventListener(ev, fn); };
}
