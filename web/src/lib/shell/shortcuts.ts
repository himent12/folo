// Global keyboard shortcuts, G-chord navigation state, detail-page Escape back paths, and reference list.
import { signal } from 'fw';
import { isTyping } from '$lib/keys';
import { router } from '$lib/router';
import { keyPrefs } from '$lib/ui/keyPrefs';
import { mainNav, settingsNav } from './nav';
import { sidebar } from './sidebarState';

export interface ShortcutHandlers {
  palette: () => void;
  shortcuts: () => void;
  gChord?: () => void;
  escape?: () => boolean;
}

/** How long a G-chord stays armed waiting for its second navigation key (ms). */
export const G_CHORD_MS = 1200;

/** Reactive flag: true while a G-chord ("go to") sequence is armed. */
export const gChord = signal(false);

const MODIFIER_KEYS = new Set(['Shift', 'Control', 'Alt', 'Meta']);
const ALL_NAV = [...mainNav, settingsNav];

/** Window event name opening the shortcuts dialog from anywhere (e.g. Settings). */
export const SHOW_SHORTCUTS = 'folo:shortcuts';

/** Dispatches `SHOW_SHORTCUTS` to open the keyboard shortcuts dialog. */
export const showShortcuts = () => void window.dispatchEvent(new Event(SHOW_SHORTCUTS));

/** Media query matching touch-only devices (no hover, coarse pointer). */
export const TOUCH_ONLY = '(hover: none) and (pointer: coarse)';

/** True on touch-only devices where the shortcuts reference is omitted. */
export const touchOnly = () => typeof matchMedia !== 'undefined' && matchMedia(TOUCH_ONLY).matches;

/** Reference catalog of all Studio shortcuts shown in `ShortcutsDialog`. */
export const shortcutList: { keys: string; also?: string; label: string; group: string; single?: boolean }[] = [
  { keys: 'Mod+K', label: 'Command palette', group: 'General' },
  { keys: '?', label: 'Keyboard shortcuts', group: 'General', single: true },
  { keys: '[', label: 'Collapse or expand the sidebar', group: 'General', single: true },
  { keys: 'N', label: 'New training run', group: 'General', single: true },
  { keys: 'Mod+Enter', label: 'Start the run (New run)', group: 'General' },
  ...ALL_NAV.map((n) => ({ keys: n.keys, label: `Go to ${n.label}`, group: 'Navigation', single: true })),
  { keys: 'Escape', label: 'Back to the list (detail pages)', group: 'Navigation', single: true },
  { keys: 'J K', also: 'ArrowDown ArrowUp', label: 'Next / previous row', group: 'Lists', single: true },
  { keys: 'Enter', label: 'Open the row', group: 'Lists' },
  { keys: 'X', label: 'Select the run to compare (Runs)', group: 'Lists', single: true },
  { keys: 'ArrowLeft ArrowRight', label: 'Move the chart cursor (focused chart)', group: 'Charts' },
  { keys: 'B', label: 'Make the next run or entry the baseline (Compare)', group: 'Charts', single: true },
  { keys: '1–4', label: 'Pin or unpin a run or entry (Compare)', group: 'Charts', single: true },
  { keys: 'Escape', label: 'Unpin the highlighted run or entry (Compare)', group: 'Charts', single: true },
  { keys: 'ArrowLeft ArrowRight', label: "Move through the confusion matrix's cells, paging its columns (focused matrix)", group: 'Charts' },
  { keys: 'Home End', label: 'First / last column of the confusion matrix (focused matrix)', group: 'Charts' },
  { keys: 'Space', label: "Trace or untrace a run's line (Compare's chips)", group: 'Charts' },
  { keys: 'Space', label: "Trace or untrace a class's curve (Model's per class)", group: 'Charts' },
  { keys: 'J K', label: 'Next / previous image (inspector)', group: 'Datasets' },
  { keys: '+ -', label: 'Zoom in / out (inspector)', group: 'Datasets' },
  { keys: '0', label: 'Fit image (inspector)', group: 'Datasets' },
  { keys: 'B', label: 'Show or hide boxes (inspector)', group: 'Datasets' },
  { keys: 'J K', label: 'Next / previous image (labeling editor)', group: 'Datasets' },
  { keys: 'U', label: 'Next unlabeled image (labeling editor)', group: 'Datasets' },
  { keys: '1–9', label: "Set the active drawing or selected box's class (labeling editor)", group: 'Datasets' },
  { keys: 'D', label: 'Duplicate the selected box (labeling editor)', group: 'Datasets' },
  { keys: 'P', label: 'Copy boxes from the previous labeled image (labeling editor)', group: 'Datasets' },
  { keys: 'Delete', also: 'Backspace', label: 'Delete the selected box (labeling editor)', group: 'Datasets' },
  { keys: 'ArrowLeft ArrowRight ArrowUp ArrowDown', label: 'Move the selected box a pixel, with Shift ten (labeling editor)', group: 'Datasets' },
  { keys: 'Alt ArrowLeft ArrowRight ArrowUp ArrowDown', label: 'Resize the selected box from its bottom-right corner, with Shift by ten pixels (labeling editor)', group: 'Datasets' },
  { keys: 'Mod+Z', label: 'Undo an edit of the boxes (labeling editor)', group: 'Datasets' },
  { keys: 'Mod+Shift+Z', also: 'Mod+Y', label: 'Redo it (labeling editor)', group: 'Datasets' },
  { keys: 'Escape', label: 'Drop the selection, then close (labeling editor)', group: 'Datasets' },
];

/** Parent list path that Escape returns to from a detail route, or null. */
export function backPath(route: { name: string; params?: Record<string, string> }): string | null {
  const bench = `/benchmarks/${encodeURIComponent(route.params?.id ?? '')}`;
  const back: Record<string, string> = {
    run: '/runs', 'run-compare': '/runs', model: '/models', dataset: '/datasets',
    'label-jobs': '/datasets', 'label-job': '/datasets/label', benchmark: '/benchmarks',
    'bench-entry': bench, 'bench-compare': bench, 'bench-loop': `${bench}?tab=loops`,
  };
  return back[route.name] ?? null;
}

const atRest = (el: Element | null) =>
  !el || el === document.body || (el instanceof HTMLElement && (el.id === 'content' || el.hasAttribute('data-route-focus')));

function hasOpenPopover(): boolean {
  if (document.querySelector('.info-pop.open')) return true;
  try { return !!document.querySelector('[popover]:popover-open'); } catch { return false; }
}

/** Installs global Studio keyboard shortcuts and returns a cleanup callback. */
export function installShortcuts(h: ShortcutHandlers): () => void {
  let pendingG = 0;
  let chordTimer: ReturnType<typeof setTimeout> | undefined;

  const clearChord = () => {
    if (chordTimer !== undefined) ((clearTimeout(chordTimer)), (chordTimer = undefined));
    pendingG = 0;
    if (gChord.peek()) gChord.set(false);
  };

  const onkeydown = (e: KeyboardEvent) => {
    if ((e.metaKey || e.ctrlKey) && !e.altKey && e.key.toLowerCase() === 'k') {
      if (document.querySelector('dialog[open]:not(.palette):not(.shortcuts)')) return;
      clearChord();
      e.preventDefault();
      return void h.palette();
    }
    if (MODIFIER_KEYS.has(e.key)) return;
    if (e.defaultPrevented || e.isComposing || e.metaKey || e.ctrlKey || e.altKey || isTyping(e) || document.querySelector('dialog[open]')) {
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
      pendingG = Date.now();
      gChord.set(true);
      clearTimeout(chordTimer);
      chordTimer = setTimeout(clearChord, G_CHORD_MS);
      return void h.gChord?.();
    }
    if (e.key === 'Escape') {
      const back = backPath(router.route);
      if (back && atRest(document.activeElement) && !hasOpenPopover() && !document.querySelector('[aria-expanded="true"][aria-haspopup]')) {
        e.preventDefault();
        router.go(back);
      }
    } else if (e.key === '?') {
      if (!touchOnly()) (e.preventDefault(), h.shortcuts());
    } else if (e.key === '[') {
      e.preventDefault();
      sidebar.toggle();
    } else if (k === 'n') {
      e.preventDefault();
      router.go('/runs/new');
    }
  };

  const onshow = () => !touchOnly() && h.shortcuts();
  window.addEventListener('keydown', onkeydown);
  window.addEventListener('blur', clearChord);
  window.addEventListener(SHOW_SHORTCUTS, onshow);
  return () => {
    clearChord();
    window.removeEventListener('keydown', onkeydown);
    window.removeEventListener('blur', clearChord);
    window.removeEventListener(SHOW_SHORTCUTS, onshow);
  };
}
