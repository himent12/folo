// Global keyboard shortcuts, G-chord navigation state, detail-page Escape back paths, and reference list.
import { signal } from 'fw';
import { isTyping } from '$lib/keys';
import { router } from '$lib/router';
import { keyPrefs } from '$lib/ui/keyPrefs';
import { mainNav, settingsNav } from './nav';
import { sidebar } from './sidebarState';

export interface ShortcutHandlers { palette: () => void; shortcuts: () => void; gChord?: () => void; escape?: () => boolean }

export const G_CHORD_MS = 1200;
export const gChord = signal(false);
export const SHOW_SHORTCUTS = 'folo:shortcuts';
export const showShortcuts = () => void window.dispatchEvent(new Event(SHOW_SHORTCUTS));
export const TOUCH_ONLY = '(hover: none) and (pointer: coarse)';
export const touchOnly = () => typeof matchMedia !== 'undefined' && matchMedia(TOUCH_ONLY).matches;

const MODIFIER_KEYS = new Set(['Shift', 'Control', 'Alt', 'Meta']);
const ALL_NAV = [...mainNav, settingsNav];
const sc = (keys: string, label: string, group: string, single?: boolean, also?: string) => ({ keys, label, group, ...(single ? { single } : {}), ...(also ? { also } : {}) });

/** Reference catalog of all Studio shortcuts shown in `ShortcutsDialog`. */
export const shortcutList: { keys: string; also?: string; label: string; group: string; single?: boolean }[] = [
  sc('Mod+K', 'Command palette', 'General'),
  sc('?', 'Keyboard shortcuts', 'General', true),
  sc('[', 'Collapse or expand the sidebar', 'General', true),
  sc('N', 'New training run', 'General', true),
  sc('Mod+Enter', 'Start the run (New run)', 'General'),
  ...ALL_NAV.map((n) => sc(n.keys, `Go to ${n.label}`, 'Navigation', true)),
  sc('Escape', 'Back to the list (detail pages)', 'Navigation', true),
  sc('J K', 'Next / previous row', 'Lists', true, 'ArrowDown ArrowUp'),
  sc('Enter', 'Open the row', 'Lists'),
  sc('X', 'Select the run to compare (Runs)', 'Lists', true),
  sc('ArrowLeft ArrowRight', 'Move the chart cursor (focused chart)', 'Charts'),
  sc('B', 'Make the next run or entry the baseline (Compare)', 'Charts', true),
  sc('1–4', 'Pin or unpin a run or entry (Compare)', 'Charts', true),
  sc('Escape', 'Unpin the highlighted run or entry (Compare)', 'Charts', true),
  sc('ArrowLeft ArrowRight', "Move through the confusion matrix's cells, paging its columns (focused matrix)", 'Charts'),
  sc('Home End', 'First / last column of the confusion matrix (focused matrix)', 'Charts'),
  sc('Space', "Trace or untrace a run's line (Compare's chips)", 'Charts'),
  sc('Space', "Trace or untrace a class's curve (Model's per class)", 'Charts'),
  sc('J K', 'Next / previous image (inspector)', 'Datasets'),
  sc('+ -', 'Zoom in / out (inspector)', 'Datasets'),
  sc('0', 'Fit image (inspector)', 'Datasets'),
  sc('B', 'Show or hide boxes (inspector)', 'Datasets'),
  sc('J K', 'Next / previous image (labeling editor)', 'Datasets'),
  sc('U', 'Next unlabeled image (labeling editor)', 'Datasets'),
  sc('1–9', "Set the active drawing or selected box's class (labeling editor)", 'Datasets'),
  sc('D', 'Duplicate the selected box (labeling editor)', 'Datasets'),
  sc('P', 'Copy boxes from the previous labeled image (labeling editor)', 'Datasets'),
  sc('Delete', 'Delete the selected box (labeling editor)', 'Datasets', false, 'Backspace'),
  sc('ArrowLeft ArrowRight ArrowUp ArrowDown', 'Move the selected box a pixel, with Shift ten (labeling editor)', 'Datasets'),
  sc('Alt ArrowLeft ArrowRight ArrowUp ArrowDown', 'Resize the selected box from its bottom-right corner, with Shift by ten pixels (labeling editor)', 'Datasets'),
  sc('Mod+Z', 'Undo an edit of the boxes (labeling editor)', 'Datasets'),
  sc('Mod+Shift+Z', 'Redo it (labeling editor)', 'Datasets', false, 'Mod+Y'),
  sc('Escape', 'Drop the selection, then close (labeling editor)', 'Datasets'),
];

/** Parent list path that Escape returns to from a detail route, or null. */
export function backPath(route: { name: string; params?: Record<string, string> }): string | null {
  const bench = `/benchmarks/${encodeURIComponent(route.params?.id ?? '')}`;
  return ({
    run: '/runs', 'run-compare': '/runs', model: '/models', dataset: '/datasets',
    'label-jobs': '/datasets', 'label-job': '/datasets/label', benchmark: '/benchmarks',
    'bench-entry': bench, 'bench-compare': bench, 'bench-loop': `${bench}?tab=loops`,
  } as Record<string, string>)[route.name] ?? null;
}

const atRest = (el: Element | null) => !el || el === document.body || (el instanceof HTMLElement && (el.id === 'content' || el.hasAttribute('data-route-focus')));
const hasOpenPopover = () => {
  if (document.querySelector('.info-pop.open')) return true;
  try { return !!document.querySelector('[popover]:popover-open'); } catch { return false; }
};

/** Installs global Studio keyboard shortcuts and returns a cleanup callback. */
export function installShortcuts(h: ShortcutHandlers): () => void {
  let pendingG = 0, chordTimer: ReturnType<typeof setTimeout> | undefined;
  const clearChord = () => {
    if (chordTimer !== undefined) ((clearTimeout(chordTimer)), (chordTimer = undefined));
    pendingG = 0;
    if (gChord.peek()) gChord.set(false);
  };

  const onkeydown = (e: KeyboardEvent) => {
    if ((e.metaKey || e.ctrlKey) && !e.altKey && e.key.toLowerCase() === 'k') {
      if (document.querySelector('dialog[open]:not(.palette):not(.shortcuts)')) return;
      clearChord(); e.preventDefault();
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
      pendingG = Date.now(); gChord.set(true);
      clearTimeout(chordTimer); chordTimer = setTimeout(clearChord, G_CHORD_MS);
      return void h.gChord?.();
    }
    if (e.key === 'Escape') {
      const back = backPath(router.route);
      if (back && atRest(document.activeElement) && !hasOpenPopover() && !document.querySelector('[aria-expanded="true"][aria-haspopup]')) (e.preventDefault(), router.go(back));
    } else if (e.key === '?') { if (!touchOnly()) (e.preventDefault(), h.shortcuts()); }
    else if (e.key === '[') { e.preventDefault(); sidebar.toggle(); }
    else if (k === 'n') { e.preventDefault(); router.go('/runs/new'); }
  };

  const onshow = () => !touchOnly() && h.shortcuts();
  window.addEventListener('keydown', onkeydown);
  window.addEventListener('blur', clearChord);
  window.addEventListener(SHOW_SHORTCUTS, onshow);
  return () => { clearChord(); window.removeEventListener('keydown', onkeydown); window.removeEventListener('blur', clearChord); window.removeEventListener(SHOW_SHORTCUTS, onshow); };
}
