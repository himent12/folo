// Per-page command palette registry, scoped single-key/dialog key helpers, clipboard copy, and recent palette ids.
import { effect, signal, untrack } from 'fw';
import { isTyping } from '$lib/keys';
import { keyPrefs } from '$lib/ui/keyPrefs';
import { toast } from '$lib/ui/toast';
import type { IconType } from '$lib/ui/types';

export interface PageCommand {
  id: string;
  label: string;
  icon: IconType;
  match?: string[];
  keys?: string;
  run: () => void;
}

const items = signal<PageCommand[]>([]);
export const pageCommandList = {
  get items(): PageCommand[] { return items.get(); },
  set items(v: PageCommand[]) { items.set(v); },
};

/** Registers reactive page commands for the calling component's lifetime. */
export function pageCommands(get: () => PageCommand[]) {
  effect(() => {
    const mine = get();
    untrack(() => { pageCommandList.items = [...pageCommandList.items.filter((c) => !mine.some((m) => m.id === c.id)), ...mine]; });
    return () => untrack(() => { pageCommandList.items = pageCommandList.items.filter((c) => !mine.includes(c)); });
  });
}

/** Registers single-key shortcuts for a mounted page using global typing/dialog/preference guards. */
export function pageKeys(handler: (key: string) => boolean) {
  effect(() => {
    const onkeydown = (e: KeyboardEvent) => {
      if (e.defaultPrevented || e.repeat || e.metaKey || e.ctrlKey || e.altKey || isTyping(e)) return;
      if (!keyPrefs.singleKeys || document.querySelector('dialog[open]')) return;
      if (handler(e.key)) e.preventDefault();
    };
    window.addEventListener('keydown', onkeydown);
    return () => window.removeEventListener('keydown', onkeydown);
  });
}

/** True when `e` is an unhandled non-Cmd/Ctrl key targeting an open `dialog` outside editable inputs. */
export const dialogKey = (e: KeyboardEvent, dialog: Element | null | undefined): boolean =>
  !e.defaultPrevented && !e.metaKey && !e.ctrlKey && !isTyping(e) &&
  dialog instanceof HTMLDialogElement && dialog.open && e.target instanceof Node && dialog.contains(e.target);

/** Copies `text` to the clipboard and shows a success or error toast. */
export async function copyText(text: string, what: string) {
  try {
    await navigator.clipboard.writeText(text);
    toast.success(`Copied ${what}`, text);
  } catch (e) {
    toast.error(e, `Could not copy the ${what}`);
  }
}

const RECENT_KEY = 'folo.palette.recent';
const RECENT_MAX = 5;

/** Recently chosen palette item ids, newest first (empty when storage is unavailable). */
export function recentIds(): string[] {
  try {
    const v = JSON.parse(localStorage.getItem(RECENT_KEY) ?? '[]');
    return Array.isArray(v) ? v.filter((x): x is string => typeof x === 'string').slice(0, RECENT_MAX) : [];
  } catch {
    return [];
  }
}

/** Persists `id` as the most recently chosen command palette item. */
export function rememberRecent(id: string) {
  try { localStorage.setItem(RECENT_KEY, JSON.stringify([id, ...recentIds().filter((x) => x !== id)].slice(0, RECENT_MAX))); }
  catch { /* storage unavailable */ }
}
