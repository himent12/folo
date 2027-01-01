// Per-page command palette registry, scoped single-key/dialog key helpers, clipboard copy, and recent palette ids.
import { effect, signal, untrack } from 'fw';
import { isTyping } from '$lib/keys';
import { copyWithFeedback, readStorage, writeStorage } from '$lib/ui/internal';
import { keyPrefs } from '$lib/ui/keyPrefs';
import { toast } from '$lib/ui/toast';
import type { IconType } from '$lib/ui/types';

export interface PageCommand { id: string; label: string; icon: IconType; match?: string[]; keys?: string; run: () => void }

const items = signal<PageCommand[]>([]);
export const pageCommandList = { get items(): PageCommand[] { return items.get(); }, set items(v: PageCommand[]) { items.set(v); } };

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
      if (e.defaultPrevented || e.repeat || e.metaKey || e.ctrlKey || e.altKey || isTyping(e) || !keyPrefs.singleKeys || document.querySelector('dialog[open]')) return;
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

/** Copies `text` to the clipboard and shows a success or error toast. Success shows `detail`, normally the text itself. */
export const copyText = (text: string, what: string, detail = text) => copyWithFeedback(toast, text, `Copied ${what}`, `Could not copy the ${what}`, detail);

const RECENT_KEY = 'folo.palette.recent', RECENT_MAX = 5;

export function recentIds(): string[] {
  try { const v = JSON.parse(readStorage(RECENT_KEY) ?? '[]'); return Array.isArray(v) ? v.filter((x): x is string => typeof x === 'string').slice(0, RECENT_MAX) : []; }
  catch { return []; }
}

export const rememberRecent = (id: string) => writeStorage(RECENT_KEY, JSON.stringify([id, ...recentIds().filter((x) => x !== id)].slice(0, RECENT_MAX)));
