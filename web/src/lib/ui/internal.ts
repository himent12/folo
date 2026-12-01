// Internal helpers shared by `src/lib/ui/` components (not part of the public UI surface).
import CircleAlert from '$icons/circle-alert';
import CircleCheck from '$icons/circle-check';
import Info from '$icons/info';
import { getContext, setContext } from 'fw';
import type { Notifier } from './feedback';

/** Icons for notice/toast tones shared by Toaster and DialogStatus. */
export const TONE_ICONS = { success: CircleCheck, error: CircleAlert, info: Info } as const;

export interface FieldContext { readonly describedby: string | undefined; readonly invalid: boolean; }
const FIELD_KEY = Symbol('field');
export const setField = (ctx: FieldContext) => setContext(FIELD_KEY, ctx);
/** Nearest enclosing Field context (live getters), if any. */
export const getField = (): FieldContext | undefined => getContext<FieldContext | undefined>(FIELD_KEY);

/** Joins unique non-empty space-separated element ids, or returns `undefined` when empty. */
export function describedBy(...ids: (string | null | undefined | false)[]): string | undefined {
  const out = [...new Set(ids.flatMap((s) => (s ? s.split(/\s+/) : [])).filter(Boolean))];
  return out.length ? out.join(' ') : undefined;
}

/** Subscribes `fn` to `target` and returns a disposer removing the exact listener with matching capture flag. */
export function on<E extends Event = Event>(
  target: EventTarget,
  type: string,
  fn: (e: E) => void,
  opts?: boolean | AddEventListenerOptions,
): () => void {
  const listener = fn as EventListener;
  target.addEventListener(type, listener, opts);
  const cap = typeof opts === 'boolean' ? opts : opts?.capture;
  return () => target.removeEventListener(type, listener, cap);
}

/** True when a top-most open modal `<dialog>` sits above `el` (does not contain it). */
export function isOccludedByDialog(el: Node | null | undefined): boolean {
  const dialogs = document.querySelectorAll('dialog[open]');
  const top = dialogs[dialogs.length - 1];
  return !!top && (!el || !top.contains(el));
}

/** Observes `node` resize notifications via a coalesced animation frame to avoid ResizeObserver loop errors. */
export function rafResize(node: HTMLElement, onUpdate: () => void) {
  let raf = 0, destroyed = false;
  const schedule = () => {
    if (raf || destroyed) return;
    if (typeof requestAnimationFrame === 'undefined') return onUpdate();
    raf = requestAnimationFrame(() => { raf = 0; if (!destroyed && node.isConnected) onUpdate(); });
  };
  onUpdate();
  const ro = typeof ResizeObserver === 'undefined' ? null : new ResizeObserver(schedule);
  ro?.observe(node);
  return {
    update: onUpdate,
    destroy() {
      destroyed = true;
      if (raf && typeof cancelAnimationFrame !== 'undefined') cancelAnimationFrame(raf);
      raf = 0;
      ro?.disconnect();
    },
  };
}

/** Copies `text` to the clipboard and reports the outcome through `notify`. */
export async function copyWithFeedback(notify: Notifier, text: string, okTitle: string, errTitle: string, detail?: string): Promise<void> {
  try { await navigator.clipboard.writeText(text); notify.success(okTitle, detail); }
  catch (e) { notify.error(e, errTitle); }
}

/** Index of the roving-tabindex target: matching enabled item, else first enabled item, else -1. */
export function rovingTarget<T extends string>(items: readonly { value: T; disabled?: boolean }[], value: T, disabled = false): number {
  if (disabled) return -1;
  const cur = items.findIndex((o) => o.value === value && !o.disabled);
  return cur >= 0 ? cur : items.findIndex((o) => !o.disabled);
}

/** Handles arrow / Home / End navigation for roving-tabindex radio groups and tab lists. */
export function rovingKey<T extends string>(
  e: KeyboardEvent,
  root: HTMLElement,
  selector: string,
  items: readonly { value: T; disabled?: boolean }[],
  value: T,
  select: (v: T) => void,
  vertical = false,
): void {
  const n = items.length;
  if (!n) return;
  const buttons = [...root.querySelectorAll<HTMLButtonElement>(selector)];
  const focused = buttons.indexOf(document.activeElement as HTMLButtonElement);
  const i = focused >= 0 ? focused : items.findIndex((o) => o.value === value);
  const step = (from: number, d: number) => {
    for (let k = 1; k <= n; k++) { const j = (((from + d * k) % n) + n) % n; if (!items[j]?.disabled) return j; }
    return from;
  };
  const k = e.key;
  const j = k === 'ArrowRight' || (vertical && k === 'ArrowDown') ? step(i, 1)
    : k === 'ArrowLeft' || (vertical && k === 'ArrowUp') ? step(i < 0 ? n : i, -1)
    : k === 'Home' ? step(-1, 1)
    : k === 'End' ? step(n, -1)
    : -2;
  if (j === -2) return;
  e.preventDefault();
  const next = items[j];
  if (!next || next.disabled) return;
  select(next.value);
  buttons[j]?.focus();
}

/** Safe `localStorage.getItem` (returns null on opaque origins or private mode). */
export const readStorage = (key: string): string | null => { try { return localStorage.getItem(key); } catch { return null; } };
/** Safe `localStorage.setItem` (no-ops when storage is unavailable). */
export const writeStorage = (key: string, value: string): void => { try { localStorage.setItem(key, value); } catch { /* unavailable */ } };
