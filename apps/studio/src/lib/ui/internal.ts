// Internal helpers shared by `src/lib/ui/` components (not part of the public UI surface).
import CircleAlert from '$icons/circle-alert';
import CircleCheck from '$icons/circle-check';
import Info from '$icons/info';
import { getContext, MediaQuery, setContext } from 'fw';
import { media } from '$lib/design/tokens';
import type { Notifier } from './feedback';

export const TONE_ICONS = { success: CircleCheck, error: CircleAlert, info: Info } as const;
/** Reactive media query matching the Studio phone breakpoint (`media.phone`). */
export const usePhone = () => new MediaQuery(media.phone, false);

export interface FieldContext { readonly describedby: string | undefined; readonly invalid: boolean; }
const FIELD_KEY = Symbol('field');
export const setField = (ctx: FieldContext) => setContext(FIELD_KEY, ctx);
export const getField = (): FieldContext | undefined => getContext<FieldContext | undefined>(FIELD_KEY);

export function describedBy(...ids: (string | null | undefined | false)[]): string | undefined {
  const out = [...new Set(ids.flatMap((s) => (s ? s.split(/\s+/) : [])).filter(Boolean))];
  return out.length ? out.join(' ') : undefined;
}

export function on<E extends Event = Event>(target: EventTarget, type: string, fn: (e: E) => void, opts?: boolean | AddEventListenerOptions): () => void {
  const listener = fn as EventListener, cap = typeof opts === 'boolean' ? opts : opts?.capture;
  target.addEventListener(type, listener, opts);
  return () => target.removeEventListener(type, listener, cap);
}

export const offAll = (fns: readonly (() => void)[]) => () => fns.forEach((f) => f());

export function isOccludedByDialog(el: Node | null | undefined): boolean {
  const dialogs = document.querySelectorAll('dialog[open]'), top = dialogs[dialogs.length - 1];
  return !!top && (!el || !top.contains(el));
}

export function hasOpenPopover(excludeTooltip = false): boolean {
  if (document.querySelector('.info-pop.open')) return true;
  try { return !!document.querySelector(excludeTooltip ? '[popover]:not([role="tooltip"]):popover-open' : '[popover]:popover-open'); }
  catch { return false; }
}

/** Observes resize events on one or more elements and returns a disconnect cleanup callback. */
export function observeResize(els: HTMLElement | readonly HTMLElement[], cb: () => void): () => void {
  if (typeof ResizeObserver === 'undefined') return () => {};
  const ro = new ResizeObserver(cb);
  for (const el of Array.isArray(els) ? els : [els]) ro.observe(el);
  return () => ro.disconnect();
}

export function rafResize(node: HTMLElement, onUpdate: () => void) {
  let raf = 0, destroyed = false;
  const schedule = () => {
    if (raf || destroyed) return;
    if (typeof requestAnimationFrame === 'undefined') return onUpdate();
    raf = requestAnimationFrame(() => { raf = 0; if (!destroyed && node.isConnected) onUpdate(); });
  };
  onUpdate();
  const off = observeResize(node, schedule);
  return {
    update: onUpdate,
    destroy() {
      destroyed = true;
      if (raf && typeof cancelAnimationFrame !== 'undefined') cancelAnimationFrame(raf);
      raf = 0; off();
    },
  };
}

export async function copyWithFeedback(notify: Notifier, text: string, okTitle: string, errTitle: string, detail?: string): Promise<void> {
  try { await navigator.clipboard.writeText(text); notify.success(okTitle, detail); }
  catch (e) { notify.error(e, errTitle); }
}

export function rovingTarget<T extends string>(items: readonly { value: T; disabled?: boolean }[], value: T, disabled = false): number {
  if (disabled) return -1;
  const cur = items.findIndex((o) => o.value === value && !o.disabled);
  return cur >= 0 ? cur : items.findIndex((o) => !o.disabled);
}

export function rovingKey<T extends string>(
  e: KeyboardEvent, root: HTMLElement, selector: string,
  items: readonly { value: T; disabled?: boolean }[], value: T, select: (v: T) => void, vertical = false,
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
    : k === 'Home' ? step(-1, 1) : k === 'End' ? step(n, -1) : -2;
  if (j === -2) return;
  e.preventDefault();
  const next = items[j];
  if (!next || next.disabled) return;
  select(next.value);
  buttons[j]?.focus();
}

export const readStorage = (key: string): string | null => { try { return localStorage.getItem(key); } catch { return null; } };
export const writeStorage = (key: string, value: string): void => { try { localStorage.setItem(key, value); } catch { /* unavailable */ } };

export function balancedColumns(n: number, max: number): number {
  for (let c = Math.max(1, Math.min(n, Math.floor(max))); c > 1; c--) if (n % c !== 1) return c;
  return 1;
}
export const fitColumns = (width: number, min: number, gap: number): number => Math.max(1, Math.floor((width + gap) / (min + gap)));
export interface BalancedOptions { n: number; min: number; gap?: number; max?: number; }
export function balanced(node: HTMLElement, opts: BalancedOptions) {
  let o = opts;
  const apply = () => node.style.setProperty('--cols', String(balancedColumns(o.n, Math.min(fitColumns(node.clientWidth, o.min, o.gap ?? 16), o.max ?? Infinity))));
  const off = observeResize(node, apply);
  apply();
  return { update(next: BalancedOptions) { o = next; apply(); }, destroy: off };
}
