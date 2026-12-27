// Shared UI/router/list plumbing for Studio routes: live-region announcer, Escape guard, timed flags, ?new=1, clocks, hub-reset, and URL list sync.
import { computed, effect, MediaQuery, onCleanup, signal, untrack, type ReadSignal, type Signal } from 'fw';
import { ApiError, hub } from '$lib/api/index';
import { Resource } from '$lib/api/resource';
import { media } from '$lib/design/tokens';
import { router } from '$lib/router';
import { gChord } from '$lib/shell/shortcuts';
import type { MenuItem } from '$lib/ui/Menu';
import { toast } from '$lib/ui/toast';

/** Reactive phone-breakpoint media query (`media.phone`, defaulting false). */
export const usePhone = () => new MediaQuery(media.phone, false);
/** Reactive system-info resource from the active hub API. */
export const useSystem = () => new Resource((s) => hub.api.system(s));
/** Computed string route parameter (default `id`). */
export const useRouteParam = (key = 'id') => computed(() => router.route.params[key] ?? '');

/** Shallow equality check for flat records (e.g. filter count maps). */
export function shallowEqual<T extends Record<string, unknown>>(a: T, b: T): boolean {
  const ka = Object.keys(a), kb = Object.keys(b);
  return ka.length === kb.length && ka.every((k) => Object.hasOwn(b, k) && Object.is(a[k], b[k]));
}

/** Standard Export CSV / Export JSON menu item pair. */
export const exportMenuItems = (icon: MenuItem['icon'], onExport: (format: 'csv' | 'json') => void): MenuItem[] => [
  { label: 'Export CSV', icon, onclick: () => onExport('csv') },
  { label: 'Export JSON', icon, onclick: () => onExport('json') },
];

/** Runs `onVisible` whenever the document returns to visible while connected (and optionally on window focus). */
export function useVisibilityRefresh(onVisible: () => void, opts?: { focus?: boolean }): void {
  effect(() => {
    const run = () => { if (document.visibilityState === 'visible' && hub.mode !== 'connecting') onVisible(); };
    document.addEventListener('visibilitychange', run);
    if (opts?.focus) window.addEventListener('focus', run);
    return () => { document.removeEventListener('visibilitychange', run); if (opts?.focus) window.removeEventListener('focus', run); };
  });
}

/** Copies `text` to the clipboard and shows a success or error toast. */
export async function copyWithToast(text: string, okTitle: string, failTitle = 'Could not copy', detail?: string): Promise<boolean> {
  try {
    await navigator.clipboard.writeText(text);
    if (detail !== undefined) toast.success(okTitle, detail);
    else toast.success(okTitle);
    return true;
  } catch (err) {
    toast.error(err, failTitle);
    return false;
  }
}

/** Returns `v` when it is a finite number, else `null`. */
export const finite = (v: number | null | undefined): number | null => (typeof v === 'number' && Number.isFinite(v) ? v : null);

/** Escapes Markdown table cell / heading characters and collapses newlines. */
export const escMd = (s: string): string => s.replace(/[\r\n]+/g, ' ').replace(/[\\|`*_~[\]<>&]/g, '\\$&');

/** Strips line breaks from a URL `q` search param. */
export const cleanQuery = (q: URLSearchParams): string => (q.get('q') ?? '').replace(/[\r\n]+/g, '');

/** Reads an enum query param against `valid`, falling back to `fallback`. */
export const readEnum = <T extends string>(raw: string | null, valid: readonly T[], fallback: T): T =>
  raw && valid.includes(raw as T) ? (raw as T) : fallback;

/** Copies query params from `preserve`, omitting keys in `own`. */
export function copyParams(preserve: URLSearchParams | undefined, own: readonly string[]): URLSearchParams {
  const q = new URLSearchParams();
  if (preserve) for (const [k, v] of preserve.entries()) if (!own.includes(k)) q.append(k, v);
  return q;
}

/** Formats a standard 0-match filter summary for list routes. */
export function emptySummaryText(kind: string | null, term: string, noun: string, noneSuffix: string, fallback: string): string {
  return kind && term ? `No ${kind} ${noun} match "${term}".`
    : kind ? `No ${kind} ${noun} ${noneSuffix}`
    : term ? `No ${noun} match "${term}".`
    : fallback;
}

/** Stable sort placing null keys last in either direction, tie-breaking by `tie(a, b)`. */
export function sortByKey<T>(items: readonly T[], keyOf: (item: T) => number | string | null, dir: 'asc' | 'desc', tie: (a: T, b: T) => number): T[] {
  const sign = dir === 'asc' ? 1 : -1;
  return items.map((item, i) => ({ item, i, k: keyOf(item) })).sort((a, b) => {
    if (a.k === null || b.k === null) return a.k === b.k ? tie(a.item, b.item) || a.i - b.i : a.k === null ? 1 : -1;
    return (typeof a.k === 'number' && typeof b.k === 'number' ? a.k - b.k : String(a.k).localeCompare(String(b.k))) * sign || tie(a.item, b.item) || a.i - b.i;
  }).map((x) => x.item);
}

/** Formats an ISO timestamp in local 24h time for tooltips, or undefined if invalid. */
export function exactTime(iso: string | null | undefined): string | undefined {
  if (!iso) return undefined;
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? undefined : d.toLocaleString('en-US', { year: 'numeric', month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: false });
}

/** Reactive epoch-ms clock ticking every `every` ms while mounted. */
export function tickingNow(every = 30_000) {
  const now = signal(Date.now());
  effect(() => { const t = setInterval(() => now.set(Date.now()), every); return () => clearInterval(t); });
  return now;
}

/** Live check for `hub.mode === 'connecting'` (avoids TypeScript narrowing across `await`). */
export const isHubConnecting = () => hub.mode === 'connecting';

/** Calls `onReset` whenever `hub.epoch` or `hub.mode === 'connecting'` changes after initial mount. */
export function watchHubReset(onReset: (epoch: number, connecting: boolean) => void) {
  let prevEpoch = untrack(() => hub.epoch), prevConnecting = untrack(() => hub.mode === 'connecting');
  effect(() => {
    const ep = hub.epoch, connecting = hub.mode === 'connecting';
    if (ep === prevEpoch && connecting === prevConnecting) return;
    prevEpoch = ep; prevConnecting = connecting;
    onReset(ep, connecting);
  });
}

/** Input handler wiring an `<input>`/`<textarea>` value into a string signal. */
export const onInput = (s: Signal<string>) => (e: Event) => s.set((e.currentTarget as HTMLInputElement).value);

/** True when an open popover, modal, menu, tooltip, or G-chord should own Escape. */
export function isEscapeBlocked(): boolean {
  let popoverOpen = false;
  try { popoverOpen = !!document.querySelector('[popover]:popover-open'); } catch { /* happy-dom */ }
  return gChord.peek() || popoverOpen || !!document.querySelector('dialog[open], [aria-expanded="true"][aria-haspopup], [role="menu"], #folo-tooltip[data-show], .info-pop.open');
}

/** Polite live-region announcement helper that re-triggers repeated messages cleanly. */
export function useAnnounce() {
  const liveNote = signal('');
  let alive = true, seq = 0;
  onCleanup(() => { alive = false; seq++; });
  function announce(message: string) {
    const mySeq = ++seq;
    if (liveNote.peek() === message) {
      liveNote.set('');
      queueMicrotask(() => alive && mySeq === seq && liveNote.set(message));
    } else liveNote.set(message);
  }
  return { liveNote, announce, isAlive: () => alive };
}

/** Auto-resetting boolean flag (e.g. "Copied") with automatic unmount cleanup. */
export function useTimedFlag(ms = 1600) {
  const flag = signal(false);
  let timer: ReturnType<typeof setTimeout> | undefined, alive = true;
  onCleanup(() => { alive = false; clearTimeout(timer); timer = undefined; });
  const trigger = () => {
    if (!alive) return;
    flag.set(true);
    clearTimeout(timer);
    timer = setTimeout(() => { timer = undefined; if (alive) flag.set(false); }, ms);
  };
  return { flag, trigger, isAlive: () => alive };
}

/** Focuses a bound input element on the next microtask if still connected and enabled. */
export function focusInput(el: Signal<HTMLInputElement | undefined>, isAlive: () => boolean = () => true): void {
  queueMicrotask(() => { const input = isAlive() ? el.peek() : undefined; if (input?.isConnected && !input.disabled) input.focus(); });
}

/** True when `err` is a 501 `not_implemented` API error from a server lacking an optional feature. */
export const isNotImplemented = (err: unknown): boolean =>
  err instanceof ApiError && err.status === 501 && err.code === 'not_implemented';

/** Syncs a route's `?add=<kind>` query parameter with a creation dialog's open state and active mode/kind. */
export function useAddParamDialog<T extends string>(opts: {
  routeName: string;
  parse: (raw: string | null) => T | null;
  fallback: T;
  clear: () => void;
  canClose?: () => boolean;
}) {
  const param = computed(() => (router.route.name === opts.routeName ? router.route.query.get('add') : null));
  const first = untrack(() => opts.parse(param.get()));
  const open = signal(first !== null), kind = signal<T>(first ?? opts.fallback);
  let openedFromUrl = first !== null;
  function show(next: T = opts.fallback, fromUrl = false) { openedFromUrl = fromUrl; kind.set(next); open.set(true); }
  effect(() => {
    const p = opts.parse(param.get());
    if (p !== null) untrack(() => show(p, true));
    else if (openedFromUrl && untrack(() => open.get()) && untrack(() => opts.canClose?.() ?? true)) {
      openedFromUrl = false;
      untrack(() => open.set(false));
    }
  });
  effect(() => {
    if (open.get()) return;
    openedFromUrl = false;
    const r = untrack(() => router.route), loc = untrack(() => router.location);
    if (r.name === opts.routeName && loc.name === opts.routeName && r.query.has('add')) untrack(opts.clear);
  });
  return { open, kind, show };
}

/** Consumes `?new=1` to open a creation dialog and closes it if the server lacks the feature or reconnects. */
export function useNewQuery(routeName: string, path: string, unsupported: ReadSignal<boolean>, creating: Signal<boolean>): void {
  effect(() => {
    if (router.route.name !== routeName || router.route.query.get('new') !== '1' || (hub.mode === 'connecting' && hub.connectError === null)) return;
    untrack(() => {
      if (!unsupported.peek() && hub.mode !== 'connecting') creating.set(true);
      const q = new URLSearchParams(router.route.query);
      q.delete('new');
      router.go(`${path}${q.toString() ? `?${q.toString()}` : ''}`, { replace: true });
    });
  });
  effect(() => { if ((unsupported.get() || hub.mode === 'connecting') && creating.peek()) creating.set(false); });
}

/** Remembers a list's query string when entering a child detail screen so Back/Escape restores it once. */
export function createReturnMemory() {
  let leftFor: { entry: number; query: string } | null = null;
  return {
    leave: (entry: number, query: string): void => { leftFor = query ? { entry, query } : null; },
    restore: (entry: number, query: URLSearchParams): string | null => {
      const l = leftFor;
      leftFor = null;
      return l && l.query && !query.toString() && entry === l.entry + 1 ? l.query : null;
    },
  };
}

/** Bidirectional URL query <-> list state sync with return-memory restoration. */
export function useListUrlSync<
  S,
  R extends { readState: () => S; peekState: () => S; applyState: (s: S) => void },
>(opts: {
  routeName: string; path: string; childRoute?: string;
  read: (q: URLSearchParams) => S; write: (s: S, preserve?: URLSearchParams) => string;
  leave?: (entry: number, q: string) => void; restore?: (entry: number, q: URLSearchParams) => string | null;
  init: (start: S) => R;
}): R {
  const back = opts.restore ? untrack(() => opts.restore!(router.entry, router.route.query)) : null;
  if (back !== null) router.go(`${opts.path}?${back}`, { replace: true });
  const startQuery = back !== null ? new URLSearchParams(back) : untrack(() => router.route.query);
  const res = opts.init(opts.read(startQuery));
  const { readState, peekState, applyState } = res;
  const norm = (q: URLSearchParams) => opts.write(opts.read(q));
  let written = norm(startQuery);
  if (opts.leave && opts.childRoute) onCleanup(() => router.location.name === opts.childRoute && opts.leave!(router.entry, written));
  effect(() => {
    const next = opts.write(readState());
    if (next === written || untrack(() => router.route.name) !== opts.routeName || untrack(() => router.location.name) !== opts.routeName) return;
    written = next;
    const full = opts.write(peekState(), untrack(() => router.route.query));
    router.go(`${opts.path}${full ? `?${full}` : ''}`, { replace: true });
  });
  effect(() => {
    if (router.route.name !== opts.routeName || router.location.name !== opts.routeName) return;
    const urlState = norm(router.location.query);
    if (urlState === written && urlState === opts.write(peekState())) return;
    written = urlState;
    applyState(opts.read(router.location.query));
  });
  return res;
}

/** Signal-map wrapper over `useListUrlSync` for flat URL-synced list states. */
export function useSyncedList<S extends Record<string, unknown>>(opts: {
  routeName: string; path: string; childRoute?: string;
  read: (q: URLSearchParams) => S; write: (s: S, preserve?: URLSearchParams) => string;
  leave?: (entry: number, q: string) => void; restore?: (entry: number, q: URLSearchParams) => string | null;
}): { [K in keyof S]: Signal<S[K]> } {
  return useListUrlSync({
    ...opts,
    init: (start) => {
      const keys = Object.keys(start) as (keyof S)[];
      const sigs = Object.fromEntries(keys.map((k) => [k, signal(start[k])])) as unknown as { [K in keyof S]: Signal<S[K]> };
      return {
        ...sigs,
        readState: () => Object.fromEntries(keys.map((k) => [k, sigs[k].get()])) as S,
        peekState: () => Object.fromEntries(keys.map((k) => [k, sigs[k].peek()])) as S,
        applyState: (st: S) => { for (const k of keys) sigs[k].set(st[k]); },
      };
    },
  });
}

/** Tracks whether filters have ever been engaged and builds a polite screen-reader count summary. */
export function useFilterStatus(opts: {
  isFiltered: () => boolean; total: () => number | undefined; shown: () => number;
  one: string; many: string; skip?: () => boolean; requireNonEmpty?: boolean;
  formatAll?: (all: number) => string;
}) {
  const hasFiltered = signal(false);
  effect(() => { if (opts.isFiltered() && !hasFiltered.peek()) hasFiltered.set(true); });
  return computed(() => {
    const all = opts.total();
    if (all === undefined || (opts.requireNonEmpty && !all) || !hasFiltered.get() || opts.skip?.()) return '';
    const n = opts.shown(), totalText = opts.formatAll ? opts.formatAll(all) : `${all} ${all === 1 ? opts.one : opts.many}`;
    return n < all ? `Showing ${n} of ${totalText}.` : `Showing all ${totalText}.`;
  });
}
