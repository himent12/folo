// Shared UI/router/list plumbing for Studio routes: live-region announcer, Escape guard, timed flags, ?new=1, clocks, hub-reset, and URL list sync.
import { computed, effect, onCleanup, signal, untrack, type ReadSignal, type Signal } from 'fw';
import { ApiError, hub } from '$lib/api/index';
import { hasFeature } from '$lib/api/queue';
import { Resource } from '$lib/api/resource';
import type { CloudConnection, CloudProvider, LabelJob, SystemInfo } from '$lib/api/types';
import { providerName } from '$lib/cloud';
import { LABEL_FEATURE } from '$lib/label';
import { probeWasm, servedBy, wasmFromFeatures, wasmFromSystem } from '$lib/inference/browser';
import { router } from '$lib/router';
import { gChord } from '$lib/shell/shortcuts';
import { DialogStatus } from '$lib/ui/feedback';
import { hasOpenPopover, usePhone } from '$lib/ui/internal';
import type { MenuItem } from '$lib/ui/Menu';
import { toast } from '$lib/ui/toast';

/** Shared `usePhone` media-query helper re-exported for routes. */
export { usePhone };
/** Fetches `/api/system` in a hub-aware `Resource`. */
export const useSystem = () => new Resource((s) => hub.api.system(s));
/** Reactive getter for a named route param (defaults to `'id'`). */
export const useRouteParam = (key = 'id') => computed(() => router.route.params[key] ?? '');

/** Probes in-browser WASM runtime availability from server features or static HEAD probe. */
export function useWasmProbe(system: Resource<SystemInfo>, opts?: { listenOnline?: boolean; needRealWasm?: () => boolean }) {
  const probed = signal<boolean | null>(null);
  const servedHere = computed(() => hub.api.mock || servedBy(hub.serverUrl));
  const fromServer = computed(() => wasmFromSystem(system.data, servedHere.get()) ?? (hub.api.mock ? null : wasmFromFeatures(hub.features, servedHere.get())));
  effect(() => {
    if (hub.mode === 'connecting') return;
    if (hub.api.mock ? !opts?.needRealWasm?.() : fromServer.get() !== null || (servedHere.get() && system.loading)) return;
    let live = true;
    const ask = () => void probeWasm().then((v) => live && probed.set(v));
    ask();
    if (opts?.listenOnline) window.addEventListener('online', ask);
    return () => { live = false; if (opts?.listenOnline) window.removeEventListener('online', ask); };
  });
  return { probed, fromServer };
}

/** Shallow own-property `Object.is` equality check for plain records. */
export function shallowEqual<T extends Record<string, unknown>>(a: T, b: T): boolean {
  const ka = Object.keys(a), kb = Object.keys(b);
  return ka.length === kb.length && ka.every((k) => Object.hasOwn(b, k) && Object.is(a[k], b[k]));
}

/** Standard Export CSV / Export JSON menu items for table toolbars. */
export const exportMenuItems = (icon: MenuItem['icon'], onExport: (format: 'csv' | 'json') => void): MenuItem[] => [
  { label: 'Export CSV', icon, onclick: () => onExport('csv') },
  { label: 'Export JSON', icon, onclick: () => onExport('json') },
];

/** Runs `onVisible` whenever the tab becomes visible (and optionally focused) while connected. */
export function useVisibilityRefresh(onVisible: () => void, opts?: { focus?: boolean }): void {
  effect(() => {
    const run = () => { if (document.visibilityState === 'visible' && hub.mode !== 'connecting') onVisible(); };
    document.addEventListener('visibilitychange', run);
    if (opts?.focus) window.addEventListener('focus', run);
    return () => { document.removeEventListener('visibilitychange', run); if (opts?.focus) window.removeEventListener('focus', run); };
  });
}

/** Copies `text` to the clipboard and shows a success or error toast while mounted. */
export async function copyWithToast(text: string, okTitle: string, failTitle = 'Could not copy', detail?: string, opts?: { key?: string; failDetail?: string; isAlive?: () => boolean }): Promise<boolean> {
  const toastOpts = opts?.key ? { key: opts.key } : undefined;
  try {
    await navigator.clipboard.writeText(text);
    if (opts?.isAlive && !opts.isAlive()) return true;
    if (toastOpts) toast.success(okTitle, detail, undefined, toastOpts);
    else if (detail !== undefined) toast.success(okTitle, detail);
    else toast.success(okTitle);
    return true;
  } catch (err) {
    if (!opts?.isAlive || opts.isAlive()) {
      const cause = opts?.failDetail ? new Error(opts.failDetail) : err;
      if (toastOpts) toast.error(cause, failTitle, toastOpts);
      else toast.error(cause, failTitle);
    }
    return false;
  }
}

/** Returns `v` if it is a finite number, otherwise `null`. */
export const finite = (v: number | null | undefined): number | null => (typeof v === 'number' && Number.isFinite(v) ? v : null);
/** Escapes Markdown control characters and flattens newlines for inline report cells. */
export const escMd = (s: string): string => s.replace(/[\r\n]+/g, ' ').replace(/[\\|`*_~[\]<>&]/g, '\\$&');
/** Reads the `?q=` search param with newlines stripped. */
export const cleanQuery = (q: URLSearchParams): string => (q.get('q') ?? '').replace(/[\r\n]+/g, '');
/** Parses `raw` against a closed set of string literals, falling back when absent or invalid. */
export const readEnum = <T extends string>(raw: string | null, valid: readonly T[], fallback: T): T =>
  raw && valid.includes(raw as T) ? (raw as T) : fallback;

/** Copies query parameters from `preserve` except keys owned by the caller. */
export function copyParams(preserve: URLSearchParams | undefined, own: readonly string[]): URLSearchParams {
  const q = new URLSearchParams();
  if (preserve) for (const [k, v] of preserve.entries()) if (!own.includes(k)) q.append(k, v);
  return q;
}

/** Formats an empty filtered-list summary sentence for a filter kind and/or search term. */
export const emptySummaryText = (kind: string | null, term: string, noun: string, noneSuffix: string, fallback: string): string =>
  kind && term ? `No ${kind} ${noun} match "${term}".` : kind ? `No ${kind} ${noun} ${noneSuffix}` : term ? `No ${noun} match "${term}".` : fallback;

/** Stable directional sort that places null keys last and breaks ties with `tie`. */
export function sortByKey<T>(items: readonly T[], keyOf: (item: T) => number | string | null, dir: 'asc' | 'desc', tie: (a: T, b: T) => number): T[] {
  const sign = dir === 'asc' ? 1 : -1;
  return items.map((item, i) => ({ item, i, k: keyOf(item) })).sort((a, b) => {
    if (a.k === null || b.k === null) return a.k === b.k ? tie(a.item, b.item) || a.i - b.i : a.k === null ? 1 : -1;
    return (typeof a.k === 'number' && typeof b.k === 'number' ? a.k - b.k : String(a.k).localeCompare(String(b.k))) * sign || tie(a.item, b.item) || a.i - b.i;
  }).map((x) => x.item);
}

/** Reactive wall-clock timestamp (`Date.now()`) ticking every `every` ms for relative times. */
export function tickingNow(every = 30_000) {
  const now = signal(Date.now());
  effect(() => { const t = setInterval(() => now.set(Date.now()), every); return () => clearInterval(t); });
  return now;
}

/** Returns true while the API hub is still performing its initial connection handshake. */
export const isHubConnecting = () => hub.mode === 'connecting';

/** Invokes `onReset` whenever the hub epoch advances or its connecting state changes. */
export function watchHubReset(onReset: (epoch: number, connecting: boolean) => void) {
  let prevEpoch = untrack(() => hub.epoch), prevConnecting = untrack(() => hub.mode === 'connecting');
  effect(() => {
    const ep = hub.epoch, connecting = hub.mode === 'connecting';
    if (ep === prevEpoch && connecting === prevConnecting) return;
    prevEpoch = ep; prevConnecting = connecting;
    onReset(ep, connecting);
  });
}

/** Creates an `oninput` handler that writes an input element's current string value into `s`. */
export const onInput = (s: Signal<string>) => (e: Event) => s.set((e.currentTarget as HTMLInputElement).value);

/** Returns true when an open dialog, menu, popover, tooltip, or `g`-chord owns the Escape key. */
export const isEscapeBlocked = (): boolean =>
  gChord.peek() || hasOpenPopover() || !!document.querySelector('dialog[open], [aria-expanded="true"][aria-haspopup], [role="menu"], #folo-tooltip[data-show]');

/** Polite live-region announcer that re-triggers identical messages via microtask and supports cancellation via `clear()`. */
export function useAnnounce() {
  const liveNote = signal('');
  let alive = true, seq = 0;
  onCleanup(() => { alive = false; seq++; });
  const clear = () => { seq++; liveNote.set(''); };
  function announce(message: string) {
    const mySeq = ++seq;
    if (liveNote.peek() === message) { liveNote.set(''); queueMicrotask(() => alive && mySeq === seq && liveNote.set(message)); }
    else liveNote.set(message);
  }
  return { liveNote, announce, clear, isAlive: () => alive };
}

/** Boolean signal that turns `true` for `ms` milliseconds on `trigger()` and auto-clears on cleanup. */
export function useTimedFlag(ms = 1600) {
  const flag = signal(false);
  let timer: ReturnType<typeof setTimeout> | undefined, alive = true;
  onCleanup(() => { alive = false; clearTimeout(timer); timer = undefined; });
  const trigger = () => {
    if (!alive) return;
    flag.set(true); clearTimeout(timer);
    timer = setTimeout(() => { timer = undefined; if (alive) flag.set(false); }, ms);
  };
  return { flag, trigger, isAlive: () => alive };
}

/** Focuses a connected, enabled `<input>` ref on the next microtask while `isAlive()` holds. */
export function focusInput(el: Signal<HTMLInputElement | undefined>, isAlive: () => boolean = () => true): void {
  queueMicrotask(() => { const input = isAlive() ? el.peek() : undefined; if (input?.isConnected && !input.disabled) input.focus(); });
}

/** True when `err` is an HTTP 501 `not_implemented` API error. */
export const isNotImplemented = (err: unknown): boolean => err instanceof ApiError && err.status === 501 && err.code === 'not_implemented';
/** True when hub features or server system/error indicate image labeling is unavailable. */
export const labelUnavailable = (system: SystemInfo | undefined, error?: unknown): boolean =>
  hub.lacks(LABEL_FEATURE) || isNotImplemented(error) || (!!system && !hasFeature(system, LABEL_FEATURE));
/** Feature- and 501-guarded labeling jobs resource with automatic hub-epoch reset. */
export function useLabelJobs(system: Resource<SystemInfo>, opts?: { poll?: number }) {
  const saw501 = signal(false);
  effect(() => { void hub.epoch; void hub.back; saw501.set(false); });
  const noLabel = computed(() => labelUnavailable(system.data) || saw501.get());
  const jobs = new Resource<LabelJob[] | undefined>(
    (s) => (noLabel.get() ? Promise.resolve(undefined) : hub.api.labelJobs(s).catch((e) => { if (isNotImplemented(e)) saw501.set(true); throw e; })),
    opts,
  );
  const unsupported = computed(() => noLabel.get() || labelUnavailable(system.data, jobs.error));
  return { noLabel, jobs, unsupported };
}
/** True when `err` indicates an endpoint or feature is unavailable (404 or 501 `not_implemented`). */
export const isFeatureUnsupported = (err: unknown): boolean => err instanceof ApiError && (err.status === 404 || (err.status === 501 && err.code === 'not_implemented'));
/** Activates a focusable list row on unmodified Enter or Space keydown. */
export function onRowSelectKey(e: KeyboardEvent, select: () => void): void {
  if (!e.defaultPrevented && !e.altKey && !e.ctrlKey && !e.metaKey && !e.shiftKey && e.target === e.currentTarget && (e.key === 'Enter' || e.key === ' ')) { e.preventDefault(); select(); }
}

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

/** Bidirectional URL query <-> flat signal-map sync with return-memory restoration. */
export function useSyncedList<S extends object>(opts: {
  routeName: string; path: string; childRoute?: string;
  read: (q: URLSearchParams) => S; write: (s: S, preserve?: URLSearchParams) => string;
  leave?: (entry: number, q: string) => void; restore?: (entry: number, q: URLSearchParams) => string | null;
}): { [K in keyof S]: Signal<S[K]> } {
  const back = opts.restore ? untrack(() => opts.restore!(router.entry, router.route.query)) : null;
  if (back !== null) router.go(`${opts.path}?${back}`, { replace: true });
  const startQuery = back !== null ? new URLSearchParams(back) : untrack(() => router.route.query);
  const start = opts.read(startQuery), keys = Object.keys(start) as (keyof S)[];
  const sigs = Object.fromEntries(keys.map((k) => [k, signal(start[k])])) as unknown as { [K in keyof S]: Signal<S[K]> };
  const readState = () => Object.fromEntries(keys.map((k) => [k, sigs[k].get()])) as S;
  const peekState = () => Object.fromEntries(keys.map((k) => [k, sigs[k].peek()])) as S;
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
    const st = opts.read(router.location.query);
    for (const k of keys) sigs[k].set(st[k]);
  });
  return sigs;
}

/** Tracks whether filters have ever been engaged and builds a polite screen-reader count summary. */
export function useFilterStatus(opts: {
  isFiltered: () => boolean; total: () => number | undefined; shown: () => number;
  one: string; many: string; skip?: () => boolean; requireNonEmpty?: boolean;
  formatAll?: (all: number) => string; clearSeq?: () => number; clearPrefix?: string;
}) {
  const hasFiltered = signal(false);
  let lastClear = untrack(() => opts.clearSeq?.() ?? 0);
  const cleared = signal(false);
  effect(() => {
    const c = opts.clearSeq?.() ?? 0, didClear = c !== lastClear;
    lastClear = c;
    if (opts.isFiltered() || didClear) hasFiltered.set(true);
    cleared.set(didClear);
  });
  return computed(() => {
    const all = opts.total();
    if (all === undefined || (opts.requireNonEmpty && !all) || !hasFiltered.get() || opts.skip?.()) return '';
    const n = opts.shown(), totalText = opts.formatAll ? opts.formatAll(all) : `${all} ${all === 1 ? opts.one : opts.many}`;
    const summary = n < all ? `Showing ${n} of ${totalText}.` : `Showing all ${totalText}.`;
    return cleared.get() && opts.clearPrefix ? `${opts.clearPrefix} ${summary}` : summary;
  });
}

/** Managed submit/touched/error/busy state with stale-response and unmount guards. */
export function useDialogForm() {
  const busy = signal(false), error = signal<unknown>(undefined), touched = signal(false);
  let alive = true, seq = 0;
  onCleanup(() => { alive = false; seq++; });
  const reset = () => { seq++; busy.set(false); error.set(undefined); touched.set(false); };
  const show = (e: string | null) => (touched.get() ? e : null);
  const showNow = (text: string, e: string | null) => (touched.get() || text.trim() ? e : null);
  async function run<T>(task: () => Promise<T>, opts?: { onSuccess?: (result: T, current: boolean) => void; onError?: (err: unknown) => void; guard?: () => boolean }): Promise<void> {
    const mySeq = ++seq, epoch = hub.epoch;
    busy.set(true);
    try {
      const res = await task();
      if (hub.epoch !== epoch || opts?.guard?.() === false) return;
      opts?.onSuccess?.(res, alive && mySeq === seq);
    } catch (err) {
      if (!alive || mySeq !== seq || hub.epoch !== epoch || opts?.guard?.() === false) return;
      if (opts?.onError) opts.onError(err);
      else error.set(err);
    } finally {
      if (alive && mySeq === seq) busy.set(false);
    }
  }
  return { busy, error, touched, show, showNow, reset, isAlive: () => alive, run };
}

/** Guarded confirmation action state (`open`/`busy`/`status`) with stale-epoch, context-change, and unmount safety. */
export function useConfirmAction<T = boolean>(initial: T, contextKey: () => string) {
  const open = signal<T>(initial), busy = signal(false), status = new DialogStatus();
  let alive = true, seq = 0;
  onCleanup(() => { alive = false; seq++; });
  const reset = () => { seq++; open.set(initial); busy.set(false); status.clear(); };
  async function run(opts: { errTitle: string; checkPath?: boolean; isOpen: () => boolean; task: (epoch: number) => Promise<void | ((same: boolean, startPath: string) => void)> }) {
    if (busy.peek() || (opts.checkPath && router.location.path !== router.route.path)) return;
    const epoch = hub.epoch, my = ++seq, startPath = router.location.path, startCtx = contextKey();
    const isSame = () => alive && contextKey() === startCtx && hub.epoch === epoch && hub.mode !== 'connecting';
    busy.set(true);
    try {
      const after = await opts.task(epoch);
      if (hub.epoch === epoch && hub.mode !== 'connecting') after?.(isSame(), startPath);
    } catch (err) {
      if (isSame() && opts.isOpen()) status.error(err, opts.errTitle);
      // page-level: confirm dialog is already closed, unmounted, or on another item.
      else if (hub.epoch === epoch && hub.mode !== 'connecting') toast.error(err, opts.errTitle);
    } finally {
      if (my === seq) busy.set(false);
    }
  }
  return { open, busy, status, reset, run, isAlive: () => alive };
}

/** Shared cloud connections, providers, and target-scoped GPU offers resources with derived selection helpers. */
export function useCloudResources(enabled: () => boolean, target: ReadSignal<string>, offerId: ReadSignal<string | null>, local = 'local') {
  let wantFresh = false;
  const connections = new Resource<CloudConnection[] | null>((s) => (enabled() ? hub.api.cloudConnections(s) : Promise.resolve(null)));
  const providers = new Resource<CloudProvider[] | null>((s) => (enabled() ? hub.api.cloudProviders(s) : Promise.resolve(null)));
  const offers = new Resource(async (s) => {
    const id = target.get();
    if (!enabled() || id === local) return null;
    const fresh = wantFresh; wantFresh = false;
    return { id, ...(await hub.api.cloudOffers(id, s, fresh)) };
  });
  const connection = computed(() => (target.get() === local ? undefined : connections.data?.find((c) => c.id === target.get())));
  const offerList = computed(() => (offers.data?.id === target.get() ? offers.data.offers : null));
  const offer = computed(() => offerList.get()?.find((o) => o.id === offerId.get()));
  const provider = computed(() => { const c = connection.get(); return c ? providerName(c.provider, providers.data ?? undefined) : ''; });
  const provisions = computed(() => { const c = connection.get(); return !!c && !!providers.data?.find((p) => p.id === c.provider)?.provisions; });
  const retryOffers = () => { wantFresh = true; void offers.refresh(); };
  return { connections, providers, offers, connection, offerList, offer, provider, provisions, retryOffers };
}
