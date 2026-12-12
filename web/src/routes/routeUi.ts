// Shared UI/router plumbing for Studio routes: live-region announcer, Escape guard, timed flags, ?new=1, and URL list sync.
import { effect, onCleanup, signal, untrack, type ReadSignal, type Signal } from 'fw';
import { hub } from '$lib/api/index';
import { router } from '$lib/router';
import { gChord } from '$lib/shell/shortcuts';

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
    flag.set(true);
    clearTimeout(timer);
    timer = setTimeout(() => { timer = undefined; if (alive) flag.set(false); }, ms);
  };
  return { flag, trigger };
}

/** Focuses a bound input element on the next microtask if still connected and enabled. */
export function focusInput(el: Signal<HTMLInputElement | undefined>, isAlive: () => boolean = () => true): void {
  queueMicrotask(() => { const input = isAlive() ? el.peek() : undefined; if (input?.isConnected && !input.disabled) input.focus(); });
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
