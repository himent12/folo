// Per-history-entry scroll restoration and server-scoped `entryState` backed by sessionStorage.
import { hub } from '$lib/api/index';
import { parse, router, type EntryChange } from '$lib/router';

const KEY = 'folo.entries';
const SETTLE_MS = 400;
const INPUT_EVENTS = ['wheel', 'touchstart', 'pointerdown', 'keydown'] as const;

/** Max time (ms) scroll restoration waits after a screen displays for page height to grow before settling. */
export const RESTORE_MS = 3000;

type Kept = { y?: number; state?: Record<string, unknown>; server?: string };

let kept = new Map<number, Kept>();
let restoring: { until: number; frame: number } | null = null;
let returned: number | null = null;
let shownPath = (): string | null => router.route.path;

const isObject = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v);
const isEntry = (e: unknown): e is [number, Kept] =>
  Array.isArray(e) && e.length === 2 && Number.isSafeInteger(e[0]) && isObject(e[1]) &&
  (e[1].y === undefined || Number.isFinite(e[1].y)) && (e[1].state === undefined || isObject(e[1].state));

function load() {
  try {
    const raw = sessionStorage.getItem(KEY);
    const list: unknown = raw ? JSON.parse(raw) : [];
    kept = new Map(Array.isArray(list) ? list.filter(isEntry) : []);
  } catch { kept = new Map(); }
}

const persist = () => { try { sessionStorage.setItem(KEY, JSON.stringify([...kept])); } catch { /* storage unavailable */ } };
const entry = (pos: number): Kept => kept.get(pos) ?? (kept.set(pos, {}), kept.get(pos)!);

/** True when the current history entry was reached via Back/Forward/reload with a saved scroll position. */
export const returnedToPosition = () => returned !== null && returned === router.entry;

/** True while a history traversal is actively restoring scroll position. */
export const restoringScroll = () => restoring !== null;

function stopRestoring(save = true) {
  if (!restoring) return;
  cancelAnimationFrame(restoring.frame);
  restoring = null;
  if (save) entry(router.entry).y = window.scrollY;
}

function restore(y: number, path: string) {
  stopRestoring();
  if (y <= 0) return void window.scrollTo(0, 0);
  const r = { until: 0, frame: 0 };
  restoring = r;
  let height = -1, steady = 0;
  const step = () => {
    if (restoring !== r) return;
    const now = performance.now();
    if (!r.until) {
      if (shownPath() !== path) return void (r.frame = requestAnimationFrame(step));
      r.until = now + RESTORE_MS;
    }
    const h = document.documentElement.scrollHeight;
    if (h !== height) ((height = h), (steady = now));
    const max = Math.max(0, h - window.innerHeight);
    if (Math.abs(window.scrollY - Math.min(y, max)) > 1) window.scrollTo(0, Math.min(y, max));
    if (now >= r.until || (max >= y && now - steady >= SETTLE_MS)) stopRestoring();
    else r.frame = requestAnimationFrame(step);
  };
  step();
}

function onEntry(e: EntryChange) {
  stopRestoring(false);
  returned = null;
  if (!e.traverse) return void kept.delete(e.to);
  const y = kept.get(e.to)?.y ?? 0;
  if (y > 0) returned = e.to;
  restore(y, parse(location.hash).path);
}

/** Installs per-history-entry scroll recording and restoration; returns a cleanup callback. */
export function installEntryMemory(shown: () => string | null = () => router.route.path): () => void {
  load();
  shownPath = shown;
  if ('scrollRestoration' in history) history.scrollRestoration = 'manual';
  const onScroll = () => { if (!restoring) entry(router.entry).y = window.scrollY; };
  const onInput = () => stopRestoring();
  const onHide = () => { if (document.visibilityState === 'hidden') persist(); };
  const offEntry = router.onEntry(onEntry);
  window.addEventListener('scroll', onScroll, { passive: true });
  for (const ev of INPUT_EVENTS) window.addEventListener(ev, onInput, { passive: true, capture: true });
  document.addEventListener('visibilitychange', onHide);
  window.addEventListener('pagehide', persist);
  const y = kept.get(router.entry)?.y;
  returned = y ? router.entry : null;
  if (y) restore(y, router.location.path);
  return () => {
    stopRestoring();
    offEntry();
    window.removeEventListener('scroll', onScroll);
    for (const ev of INPUT_EVENTS) window.removeEventListener(ev, onInput, { capture: true });
    document.removeEventListener('visibilitychange', onHide);
    window.removeEventListener('pagehide', persist);
  };
}

/** Scoped per-history-entry value tied to the active server (`hub.server`). */
export function entryState<T>(key: string): { get(): T | undefined; set(v: T | undefined): void } {
  return {
    get: () => {
      const k = kept.get(router.entry);
      return k?.server === hub.server ? (k.state?.[key] as T | undefined) : undefined;
    },
    set: (v) => {
      const k = entry(router.entry);
      if (k.server !== hub.server) ((k.server = hub.server), (k.state = undefined));
      k.state = { ...k.state, [key]: v };
      if (v === undefined) delete k.state[key];
    },
  };
}
