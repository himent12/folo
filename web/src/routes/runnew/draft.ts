// New run's tab draft (sessionStorage), initial URL query parsing, and debounced draft persistence.
import { effect, onCleanup, onWindow } from 'fw';
import type { Arch, Augment, Optimizer } from '$lib/api/types';
import { ALL_ARCHES, isArch } from '$lib/arch';
import { IMGSZ_STEPS } from '$lib/oom';

export const DRAFT_KEY = 'folo.runNew.draft';
export const DRAFT_DEBOUNCE_MS = 300;
export const IMGSZ_OPTIONS = IMGSZ_STEPS.map(String);
export const DEFAULT_AUGMENT: Augment = { mosaic: 1, mixup: 0, hsv: [0.015, 0.7, 0.4], fliplr: 0.5, scale: 0.5, translate: 0.1, close_mosaic: 10 };

const ARCHS: readonly string[] = ALL_ARCHES;
const OPTIMIZERS: readonly string[] = ['auto', 'sgd', 'adamw', 'musgd'] satisfies Optimizer[];

export interface CloudDraft {
  target: string;
  offerId: string | null;
  offerChosen: boolean;
  hours: number | null;
  hoursEdited: boolean;
  preemptRetries?: number | null;
}

export interface Draft {
  server: string;
  query: string;
  datasetId: string;
  arch: Arch;
  epochs: number | null;
  batch: string;
  imgsz: string;
  imgszChosen: boolean;
  device: string;
  optimizer: Optimizer;
  amp: boolean;
  e2e: boolean;
  lr0: number | null;
  seed: string;
  seedOver: boolean;
  weights: string;
  name: string;
  nameEdited: boolean;
  augment: Augment;
  closeEdited: boolean;
  advancedOpen: boolean;
  augOpen: boolean;
  cloud: CloudDraft;
}

type Fields = Record<string, unknown>;
const isObject = (v: unknown): v is Fields => typeof v === 'object' && v !== null && !Array.isArray(v);
const finite = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v);
const typed = (v: unknown) => v === null || finite(v);
const hasType = (d: Fields, keys: string[], t: 'string' | 'boolean') => keys.every((k) => typeof d[k] === t);

function isAugment(a: unknown): a is Augment {
  if (!isObject(a)) return false;
  const prob = (v: unknown) => finite(v) && v >= 0 && v <= 1;
  const gain = (v: unknown) => finite(v) && v >= 0;
  return [a.mosaic, a.mixup, a.fliplr].every(prob) && gain(a.translate) && finite(a.scale) && a.scale >= 0 && a.scale < 1 && Array.isArray(a.hsv) && a.hsv.length === 3 && a.hsv.every(gain) && typed(a.close_mosaic);
}

function isCloud(c: unknown): c is CloudDraft {
  return isObject(c) && typeof c.target === 'string' && (c.offerId === null || typeof c.offerId === 'string') && typed(c.hours) && hasType(c, ['offerChosen', 'hoursEdited'], 'boolean') && (c.preemptRetries === undefined || typed(c.preemptRetries));
}

/** Validates every field of a stored draft so malformed or stale drafts are dropped whole. */
export function isDraft(d: unknown): d is Draft {
  return (
    isObject(d) &&
    hasType(d, ['server', 'query', 'datasetId', 'seed', 'batch', 'imgsz', 'device', 'weights', 'name'], 'string') &&
    hasType(d, ['imgszChosen', 'seedOver', 'amp', 'e2e', 'nameEdited', 'closeEdited', 'advancedOpen', 'augOpen'], 'boolean') &&
    ARCHS.includes(d.arch as string) &&
    OPTIMIZERS.includes(d.optimizer as string) &&
    typed(d.epochs) &&
    typed(d.lr0) &&
    isAugment(d.augment) &&
    isCloud(d.cloud)
  );
}

function tryStore<T>(store: () => Storage, fn: (s: Storage) => T, fallback: T): T {
  try {
    return fn(store());
  } catch {
    return fallback;
  }
}

/** Reads the tab's draft for `server`, dropping and clearing any invalid or other-server draft. */
export function readDraft(server: string, store: () => Storage = () => sessionStorage): Draft | null {
  const raw = tryStore(store, (s) => s.getItem(DRAFT_KEY), null);
  if (!raw) return null;
  try {
    const d: unknown = JSON.parse(raw);
    if (isDraft(d) && d.server === server) return d;
  } catch {
    // Invalid JSON dropped below.
  }
  clearDraft(store);
  return null;
}

/** Saves `d` to tab storage and returns the serialized JSON so `clearOwnDraft` can guard ownership. */
export function saveDraft(d: Draft, store: () => Storage = () => sessionStorage): string {
  const raw = JSON.stringify(d);
  tryStore(store, (s) => s.setItem(DRAFT_KEY, raw), undefined);
  return raw;
}

/** Clears storage only while it still holds `raw`, preventing stale Start callbacks from erasing a newer form. */
export function clearOwnDraft(raw: string, store: () => Storage = () => sessionStorage) {
  tryStore(store, (s) => {
    if (s.getItem(DRAFT_KEY) === raw) s.removeItem(DRAFT_KEY);
  }, undefined);
}

/** Removes any stored New run draft. */
export function clearDraft(store: () => Storage = () => sessionStorage) {
  tryStore(store, (s) => s.removeItem(DRAFT_KEY), undefined);
}

/** Resolves the stored draft for the current server and URL query. */
export function initialDraftState(query: string, server: string, fromId: string | null) {
  const stored = readDraft(server);
  const own = stored?.query === query ? stored : null;
  return { stored, own, draft: own ?? (fromId ? null : stored) };
}

/** Parses an integer query override within `[lo, hi]` aligned to `step`, else null. */
export function parseQueryInt(q: URLSearchParams, key: string, lo: number, hi: number, step = 1): string | null {
  const raw = q.get(key);
  if (raw === null || raw.trim() === '') return null;
  const v = Number(raw);
  return Number.isInteger(v) && v >= lo && v <= hi && v % step === 0 ? String(v) : null;
}

/** Derives initial query-driven fields before async resources load. */
export function parseInitialQuery(q: URLSearchParams, own: Draft | null, draft: Draft | null) {
  const fromId = q.get('from');
  const datasetId = (own ? own.datasetId : q.get('dataset')) ?? draft?.datasetId ?? '';
  const rawArch = !own ? q.get('arch')?.trim() : null;
  const arch: Arch = isArch(rawArch) ? rawArch : (draft?.arch ?? 'folo-s');
  const queryImgsz = !own && IMGSZ_OPTIONS.includes(q.get('imgsz') ?? '');
  const imgsz = queryImgsz ? q.get('imgsz')! : (draft?.imgsz ?? '640');
  const imgszChosen = queryImgsz || !!draft?.imgszChosen;
  const rawWeights = !own ? q.get('weights')?.trim() || null : null;
  const queryWeights = rawWeights && rawWeights !== 'none' ? rawWeights : null;
  const weights = rawWeights === 'none' || queryWeights ? 'none' : (draft?.weights ?? 'none');
  return { fromId, datasetId, arch, queryImgsz, imgsz, imgszChosen, queryWeights, weights };
}

let activeOwner: symbol | null = null;

export interface DraftPersistenceOptions {
  build: () => Draft;
  ready: () => boolean;
  delayMs?: number;
  store?: () => Storage;
}

/** Persists the New run draft reactively: writes the first ready snapshot immediately, then debounces edits. */
export function useDraftPersistence(opts: DraftPersistenceOptions) {
  const delayMs = opts.delayMs ?? DRAFT_DEBOUNCE_MS;
  const store = opts.store ?? (() => sessionStorage);
  const owner = Symbol('runNewDraft');
  activeOwner = owner;

  let started = false;
  let initialized = false;
  let mine: string | null = null;
  let pending: Draft | null = null;
  let timer: ReturnType<typeof setTimeout> | null = null;

  const clearTimer = () => {
    if (timer !== null) {
      clearTimeout(timer);
      timer = null;
    }
  };

  function writeIfOwned(d: Draft) {
    if (activeOwner !== owner) return;
    if (mine !== null) {
      const current = tryStore(store, (s) => s.getItem(DRAFT_KEY), null);
      if (current !== null && current !== mine) return;
    }
    mine = saveDraft(d, store);
  }

  function flush() {
    clearTimer();
    if (started || !pending) return;
    const d = pending;
    pending = null;
    writeIfOwned(d);
  }

  function markStarted() {
    started = true;
    clearTimer();
    pending = null;
    if (activeOwner === owner && mine !== null) clearOwnDraft(mine, store);
  }

  effect(() => {
    const d = opts.build();
    if (!opts.ready() || started) return;
    if (JSON.stringify(d) === mine && !pending) return;
    if (!initialized) {
      initialized = true;
      return writeIfOwned(d);
    }
    pending = d;
    clearTimer();
    timer = setTimeout(flush, delayMs);
  });

  if (typeof window !== 'undefined') onWindow('pagehide', flush);
  onCleanup(flush);
  return { flush, markStarted };
}
