// New run draft schema/storage/persistence, URL query parsing, field validation, device/AMP helpers, and error jumps.
import { effect, onCleanup, onWindow, signal, type Signal } from 'fw';
import type { Resource } from '$lib/api/resource';
import type { Arch, Augment, Capabilities, Dataset, Model, Optimizer, SystemInfo } from '$lib/api/types';
import { ALL_ARCHES, isArch, isFolo2Arch } from '$lib/arch';
import { deviceName, num } from '$lib/format';
import { IMGSZ_STEPS } from '$lib/oom';
import { COPIED_SEED_ERROR, exactSeed, seedError } from '$lib/seed';
import type { ListedDataset } from '../datasets/problem';
import { VULKAN } from '../settings/capabilities';
import type { CloudField } from './state';

export const DRAFT_KEY = 'folo.runNew.draft', DRAFT_DEBOUNCE_MS = 300, MAX_RUN_NAME = 64;
export const IMGSZ_OPTIONS = IMGSZ_STEPS.map(String);
export const DEFAULT_AUGMENT: Augment = { mosaic: 1, mixup: 0, hsv: [0.015, 0.7, 0.4], fliplr: 0.5, scale: 0.5, translate: 0.1, close_mosaic: 10 };

const ARCHS: readonly string[] = ALL_ARCHES;
const OPTIMIZERS: readonly string[] = ['auto', 'sgd', 'adamw', 'musgd'] satisfies Optimizer[];

export interface CloudDraft { target: string; offerId: string | null; offerChosen: boolean; hours: number | null; hoursEdited: boolean; preemptRetries?: number | null; swarmSize?: number | null; }
export interface Draft {
  server: string; query: string; datasetId: string; arch: Arch; epochs: number | null; batch: string; imgsz: string;
  imgszChosen: boolean; device: string; optimizer: Optimizer; amp: boolean; e2e: boolean; lr0: number | null;
  seed: string; seedOver: boolean; weights: string; name: string; nameEdited: boolean; augment: Augment;
  closeEdited: boolean; advancedOpen: boolean; augOpen: boolean; cloud: CloudDraft;
}
export interface DraftPersistenceOptions { build: () => Draft; ready: () => boolean; delayMs?: number; store?: () => Storage; }
export interface DeviceError { device: string; gone: boolean; detail: string; }
export type AmpBlock = { why: string; shell?: string; command?: string; raw?: string };
export type Jump = 'name' | 'data' | 'model' | 'epochs' | 'batch' | 'imgsz' | 'device' | 'amp' | 'weights' | 'opt' | 'lr0' | 'seed' | 'head' | 'close' | 'runon' | 'offer' | 'hours' | 'preempt' | 'swarm';
export type FormErrors = Record<'name' | 'epochs' | 'lr0' | 'seed' | 'close' | 'dataset' | 'weights' | 'device' | 'amp' | 'runon' | 'offer' | 'hours' | 'preempt' | 'swarm', string | null>;
export interface FormErrorInput {
  name: string; epochs: number; lr0: number; seed: string; augment: Augment; dataset: ListedDataset | undefined;
  gone: string | null; weights: string; picked: Model | undefined; arch: Arch; deviceErr: DeviceError | null;
  onCloud: boolean; device: string; ampErr: { device: string; message: string } | null; ampOn: boolean;
  cloudOn: boolean; cloudErrors: Record<CloudField, string | null>; swarmSize?: number; spotResumeOn?: boolean;
}

type Fields = Record<string, unknown>;
const isObject = (v: unknown): v is Fields => typeof v === 'object' && v !== null && !Array.isArray(v);
const finite = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v);
const typed = (v: unknown) => v === null || finite(v);
const hasType = (d: Fields, keys: string[], t: 'string' | 'boolean') => keys.every((k) => typeof d[k] === t);
const tryStore = <T,>(store: () => Storage, fn: (s: Storage) => T, fallback: T): T => { try { return fn(store()); } catch { return fallback; } };

function isAugment(a: unknown): a is Augment {
  if (!isObject(a)) return false;
  const prob = (v: unknown) => finite(v) && v >= 0 && v <= 1;
  const gain = (v: unknown) => finite(v) && v >= 0;
  return [a.mosaic, a.mixup, a.fliplr].every(prob) && gain(a.translate) && finite(a.scale) && a.scale >= 0 && a.scale < 1 && Array.isArray(a.hsv) && a.hsv.length === 3 && a.hsv.every(gain) && typed(a.close_mosaic);
}

const isCloud = (c: unknown): c is CloudDraft =>
  isObject(c) && typeof c.target === 'string' && (c.offerId === null || typeof c.offerId === 'string') && typed(c.hours) && hasType(c, ['offerChosen', 'hoursEdited'], 'boolean') && (c.swarmSize === undefined || typed(c.swarmSize)) && (c.preemptRetries === undefined || typed(c.preemptRetries));

/** Validates every field of a stored draft so malformed or stale drafts are dropped whole. */
export const isDraft = (d: unknown): d is Draft =>
  isObject(d) &&
  hasType(d, ['server', 'query', 'datasetId', 'seed', 'batch', 'imgsz', 'device', 'weights', 'name'], 'string') &&
  hasType(d, ['imgszChosen', 'seedOver', 'amp', 'e2e', 'nameEdited', 'closeEdited', 'advancedOpen', 'augOpen'], 'boolean') &&
  ARCHS.includes(d.arch as string) && OPTIMIZERS.includes(d.optimizer as string) && typed(d.epochs) && typed(d.lr0) && isAugment(d.augment) && isCloud(d.cloud);

/** Reads the tab's draft for `server`, dropping and clearing any invalid or other-server draft. */
export function readDraft(server: string, store: () => Storage = () => sessionStorage): Draft | null {
  const raw = tryStore(store, (s) => s.getItem(DRAFT_KEY), null);
  if (!raw) return null;
  try {
    const d: unknown = JSON.parse(raw);
    if (isDraft(d) && d.server === server) return d;
  } catch { /* invalid JSON dropped below */ }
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
export const clearOwnDraft = (raw: string, store: () => Storage = () => sessionStorage) =>
  tryStore(store, (s) => { if (s.getItem(DRAFT_KEY) === raw) s.removeItem(DRAFT_KEY); }, undefined);

/** Removes any stored New run draft. */
export const clearDraft = (store: () => Storage = () => sessionStorage) => tryStore(store, (s) => s.removeItem(DRAFT_KEY), undefined);

/** Resolves the stored draft for the current server and URL query. */
export function initialDraftState(query: string, server: string, fromId: string | null) {
  const stored = readDraft(server), own = stored?.query === query ? stored : null;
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
  const fromId = q.get('from'), datasetId = (own ? own.datasetId : q.get('dataset')) ?? draft?.datasetId ?? '';
  const rawArch = !own ? q.get('arch')?.trim() : null, arch: Arch = isArch(rawArch) ? rawArch : (draft?.arch ?? 'folo-s');
  const queryImgsz = !own && IMGSZ_OPTIONS.includes(q.get('imgsz') ?? ''), imgsz = queryImgsz ? q.get('imgsz')! : (draft?.imgsz ?? '640');
  const imgszChosen = queryImgsz || !!draft?.imgszChosen, rawWeights = !own ? q.get('weights')?.trim() || null : null;
  const queryWeights = rawWeights && rawWeights !== 'none' ? rawWeights : null;
  return { fromId, datasetId, arch, queryImgsz, imgsz, imgszChosen, queryWeights, weights: rawWeights === 'none' || queryWeights ? 'none' : (draft?.weights ?? 'none') };
}

let activeOwner: symbol | null = null;

/** Persists the New run draft reactively: writes the first ready snapshot immediately, then debounces edits. */
export function useDraftPersistence(opts: DraftPersistenceOptions) {
  const delayMs = opts.delayMs ?? DRAFT_DEBOUNCE_MS, store = opts.store ?? (() => sessionStorage), owner = Symbol('runNewDraft');
  activeOwner = owner;
  let started = false, initialized = false, mine: string | null = null, pending: Draft | null = null, timer: ReturnType<typeof setTimeout> | null = null;
  const clearTimer = () => { if (timer !== null) { clearTimeout(timer); timer = null; } };
  const writeIfOwned = (d: Draft) => {
    if (activeOwner !== owner) return;
    if (mine !== null) {
      const cur = tryStore(store, (s) => s.getItem(DRAFT_KEY), null);
      if (cur !== null && cur !== mine) return;
    }
    mine = saveDraft(d, store);
  };
  const flush = () => { clearTimer(); if (started || !pending) return; const d = pending; pending = null; writeIfOwned(d); };
  const markStarted = () => { started = true; clearTimer(); pending = null; if (activeOwner === owner && mine !== null) clearOwnDraft(mine, store); };
  effect(() => {
    const d = opts.build();
    if (!opts.ready() || started || (JSON.stringify(d) === mine && !pending)) return;
    if (!initialized) { initialized = true; return writeIfOwned(d); }
    pending = d; clearTimer(); timer = setTimeout(flush, delayMs);
  });
  if (typeof window !== 'undefined') onWindow('pagehide', flush);
  onCleanup(flush);
  return { flush, markStarted };
}

// ---------- run name, device, AMP, dataset, and form validation ----------

/** Sanitizes a typed run name while preserving Unicode letters/marks/digits, `.`, `_`, and `-`. */
export const runName = (raw: string) => raw.trim().replace(/[^\p{L}\p{M}\p{N}_.-]+/gu, '-').replace(/^-+|-+$/g, '');
/** Character count as the server counts it (Unicode scalar values, not UTF-16 units). */
export const nameLength = (n: string) => [...n].length;
/** First `max` Unicode characters of `n`. */
export const clipName = (n: string, max: number) => [...n].slice(0, Math.max(0, max)).join('');

/** Returns `base`, or `base-2`, `base-3`, … not in `taken`, clipped to `MAX_RUN_NAME`. */
export function uniqueName(base: string, taken: Set<string>): string {
  const fit = (sfx: string) => `${clipName(base, MAX_RUN_NAME - nameLength(sfx)).replace(/-+$/, '')}${sfx}`;
  let name = fit('');
  for (let k = 2; taken.has(name); k++) name = fit(`-${k}`);
  return name;
}

/** Hint under Run name when the typed name already exists or is normalized on save. */
export function nameHint(raw: string, taken: Set<string>, edited: boolean): string | null {
  const n = runName(raw);
  if (!n) return null;
  if (edited && taken.has(n)) return `A run called ${n} already exists. Pick another name to tell them apart.`;
  return n !== raw.trim() && nameLength(n) <= MAX_RUN_NAME ? `Saved as ${n}: letters, digits, dot, dash and underscore.` : null;
}

/** Normalizes any trainer-accepted device spelling (`GPU:00`, `cuda:1`, `gpu`, ` CPU `) to the select's values. */
export function canonicalDevice(device: string): string {
  const s = device.trim().toLowerCase();
  if (s === 'cpu') return 'cpu';
  if (s === 'auto' || s === '') return 'auto';
  if (s === 'gpu' || s === 'cuda') return 'gpu:0';
  const m = /^(?:gpu|cuda):\+?(\d+)$/.exec(s);
  return m && Number.isSafeInteger(Number(m[1])) ? `gpu:${Number(m[1])}` : device;
}

/** Returns a `gone` device error when the form holds a GPU absent from `/api/system`. */
export function missingDevice(device: string, system: SystemInfo | undefined): DeviceError | null {
  const d = canonicalDevice(device);
  return !system || !d.startsWith('gpu:') || system.gpus.some((g) => `gpu:${g.ordinal}` === d) ? null : { device, gone: true, detail: '' };
}

/** Human-readable device mention for errors ("Auto", "GPU 1 (gpu:1)", "CPU"). */
export const devWord = (d: string) => (d === 'auto' ? 'Auto' : d === 'cpu' ? 'CPU' : `${d.replace(/^gpu:/, 'GPU ')} (${d})`);

/** Message shown under Device when unavailable or gone. */
export function deviceMessage(deviceErr: DeviceError | null, system: Resource<SystemInfo>): string | null {
  if (!deviceErr) return null;
  if (!deviceErr.gone) return `This server cannot train on ${devWord(deviceErr.device)}. Pick Auto or CPU.`;
  const others = [...(system.data?.gpus ?? []).map((g) => `gpu:${g.ordinal}`).filter((d) => d !== deviceErr.device), 'cpu'].map(devWord);
  return `${devWord(deviceErr.device)} is no longer available. Pick Auto, ${others.length > 1 ? `${others.slice(0, -1).join(', ')} or ${others.at(-1)}` : others[0]}.`;
}

/** Label for the Summary's Device row. */
export function deviceLabelOf(device: string, gpu: SystemInfo['gpus'][number] | undefined, system: Resource<SystemInfo>): string {
  if (device === 'auto') return `Auto${gpu ? ` · ${deviceName(gpu.name)}` : ''}`;
  if (device === 'cpu') return 'CPU';
  const g = system.data?.gpus.find((x) => `gpu:${x.ordinal}` === device);
  return g ? `${device} · ${deviceName(g.name)}` : device;
}

/** Reason mixed precision cannot be enabled on `device`, plus how to enable it; null when available. */
export function ampBlockOf(caps: Capabilities | undefined, device: string, onCloud: boolean, system: SystemInfo | undefined): AmpBlock | null {
  if (!caps || onCloud) return null;
  if (device === 'cpu') return { why: 'The CPU has no tensor cores. Pick a GPU to train in mixed precision.' };
  if (device === 'auto' && caps.device === 'cpu') return { why: 'This server has no usable GPU, so runs train on the CPU in f32.' };
  if (caps.amp.available || (device !== 'auto' && device !== caps.device)) return null;
  const raw = caps.amp.reason ?? caps.tensor_cores.reason ?? undefined, t = caps.tensor_cores;
  if (t.available && !t.enabled) {
    return /self-test/i.test(t.reason ?? '')
      ? { why: "The server's tensor-core self-test failed. Train in f32 on this GPU.", raw }
      : { why: 'Tensor cores are off on this server; restart it with them on:', command: 'folo serve --tensor-cores', raw };
  }
  if (!t.available) {
    const g = system?.gpus.find((x) => `gpu:${x.ordinal}` === caps.device);
    if (g?.backend === 'dx12' && /nvidia/i.test(g.name) && /\brtx\b/i.test(g.name)) {
      return { why: 'DirectX 12 does not reach this GPU’s tensor cores; restart the server on Vulkan.', shell: 'PowerShell', command: `${VULKAN} --tensor-cores`, raw };
    }
    return { why: 'This GPU has no tensor cores FOLO can use. Train in f32 on this GPU.', raw };
  }
  return { why: 'Not available on this server. Train in f32 on this GPU.', raw };
}

/** Polite note under the dataset picker when a dataset has train images but no val split. */
export const noValNote = (d: Pick<Dataset, 'splits'> | undefined): string | null =>
  !d || !(d.splits.train > 0) || d.splits.val > 0 ? null : 'No validation images: each epoch is scored on the training images, so its mAP shows fit to them, not accuracy on new images. Add a val split for a held-out score.';

/** Error message when a dataset has no training images. */
export function noTrainImages(dataset: Dataset): string | null {
  const s = dataset.splits;
  if (s.train > 0) return null;
  const rest = [s.val ? `${num(s.val)} in val` : '', s.test ? `${num(s.test)} in test` : ''].filter(Boolean).join(', ');
  return rest ? `No training images (${rest}).` : 'No images to train on.';
}

/** Dataset picker validation error. */
export function datasetError(dataset: ListedDataset | undefined, gone: string | null): string | null {
  if (!dataset) return gone ?? 'Pick a dataset.';
  if (dataset.problem === 'missing') return 'Folder missing: put it back, or pick another dataset.';
  if (dataset.problem === 'unreadable') return "Can't read its folder as a dataset now: pick another dataset.";
  return noTrainImages(dataset);
}

export const FIELD: Record<keyof FormErrors, string> = {
  name: 'Run name', epochs: 'Epochs', lr0: 'Learning rate', seed: 'Seed', close: 'Close mosaic', dataset: 'Dataset',
  weights: 'Start from', device: 'Device', amp: 'Mixed precision', runon: 'Run on', offer: 'GPU', swarm: 'GPU swarm', hours: 'Stop after', preempt: 'Spot auto-resume',
};
export const JUMP: Record<keyof FormErrors, Jump> = {
  name: 'name', epochs: 'epochs', lr0: 'lr0', seed: 'seed', close: 'close', dataset: 'data',
  weights: 'weights', device: 'device', amp: 'amp', runon: 'runon', offer: 'offer', swarm: 'swarm', hours: 'hours', preempt: 'preempt',
};

/** Accepts only finite integers within `[lo, hi]`. */
export const isInt = (v: unknown, lo: number, hi: number) => typeof v === 'number' && Number.isInteger(v) && v >= lo && v <= hi;

/** Computes every field's validation error in the order Start reports the first. */
export function formErrors(i: FormErrorInput): FormErrors {
  const n = runName(i.name);
  return {
    name: !i.name.trim() ? 'Give the run a name.' : !n ? 'Use letters or digits.' : nameLength(n) > MAX_RUN_NAME ? `At most ${MAX_RUN_NAME} characters (this one has ${nameLength(n)}).` : null,
    epochs: !isInt(i.epochs, 1, 10000) ? 'A whole number from 1 to 10,000.' : null,
    lr0: !(typeof i.lr0 === 'number' && Math.fround(i.lr0) > 0 && Math.fround(i.lr0) < 10) ? 'Greater than 0 and below 10.' : null,
    seed: seedError(i.seed),
    close: !isInt(i.augment.close_mosaic, 0, Number.isFinite(i.epochs) ? i.epochs : 0) ? 'A whole number up to the epoch count.' : null,
    dataset: datasetError(i.dataset, i.gone),
    weights: i.weights !== 'none' && i.picked?.arch !== i.arch ? 'Pick weights of the same model size.' : null,
    device: i.deviceErr && !i.onCloud ? `${devWord(i.device)} is not available.` : null,
    amp: i.ampErr && i.ampOn && !i.onCloud ? 'Not available on this server now.' : null,
    runon: i.onCloud && isFolo2Arch(i.arch) ? 'FOLO v2 trains locally only: pick This machine or switch to FOLO v1.' : i.cloudOn ? i.cloudErrors.runon : null,
    offer: i.onCloud ? i.cloudErrors.offer : null,
    swarm: i.onCloud ? i.cloudErrors.swarm ?? ((i.swarmSize ?? 1) > 1 && i.dataset && i.dataset.splits.train < i.swarmSize! ? 'Choose at most one GPU per training image.' : null) : null,
    hours: i.onCloud ? i.cloudErrors.hours : null,
    preempt: i.onCloud && i.spotResumeOn ? i.cloudErrors.preempt : null,
  };
}

/** Tracks when a copied run's seed exceeded JS safe integer precision (`2^53 - 1`). */
export function copiedSeed(seed: Signal<string>, wasOver: boolean) {
  const over = signal(wasOver);
  effect(() => { if (seed.get() !== '') over.set(false); });
  return {
    over: () => over.get(),
    copy(v: number) { seed.set(exactSeed(v) ? String(v) : ''); over.set(!exactSeed(v)); },
    errors: (e: FormErrors): FormErrors => (over.get() ? { ...e, seed: COPIED_SEED_ERROR } : e),
  };
}

/** Count of fields currently in error. */
export const errorCount = (errors: FormErrors) => Object.values(errors).filter(Boolean).length;

/** First error named by its field plus how many additional fields need attention. */
export function firstError(errors: FormErrors): { text: string; key: Jump; more: number } | null {
  const bad = Object.entries(errors).filter(([, v]) => !!v) as [keyof FormErrors, string][];
  return bad.length ? { text: `${FIELD[bad[0]![0]]}: ${bad[0]![1]}`, key: JUMP[bad[0]![0]], more: bad.length - 1 } : null;
}

/** Resolves the active DOM control for a review row or error jump. */
export function jumpTarget(key: Jump): HTMLElement | null {
  const visible = (el: HTMLElement | null) => (el && el.getClientRects().length ? el : null);
  if (key === 'data') return visible(document.getElementById('dataset-pick')) ?? document.querySelector<HTMLElement>('input[name="dataset"]:checked') ?? document.querySelector<HTMLElement>('input[name="dataset"]:not(:disabled)');
  if (key === 'model') return visible(document.querySelector<HTMLElement>('#arch-pick [aria-checked="true"]')) ?? document.querySelector<HTMLElement>('input[name="arch"]:checked');
  if (key === 'batch' || key === 'imgsz') return document.querySelector<HTMLElement>(`#${key} [aria-checked="true"]`);
  return document.getElementById(key);
}

/** Scrolls to and focuses a jump target, marking it with `data-jumped` when `:focus-visible` stays hidden. */
export function landOn(key: Jump) {
  const el = jumpTarget(key);
  if (!el) return;
  const box = el.closest<HTMLElement>('.field, .card, .arch, .ds-pick, .a-pick') ?? el;
  box.scrollIntoView({ block: 'center', behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth' });
  el.focus({ preventScroll: true, focusVisible: true } as FocusOptions);
  if (el.matches(':focus-visible')) return;
  box.dataset.jumped = '';
  el.addEventListener('blur', () => delete box.dataset.jumped, { once: true });
}
