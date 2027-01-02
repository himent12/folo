// New run draft schema/storage/persistence, URL query parsing, validation, device/AMP helpers, architecture specs, local/server estimation, schedule math, summary derivations, queue wording, and weight hints.
import { effect, onCleanup, onWindow, signal, untrack, type ReadSignal, type Signal } from 'fw';
import { ApiError, hub } from '$lib/api/index';
import { closeMosaicEpochs, settledEta } from '$lib/api/progress';
import { ordinal, queuePlace } from '$lib/api/queue';
import type { Resource } from '$lib/api/resource';
import type { Arch, ArchFamily, Augment, Capabilities, Dataset, EstimatePhase, Model, Optimizer, Run, RunEstimate, SystemInfo, TrainConfig } from '$lib/api/types';
import { ALL_ARCHES, isArch, isFolo2Arch } from '$lib/arch';
import { e2eMs } from '$lib/benchmarks';
import { DEFAULT_MAX_PREEMPT_RETRIES } from '$lib/cloud';
import { bytes, compact, deviceName, eta, num, sentence } from '$lib/format';
import { FROM_SCRATCH } from '$lib/lineage';
import { IMGSZ_STEPS } from '$lib/oom';
import { prefs } from '$lib/prefs';
import { publishedSummary } from '$lib/published';
import { archSpec, REF_STARTUP_S, referenceRates, referenceSource, referenceSpread, referenceVram } from '$lib/reference';
import { modelChoices, scoreContext, scoreMeta, type ModelChoice, type ScoreContext } from '$lib/scoreSummary';
import { COPIED_SEED_ERROR, exactSeed, seedError, withoutInexactSeed } from '$lib/seed';
import { basisLine, confidenceLine, referenceBasis, updatedWords } from '$lib/throughput';
import { quote } from '$lib/trainCli';
import type { ListedDataset } from '../datasets/problem';
import { HEAD_LABEL, optimizerLabel } from '../run/runModel';
import { VULKAN } from '../settings/capabilities';
import type { CloudField, CloudPick } from './state';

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
export interface DeviceError { device: string; gone: boolean; detail: string; }
export type AmpBlock = { why: string; shell?: string; command?: string; raw?: string };
export type Jump = 'name' | 'data' | 'model' | 'epochs' | 'batch' | 'imgsz' | 'device' | 'amp' | 'weights' | 'opt' | 'lr0' | 'seed' | 'head' | 'close' | 'runon' | 'offer' | 'hours' | 'preempt' | 'swarm';
export type FormErrors = Record<'name' | 'epochs' | 'lr0' | 'seed' | 'close' | 'dataset' | 'weights' | 'device' | 'amp' | 'runon' | 'offer' | 'hours' | 'preempt' | 'swarm', string | null>;
type Fields = Record<string, unknown>;
export interface FormErrorInput {
  name: string; epochs: number; lr0: number; seed: string; augment: Augment; dataset: ListedDataset | undefined;
  gone: string | null; weights: string; picked: Model | undefined; arch: Arch; deviceErr: DeviceError | null;
  onCloud: boolean; device: string; ampErr: { device: string; message: string } | null; ampOn: boolean;
  cloudOn: boolean; cloudErrors: Record<CloudField, string | null>; swarmSize?: number; spotResumeOn?: boolean;
}

const isObj = (v: unknown): v is Fields => typeof v === 'object' && v !== null && !Array.isArray(v);
const finite = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v);
const optNum = (v: unknown) => v === null || finite(v);
const hasType = (d: Fields, keys: string[], t: 'string' | 'boolean') => keys.every((k) => typeof d[k] === t);
const tryStore = <T,>(store: () => Storage, fn: (s: Storage) => T, fallback: T): T => { try { return fn(store()); } catch { return fallback; } };
const clearDraft = (store: () => Storage = () => sessionStorage) => tryStore(store, (s) => s.removeItem(DRAFT_KEY), undefined);
const clearOwnDraft = (raw: string, store: () => Storage = () => sessionStorage) =>
  tryStore(store, (s) => { if (s.getItem(DRAFT_KEY) === raw) s.removeItem(DRAFT_KEY); }, undefined);

const isAugment = (a: unknown): a is Augment =>
  isObj(a) && [a.mosaic, a.mixup, a.fliplr].every((v) => finite(v) && v >= 0 && v <= 1) &&
  finite(a.translate) && a.translate >= 0 && finite(a.scale) && a.scale >= 0 && a.scale < 1 &&
  Array.isArray(a.hsv) && a.hsv.length === 3 && a.hsv.every((v) => finite(v) && v >= 0) && optNum(a.close_mosaic);

const isCloud = (c: unknown): c is CloudDraft =>
  isObj(c) && typeof c.target === 'string' && (c.offerId === null || typeof c.offerId === 'string') &&
  optNum(c.hours) && hasType(c, ['offerChosen', 'hoursEdited'], 'boolean') &&
  (c.swarmSize === undefined || optNum(c.swarmSize)) && (c.preemptRetries === undefined || optNum(c.preemptRetries));

/** Validates every field of a stored draft so malformed or stale drafts are dropped whole. */
export const isDraft = (d: unknown): d is Draft =>
  isObj(d) &&
  hasType(d, ['server', 'query', 'datasetId', 'seed', 'batch', 'imgsz', 'device', 'weights', 'name'], 'string') &&
  hasType(d, ['imgszChosen', 'seedOver', 'amp', 'e2e', 'nameEdited', 'closeEdited', 'advancedOpen', 'augOpen'], 'boolean') &&
  ARCHS.includes(d.arch as string) && OPTIMIZERS.includes(d.optimizer as string) && optNum(d.epochs) && optNum(d.lr0) && isAugment(d.augment) && isCloud(d.cloud);

/** Reads the tab's draft for `server`, dropping and clearing any invalid or other-server draft. */
export function readDraft(server: string, store: () => Storage = () => sessionStorage): Draft | null {
  const raw = tryStore(store, (s) => s.getItem(DRAFT_KEY), null);
  if (!raw) return null;
  try { const d: unknown = JSON.parse(raw); if (isDraft(d) && d.server === server) return d; } catch { /* drop invalid JSON */ }
  clearDraft(store);
  return null;
}
/** Saves `d` to tab storage and returns the serialized JSON for ownership checks. */
export function saveDraft(d: Draft, store: () => Storage = () => sessionStorage): string { const raw = JSON.stringify(d); tryStore(store, (s) => s.setItem(DRAFT_KEY, raw), undefined); return raw; }
/** Resolves the stored draft for the current server and URL query. */
export function initialDraftState(query: string, server: string, fromId: string | null) { const stored = readDraft(server), own = stored?.query === query ? stored : null; return { stored, own, draft: own ?? (fromId ? null : stored) }; }
/** Parses an integer query override within `[lo, hi]` aligned to `step`, else null. */
export function parseQueryInt(q: URLSearchParams, key: string, lo: number, hi: number, step = 1): string | null {
  const raw = q.get(key); if (raw === null || raw.trim() === '') return null;
  const v = Number(raw); return Number.isInteger(v) && v >= lo && v <= hi && v % step === 0 ? String(v) : null;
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
export function useDraftPersistence(opts: { build: () => Draft; ready: () => boolean; delayMs?: number; store?: () => Storage }) {
  const delayMs = opts.delayMs ?? DRAFT_DEBOUNCE_MS, store = opts.store ?? (() => sessionStorage), owner = Symbol('runNewDraft');
  activeOwner = owner;
  let started = false, initialized = false, mine: string | null = null, pending: Draft | null = null, timer: ReturnType<typeof setTimeout> | null = null;
  const clearTimer = () => { if (timer !== null) { clearTimeout(timer); timer = null; } };
  const writeIfOwned = (d: Draft) => {
    if (activeOwner !== owner) return;
    if (mine !== null) { const cur = tryStore(store, (s) => s.getItem(DRAFT_KEY), null); if (cur !== null && cur !== mine) return; }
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
const devWord = (d: string) => (d === 'auto' ? 'Auto' : d === 'cpu' ? 'CPU' : `${d.replace(/^gpu:/, 'GPU ')} (${d})`);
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
  if (t.available && !t.enabled) return /self-test/i.test(t.reason ?? '') ? { why: "The server's tensor-core self-test failed. Train in f32 on this GPU.", raw } : { why: 'Tensor cores are off on this server; restart it with them on:', command: 'folo serve --tensor-cores', raw };
  if (!t.available) {
    const g = system?.gpus.find((x) => `gpu:${x.ordinal}` === caps.device);
    return g?.backend === 'dx12' && /nvidia/i.test(g.name) && /\brtx\b/i.test(g.name)
      ? { why: 'DirectX 12 does not reach this GPU’s tensor cores; restart the server on Vulkan.', shell: 'PowerShell', command: `${VULKAN} --tensor-cores`, raw }
      : { why: 'This GPU has no tensor cores FOLO can use. Train in f32 on this GPU.', raw };
  }
  return { why: 'Not available on this server. Train in f32 on this GPU.', raw };
}

/** Polite note under the dataset picker when a dataset has train images but no val split. */
export const noValNote = (d: Pick<Dataset, 'splits'> | undefined): string | null =>
  !d || !(d.splits.train > 0) || d.splits.val > 0 ? null : 'No validation images: each epoch is scored on the training images, so its mAP shows fit to them, not accuracy on new images. Add a val split for a held-out score.';

function datasetError(dataset: ListedDataset | undefined, gone: string | null): string | null {
  if (!dataset) return gone ?? 'Pick a dataset.';
  if (dataset.problem === 'missing') return 'Folder missing: put it back, or pick another dataset.';
  if (dataset.problem === 'unreadable') return "Can't read its folder as a dataset now: pick another dataset.";
  const s = dataset.splits;
  if (s.train > 0) return null;
  const rest = [s.val ? `${num(s.val)} in val` : '', s.test ? `${num(s.test)} in test` : ''].filter(Boolean).join(', ');
  return rest ? `No training images (${rest}).` : 'No images to train on.';
}

export const FIELD: Record<keyof FormErrors, string> = {
  name: 'Run name', epochs: 'Epochs', lr0: 'Learning rate', seed: 'Seed', close: 'Close mosaic', dataset: 'Dataset',
  weights: 'Start from', device: 'Device', amp: 'Mixed precision', runon: 'Run on', offer: 'GPU', swarm: 'GPU swarm', hours: 'Stop after', preempt: 'Spot auto-resume',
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
  if (!bad.length) return null;
  const [k, msg] = bad[0]!;
  return { text: `${FIELD[k]}: ${msg}`, key: (k === 'dataset' ? 'data' : k) as Jump, more: bad.length - 1 };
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

// --- Architecture specs, local/server estimation, schedule math, summary derivations, queue wording, and weight hints ---

interface ArchRow { arch: Arch; family: ArchFamily; size: string; params: number; flops: number; ms?: number; note: string; }
interface EstimateOptions { valImages?: number; closeEpochs?: number; sameMachine?: boolean; }
interface Warmup { stepsPerEpoch: number; accumulate: number; steps: number; warmup: number; }
interface ShortRun extends Warmup { scratch: boolean; warmupHeavy: boolean; epochs: number; }
interface Estimate {
  stepsPerEpoch: number; imgsPerS: number; epochSeconds: number; totalSeconds: number; lowSeconds: number; highSeconds: number;
  vramBytes: number; phases: { phase: 'mosaic' | 'close_mosaic'; epochs: number; train_imgs_per_s: number; epoch_s: number }[];
  valImages: number; valImgsPerS: number; startupS: number;
}
interface Shown {
  lo: number; hi: number; vram: number; vramMeasured: boolean; basis: string; rough: boolean; how: string;
  phases: Pick<EstimatePhase, 'phase' | 'epochs' | 'train_imgs_per_s' | 'epoch_s'>[];
  val: { images: number; rate: number; reference: boolean }; startup: number; updated: string | null;
}
export interface ReviewRow { key: Jump; label: string; value: string; mono?: boolean; warn?: boolean; }
interface ReviewRowsInput {
  dataset: Dataset | undefined; errors: FormErrors; arch: string; epochs: number; batchN: number; imgszN: number;
  onCloud: boolean; cloudPick: Pick<CloudPick, 'provider' | 'provisions' | 'offer' | 'preemptRetries'> & { width?: number };
  deviceLabel: string; deviceMsg: string | null; caps: Capabilities | undefined; ampOn: boolean;
  weights: string; picked: Model | undefined; optimizer: Optimizer; e2e: boolean; spotResumeOn?: boolean;
}
interface Ahead { training: Run | null; waiting: number; position: number; }

const archRow = (arch: Arch, family: ArchFamily, size: string, note: string, ms?: number): ArchRow =>
  ({ arch, family, size, params: archSpec[arch].params, flops: archSpec[arch].gflops, ...(ms !== undefined ? { ms } : {}), note });
const archTable = (family: ArchFamily, defs: readonly (readonly [Arch, string, string, number?])[]) => defs.map(([a, s, n, ms]) => archRow(a, family, s, n, ms));
const v1Arches = archTable('folo', [
  ['folo-n', 'N', 'Fastest; edge devices, quick tries.', e2eMs['folo-n']], ['folo-s', 'S', 'The default: fast and accurate.', e2eMs['folo-s']],
  ['folo-m', 'M', 'More accuracy on busy scenes.'], ['folo-l', 'L', 'High accuracy; a strong GPU.'], ['folo-x', 'X', 'Best accuracy; the most memory.'],
]);
const v2Arches = archTable('folo2', [
  ['folo2-n', 'N', 'v2 nano; SPD stem, fast edge detector.'], ['folo2-s', 'S', 'v2 small; stronger small-object recall.'],
  ['folo2-m', 'M', 'v2 medium; high accuracy on busy scenes.'], ['folo2-l', 'L', 'v2 large; strong GPU, top precision.'], ['folo2-x', 'X', 'v2 extra-large; maximum accuracy.'],
]);
export const arches: ArchRow[] = [...v1Arches, ...v2Arches];
export const archesForFamily = (family: ArchFamily): ArchRow[] => (family === 'folo2' ? v2Arches : v1Arches);
/** Measured mixed-precision speed-up against f32 (docs/BENCHMARKS.md). */
export const AMP_SPEEDUP: Partial<Record<Arch, number>> = { 'folo-n': 1.24, 'folo-s': 1.61 };

/** Local reference training time and VRAM estimate (docs/BENCHMARKS.md). */
export function estimate(arch: Arch, trainImages: number, epochs: number, batch: number, imgsz: number, cpu: boolean, amp = false, opts: EstimateOptions = {}): Estimate {
  const mixed = amp && !cpu, r = referenceRates(arch, imgsz, mixed, cpu), e = Number.isFinite(epochs) && epochs > 0 ? Math.floor(epochs) : 0;
  const close = Math.max(0, Math.min(e, opts.closeEpochs ?? 0)), val = (opts.valImages ?? 0) > 0 ? opts.valImages! : trainImages, valS = val / r.val;
  const phases = [
    { phase: 'mosaic' as const, epochs: e - close, train_imgs_per_s: r.mosaic, epoch_s: trainImages / r.mosaic + valS },
    { phase: 'close_mosaic' as const, epochs: close, train_imgs_per_s: r.close, epoch_s: trainImages / r.close + valS },
  ].filter((p) => p.epochs > 0);
  const train = phases.reduce((t, p) => t + p.epochs * p.epoch_s, 0), total = REF_STARTUP_S + train, [lo, hi] = referenceSpread(opts.sameMachine ?? false);
  return {
    stepsPerEpoch: Math.max(1, Math.ceil(trainImages / Math.max(1, batch))), imgsPerS: r.mosaic, epochSeconds: e > 0 ? train / e : 0,
    totalSeconds: total, lowSeconds: total * (1 + lo), highSeconds: total * (1 + hi), vramBytes: cpu ? 0 : referenceVram(arch, imgsz, batch, mixed),
    phases, valImages: val, valImgsPerS: r.val, startupS: REF_STARTUP_S,
  };
}

const NOMINAL_BATCH = 64, WARMUP_EPOCHS = 3, SHORT_RUN_STEPS = 200;
/** Warmup optimizer iterations (docs/MODEL.md §8.4, `warmup_floor = 0`). */
export const warmupIters = (warmupEpochs: number, epochs: number, spe: number): number =>
  warmupEpochs > 0 ? Math.min(Math.round(warmupEpochs * spe), Math.max(epochs - 1, 0) * spe) : 0;
/** Trainer accumulation & warmup schedule (docs/MODEL.md §8.3–8.4). */
export function warmup(trainImages: number, epochs: number, batch: number): Warmup {
  const nb = Math.ceil(Math.max(0, trainImages) / Math.max(1, batch)), accumulate = Math.max(Math.round(NOMINAL_BATCH / Math.max(1, batch)), 1);
  const spe = Math.ceil(nb / accumulate), e = Math.max(0, Math.floor(epochs));
  return { stepsPerEpoch: spe, accumulate, steps: e * spe, warmup: warmupIters(WARMUP_EPOCHS, e, spe) };
}
/** Trainer short-run warnings (`folo_vision::train::schedule_warnings`); null when neither applies. */
export function shortRun(trainImages: number, epochs: number, batch: number, fromScratch: boolean): ShortRun | null {
  if (!(trainImages > 0) || !Number.isInteger(epochs) || epochs < 1) return null;
  const check = (e: number) => { const w = warmup(trainImages, e, batch); return { ...w, scratch: fromScratch && w.steps < SHORT_RUN_STEPS, warmupHeavy: w.warmup * 2 > w.steps }; };
  const now = check(epochs);
  if (!now.scratch && !now.warmupHeavy) return null;
  if (now.scratch) return { ...now, epochs: Math.ceil(SHORT_RUN_STEPS / Math.max(1, now.stepsPerEpoch)) };
  let e = epochs + 1;
  while (e < 100_000) { const n = check(e); if (!n.scratch && !n.warmupHeavy) break; e++; }
  return { ...now, epochs: e };
}
/** Default close-mosaic count (10 epochs capped at half the run). */
export const autoCloseMosaic = (epochs: number) => closeMosaicEpochs(10, epochs);
/** Default image size: uniform dataset side < 640 rounded up to a multiple of 32, else 640. */
export function defaultImgsz(sizes: readonly (readonly [number, number])[] | null): number {
  const first = sizes?.[0];
  if (!sizes || !first || sizes.some(([w, h]) => w !== first[0] || h !== first[1])) return 640;
  const side = Math.ceil(Math.max(first[0], first[1]) / 32) * 32;
  return side >= 64 && side < 640 ? side : 640;
}
/** Serializes estimate-relevant fields of `config` (omitting `name`). */
export const estimateKey = ({ name: _name, ...rest }: TrainConfig): string => JSON.stringify(rest);
const nameFlag = (name: string) => (name.startsWith('-') ? quote(`--name=${name}`) : `--name ${quote(name)}`);

/** Updates `--name` inside a server-built CLI command when the user edits Run name without re-requesting an estimate. */
export function withServerCliName(cli: string, sentName: string, currentName: string): string {
  const want = currentName.trim(), sent = sentName.trim();
  if (want === sent) return cli;
  const oldFlag = sent ? nameFlag(sent) : null, newFlag = want ? nameFlag(want) : '';
  if (oldFlag) {
    const idx = cli.lastIndexOf(oldFlag);
    if (idx !== -1 && (idx === 0 || cli[idx - 1] === ' ') && (idx + oldFlag.length === cli.length || cli[idx + oldFlag.length] === ' '))
      return [cli.slice(0, idx).trimEnd(), newFlag, cli.slice(idx + oldFlag.length).trimStart()].filter(Boolean).join(' ');
  }
  return newFlag ? `${cli} ${newFlag}` : cli;
}

/** Debounced `POST /api/runs/estimate` controller; asks immediately on first run and 300 ms after subsequent edits. */
export function serverEstimate(config: ReadSignal<TrainConfig>, estKey: ReadSignal<string>, possible: () => boolean, ampRefusal: Signal<{ device: string; message: string } | null>) {
  const served = signal<{ key: string; est: RunEstimate; name: string } | null>(null), estimating = signal(false);
  let asked = false, estSeq = 0;
  effect(() => {
    const key = estKey.get(), canAsk = possible(), c = untrack(() => config.get()), body = withoutInexactSeed({ ...c, name: c.name || 'estimate' }), seq = ++estSeq;
    if (!canAsk) return (served.set(null), estimating.set(false));
    if (untrack(() => served.get()?.key) === key) return estimating.set(false);
    const ctrl = new AbortController();
    estimating.set(true);
    const t = setTimeout(() => {
      asked = true;
      hub.api.estimateRun(body, ctrl.signal).then(
        (e) => { if (!ctrl.signal.aborted && seq === estSeq) { served.set({ key, est: e, name: body.name }); estimating.set(false); ampRefusal.set(null); } },
        (err) => {
          if (ctrl.signal.aborted || seq !== estSeq) return;
          served.set(null); estimating.set(false);
          ampRefusal.set(err instanceof ApiError && err.code === 'not_supported' && body.amp && !body.compute ? { device: body.device, message: err.message } : null);
        },
      );
    }, asked ? 300 : 0);
    return () => { clearTimeout(t); ctrl.abort(); };
  });
  return { served, estimating };
}

/** Approximate byte size formatted with user's unit preference. */
export const roughBytes = (b: number) => `~${bytes(b, prefs.units)}`;

/** Resolves the Summary's shown estimate: server estimate when present, else local reference figures. */
export function shownEstimate(served: { key: string; est: RunEstimate } | null, est: Estimate, onCloud: boolean, refMachine: boolean, onCpu: boolean, canEstimate: boolean, estimating: boolean): Shown {
  const r = served?.est;
  if (r) {
    return {
      lo: r.est_total_s_low, hi: r.est_total_s_high, vram: r.est_peak_vram_bytes ?? 0, vramMeasured: r.vram_source === 'measured',
      basis: onCloud ? 'The reference machine’s speed' : basisLine(r), rough: r.confidence === 'low',
      how: onCloud ? sentence(r.basis.note) : confidenceLine(r), phases: r.phases,
      val: { images: r.val_images, rate: r.val_imgs_per_s, reference: r.basis.source === 'measured' && r.val_source === 'reference' },
      startup: r.startup_s, updated: r.basis.source === 'measured' && r.basis.updated ? updatedWords(r.basis) : null,
    };
  }
  return {
    lo: est.lowSeconds, hi: est.highSeconds, vram: est.vramBytes, vramMeasured: false, basis: referenceBasis(refMachine, onCpu), rough: true,
    how: !canEstimate ? `Estimated from ${referenceSource(onCpu)}, scaled to these settings: this server does not estimate runs.`
      : estimating ? "Loading this server's estimate." : `Estimated from ${referenceSource(onCpu)}, scaled to these settings: this server could not estimate them.`,
    phases: est.phases, val: { images: est.valImages, rate: est.valImgsPerS, reference: false }, startup: est.startupS, updated: null,
  };
}

/** Effective close-mosaic epochs (server's value when current, else trainer's half-run cap). */
export function closeMosaicShown(errors: FormErrors, served: { key: string; est: RunEstimate } | null, estKey: string, augment: Augment, epochs: number): number | null {
  if (errors.close || errors.epochs) return null;
  const n = served?.key === estKey ? served.est.close_mosaic : undefined;
  return typeof n === 'number' && Number.isFinite(n) ? n : closeMosaicEpochs(augment.close_mosaic, epochs);
}

/** Estimated USD cost range for a billed cloud run, else null. */
export function cloudCostOf(onCloud: boolean, cloudPick: CloudPick, served: { key: string; est: RunEstimate } | null, shown: Shown): { lo: number; hi: number } | null {
  const price = onCloud ? (cloudPick.offer.get()?.price_per_hour ?? null) : null;
  if (price === null) return null;
  const c = served?.est.cost;
  return c ? { lo: c.est_usd_low, hi: c.est_usd_high } : { lo: (price * shown.lo) / 3600, hi: (price * shown.hi) / 3600 };
}

/** Builds the Summary's clickable review rows. */
export function reviewRows(i: ReviewRowsInput): ReviewRow[] {
  const offer = i.cloudPick.offer.get(), retries = i.cloudPick.preemptRetries.get();
  const swarm = i.onCloud && (i.cloudPick.width ?? 1) > 1;
  const showPreempt = i.onCloud && i.cloudPick.provisions && !!i.spotResumeOn && (!!i.errors.preempt || (retries !== null && retries !== DEFAULT_MAX_PREEMPT_RETRIES));
  const invalidRow = (key: Jump, label: string, bad: string | null): ReviewRow[] => (bad ? [{ key, label, value: 'Invalid', warn: true }] : []);
  return [
    { key: 'data', label: 'Data', value: i.dataset ? `${i.dataset.name} · ${compact(i.dataset.splits.train)} ${i.dataset.splits.train === 1 ? 'image' : 'images'}` : '—', warn: !!i.errors.dataset },
    { key: 'model', label: 'Model', value: i.arch },
    { key: 'epochs', label: 'Epochs', value: i.errors.epochs ? '—' : num(i.epochs), warn: !!i.errors.epochs },
    { key: 'batch', label: swarm ? 'Batch per GPU' : 'Batch', value: String(i.batchN) },
    { key: 'imgsz', label: 'Image size', value: `${i.imgszN} px` },
    i.onCloud
      ? { key: 'runon', label: 'Runs on', value: offer ? `${i.cloudPick.provider} · ${deviceName(offer.gpu)}` : i.cloudPick.provider, warn: !!i.errors.runon || !!i.errors.offer }
      : { key: 'device', label: 'Device', value: i.deviceLabel, warn: !!i.deviceMsg },
    ...(i.onCloud && (swarm || i.errors.swarm) ? [{ key: 'swarm' as const, label: 'GPU swarm', value: i.errors.swarm ? 'Invalid' : `${i.cloudPick.width} paid runtimes`, warn: !!i.errors.swarm }] : []),
    ...invalidRow('hours', 'Stop after', i.onCloud ? i.errors.hours : null),
    ...(showPreempt ? [{ key: 'preempt' as const, label: swarm ? 'Swarm retries' : 'Spot auto-resume', value: i.errors.preempt ? 'Invalid' : retries === 0 ? 'Off' : `${retries} ${retries === 1 ? 'retry' : 'retries'}`, warn: !!i.errors.preempt }] : []),
    ...(i.caps || i.onCloud ? [{ key: 'amp' as const, label: 'Mixed precision', value: i.ampOn ? 'On' : 'Off', warn: !!i.errors.amp }] : []),
    { key: 'weights', label: 'Start from', value: i.weights === 'none' ? FROM_SCRATCH : (i.picked?.name ?? i.weights), mono: i.weights !== 'none' && !i.picked, warn: !!i.errors.weights },
    ...(i.optimizer !== 'auto' ? [{ key: 'opt' as const, label: 'Optimizer', value: optimizerLabel(i.optimizer) }] : []),
    ...invalidRow('lr0', 'Learning rate', i.errors.lr0),
    ...invalidRow('seed', 'Seed', i.errors.seed),
    ...invalidRow('close', 'Close mosaic', i.errors.close),
    ...(i.e2e ? [{ key: 'head' as const, label: 'Head', value: HEAD_LABEL.o2o }] : []),
  ];
}

/** Local runs ahead of a new run, or null when it starts immediately (or runs in the cloud). */
export function aheadOf(runs: readonly Run[] | undefined, onCloud: boolean): Ahead | null {
  if (onCloud || !runs) return null;
  const local = runs.filter((r) => !r.cloud && !r.config.compute);
  const training = local.find((r) => r.status === 'running' || r.status === 'stopping' || (r.status === 'queued' && r.queue_position == null)) ?? null;
  const waiting = local.filter((r) => r.status === 'queued' && r.queue_position != null).length;
  return training || waiting ? { training, waiting, position: waiting + 1 } : null;
}

/** Summary line describing what a queued run will wait behind. */
export function aheadLine(a: Ahead): string {
  const now = a.training ? `${a.training.name} is ${a.training.status === 'queued' ? 'starting' : 'training'}` : 'Another run is starting';
  const left = a.training ? settledEta(a.training) : null, ends = left !== null ? ` (it ends in about ${eta(left)})` : '';
  return a.waiting === 0 ? `${now}: this run waits in the queue and starts when it ends${ends}.` : `${now} and ${a.waiting} ${a.waiting === 1 ? 'run waits' : 'runs wait'}: this run will be ${ordinal(a.position)} in the queue${ends}.`;
}

/** Success toast title and queue place after Start. */
export function startedToast(run: Run, before: Ahead | null): { title: string; place: string | null } {
  const pos = run.queue_position;
  return pos != null && (pos > 1 || !!before?.training) ? { title: `Queued ${run.name}`, place: queuePlace(pos) } : { title: `Started ${run.name}`, place: null };
}

/** Whether a model came from FOLO's published catalog. */
export const isPublished = (m: Model) => m.source === 'published';

/** Resolves each model's dataset/split score context from loaded runs and datasets. */
export function scoreContextOf(runs: Resource<Run[]>, datasets: Resource<Dataset[]>) {
  const runById = new Map<string, Run>((runs.data ?? []).map((r) => [r.id, r])), dsById = new Map<string, Dataset>((datasets.data ?? []).map((d) => [d.id, d]));
  return (m: Model) => scoreContext(m, runById, dsById);
}

/** Trained checkpoints of other model sizes grouped by architecture. */
export const otherSizeChoices = (models: readonly Model[], arch: Arch, scoreCtx: (m: Model) => ScoreContext): ModelChoice<Model>[] =>
  arches.filter((a) => a.arch !== arch).flatMap((a) => modelChoices(models.filter((m) => m.arch === a.arch), scoreCtx).map((c) => ({ ...c, group: `${a.arch}: switches the size` })));

/** Hint line under Start from, including class-mismatch transfer note when classes differ. */
export function startHintOf(picked: Model | undefined, scoreCtx: (m: Model) => ScoreContext, arch?: Arch, mine = 0, others: readonly Model[] = [], dataset?: Pick<Dataset, 'name' | 'classes'>): string {
  if (!picked && !mine && others.length) {
    const sizes = [...new Set(others.map((m) => m.arch))];
    const what = sizes.length === 1 ? `${others.length} trained ${sizes[0]} ${others.length === 1 ? 'model is' : 'models are'}` : `${others.length} trained models of other sizes are`;
    return `No trained ${arch} models yet. ${what} in the list: picking one switches the size.`;
  }
  if (!picked) return 'Fine-tuning from a trained model converges much faster.';
  const what = isPublished(picked) ? publishedSummary(picked) : scoreMeta(picked.metrics?.map50_95, scoreCtx(picked)) || 'Fine-tuning from a trained model converges much faster.';
  const same = !dataset || !picked.classes.length || (picked.classes.length === dataset.classes.length && picked.classes.every((c, i) => c === dataset.classes[i]));
  return same ? what : `${what.replace(/\.$/, '')}. Its classes are not ${dataset.name}'s: the class outputs start fresh, other weights are kept where their shapes match.`;
}
