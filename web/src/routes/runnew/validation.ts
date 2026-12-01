// Form field rules, validation, error navigation (`landOn`), and device/AMP/name/dataset helpers for New run.
import { effect, signal, type Signal } from 'fw';
import type { Resource } from '$lib/api/resource';
import type { Arch, Augment, Capabilities, Dataset, Model, SystemInfo } from '$lib/api/types';
import { isFolo2Arch } from '$lib/arch';
import { deviceName, num } from '$lib/format';
import { COPIED_SEED_ERROR, exactSeed, seedError } from '$lib/seed';
import type { ListedDataset } from '../datasets/problem';
import { VULKAN } from '../settings/capabilities';
import type { CloudField } from './cloudPick';

// ---------- run name ----------

/** Longest run name accepted by `POST /api/runs`. */
export const MAX_RUN_NAME = 64;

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

// ---------- device ----------

export interface DeviceError {
  device: string;
  gone: boolean;
  detail: string;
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

// ---------- mixed precision ----------

export type AmpBlock = { why: string; shell?: string; command?: string; raw?: string };

/** Reason mixed precision cannot be enabled on `device`, plus how to enable it; null when available. */
export function ampBlockOf(caps: Capabilities | undefined, device: string, onCloud: boolean, system: SystemInfo | undefined): AmpBlock | null {
  if (!caps || onCloud) return null;
  if (device === 'cpu') return { why: 'The CPU has no tensor cores. Pick a GPU to train in mixed precision.' };
  if (device === 'auto' && caps.device === 'cpu') return { why: 'This server has no usable GPU, so runs train on the CPU in f32.' };
  if (caps.amp.available || (device !== 'auto' && device !== caps.device)) return null;
  const raw = caps.amp.reason ?? caps.tensor_cores.reason ?? undefined;
  const t = caps.tensor_cores;
  if (t.available && !t.enabled) {
    if (/self-test/i.test(t.reason ?? '')) return { why: "The server's tensor-core self-test failed. Train in f32 on this GPU.", raw };
    return { why: 'Tensor cores are off on this server; restart it with them on:', command: 'folo serve --tensor-cores', raw };
  }
  if (!t.available) {
    const g = system?.gpus.find((x) => `gpu:${x.ordinal}` === caps.device);
    if (g?.backend === 'dx12' && /nvidia/i.test(g.name) && /\brtx\b/i.test(g.name)) {
      return {
        why: 'DirectX 12 does not reach this GPU’s tensor cores; restart the server on Vulkan.',
        shell: 'PowerShell',
        command: `${VULKAN} --tensor-cores`,
        raw,
      };
    }
    return { why: 'This GPU has no tensor cores FOLO can use. Train in f32 on this GPU.', raw };
  }
  return { why: 'Not available on this server. Train in f32 on this GPU.', raw };
}

// ---------- dataset split & form errors ----------

/** Polite note under the dataset picker when a dataset has train images but no val split. */
export function noValNote(d: Pick<Dataset, 'splits'> | undefined): string | null {
  if (!d || !(d.splits.train > 0) || d.splits.val > 0) return null;
  return 'No validation images: each epoch is scored on the training images, so its mAP shows fit to them, not accuracy on new images. Add a val split for a held-out score.';
}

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

/** Target control key for review rows and error jumps. */
export type Jump = 'name' | 'data' | 'model' | 'epochs' | 'batch' | 'imgsz' | 'device' | 'amp' | 'weights' | 'opt' | 'lr0' | 'seed' | 'head' | 'close' | 'runon' | 'offer' | 'hours' | 'preempt';

export type FormErrors = Record<'name' | 'epochs' | 'lr0' | 'seed' | 'close' | 'dataset' | 'weights' | 'device' | 'amp' | 'runon' | 'offer' | 'hours' | 'preempt', string | null>;

export const FIELD: Record<keyof FormErrors, string> = {
  name: 'Run name',
  epochs: 'Epochs',
  lr0: 'Learning rate',
  seed: 'Seed',
  close: 'Close mosaic',
  dataset: 'Dataset',
  weights: 'Start from',
  device: 'Device',
  amp: 'Mixed precision',
  runon: 'Run on',
  offer: 'GPU',
  hours: 'Stop after',
  preempt: 'Spot auto-resume',
};

export const JUMP: Record<keyof FormErrors, Jump> = {
  name: 'name',
  epochs: 'epochs',
  lr0: 'lr0',
  seed: 'seed',
  close: 'close',
  dataset: 'data',
  weights: 'weights',
  device: 'device',
  amp: 'amp',
  runon: 'runon',
  offer: 'offer',
  hours: 'hours',
  preempt: 'preempt',
};

/** Accepts only finite integers within `[lo, hi]`. */
export const isInt = (v: unknown, lo: number, hi: number) => typeof v === 'number' && Number.isInteger(v) && v >= lo && v <= hi;

export interface FormErrorInput {
  name: string;
  epochs: number;
  lr0: number;
  seed: string;
  augment: Augment;
  dataset: ListedDataset | undefined;
  gone: string | null;
  weights: string;
  picked: Model | undefined;
  arch: Arch;
  deviceErr: DeviceError | null;
  onCloud: boolean;
  device: string;
  ampErr: { device: string; message: string } | null;
  ampOn: boolean;
  cloudOn: boolean;
  cloudErrors: Record<CloudField, string | null>;
  spotResumeOn?: boolean;
}

/** Computes every field's validation error in the order Start reports the first. */
export function formErrors(i: FormErrorInput): FormErrors {
  const n = runName(i.name);
  return {
    name: !i.name.trim()
      ? 'Give the run a name.'
      : !n
        ? 'Use letters or digits.'
        : nameLength(n) > MAX_RUN_NAME
          ? `At most ${MAX_RUN_NAME} characters (this one has ${nameLength(n)}).`
          : null,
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
    hours: i.onCloud ? i.cloudErrors.hours : null,
    preempt: i.onCloud && i.spotResumeOn ? i.cloudErrors.preempt : null,
  };
}

/** Tracks when a copied run's seed exceeded JS safe integer precision (`2^53 - 1`). */
export function copiedSeed(seed: Signal<string>, wasOver: boolean) {
  const over = signal(wasOver);
  effect(() => {
    if (seed.get() !== '') over.set(false);
  });
  return {
    over: () => over.get(),
    copy(v: number) {
      seed.set(exactSeed(v) ? String(v) : '');
      over.set(!exactSeed(v));
    },
    errors: (e: FormErrors): FormErrors => (over.get() ? { ...e, seed: COPIED_SEED_ERROR } : e),
  };
}

/** Count of fields currently in error. */
export const errorCount = (errors: FormErrors) => Object.values(errors).filter(Boolean).length;

/** First error named by its field plus how many additional fields need attention. */
export function firstError(errors: FormErrors): { text: string; key: Jump; more: number } | null {
  const bad = Object.entries(errors).filter(([, v]) => !!v) as [keyof FormErrors, string][];
  if (!bad.length) return null;
  const [k, v] = bad[0]!;
  return { text: `${FIELD[k]}: ${v}`, key: JUMP[k], more: bad.length - 1 };
}

/** Resolves the active DOM control for a review row or error jump. */
export function jumpTarget(key: Jump): HTMLElement | null {
  const visible = (el: HTMLElement | null) => (el && el.getClientRects().length ? el : null);
  if (key === 'data') {
    return (
      visible(document.getElementById('dataset-pick')) ??
      document.querySelector<HTMLElement>('input[name="dataset"]:checked') ??
      document.querySelector<HTMLElement>('input[name="dataset"]:not(:disabled)')
    );
  }
  if (key === 'model') {
    return visible(document.querySelector<HTMLElement>('#arch-pick [aria-checked="true"]')) ?? document.querySelector<HTMLElement>('input[name="arch"]:checked');
  }
  if (key === 'batch' || key === 'imgsz') return document.querySelector<HTMLElement>(`#${key} [aria-checked="true"]`);
  return document.getElementById(key);
}

/** Scrolls to and focuses a jump target, marking it with `data-jumped` when `:focus-visible` stays hidden. */
export function landOn(key: Jump) {
  const el = jumpTarget(key);
  if (!el) return;
  const box = el.closest<HTMLElement>('.field, .card, .arch, .ds-pick, .a-pick') ?? el;
  const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
  box.scrollIntoView({ block: 'center', behavior: reduce ? 'auto' : 'smooth' });
  el.focus({ preventScroll: true, focusVisible: true } as FocusOptions);
  if (el.matches(':focus-visible')) return;
  box.dataset.jumped = '';
  el.addEventListener('blur', () => delete box.dataset.jumped, { once: true });
}
