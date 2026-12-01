// Training architecture specs, local reference estimation, schedule/short-run math, and debounced server estimates.
import { effect, signal, untrack, type ReadSignal, type Signal } from 'fw';
import { ApiError, hub } from '$lib/api/index';
import { closeMosaicEpochs } from '$lib/api/progress';
import type { Arch, ArchFamily, RunEstimate, TrainConfig } from '$lib/api/types';
import { e2eMs } from '$lib/benchmarks';
import { archSpec, REF_STARTUP_S, referenceRates, referenceSpread, referenceVram } from '$lib/reference';
import { withoutInexactSeed } from '$lib/seed';
import { quote } from '$lib/trainCli';

export { oomScale } from '$lib/oom';
export { closeMosaicEpochs };

export interface ArchRow {
  arch: Arch;
  family: ArchFamily;
  size: string;
  params: number;
  flops: number;
  ms?: number;
  note: string;
}

const row = (arch: Arch, family: ArchFamily, size: string, note: string, ms?: number): ArchRow => ({
  arch,
  family,
  size,
  params: archSpec[arch].params,
  flops: archSpec[arch].gflops,
  ...(ms !== undefined ? { ms } : {}),
  note,
});

export const v1Arches: ArchRow[] = [
  row('folo-n', 'folo', 'N', 'Fastest; edge devices, quick tries.', e2eMs['folo-n']),
  row('folo-s', 'folo', 'S', 'The default: fast and accurate.', e2eMs['folo-s']),
  row('folo-m', 'folo', 'M', 'More accuracy on busy scenes.'),
  row('folo-l', 'folo', 'L', 'High accuracy; a strong GPU.'),
  row('folo-x', 'folo', 'X', 'Best accuracy; the most memory.'),
];

export const v2Arches: ArchRow[] = [
  row('folo2-n', 'folo2', 'N', 'v2 nano; SPD stem, fast edge detector.'),
  row('folo2-s', 'folo2', 'S', 'v2 small; stronger small-object recall.'),
  row('folo2-m', 'folo2', 'M', 'v2 medium; high accuracy on busy scenes.'),
  row('folo2-l', 'folo2', 'L', 'v2 large; strong GPU, top precision.'),
  row('folo2-x', 'folo2', 'X', 'v2 extra-large; maximum accuracy.'),
];

export const arches: ArchRow[] = [...v1Arches, ...v2Arches];
export const archesForFamily = (family: ArchFamily): ArchRow[] => (family === 'folo2' ? v2Arches : v1Arches);

/** Measured mixed-precision speed-up against f32 (docs/BENCHMARKS.md). */
export const AMP_SPEEDUP: Partial<Record<Arch, number>> = { 'folo-n': 1.24, 'folo-s': 1.61 };

export interface Estimate {
  stepsPerEpoch: number;
  imgsPerS: number;
  epochSeconds: number;
  totalSeconds: number;
  lowSeconds: number;
  highSeconds: number;
  vramBytes: number;
  phases: { phase: 'mosaic' | 'close_mosaic'; epochs: number; train_imgs_per_s: number; epoch_s: number }[];
  valImages: number;
  valImgsPerS: number;
  startupS: number;
}

export interface EstimateOptions {
  valImages?: number;
  closeEpochs?: number;
  sameMachine?: boolean;
}

/** Local reference training time and VRAM estimate (docs/BENCHMARKS.md). */
export function estimate(arch: Arch, trainImages: number, epochs: number, batch: number, imgsz: number, cpu: boolean, amp = false, opts: EstimateOptions = {}): Estimate {
  const mixed = amp && !cpu;
  const r = referenceRates(arch, imgsz, mixed, cpu);
  const e = Number.isFinite(epochs) && epochs > 0 ? Math.floor(epochs) : 0;
  const close = Math.max(0, Math.min(e, opts.closeEpochs ?? 0));
  const val = (opts.valImages ?? 0) > 0 ? opts.valImages! : trainImages;
  const valS = val / r.val;
  const phases = [
    { phase: 'mosaic' as const, epochs: e - close, train_imgs_per_s: r.mosaic, epoch_s: trainImages / r.mosaic + valS },
    { phase: 'close_mosaic' as const, epochs: close, train_imgs_per_s: r.close, epoch_s: trainImages / r.close + valS },
  ].filter((p) => p.epochs > 0);
  const train = phases.reduce((t, p) => t + p.epochs * p.epoch_s, 0);
  const total = REF_STARTUP_S + train;
  const [lo, hi] = referenceSpread(opts.sameMachine ?? false);
  return {
    stepsPerEpoch: Math.max(1, Math.ceil(trainImages / Math.max(1, batch))),
    imgsPerS: r.mosaic,
    epochSeconds: e > 0 ? train / e : 0,
    totalSeconds: total,
    lowSeconds: total * (1 + lo),
    highSeconds: total * (1 + hi),
    vramBytes: cpu ? 0 : referenceVram(arch, imgsz, batch, mixed),
    phases,
    valImages: val,
    valImgsPerS: r.val,
    startupS: REF_STARTUP_S,
  };
}

const NOMINAL_BATCH = 64;
export const WARMUP_EPOCHS = 3;
export const SHORT_RUN_STEPS = 200;

export interface Warmup {
  stepsPerEpoch: number;
  accumulate: number;
  steps: number;
  warmup: number;
}

export interface ShortRun extends Warmup {
  scratch: boolean;
  warmupHeavy: boolean;
  epochs: number;
}

/** Warmup optimizer iterations (docs/MODEL.md §8.4, `warmup_floor = 0`). */
export function warmupIters(warmupEpochs: number, epochs: number, spe: number): number {
  return warmupEpochs > 0 ? Math.min(Math.round(warmupEpochs * spe), Math.max(epochs - 1, 0) * spe) : 0;
}

/** Trainer accumulation & warmup schedule (docs/MODEL.md §8.3–8.4). */
export function warmup(trainImages: number, epochs: number, batch: number): Warmup {
  const nb = Math.ceil(Math.max(0, trainImages) / Math.max(1, batch));
  const accumulate = Math.max(Math.round(NOMINAL_BATCH / Math.max(1, batch)), 1);
  const spe = Math.ceil(nb / accumulate);
  const e = Math.max(0, Math.floor(epochs));
  return { stepsPerEpoch: spe, accumulate, steps: e * spe, warmup: warmupIters(WARMUP_EPOCHS, e, spe) };
}

/** Trainer short-run warnings (`folo_vision::train::schedule_warnings`); null when neither applies. */
export function shortRun(trainImages: number, epochs: number, batch: number, fromScratch: boolean): ShortRun | null {
  if (!(trainImages > 0) || !Number.isInteger(epochs) || epochs < 1) return null;
  const check = (e: number) => {
    const w = warmup(trainImages, e, batch);
    return { ...w, scratch: fromScratch && w.steps < SHORT_RUN_STEPS, warmupHeavy: w.warmup * 2 > w.steps };
  };
  const now = check(epochs);
  if (!now.scratch && !now.warmupHeavy) return null;
  if (now.scratch) return { ...now, epochs: Math.ceil(SHORT_RUN_STEPS / Math.max(1, now.stepsPerEpoch)) };
  let e = epochs + 1;
  while (e < 100_000) {
    const n = check(e);
    if (!n.scratch && !n.warmupHeavy) break;
    e++;
  }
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
export function estimateKey(config: TrainConfig): string {
  const { name: _name, ...rest } = config;
  return JSON.stringify(rest);
}

const formatNameFlag = (name: string) => (name.startsWith('-') ? quote(`--name=${name}`) : `--name ${quote(name)}`);

/** Updates `--name` inside a server-built CLI command when the user edits Run name without re-requesting an estimate. */
export function withServerCliName(cli: string, sentName: string, currentName: string): string {
  const want = currentName.trim();
  const sent = sentName.trim();
  if (want === sent) return cli;
  const oldFlag = sent ? formatNameFlag(sent) : null;
  const newFlag = want ? formatNameFlag(want) : '';
  if (oldFlag) {
    const idx = cli.lastIndexOf(oldFlag);
    if (idx !== -1 && (idx === 0 || cli[idx - 1] === ' ') && (idx + oldFlag.length === cli.length || cli[idx + oldFlag.length] === ' ')) {
      return [cli.slice(0, idx).trimEnd(), newFlag, cli.slice(idx + oldFlag.length).trimStart()].filter(Boolean).join(' ');
    }
  }
  return newFlag ? `${cli} ${newFlag}` : cli;
}

/** Debounced `POST /api/runs/estimate` controller; asks immediately on first run and 300 ms after subsequent edits. */
export function serverEstimate(
  config: ReadSignal<TrainConfig>,
  estKey: ReadSignal<string>,
  possible: () => boolean,
  ampRefusal: Signal<{ device: string; message: string } | null>,
) {
  const served = signal<{ key: string; est: RunEstimate; name: string } | null>(null);
  const estimating = signal(false);
  let asked = false;
  let estSeq = 0;

  effect(() => {
    const key = estKey.get();
    const canAsk = possible();
    const c = untrack(() => config.get());
    const body = withoutInexactSeed({ ...c, name: c.name || 'estimate' });
    const seq = ++estSeq;
    if (!canAsk) {
      served.set(null);
      estimating.set(false);
      return;
    }
    if (untrack(() => served.get()?.key) === key) {
      estimating.set(false);
      return;
    }
    const ctrl = new AbortController();
    estimating.set(true);
    const t = setTimeout(
      () => {
        asked = true;
        hub.api.estimateRun(body, ctrl.signal).then(
          (e) => {
            if (ctrl.signal.aborted || seq !== estSeq) return;
            served.set({ key, est: e, name: body.name });
            estimating.set(false);
            ampRefusal.set(null);
          },
          (err) => {
            if (ctrl.signal.aborted || seq !== estSeq) return;
            served.set(null);
            estimating.set(false);
            const refused = err instanceof ApiError && err.code === 'not_supported' && body.amp && !body.compute;
            ampRefusal.set(refused ? { device: body.device, message: err.message } : null);
          },
        );
      },
      asked ? 300 : 0,
    );
    return () => {
      clearTimeout(t);
      ctrl.abort();
    };
  });
  return { served, estimating };
}
