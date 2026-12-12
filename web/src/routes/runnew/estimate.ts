// Training architecture specs, local/server estimation, schedule/short-run math, summary derivations, queue wording, and weight hints.
import { effect, signal, untrack, type ReadSignal, type Signal } from 'fw';
import { ApiError, hub } from '$lib/api/index';
import { closeMosaicEpochs, settledEta } from '$lib/api/progress';
import { ordinal, queuePlace } from '$lib/api/queue';
import type { Resource } from '$lib/api/resource';
import type { Arch, ArchFamily, Augment, Capabilities, Dataset, EstimatePhase, Model, Optimizer, Run, RunEstimate, TrainConfig } from '$lib/api/types';
import { e2eMs } from '$lib/benchmarks';
import { DEFAULT_MAX_PREEMPT_RETRIES } from '$lib/cloud';
import { bytes, compact, deviceName, eta, num, sentence } from '$lib/format';
import { FROM_SCRATCH } from '$lib/lineage';
import { prefs } from '$lib/prefs';
import { publishedSummary } from '$lib/published';
import { archSpec, REF_STARTUP_S, referenceRates, referenceSource, referenceSpread, referenceVram } from '$lib/reference';
import { modelChoices, scoreContext, scoreMeta, type ModelChoice, type ScoreContext } from '$lib/scoreSummary';
import { withoutInexactSeed } from '$lib/seed';
import { basisLine, confidenceLine, referenceBasis, updatedWords } from '$lib/throughput';
import { quote } from '$lib/trainCli';
import { HEAD_LABEL, optimizerLabel } from '../run/resolved';
import type { FormErrors, Jump } from './draft';
import type { CloudPick } from './state';

export { oomScale } from '$lib/oom';
export { closeMosaicEpochs };

export interface ArchRow { arch: Arch; family: ArchFamily; size: string; params: number; flops: number; ms?: number; note: string; }
export interface EstimateOptions { valImages?: number; closeEpochs?: number; sameMachine?: boolean; }
export interface Warmup { stepsPerEpoch: number; accumulate: number; steps: number; warmup: number; }
export interface ShortRun extends Warmup { scratch: boolean; warmupHeavy: boolean; epochs: number; }
export interface Estimate {
  stepsPerEpoch: number; imgsPerS: number; epochSeconds: number; totalSeconds: number; lowSeconds: number; highSeconds: number;
  vramBytes: number; phases: { phase: 'mosaic' | 'close_mosaic'; epochs: number; train_imgs_per_s: number; epoch_s: number }[];
  valImages: number; valImgsPerS: number; startupS: number;
}
export interface Shown {
  lo: number; hi: number; vram: number; vramMeasured: boolean; basis: string; rough: boolean; how: string;
  phases: Pick<EstimatePhase, 'phase' | 'epochs' | 'train_imgs_per_s' | 'epoch_s'>[];
  val: { images: number; rate: number; reference: boolean }; startup: number; updated: string | null;
}
export interface ReviewRow { key: Jump; label: string; value: string; mono?: boolean; warn?: boolean; }
export interface ReviewRowsInput {
  dataset: Dataset | undefined; errors: FormErrors; arch: string; epochs: number; batchN: number; imgszN: number;
  onCloud: boolean; cloudPick: Pick<CloudPick, 'provider' | 'provisions' | 'offer' | 'preemptRetries'> & { width?: number };
  deviceLabel: string; deviceMsg: string | null; caps: Capabilities | undefined; ampOn: boolean;
  weights: string; picked: Model | undefined; optimizer: Optimizer; e2e: boolean; spotResumeOn?: boolean;
}
export interface Ahead { training: Run | null; waiting: number; position: number; }

const row = (arch: Arch, family: ArchFamily, size: string, note: string, ms?: number): ArchRow => ({
  arch, family, size, params: archSpec[arch].params, flops: archSpec[arch].gflops, ...(ms !== undefined ? { ms } : {}), note,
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

const NOMINAL_BATCH = 64;
export const WARMUP_EPOCHS = 3, SHORT_RUN_STEPS = 200;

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

const formatNameFlag = (name: string) => (name.startsWith('-') ? quote(`--name=${name}`) : `--name ${quote(name)}`);

/** Updates `--name` inside a server-built CLI command when the user edits Run name without re-requesting an estimate. */
export function withServerCliName(cli: string, sentName: string, currentName: string): string {
  const want = currentName.trim(), sent = sentName.trim();
  if (want === sent) return cli;
  const oldFlag = sent ? formatNameFlag(sent) : null, newFlag = want ? formatNameFlag(want) : '';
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
    if (!canAsk) { served.set(null); estimating.set(false); return; }
    if (untrack(() => served.get()?.key) === key) { estimating.set(false); return; }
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
