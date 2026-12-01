// Summary derivation, queue status wording, and Start-from weights hints for New run.
import { settledEta } from '$lib/api/progress';
import { ordinal, queuePlace } from '$lib/api/queue';
import type { Resource } from '$lib/api/resource';
import type { Arch, Augment, Capabilities, Dataset, EstimatePhase, Model, Optimizer, Run, RunEstimate } from '$lib/api/types';
import { DEFAULT_MAX_PREEMPT_RETRIES } from '$lib/cloud';
import { bytes, compact, deviceName, eta, num, sentence } from '$lib/format';
import { FROM_SCRATCH } from '$lib/lineage';
import { prefs } from '$lib/prefs';
import { publishedSummary } from '$lib/published';
import { referenceSource } from '$lib/reference';
import { modelChoices, scoreContext, scoreMeta, type ModelChoice, type ScoreContext } from '$lib/scoreSummary';
import { basisLine, confidenceLine, referenceBasis, updatedWords } from '$lib/throughput';
import { HEAD_LABEL, optimizerLabel } from '../run/resolved';
import type { CloudPick } from './cloudPick';
import { arches, closeMosaicEpochs, type Estimate } from './estimate';
import type { FormErrors, Jump } from './validation';

/** Approximate byte size formatted with user's unit preference. */
export const roughBytes = (b: number) => `~${bytes(b, prefs.units)}`;

/** Estimate displayed by the Summary rail, phone sheet, and bottom dock. */
export interface Shown {
  lo: number;
  hi: number;
  vram: number;
  vramMeasured: boolean;
  basis: string;
  rough: boolean;
  how: string;
  phases: Pick<EstimatePhase, 'phase' | 'epochs' | 'train_imgs_per_s' | 'epoch_s'>[];
  val: { images: number; rate: number; reference: boolean };
  startup: number;
  updated: string | null;
}

/** Resolves the Summary's shown estimate: server estimate when present, else local reference figures. */
export function shownEstimate(
  served: { key: string; est: RunEstimate } | null,
  est: Estimate,
  onCloud: boolean,
  refMachine: boolean,
  onCpu: boolean,
  canEstimate: boolean,
  estimating: boolean,
): Shown {
  const r = served?.est;
  if (r) {
    return {
      lo: r.est_total_s_low,
      hi: r.est_total_s_high,
      vram: r.est_peak_vram_bytes ?? 0,
      vramMeasured: r.vram_source === 'measured',
      basis: onCloud ? 'The reference machine’s speed' : basisLine(r),
      rough: r.confidence === 'low',
      how: onCloud ? sentence(r.basis.note) : confidenceLine(r),
      phases: r.phases,
      val: { images: r.val_images, rate: r.val_imgs_per_s, reference: r.basis.source === 'measured' && r.val_source === 'reference' },
      startup: r.startup_s,
      updated: r.basis.source === 'measured' && r.basis.updated ? updatedWords(r.basis) : null,
    };
  }
  return {
    lo: est.lowSeconds,
    hi: est.highSeconds,
    vram: est.vramBytes,
    vramMeasured: false,
    basis: referenceBasis(refMachine, onCpu),
    rough: true,
    how: !canEstimate
      ? `Estimated from ${referenceSource(onCpu)}, scaled to these settings: this server does not estimate runs.`
      : estimating
        ? "Loading this server's estimate."
        : `Estimated from ${referenceSource(onCpu)}, scaled to these settings: this server could not estimate them.`,
    phases: est.phases,
    val: { images: est.valImages, rate: est.valImgsPerS, reference: false },
    startup: est.startupS,
    updated: null,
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

export interface ReviewRow {
  key: Jump;
  label: string;
  value: string;
  mono?: boolean;
  warn?: boolean;
}

export interface ReviewRowsInput {
  dataset: Dataset | undefined;
  errors: FormErrors;
  arch: string;
  epochs: number;
  batchN: number;
  imgszN: number;
  onCloud: boolean;
  cloudPick: Pick<CloudPick, 'provider' | 'provisions' | 'offer' | 'preemptRetries'>;
  deviceLabel: string;
  deviceMsg: string | null;
  caps: Capabilities | undefined;
  ampOn: boolean;
  weights: string;
  picked: Model | undefined;
  optimizer: Optimizer;
  e2e: boolean;
  spotResumeOn?: boolean;
}

/** Builds the Summary's clickable review rows. */
export function reviewRows(i: ReviewRowsInput): ReviewRow[] {
  const offer = i.cloudPick.offer.get();
  const retries = i.cloudPick.preemptRetries.get();
  const showPreempt = i.onCloud && i.cloudPick.provisions && !!i.spotResumeOn && (!!i.errors.preempt || (retries !== null && retries !== DEFAULT_MAX_PREEMPT_RETRIES));
  const invalidRow = (key: Jump, label: string, bad: string | null): ReviewRow[] => (bad ? [{ key, label, value: 'Invalid', warn: true }] : []);
  return [
    { key: 'data', label: 'Data', value: i.dataset ? `${i.dataset.name} · ${compact(i.dataset.splits.train)} ${i.dataset.splits.train === 1 ? 'image' : 'images'}` : '—', warn: !!i.errors.dataset },
    { key: 'model', label: 'Model', value: i.arch },
    { key: 'epochs', label: 'Epochs', value: i.errors.epochs ? '—' : num(i.epochs), warn: !!i.errors.epochs },
    { key: 'batch', label: 'Batch', value: String(i.batchN) },
    { key: 'imgsz', label: 'Image size', value: `${i.imgszN} px` },
    i.onCloud
      ? { key: 'runon', label: 'Runs on', value: offer ? `${i.cloudPick.provider} · ${deviceName(offer.gpu)}` : i.cloudPick.provider, warn: !!i.errors.runon || !!i.errors.offer }
      : { key: 'device', label: 'Device', value: i.deviceLabel, warn: !!i.deviceMsg },
    ...invalidRow('hours', 'Stop after', i.onCloud ? i.errors.hours : null),
    ...(showPreempt
      ? [
          {
            key: 'preempt' as const,
            label: 'Spot auto-resume',
            value: i.errors.preempt ? 'Invalid' : retries === 0 ? 'Off' : `${retries} ${retries === 1 ? 'retry' : 'retries'}`,
            warn: !!i.errors.preempt,
          },
        ]
      : []),
    ...(i.caps || i.onCloud ? [{ key: 'amp' as const, label: 'Mixed precision', value: i.ampOn ? 'On' : 'Off', warn: !!i.errors.amp }] : []),
    {
      key: 'weights',
      label: 'Start from',
      value: i.weights === 'none' ? FROM_SCRATCH : (i.picked?.name ?? i.weights),
      mono: i.weights !== 'none' && !i.picked,
      warn: !!i.errors.weights,
    },
    ...(i.optimizer !== 'auto' ? [{ key: 'opt' as const, label: 'Optimizer', value: optimizerLabel(i.optimizer) }] : []),
    ...invalidRow('lr0', 'Learning rate', i.errors.lr0),
    ...invalidRow('seed', 'Seed', i.errors.seed),
    ...invalidRow('close', 'Close mosaic', i.errors.close),
    ...(i.e2e ? [{ key: 'head' as const, label: 'Head', value: HEAD_LABEL.o2o }] : []),
  ];
}

// ---------- queue status ----------

export interface Ahead {
  training: Run | null;
  waiting: number;
  position: number;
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
  const left = a.training ? settledEta(a.training) : null;
  const ends = left !== null ? ` (it ends in about ${eta(left)})` : '';
  if (a.waiting === 0) return `${now}: this run waits in the queue and starts when it ends${ends}.`;
  return `${now} and ${a.waiting} ${a.waiting === 1 ? 'run waits' : 'runs wait'}: this run will be ${ordinal(a.position)} in the queue${ends}.`;
}

/** Success toast title and queue place after Start. */
export function startedToast(run: Run, before: Ahead | null): { title: string; place: string | null } {
  const pos = run.queue_position;
  const waits = pos != null && (pos > 1 || !!before?.training);
  return waits ? { title: `Queued ${run.name}`, place: queuePlace(pos) } : { title: `Started ${run.name}`, place: null };
}

// ---------- start weights ----------

export const isPublished = (m: Model) => m.source === 'published';

/** Resolves each model's dataset/split score context from loaded runs and datasets. */
export function scoreContextOf(runs: Resource<Run[]>, datasets: Resource<Dataset[]>) {
  const runById = new Map<string, Run>((runs.data ?? []).map((r) => [r.id, r]));
  const dsById = new Map<string, Dataset>((datasets.data ?? []).map((d) => [d.id, d]));
  return (m: Model) => scoreContext(m, runById, dsById);
}

/** Trained checkpoints of other model sizes grouped by architecture. */
export function otherSizeChoices(models: readonly Model[], arch: Arch, scoreCtx: (m: Model) => ScoreContext): ModelChoice<Model>[] {
  return arches
    .filter((a) => a.arch !== arch)
    .flatMap((a) => modelChoices(models.filter((m) => m.arch === a.arch), scoreCtx).map((c) => ({ ...c, group: `${a.arch}: switches the size` })));
}

/** Hint line under Start from, including class-mismatch transfer note when classes differ. */
export function startHintOf(
  picked: Model | undefined,
  scoreCtx: (m: Model) => ScoreContext,
  arch?: Arch,
  mine = 0,
  others: readonly Model[] = [],
  dataset?: Pick<Dataset, 'name' | 'classes'>,
): string {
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
