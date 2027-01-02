// Run readings, resolved-setting formatters, incremental metric series, reactive `RunModel`, CSV/JSON exports, and checkpoint CLI builders.
import Copy from '$icons/copy';
import Download from '$icons/download';
import FileJson from '$icons/file-json';
import { computed, effect, signal, untrack, type Signal } from 'fw';
import type { AppendLog, LogCursor } from '$lib/api/appendLog';
import { closeMosaicEpochs, etaSettled, heldResults, runProgress, stoppedEarly, trainingSeconds, workerSilent } from '$lib/api/progress';
import type { Dataset, Epoch, LogLine, Model, Optimizer, ResolvedTrain, Run, Step, TrainConfig } from '$lib/api/types';
import { BestPulse, CompleteFocus } from '$lib/charts/bestPulse';
import { holdDomain, logDomain, niceDomain, unitDomain, type Fit, type Held } from '$lib/charts/domain';
import type { Pt } from '$lib/charts/downsample';
import { runHorizon } from '$lib/charts/horizon';
import type { Future, Marker, Series, XMark } from '$lib/charts/LineChart';
import type { Scale, Smoothing } from '$lib/charts/LossOptions';
import type { EvalSource } from '$lib/evaluated';
import { axisMetric, eta, lr as fmtLr, pct } from '$lib/format';
import { prefs } from '$lib/prefs';
import { withoutInexactSeed } from '$lib/seed';
import { copyText, type PageCommand } from '$lib/shell/pageCommands';
import { exportTableCsv, exportTableJson, type CsvCell } from '$lib/tableExport';
import { flagArg, weightsRef } from '$lib/trainCli';
import type { MenuItem } from '$lib/ui/Menu';

// --- Run readings & resolved-setting formatters ---

export interface Setting { value: string; ident?: boolean; note?: string; about?: string; }
const PLAIN_EXP: Record<string, string> = { '⁻': '−', '⁰': '0', '¹': '1', '²': '2', '³': '3', '⁴': '4', '⁵': '5', '⁶': '6', '⁷': '7', '⁸': '8', '⁹': '9' };
const OPTIMIZER: Record<ResolvedTrain['optimizer'], string> = { sgd: 'SGD', adamw: 'AdamW', musgd: 'MuSGD' };
const AUTO_OPTIMIZER_ABOUT = 'MuSGD for every run';
const STATIC_FAILURES: Record<string, string> = {
  training_failed: 'Training diverged or produced no usable batch.', not_supported: 'This machine cannot train with these settings.',
  internal: 'The trainer failed unexpectedly (a bug in FOLO).', cloud_boot_failed: 'The cloud instance never started a usable worker.',
  cloud_sync_failed: 'Copying data to or from the cloud worker failed.', cloud_instance_lost: 'The cloud instance was gone before the run ended.',
};
const pl = (n: number, one: string, many: string) => `${n} ${n === 1 ? one : many}`;

export const HEAD_LABEL = { o2m: 'NMS (one-to-many)', o2o: 'End-to-end (no NMS)' } as const;
export const PRECISION_LABEL = { amp: 'Mixed precision (f16)', f32: 'f32' } as const;
export const LOSS_TERMS: [term: string, means: string][] = [
  ['total', 'box, cls and dfl weighted and added: what training lowers.'],
  ['box', 'box regression: how far predicted boxes are from the true ones.'],
  ['cls', 'classification: how wrong the class scores are.'],
  ['dfl', 'distribution focal: how sharply each box edge is placed.'],
  ['EMA', "smoothing over steps (0.98: about the last 50); a higher value reacts more slowly. The chart's header gives the last raw step beside the smoothed total."],
];

export function mosaicOffText(
  n: number, epochs: number, epoch: number, live: boolean, early = false, ended: 'stopped' | 'failed' | null = null, trained = epoch,
): { cap: string; full: string } {
  const from = epochs - n, last = pl(n, 'epoch', 'epochs'), offFrom = `Mosaic off from epoch ${from + 1}`;
  if (early) return epoch <= from ? { cap: 'Stopped early, before mosaic off', full: `Stopped early at epoch ${epoch}: mosaic was to be off after epoch ${from}` } : { cap: offFrom, full: `${offFrom} until the early stop at epoch ${epoch}` };
  if (ended && !live && epoch < epochs) {
    if (epoch <= from && trained > from + 1e-9) return { cap: offFrom, full: `${offFrom} until the run ${ended} part-way through epoch ${Math.ceil(trained - 1e-9)}` };
    if (epoch <= from) { const how = ended === 'failed' ? 'Failed' : 'Stopped'; return { cap: `${how} before mosaic off`, full: `${how} after ${epoch} finished ${epoch === 1 ? 'epoch' : 'epochs'}: mosaic was to be off after epoch ${from}` }; }
    return { cap: offFrom, full: `${offFrom} until the run ${ended} after epoch ${epoch}` };
  }
  if (epoch < from) return { cap: `Mosaic off after epoch ${from}`, full: `Mosaic off after epoch ${from}: the last ${last} train without mosaic` };
  if (live) { const final = n === 1 ? 'final epoch' : `final ${n} epochs`; return { cap: `Mosaic off · ${final}`, full: `Mosaic off now: the ${final} train without mosaic` }; }
  return { cap: `Last ${last}: mosaic off`, full: `Last ${last}: mosaic off` };
}
export function lrParts(v: number | null | undefined): { value: string; unit?: string; exp?: string } {
  const [m, e] = fmtLr(v).split(' × ');
  return e ? { value: m!, unit: `× ${e}`, exp: [...e.slice(2)].map((c) => PLAIN_EXP[c] ?? c).join('') } : { value: m! };
}
export function stepEpoch(status: string, observed: number, finished: number): string {
  const n = Math.max(1, Math.ceil(observed - 1e-9));
  return `ep ${n}${status !== 'running' && status !== 'queued' && n > finished ? ' (partial)' : ''}`;
}
export const epochsDone = (status: string, epoch: number): number => (status === 'completed' || status === 'stopped' ? epoch : Math.max(0, epoch - 1));
export function scoreDelta(now: number, prev: number): string {
  const d = Math.round((now - prev) * 1000) / 1000;
  return d === 0 ? 'no change' : `${d > 0 ? '▲' : '▼'} ${Math.abs(d).toFixed(3)}`;
}
export function failedEpoch(run: Pick<Run, 'epoch' | 'step' | 'steps_per_epoch'>): number | null {
  const e = Math.max(run.epoch, run.steps_per_epoch > 0 && run.step > 0 ? Math.ceil(run.step / run.steps_per_epoch) : 0);
  return e > 0 ? e : null;
}
export const failedTitle = (run: Pick<Run, 'epoch' | 'step' | 'steps_per_epoch'>): string => {
  const e = failedEpoch(run);
  return e === null ? 'Failed before training started' : `Failed in epoch ${e}`;
};
export function failureSummary(code: string | undefined, dataset: string, trained = true): string | null {
  if (!code) return null;
  if (code === 'data_error') return trained ? `Files of dataset ${dataset} went missing or changed during training.` : `The files of dataset ${dataset} are missing or could not be read.`;
  if (code === 'io_error') return trained ? 'Reading or writing a file failed during training.' : 'Reading or writing a file failed.';
  return STATIC_FAILURES[code] ?? null;
}
export function goneEvalOn(name: string | null, logs: readonly LogLine[]): EvalSource {
  const onTrain = logs.some((l) => l.level === 'warn' && l.message.startsWith('the dataset has no validation images'));
  return { datasetId: null, datasetName: name, split: onTrain ? 'train' : 'val', fallback: onTrain ? { requested: 'val', reason: 'empty_split', message: `${name ?? 'the dataset'} has no validation images` } : null };
}

export const optimizerLabel = (o: Optimizer | ResolvedTrain['optimizer']): string => (o === 'auto' ? `Auto (${AUTO_OPTIMIZER_ABOUT})` : OPTIMIZER[o]);
export const optimizerSetting = (config: TrainConfig, resolved: ResolvedTrain | null | undefined): Setting =>
  !resolved ? (config.optimizer === 'auto' ? { value: 'Auto', about: AUTO_OPTIMIZER_ABOUT } : { value: optimizerLabel(config.optimizer) }) : { value: optimizerLabel(resolved.optimizer), note: config.optimizer === 'auto' ? '(auto)' : undefined };
export const lrSetting = (config: TrainConfig, resolved: ResolvedTrain | null | undefined): Setting =>
  !resolved || resolved.lr0 === config.lr0 ? { value: String(resolved?.lr0 ?? config.lr0) } : { value: String(resolved.lr0), note: `(requested ${config.lr0})` };
export const batchSetting = (config: TrainConfig, resolved: ResolvedTrain | null | undefined): Setting => ({ value: String(resolved?.batch ?? config.batch) });
export const accumulationText = (accumulate: number, batch: number): string => `${pl(accumulate, 'batch', 'batches')} per optimizer step · effective batch ${accumulate * batch}`;
export const effectiveBatchSetting = (resolved: ResolvedTrain): Setting =>
  resolved.accumulate > 1 ? { value: String(resolved.accumulate * resolved.batch), note: `(${resolved.accumulate} × ${resolved.batch})` } : { value: String(resolved.batch) };
export function warmupEpochs(resolved: ResolvedTrain): number {
  const epochs = resolved.warmup_iters / Math.max(1, resolved.optimizer_steps_per_epoch);
  return Number(epochs.toFixed(epochs < 10 ? 1 : 0));
}
export const warmupSetting = (resolved: ResolvedTrain): Setting =>
  resolved.warmup_iters <= 0 ? { value: 'None' } : { value: pl(resolved.warmup_iters, 'optimizer step', 'optimizer steps'), note: `(${pl(warmupEpochs(resolved), 'epoch', 'epochs')})` };
export const decaySetting = (resolved: ResolvedTrain): Setting => ({ value: `${resolved.cos_lr ? 'Cosine' : 'Linear'} to ${pct(resolved.lrf, resolved.lrf < 0.01 ? 1 : 0)}` });
export const momentumSetting = (resolved: ResolvedTrain): [label: string, Setting] =>
  resolved.betas ? ['Betas', { value: resolved.betas.join(' · ') }] : ['Momentum', { value: String(resolved.momentum) }];
export function emaSetting(resolved: ResolvedTrain): Setting | null {
  const d = resolved.ema_decay;
  if (typeof d !== 'number' || !(d < 1)) return null;
  const w = 1 / (1 - d), n = w - Math.floor(w) === 0.5 && Math.floor(w) % 2 === 0 ? Math.floor(w) : Math.round(w);
  return { value: `window ${pl(n, 'step', 'steps')}` };
}
export function resolvedRows(resolved: ResolvedTrain): [label: string, Setting][] {
  const ema = emaSetting(resolved), m = resolved.musgd;
  return [['LR decay', decaySetting(resolved)], ['Warmup', warmupSetting(resolved)], momentumSetting(resolved), ['Weight decay', { value: String(resolved.weight_decay) }], ...(ema ? [['EMA', ema] as [string, Setting]] : []), ...(m ? [['MuSGD steps', { value: `muon ${m.muon} · sgd ${m.sgd}` }] as [string, Setting]] : [])];
}
export const settingText = (s: Setting) => (s.note ? `${s.value} ${s.note}` : s.value);
export const headSetting = (config: TrainConfig): Setting => ({ value: HEAD_LABEL[config.head ?? 'o2m'] });
export const precisionSetting = (config: TrainConfig): Setting => ({ value: config.amp ? PRECISION_LABEL.amp : PRECISION_LABEL.f32 });
export function effectiveCloseMosaic(run: { config: TrainConfig; resolved?: ResolvedTrain | null }): number {
  const served = run.resolved?.close_mosaic;
  return typeof served === 'number' && Number.isFinite(served) ? served : closeMosaicEpochs(run.config.augment.close_mosaic, run.config.epochs);
}
export function closeMosaicSetting(run: { config: TrainConfig; resolved?: ResolvedTrain | null }): Setting {
  const n = effectiveCloseMosaic(run), asked = run.config.augment.close_mosaic;
  const value = n > 0 ? `last ${pl(n, 'epoch', 'epochs')}` : 'never';
  return n === asked ? { value } : { value, note: `(requested ${asked})` };
}

export const ACTIVE = ['queued', 'running', 'stopping'];
export const IPS_WINDOW = 120;
const LOSS_FIELDS = ['total', 'box', 'cls', 'dfl'] as const;
const HORIZON_STEPS = [1, 2, 5];

interface Extent { lo: number; hi: number; loPos: number; hiPos: number; nonPos: number; }
interface Track { pts: Pt[]; ext: Extent; }
export type StepField = 'total' | 'box' | 'cls' | 'dfl' | 'lr' | 'ips';
type EpochField = 'map50_95' | 'map50' | 'precision' | 'recall';

const noExtent = (): Extent => ({ lo: Infinity, hi: -Infinity, loPos: Infinity, hiPos: -Infinity, nonPos: 0 });
function widen(e: Extent, y: number) {
  if (!Number.isFinite(y)) return;
  if (y < e.lo) e.lo = y;
  if (y > e.hi) e.hi = y;
  if (y > 0) { if (y < e.loPos) e.loPos = y; if (y > e.hiPos) e.hiPos = y; } else e.nonPos++;
}
const readFresh = <T,>(log: AppendLog<T>, cursor: LogCursor | null) => {
  const r = log.read(cursor);
  return !r.reset && r.dropped ? log.read(null) : r;
};

export const countNonPositive = (list: readonly Extent[]): number => list.reduce((t, e) => t + e.nonPos, 0);

export function joinExtents(list: readonly Extent[], positive: boolean): [number, number] | null {
  let lo = Infinity, hi = -Infinity;
  for (const e of list) {
    const a = positive ? e.loPos : e.lo, b = positive ? e.hiPos : e.hi;
    if (a < lo) lo = a;
    if (b > hi) hi = b;
  }
  return Number.isFinite(lo) ? [lo, hi] : null;
}

/** Incremental bias-corrected EMA smoother matching `smooth(pts, alpha)` bit for bit. */
export class Smoother implements Track {
  pts: Pt[] = []; ext = noExtent(); #avg = 0; #n = 0; #done = 0;
  /** `1 - alpha ** n`. It rounds to 1 after a few hundred points, and stays there: no more powers to take. */
  #bias = 0;
  constructor(readonly alpha: number) {}
  sync(src: readonly Pt[]): void {
    const { alpha, pts, ext } = this;
    let avg = this.#avg, n = this.#n, bias = this.#bias;
    for (let i = this.#done; i < src.length; i++) {
      const p = src[i]!;
      if (!Number.isFinite(p.y)) { pts.push(p); continue; }
      n++; avg = alpha * avg + (1 - alpha) * p.y;
      if (bias !== 1) bias = 1 - alpha ** n;
      const q = { x: p.x, y: avg / bias };
      pts.push(q); widen(ext, q.y);
    }
    this.#avg = avg; this.#n = n; this.#bias = bias; this.#done = src.length;
  }
}

const STEP_GET: Record<StepField, (s: Step) => number> = {
  total: (s) => s.loss.total, box: (s) => s.loss.box, cls: (s) => s.loss.cls, dfl: (s) => s.loss.dfl, lr: (s) => s.lr, ips: (s) => s.imgs_per_s,
};

/** Incremental per-step chart series mapped and smoothed on demand. */
export class StepSeries {
  #log: AppendLog<Step>; #cursor: LogCursor | null = null; #items: readonly Step[] = [];
  #spe = 1; #scanned = 0; #found = 0; #lrMax = 0; #lrDone = 0;
  #mapped = new Map<StepField, Track & { done: number }>(); #smoothed = new Map<string, Smoother>();
  rev = 0;
  constructor(log: AppendLog<Step>) { this.#log = log; }
  get steps(): readonly Step[] { return this.#items; }
  get spe(): number { return this.#spe; }

  sync(runSpe: number): void {
    const r = readFresh(this.#log, this.#cursor);
    this.#cursor = r.cursor; this.#items = this.#log.items;
    let changed = r.added.length > 0;
    if (r.reset) { this.#scanned = this.#found = this.#lrMax = this.#lrDone = 0; this.#clear(); changed = true; }
    const spe = Math.max(1, runSpe > 0 ? runSpe : this.#historySpe());
    if (spe !== this.#spe) { this.#spe = spe; this.#clear(); changed = true; }
    if (changed) this.rev++;
  }
  #clear() { this.#mapped.clear(); this.#smoothed.clear(); }
  #historySpe(): number {
    const first = this.#items[0];
    if (!first) return 0;
    if (this.#found) return this.#found;
    for (; this.#scanned < this.#items.length; this.#scanned++) {
      const s = this.#items[this.#scanned]!;
      if (s.epoch > first.epoch) return (this.#found = s.step - first.step) || 0;
    }
    return 0;
  }
  raw(field: StepField): Track {
    let m = this.#mapped.get(field);
    if (!m) this.#mapped.set(field, (m = { pts: [], ext: noExtent(), done: 0 }));
    const get = STEP_GET[field];
    for (let i = m.done; i < this.#items.length; i++) {
      const s = this.#items[i]!, p = { x: s.step / this.#spe, y: get(s) };
      m.pts.push(p); widen(m.ext, p.y);
    }
    m.done = this.#items.length;
    return m;
  }
  smoothed(field: StepField, alpha: number): Track {
    const raw = this.raw(field);
    if (alpha <= 0) return raw;
    const key = `${field}|${alpha}`;
    let s = this.#smoothed.get(key);
    if (!s) this.#smoothed.set(key, (s = new Smoother(alpha)));
    s.sync(raw.pts);
    return s;
  }
  lrMax(): number {
    for (let i = this.#lrDone; i < this.#items.length; i++) if (this.#items[i]!.lr > this.#lrMax) this.#lrMax = this.#items[i]!.lr;
    this.#lrDone = this.#items.length;
    return this.#lrMax;
  }
}

/** Incremental per-epoch chart series. */
export class EpochSeries {
  #log: AppendLog<Epoch>; #cursor: LogCursor | null = null;
  #pts: Record<EpochField, Pt[]> = { map50_95: [], map50: [], precision: [], recall: [] };
  rev = 0;
  constructor(log: AppendLog<Epoch>) { this.#log = log; }
  get epochs(): readonly Epoch[] { return this.#log.items; }
  sync(): void {
    const r = readFresh(this.#log, this.#cursor);
    this.#cursor = r.cursor;
    if (r.reset) this.#pts = { map50_95: [], map50: [], precision: [], recall: [] };
    else if (!r.added.length) return;
    for (const e of r.added) {
      this.#pts.map50_95.push({ x: e.epoch, y: e.val.map50_95 }); this.#pts.map50.push({ x: e.epoch, y: e.val.map50 });
      this.#pts.precision.push({ x: e.epoch, y: e.val.precision }); this.#pts.recall.push({ x: e.epoch, y: e.val.recall });
    }
    this.rev++;
  }
  points(field: EpochField): Pt[] { return this.#pts[field]; }
}

/** Live chart x-domain: "So far" expands in 5/10/20/50… steps up to `planned`. */
export function liveHorizon(observed: number, planned: number, mode: 'observed' | 'full'): [number, number] {
  if (mode === 'full' || planned <= 0) return runHorizon(observed, planned, mode);
  const need = Math.max(1, Math.ceil(observed));
  for (let p = 1; ; p *= 10) for (const s of HORIZON_STEPS) if (s * p >= 5 && s * p >= need) return [0, Math.min(planned, s * p)];
}

interface RunSource { readonly run: Run | undefined; readonly steps: AppendLog<Step>; readonly epochs: AppendLog<Epoch>; readonly version: number; readonly server?: Run; readonly shortAnswers?: number; readonly lost?: number | null; }
type ChartFit = Fit & { log?: boolean };

function held(key: () => string, next: () => ChartFit | null) {
  let h: Held<ChartFit> | null = null;
  return computed((): ChartFit | null => { const n = next(); return n ? (h = holdDomain(h, key(), n)).value : null; });
}

function extentOf(series: Series[]): [number, number] | null {
  let lo = Infinity, hi = -Infinity;
  for (const s of series) for (const p of s.points) if (Number.isFinite(p.y)) { if (p.y < lo) lo = p.y; if (p.y > hi) hi = p.y; }
  return Number.isFinite(lo) ? [lo, hi] : null;
}

const prefSignal = <K extends 'lossSmoothing' | 'lossScale'>(key: K): Signal<(typeof prefs)[K]> => ({
  get: () => prefs[key], peek: () => untrack(() => prefs[key]),
  set: (v) => { prefs[key] = typeof v === 'function' ? v(untrack(() => prefs[key])) : v; },
});
const sameObj = <T extends object>(a: T | undefined, b: T | undefined) => {
  if (a === b) return true;
  if (!a || !b) return false;
  for (const k in a) if (a[k] !== b[k]) return false;
  return true;
};

/** Derived metric series, y-domain fits, cursor, and status copy for a run's KPIs and charts. */
export class RunModel {
  readonly run: () => Run; private readonly server: () => Run; private readonly shortAnswers: () => number; readonly held: () => boolean;
  readonly live = computed(() => ACTIVE.includes(this.run().status));
  readonly progress = computed(() => runProgress(this.run()));
  readonly elapsed = computed(() => trainingSeconds(this.run()));
  private readonly stepData: StepSeries; private readonly epochData: EpochSeries;
  readonly stepsRev: () => number; readonly epochsRev: () => number;
  readonly lastStep = computed(() => (this.stepsRev(), this.stepData.steps.at(-1)));
  readonly lastEpoch = computed(() => (this.epochsRev(), this.epochData.epochs.at(-1)));
  readonly prevEpoch = computed(() => (this.epochsRev(), this.epochData.epochs.at(-2)));
  readonly observed = computed(() => { this.stepsRev(); const ls = this.lastStep.get(), le = this.lastEpoch.get(); return Math.max(ls ? ls.step / this.stepData.spe : 0, le ? le.epoch : 0); });
  readonly smoothing: Signal<Smoothing> = prefSignal('lossSmoothing'); readonly scale: Signal<Scale> = prefSignal('lossScale');
  readonly cursor = signal<number | null>(null); readonly horizon = signal<'observed' | 'full'>('full'); readonly lrView = signal<'lr' | 'ips'>('lr');
  private readonly pulse = signal(0); private readonly focus = signal(0);

  constructor(src: RunSource) {
    this.run = () => src.run!;
    this.server = () => src.server ?? src.run!;
    this.shortAnswers = () => src.shortAnswers ?? 0;
    this.held = () => workerSilent(this.run()) || (this.live.get() && src.lost != null);
    this.stepData = new StepSeries(untrack(() => src.steps));
    this.epochData = new EpochSeries(untrack(() => src.epochs));
    const stepsRev = computed(() => (void src.version, this.stepData.sync(src.run?.steps_per_epoch ?? 0), this.stepData.rev));
    const epochsRev = computed(() => (void src.version, this.epochData.sync(), this.epochData.rev));
    this.stepsRev = () => stepsRev.get();
    this.epochsRev = () => epochsRev.get();
    const pulser = new BestPulse(), focuser = new CompleteFocus();
    effect.pre(() => { const r = src.run; if (r) this.pulse.set(pulser.see(r.best?.epoch ?? null, r.status === 'running')); });
    effect.pre(() => { const r = src.run; if (r) this.focus.set(focuser.see(r.status)); });
  }

  readonly etaReady = computed(() => !this.held() && (!!this.lastEpoch.get() || etaSettled(this.run()) || (this.run().epochs === 1 && this.observed.get() >= 0.5)));
  readonly xDomain = computed((): [number, number] => (this.live.get() ? liveHorizon(this.observed.get(), this.run().epochs, this.horizon.get()) : runHorizon(this.observed.get(), this.run().epochs, 'observed')), { equals: (a, b) => a[0] === b[0] && a[1] === b[1] });
  readonly future = computed((): Future | undefined => {
    const r = this.run();
    return r.status === 'running' || r.status === 'stopping' ? { x: this.observed.get(), label: this.held() ? 'last known' : this.etaReady.get() && r.eta_s !== null ? `ETA ${eta(r.eta_s)}` : 'remaining' } : undefined;
  }, { equals: sameObj });

  readonly closeN = computed(() => effectiveCloseMosaic(this.run()));
  readonly closeFrom = computed(() => 1 - this.closeN.get() / this.run().epochs);
  readonly mosaicOff = computed(() => this.closeFrom.get() > 0 && this.closeFrom.get() < 1);
  readonly closeText = computed(() => {
    const r = this.run(), ended = r.status === 'stopped' || r.status === 'failed' ? r.status : null;
    const trained = Math.max(this.observed.get(), r.steps_per_epoch > 0 ? r.step / r.steps_per_epoch : 0);
    return mosaicOffText(this.closeN.get(), r.epochs, Math.max(epochsDone(r.status, r.epoch), this.lastEpoch.get()?.epoch ?? 0), this.live.get(), stoppedEarly(r), ended, trained);
  }, { equals: sameObj });
  readonly xMark = computed((): XMark | undefined => (this.mosaicOff.get() ? { x: this.run().epochs - this.closeN.get(), label: 'mosaic off' } : undefined), { equals: (a, b) => a === b || (!!a && !!b && a.x === b.x) });
  readonly failEvent = computed((): XMark | undefined => {
    const r = this.run(), e = r.status === 'failed' ? failedEpoch(r) : null, x = this.observed.get();
    return e !== null && x > 0 ? { x, label: `failed during epoch ${e}` } : undefined;
  }, { equals: sameObj });

  readonly endMark = computed(() => { const s = this.run().status; return s === 'running' && !this.held() ? ('live' as const) : s === 'stopped' ? ('stopped' as const) : s === 'failed' ? ('failed' as const) : undefined; });
  readonly trailMark = computed(() => (this.endMark.get() === 'live' ? undefined : this.endMark.get()));
  private ep = (f: EpochField): Pt[] => this.epochData.points(f);
  private alpha = () => Number(this.smoothing.get());

  readonly mapSeries = computed((): Series[] => {
    const rev = this.epochsRev();
    return [
      { id: 'm95', label: 'mAP50-95', color: 'var(--chart-1)', area: true, end: this.endMark.get(), points: this.ep('map50_95'), rev },
      { id: 'm50', label: 'mAP50', color: 'var(--chart-2)', pattern: 'dash', end: this.trailMark.get(), points: this.ep('map50'), rev },
    ];
  });
  readonly prSeries = computed((): Series[] => {
    const rev = this.epochsRev();
    return [
      { id: 'p', label: 'precision', color: 'var(--chart-3)', end: this.endMark.get(), points: this.ep('precision'), rev },
      { id: 'r', label: 'recall', color: 'var(--chart-4)', pattern: 'dash', end: this.trailMark.get(), points: this.ep('recall'), rev },
    ];
  });
  readonly lossSeries = computed((): Series[] => {
    const rev = this.stepsRev(), a = this.alpha(), d = this.stepData, [total, box, cls, dfl] = LOSS_FIELDS.map((f) => d.smoothed(f, a)) as [Track, Track, Track, Track];
    return [
      { id: 'raw', label: 'total (raw)', color: 'var(--text-primary)', ghost: true, points: a > 0 ? d.raw('total').pts : [], grows: true, rev },
      { id: 'total', label: 'total', color: 'var(--text-primary)', emphasis: true, end: this.endMark.get(), points: total.pts, bounds: total.ext, grows: true, rev },
      { id: 'box', label: 'box', color: 'var(--chart-2)', front: true, end: this.trailMark.get(), points: box.pts, bounds: box.ext, grows: true, rev },
      { id: 'cls', label: 'cls', color: 'var(--chart-5)', pattern: 'dash', end: this.trailMark.get(), points: cls.pts, bounds: cls.ext, grows: true, rev },
      { id: 'dfl', label: 'dfl', color: 'var(--chart-4)', pattern: 'dot', end: this.trailMark.get(), points: dfl.pts, bounds: dfl.ext, grows: true, rev },
    ];
  });
  readonly lrSeries = computed((): Series[] => {
    this.stepsRev();
    const all = this.stepData.raw('lr').pts, k = Math.max(1, Math.floor(all.length / 600)), points: Pt[] = [];
    for (let i = 0; i < all.length; i += k) points.push(all[i]!);
    if (all.length && points.at(-1) !== all.at(-1)) points.push(all.at(-1)!);
    return [{ id: 'lr', label: 'lr', color: 'var(--text-secondary)', end: this.endMark.get(), points }];
  });
  readonly ipsSeries = computed((): Series[] => { const rev = this.stepsRev(), ips = this.stepData.smoothed('ips', 0.9); return [{ id: 'ips', label: 'img/s', color: 'var(--text-secondary)', end: this.endMark.get(), points: ips.pts, bounds: ips.ext, grows: true, rev }]; });
  readonly ips = computed(() => {
    this.stepsRev();
    const pts = this.stepData.smoothed('ips', 0.9).pts, raw = this.stepData.raw('ips').pts, rawStart = Math.max(0, raw.length - IPS_WINDOW), n = raw.length - rawStart;
    let sum = 0;
    for (let i = rawStart; i < raw.length; i++) sum += raw[i]!.y;
    return { trend: pts.slice(Math.max(0, pts.length - IPS_WINDOW)).map((p) => p.y), avg: n > 0 ? sum / n : null, n };
  });
  readonly smoothedLast = computed(() => (this.stepsRev(), this.smoothing.get() !== '0' ? this.stepData.smoothed('total', this.alpha()).pts.at(-1)?.y : undefined));
  readonly lrExp = computed(() => { this.stepsRev(); const m = this.stepData.lrMax(); return m > 0 ? Math.floor(Math.log10(m)) : 0; });

  readonly plotPx = (height: number) => height - 46;
  private epochKey = () => (this.live.get() ? Math.floor(this.observed.get()) : -1);
  unitFit(series: () => Series[], height: () => number) {
    const ext = computed(() => extentOf(series()));
    return held(() => `${height()}|${this.epochKey()}|${(ext.get()?.[1] ?? 0) > 0}`, () => { const e = ext.get(); return e ? unitDomain(e[1], this.plotPx(height())) : null; });
  }
  private readonly lossExtents = computed(() => {
    this.stepsRev();
    const a = this.alpha(), shown = LOSS_FIELDS.map((f) => this.stepData.smoothed(f, a).ext);
    return { shown, plotted: a > 0 ? [this.stepData.raw('total').ext, ...shown] : shown };
  });
  readonly lossLogStatus = computed(() => {
    const { shown, plotted } = this.lossExtents.get();
    const hasAny = joinExtents(shown, false) !== null, hasPositive = joinExtents(shown, true) !== null, nonPositive = countNonPositive(plotted), wantLog = this.scale.get() === 'log';
    return { hasAny, hasPositive, nonPositive, fallbackLinear: wantLog && hasAny && !hasPositive, skippedNonPositive: wantLog && hasPositive && nonPositive > 0 };
  }, { equals: sameObj });
  lossFit(height: () => number) {
    return held(() => `${this.scale.get()}|${this.lossLogStatus.get().fallbackLinear}|${this.smoothing.get()}|${height()}|${this.epochKey()}`, () => {
      const { plotted } = this.lossExtents.get();
      if (this.scale.get() === 'log' && !this.lossLogStatus.get().fallbackLinear) {
        const pos = joinExtents(plotted, true);
        if (pos) return { domain: logDomain(pos[0], pos[1]), ticks: [], decimals: 0, log: true };
      }
      const e = joinExtents(plotted, false);
      return e ? { ...niceDomain(e[0], e[1]), log: false } : null;
    });
  }
  private stepFit(prefix: string, height: () => number, getExt: () => Extent, fromZero = false) {
    return held(() => `${prefix}${height()}|${this.epochKey()}`, () => { this.stepsRev(); const e = joinExtents([getExt()], false); return e ? niceDomain(fromZero ? 0 : e[0], e[1]) : null; });
  }
  lrFit = (height: () => number) => this.stepFit('', height, () => this.stepData.raw('lr').ext);
  ipsFit = (height: () => number) => this.stepFit('ips|', height, () => this.stepData.smoothed('ips', 0.9).ext, true);

  readonly best = computed((): Marker[] => { const b = this.run().best; return b ? [{ x: b.epoch, y: b.map50_95, label: 'best', quiet: true, pulse: this.pulse.get(), focus: this.focus.get() }] : []; });
  bestLegend(top?: number): string | undefined { const b = this.run().best; return b && b.map50_95 !== 0 ? `${axisMetric(b.map50_95, top)} @ ${b.epoch}` : undefined; }
  readonly results = computed(() => heldResults(this.server(), this.lastEpoch.get()?.epoch ?? 0, this.shortAnswers()));
  readonly pending = computed(() => !this.live.get() && this.results.get().pending);
  readonly final = computed(() => !this.live.get() && this.results.get().final);
  readonly shortNote = computed(() => {
    const r = this.results.get();
    if (this.live.get() || !r.short) return null;
    const heldEp = this.lastEpoch.get()?.epoch ?? 0, v = r.validated!;
    return {
      title: heldEp + 1 === v ? `Epoch ${v} is missing from its history` : `Epochs ${heldEp + 1}–${v} are missing from its history`,
      why: `The run's record names ${v} validated epochs; its history ${heldEp ? `ends at epoch ${heldEp}` : 'has none'}. The readings show what was recorded.`,
    };
  });
  readonly unvalidated = computed(() => !this.live.get() && !this.lastEpoch.get() && this.results.get().validated === 0);
  readonly firstEpoch = computed(() => (this.unvalidated.get() ? 'not validated' : 'after the first epoch'));
  readonly latestEp = computed(() => (this.lastEpoch.get() ? `Latest · ep ${this.lastEpoch.get()!.epoch}` : undefined));
  readonly stepEpWord = computed(() => stepEpoch(this.run().status, this.observed.get(), this.lastEpoch.get()?.epoch ?? 0));
  readonly stepEp = computed(() => (this.lastStep.get() ? `Latest · ${this.stepEpWord.get()}` : undefined));
  readonly prConf = computed(() => this.lastEpoch.get()?.val.best_f1_conf);
  readonly schedule = computed(() => {
    const r = this.run().resolved;
    if (!r) return 'warmup 3 epochs · linear';
    const e = warmupEpochs(r);
    return `${r.warmup_iters <= 0 ? 'no warmup' : `warmup ${e} ${e === 1 ? 'epoch' : 'epochs'}`} · ${r.cos_lr ? 'cosine' : 'linear'}`;
  });
  readonly noneYet = computed(() => (this.live.get() ? 'no detections yet' : 'no detections'));
}

// --- Run metrics CSV/JSON export & checkpoint CLI builders ---

interface RunPerClassExportRow { class: number; name: string; map50_95: number; map50: number; precision: number; recall: number; delta_prev: number | null; }
interface RunMetricsExportPayload {
  exported_at: string;
  run: Pick<Run, 'id' | 'name' | 'status' | 'device' | 'model_id' | 'created' | 'started' | 'finished' | 'epoch' | 'epochs' | 'best'> & { dataset_id: string; dataset_name: string | null };
  config: Partial<Run['config']>; resolved: Run['resolved'] | null;
  epochs: Array<{ epoch: number; duration_s: number; train_loss: Epoch['train_loss']; val: Omit<Epoch['val'], 'per_class'>; per_class: Array<Omit<RunPerClassExportRow, 'delta_prev'>> }>;
  latest_per_class: RunPerClassExportRow[];
}
const METRICS_HEADERS = ['epoch', 'duration_s', 'train_box_loss', 'train_cls_loss', 'train_dfl_loss', 'train_total_loss', 'val_map50', 'val_map50_95', 'val_precision', 'val_recall', 'val_best_f1_conf'] as const;
const PER_CLASS_HEADERS = ['class_id', 'class_name', 'ap50_95', 'ap50', 'precision', 'recall', 'delta_prev'] as const;
const className = (classes: readonly string[], id: number) => classes[id] ?? `class ${id}`;

/** Latest epoch's per-class AP rows sorted by AP50-95 descending, with delta vs previous epoch. */
export function buildLatestPerClass(epochs: readonly Epoch[], classes: readonly string[]): RunPerClassExportRow[] {
  const last = epochs.at(-1);
  if (!last || last.val.per_class.length === 0) return [];
  const prev = epochs.at(-2);
  return last.val.per_class
    .map((c) => {
      const p = prev?.val.per_class.find((x) => x.class === c.class);
      return { class: c.class, name: className(classes, c.class), map50_95: c.map50_95, map50: c.map50, precision: c.precision, recall: c.recall, delta_prev: p ? c.map50_95 - p.map50_95 : null };
    })
    .sort((a, b) => b.map50_95 - a.map50_95 || a.class - b.class);
}

export const buildRunMetricsCsvRows = (epochs: readonly Epoch[]): CsvCell[][] =>
  epochs.map((e) => [e.epoch, e.duration_s, e.train_loss.box, e.train_loss.cls, e.train_loss.dfl, e.train_loss.total, e.val.map50, e.val.map50_95, e.val.precision, e.val.recall, e.val.best_f1_conf ?? '']);

export function buildRunMetricsJson(run: Run, epochs: readonly Epoch[], classes: readonly string[], datasetName?: string, exportedAt = new Date().toISOString()): RunMetricsExportPayload {
  return {
    exported_at: exportedAt,
    run: { id: run.id, name: run.name, status: run.status, device: run.device, dataset_id: run.config.dataset_id, dataset_name: datasetName ?? run.dataset?.name ?? null, model_id: run.model_id, created: run.created, started: run.started, finished: run.finished, epoch: run.epoch, epochs: run.epochs, best: run.best },
    config: withoutInexactSeed(run.config), resolved: run.resolved ?? null,
    epochs: epochs.map((e) => ({
      epoch: e.epoch, duration_s: e.duration_s, train_loss: { ...e.train_loss },
      val: { map50: e.val.map50, map50_95: e.val.map50_95, precision: e.val.precision, recall: e.val.recall, ...(e.val.best_f1_conf !== undefined ? { best_f1_conf: e.val.best_f1_conf } : {}) },
      per_class: e.val.per_class.map((c) => ({ class: c.class, name: className(classes, c.class), map50: c.map50, map50_95: c.map50_95, precision: c.precision, recall: c.recall })),
    })),
    latest_per_class: buildLatestPerClass(epochs, classes),
  };
}

export const downloadRunMetricsCsv = (run: Run, epochs: readonly Epoch[]): boolean =>
  exportTableCsv(`${run.name || run.id}-metrics`, METRICS_HEADERS, buildRunMetricsCsvRows(epochs), `run-export-csv-${run.id}`);
export const downloadRunPerClassCsv = (run: Run, epochs: readonly Epoch[], classes: readonly string[]): boolean =>
  exportTableCsv(`${run.name || run.id}-per-class`, PER_CLASS_HEADERS, buildLatestPerClass(epochs, classes).map((r) => [r.class, r.name, r.map50_95, r.map50, r.precision, r.recall, r.delta_prev ?? '']), `run-export-per-class-${run.id}`);
export const downloadRunMetricsJson = (run: Run, epochs: readonly Epoch[], classes: readonly string[], datasetName?: string): boolean =>
  exportTableJson(`${run.name || run.id}-metrics`, buildRunMetricsJson(run, epochs, classes, datasetName), `run-export-json-${run.id}`);

export type CheckpointCliMode = 'val' | 'predict';
export interface CheckpointCliBundle { val: string; valThresholds: string; predict: string; predictThresholds: string; modelPlaceholder: string | null; dataPlaceholder: string | null; }

/** Builds `folo val` / `folo predict` checkpoint commands, or null when the run has no saved model. */
export function buildCheckpointCli(run: Run, model: Model | undefined, dataset: Dataset | undefined, evalOn: EvalSource | null = null): CheckpointCliBundle | null {
  if (!run.model_id) return null;
  const fallbackName = model?.name ?? `${run.name || run.id}-best`;
  const ref = model ? weightsRef(run.model_id, model) : ({ kind: 'placeholder', value: `<path to ${fallbackName}.folo>`, file: `${fallbackName}.folo` } as const);
  const modelPart = ref.kind === 'placeholder' ? `--model ${ref.value}` : flagArg('--model', ref.value);
  const dataPlaceholder = dataset?.path ? null : `${run.dataset?.name ?? run.config.dataset_id}`;
  const dataPart = dataset?.path ? flagArg('--data', dataset.path) : `--data <path to ${dataPlaceholder}>`;
  const valParts = ['folo val', modelPart, dataPart, ...(evalOn?.split && evalOn.split !== 'val' ? [`--split ${evalOn.split}`] : [])];
  const predictParts = ['folo predict', modelPart, '<images>'];
  return {
    val: valParts.join(' '), valThresholds: [...valParts, '--save-thresholds thresholds.json'].join(' '),
    predict: predictParts.join(' '), predictThresholds: [...predictParts, '--thresholds thresholds.json'].join(' '),
    modelPlaceholder: ref.kind === 'placeholder' ? ref.file : null, dataPlaceholder,
  };
}

/** Of a run whose command has a warning: the title in the Config panel, and the message after copying. */
export const NOT_EXACT = 'This command does not repeat the run exactly';
export const COPIED_NOT_EXACT = `${NOT_EXACT}. The Config panel says why.`;

function exportActions(getRun: () => Run | undefined, getEpochs: () => readonly Epoch[], getClasses: () => readonly string[], getDatasetName: () => string | undefined, hasPerClass: boolean): PageCommand[] {
  const withRun = (fn: (r: Run) => void) => () => { const r = getRun(); if (r) fn(r); };
  return [
    { id: 'run-export-csv', label: 'Export metrics (CSV)', match: ['download csv'], icon: Download, run: withRun((r) => void downloadRunMetricsCsv(r, getEpochs())) },
    ...(hasPerClass ? [{ id: 'run-export-per-class-csv', label: 'Export per-class AP (CSV)', match: ['download per-class csv'], icon: Download, run: withRun((r) => void downloadRunPerClassCsv(r, getEpochs(), getClasses())) }] : []),
    { id: 'run-export-json', label: 'Export metrics (JSON)', match: ['download json'], icon: FileJson, run: withRun((r) => void downloadRunMetricsJson(r, getEpochs(), getClasses(), getDatasetName())) },
  ];
}
export const runExportMenuItems = (getRun: () => Run | undefined, getEpochs: () => readonly Epoch[], getClasses: () => readonly string[], getDatasetName: () => string | undefined, hasPerClass: boolean): MenuItem[] =>
  exportActions(getRun, getEpochs, getClasses, getDatasetName, hasPerClass).map(({ label, icon, run }) => ({ label, icon, onclick: run }));
export const runExportPageCommands = (getRun: () => Run | undefined, getEpochs: () => readonly Epoch[], getClasses: () => readonly string[], getDatasetName: () => string | undefined, ckpt: CheckpointCliBundle | null, hasEpochs: boolean, hasPerClass: boolean): PageCommand[] => [
  ...(ckpt ? [
    { id: 'run-copy-val-cli', label: 'Copy checkpoint val CLI', match: ['folo val'], icon: Copy, run: () => void copyText(ckpt.val, 'val CLI command') },
    { id: 'run-copy-predict-cli', label: 'Copy checkpoint predict CLI', match: ['folo predict'], icon: Copy, run: () => void copyText(ckpt.predict, 'predict CLI command') },
  ] : []),
  ...(hasEpochs ? exportActions(getRun, getEpochs, getClasses, getDatasetName, hasPerClass) : []),
];
