// Incremental metric series (`Smoother`, `StepSeries`, `EpochSeries`) and reactive `RunModel` for a run's KPIs and charts.
import { computed, effect, signal, untrack, type Signal } from 'fw';
import type { AppendLog, LogCursor } from '$lib/api/appendLog';
import { etaSettled, heldResults, runProgress, stoppedEarly, trainingSeconds, workerSilent } from '$lib/api/progress';
import type { Epoch, Run, Step } from '$lib/api/types';
import { BestPulse, CompleteFocus } from '$lib/charts/bestPulse';
import { holdDomain, logDomain, niceDomain, unitDomain, type Fit, type Held } from '$lib/charts/domain';
import type { Pt } from '$lib/charts/downsample';
import { runHorizon } from '$lib/charts/horizon';
import type { Future, Marker, Series, XMark } from '$lib/charts/LineChart';
import type { Scale, Smoothing } from '$lib/charts/LossOptions';
import { axisMetric, eta } from '$lib/format';
import { prefs } from '$lib/prefs';
import { epochsDone, failedEpoch, mosaicOffText, stepEpoch } from './readings';
import { effectiveCloseMosaic, warmupEpochs } from './resolved';

export const ACTIVE = ['queued', 'running', 'stopping'];
export const IPS_WINDOW = 120;
const LOSS_FIELDS = ['total', 'box', 'cls', 'dfl'] as const;
const HORIZON_STEPS = [1, 2, 5];

export interface Extent { lo: number; hi: number; loPos: number; hiPos: number; nonPos: number; }
export interface Track { pts: Pt[]; ext: Extent; }
export type StepField = 'total' | 'box' | 'cls' | 'dfl' | 'lr' | 'ips';
export type EpochField = 'map50_95' | 'map50' | 'precision' | 'recall';

const noExtent = (): Extent => ({ lo: Infinity, hi: -Infinity, loPos: Infinity, hiPos: -Infinity, nonPos: 0 });
function widen(e: Extent, y: number) {
  if (!Number.isFinite(y)) return;
  if (y < e.lo) e.lo = y;
  if (y > e.hi) e.hi = y;
  if (y > 0) { if (y < e.loPos) e.loPos = y; if (y > e.hiPos) e.hiPos = y; }
  else e.nonPos++;
}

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
  constructor(readonly alpha: number) {}
  sync(src: readonly Pt[]): void {
    const alpha = this.alpha;
    for (let i = this.#done; i < src.length; i++) {
      const p = src[i]!;
      if (!Number.isFinite(p.y)) { this.pts.push(p); continue; }
      this.#n++; this.#avg = alpha * this.#avg + (1 - alpha) * p.y;
      const q = { x: p.x, y: this.#avg / (1 - alpha ** this.#n) };
      this.pts.push(q); widen(this.ext, q.y);
    }
    this.#done = src.length;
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
    let r = this.#log.read(this.#cursor);
    if (!r.reset && r.dropped) r = this.#log.read(null);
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
    let r = this.#log.read(this.#cursor);
    if (!r.reset && r.dropped) r = this.#log.read(null);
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

export interface RunSource { readonly run: Run | undefined; readonly steps: AppendLog<Step>; readonly epochs: AppendLog<Epoch>; readonly version: number; readonly server?: Run; readonly shortAnswers?: number; readonly lost?: number | null; }
export type ChartFit = Fit & { log?: boolean };

function held(key: () => string, next: () => ChartFit | null) {
  let h: Held<ChartFit> | null = null;
  return computed((): ChartFit | null => { const n = next(); return n ? (h = holdDomain(h, key(), n)).value : null; });
}

function extentOf(series: Series[], log = false): [number, number] | null {
  let lo = Infinity, hi = -Infinity;
  for (const s of series) for (const p of s.points) if (Number.isFinite(p.y) && (!log || p.y > 0)) { if (p.y < lo) lo = p.y; if (p.y > hi) hi = p.y; }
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
  readonly run: () => Run;
  private readonly server: () => Run;
  private readonly shortAnswers: () => number;
  /** Keep the run open and its measurements available while suppressing live estimates. */
  readonly held: () => boolean;
  readonly live = computed(() => ACTIVE.includes(this.run().status));
  readonly progress = computed(() => runProgress(this.run()));
  readonly elapsed = computed(() => trainingSeconds(this.run()));
  private readonly stepData: StepSeries;
  private readonly epochData: EpochSeries;
  readonly stepsRev: () => number;
  readonly epochsRev: () => number;
  readonly lastStep = computed(() => (this.stepsRev(), this.stepData.steps.at(-1)));
  readonly lastEpoch = computed(() => (this.epochsRev(), this.epochData.epochs.at(-1)));
  readonly prevEpoch = computed(() => (this.epochsRev(), this.epochData.epochs.at(-2)));
  readonly observed = computed(() => {
    this.stepsRev();
    const ls = this.lastStep.get(), le = this.lastEpoch.get();
    return Math.max(ls ? ls.step / this.stepData.spe : 0, le ? le.epoch : 0);
  });

  readonly smoothing: Signal<Smoothing> = prefSignal('lossSmoothing');
  readonly scale: Signal<Scale> = prefSignal('lossScale');
  readonly cursor = signal<number | null>(null);
  readonly horizon = signal<'observed' | 'full'>('full');
  readonly lrView = signal<'lr' | 'ips'>('lr');
  private readonly pulse = signal(0);
  private readonly focus = signal(0);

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

  readonly etaReady = computed(() => !this.held() && (
    !!this.lastEpoch.get() || etaSettled(this.run()) || (this.run().epochs === 1 && this.observed.get() >= 0.5)
  ));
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
    const done = Math.max(epochsDone(r.status, r.epoch), this.lastEpoch.get()?.epoch ?? 0);
    return mosaicOffText(this.closeN.get(), r.epochs, done, this.live.get(), stoppedEarly(r), ended, trained);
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
    const rev = this.stepsRev(), a = this.alpha(), d = this.stepData;
    const [total, box, cls, dfl] = LOSS_FIELDS.map((f) => d.smoothed(f, a)) as [Track, Track, Track, Track];
    return [
      { id: 'raw', label: 'total (raw)', color: 'var(--text-primary)', ghost: true, points: a > 0 ? d.raw('total').pts : [], rev },
      { id: 'total', label: 'total', color: 'var(--text-primary)', emphasis: true, end: this.endMark.get(), points: total.pts, bounds: total.ext, rev },
      { id: 'box', label: 'box', color: 'var(--chart-2)', front: true, end: this.trailMark.get(), points: box.pts, bounds: box.ext, rev },
      { id: 'cls', label: 'cls', color: 'var(--chart-5)', pattern: 'dash', end: this.trailMark.get(), points: cls.pts, bounds: cls.ext, rev },
      { id: 'dfl', label: 'dfl', color: 'var(--chart-4)', pattern: 'dot', end: this.trailMark.get(), points: dfl.pts, bounds: dfl.ext, rev },
    ];
  });
  readonly lrSeries = computed((): Series[] => {
    this.stepsRev();
    const all = this.stepData.raw('lr').pts, k = Math.max(1, Math.floor(all.length / 600)), points: Pt[] = [];
    for (let i = 0; i < all.length; i += k) points.push(all[i]!);
    if (all.length && points.at(-1) !== all.at(-1)) points.push(all.at(-1)!);
    return [{ id: 'lr', label: 'lr', color: 'var(--text-secondary)', end: this.endMark.get(), points }];
  });
  readonly ipsSeries = computed((): Series[] => {
    const rev = this.stepsRev(), ips = this.stepData.smoothed('ips', 0.9);
    return [{ id: 'ips', label: 'img/s', color: 'var(--text-secondary)', end: this.endMark.get(), points: ips.pts, bounds: ips.ext, rev }];
  });
  readonly ips = computed(() => {
    this.stepsRev();
    const pts = this.stepData.smoothed('ips', 0.9).pts, raw = this.stepData.raw('ips').pts;
    const rawStart = Math.max(0, raw.length - IPS_WINDOW), n = raw.length - rawStart;
    let sum = 0;
    for (let i = rawStart; i < raw.length; i++) sum += raw[i]!.y;
    const ptsStart = Math.max(0, pts.length - IPS_WINDOW), trend = new Array<number>(pts.length - ptsStart);
    for (let i = 0; i < trend.length; i++) trend[i] = pts[ptsStart + i]!.y;
    return { trend, avg: n > 0 ? sum / n : null, n };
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
    return held(
      () => `${this.scale.get()}|${this.lossLogStatus.get().fallbackLinear}|${this.smoothing.get()}|${height()}|${this.epochKey()}`,
      () => {
        const { plotted } = this.lossExtents.get();
        if (this.scale.get() === 'log' && !this.lossLogStatus.get().fallbackLinear) {
          const pos = joinExtents(plotted, true);
          if (pos) return { domain: logDomain(pos[0], pos[1]), ticks: [], decimals: 0, log: true };
        }
        const e = joinExtents(plotted, false);
        return e ? { ...niceDomain(e[0], e[1]), log: false } : null;
      },
    );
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
