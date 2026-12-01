// Shared reactive data model for a run's KPI strip and four metric charts (series, fitted domains, synchronized cursor).
import { computed, effect, signal, untrack, type Signal } from 'fw';
import type { AppendLog } from '$lib/api/appendLog';
import type { Epoch, Run, Step } from '$lib/api/types';
import { etaSettled, heldResults, runProgress, stoppedEarly, trainingSeconds } from '$lib/api/progress';
import { BestPulse, CompleteFocus } from '$lib/charts/bestPulse';
import { holdDomain, logDomain, niceDomain, unitDomain, type Fit, type Held } from '$lib/charts/domain';
import type { Pt } from '$lib/charts/downsample';
import { runHorizon } from '$lib/charts/horizon';
import type { Future, Marker, Series, XMark } from '$lib/charts/LineChart';
import type { Scale, Smoothing } from '$lib/charts/LossOptions';
import { axisMetric, eta } from '$lib/format';
import { prefs } from '$lib/prefs';
import { countNonPositive, EpochSeries, joinExtents, liveHorizon, StepSeries } from './metricSeries';
import { epochsDone, failedEpoch, mosaicOffText, stepEpoch } from './readings';
import { effectiveCloseMosaic, warmupEpochs } from './resolved';

/** Run statuses that are still active (not ended). */
export const ACTIVE = ['queued', 'running', 'stopping'];

/** Number of recent steps used for the Throughput KPI sparkline and average. */
export const IPS_WINDOW = 120;

const LOSS_FIELDS = ['total', 'box', 'cls', 'dfl'] as const;

/** Reactive source read by `RunModel`. */
export interface RunSource {
  readonly run: Run | undefined;
  readonly steps: AppendLog<Step>;
  readonly epochs: AppendLog<Epoch>;
  readonly version: number;
  readonly server?: Run;
  readonly shortAnswers?: number;
}

type EpochField = 'map50_95' | 'map50' | 'precision' | 'recall';

/** Fitted y-axis domain with optional log-scale flag. */
export type ChartFit = Fit & { log?: boolean };

function held(key: () => string, next: () => ChartFit | null) {
  let h: Held<ChartFit> | null = null;
  return computed((): ChartFit | null => {
    const n = next();
    if (!n) return null;
    h = holdDomain(h, key(), n);
    return h.value;
  });
}

function extentOf(series: Series[], log = false): [number, number] | null {
  let lo = Infinity;
  let hi = -Infinity;
  for (const s of series)
    for (const p of s.points) {
      if (!Number.isFinite(p.y) || (log && p.y <= 0)) continue;
      if (p.y < lo) lo = p.y;
      if (p.y > hi) hi = p.y;
    }
  return Number.isFinite(lo) ? [lo, hi] : null;
}

function prefSignal<K extends 'lossSmoothing' | 'lossScale'>(key: K): Signal<(typeof prefs)[K]> {
  return {
    get: () => prefs[key],
    peek: () => untrack(() => prefs[key]),
    set: (v) => {
      prefs[key] = typeof v === 'function' ? v(untrack(() => prefs[key])) : v;
    },
  };
}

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
    const ls = this.lastStep.get();
    const le = this.lastEpoch.get();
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
    this.stepData = new StepSeries(untrack(() => src.steps));
    this.epochData = new EpochSeries(untrack(() => src.epochs));
    const stepsRev = computed(() => {
      void src.version;
      this.stepData.sync(src.run?.steps_per_epoch ?? 0);
      return this.stepData.rev;
    });
    const epochsRev = computed(() => {
      void src.version;
      this.epochData.sync();
      return this.epochData.rev;
    });
    this.stepsRev = () => stepsRev.get();
    this.epochsRev = () => epochsRev.get();
    const pulser = new BestPulse();
    const focuser = new CompleteFocus();
    effect.pre(() => {
      const r = src.run;
      if (r) this.pulse.set(pulser.see(r.best?.epoch ?? null, r.status === 'running'));
    });
    effect.pre(() => {
      const r = src.run;
      if (r) this.focus.set(focuser.see(r.status));
    });
  }

  readonly etaReady = computed(() => !!this.lastEpoch.get() || etaSettled(this.run()) || (this.run().epochs === 1 && this.observed.get() >= 0.5));
  readonly xDomain = computed(
    (): [number, number] => (this.live.get() ? liveHorizon(this.observed.get(), this.run().epochs, this.horizon.get()) : runHorizon(this.observed.get(), this.run().epochs, 'observed')),
    { equals: (a, b) => a[0] === b[0] && a[1] === b[1] },
  );
  readonly future = computed(
    (): Future | undefined => {
      const r = this.run();
      if (r.status !== 'running' && r.status !== 'stopping') return undefined;
      return { x: this.observed.get(), label: this.etaReady.get() && r.eta_s !== null ? `ETA ${eta(r.eta_s)}` : 'remaining' };
    },
    { equals: sameObj },
  );

  readonly closeN = computed(() => effectiveCloseMosaic(this.run()));
  readonly closeFrom = computed(() => 1 - this.closeN.get() / this.run().epochs);
  readonly mosaicOff = computed(() => this.closeFrom.get() > 0 && this.closeFrom.get() < 1);
  readonly closeText = computed(
    () => {
      const r = this.run();
      const ended = r.status === 'stopped' || r.status === 'failed' ? r.status : null;
      const trained = Math.max(this.observed.get(), r.steps_per_epoch > 0 ? r.step / r.steps_per_epoch : 0);
      const done = Math.max(epochsDone(r.status, r.epoch), this.lastEpoch.get()?.epoch ?? 0);
      return mosaicOffText(this.closeN.get(), r.epochs, done, this.live.get(), stoppedEarly(r), ended, trained);
    },
    { equals: sameObj },
  );
  readonly xMark = computed((): XMark | undefined => (this.mosaicOff.get() ? { x: this.run().epochs - this.closeN.get(), label: 'mosaic off' } : undefined), {
    equals: (a, b) => a === b || (!!a && !!b && a.x === b.x),
  });
  readonly failEvent = computed(
    (): XMark | undefined => {
      const r = this.run();
      const e = r.status === 'failed' ? failedEpoch(r) : null;
      const x = this.observed.get();
      return e !== null && x > 0 ? { x, label: `failed during epoch ${e}` } : undefined;
    },
    { equals: sameObj },
  );

  readonly endMark = computed(() => {
    const s = this.run().status;
    return s === 'running' ? ('live' as const) : s === 'stopped' ? ('stopped' as const) : s === 'failed' ? ('failed' as const) : undefined;
  });
  readonly trailMark = computed(() => {
    const end = this.endMark.get();
    return end === 'live' ? undefined : end;
  });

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
    const rev = this.stepsRev();
    const a = this.alpha();
    const d = this.stepData;
    const [total, box, cls, dfl] = LOSS_FIELDS.map((f) => d.smoothed(f, a)) as [ReturnType<StepSeries['smoothed']>, ReturnType<StepSeries['smoothed']>, ReturnType<StepSeries['smoothed']>, ReturnType<StepSeries['smoothed']>];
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
    const all = this.stepData.raw('lr').pts;
    const k = Math.max(1, Math.floor(all.length / 600));
    const points: Pt[] = [];
    for (let i = 0; i < all.length; i += k) points.push(all[i]!);
    if (all.length && points.at(-1) !== all.at(-1)) points.push(all.at(-1)!);
    return [{ id: 'lr', label: 'lr', color: 'var(--text-secondary)', end: this.endMark.get(), points }];
  });
  readonly ipsSeries = computed((): Series[] => {
    const rev = this.stepsRev();
    const ips = this.stepData.smoothed('ips', 0.9);
    return [{ id: 'ips', label: 'img/s', color: 'var(--text-secondary)', end: this.endMark.get(), points: ips.pts, bounds: ips.ext, rev }];
  });
  readonly ips = computed(() => {
    this.stepsRev();
    const pts = this.stepData.smoothed('ips', 0.9).pts;
    const raw = this.stepData.raw('ips').pts;
    const rawStart = Math.max(0, raw.length - IPS_WINDOW);
    const n = raw.length - rawStart;
    let avg: number | null = null;
    if (n > 0) {
      let sum = 0;
      for (let i = rawStart; i < raw.length; i++) sum += raw[i]!.y;
      avg = sum / n;
    }
    const ptsStart = Math.max(0, pts.length - IPS_WINDOW);
    const trend = new Array<number>(pts.length - ptsStart);
    for (let i = 0; i < trend.length; i++) trend[i] = pts[ptsStart + i]!.y;
    return { trend, avg, n };
  });
  readonly smoothedLast = computed(() => (this.stepsRev(), this.smoothing.get() !== '0' ? this.stepData.smoothed('total', this.alpha()).pts.at(-1)?.y : undefined));
  readonly lrExp = computed(() => {
    this.stepsRev();
    const m = this.stepData.lrMax();
    return m > 0 ? Math.floor(Math.log10(m)) : 0;
  });

  readonly plotPx = (height: number) => height - 46;
  private epochKey = () => (this.live.get() ? Math.floor(this.observed.get()) : -1);

  unitFit(series: () => Series[], height: () => number) {
    const ext = computed(() => extentOf(series()));
    return held(
      () => `${height()}|${this.epochKey()}|${(ext.get()?.[1] ?? 0) > 0}`,
      () => {
        const e = ext.get();
        return e ? unitDomain(e[1], this.plotPx(height())) : null;
      },
    );
  }

  private readonly lossExtents = computed(() => {
    this.stepsRev();
    const a = this.alpha();
    const shown = LOSS_FIELDS.map((f) => this.stepData.smoothed(f, a).ext);
    return { shown, plotted: a > 0 ? [this.stepData.raw('total').ext, ...shown] : shown };
  });

  readonly lossLogStatus = computed(
    () => {
      const { shown, plotted } = this.lossExtents.get();
      const hasAny = joinExtents(shown, false) !== null;
      const hasPositive = joinExtents(shown, true) !== null;
      const nonPositive = countNonPositive(plotted);
      const wantLog = this.scale.get() === 'log';
      return {
        hasAny,
        hasPositive,
        nonPositive,
        fallbackLinear: wantLog && hasAny && !hasPositive,
        skippedNonPositive: wantLog && hasPositive && nonPositive > 0,
      };
    },
    { equals: sameObj },
  );

  lossFit(height: () => number) {
    return held(
      () => `${this.scale.get()}|${this.lossLogStatus.get().fallbackLinear}|${this.smoothing.get()}|${height()}|${this.epochKey()}`,
      () => {
        const { plotted } = this.lossExtents.get();
        // Gate log scale on displayed series having positive values so ghost raw points alone never force log.
        if (this.scale.get() === 'log' && !this.lossLogStatus.get().fallbackLinear) {
          const pos = joinExtents(plotted, true);
          if (pos) return { domain: logDomain(pos[0], pos[1]), ticks: [], decimals: 0, log: true };
        }
        const e = joinExtents(plotted, false);
        return e ? { ...niceDomain(e[0], e[1]), log: false } : null;
      },
    );
  }

  private stepFit(prefix: string, height: () => number, getExt: () => ReturnType<StepSeries['raw']>['ext'], fromZero = false) {
    return held(
      () => `${prefix}${height()}|${this.epochKey()}`,
      () => {
        this.stepsRev();
        const e = joinExtents([getExt()], false);
        return e ? niceDomain(fromZero ? 0 : e[0], e[1]) : null;
      },
    );
  }
  lrFit = (height: () => number) => this.stepFit('', height, () => this.stepData.raw('lr').ext);
  ipsFit = (height: () => number) => this.stepFit('ips|', height, () => this.stepData.smoothed('ips', 0.9).ext, true);

  readonly best = computed((): Marker[] => {
    const b = this.run().best;
    return b ? [{ x: b.epoch, y: b.map50_95, label: 'best', quiet: true, pulse: this.pulse.get(), focus: this.focus.get() }] : [];
  });

  bestLegend(top?: number): string | undefined {
    const b = this.run().best;
    return b && b.map50_95 !== 0 ? `${axisMetric(b.map50_95, top)} @ ${b.epoch}` : undefined;
  }

  readonly results = computed(() => heldResults(this.server(), this.lastEpoch.get()?.epoch ?? 0, this.shortAnswers()));
  readonly pending = computed(() => !this.live.get() && this.results.get().pending);
  readonly final = computed(() => !this.live.get() && this.results.get().final);
  readonly shortNote = computed(() => {
    const r = this.results.get();
    if (this.live.get() || !r.short) return null;
    const heldEp = this.lastEpoch.get()?.epoch ?? 0;
    const v = r.validated!;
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
