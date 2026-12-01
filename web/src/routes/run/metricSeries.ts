// Incremental per-step and per-epoch chart point series with bit-identical EMA smoothing and running y extents.
import type { AppendLog, LogCursor } from '$lib/api/appendLog';
import type { Epoch, Step } from '$lib/api/types';
import type { Pt } from '$lib/charts/downsample';
import { runHorizon } from '$lib/charts/horizon';

/** Running bounds of finite and strictly-positive y values plus finite non-positive count. */
export interface Extent {
  lo: number;
  hi: number;
  loPos: number;
  hiPos: number;
  nonPos: number;
}

const noExtent = (): Extent => ({ lo: Infinity, hi: -Infinity, loPos: Infinity, hiPos: -Infinity, nonPos: 0 });

function widen(e: Extent, y: number) {
  if (!Number.isFinite(y)) return;
  if (y < e.lo) e.lo = y;
  if (y > e.hi) e.hi = y;
  if (y > 0) {
    if (y < e.loPos) e.loPos = y;
    if (y > e.hiPos) e.hiPos = y;
  } else {
    e.nonPos++;
  }
}

/** Total count of finite non-positive (`y <= 0`) values across `list`. */
export function countNonPositive(list: readonly Extent[]): number {
  let total = 0;
  for (const e of list) total += e.nonPos;
  return total;
}

/** Combined `[lo, hi]` across `list`, or null when empty. Set `positive` for log axes. */
export function joinExtents(list: readonly Extent[], positive: boolean): [number, number] | null {
  let lo = Infinity;
  let hi = -Infinity;
  for (const e of list) {
    const a = positive ? e.loPos : e.lo;
    const b = positive ? e.hiPos : e.hi;
    if (a < lo) lo = a;
    if (b > hi) hi = b;
  }
  return Number.isFinite(lo) ? [lo, hi] : null;
}

/** Point series paired with its running y extent. */
export interface Track {
  pts: Pt[];
  ext: Extent;
}

/** Incremental bias-corrected EMA smoother matching `smooth(pts, alpha)` bit for bit. */
export class Smoother implements Track {
  pts: Pt[] = [];
  ext = noExtent();
  #avg = 0;
  #n = 0;
  #done = 0;
  constructor(readonly alpha: number) {}

  /** Appends smoothed points for any newly added items in `src`. */
  sync(src: readonly Pt[]): void {
    const alpha = this.alpha;
    for (let i = this.#done; i < src.length; i++) {
      const p = src[i]!;
      if (!Number.isFinite(p.y)) {
        this.pts.push(p);
        continue;
      }
      this.#n++;
      this.#avg = alpha * this.#avg + (1 - alpha) * p.y;
      const q = { x: p.x, y: this.#avg / (1 - alpha ** this.#n) };
      this.pts.push(q);
      widen(this.ext, q.y);
    }
    this.#done = src.length;
  }
}

export type StepField = 'total' | 'box' | 'cls' | 'dfl' | 'lr' | 'ips';
const STEP: Record<StepField, (s: Step) => number> = {
  total: (s) => s.loss.total,
  box: (s) => s.loss.box,
  cls: (s) => s.loss.cls,
  dfl: (s) => s.loss.dfl,
  lr: (s) => s.lr,
  ips: (s) => s.imgs_per_s,
};

/** Incremental per-step chart series mapped and smoothed on demand. */
export class StepSeries {
  #log: AppendLog<Step>;
  #cursor: LogCursor | null = null;
  #items: readonly Step[] = [];
  #spe = 1;
  #scanned = 0;
  #found = 0;
  #mapped = new Map<StepField, Track & { done: number }>();
  #smoothed = new Map<string, Smoother>();
  #lrMax = 0;
  #lrDone = 0;
  rev = 0;

  constructor(log: AppendLog<Step>) {
    this.#log = log;
  }

  get steps(): readonly Step[] {
    return this.#items;
  }
  get spe(): number {
    return this.#spe;
  }

  /** Syncs with appended or replaced steps and updates steps-per-epoch (`runSpe`). */
  sync(runSpe: number): void {
    let r = this.#log.read(this.#cursor);
    if (!r.reset && r.dropped) r = this.#log.read(null);
    this.#cursor = r.cursor;
    this.#items = this.#log.items;
    let changed = r.added.length > 0;
    if (r.reset) {
      this.#scanned = this.#found = this.#lrMax = this.#lrDone = 0;
      this.#clear();
      changed = true;
    }
    const spe = Math.max(1, runSpe > 0 ? runSpe : this.#historySpe());
    if (spe !== this.#spe) {
      this.#spe = spe;
      this.#clear();
      changed = true;
    }
    if (changed) this.rev++;
  }

  #clear() {
    this.#mapped.clear();
    this.#smoothed.clear();
  }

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

  /** Raw points and extent for `field`. */
  raw(field: StepField): Track {
    let m = this.#mapped.get(field);
    if (!m) this.#mapped.set(field, (m = { pts: [], ext: noExtent(), done: 0 }));
    const get = STEP[field];
    for (let i = m.done; i < this.#items.length; i++) {
      const s = this.#items[i]!;
      const p = { x: s.step / this.#spe, y: get(s) };
      m.pts.push(p);
      widen(m.ext, p.y);
    }
    m.done = this.#items.length;
    return m;
  }

  /** EMA-smoothed points and extent for `field` (or raw track when `alpha <= 0`). */
  smoothed(field: StepField, alpha: number): Track {
    const raw = this.raw(field);
    if (alpha <= 0) return raw;
    const key = `${field}|${alpha}`;
    let s = this.#smoothed.get(key);
    if (!s) this.#smoothed.set(key, (s = new Smoother(alpha)));
    s.sync(raw.pts);
    return s;
  }

  /** Maximum learning rate observed so far (0 when none > 0). */
  lrMax(): number {
    for (let i = this.#lrDone; i < this.#items.length; i++) {
      if (this.#items[i]!.lr > this.#lrMax) this.#lrMax = this.#items[i]!.lr;
    }
    this.#lrDone = this.#items.length;
    return this.#lrMax;
  }
}

export type EpochField = 'map50_95' | 'map50' | 'precision' | 'recall';

/** Incremental per-epoch chart series. */
export class EpochSeries {
  #log: AppendLog<Epoch>;
  #cursor: LogCursor | null = null;
  #pts: Record<EpochField, Pt[]> = { map50_95: [], map50: [], precision: [], recall: [] };
  rev = 0;

  constructor(log: AppendLog<Epoch>) {
    this.#log = log;
  }

  get epochs(): readonly Epoch[] {
    return this.#log.items;
  }

  sync(): void {
    let r = this.#log.read(this.#cursor);
    if (!r.reset && r.dropped) r = this.#log.read(null);
    this.#cursor = r.cursor;
    if (r.reset) this.#pts = { map50_95: [], map50: [], precision: [], recall: [] };
    else if (!r.added.length) return;
    for (const e of r.added) {
      this.#pts.map50_95.push({ x: e.epoch, y: e.val.map50_95 });
      this.#pts.map50.push({ x: e.epoch, y: e.val.map50 });
      this.#pts.precision.push({ x: e.epoch, y: e.val.precision });
      this.#pts.recall.push({ x: e.epoch, y: e.val.recall });
    }
    this.rev++;
  }

  points(field: EpochField): Pt[] {
    return this.#pts[field];
  }
}

const STEPS = [1, 2, 5];

/** Live chart x-domain: "So far" expands in 5/10/20/50… steps up to `planned`. */
export function liveHorizon(observed: number, planned: number, mode: 'observed' | 'full'): [number, number] {
  if (mode === 'full' || planned <= 0) return runHorizon(observed, planned, mode);
  const need = Math.max(1, Math.ceil(observed));
  for (let p = 1; ; p *= 10)
    for (const s of STEPS) {
      const end = s * p;
      if (end >= 5 && end >= need) return [0, Math.min(planned, end)];
    }
}
