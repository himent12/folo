// Unit tests for Run & Runs pure logic: metric series, readings, resolved settings, warnings, queueActions, and listState.
import { afterEach, describe, expect, it } from 'vitest';
import { AppendLog } from '$lib/api/appendLog';
import { resolveTrain } from '$lib/api/mock/runs';
import { stepsPerEpoch } from '$lib/api/progress';
import type { Epoch, LogLine, ResolvedTrain, Run, Step, TrainConfig } from '$lib/api/types';
import { smooth, type Pt } from '$lib/charts/downsample';
import { scoresTitle } from '$lib/evaluated';
import { toast } from '$lib/ui/toast';
import { startFrom } from '../RunCompare';
import { DEFAULT_STATE, emptyFilterSummary, leftForRun, readState, returnQuery, sortRuns, writeState } from '../runs/listState';
import { queueItems, queueToastKey, queueWait, REMOVE_LABEL, removedToast, removeDescription } from './queueActions';
import { epochsDone, failedTitle, failureSummary, goneEvalOn, lrParts, mosaicOffText, stepEpoch } from './readings';
import {
  accumulationText, batchSetting, closeMosaicSetting, decaySetting, effectiveBatchSetting, effectiveCloseMosaic,
  emaSetting, lrSetting, momentumSetting, optimizerSetting, resolvedRows, settingText, warmupSetting,
} from './resolved';
import { countNonPositive, EpochSeries, joinExtents, liveHorizon, Smoother, StepSeries, type StepField } from './runModel';
import { makeLog, SHORT_WARN, WARMUP_WARN } from './testHelpers';
import { minimumEpochs, plain, scheduleTitle, scheduleWarnings, sentences, shortCause, suggestedEpochs, WarningsLog } from './warnings';

afterEach(() => { for (const t of [...toast.items]) toast.dismiss(t.id); });

function rng(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), a | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function randVal(r: () => number, scale: number): number {
  const u = r();
  if (u < 0.004) return NaN;
  if (u < 0.006) return Infinity;
  if (u < 0.01) return 0;
  if (u < 0.012) return -r();
  return r() * scale * (1 + 10 * r() ** 8);
}
const randStep = (r: () => number, i: number, spe: number): Step =>
  ({ step: i + 1, epoch: Math.floor(i / spe) + 1, loss: { total: randVal(r, 8), box: randVal(r, 3), cls: randVal(r, 2), dfl: randVal(r, 1.5) }, lr: randVal(r, 0.01), imgs_per_s: randVal(r, 400), eta_s: null }) as unknown as Step;
const STEP_FIELDS: Record<StepField, (s: Step) => number> = {
  total: (s) => s.loss.total, box: (s) => s.loss.box, cls: (s) => s.loss.cls, dfl: (s) => s.loss.dfl, lr: (s) => s.lr, ips: (s) => s.imgs_per_s,
};
function fullSeries(steps: Step[], runSpe: number, f: StepField, alpha: number): Pt[] {
  const spe = Math.max(1, stepsPerEpoch({ steps_per_epoch: runSpe }, steps));
  return smooth(steps.map((s) => ({ x: s.step / spe, y: STEP_FIELDS[f](s) })), alpha);
}
function fullExtent(lists: Pt[][], positive: boolean): [number, number] | null {
  let lo = Infinity, hi = -Infinity;
  for (const pts of lists) for (const p of pts) { if (!Number.isFinite(p.y) || (positive && p.y <= 0)) continue; if (p.y < lo) lo = p.y; if (p.y > hi) hi = p.y; }
  return Number.isFinite(lo) ? [lo, hi] : null;
}
function samePts(a: readonly Pt[], b: readonly Pt[]) {
  expect(a.length).toBe(b.length);
  for (let i = 0; i < a.length; i++) if (!Object.is(a[i]!.x, b[i]!.x) || !Object.is(a[i]!.y, b[i]!.y)) throw new Error(`point ${i}: ${a[i]!.x},${a[i]!.y} vs ${b[i]!.x},${b[i]!.y}`);
}

describe('metricSeries (Smoother, StepSeries, EpochSeries, liveHorizon)', () => {
  it('matches smooth() bit for bit across random chunk sizes', () => {
    for (const alpha of [0.6, 0.9, 0.98, 0.999]) {
      const r = rng(Math.round(alpha * 1000));
      const pts: Pt[] = Array.from({ length: 20_000 }, (_, i) => ({ x: i / 7, y: randVal(r, 5) }));
      const s = new Smoother(alpha);
      for (let n = 0; n < pts.length; ) { n = Math.min(pts.length, n + 1 + Math.floor(r() * 40)); s.sync(pts.slice(0, n)); }
      samePts(s.pts, smooth(pts, alpha));
    }
  });

  it('matches StepSeries full recomputation, handles replace/rewind/spe updates, and counts non-positive values', () => {
    const r = rng(7), SPE = 37, log = new AppendLog<Step>(), series = new StepSeries(log), all: Step[] = [];
    let batches = 0;
    for (let i = 0; i < 12_000; ) {
      const n = 1 + Math.floor(r() * 25);
      for (let k = 0; k < n; k++, i++) { const s = randStep(r, i, SPE); all.push(s); log.push(s); }
      const runSpe = i < 500 ? 0 : SPE;
      series.sync(runSpe);
      if (batches++ % (i < 2000 ? 1 : 40) !== 0) continue;
      for (const alpha of [0, 0.6, 0.98]) {
        for (const f of ['total', 'box', 'cls', 'dfl'] as const) samePts(series.smoothed(f, alpha).pts, fullSeries(all, runSpe, f, alpha));
        const lists = [...(alpha > 0 ? [fullSeries(all, runSpe, 'total', 0)] : []), ...(['total', 'box', 'cls', 'dfl'] as const).map((f) => fullSeries(all, runSpe, f, alpha))];
        const tracks = [...(alpha > 0 ? [series.raw('total').ext] : []), ...(['total', 'box', 'cls', 'dfl'] as const).map((f) => series.smoothed(f, alpha).ext)];
        for (const positive of [false, true]) expect(joinExtents(tracks, positive)).toEqual(fullExtent(lists, positive));
      }
      samePts(series.smoothed('ips', 0.9).pts, fullSeries(all, runSpe, 'ips', 0.9));
      samePts(series.raw('lr').pts, fullSeries(all, runSpe, 'lr', 0));
      expect(series.lrMax()).toBe(all.reduce((m, s) => (s.lr > m ? s.lr : m), 0));
    }

    const r2 = rng(11), log2 = new AppendLog<Step>(), s2 = new StepSeries(log2);
    let steps = Array.from({ length: 900 }, (_, i) => randStep(r2, i, 50));
    log2.replace(steps); s2.sync(0);
    const rev = s2.rev;
    samePts(s2.smoothed('total', 0.98).pts, fullSeries(steps, 0, 'total', 0.98));
    steps = steps.filter((s) => s.epoch <= 10);
    log2.replace(steps); s2.sync(0);
    expect(s2.rev).toBeGreaterThan(rev);
    samePts(s2.smoothed('total', 0.98).pts, fullSeries(steps, 0, 'total', 0.98));
    s2.sync(40);
    samePts(s2.smoothed('box', 0.9).pts, fullSeries(steps, 40, 'box', 0.9));
    const before = s2.rev;
    s2.sync(40);
    expect(s2.rev).toBe(before);

    log2.replace([
      { step: 1, epoch: 1, loss: { total: 0, box: -0.5, cls: 1, dfl: NaN }, lr: 1e-3, imgs_per_s: 10, eta_s: null } as unknown as Step,
      { step: 2, epoch: 1, loss: { total: 1.5, box: 0, cls: 0.5, dfl: 0.2 }, lr: 1e-3, imgs_per_s: 10, eta_s: null } as unknown as Step,
    ]);
    s2.sync(10);
    expect(['total', 'box', 'cls', 'dfl'].map((f) => s2.raw(f as StepField).ext.nonPos)).toEqual([1, 2, 0, 0]);
    expect(countNonPositive((['total', 'box', 'cls', 'dfl'] as const).map((f) => s2.raw(f).ext))).toBe(3);
  });

  it('appends EpochSeries, resets on rewind, and steps live horizons cleanly', () => {
    const log = new AppendLog<Epoch>(), series = new EpochSeries(log);
    const ep = (n: number) => ({ epoch: n, val: { map50_95: n / 100, map50: n / 50, precision: 0.5, recall: 0.4 } }) as unknown as Epoch;
    for (let n = 1; n <= 30; n++) (log.push(ep(n)), series.sync());
    expect(series.points('map50_95').map((p) => p.x)).toEqual(Array.from({ length: 30 }, (_, i) => i + 1));
    log.replace([ep(1), ep(2)]); series.sync();
    expect(series.points('map50').map((p) => p.y)).toEqual([1 / 50, 2 / 50]);
    for (const observed of [0, 0.2, 1, 3.4]) expect(liveHorizon(observed, 5, 'observed')).toEqual([0, 5]);
    expect([1, 5.5, 11, 21, 51, 201].map((o) => liveHorizon(o, 300, 'observed')[1])).toEqual([5, 10, 20, 50, 100, 300]);
    expect(liveHorizon(3, 300, 'full')).toEqual([0, 300]);
  });
});

describe('readings: failure copy and goneEvalOn', () => {
  it('derives failedTitle, maps failureSummary codes, and infers goneEvalOn split', () => {
    expect(failedTitle({ epoch: 1, step: 25, steps_per_epoch: 13 })).toBe('Failed in epoch 2');
    expect(failedTitle({ epoch: 2, step: 25, steps_per_epoch: 13 })).toBe('Failed in epoch 2');
    expect(failedTitle({ epoch: 0, step: 0, steps_per_epoch: 0 })).toBe('Failed before training started');
    expect(failureSummary('data_error', 'bccd-copy')).toBe('Files of dataset bccd-copy went missing or changed during training.');
    expect(failureSummary('training_failed', 'x')).toBe('Training diverged or produced no usable batch.');
    expect(failureSummary(undefined, 'x')).toBeNull();
    expect(failureSummary('data_error', 'gone-soon', false)).toBe('The files of dataset gone-soon are missing or could not be read.');
    expect(failureSummary('io_error', 'x', false)).toBe('Reading or writing a file failed.');
    expect(failureSummary('some_new_code', 'x')).toBeNull();

    expect(scoresTitle(goneEvalOn('bccd', [makeLog('epoch 1/3: loss 13.998')]))).toBe('Validation');
    const onTrain = goneEvalOn('bccd', [makeLog('the dataset has no validation images; validating on the training split', 'warn')]);
    expect(scoresTitle(onTrain)).toBe('Training-split');
    expect(onTrain.fallback?.message).toBe('bccd has no validation images');
  });
});

describe('resolved: resolveTrain and Run › Config wording', () => {
  const cfg = { optimizer: 'auto', lr0: 0.01, batch: 8, epochs: 30, augment: { close_mosaic: 10 } } as TrainConfig;
  const r = resolveTrain({ ...cfg, imgsz: 640 } as TrainConfig, 1000, 3, 16);

  it('resolves auto/named/folo2 optimizers and formats resolved, requested, and unresolved settings', () => {
    expect(r).toMatchObject({ optimizer: 'musgd', lr0: 0.01, momentum: 0.937, betas: null, warmup_bias_lr: 0.1, batch: 8, accumulate: 8, nbs: 64, optimizer_steps_per_epoch: 16, warmup_iters: 48, lrf: 0.01, cos_lr: false, close_mosaic: 10 });
    expect(r.weight_decay).toBeCloseTo(0.0005, 12);
    const short = { ...cfg, epochs: 15 } as TrainConfig;
    const rs = resolveTrain(short, 1000, 3, 16);
    expect([rs.close_mosaic, effectiveCloseMosaic({ config: short, resolved: rs })]).toEqual([7, 7]);
    expect(resolveTrain({ ...cfg, optimizer: 'sgd', lr0: 0.02 } as TrainConfig, 1000, 3, 16)).toMatchObject({ optimizer: 'sgd', lr0: 0.02, momentum: 0.937, betas: null });

    const scratch = resolveTrain({ ...cfg, arch: 'folo2-n' } as TrainConfig, 1000, 3, 16);
    expect(scratch).toMatchObject({ optimizer: 'musgd', lr0: 0.012, musgd: { muon: 0.5, sgd: 0.5, cls_lr: 3 } });
    expect(scratch.weight_decay).toBeCloseTo(0.004, 12);
    const transfer = resolveTrain({ ...cfg, arch: 'folo2-n', weights: 'm_v2' } as TrainConfig, 1000, 3, 16);
    expect(transfer).toMatchObject({ optimizer: 'musgd', lr0: 0.01, musgd: { muon: 0.2, sgd: 1, cls_lr: 3 } });
    expect(transfer.weight_decay).toBeCloseTo(0.004, 12);
    const adamw = resolveTrain({ ...cfg, arch: 'folo2-n', optimizer: 'adamw' } as TrainConfig, 1000, 3, 16);
    expect(adamw).toMatchObject({ optimizer: 'adamw', lr0: 0.01 });
    expect(adamw.weight_decay).toBeCloseTo(0.0005, 12);

    expect(optimizerSetting(cfg, r)).toEqual({ value: 'MuSGD', note: '(auto)' });
    expect(settingText(lrSetting(cfg, r))).toBe('0.01');
    expect(settingText(lrSetting({ ...cfg, lr0: 0.002 } as TrainConfig, r))).toBe('0.01 (requested 0.002)');
    expect(batchSetting(cfg, r).value).toBe('8');
    expect(settingText(effectiveBatchSetting(r))).toBe('64 (8 × 8)');
    expect(accumulationText(4, 16)).toBe('4 batches per optimizer step · effective batch 64');
    expect(settingText(warmupSetting(r))).toBe('48 optimizer steps (3 epochs)');
    expect(settingText(warmupSetting({ ...r, warmup_iters: 1, optimizer_steps_per_epoch: 1 }))).toBe('1 optimizer step (1 epoch)');
    expect(settingText(warmupSetting({ ...r, warmup_iters: 100 }))).toBe('100 optimizer steps (6.3 epochs)');
    expect(decaySetting(r).value).toBe('Linear to 1%');
    expect(momentumSetting(r)).toEqual(['Momentum', { value: '0.937' }]);
    expect(momentumSetting(resolveTrain({ ...cfg, optimizer: 'adamw' } as TrainConfig, 1000, 3, 16))).toEqual(['Betas', { value: '0.937 · 0.999' }]);

    const sgd = { ...cfg, optimizer: 'sgd' } as TrainConfig, rSgd = resolveTrain(sgd, 1000, 3, 16);
    expect(optimizerSetting(sgd, rSgd)).toEqual({ value: 'SGD', note: undefined });
    expect(lrSetting(sgd, rSgd)).toEqual({ value: '0.01' });
    expect(momentumSetting(rSgd)).toEqual(['Momentum', { value: '0.937' }]);
    expect(optimizerSetting(cfg, null)).toEqual({ value: 'Auto', about: 'MuSGD for every run' });
    expect(lrSetting(cfg, undefined)).toEqual({ value: '0.01' });
    expect(batchSetting(cfg, null)).toEqual({ value: '8' });
  });

  it('caps close_mosaic and formats EMA window (round-half-to-even) and MuSGD step weights', () => {
    for (const [epochs, close, res, expectedN, expectedText] of [
      [15, 10, null, 7, 'last 7 epochs (requested 10)'], [100, 10, null, 10, 'last 10 epochs'], [2, 1, null, 1, 'last 1 epoch'],
      [1, 10, null, 0, 'never (requested 10)'], [1, 1, null, 0, 'never (requested 1)'], [20, 0, null, 0, 'never'],
      [15, 10, { close_mosaic: 6 }, 6, 'last 6 epochs (requested 10)'], [15, 10, {}, 7, 'last 7 epochs (requested 10)'],
    ] as const) {
      const run = { config: { epochs, augment: { close_mosaic: close } } as TrainConfig, resolved: res as ResolvedTrain | null };
      expect([effectiveCloseMosaic(run), settingText(closeMosaicSetting(run))]).toEqual([expectedN, expectedText]);
    }

    const tune = { ...cfg, epochs: 100, weights: 'folo-s.folo' } as TrainConfig;
    expect(resolveTrain(tune, 205, 3, 4)).toMatchObject({ ema_tau: 20 });
    expect(resolveTrain(tune, 205, 3, 4).ema_decay).toBeCloseTo(0.99, 12);
    expect(resolveTrain({ ...tune, weights: null }, 205, 3, 4)).toMatchObject({ ema_decay: 0.9999, ema_tau: 2000 });
    expect(resolveTrain(tune, 205, 3, 400)).toMatchObject({ ema_decay: 0.9999, ema_tau: 2000 });
    for (const [decay, expected] of [
      [r.ema_decay, 'window 10000 steps'], [0.99, 'window 100 steps'], [1 - 1 / 350, 'window 350 steps'],
      [0, 'window 1 step'], [0.6, 'window 2 steps'], [1 - 1 / 4.5, 'window 4 steps'], [1 - 1 / 3.5, 'window 4 steps'],
    ] as const) expect(emaSetting({ ...r, ema_decay: decay })).toEqual({ value: expected });

    const { ema_decay: _, ema_tau: __, ...noEma } = r;
    expect(emaSetting(noEma)).toBeNull();
    expect(emaSetting({ ...r, ema_decay: null as unknown as number })).toBeNull();
    expect(r.musgd).toEqual({ muon: 0.5, sgd: 0.5, cls_lr: 3 });
    expect(resolveTrain(tune, 1000, 3, 16).musgd).toEqual({ muon: 0.2, sgd: 1, cls_lr: 3 });
    expect(resolveTrain({ ...cfg, optimizer: 'musgd' } as TrainConfig, 1000, 3, 16).musgd).toEqual({ muon: 0.2, sgd: 1, cls_lr: 3 });
    expect(resolveTrain({ ...cfg, optimizer: 'sgd' } as TrainConfig, 1000, 3, 16).musgd).toBeUndefined();
    const musgdRow = (x: ResolvedTrain) => resolvedRows(x).find(([label]) => label === 'MuSGD steps')?.[1].value;
    expect(musgdRow(r)).toBe('muon 0.5 · sgd 0.5');
    const { musgd: ___, ...noMusgd } = r;
    expect(musgdRow(noMusgd)).toBeUndefined();
  });
});

describe('warnings & WarningsLog', () => {
  it('detects schedule warnings, computes epoch suggestions, rewrites plain text, and syncs WarningsLog incrementally', () => {
    expect(scheduleWarnings([makeLog('FOLO 0.1.0'), makeLog(SHORT_WARN, 'warn'), makeLog(WARMUP_WARN, 'warn'), makeLog('epoch 1/5'), makeLog(SHORT_WARN, 'warn')])).toEqual([SHORT_WARN, WARMUP_WARN]);
    expect(scheduleWarnings([makeLog('data loader stalled 140 ms', 'warn'), makeLog(SHORT_WARN, 'info')])).toEqual([]);
    expect(sentences(WARMUP_WARN)).toBe("Warmup takes 75 of the run's 125 optimizer steps, so the learning rate reaches lr0 only in the second half of the run. Lower warmup_epochs (now 3) or train for more epochs.");
    expect(sentences(SHORT_WARN)).toMatch(/^This run takes only 125 optimizer steps \(5 epochs × 25: 800 training images, batch 32\)\. A detector .* pretrained weights\.$/);
    expect(sentences('')).toBe('');
    expect(plain(SHORT_WARN)).toMatch(/^This run takes only 125 optimizer steps \(25 per epoch: 800 training images, batch 32\)\. A detector /);
    for (const w of [SHORT_WARN, WARMUP_WARN]) expect(plain(w)).not.toMatch(/lr0|warmup_epochs/);

    expect(minimumEpochs([SHORT_WARN])).toBe(8);
    expect(minimumEpochs(['this run takes only 90 optimizer steps (3 epochs × 30: 480 training images, batch 16); …'])).toBe(7);
    expect(minimumEpochs(['this run takes only 125 optimizer steps (5 epochs × 25: …); … Train for at least 8 epochs, add images, or start from pretrained weights'])).toBe(8);
    expect(minimumEpochs(["warmup takes 70 of the run's 125 optimizer steps, …; lower warmup_epochs (now 3) or train for more epochs"])).toBeNull();
    expect(suggestedEpochs(['this run takes only 195 optimizer steps (15 epochs × 13: 200 training images, batch 16); …'], 15)).toBe(30);
    expect(suggestedEpochs(['this run takes only 180 optimizer steps (60 epochs × 3: 40 training images, batch 16); …'], 60)).toBe(150);
    expect(suggestedEpochs([SHORT_WARN], 5)).toBe(10);
    expect(suggestedEpochs([WARMUP_WARN], 5)).toBeNull();

    expect([shortCause([SHORT_WARN, WARMUP_WARN]), shortCause([WARMUP_WARN]), shortCause([])]).toEqual(['125 optimizer steps', 'warmup takes 75 of 125 optimizer steps', '']);
    expect([scheduleTitle([SHORT_WARN, WARMUP_WARN]), scheduleTitle([WARMUP_WARN])]).toEqual(['Too short to learn:', 'Mostly warmup:']);
    const zero = 'this run takes only 0 optimizer steps (0 epochs × 0: 0 training images, batch 16); Train for at least 1 epochs';
    const oneP = 'this run takes only 1 optimizer steps (1 epochs × 1: 4 training images, batch 16); Train for at least 200 epochs';
    const oneS = 'this run takes only 1 optimizer step (1 epoch × 1: 4 training images, batch 16); Train for at least 200 epochs';
    const two = 'this run takes only 2 optimizer steps (2 epochs × 1: 4 training images, batch 16); Train for at least 200 epochs';
    expect(scheduleWarnings([makeLog(oneP, 'warn'), makeLog(oneS, 'warn')])).toEqual([oneP, oneS]);
    expect([shortCause([zero]), shortCause([oneP]), shortCause([oneS]), shortCause([two])]).toEqual(['0 optimizer steps', '1 optimizer step', '1 optimizer step', '2 optimizer steps']);
    expect(shortCause(["warmup takes 1 of the run's 1 optimizer steps"])).toBe('warmup takes 1 of 1 optimizer step');
    expect(shortCause(["warmup takes 1 of the run's 2 optimizer steps"])).toBe('warmup takes 1 of 2 optimizer steps');
    expect(plain(oneP)).toMatch(/^This run takes only 1 optimizer step \(1 per epoch: 4 training images, batch 16\)\./);
    expect(plain(oneS)).toMatch(/^This run takes only 1 optimizer step \(1 per epoch: 4 training images, batch 16\)\./);
    expect(minimumEpochs([oneS])).toBe(200);
    expect([scheduleTitle([SHORT_WARN], true), scheduleTitle([WARMUP_WARN], true)]).toEqual(['More epochs would likely improve this:', 'Mostly warmup:']);
    expect(plain(SHORT_WARN, true)).not.toMatch(/mAP near 0|learn anything/);
    expect(plain(SHORT_WARN, true)).toContain('usually needs a few hundred steps before it stops improving');

    let seed = 9, n = 0;
    const rnd = () => (seed = (seed * 1103515245 + 12345) % 2 ** 31) / 2 ** 31;
    const log = new AppendLog<LogLine>(), wl = new WarningsLog();
    const nextLine = (): LogLine => {
      const u = rnd(), t = `t${n++}`;
      if (u < 0.01) return makeLog(SHORT_WARN, 'warn', t);
      if (u < 0.02) return makeLog(WARMUP_WARN, 'warn', t);
      if (u < 0.03) return makeLog(SHORT_WARN, 'info', t);
      return makeLog(`line ${n}`, u < 0.1 ? 'warn' : 'info', t);
    };
    let last: string[] | undefined;
    for (let round = 0; round < 400; round++) {
      for (let k = Math.floor(rnd() * 30); k >= 0; k--) log.push(nextLine());
      if (log.length > 300) log.trimFront(log.length - 300);
      if (round % 97 === 96) log.replace(log.items.slice(50));
      const got = wl.sync(log);
      expect(got).toEqual(scheduleWarnings(log.items));
      if (last && JSON.stringify(last) === JSON.stringify(got)) expect(got).toBe(last);
      last = got;
    }
  });
});

describe('queueActions & runs/listState', () => {
  it('builds queue menu items, sums queueWait, formats removeDescription, and deduplicates queue toasts', () => {
    const labels = (...a: Parameters<typeof queueItems>) => queueItems(...a).map((i) => i.label);
    const noop = () => {};
    expect(labels(2, 3, { name: 'live' }, noop, noop)).toEqual(['Start next', 'Move up', 'Move down', REMOVE_LABEL]);
    expect(labels(1, 2, { name: 'live' }, noop, noop)).toEqual(['Move down', REMOVE_LABEL]);
    expect(labels(2, 2, { name: 'live' }, noop, noop)).toEqual(['Start next', 'Move up', REMOVE_LABEL]);
    expect(labels(1, 1, null, noop, noop)).toEqual(['Start now', REMOVE_LABEL]);
    expect(queueItems(1, 1, null, noop, noop).at(-1)?.danger).toBe(true);

    expect(queueWait(420, [{ lo: 3000, hi: 3600 }])).toEqual({ lo: 3420, hi: 4020, known: true });
    expect(queueWait(undefined, [{ lo: 60, hi: 120 }])).toEqual({ lo: 60, hi: 120, known: true });
    expect(queueWait(420, [null])).toEqual({ lo: 420, hi: 420, known: false });
    expect(queueWait(null, [{ lo: 60, hi: 120 }])).toEqual({ lo: 60, hi: 120, known: false });
    expect(queueWait(null, [null])).toBeNull();
    expect(queueWait(undefined, [])).toBeNull();

    expect(removeDescription({ started: null })).toMatch(/nothing is lost: it leaves the queue and the runs list/);
    expect(removeDescription({ started: '2026-11-07T06:00:03Z' })).toMatch(/keeps what it trained so far/);
    toast.success('Queued q-two', '1st in queue', undefined, { key: queueToastKey('run_q2') });
    toast.success('Queued q-three', '2nd in queue', undefined, { key: queueToastKey('run_q3') });
    removedToast({ id: 'run_q2', name: 'q-two' });
    expect(toast.items.map((t) => t.title)).toEqual(['Queued q-three', 'Removed q-two from the queue']);
  });

  it('round-trips Runs URL state, deduplicates sel, summarizes empty filters, sorts stably, and restores on return', () => {
    const s = { filter: 'failed', q: 'bccd copy', sort: 'map', dir: 'asc', sel: ['run_a', 'run_b'] } as const;
    const q = writeState({ ...s, sel: [...s.sel] });
    expect(q).toBe('status=failed&q=bccd+copy&sort=map&dir=asc&sel=run_a,run_b');
    expect(readState(new URLSearchParams(q))).toEqual(s);
    expect(writeState(DEFAULT_STATE)).toBe('');
    expect(readState(new URLSearchParams('status=stopped&sort=name&dir=up&q=bc%0Acd&sel=a,b,c,d,e'))).toEqual({ ...DEFAULT_STATE, q: 'bccd', sel: ['a', 'b', 'c', 'd'] });
    expect(readState(new URLSearchParams('sel=run_a,run_a')).sel).toEqual(['run_a']);
    expect(readState(new URLSearchParams('sel=,run_a,,run_a,')).sel).toEqual(['run_a']);
    expect(readState(new URLSearchParams('sel=a,a,b,a,c,b,d,e')).sel).toEqual(['a', 'b', 'c', 'd']);
    expect(writeState({ ...DEFAULT_STATE, sel: ['a', 'a', 'b', 'c', 'b', 'd', 'e'] })).toBe('sel=a,b,c,d');

    expect(emptyFilterSummary({ filter: 'failed', q: 'bccd' })).toBe('No failed runs match "bccd".');
    expect(emptyFilterSummary({ filter: 'active', q: '  ' })).toBe('No active runs right now.');
    expect(emptyFilterSummary({ filter: 'all', q: 'bccd' })).toBe('No runs match "bccd".');
    expect(emptyFilterSummary({ filter: 'all', q: '' })).toBe('Try another status filter or search term.');

    const mk = (id: string, o: Partial<Run> = {}) => ({ id, status: 'completed', created: '2026-11-11T10:00:00Z', started: null, finished: null, best: null, epoch: 0, epochs: 5, step: 0, steps_per_epoch: 0, ...o }) as Run;
    const runs = [mk('a', { best: { epoch: 1, map50_95: 0.2 }, created: '2026-11-11T10:00:03Z' }), mk('b', { created: '2026-11-11T10:00:02Z' }), mk('c', { best: { epoch: 2, map50_95: 0.5 }, created: '2026-11-11T10:00:01Z' })];
    expect(sortRuns(runs, 'map', 'desc').map((r) => r.id)).toEqual(['c', 'a', 'b']);
    expect(sortRuns(runs, 'map', 'asc').map((r) => r.id)).toEqual(['a', 'c', 'b']);
    expect(sortRuns(runs, 'created', 'asc').map((r) => r.id)).toEqual(['c', 'b', 'a']);
    const withBad = [mk('bad-date', { created: 'not-a-date', best: { epoch: 1, map50_95: Number.NaN } }), ...runs];
    expect(sortRuns(withBad, 'created', 'asc').map((r) => r.id)).toEqual(['c', 'b', 'a', 'bad-date']);
    expect(sortRuns(withBad, 'created', 'desc').map((r) => r.id)).toEqual(['a', 'b', 'c', 'bad-date']);
    expect(sortRuns(withBad, 'map', 'asc').map((r) => r.id)).toEqual(['a', 'c', 'bad-date', 'b']);
    expect(sortRuns(withBad, 'map', 'desc').map((r) => r.id)).toEqual(['c', 'a', 'bad-date', 'b']);

    leftForRun(4, 'sel=run_a,run_b');
    expect(returnQuery(5, new URLSearchParams())).toBe('sel=run_a,run_b');
    expect(returnQuery(5, new URLSearchParams())).toBeNull();
    leftForRun(4, 'sel=run_a,run_b');
    expect(returnQuery(5, new URLSearchParams('q=bccd'))).toBeNull();
    leftForRun(4, 'sel=run_a,run_b');
    expect(returnQuery(6, new URLSearchParams())).toBeNull();
  });

  it('computes mosaicOffText, startFrom, lrParts, and stepEpoch', () => {
    const ended = (s: string) => (s === 'stopped' || s === 'failed' ? s : null);
    const say = (s: string, ep: number, live: boolean, n = 1, eps = 3) => mosaicOffText(n, eps, epochsDone(s, ep), live, false, ended(s)).cap;
    const part = (s: string, ep: number) => mosaicOffText(1, 3, epochsDone(s, ep), false, false, ended(s), 2.25);
    expect([
      say('running', 2, true), say('stopping', 2, true), say('running', 3, true), say('failed', 2, false), say('failed', 3, false),
      part('stopped', 2).cap, mosaicOffText(1, 3, 2, false, false, 'stopped', 2).cap,
      say('completed', 3, false), say('stopped', 1, false), say('stopped', 2, false), say('stopped', 3, false), say('stopped', 3, false, 2, 4),
      mosaicOffText(10, 100, 38, true).cap, mosaicOffText(10, 100, 38, false).cap, mosaicOffText(10, 100, 93, true).cap,
      mosaicOffText(1, 20, 19, true).cap, mosaicOffText(7, 15, 15, false).cap, mosaicOffText(1, 20, 20, false).full,
      mosaicOffText(10, 2000, 256, false, true).cap, mosaicOffText(10, 100, 95, false, true).cap,
      mosaicOffText(2, 4, 3, false, false, 'stopped').full, epochsDone('queued', 0),
    ]).toEqual([
      'Mosaic off after epoch 2', 'Mosaic off after epoch 2', 'Mosaic off · final epoch', 'Failed before mosaic off', 'Failed before mosaic off',
      'Mosaic off from epoch 3', 'Stopped before mosaic off', 'Last 1 epoch: mosaic off', 'Stopped before mosaic off', 'Stopped before mosaic off',
      'Last 1 epoch: mosaic off', 'Mosaic off from epoch 3', 'Mosaic off after epoch 90', 'Mosaic off after epoch 90', 'Mosaic off · final 10 epochs',
      'Mosaic off · final epoch', 'Last 7 epochs: mosaic off', 'Last 1 epoch: mosaic off', 'Stopped early, before mosaic off', 'Mosaic off from epoch 91',
      'Mosaic off from epoch 3 until the run stopped after epoch 3', 0,
    ]);
    expect(part('failed', 3)).toEqual({ cap: 'Mosaic off from epoch 3', full: 'Mosaic off from epoch 3 until the run failed part-way through epoch 3' });

    const models = [{ id: 'm_shapes_n', name: 'shapes-n' }];
    expect([startFrom('m_shapes_n', models), startFrom(null, models), startFrom('', models), startFrom('D:/runs/shapes-n/best.folo', models), startFrom('C:\\runs\\x\\last.folo', models), startFrom('m_gone', undefined)])
      .toEqual(['shapes-n', null, null, 'best.folo', 'last.folo', 'm_gone']);
    expect([lrParts(3.42e-4), lrParts(0.01), lrParts(25), lrParts(null), lrParts(0)]).toEqual([
      { value: '3.42', unit: '× 10⁻⁴', exp: '−4' }, { value: '1.00', unit: '× 10⁻²', exp: '−2' }, { value: '2.50', unit: '× 10¹', exp: '1' }, { value: '—' }, { value: '0' },
    ]);
    expect([stepEpoch('running', 23.4, 23), stepEpoch('failed', 23.4, 23), stepEpoch('stopped', 23.4, 23), stepEpoch('completed', 100, 100), stepEpoch('failed', 0.2, 0)])
      .toEqual(['ep 24', 'ep 24 (partial)', 'ep 24 (partial)', 'ep 100', 'ep 1 (partial)']);
  });
});
