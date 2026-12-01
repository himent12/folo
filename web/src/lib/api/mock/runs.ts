// Mock training runs: pure functions of RunProfile and wall clock for snapshots, curves, metrics, resolved config, and logs.

import type { ClassMetrics, Epoch, LogLine, Loss, ResolvedTrain, Run, RunStatus, Step, TrainConfig } from '../types';
import { TRAIN_PARAMS } from '$lib/reference';
import { closeMosaicEpochs } from '../progress';
import { COLLECT_MS, RELEASE_MS, releasedAt, runCloudAt, trainAt, type CloudTimeline } from './cloud';
import { gauss, hash, rng, smoothNoise } from './rng';
import { clamp, iso, isoOrNull, mean, r1, r3, r4, r6 } from './util';

export interface RunProfile {
  id: string;
  name: string;
  config: TrainConfig;
  classes: number;
  classNames: string[];
  datasetName?: string;
  classEase: number[];
  stepsPerEpoch: number;
  epochSeconds: number;
  mapMax: number;
  tau: number;
  imgsPerS: number;
  createdAt: number;
  startedAt: number | null;
  terminal?: {
    status: 'completed' | 'stopped' | 'failed';
    atEpoch: number;
    error?: string;
    errorCode?: string;
    at?: number;
    stoppingUntil?: number;
  };
  loop?: boolean;
  modelId?: string;
  device: string;
  resolved?: ResolvedTrain;
  neverStarted?: boolean;
  cloud?: CloudTimeline;
  maxPreemptRetries?: number;
}

export const GPU_NAME = 'NVIDIA GeForce RTX 4080 SUPER';

type Timing = Pick<RunProfile, 'createdAt' | 'startedAt' | 'terminal' | 'epochSeconds' | 'config' | 'cloud'>;

export const totalSeconds = (p: Pick<RunProfile, 'config' | 'epochSeconds'>) => p.config.epochs * p.epochSeconds;

export function trainEnd(p: Timing): number {
  const start = p.cloud ? trainAt(p.cloud) : (p.startedAt ?? p.createdAt);
  return start + (p.terminal ? p.terminal.atEpoch * p.epochSeconds : totalSeconds(p)) * 1000;
}

export const cloudOf = (p: Timing & { cloud: CloudTimeline }, now: number) => runCloudAt(p.cloud, trainEnd(p), p.epochSeconds * 1000, now);
export const cloudFinish = (p: Timing & { cloud: CloudTimeline }) => releasedAt(p.cloud, trainEnd(p));

export function progressAt(p: RunProfile, now: number): { done: number; status: RunStatus; finishedAt: number | null } {
  if (p.terminal) {
    const t = p.terminal;
    if (t.stoppingUntil !== undefined && now < t.stoppingUntil) return { done: t.atEpoch, status: 'stopping', finishedAt: null };
    return { done: t.atEpoch, status: t.status, finishedAt: t.at ?? (p.startedAt ?? p.createdAt) + t.atEpoch * p.epochSeconds * 1000 };
  }
  if (p.startedAt === null || now < p.startedAt) return { done: 0, status: 'queued', finishedAt: null };
  let elapsed = (now - p.startedAt) / 1000;
  const total = totalSeconds(p);
  if (p.loop) elapsed %= total;
  if (elapsed >= total) {
    const end = p.startedAt + total * 1000 + (p.cloud ? COLLECT_MS + RELEASE_MS : 0);
    return now < end ? { done: p.config.epochs, status: 'running', finishedAt: null } : { done: p.config.epochs, status: 'completed', finishedAt: end };
  }
  return { done: elapsed / p.epochSeconds, status: 'running', finishedAt: null };
}

export function loopStart(p: RunProfile, now: number): number {
  if (!p.loop || p.startedAt === null) return p.startedAt ?? now;
  const total = totalSeconds(p) * 1000;
  return p.startedAt + Math.floor(Math.max(0, now - p.startedAt) / total) * total;
}

// ---------- curves ----------

const seedOf = (p: RunProfile) => hash(p.id);
const closeEpochs = (p: RunProfile) => closeMosaicEpochs(p.config.augment.close_mosaic, p.config.epochs);

export function lrAt(p: RunProfile, epochF: number): number {
  const r = p.resolved;
  const warm = r ? r.warmup_iters / Math.max(1, r.optimizer_steps_per_epoch) : 3;
  const lr0 = r?.lr0 ?? p.config.lr0;
  const lrf = r?.lrf ?? 0.01;
  if (epochF < warm) return lr0 * (0.1 + 0.9 * (epochF / warm));
  const t = Math.min(1, epochF / Math.max(1, p.config.epochs));
  const decay = r?.cos_lr ? 0.5 * (1 + Math.cos(Math.PI * t)) : 1 - t;
  return lr0 * (lrf + (1 - lrf) * decay);
}

export function lossAt(p: RunProfile, epochF: number, noisy: boolean): Loss {
  const s = seedOf(p);
  const closing = Math.max(0, epochF - (p.config.epochs - closeEpochs(p)));
  const close = closing > 0 ? 1 - 0.12 * Math.min(1, closing / 2) : 1;
  const n = (k: number, amp: number) => (noisy ? 1 + amp * smoothNoise(s + k, epochF * 9) + amp * 0.6 * (rng(s + k + Math.floor(epochF * 997))() - 0.5) : 1);
  const k = 0.7 + (0.8 - p.mapMax) * 1.6;
  const t = p.tau / 14;
  const box = (0.92 * k + 1.55 * Math.exp(-epochF / (16 * t))) * close * n(1, 0.05);
  const cls = (0.42 * k + 2.6 * Math.exp(-epochF / (9 * t))) * close * n(2, 0.07);
  const dfl = (0.9 * k + 0.62 * Math.exp(-epochF / (22 * t))) * close * n(3, 0.035);
  return { box: r4(box), cls: r4(cls), dfl: r4(dfl), total: r4(box + cls + dfl) };
}

function mapCurve(p: RunProfile, e: number): number {
  const x = 1 - Math.exp(-(e + 1) / p.tau);
  const closingBoost = Math.max(0, e - (p.config.epochs - closeEpochs(p))) * 0.0022;
  const wobble = 0.012 * smoothNoise(seedOf(p) + 11, e / 2.5) + 0.006 * (rng(seedOf(p) + e * 31)() - 0.5);
  return clamp(p.mapMax * Math.pow(x, 1.35) + closingBoost + wobble * x, 0.001, 0.97);
}

export function epochAt(p: RunProfile, e: number): Epoch {
  const m = mapCurve(p, e);
  const r = rng(seedOf(p) + e * 101);
  const n = p.classes;
  const easeMean = mean(Array.from({ length: n }, (_, c) => p.classEase[c] ?? 1)) || 1;
  const noise = Array.from({ length: n }, (_, c) => rng(seedOf(p) + e * 101 + c * 7));
  const raw = noise.map((cr, c) => (p.classEase[c] ?? 1) / easeMean - 1 + (cr() - 0.5) * 0.03);
  const rawMean = mean(raw);
  const dev = raw.map((d) => d - rawMean);
  const room = dev.reduce((k, d) => (d > 0 ? Math.min(k, (0.98 - m) / (m * d)) : d < 0 ? Math.min(k, (1 - 0.001 / m) / -d) : k), 1);
  const per_class: ClassMetrics[] = dev.map((d, c) => {
    const cr = noise[c]!;
    const cm = m * (1 + room * d);
    return {
      class: c,
      map50: r4(Math.min(0.995, cm * 1.28 + 0.03)),
      map50_95: r4(cm),
      precision: r4(Math.min(0.995, 0.24 + cm * 1.02 + (cr() - 0.5) * 0.03)),
      recall: r4(Math.min(0.99, 0.16 + cm * 1.0 + (cr() - 0.5) * 0.03)),
    };
  });
  const flat = {
    map50: Math.min(0.995, m * 1.3 + 0.035 * (1 - m) + (r() - 0.5) * 0.008),
    precision: Math.min(0.995, 0.25 + m * 1.02 + (r() - 0.5) * 0.02),
    recall: Math.min(0.99, 0.18 + m * 1.0 + (r() - 0.5) * 0.02),
  };
  const avg = (k: 'map50' | 'precision' | 'recall') => (n ? mean(per_class.map((c) => c[k])) : flat[k]);
  const map50 = avg('map50');
  const best_f1_conf = r3(clamp(0.12 + 0.35 * map50 + 0.02 * smoothNoise(seedOf(p) + 22, e), 0.001, 0.999));
  return {
    epoch: e + 1,
    train_loss: lossAt(p, e + 1, false),
    val: { map50: r4(map50), map50_95: r4(m), precision: r4(avg('precision')), recall: r4(avg('recall')), per_class, best_f1_conf },
    duration_s: r1(p.epochSeconds + gauss(r) * 0.25),
  };
}

export function stepAt(p: RunProfile, globalStep: number): Step {
  const epochF = globalStep / p.stepsPerEpoch;
  const r = rng(seedOf(p) + globalStep * 13);
  const total = p.config.epochs * p.stepsPerEpoch;
  const ips = p.imgsPerS * (1 + 0.04 * smoothNoise(seedOf(p) + 5, epochF * 3) + (r() - 0.5) * 0.03);
  return {
    epoch: clamp(Math.ceil(globalStep / p.stepsPerEpoch), 1, p.config.epochs),
    step: globalStep,
    lr: r6(lrAt(p, epochF)),
    loss: lossAt(p, epochF, true),
    imgs_per_s: r1(ips),
    eta_s: Math.max(0, Math.round(((total - globalStep) / p.stepsPerEpoch) * p.epochSeconds)),
  };
}

// ---------- snapshots & history ----------

export function bestOf(p: RunProfile, epochsDone: number): Run['best'] {
  let best: Run['best'] = null;
  for (let e = 0; e < epochsDone; e++) {
    const m = mapCurve(p, e);
    if (!best || m > best.map50_95) best = { epoch: e + 1, map50_95: r4(m) };
  }
  return best;
}

export function toRun(p: RunProfile, now: number): Run {
  const { done, status, finishedAt } = progressAt(p, now);
  const started = p.startedAt === null || (p.cloud && now < p.startedAt) ? null : loopStart(p, now);
  const epochsDone = Math.floor(done);
  const running = status === 'running';
  return {
    id: p.id, name: p.name, status, config: p.config,
    created: iso(p.createdAt), started: isoOrNull(started), finished: isoOrNull(finishedAt),
    epoch: status === 'queued' ? 0 : Math.min(p.config.epochs, running ? epochsDone + 1 : epochsDone),
    epochs: p.config.epochs,
    step: Math.floor(done * p.stepsPerEpoch),
    steps_per_epoch: p.stepsPerEpoch,
    eta_s: running ? Math.round((p.config.epochs - done) * p.epochSeconds) : null,
    best: bestOf(p, epochsDone),
    device: p.cloud && (p.startedAt === null || now < p.startedAt) ? '' : p.device,
    model_id: status === 'completed' || status === 'stopped' ? (p.modelId ?? null) : null,
    error: p.terminal?.error ?? null,
    ...(p.terminal?.errorCode ? { error_code: p.terminal.errorCode } : {}),
    ...(p.cloud ? { cloud: cloudOf({ ...p, cloud: p.cloud }, now) } : {}),
    resolved: p.resolved && started !== null && now >= started && !p.neverStarted ? p.resolved : null,
  };
}

export function history(p: RunProfile, now: number, stride = 4): { steps: Step[]; epochs: Epoch[] } {
  const { done } = progressAt(p, now);
  if (done <= 0) return { steps: [], epochs: [] };
  const lastStep = Math.floor(done * p.stepsPerEpoch);
  const every = Math.max(1, Math.floor(stride));
  const steps: Step[] = [];
  for (let s = 0; s <= lastStep; s += every) steps.push(stepAt(p, s));
  if (lastStep % every !== 0) steps.push(stepAt(p, lastStep));
  return { steps, epochs: Array.from({ length: Math.floor(done) }, (_, e) => epochAt(p, e)) };
}

// ---------- logs & resolved config ----------

const SHORT_RUN_STEPS = 200;
export const accumulate = (batch: number) => Math.max(1, Math.round(64 / Math.max(1, batch)));
export const optimizerSteps = (images: number, batch: number) => Math.max(1, Math.ceil(Math.ceil(images / Math.max(1, batch)) / accumulate(batch)));
export const warmupIters = (epochs: number, stepsPerEpoch: number, warmupEpochs = 3) =>
  Math.min(Math.round(warmupEpochs * stepsPerEpoch), Math.max(epochs - 1, 0) * stepsPerEpoch);

export function resolveTrain(c: TrainConfig, _images: number, _classes: number, stepsPerEpoch: number): ResolvedTrain {
  const nbs = 64;
  const acc = accumulate(c.batch);
  const isV2 = typeof c.arch === 'string' && c.arch.startsWith('folo2-');
  // docs/MODEL.md §8.2 & §11.5, `auto_rule` 6: MuSGD for every run, at 0.012 on `folo2-*` from scratch and 0.01
  // otherwise, with step weights 0.5 / 0.5 from scratch.
  const kind: ResolvedTrain['optimizer'] = c.optimizer === 'auto' ? 'musgd' : c.optimizer;
  const lr0 = c.optimizer === 'auto' ? (isV2 && !c.weights ? 0.012 : 0.01) : c.lr0;
  const baseWd = isV2 && kind !== 'adamw' ? 0.004 : 0.0005;
  const momentum = 0.937;
  const window = 0.25 * c.epochs * stepsPerEpoch;
  const [emaDecay, emaTau] = !c.weights || window >= 10_000 ? [0.9999, 2000] : [1 - 1 / Math.max(window, 1), Math.max(Math.max(window, 1) / 5, 1)];
  return {
    optimizer: kind, lr0, lrf: 0.01, cos_lr: false, momentum,
    betas: kind === 'adamw' ? [momentum, 0.999] : null,
    weight_decay: r6((baseWd * c.batch * acc) / nbs),
    batch: c.batch, accumulate: acc, nbs, optimizer_steps_per_epoch: stepsPerEpoch,
    warmup_iters: warmupIters(c.epochs, stepsPerEpoch), warmup_epochs: 3, warmup_momentum: 0.8, warmup_bias_lr: 0.1,
    close_mosaic: closeMosaicEpochs(c.augment.close_mosaic, c.epochs),
    ema_decay: emaDecay, ema_tau: emaTau,
    ...(kind === 'musgd' ? { musgd: { ...(c.optimizer === 'auto' && !c.weights ? { muon: 0.5, sgd: 0.5 } : { muon: 0.2, sgd: 1 }), cls_lr: 3 } } : {}),
  };
}

export function scheduleWarnings(p: RunProfile, images: number): string[] {
  const c = p.config;
  const spe = p.stepsPerEpoch;
  const total = c.epochs * spe;
  const warmup = warmupIters(c.epochs, spe);
  const acc = accumulate(c.batch);
  const out: string[] = [];
  if (!c.weights && total < SHORT_RUN_STEPS)
    out.push(
      `this run takes only ${total} optimizer steps (${c.epochs} epochs × ${spe}: ${images} training images, ${acc > 1 ? `batch ${c.batch} × accumulate ${acc}` : `batch ${c.batch}`}); ` +
        'a detector trained from scratch usually needs a few hundred steps to learn anything, so expect an mAP near 0. ' +
        `Train for at least ${Math.ceil(SHORT_RUN_STEPS / Math.max(1, spe))} epochs, add images, or start from pretrained weights`,
    );
  if (warmup * 2 > total)
    out.push(`warmup takes ${warmup} of the run's ${total} optimizer steps, so the learning rate reaches lr0 only in the second half of the run; lower warmup_epochs (now 3) or train for more epochs`);
  return out;
}

export function epochLog(p: RunProfile, ep: Epoch, startedAt: number): LogLine[] {
  const t = iso(startedAt + ep.epoch * p.epochSeconds * 1000);
  const lines: LogLine[] = [
    { t, level: 'info', message: `epoch ${ep.epoch}/${p.config.epochs}  loss ${ep.train_loss.total.toFixed(3)}  mAP50 ${ep.val.map50.toFixed(3)}  mAP50-95 ${ep.val.map50_95.toFixed(3)}  ${ep.duration_s.toFixed(1)}s` },
  ];
  const best = bestOf(p, ep.epoch);
  if (best && best.epoch === ep.epoch) lines.push({ t, level: 'info', message: `new best mAP50-95 ${best.map50_95.toFixed(4)}, saved best.folo` });
  if (ep.epoch === p.config.epochs - closeEpochs(p)) lines.push({ t, level: 'info', message: `closing mosaic: augmentation off for the last ${closeEpochs(p)} epochs` });
  if ((ep.epoch - 1) % 17 === 9) lines.push({ t, level: 'warn', message: 'data loader stalled 140 ms waiting for decode workers (8 threads); consider --workers 12' });
  return lines;
}

export function startLogs(p: RunProfile, startedAt: number, datasetName: string, images: number): LogLine[] {
  const line = (ms: number, level: LogLine['level'], message: string): LogLine => ({ t: iso(startedAt + ms), level, message });
  const c = p.config;
  const optName = { sgd: 'SGD', adamw: 'AdamW', musgd: 'MuSGD' } as const;
  return [
    line(0, 'info', `FOLO 0.1.0  ${c.arch}  device ${p.device}`),
    ...scheduleWarnings(p, images).map((m) => line(0, 'warn', m)),
    ...(c.augment.mosaic > 0 && c.augment.close_mosaic > closeEpochs(p)
      ? [line(0, 'info', `close_mosaic ${c.augment.close_mosaic} is more than half of the ${c.epochs} epochs: mosaic closes for the last ${closeEpochs(p)} instead`)]
      : []),
    line(40, 'info', `dataset ${datasetName}: ${images} train images, ${p.classes} classes, imgsz ${c.imgsz}`),
    line(90, 'debug', `model ${c.arch}: params ${TRAIN_PARAMS[c.arch].toLocaleString('en-US')}, ${archInfo[c.arch].flops} GFLOPs`),
    ...(p.resolved
      ? [line(120, 'info', `optimizer ${optName[p.resolved.optimizer]}${c.optimizer === 'auto' ? ' (auto)' : ''} lr0 ${p.resolved.lr0}  batch ${c.batch} × accumulate ${p.resolved.accumulate}  warmup ${p.resolved.warmup_iters} steps, ${p.resolved.cos_lr ? 'cosine' : 'linear'} to ${r6(p.resolved.lr0 * p.resolved.lrf)}`)]
      : []),
    line(200, 'info', `augment mosaic ${c.augment.mosaic} mixup ${c.augment.mixup} fliplr ${c.augment.fliplr} scale ${c.augment.scale}`),
    line(260, 'info', `training ${c.epochs} epochs, ${p.stepsPerEpoch} steps/epoch`),
    ...(c.head === 'o2o'
      ? [line(260, 'info', 'head o2o: dual assignment (one-to-many + one-to-one losses, weights 0.8 / 0.2 → 0.1 / 0.9 over the run); validation uses the one-to-one head without NMS')]
      : []),
  ];
}

export const archInfo = {
  'folo-n': { params: 2_624_064, flops: 6.54, ms: 1.4 },
  'folo-s': { params: 9_458_736, flops: 21.59, ms: 2.3 },
  'folo-m': { params: 20_050_000, flops: 68.0, ms: 4.6 },
  'folo-l': { params: 25_310_000, flops: 86.9, ms: 6.1 },
  'folo-x': { params: 56_970_000, flops: 194.9, ms: 11.3 },
  'folo2-n': { params: 1_980_992, flops: 5.43, ms: 1.2 },
  'folo2-s': { params: 7_179_024, flops: 18.20, ms: 2.0 },
  'folo2-m': { params: 18_159_872, flops: 48.46, ms: 3.9 },
  'folo2-l': { params: 25_059_616, flops: 83.32, ms: 5.8 },
  'folo2-x': { params: 47_235_760, flops: 135.57, ms: 9.6 },
} as const;
