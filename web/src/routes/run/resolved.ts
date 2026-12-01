// Formatting for requested vs trainer-resolved run settings (`Run.resolved`, docs/API.md).
import { closeMosaicEpochs } from '$lib/api/progress';
import type { Optimizer, ResolvedTrain, TrainConfig } from '$lib/api/types';
import { pct } from '$lib/format';

/** One config setting: value, optional monospace identifier flag, inline note, and under-label explanation. */
export interface Setting {
  value: string;
  ident?: boolean;
  note?: string;
  about?: string;
}

const OPTIMIZER: Record<ResolvedTrain['optimizer'], string> = { sgd: 'SGD', adamw: 'AdamW', musgd: 'MuSGD' };

/** Explanation of what "Auto" selects. */
export const AUTO_OPTIMIZER_ABOUT = 'MuSGD for every run';

/** Detection head labels (`docs/MODEL.md §6.6`). */
export const HEAD_LABEL = { o2m: 'NMS (one-to-many)', o2o: 'End-to-end (no NMS)' } as const;

/** Training precision labels. */
export const PRECISION_LABEL = { amp: 'Mixed precision (f16)', f32: 'f32' } as const;

/** Human-readable optimizer label (`Auto (MuSGD for every run)`, `SGD`, `AdamW`, `MuSGD`). */
export const optimizerLabel = (o: Optimizer | ResolvedTrain['optimizer']): string =>
  o === 'auto' ? `Auto (${AUTO_OPTIMIZER_ABOUT})` : OPTIMIZER[o];

/** Optimizer row setting, resolved when available. */
export function optimizerSetting(config: TrainConfig, resolved: ResolvedTrain | null | undefined): Setting {
  if (!resolved) return config.optimizer === 'auto' ? { value: 'Auto', about: AUTO_OPTIMIZER_ABOUT } : { value: optimizerLabel(config.optimizer) };
  return { value: optimizerLabel(resolved.optimizer), note: config.optimizer === 'auto' ? '(auto)' : undefined };
}

/** Initial LR setting, noting the requested value when resolved differs. */
export function lrSetting(config: TrainConfig, resolved: ResolvedTrain | null | undefined): Setting {
  if (!resolved || resolved.lr0 === config.lr0) return { value: String(resolved?.lr0 ?? config.lr0) };
  return { value: String(resolved.lr0), note: `(requested ${config.lr0})` };
}

/** Per-step batch size setting. */
export const batchSetting = (config: TrainConfig, resolved: ResolvedTrain | null | undefined): Setting => ({ value: String(resolved?.batch ?? config.batch) });

/** Human-readable gradient accumulation description. */
export const accumulationText = (accumulate: number, batch: number): string =>
  `${accumulate} ${accumulate === 1 ? 'batch' : 'batches'} per optimizer step · effective batch ${accumulate * batch}`;

/** Effective batch setting (`64 (4 × 16)` when accumulated). */
export function effectiveBatchSetting(resolved: ResolvedTrain): Setting {
  const a = resolved.accumulate;
  return a > 1 ? { value: String(a * resolved.batch), note: `(${a} × ${resolved.batch})` } : { value: String(resolved.batch) };
}

/** Warmup duration in epochs (1 decimal below 10). */
export function warmupEpochs(resolved: ResolvedTrain): number {
  const epochs = resolved.warmup_iters / Math.max(1, resolved.optimizer_steps_per_epoch);
  return Number(epochs.toFixed(epochs < 10 ? 1 : 0));
}

/** Warmup setting in optimizer steps and epochs (`None` if disabled). */
export function warmupSetting(resolved: ResolvedTrain): Setting {
  if (resolved.warmup_iters <= 0) return { value: 'None' };
  const e = warmupEpochs(resolved);
  return { value: `${resolved.warmup_iters} ${resolved.warmup_iters === 1 ? 'optimizer step' : 'optimizer steps'}`, note: `(${e} ${e === 1 ? 'epoch' : 'epochs'})` };
}

/** LR decay setting (`Cosine to 1%` / `Linear to 1%`). */
export const decaySetting = (resolved: ResolvedTrain): Setting => ({
  value: `${resolved.cos_lr ? 'Cosine' : 'Linear'} to ${pct(resolved.lrf, resolved.lrf < 0.01 ? 1 : 0)}`,
});

/** AdamW betas or SGD/MuSGD momentum row. */
export const momentumSetting = (resolved: ResolvedTrain): [label: string, Setting] =>
  resolved.betas ? ['Betas', { value: resolved.betas.join(' · ') }] : ['Momentum', { value: String(resolved.momentum) }];

/** EMA nominal window in optimizer steps (round-half-to-even), or null when unavailable. */
export function emaSetting(resolved: ResolvedTrain): Setting | null {
  const d = resolved.ema_decay;
  if (typeof d !== 'number' || !(d < 1)) return null;
  const w = 1 / (1 - d);
  const n = w - Math.floor(w) === 0.5 && Math.floor(w) % 2 === 0 ? Math.floor(w) : Math.round(w);
  return { value: `window ${n} ${n === 1 ? 'step' : 'steps'}` };
}

/** Additional optimizer rows shown when `Run.resolved` is present. */
export function resolvedRows(resolved: ResolvedTrain): [label: string, Setting][] {
  const ema = emaSetting(resolved);
  const m = resolved.musgd;
  return [
    ['LR decay', decaySetting(resolved)],
    ['Warmup', warmupSetting(resolved)],
    momentumSetting(resolved),
    ['Weight decay', { value: String(resolved.weight_decay) }],
    ...(ema ? [['EMA', ema] as [string, Setting]] : []),
    ...(m ? [['MuSGD steps', { value: `muon ${m.muon} · sgd ${m.sgd}` }] as [string, Setting]] : []),
  ];
}

/** Flattens a `Setting` to plain text for comparisons and exports. */
export const settingText = (s: Setting) => (s.note ? `${s.value} ${s.note}` : s.value);

/** Detection head setting. */
export const headSetting = (config: TrainConfig): Setting => ({ value: HEAD_LABEL[config.head ?? 'o2m'] });

/** Precision setting. */
export const precisionSetting = (config: TrainConfig): Setting => ({ value: config.amp ? PRECISION_LABEL.amp : PRECISION_LABEL.f32 });

/** Effective close-mosaic epoch count (server-resolved or capped at `floor(epochs / 2)`). */
export function effectiveCloseMosaic(run: { config: TrainConfig; resolved?: ResolvedTrain | null }): number {
  const served = run.resolved?.close_mosaic;
  return typeof served === 'number' && Number.isFinite(served) ? served : closeMosaicEpochs(run.config.augment.close_mosaic, run.config.epochs);
}

/** Close-mosaic setting, noting requested epochs when capped. */
export function closeMosaicSetting(run: { config: TrainConfig; resolved?: ResolvedTrain | null }): Setting {
  const n = effectiveCloseMosaic(run);
  const asked = run.config.augment.close_mosaic;
  const value = n > 0 ? `last ${n} ${n === 1 ? 'epoch' : 'epochs'}` : 'never';
  return n === asked ? { value } : { value, note: `(requested ${asked})` };
}
