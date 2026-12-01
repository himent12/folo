// Run reading helpers: mosaic-off text, LR formatting, step epochs, failure summaries, and removed-dataset eval split.
import type { EvalSource } from '$lib/evaluated';
import type { LogLine, Run } from '$lib/api/types';
import { lr as fmtLr } from '$lib/format';

const PLAIN: Record<string, string> = { '⁻': '−', '⁰': '0', '¹': '1', '²': '2', '³': '3', '⁴': '4', '⁵': '5', '⁶': '6', '⁷': '7', '⁸': '8', '⁹': '9' };

/** Hatched progress-rail caption (`cap`) and tooltip/accessible description (`full`) for the close-mosaic tail. */
export function mosaicOffText(
  n: number,
  epochs: number,
  epoch: number,
  live: boolean,
  early = false,
  ended: 'stopped' | 'failed' | null = null,
  trained = epoch,
): { cap: string; full: string } {
  const from = epochs - n;
  const last = `${n} ${n === 1 ? 'epoch' : 'epochs'}`;
  if (early) {
    return epoch <= from
      ? { cap: 'Stopped early, before mosaic off', full: `Stopped early at epoch ${epoch}: mosaic was to be off after epoch ${from}` }
      : { cap: `Mosaic off from epoch ${from + 1}`, full: `Mosaic off from epoch ${from + 1} until the early stop at epoch ${epoch}` };
  }
  if (ended && !live && epoch < epochs) {
    const how = ended === 'failed' ? 'Failed' : 'Stopped';
    if (epoch <= from && trained > from + 1e-9) {
      const into = Math.ceil(trained - 1e-9);
      return { cap: `Mosaic off from epoch ${from + 1}`, full: `Mosaic off from epoch ${from + 1} until the run ${ended} part-way through epoch ${into}` };
    }
    if (epoch <= from) return { cap: `${how} before mosaic off`, full: `${how} after ${epoch} finished ${epoch === 1 ? 'epoch' : 'epochs'}: mosaic was to be off after epoch ${from}` };
    return { cap: `Mosaic off from epoch ${from + 1}`, full: `Mosaic off from epoch ${from + 1} until the run ${ended} after epoch ${epoch}` };
  }
  if (epoch < from) return { cap: `Mosaic off after epoch ${from}`, full: `Mosaic off after epoch ${from}: the last ${last} train without mosaic` };
  if (live) {
    const final = n === 1 ? 'final epoch' : `final ${n} epochs`;
    return { cap: `Mosaic off · ${final}`, full: `Mosaic off now: the ${final} train without mosaic` };
  }
  return { cap: `Last ${last}: mosaic off`, full: `Last ${last}: mosaic off` };
}

/** Splits formatted learning rate into mantissa, `× 10^n` unit, and plain-digit exponent. */
export function lrParts(v: number | null | undefined): { value: string; unit?: string; exp?: string } {
  const [m, e] = fmtLr(v).split(' × ');
  return e ? { value: m!, unit: `× ${e}`, exp: [...e.slice(2)].map((c) => PLAIN[c] ?? c).join('') } : { value: m! };
}

/** Epoch label for per-step readings (`ep 24` or `ep 24 (partial)` if ended mid-epoch). */
export function stepEpoch(status: string, observed: number, finished: number): string {
  const n = Math.max(1, Math.ceil(observed - 1e-9));
  return `ep ${n}${status !== 'running' && status !== 'queued' && n > finished ? ' (partial)' : ''}`;
}

/** Finished epoch count (`Run.epoch` is in-progress while active or failed). */
export function epochsDone(status: string, epoch: number): number {
  return status === 'completed' || status === 'stopped' ? epoch : Math.max(0, epoch - 1);
}

/** Loss term definitions shown behind the loss chart info popover. */
export const LOSS_TERMS: [term: string, means: string][] = [
  ['total', 'box, cls and dfl weighted and added: what training lowers.'],
  ['box', 'box regression: how far predicted boxes are from the true ones.'],
  ['cls', 'classification: how wrong the class scores are.'],
  ['dfl', 'distribution focal: how sharply each box edge is placed.'],
  ['EMA', "smoothing over steps (0.98: about the last 50); a higher value reacts more slowly. The chart's header gives the last raw step beside the smoothed total."],
];

/** Formatted score delta since the previous epoch (`▲ 0.012`, `▼ 0.004`, or `no change`). */
export function scoreDelta(now: number, prev: number): string {
  const d = Math.round((now - prev) * 1000) / 1000;
  return d === 0 ? 'no change' : `${d > 0 ? '▲' : '▼'} ${Math.abs(d).toFixed(3)}`;
}

/** Epoch in which a run failed (derived from steps when server reports last finished epoch), or null before step 1. */
export function failedEpoch(run: Pick<Run, 'epoch' | 'step' | 'steps_per_epoch'>): number | null {
  const fromSteps = run.steps_per_epoch > 0 && run.step > 0 ? Math.ceil(run.step / run.steps_per_epoch) : 0;
  const e = Math.max(run.epoch, fromSteps);
  return e > 0 ? e : null;
}

/** Failure callout title (`Failed in epoch N` or `Failed before training started`). */
export function failedTitle(run: Pick<Run, 'epoch' | 'step' | 'steps_per_epoch'>): string {
  const e = failedEpoch(run);
  return e === null ? 'Failed before training started' : `Failed in epoch ${e}`;
}

const STATIC_FAILURES: Record<string, string> = {
  training_failed: 'Training diverged or produced no usable batch.',
  not_supported: 'This machine cannot train with these settings.',
  internal: 'The trainer failed unexpectedly (a bug in FOLO).',
  cloud_boot_failed: 'The cloud instance never started a usable worker.',
  cloud_sync_failed: 'Copying data to or from the cloud worker failed.',
  cloud_instance_lost: 'The cloud instance was gone before the run ended.',
};

/** Plain-language failure summary by error code, or null to fall back to the server message. */
export function failureSummary(code: string | undefined, dataset: string, trained = true): string | null {
  if (!code) return null;
  if (code === 'data_error') return trained ? `Files of dataset ${dataset} went missing or changed during training.` : `The files of dataset ${dataset} are missing or could not be read.`;
  if (code === 'io_error') return trained ? 'Reading or writing a file failed during training.' : 'Reading or writing a file failed.';
  return STATIC_FAILURES[code] ?? null;
}

/** Evaluation split source for a run whose dataset was removed, inferred from trainer warning logs. */
export function goneEvalOn(name: string | null, logs: readonly LogLine[]): EvalSource {
  const onTrain = logs.some((l) => l.level === 'warn' && l.message.startsWith('the dataset has no validation images'));
  return {
    datasetId: null,
    datasetName: name,
    split: onTrain ? 'train' : 'val',
    fallback: onTrain ? { requested: 'val', reason: 'empty_split', message: `${name ?? 'the dataset'} has no validation images` } : null,
  };
}
