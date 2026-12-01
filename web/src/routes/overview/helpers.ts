// Small pure helpers for Overview: training slot selection, Best models footnote, and live GPU matching.
import type { Gpu, Run } from '$lib/api/types';
import { count, deviceName, pct } from '$lib/format';
import type { ScoreContext } from '$lib/scoreSummary';
import type { OwnStatus } from '$lib/ui/StatusBadge';

const training = (r: Run) => r.status === 'running' || r.status === 'stopping';
const waiting = (r: Run) => r.status === 'queued' && !r.cloud;

/** The run in this machine's training slot (running/stopping, else starting), or undefined when free. */
export function slotRun(runs: readonly Run[] | undefined): Run | undefined {
  return runs?.find(training) ?? runs?.find((r) => waiting(r) && r.queue_position == null) ?? runs?.find((r) => waiting(r) && r.queue_position === 1);
}

/** Whether a run in the training slot has not started training yet. */
export const starting = (r: Pick<Run, 'status'>) => r.status === 'queued';

/** Status badge for a starting local run. */
export const STARTING: OwnStatus = { status: 'queued', label: 'Starting' };

export interface BestNote {
  /** Datasets whose best model is ranked but past the six shown. */
  more: number;
  /** Models of `imported` or `published` context (trained elsewhere). */
  elsewhere: number;
  /** Models of a run whose split is unknown. */
  unknown: number;
  /** Why those are unknown: "evaluation split unknown", "could not load runs". */
  why: string;
}

/** Counts the models a ranking left out by why (`scoreSummary.scoreContext`). */
export function unrankedKinds(contexts: readonly ScoreContext[]): Pick<BestNote, 'elsewhere' | 'unknown'> {
  const elsewhere = contexts.filter((c) => c.kind === 'imported' || c.kind === 'published').length;
  return { elsewhere, unknown: contexts.length - elsewhere };
}

/** Plain-text footnote explaining what Overview's Best models leaves out, or `''` when nothing is left out. */
export function bestNote(n: BestNote): string {
  return [
    n.more ? `${count(n.more, 'more dataset')} in All models.` : '',
    n.elsewhere ? `${count(n.elsewhere, 'model')} trained elsewhere (imported or downloaded) ${n.elsewhere === 1 ? 'is' : 'are'} not ranked.` : '',
    n.unknown ? `${count(n.unknown, 'model')} not ranked: ${n.why}.` : '',
  ]
    .filter(Boolean)
    .join(' ');
}

/** The GPU a run trains on, or null for CPU runs and when it cannot be matched unambiguously. */
export function runGpu(run: Pick<Run, 'device' | 'config'>, gpus: Gpu[]): Gpu | null {
  const want = run.config.device;
  if (want === 'cpu') return null;
  const m = /^gpu:(\d+)$/.exec(want);
  if (m) return gpus.find((g) => g.ordinal === Number(m[1])) ?? null;
  const label = run.device.toLowerCase();
  if (label.startsWith('cpu')) return null;
  const hits = gpus.filter((g) => label.includes(g.name.toLowerCase()));
  return hits.length === 1 ? hits[0]! : null;
}

/** The run's device name and, when its GPU reports utilisation, its busy percentage. */
export function deviceParts(run: Pick<Run, 'device' | 'config'>, gpus: Gpu[]): string[] {
  const name = deviceName(run.device);
  const g = runGpu(run, gpus);
  return g && g.util !== null ? [name, `GPU ${pct(g.util, 0)} busy`] : [name];
}

/** The device parts joined with a middle dot (`"RTX 4080 SUPER · GPU 93% busy"`). */
export const deviceLine = (run: Pick<Run, 'device' | 'config'>, gpus: Gpu[]): string => deviceParts(run, gpus).join(' · ');
