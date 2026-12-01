// Dataset registration tracking and pure Overview helpers (training slot selection, Best models footnote, live GPU matching).
import { computed, effect, signal, untrack } from 'fw';
import { hub } from '$lib/api/index';
import { Resource } from '$lib/api/resource';
import type { Dataset, Gpu, Run } from '$lib/api/types';
import { count, deviceName, pct } from '$lib/format';
import type { ScoreContext } from '$lib/scoreSummary';
import type { OwnStatus } from '$lib/ui/StatusBadge';

/** Refreshes `datasets` once per unseen dataset id named by `runs`, returning whether an id is currently being looked up. */
export function followNewDatasets(
  datasets: { readonly data: readonly { id: string }[] | undefined; refresh(): Promise<void> },
  runs: () => readonly Pick<Run, 'config'>[] | undefined,
): (id: string) => boolean {
  const asked = new Set<string>();
  const checking = signal<ReadonlySet<string>>(new Set());
  effect(() => {
    const [list, rs] = [datasets.data, runs()];
    if (!list || !rs) return;
    const have = new Set(list.map((d) => d.id));
    const server = hub.server;
    const fresh = [...new Set(rs.map((r) => r.config.dataset_id))].filter((id) => !have.has(id) && !asked.has(`${server} ${id}`));
    if (!fresh.length) return;
    for (const id of fresh) asked.add(`${server} ${id}`);
    untrack(() => {
      checking.set(new Set([...checking.peek(), ...fresh]));
      void datasets.refresh().finally(() => checking.set(new Set([...checking.peek()].filter((id) => !fresh.includes(id)))));
    });
  });
  return (id) => checking.get().has(id);
}

/** Registration state of a dataset referenced by id. */
export type DatasetPresence = 'registered' | 'removed' | 'unknown';

/** Minimal Resource shape consumed by `datasetPresence`. */
export interface DatasetList {
  readonly data: readonly { id: string }[] | null | undefined;
  readonly error: unknown;
  readonly stale: unknown;
  readonly loading: boolean;
  readonly refreshing: boolean;
  refresh(): Promise<void>;
}

/** Polls `/api/datasets` every 5 s while `ids` names any dataset (or is undefined); skips requests when empty. */
export function datasetsFor(ids: () => readonly (string | null | undefined)[] | undefined): Resource<Dataset[] | null> {
  const named = computed(() => ids()?.some(Boolean) ?? true);
  return new Resource((s) => (named.get() ? hub.api.datasets(s) : Promise.resolve(null)), { poll: 5000 });
}

/** Tracks whether dataset ids are registered, removed (only after a read requested post-discovery), or unknown. */
export function datasetPresence(datasets: DatasetList, ids: () => readonly (string | null | undefined)[] | undefined): (id: string | null | undefined) => DatasetPresence {
  const key = (id: string) => `${hub.server} ${id}`;
  const asked = new Set<string>();
  let sent: ReadonlySet<string> = new Set();
  let reading = false;
  const known = signal<ReadonlyMap<string, DatasetPresence>>(new Map());
  effect(() => {
    if (datasets.loading || datasets.refreshing) {
      if (!reading) sent = new Set((ids() ?? []).filter((id): id is string => !!id).map(key));
      reading = true;
      return;
    }
    reading = false;
    const failed = datasets.error !== undefined || datasets.stale !== undefined;
    const list = failed ? null : datasets.data;
    if (!list && !failed) return;
    const have = new Set((list ?? []).map((d) => d.id));
    const was = known.peek();
    const next = new Map(was);
    const fresh: string[] = [];
    for (const id of ids() ?? []) {
      if (!id) continue;
      const k = key(id);
      if (list && have.has(id)) next.set(k, 'registered');
      else if (sent.has(k)) { if (list) next.set(k, 'removed'); }
      else if (!asked.has(k)) fresh.push(k);
    }
    if ([...next].some(([k, p]) => was.get(k) !== p)) known.set(next);
    if (!fresh.length) return;
    for (const k of fresh) asked.add(k);
    untrack(() => void datasets.refresh());
  });
  return (id) => (id ? (known.get().get(key(id)) ?? 'unknown') : 'unknown');
}

// --- Overview slot, ranking footnote, and live GPU helpers ---

const training = (r: Run) => r.status === 'running' || r.status === 'stopping';
const waiting = (r: Run) => r.status === 'queued' && !r.cloud;

/** The run in this machine's training slot (running/stopping, else starting), or undefined when free. */
export const slotRun = (runs: readonly Run[] | undefined): Run | undefined =>
  runs?.find(training) ?? runs?.find((r) => waiting(r) && r.queue_position == null) ?? runs?.find((r) => waiting(r) && r.queue_position === 1);

/** Whether a run in the training slot has not started training yet. */
export const starting = (r: Pick<Run, 'status'>) => r.status === 'queued';

/** Status badge for a starting local run. */
export const STARTING: OwnStatus = { status: 'queued', label: 'Starting' };

export interface BestNote { more: number; elsewhere: number; unknown: number; why: string; }

/** Counts the models a ranking left out by why (`scoreSummary.scoreContext`). */
export function unrankedKinds(contexts: readonly ScoreContext[]): Pick<BestNote, 'elsewhere' | 'unknown'> {
  const elsewhere = contexts.filter((c) => c.kind === 'imported' || c.kind === 'published').length;
  return { elsewhere, unknown: contexts.length - elsewhere };
}

/** Plain-text footnote explaining what Overview's Best models leaves out, or `''` when nothing is left out. */
export const bestNote = (n: BestNote): string =>
  [
    n.more ? `${count(n.more, 'more dataset')} in All models.` : '',
    n.elsewhere ? `${count(n.elsewhere, 'model')} trained elsewhere (imported or downloaded) ${n.elsewhere === 1 ? 'is' : 'are'} not ranked.` : '',
    n.unknown ? `${count(n.unknown, 'model')} not ranked: ${n.why}.` : '',
  ].filter(Boolean).join(' ');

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
  const g = runGpu(run, gpus);
  return g && g.util !== null ? [deviceName(run.device), `GPU ${pct(g.util, 0)} busy`] : [deviceName(run.device)];
}

/** The device parts joined with a middle dot (`"RTX 4080 SUPER · GPU 93% busy"`). */
export const deviceLine = (run: Pick<Run, 'device' | 'config'>, gpus: Gpu[]): string => deviceParts(run, gpus).join(' · ');
