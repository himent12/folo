// Dataset registration tracking for Overview and detail pages that reference datasets by id.
import { computed, effect, signal, untrack } from 'fw';
import { hub } from '$lib/api/index';
import { Resource } from '$lib/api/resource';
import type { Dataset, Run } from '$lib/api/types';

/** Refreshes `datasets` once per unseen dataset id named by `runs`, returning whether an id is currently being looked up. */
export function followNewDatasets(
  datasets: { readonly data: readonly { id: string }[] | undefined; refresh(): Promise<void> },
  runs: () => readonly Pick<Run, 'config'>[] | undefined,
): (id: string) => boolean {
  const asked = new Set<string>();
  const checking = signal<ReadonlySet<string>>(new Set());
  effect(() => {
    const list = datasets.data;
    const rs = runs();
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
export function datasetPresence(
  datasets: DatasetList,
  ids: () => readonly (string | null | undefined)[] | undefined,
): (id: string | null | undefined) => DatasetPresence {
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
