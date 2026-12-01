// Dataset list + stats reader with short-TTL problem caching and list-driven background refreshes.
import { effect, untrack } from 'fw';
import { datasetProblem, type DatasetProblem, type ListedDataset } from '../../routes/datasets/problem';
import { hub } from './index';
import { Resource } from './resource';

export const RECHECK = 15_000;
const known = new Map<string, { problem: DatasetProblem; at: number }>();
const names = new Map<string, string>();
export const listedName = (id: string): string | undefined => names.get(`${hub.server} ${id}`);

export async function readDatasets(s: AbortSignal): Promise<ListedDataset[]> {
  const list = await hub.api.datasets(s);
  const server = hub.server;
  return Promise.all(list.map(async (d): Promise<ListedDataset> => {
    const key = `${server} ${d.id}`;
    names.set(key, d.name);
    const k = known.get(key);
    if (k && Date.now() - k.at < RECHECK) return { ...d, problem: k.problem };
    try { const full = await hub.api.dataset(d.id, s); known.delete(key); return full; }
    catch (e) {
      const problem = datasetProblem(e);
      if (!problem) return d;
      known.set(key, { problem, at: Date.now() });
      return { ...d, problem };
    }
  }));
}

export function followedDatasets(every = 5000): Resource<ListedDataset[]> {
  const datasets = new Resource(readDatasets);
  const listed = new Resource((s) => hub.api.datasets(s), { poll: every });
  let handled: number | null = null;
  const ids = (l: readonly { id: string }[]) => l.map((d) => d.id).sort().join('\n');
  effect(() => {
    const [at, now, shown] = [listed.updated, listed.data, datasets.data];
    if (at === null || !now || at === handled || !shown || datasets.loading || datasets.refreshing) return;
    handled = at;
    if (ids(now) !== ids(shown)) void untrack(() => datasets.refresh());
  });
  return datasets;
}
