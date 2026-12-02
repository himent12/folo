// How a list names a run's dataset: never by its raw id (`ds_cbb5`); falls back to `Run.dataset?.name` with "(removed)".
import type { Dataset, Run } from '$lib/api/types';

/** Dataset name once loaded, `undefined` while loading, `"<name> (removed)"` if gone, or recorded/null on load failure. */
export function runDatasetLabel(
  run: Pick<Run, 'config' | 'dataset'>,
  datasets: ReadonlyMap<string, Pick<Dataset, 'name'>> | undefined,
  failed: boolean,
): string | null | undefined {
  const recorded = run.dataset?.name;
  if (!datasets) return failed ? (recorded ?? null) : undefined;
  const name = datasets.get(run.config.dataset_id)?.name;
  if (name !== undefined) return name;
  return recorded !== undefined ? `${recorded} (removed)` : 'removed dataset';
}
