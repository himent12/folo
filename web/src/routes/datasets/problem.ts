// Dataset read status and missing-folder error cache per API instance.
import { ApiError } from '$lib/api/client';
import type { Dataset } from '$lib/api/types';

/** `missing`: folder gone; `unreadable`: folder exists but is not a valid dataset. */
export type DatasetProblem = 'missing' | 'unreadable';

/** A Datasets list row with optional stats, problem status, and in-flight pending flag. */
export type ListedDataset = Dataset & { problem?: DatasetProblem; pending?: boolean };

/** Classifies a dataset read error; returns undefined for connection/unrelated failures. */
export function datasetProblem(e: unknown): DatasetProblem | undefined {
  if (!(e instanceof ApiError)) return undefined;
  return e.code === 'path_not_found' ? 'missing' : e.status === 400 ? 'unreadable' : undefined;
}

export const PROBLEM_LABEL: Record<DatasetProblem, string> = { missing: 'Folder missing', unreadable: "Can't read" };

/** True when folder registration failed because images exist without labels. */
export function isUnlabeled(e: unknown): boolean {
  return e instanceof ApiError && e.code === 'unknown_format' && /but no labels$/.test(e.message);
}

const missing = new WeakMap<object, Map<string, unknown>>();

/** Cached missing-folder error for dataset `id` on `api`, if any. */
export function missingError(api: object, id: string): unknown {
  return missing.get(api)?.get(id);
}

/** Records a dataset read outcome on `api` (`error` undefined clears any cached missing error). */
export function noteRead(api: object, id: string, error?: unknown): void {
  let m = missing.get(api);
  if (error === undefined) m?.delete(id);
  else if (datasetProblem(error) === 'missing') {
    if (!m) missing.set(api, (m = new Map()));
    m.set(id, error);
  }
}

/** Reads dataset `id` on `api`, or rejects immediately with the cached missing-folder error unless `again`. */
export function readDataset<T>(api: object, id: string, read: () => Promise<T>, again: boolean): Promise<T> {
  const known = again ? undefined : missingError(api, id);
  if (known !== undefined) return Promise.reject(known);
  return read().then(
    (d) => (noteRead(api, id), d),
    (e: unknown) => {
      noteRead(api, id, e);
      throw e;
    },
  );
}
