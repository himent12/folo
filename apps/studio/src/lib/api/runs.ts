// Bounded run list reads and invalidation of the shell's snapshot after run mutations.
import { watched } from '$lib/shell/runList';
import { ApiError, hub } from './index';
import { raceAbort } from './share';

/** Bound the shell's wait while allowing a shared read to outlive the pages' ten-second deadlines. */
export async function fetchWatchedRuns(signal: AbortSignal) {
  const deadline = new AbortController();
  const read = AbortSignal.any([signal, deadline.signal]);
  const timer = setTimeout(() => deadline.abort(), 12_000);
  try {
    return await raceAbort(hub.api.runs(read), read);
  } catch (error) {
    // Resource ignores cancellation. A timeout must mark the last snapshot stale.
    if (deadline.signal.aborted && !signal.aborted) throw new ApiError(0, 'timeout', 'The run list took too long to load.', null, 'GET /api/runs');
    throw error;
  } finally {
    clearTimeout(timer);
  }
}

/** Invalidates the shared run list snapshot and triggers a fresh background read. */
export const runsChanged = (): void => { void watched.source?.invalidate(); };
