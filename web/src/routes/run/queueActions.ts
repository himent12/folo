// Shared training-queue actions, copy, and wait-time math for the Run page and Runs list.
import ArrowDown from '$icons/arrow-down';
import ArrowUp from '$icons/arrow-up';
import ChevronsUp from '$icons/chevrons-up';
import X from '$icons/x';
import { ApiError } from '$lib/api/client';
import { hub } from '$lib/api/index';
import { runsChanged } from '$lib/api/runs';
import type { QueueRequest, Run } from '$lib/api/types';
import type { MenuItem } from '$lib/ui/Menu';
import { toast } from '$lib/ui/toast';

/** Label for promoting a queued run to the front (`Start next` or `Start now`). */
export const startLabel = (training: Pick<Run, 'name'> | null | undefined) => (training ? 'Start next' : 'Start now');

/** Tooltip/description for promoting a queued run. */
export const startHint = (training: Pick<Run, 'name'> | null | undefined) =>
  training ? `Moves it to the front. It starts when ${training.name} finishes: FOLO never interrupts a run.` : 'Starts it now: nothing else is training.';

/** Applies an optimistic queue move, reverts on failure, and toasts the outcome. */
export async function moveQueued(
  run: Pick<Run, 'id' | 'name'>,
  req: QueueRequest,
  apply: () => () => void,
  refresh: () => void,
  training?: Pick<Run, 'name'> | null,
): Promise<Run | null> {
  const undo = apply();
  try {
    const r = await hub.api.moveRun(run.id, req);
    runsChanged();
    if ('action' in req && req.action === 'start') {
      if (r.queue_position == null) toast.success(`Starting ${r.name}`);
      else toast.success(`${r.name} starts next`, training ? `When ${training.name} finishes.` : undefined);
    }
    return r;
  } catch (e) {
    undo();
    if (e instanceof ApiError && e.code === 'run_not_queued') {
      toast.info('It already started', `${run.name} left the queue before the move.`);
      refresh();
    } else toast.error(e, `Could not move ${run.name}`);
    return null;
  }
}

export const REMOVE_LABEL = 'Remove from queue';
export const removeTitle = (name: string) => `Remove ${name} from the queue?`;

/** Confirm dialog description explaining whether removing deletes or stops the queued run. */
export const removeDescription = (run: Pick<Run, 'started'>) =>
  run.started
    ? 'It stops waiting and keeps what it trained so far. You can resume it later.'
    : 'It has not started yet, so nothing is lost: it leaves the queue and the runs list. You can start it again from New run.';

/** Toast deduplication key for a run's queue status notifications. */
export const queueToastKey = (id: string) => `run-queue:${id}`;

/** Shows the removal confirmation toast replacing any prior queued toast for `run`. */
export function removedToast(run: Pick<Run, 'id' | 'name'>): void {
  toast.success(`Removed ${run.name} from the queue`, undefined, undefined, { key: queueToastKey(run.id) });
}

/** Removes a queued run (deletes if never started, stops if resumed). */
export async function removeQueued(run: Pick<Run, 'id' | 'started'>): Promise<Run | null> {
  if (run.started) {
    const r = await hub.api.stopRun(run.id);
    runsChanged();
    return r;
  }
  await hub.api.deleteRun(run.id);
  runsChanged();
  return null;
}

/** Builds the canonical queue action menu items in order (`Start next`, `Move up`, `Move down`, `Remove from queue`). */
export function queueItems(
  position: number,
  waiting: number,
  training: Pick<Run, 'name'> | null | undefined,
  move: (req: QueueRequest) => void,
  remove: () => void,
): MenuItem[] {
  const out: MenuItem[] = [];
  if (position > 1 || !training) out.push({ label: startLabel(training), icon: ChevronsUp, onclick: () => move({ action: 'start' }) });
  if (position > 1) out.push({ label: 'Move up', icon: ArrowUp, onclick: () => move({ action: 'up' }) });
  if (position < waiting) out.push({ label: 'Move down', icon: ArrowDown, onclick: () => move({ action: 'down' }) });
  out.push({ label: REMOVE_LABEL, icon: X, danger: true, onclick: remove });
  return out;
}

/** Estimated run length range in seconds, or null if unknown. */
export type Length = { lo: number; hi: number } | null;

/** Sums remaining time of the active run (`left`) and queued runs ahead (`lengths`), flagging unknown parts as a floor. */
export function queueWait(left: number | null | undefined, lengths: readonly Length[]): { lo: number; hi: number; known: boolean } | null {
  const parts: Length[] = [...(left === undefined ? [] : [left === null ? null : { lo: left, hi: left }]), ...lengths];
  const got = parts.filter((p): p is { lo: number; hi: number } => p !== null);
  if (!got.length) return null;
  return { lo: got.reduce((a, p) => a + p.lo, 0), hi: got.reduce((a, p) => a + p.hi, 0), known: got.length === parts.length };
}
