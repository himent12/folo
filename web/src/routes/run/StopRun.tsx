// Stop-run / remove-queued confirmation dialogs and shared `RunConfirmDialog` action harness.
import CircleStop from '$icons/circle-stop';
import X from '$icons/x';
import { onCleanup, signal } from 'fw';
import { hub } from '$lib/api/index';
import { runsChanged } from '$lib/api/runs';
import type { Run } from '$lib/api/types';
import Button from '$lib/ui/Button';
import Dialog from '$lib/ui/Dialog';
import { DialogStatus } from '$lib/ui/feedback';
import { toast } from '$lib/ui/toast';
import type { IconType } from '$lib/ui/types';
import { REMOVE_LABEL, removedToast, removeDescription, removeQueued, removeTitle } from './queueActions';

/** Stop confirmation description for run `r` with `done` finished epochs. */
export function stopDescription(r: Pick<Run, 'status' | 'cloud'>, done: number): string {
  if (r.cloud && r.status === 'queued') return 'Its instance is released now; nothing has trained yet.';
  if (done === 0) return `Training stops after the current step. No epoch has finished yet: unless one finishes first, nothing is saved${r.cloud ? ', and the instance is released' : ''}.`;
  return r.cloud
    ? 'Training stops after the current step. The last checkpoint is copied here, saved as a model, and the instance released.'
    : 'Training stops after the current step. The last checkpoint is kept and saved as a model.';
}

/** Shows the appropriate post-stop toast for the server's returned run state. */
export function stoppedToast(r: Pick<Run, 'name' | 'cloud' | 'epoch' | 'status'>, done: number): void {
  if (r.status === 'queued' || r.status === 'running') return;
  // page-level: callers close their confirm dialog before calling stoppedToast.
  if (r.status === 'completed') return void toast.info(`${r.name} completed`, 'It finished before the stop took effect, with all its results.');
  if (r.status === 'failed') return void toast.info(`${r.name} failed`, 'Its page has the error and the log.');
  const stopped = r.status === 'stopped';
  toast.info(
    `${stopped ? 'Stopped' : 'Stopping'} ${r.name}`,
    r.cloud && r.epoch === 0
      ? 'Its instance is released; nothing had trained yet.'
      : done
        ? `The checkpoint from epoch ${done} is kept.`
        : stopped
          ? undefined
          : 'No epoch had finished yet. Unless one finishes before it stops, nothing is saved.',
  );
}

/** Finished epochs for a run in list view (where `epoch` is in-progress while active). */
export const finishedEpochs = (r: Pick<Run, 'status' | 'epoch'>) => (r.status === 'running' || r.status === 'stopping' ? Math.max(0, r.epoch - 1) : r.epoch);

/** Shared destructive confirmation dialog managing busy state, dismissal lock, mounted guard, and error fallback. */
export function RunConfirmDialog<T extends Pick<Run, 'id' | 'name'>>(props: {
  run: T | null;
  onclose: () => void;
  title: (r: T) => string;
  description: (r: T) => string | undefined;
  cancelLabel: string;
  confirmLabel: (r: T) => string;
  icon: IconType;
  errorMsg: (r: T) => string;
  onconfirm: (r: T, close: () => void, isMounted: () => boolean) => Promise<void>;
}) {
  const busy = signal(false);
  const status = new DialogStatus();
  let mounted = true;
  onCleanup(() => (mounted = false));

  async function confirm() {
    const cur = props.run;
    if (!cur || busy.peek()) return;
    const targetId = cur.id;
    busy.set(true);
    try {
      await props.onconfirm(
        cur,
        () => {
          if (mounted && props.run?.id === targetId) props.onclose();
        },
        () => mounted,
      );
    } catch (e) {
      const msg = props.errorMsg(cur);
      // page-level: falls back to toast only when the confirm dialog is no longer open for this run.
      if (mounted && props.run?.id === targetId) status.error(e, msg);
      else toast.error(e, msg);
    } finally {
      busy.set(false);
    }
  }

  return (
    <Dialog
      open={!!props.run}
      onclose={props.onclose}
      onbeforeclose={() => !busy.peek()}
      title={props.run ? props.title(props.run) : ''}
      description={props.run ? props.description(props.run) : undefined}
      size="sm"
      status={status}
      footer={() => (
        <>
          <Button disabled={busy.get()} onclick={() => !busy.peek() && props.onclose()}>{props.cancelLabel}</Button>{' '}
          <Button variant="destructive" icon={props.icon} loading={busy.get()} onclick={confirm}>
            {props.run ? props.confirmLabel(props.run) : ''}
          </Button>
        </>
      )}
    />
  );
}

export interface StopRunProps {
  run: Run | null;
  onclose: () => void;
  onstopped?: (run: Run) => void;
}

export default function StopRun(props: StopRunProps) {
  return (
    <RunConfirmDialog
      run={props.run}
      onclose={props.onclose}
      title={(r) => `Stop ${r.name}?`}
      description={(r) => stopDescription(r, finishedEpochs(r))}
      cancelLabel="Keep training"
      confirmLabel={() => 'Stop run'}
      icon={CircleStop}
      errorMsg={() => 'Could not stop the run'}
      onconfirm={async (cur, close, isMounted) => {
        const r = await hub.api.stopRun(cur.id);
        runsChanged();
        close();
        stoppedToast(r, finishedEpochs(cur));
        if (isMounted()) props.onstopped?.(r);
      }}
    />
  );
}

/** Confirmation dialog for removing a queued run from the Runs list. */
export function RemoveQueuedDialog(props: { run: Run | null; onclose: () => void; onremoved?: () => void }) {
  return (
    <RunConfirmDialog
      run={props.run}
      onclose={props.onclose}
      title={(r) => removeTitle(r.name)}
      description={(r) => removeDescription(r)}
      cancelLabel="Keep it queued"
      confirmLabel={() => REMOVE_LABEL}
      icon={X}
      errorMsg={(r) => `Could not remove ${r.name} from the queue`}
      onconfirm={async (r, close, isMounted) => {
        await removeQueued(r);
        close();
        removedToast(r);
        if (isMounted()) props.onremoved?.();
      }}
    />
  );
}
