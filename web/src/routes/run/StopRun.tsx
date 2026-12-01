// Destructive run confirmation dialogs (`StopRun`, `RemoveQueuedDialog`, `DeleteRun`) and shared wording helpers.
import CircleStop from '$icons/circle-stop';
import Trash from '$icons/trash-2';
import X from '$icons/x';
import { computed, effect, onCleanup, signal } from 'fw';
import { hub } from '$lib/api/index';
import { modelsChanged } from '$lib/api/models';
import { runsChanged } from '$lib/api/runs';
import type { Model, Run } from '$lib/api/types';
import { bytes } from '$lib/format';
import { prefs } from '$lib/prefs';
import { router } from '$lib/router';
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
      : done ? `The checkpoint from epoch ${done} is kept.` : stopped ? undefined : 'No epoch had finished yet. Unless one finishes before it stops, nothing is saved.',
  );
}

/** Finished epochs for a run in list view (where `epoch` is in-progress while active). */
export const finishedEpochs = (r: Pick<Run, 'status' | 'epoch'>) => (r.status === 'running' || r.status === 'stopping' ? Math.max(0, r.epoch - 1) : r.epoch);

/** Models saved directly from `run`'s weights that are deleted alongside the run. */
export const runModels = (run: Pick<Run, 'id'>, models: readonly Model[]) =>
  models.filter((m) => m.run_id === run.id && (m.source ?? 'run') === 'run');

/** Confirmation description and button label for deleting `run` given fetched `models`. */
export function deleteWords(run: Pick<Run, 'id'>, models: readonly Model[] | undefined, units: 'binary' | 'metric' = 'binary') {
  if (!models) return { description: "Deletes the run and its metric history. Its weights and models are deleted too. This can't be undone.", button: 'Delete run' };
  const mine = runModels(run, models);
  if (!mine.length) return { description: "Deletes the run and its metric history. It has no saved weights. This can't be undone.", button: 'Delete run' };
  const size = bytes(mine.reduce((a, m) => a + m.bytes, 0), units);
  const n = mine.length === 1 ? '1 model' : `${mine.length} models`;
  return { description: `Deletes the run, its metric history and its weights on disk: ${n} (${mine.map((m) => m.name).join(', ')}), ${size}. This can't be undone.`, button: `Delete run and ${n}` };
}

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
      await props.onconfirm(cur, () => { if (mounted && props.run?.id === targetId) props.onclose(); }, () => mounted);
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

export interface StopRunProps { run: Run | null; onclose: () => void; onstopped?: (run: Run) => void; }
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

export interface DeleteRunProps { run: Pick<Run, 'id' | 'name'> | null; onclose: () => void; ondeleted?: (run: Pick<Run, 'id' | 'name'>) => void; }
/** Confirmation dialog for deleting a finished run and its saved models. */
export function DeleteRun(props: DeleteRunProps) {
  const models = signal<readonly Model[] | undefined>(undefined);
  const runId = computed(() => props.run?.id ?? null);
  effect(() => {
    const id = runId.get();
    models.set(undefined);
    if (!id) return;
    const ctrl = new AbortController();
    hub.api.models(ctrl.signal).then((m) => !ctrl.signal.aborted && models.set(m), () => {});
    return () => ctrl.abort();
  });
  const words = computed(() => (props.run ? deleteWords(props.run, models.get(), prefs.units) : null));

  return (
    <RunConfirmDialog
      run={props.run}
      onclose={props.onclose}
      title={(r) => `Delete ${r.name}?`}
      description={() => words.get()?.description}
      cancelLabel="Cancel"
      confirmLabel={() => words.get()?.button ?? 'Delete run'}
      icon={Trash}
      errorMsg={() => 'Could not delete the run'}
      onconfirm={async (r, close, isMounted) => {
        const startPath = router.location.path;
        const known = models.peek();
        const gone = known ? runModels(r, known).length : undefined;
        await hub.api.deleteRun(r.id);
        runsChanged();
        modelsChanged();
        close();
        // page-level: the confirm dialog closed above before toasting.
        toast.success(`Deleted ${r.name}`, gone ? `Its weights and ${gone === 1 ? 'model are' : `${gone} models are`} gone too.` : undefined);
        if (isMounted() && router.location.path === startPath) props.ondeleted?.(r);
      }}
    />
  );
}
