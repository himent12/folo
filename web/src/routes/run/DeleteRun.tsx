// Delete-run confirmation dialog and wording helpers naming the run's saved models and disk size.
import Trash from '$icons/trash-2';
import { computed, effect, signal } from 'fw';
import { hub } from '$lib/api/index';
import { modelsChanged } from '$lib/api/models';
import { runsChanged } from '$lib/api/runs';
import type { Model, Run } from '$lib/api/types';
import { bytes } from '$lib/format';
import { prefs } from '$lib/prefs';
import { router } from '$lib/router';
import { toast } from '$lib/ui/toast';
import { RunConfirmDialog } from './StopRun';

/** Models saved directly from `run`'s weights that are deleted alongside the run. */
export const runModels = (run: Pick<Run, 'id'>, models: readonly Model[]) =>
  models.filter((m) => m.run_id === run.id && (m.source ?? 'run') === 'run');

/** Confirmation description and button label for deleting `run` given freshly fetched `models` (or undefined while loading). */
export function deleteWords(run: Pick<Run, 'id'>, models: readonly Model[] | undefined, units: 'binary' | 'metric' = 'binary') {
  if (!models) return { description: "Deletes the run and its metric history. Its weights and models are deleted too. This can't be undone.", button: 'Delete run' };
  const mine = runModels(run, models);
  if (!mine.length) return { description: "Deletes the run and its metric history. It has no saved weights. This can't be undone.", button: 'Delete run' };
  const size = bytes(mine.reduce((a, m) => a + m.bytes, 0), units);
  const n = mine.length === 1 ? '1 model' : `${mine.length} models`;
  return {
    description: `Deletes the run, its metric history and its weights on disk: ${n} (${mine.map((m) => m.name).join(', ')}), ${size}. This can't be undone.`,
    button: `Delete run and ${n}`,
  };
}

export interface DeleteRunProps {
  run: Pick<Run, 'id' | 'name'> | null;
  onclose: () => void;
  ondeleted?: (run: Pick<Run, 'id' | 'name'>) => void;
}

export default function DeleteRun(props: DeleteRunProps) {
  const models = signal<readonly Model[] | undefined>(undefined);
  const runId = computed(() => props.run?.id ?? null);

  effect(() => {
    const id = runId.get();
    models.set(undefined);
    if (!id) return;
    const ctrl = new AbortController();
    hub.api.models(ctrl.signal).then(
      (m) => !ctrl.signal.aborted && models.set(m),
      () => {},
    );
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
