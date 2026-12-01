// Model catalog, ranking, vanished/missing model notifications, and empty-state sample images for Playground.
import { computed, effect, signal, untrack, type ReadSignal } from 'fw';
import { hub } from '$lib/api/index';
import { modelsResource, refreshOnModelsChange } from '$lib/api/models';
import { Resource } from '$lib/api/resource';
import type { Dataset, DatasetImage as Img, Model, Run } from '$lib/api/types';
import { router } from '$lib/router';
import { betterModel, modelChoices, scoreContext } from '$lib/scoreSummary';
import { watched } from '$lib/shell/runList';
import { toast } from '$lib/ui/toast';
import { noDatasetsYet, refreshOnDatasetChange } from '../firstStep';

/** The model that was shown and is gone from `list` now that `next` shows instead; null when nothing vanished. */
export const vanished = (prev: Model | null, next: Model | null, list: readonly Model[]): Model | null =>
  !prev || !next || prev.id === next.id || list.some((m) => m.id === prev.id) ? null : prev;

/** The model a link or pick asks for when `list` has no such model; null when present or unasked. */
export const missing = (wanted: string | null, list: readonly Model[]): string | null =>
  wanted && list.length && !list.some((m) => m.id === wanted) ? wanted : null;

/** Watches the active model and notifies once if it vanished or a linked model ID was not found. */
export function followVanished(model: () => Model | null, list: () => readonly Model[], wanted: () => string | null, adopt: (id: string) => void): void {
  let shown: Model | null = null;
  effect(() => {
    const next = model();
    const all = list();
    const asked = wanted();
    untrack(() => {
      const gone = vanished(shown, next, all);
      shown = next;
      if (!next) return;
      if (gone) toast.info(`${gone.name} no longer exists`, `Its run or file was deleted. Showing ${next.name} instead.`);
      else if (missing(asked, all)) toast.info('The linked model was not found', `It was deleted or the link is wrong. Showing ${next.name} instead.`);
      else return;
      adopt(next.id);
    });
  });
}

/** Sample images from the first four datasets, matching the selected model's class list first. */
export function sampleImages(model: ReadSignal<Model | null>): ReadSignal<{ ds: Dataset; img: Img }[] | undefined> {
  const pool = new Resource(async (s) => {
    const list = await hub.api.datasets(s);
    return Promise.all(
      list.slice(0, 4).map((d) =>
        hub.api.datasetImages(d.id, { split: d.splits.val ? 'val' : 'train', limit: 3 }, s).then((r) => r.images.map((img) => ({ ds: d, img }))).catch(() => []),
      ),
    );
  });
  return computed(() => {
    const groups = pool.data;
    if (!groups) return pool.error ? [] : undefined;
    const key = model.get()?.classes.join('|');
    return [...groups].sort((a, b) => Number(b[0]?.ds.classes.join('|') === key) - Number(a[0]?.ds.classes.join('|') === key)).flat().slice(0, 6);
  });
}

export function useModelCatalog(onSyncUrl: (id: string) => void) {
  const models = modelsResource();
  const runs = new Resource((s) => hub.api.runs(s), { startFrom: () => watched.source });
  refreshOnModelsChange(runs);
  const datasets = new Resource((s) => hub.api.datasets(s));
  const noDatasets = computed(() => noDatasetsYet(datasets.data));
  refreshOnDatasetChange(datasets);

  const choices = computed(() => {
    if (!models.data || (!runs.data && !runs.error) || (!datasets.data && !datasets.error)) return [];
    const runById = new Map<string, Run>((runs.data ?? []).map((r) => [r.id, r]));
    const dsById = new Map<string, Dataset>((datasets.data ?? []).map((d) => [d.id, d]));
    return modelChoices(models.data, (m) => scoreContext(m, runById, dsById));
  });
  const ranked = computed(() => choices.get().map((c) => c.model));
  const best = computed(() => [...ranked.get()].sort(betterModel)[0] ?? null);
  const queryModel = computed(() => router.route.query.get('model'));
  const pickedModel = signal<string | null>(null);
  const wanted = computed(() => pickedModel.get() ?? queryModel.get());
  const model = computed((): Model | null => ranked.get().find((m) => m.id === wanted.get()) ?? best.get());
  const modelId = computed(() => model.get()?.id ?? null);
  const o2o = computed(() => model.get()?.head === 'o2o');
  const pickedMeta = computed(() => choices.get().find((c) => c.model.id === modelId.get())?.meta ?? null);

  function chooseModel(id: string) {
    pickedModel.set(id);
    onSyncUrl(id);
  }
  followVanished(() => model.get(), () => ranked.get(), () => wanted.get(), chooseModel);

  return { models, noDatasets, choices, ranked, queryModel, pickedModel, model, modelId, o2o, pickedMeta, chooseModel };
}
