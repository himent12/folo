// Ordered URL selection, list reconciliation and one independently retryable evaluation per selected checkpoint.
import { computed, createRoot, effect, onCleanup, ReactiveMap, signal, untrack } from 'fw';
import { ApiError, hub } from '$lib/api/index';
import { modelsResource, refreshOnModelsChange } from '$lib/api/models';
import { Resource } from '$lib/api/resource';
import { reuse } from '$lib/api/share';
import type { Model, ModelEval } from '$lib/api/types';
import { prefs } from '$lib/prefs';
import { router } from '$lib/router';
import { modelChoices, scoreContext } from '$lib/scoreSummary';
import { watched } from '$lib/shell/runList';
import { comparison, pickModels, type Ap, type Choice, type Column } from './data';

// Older servers include a revision on dataset detail, but not on /eval. Bracket
// each evaluation with fresh reads. A changed, unknown or unregistered dataset
// can still show individual AP, never a difference based on unverifiable data.
interface Evaluation { report: ModelEval; revision?: string }
async function evaluate(id: string, datasetId: string | null, signal: AbortSignal): Promise<Evaluation> {
  const api = hub.api, demo = hub.mode === 'mock';
  const revision = async () => {
    if (demo) return 'demo';
    if (!datasetId) return;
    try { return (await api.dataset(datasetId, signal)).revision; }
    catch { signal.throwIfAborted(); return; }
  };
  const before = demo ? 'demo' : await revision();
  signal.throwIfAborted();
  const report = await api.modelEval(id, signal);
  signal.throwIfAborted();
  if (demo) return { report, revision: 'demo' };
  if (!before || report.dataset_id !== datasetId) return { report };
  return { report, revision: before === await revision() ? before : undefined };
}

// A baseline change reorders the same reports. Adding or replacing a checkpoint
// refreshes its peers too. A list insertion alone leaves all evaluations intact.
function evaluations(selected: () => Choice[]) {
  const reads = new ReactiveMap<string, {
    model: Model; datasetId: string | null; resource: Resource<Evaluation>; dispose: () => void;
  }>();
  effect(() => {
    const wanted = new Map(selected().map((c) => [c.model.id, c]));
    untrack(() => {
      for (const [id, entry] of reads) {
        const choice = wanted.get(id);
        if (choice && entry.datasetId === choice.ctx.datasetId && reuse(entry.model, choice.model) === entry.model) continue;
        entry.dispose();
        reads.delete(id);
      }
      if (reads.size < wanted.size) {
        for (const entry of reads.values()) void entry.resource.refresh();
      }
      for (const [id, choice] of wanted) if (!reads.has(id)) {
        const datasetId = choice.ctx.datasetId;
        reads.set(id, createRoot((dispose) => ({
          model: choice.model, datasetId, resource: new Resource((s) => evaluate(id, datasetId, s)), dispose,
        })));
      }
    });
  });
  onCleanup(() => { for (const entry of reads.values()) entry.dispose(); });
  return (m: Model) => reads.get(m.id)?.resource;
}

function failureText(error: unknown) {
  if (error instanceof ApiError) {
    if (error.code === 'no_matching_dataset') return 'No dataset has matching classes';
    if (error.code === 'model_not_found') return 'Model no longer available';
  }
  return 'Could not load evaluation';
}

/** Build page state inside the screen's server-epoch key. */
export function modelCompareState() {
  const models = modelsResource();
  const runs = new Resource((s) => hub.api.runs(s), { startFrom: () => watched.source });
  const datasets = new Resource((s) => hub.api.datasets(s));
  refreshOnModelsChange(runs);
  refreshOnModelsChange(datasets);

  const choices = computed(() => {
    const all = models.data ?? [];
    const sources = new Map(runs.stale ? [] : runs.data?.map((r) => [r.id, r]));
    const sets = new Map(datasets.stale ? [] : datasets.data?.map((d) => [d.id, d]));
    const seen = new Set<string>(), duplicate = new Set<string>();
    for (const m of all) { if (seen.has(m.name)) duplicate.add(m.name); seen.add(m.name); }
    const list = modelChoices(all, (m) => scoreContext(m.source === 'file' ? { run_id: null } : m, sources, sets));
    for (const c of list) if (duplicate.has(c.model.name)) {
      c.short += ` (${c.model.id})`;
      c.label += ` (${c.model.id})`;
    }
    return list;
  });
  const requested = computed(() => (router.route.query.get('ids') ?? '').split(',').filter(Boolean));
  const selected = computed(() => {
    const all = choices.get(), ids = requested.get();
    if (all.length < 2 || ((runs.loading || datasets.loading) && all.filter((c) => ids.includes(c.model.id)).length < 2)) return [];
    return pickModels(all, ids);
  });
  const ids = computed(() => selected.get().map((c) => c.model.id));
  const missing = signal<string[]>([]);
  const metric = computed<Ap>(() => router.route.query.get('ap') === '50' ? 'map50' : 'map50_95');
  const peer = computed(() => router.route.query.get('peer'));
  const setIds = (next: string[], show = peer.peek(), ap = metric.peek()) => {
    if (router.location.name !== 'model-compare' || router.route.name !== 'model-compare') return;
    // The first peer is implicit. Keep a later one by ID as other columns move or disappear.
    const page = show && next.indexOf(show) > 1 ? `&peer=${encodeURIComponent(show)}` : '';
    router.go(`/models/compare?ids=${next.map(encodeURIComponent).join(',')}${ap === 'map50' ? '&ap=50' : ''}${page}`, { replace: true });
  };
  effect(() => {
    const next = ids.get(), asked = requested.get();
    if (next.length < 2 || asked.join(',') === next.join(',')) return;
    const known = new Set(choices.get().map((c) => c.model.id));
    missing.set([...new Set(asked.filter((id) => !known.has(id)))]);
    setIds(next);
  });

  const read = evaluations(() => router.route.name === 'model-compare' && !runs.loading && !datasets.loading ? selected.get() : []);
  const columns = computed<Column[]>(() => selected.get().map((choice) => {
    const r = read(choice.model), error = r?.error ?? r?.stale;
    if (r?.refreshing) return { choice };
    return error != null ? { choice, failure: failureText(error) } : { choice, ...r?.data };
  }));
  const data = computed(() => comparison(columns.get(), prefs.units));
  const canExport = () => ids.get().length >= 2 && !runs.loading && !datasets.loading && !data.get().pending && !models.stale;
  const retry = (m: Model) => {
    const r = read(m), error = r?.error ?? r?.stale;
    if (error instanceof ApiError && error.code === 'model_not_found') void models.refresh();
    void r?.refresh();
  };
  const contextError = () => runs.error ?? datasets.error ?? runs.stale ?? datasets.stale;
  const retryContext = () => {
    if (models.stale) void models.refresh();
    if (runs.error ?? runs.stale) void runs.refresh();
    if (datasets.error ?? datasets.stale) void datasets.refresh();
  };
  const ap = { get: () => metric.get(), set: (v: Ap) => setIds(ids.peek(), peer.peek(), v) };
  return { models, choices, selected, ids, setIds, peer, ap, missing, columns, data, canExport, retry, contextError, retryContext };
}
