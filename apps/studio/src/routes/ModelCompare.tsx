// Trained checkpoint comparison (#/models/compare?ids=a,b). The first model is the baseline.
import ChevronLeft from '$icons/chevron-left';
import ChevronRight from '$icons/chevron-right';
import Copy from '$icons/copy';
import Download from '$icons/download';
import GitCompare from '$icons/git-compare-arrows';
import Plus from '$icons/plus';
import TriangleAlert from '$icons/triangle-alert';
import X from '$icons/x';
import { computed, createRoot, css, effect, For, Index, Key, onCleanup, ReactiveMap, Show, signal, tick, untrack, bindable } from 'fw';
import { ApiError, hub } from '$lib/api/index';
import { detectorsResource, refreshOnModelsChange } from '$lib/api/models';
import { Resource } from '$lib/api/resource';
import { reuse } from '$lib/api/share';
import type { Model, ModelEval } from '$lib/api/types';
import { count, metric } from '$lib/format';
import { prefs } from '$lib/prefs';
import { href, router } from '$lib/router';
import { modelChoices, scoreContext } from '$lib/scoreSummary';
import { setCrumbs } from '$lib/shell/crumbs';
import Page from '$lib/shell/Page';
import { pageKeys } from '$lib/shell/pageCommands';
import { watched } from '$lib/shell/runList';
import { downloadText, safeFilename } from '$lib/tableExport';
import Button from '$lib/ui/Button';
import EmptyState from '$lib/ui/EmptyState';
import ErrorState from '$lib/ui/ErrorState';
import Kbd from '$lib/ui/Kbd';
import { keyPrefs } from '$lib/ui/keyPrefs';
import Menu, { type MenuItem } from '$lib/ui/Menu';
import NoValue from '$lib/ui/NoValue';
import Panel from '$lib/ui/Panel';
import Segmented from '$lib/ui/Segmented';
import Select from '$lib/ui/Select';
import Skeleton from '$lib/ui/Skeleton';
import Spinner from '$lib/ui/Spinner';
import { toast } from '$lib/ui/toast';
import { comparison, delta, pickModels, report, signed, type Ap, type Choice, type Column, type Comparison, type ScoreRow } from './modelCompare/data';
import { copyWithToast, isEscapeBlocked, useAnnounce, usePhone } from './routeUi';
import Callout from './run/Callout';

function Tables(props: { data: Comparison; slots: number[]; ap: Ap }) {
  const ap = bindable(props, 'ap');
  const rows = computed(() => {
    const all = props.data.classes[ap.get()];
    return props.slots.length === props.data.models.length ? all : all.filter((row) => props.slots.some((i) => row.values[i] != null));
  });
  const directional = () => !props.data.caution && !props.data.pending;
  const heading = (lead: string, source?: 'saved' | 'current') => (
    <thead>
      <tr>
        <th scope="col">{lead}</th>
        <For each={props.slots} key={(i) => i}>
          {(i) => (
            <th scope="col" class="r" class:base={i() === 0}>
              <a href={href(`/models/${encodeURIComponent(props.data.models[i()]!.id)}`)}>{props.data.names[i()]}</a>
              {i() === 0 ? <span class="sr-only"> (baseline)</span> : null}
              {source ? <span class="source">{props.data[source][i()]}</span> : null}
            </th>
          )}
        </For>
      </tr>
    </thead>
  );
  const sameRun = () => !!props.data.models[0]?.run_id && props.data.models.every((m) => m.run_id === props.data.models[0]!.run_id);
  const scores = (values: () => ScoreRow[], saved = false) => (
    <tbody>
      <For each={values()} key={(r) => r.label}>
        {(r) => (
          <tr>
            <th scope="row">{r().label}</th>
            <For each={props.slots} key={(i) => i}>
              {(i) => {
                const v = () => r().values[i()], d = () => delta(r(), i());
                const color = () => directional() && (!saved || sameRun()) && !r().threshold ? d() ?? 0 : 0;
                return (
                  <td class="r" class:base={i() === 0}>
                    {v() != null ? (
                      <span class="reading">
                        {!r().threshold ? <span class="track" aria-hidden="true"><span style:width={`${Math.max(0, Math.min(1, v()!)) * 100}%`} /></span> : null}
                        <span class="value">{metric(v())}</span>
                        {i() > 0 ? (
                          <span class="delta" class:up={color() > 0} class:down={color() < 0}>
                            {d() == null ? <NoValue label={r().comparable?.[i()] === false ? 'different or unverified evaluations' : 'no baseline score'} /> : <><span class="sr-only">Change from baseline </span>{signed(d()!)}</>}
                          </span>
                        ) : null}
                      </span>
                    ) : <NoValue label="score unavailable" />}
                  </td>
                );
              }}
            </For>
          </tr>
        )}
      </For>
    </tbody>
  );
  return (
    <>
      <Panel title="Saved metrics" meta="Δ from baseline" pad="none" id="model-scores">
        <table class="table" aria-label="Saved metrics and changes from baseline">{heading('Metric', 'saved')}{scores(() => props.data.scores, true)}</table>
      </Panel>
      <Panel title="Per-class AP" meta={rows.get().length ? count(rows.get().length, 'class', 'classes') : undefined} pad="none" id="model-ap"
        actions={() => <Segmented size="sm" label="Per-class metric" bind:value={ap} options={[{ value: 'map50_95', label: 'AP50-95' }, { value: 'map50', label: 'AP50' }]} />}>
        <table class="table" aria-label={ap.get() === 'map50' ? 'Per-class AP50' : 'Per-class AP50-95'} aria-busy={props.data.pending}>{heading('Class', 'current')}{scores(() => rows.get())}</table>
        {rows.get().length ? <p class="note">Current evaluations, matched by class name. A dash means the score or baseline is missing.</p>
          : props.data.pending ? <div class="note"><Skeleton w="100%" h="20px" /></div> : <p class="note">No per-class scores available.</p>}
      </Panel>
      <Panel title="Model details" pad="none" id="model-details">
        <table class="table" aria-label="Model details">
          {heading('Detail')}
          <tbody>
            <For each={props.data.details} key={(r) => r.label}>
              {(r) => <tr><th scope="row">{r().label}</th><For each={props.slots} key={(i) => i}>{(i) => <td class="r" class:base={i() === 0}>{r().values[i()] ?? <NoValue label="unknown" />}</td>}</For></tr>}
            </For>
          </tbody>
        </table>
      </Panel>
    </>
  );
}

// Older servers include a revision on dataset detail, but not on /eval. Bracket each evaluation with fresh reads.
interface Evaluation { report: ModelEval; revision?: string }
async function evaluate(id: string, datasetId: string | null, signal: AbortSignal): Promise<Evaluation> {
  const api = hub.api, demo = hub.mode === 'mock';
  const revision = async () => {
    if (demo) return 'demo';
    if (!datasetId) return;
    try { return (await api.dataset(datasetId, signal)).revision; } catch { signal.throwIfAborted(); return; }
  };
  const before = demo ? 'demo' : await revision();
  signal.throwIfAborted();
  const res = await api.modelEval(id, signal);
  signal.throwIfAborted();
  if (demo) return { report: res, revision: 'demo' };
  return !before || res.dataset_id !== datasetId ? { report: res } : { report: res, revision: before === await revision() ? before : undefined };
}

function evaluations(selected: () => Choice[]) {
  const reads = new ReactiveMap<string, { model: Model; datasetId: string | null; resource: Resource<Evaluation>; dispose: () => void }>();
  effect(() => {
    const wanted = new Map(selected().map((c) => [c.model.id, c]));
    untrack(() => {
      for (const [id, entry] of reads) {
        const choice = wanted.get(id);
        if (choice && entry.datasetId === choice.ctx.datasetId && reuse(entry.model, choice.model) === entry.model) continue;
        entry.dispose(); reads.delete(id);
      }
      if (reads.size < wanted.size) for (const entry of reads.values()) void entry.resource.refresh();
      for (const [id, choice] of wanted) if (!reads.has(id)) {
        const datasetId = choice.ctx.datasetId;
        reads.set(id, createRoot((dispose) => ({ model: choice.model, datasetId, resource: new Resource((s) => evaluate(id, datasetId, s)), dispose })));
      }
    });
  });
  onCleanup(() => { for (const entry of reads.values()) entry.dispose(); });
  return (m: Model) => reads.get(m.id)?.resource;
}

const failureText = (e: unknown) => e instanceof ApiError && e.code === 'no_matching_dataset' ? 'No dataset has matching classes'
  : e instanceof ApiError && e.code === 'model_not_found' ? 'Model no longer available' : 'Could not load evaluation';

function modelCompareState() {
  const models = detectorsResource(), runs = new Resource((s) => hub.api.runs(s), { startFrom: () => watched.source }), datasets = new Resource((s) => hub.api.datasets(s));
  refreshOnModelsChange(runs); refreshOnModelsChange(datasets);
  const choices = computed(() => {
    const all = models.data ?? [], sources = new Map(runs.stale ? [] : runs.data?.map((r) => [r.id, r])), sets = new Map(datasets.stale ? [] : datasets.data?.map((d) => [d.id, d]));
    const seen = new Set<string>(), duplicate = new Set<string>();
    for (const m of all) { if (seen.has(m.name)) duplicate.add(m.name); seen.add(m.name); }
    const list = modelChoices(all, (m) => scoreContext(m.source === 'file' ? { run_id: null } : m, sources, sets));
    for (const c of list) if (duplicate.has(c.model.name)) { c.short += ` (${c.model.id})`; c.label += ` (${c.model.id})`; }
    return list;
  });
  const requested = computed(() => (router.route.query.get('ids') ?? '').split(',').filter(Boolean));
  const selected = computed(() => {
    const all = choices.get(), ids = requested.get();
    return all.length < 2 || ((runs.loading || datasets.loading) && all.filter((c) => ids.includes(c.model.id)).length < 2) ? [] : pickModels(all, ids);
  });
  const ids = computed(() => selected.get().map((c) => c.model.id)), missing = signal<string[]>([]);
  const metric = computed<Ap>(() => router.route.query.get('ap') === '50' ? 'map50' : 'map50_95'), peer = computed(() => router.route.query.get('peer'));
  const setIds = (next: string[], show = peer.peek(), ap = metric.peek()) => {
    if (router.location.name !== 'model-compare' || router.route.name !== 'model-compare') return;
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
    return r?.refreshing ? { choice } : error != null ? { choice, failure: failureText(error) } : { choice, ...r?.data };
  }));
  const data = computed(() => comparison(columns.get(), prefs.units));
  const canExport = () => ids.get().length >= 2 && !runs.loading && !datasets.loading && !data.get().pending && !models.stale;
  const retry = (m: Model) => { const r = read(m), error = r?.error ?? r?.stale; if (error instanceof ApiError && error.code === 'model_not_found') void models.refresh(); void r?.refresh(); };
  const contextError = () => runs.error ?? datasets.error ?? runs.stale ?? datasets.stale;
  const retryContext = () => { if (models.stale) void models.refresh(); if (runs.error ?? runs.stale) void runs.refresh(); if (datasets.error ?? datasets.stale) void datasets.refresh(); };
  const ap = { get: () => metric.get(), set: (v: Ap) => setIds(ids.peek(), peer.peek(), v) };
  return { models, choices, selected, ids, setIds, peer, ap, missing, columns, data, canExport, retry, contextError, retryContext };
}

export default function ModelCompare() {
  setCrumbs({ label: 'Models', path: '/models' }, { label: 'Compare models' });
  return <Key when={hub.epoch}><ComparisonPage /></Key>;
}

function ComparisonPage() {
  const s = modelCompareState(), phone = usePhone();
  const { announce, liveNote, isAlive } = useAnnounce();
  const ready = () => s.ids.get().length >= 2, candidates = computed(() => s.choices.get().filter((c) => !s.ids.get().includes(c.model.id)));
  const candidateGroups = computed(() => {
    const groups = new Map<string, ReturnType<typeof candidates.get>>();
    for (const c of candidates.get()) (groups.get(c.group) ?? (groups.set(c.group, []), groups.get(c.group)!)).push(c);
    return [...groups];
  });
  const paired = () => phone.current && s.ids.get().length > 2, other = () => Math.max(1, s.ids.get().indexOf(s.peer.get() ?? ''));
  const slots = computed(() => (paired() ? [0, other()] : s.ids.get().map((_, i) => i)));
  const step = (d: number) => { const ids = s.ids.peek(), n = ids.length - 1; s.setIds(ids, ids[1 + (other() - 1 + d + n) % n]!); };
  function choose(next: string[], show: string | null, focus?: number | 'add' | 'baseline') {
    s.setIds(next, show); s.missing.set([]);
    announce(`${next.length} models. Baseline is ${s.data.peek().names[0]}.`);
    if (focus != null) void tick().then(() => { if (isAlive()) (document.getElementById(`compare-model-${focus}`) ?? document.getElementById(`compare-model-${next.length - 1}`))?.focus(); });
  }
  const baseline = (id: string) => { const ids = s.ids.peek(); if (id !== ids[0]) choose([id, ...ids.filter((v) => v !== id)], ids[0]!, 'baseline'); };
  pageKeys((key) => {
    if (key.toLowerCase() !== 'b' || !ready() || isEscapeBlocked()) return false;
    const [base, ...rest] = s.ids.peek(); choose([...rest, base!], base!); return true;
  });

  function exportReport(format: 'md' | 'csv', copy = false) {
    if (!s.canExport()) return;
    const data = s.data.peek(), text = report(data, format), label = format === 'md' ? 'Markdown' : 'CSV', detail = `Comparison of ${data.models.length} models.`;
    if (copy) void copyWithToast(text, `${label} copied`, `Could not copy ${label}`, detail);
    else if (downloadText(text, safeFilename(`${data.names.join('-vs-')}-compare`, format), `text/${format === 'md' ? 'markdown' : 'csv'};charset=utf-8`)) toast.success(`${label} downloaded`, detail);
  }
  const exports: MenuItem[] = [
    { label: 'Download CSV', icon: Download, onclick: () => exportReport('csv') }, { label: 'Download Markdown', icon: Download, onclick: () => exportReport('md') },
    { label: 'Copy CSV', icon: Copy, onclick: () => exportReport('csv', true) }, { label: 'Copy Markdown', icon: Copy, onclick: () => exportReport('md', true) },
  ];
  const actions = () => (
    <>
      {s.ids.get().length < 4 && candidates.get().length ? (
        <label class="add">
          <Plus size={14} aria-hidden="true" />Add model
          <select id="compare-model-add" aria-label="Add model" onchange={(e) => {
            const id = e.currentTarget.value, ids = s.ids.peek();
            if (id && ids.length < 4 && !ids.includes(id)) choose([...ids, id], id, 'add');
            e.currentTarget.value = '';
          }}>
            <option value="">Add model</option>
            <Index each={candidateGroups.get()}>{(group) => (
              <optgroup label={group()[0]}><For each={group()[1]} key={(c) => c.model.id}>{(c) => <option value={c().model.id}>{c().label}</option>}</For></optgroup>
            )}</Index>
          </select>
        </label>
      ) : null}
      <Menu icon={Download} text={phone.current ? undefined : 'Export'} label="Export model comparison" items={exports} disabled={!s.canExport()} />
    </>
  );
  const facts = () => (<><span>{s.ids.get().length} of 4 selected</span>{keyPrefs.singleKeys ? <span class="keys"><Kbd keys="B" subtle /> Next baseline</span> : null}</>);
  const ModelPickers = () => (
    <div class="models" role="group" aria-label="Models to compare" style={{ '--n': s.ids.get().length }}>
      <Index each={s.selected.get()}>
        {(choice, i) => {
          const id = () => choice().model.id;
          const options = computed(() => s.choices.get().filter((c) => c.model.id === id() || !s.ids.get().includes(c.model.id)).map((c) => ({ value: c.model.id, label: c.label, short: c.short, group: c.group })));
          const value = { get: id, set: (v: string) => { const next = [...s.ids.peek()]; if (!v || next.includes(v)) return; next[i] = v; choose(next, i ? v : s.peer.peek()); } };
          return (
            <div class="slot">
              <div class="tools">
                <button type="button" class="base" id={i === 0 ? 'compare-model-baseline' : undefined} aria-pressed={i === 0} aria-label={`${i === 0 ? 'Baseline' : 'Set baseline'} for ${choice().short}`} onclick={() => baseline(id())}>
                  {i === 0 || phone.current ? 'Baseline' : 'Set baseline'}
                </button>
                {s.ids.get().length > 2 ? <Button variant="ghost" size="sm" icon={X} aria-label={`Remove ${choice().short}`} onclick={() => { const next = s.ids.peek().filter((v) => v !== id()); choose(next, s.peer.peek(), Math.min(next.length - 1, i)); }} /> : null}
              </div>
              <Select id={`compare-model-${i}`} label={i ? `Model ${i + 1}` : 'Baseline model'} bind:value={value} options={options.get()} />
            </div>
          );
        }}
      </Index>
    </div>
  );
  return (
    <Page title="Compare models" sub={ready() ? facts : undefined} subPhone={ready() ? () => <span>{s.ids.get().length} of 4 selected</span> : undefined} actions={ready() ? actions : undefined}>
      <Show when={ready()} fallback={s.models.error && !s.models.data ? (
        <ErrorState title="Could not load models" error={s.models.error} retry={() => s.models.refresh()} />
      ) : (s.models.data && s.models.data.length < 2) ? (
        <Panel pad="none"><EmptyState icon={GitCompare} title="Two models needed" description="Finish a training run or import weights to compare at least two models." actions={() => <Button href={href('/models')}>All models</Button>} /></Panel>
      ) : <div role="status" aria-label="Loading models"><Skeleton w="100%" h="108px" /><Skeleton w="100%" h="320px" /></div>}>
        <ModelPickers />
        {s.missing.get().length ? <div role="status" class="notice"><span>Updated the selection. Unavailable models: {s.missing.get().join(', ')}.</span><Button size="sm" variant="ghost" onclick={() => s.missing.set([])}>Dismiss</Button></div> : null}
        {s.models.stale || s.contextError() ? <div class="notice" role="status"><span>{s.models.stale ? 'Could not refresh the models. These scores may be out of date.' : 'Could not load all run and dataset information.'}</span><Button size="sm" onclick={s.retryContext}>Retry</Button></div> : null}
        {s.data.get().caution ? <Callout icon={TriangleAlert} tone="warning" title="Compare with caution" label="Evaluation context">{s.data.get().caution}</Callout> : null}
        {s.data.get().pending ? <div class="notice" role="status"><Spinner /> Loading per-class evaluations…</div> : null}
        <For each={s.columns.get().filter((c) => c.failure)} key={(c) => c.choice.model.id}>
          {(c) => <div class="notice" role="status"><span>{c().choice.short} · {c().failure}.</span><Button size="sm" aria-label={`Retry evaluation for ${c().choice.short}`} onclick={() => s.retry(c().choice.model)}>Retry</Button></div>}
        </For>
        {paired() ? (
          <div class="pager">
            <Button variant="ghost" icon={ChevronLeft} aria-label="Previous model" onclick={() => step(-1)} />
            <span aria-live="polite">{s.data.get().names[other()]} · {other()} of {s.ids.get().length - 1}</span>
            <Button variant="ghost" icon={ChevronRight} aria-label="Next model" onclick={() => step(1)} />
          </div>
        ) : null}
        <Tables data={s.data.get()} slots={slots.get()} bind:ap={s.ap} />
      </Show>
      <p class="sr-only" role="status">{liveNote.get()}</p>
    </Page>
  );
}

css`
  .keys, .add, .tools, .notice, .pager { display: flex; align-items: center; gap: var(--space-2); }
  .keys, .notice, .pager { color: var(--text-secondary); font-size: var(--type-sm-size); }
  .notice, .pager { overflow-wrap: anywhere; }
  .pager { justify-content: space-between; text-align: center; }
  .add { position: relative; padding: 0 var(--space-3); height: var(--size-row); border: 1px solid var(--line-default); background: var(--bg-raised); border-radius: var(--radius-md); box-shadow: var(--shadow-sm); font-weight: var(--weight-medium); white-space: nowrap; }
  .add select { position: absolute; inset: 0; width: 100%; opacity: 0; cursor: pointer; }
  .add:focus-within { outline: var(--size-focus-ring) solid var(--focus); outline-offset: 2px; }
  .add:hover { border-color: var(--line-strong); }
  .models { display: grid; grid-template-columns: repeat(var(--n), minmax(0, 1fr)); gap: var(--space-4); }
  .slot { display: grid; gap: var(--space-1); grid-template-columns: minmax(0, 1fr); grid-template-rows: auto 1fr; }
  /* Let long checkpoint names size the native picker's hit area, even at 320 px. */
  .slot :global(.select) { display: grid; grid-template-columns: minmax(0, 1fr); }
  .slot :global(select) { grid-area: 1 / 1; height: 100%; min-height: var(--control-md); }
  .slot :global(.select .shown) { grid-area: 1 / 1; position: relative; inset: auto; align-self: center; padding: var(--space-1) 28px var(--space-1) var(--space-3); white-space: normal; line-height: var(--type-base-line); overflow-wrap: anywhere; }
  .tools { justify-content: space-between; min-height: var(--control-sm); }
  .tools .base { min-height: var(--control-sm); display: flex; align-items: center; gap: var(--space-2); color: var(--text-secondary); font-size: var(--type-sm-size); font-weight: var(--weight-medium); }
  .tools .base::before { content: ''; width: 8px; height: 8px; border-radius: 50%; box-shadow: 0 0 0 1px var(--line-strong); }
  .tools .base[aria-pressed="true"] { color: var(--accent-text); }
  .tools .base[aria-pressed="true"]::before { background: var(--accent-solid); box-shadow: none; }
  .tools .base:hover { color: var(--text-primary); }
  @media (max-width: 1023px) {
    .models { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: var(--space-2) var(--space-4); }
  }
  @media (max-width: 767px) {
    .models { grid-template-columns: minmax(0, 1fr); }
    .slot { display: flex; align-items: center; gap: var(--space-2); }
    .slot :global(.select) { flex: 1; order: -1; }
    .tools { gap: 0; }
    .tools .base { min-width: 68px; white-space: nowrap; gap: var(--space-1-5); }
  }
  @media (pointer: coarse) {
    .add, .tools .base, .slot :global(select) { min-height: 44px; }
    .add select { font-size: var(--type-lg-size); }
  }
  table { table-layout: fixed; }
  .table th, .table td { white-space: normal; overflow-wrap: anywhere; padding-block: var(--space-2); }
  .table th:first-child { width: 168px; }
  thead th { position: sticky; top: var(--size-topbar); z-index: 1; background: var(--bg-raised); vertical-align: top; }
  thead a { font-size: var(--type-base-size); color: var(--text-primary); }
  thead a:hover { text-decoration: underline; text-underline-offset: 3px; }
  .source { display: block; color: var(--text-secondary); font-weight: var(--weight-regular); margin-top: 2px; }
  tbody th { font-size: var(--type-base-size); }
  tbody tr:last-child th { border-bottom: 0; }
  tbody tr:hover { background: var(--bg-hover); }
  thead .base a { color: var(--accent-text); }
  tbody .base { background: color-mix(in srgb, var(--accent-muted) 36%, transparent); }
  .reading { display: flex; align-items: center; justify-content: flex-end; gap: var(--space-3); white-space: nowrap; }
  .value { font-weight: var(--weight-medium); }
  .delta { min-width: 7ch; font-size: var(--type-sm-size); color: var(--text-tertiary); }
  .up { color: var(--success-text); }
  .down { color: var(--danger-text); }
  .track { height: 4px; width: 112px; border-radius: var(--radius-full); background: var(--line-default); }
  .table:has(th:nth-child(5)) .track { width: 56px; }
  .track span { display: block; height: 100%; background: var(--chart-1); border-radius: inherit; }
  .base .track span { background: var(--accent-solid); }
  .note { padding: var(--space-3) var(--space-4); border-top: 1px solid var(--line-subtle); color: var(--text-tertiary); font-size: var(--type-sm-size); }
  @media (max-width: 1279px) { .table:has(th:nth-child(4)) .track { width: 80px; } .table:has(th:nth-child(5)) .track { display: none; } .table th:first-child { width: 140px; } }
  @media (max-width: 1023px) { .track { display: none; } .reading { gap: var(--space-1); } }
  @media (max-width: 767px) { .table th:first-child { width: max(92px, 29%); } .table th, .table td { padding-inline: var(--space-2); } .reading { flex-direction: column; align-items: flex-end; gap: 0; } .table tbody th, thead a { font-size: var(--type-sm-size); } .note { padding: var(--space-3); } }
`;
