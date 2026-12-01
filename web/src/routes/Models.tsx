// Models list (`#/models`): grouped by evaluation dataset/split, ranked per comparable group, URL-synced filters & export.
import Box from '$icons/box';
import Download from '$icons/download';
import Search from '$icons/search';
import { computed, css, effect, For, MediaQuery, onCleanup, signal, untrack } from 'fw';
import { hub } from '$lib/api/index';
import { modelsResource, refreshOnModelsChange } from '$lib/api/models';
import { Resource } from '$lib/api/resource';
import type { Dataset, Model, Run } from '$lib/api/types';
import { unlike, versusYolo26n } from '$lib/benchmarks';
import { bestMark, bestWord } from '$lib/bestMark';
import { media } from '$lib/design/tokens';
import { ago, bytes, compact, date, metric, sizeParts } from '$lib/format';
import { prefs } from '$lib/prefs';
import { href, router } from '$lib/router';
import { filterLabel, groupKey, groupLabel, rankKey, scoreContext, splitLabel, type ScoreContext } from '$lib/scoreSummary';
import { ownCreateAction, setCrumbs } from '$lib/shell/crumbs';
import Page from '$lib/shell/Page';
import PhoneSections from '$lib/shell/PhoneSections';
import { watched } from '$lib/shell/runList';
import { exportTableCsv, exportTableJson } from '$lib/tableExport';
import { loadThroughput, measuredLatency, measuredTraining } from '$lib/throughput';
import Button from '$lib/ui/Button';
import EmptyState from '$lib/ui/EmptyState';
import ErrorState from '$lib/ui/ErrorState';
import Ident from '$lib/ui/Ident';
import Input from '$lib/ui/Input';
import Menu, { type MenuItem } from '$lib/ui/Menu';
import Meta from '$lib/ui/Meta';
import Panel from '$lib/ui/Panel';
import { rowNav } from '$lib/ui/rowNav';
import Segmented from '$lib/ui/Segmented';
import Select from '$lib/ui/Select';
import Skeleton from '$lib/ui/Skeleton';
import SortHeader from '$lib/ui/SortHeader';
import TableState from '$lib/ui/TableState';
import FirstStepAction, { noDatasetsYet, refreshOnDatasetChange } from './firstStep';
import { isLast } from './model/weightsEpoch';
import { modelsExport } from './models/export';
import { emptyFilterSummary, leftForModel, readState, returnQuery, writeState, type ModelSortKey as Key } from './models/listState';
import Versus from './models/Versus';

interface Col {
  key: Key;
  label: string;
  num?: boolean;
  get: (m: Model) => number | string | null;
  hide?: 'md' | 'lg';
  w?: string;
}
interface EvalSet {
  key: string;
  label: string;
  filter: string;
  ctx: ScoreContext;
  ranked: boolean;
}
type Group = EvalSet & { rows: Model[] };

const SK_GROUPS = [2, 3, 2];
const GROUP_NAME = 'Filter by evaluation dataset or source';
const GROUP_LABEL = `Group: ${GROUP_NAME.charAt(0).toLowerCase()}${GROUP_NAME.slice(1)}`;
const otherRank = (k: string) => (k === '~published' ? 1 : k === '~imported' ? 2 : k.startsWith('~') ? 3 : 0);
const splitRank = (s: string | null) => (s === 'val' ? 0 : s === 'test' ? 1 : 2);
const groupOrder = (a: { key: string; ctx: ScoreContext }, b: { key: string; ctx: ScoreContext }) =>
  otherRank(a.key) - otherRank(b.key) || (a.ctx.datasetName ?? '').localeCompare(b.ctx.datasetName ?? '') || splitRank(a.ctx.split) - splitRank(b.ctx.split);
const hideCls = (c: Col) => (c.hide ? `hide-${c.hide}` : '');
const benchUnlike = versusYolo26n.filter((v) => unlike[v.metric]).length;
const finite = (v: number | null | undefined): number | null => (typeof v === 'number' && Number.isFinite(v) ? v : null);
const range = (n: number) => Array.from({ length: n }, (_, i) => i);

export default function Models() {
  setCrumbs({ label: 'Models' });

  const models = modelsResource();
  ownCreateAction(() => models.data?.length === 0);
  const runs = new Resource((s) => hub.api.runs(s), { startFrom: () => watched.source });
  refreshOnModelsChange(runs);
  const datasets = new Resource((s) => hub.api.datasets(s));
  const noDatasets = computed(() => noDatasetsYet(datasets.data));
  refreshOnDatasetChange(datasets);
  const system = new Resource((s) => hub.api.system(s));
  const modelsDir = computed(() => (system.data?.data_dir ? `\`${system.data.data_dir}/models\`` : "the models folder of the server's data directory"));
  const throughput = new Resource((s) => loadThroughput(hub.api, s));
  const benchHere = computed(() => [measuredLatency(throughput.data, 'folo-n'), measuredTraining(throughput.data, 'folo-n')].filter(Boolean).length);

  const runById = computed(() => new Map<string, Run>((runs.data ?? []).map((r) => [r.id, r])));
  const sameAsBest = (m: Model) => {
    const r = isLast(m) && m.run_id ? runById.get().get(m.run_id) : undefined;
    return !!r && r.status === 'completed' && r.best?.epoch === r.epochs;
  };
  const sourceName = (m: Model) => (m.run_id ? (runById.get().get(m.run_id)?.name ?? m.run_id) : '');
  const dsById = computed(() => new Map<string, Dataset>((datasets.data ?? []).map((d) => [d.id, d])));

  const evals = computed(() => {
    const runMap = runById.get();
    const dsMap = dsById.get();
    const out = new Map<string, EvalSet>();
    for (const m of models.data ?? []) {
      const ctx = scoreContext(m, runMap, dsMap);
      out.set(m.id, { key: groupKey(ctx), label: groupLabel(ctx), filter: filterLabel(ctx), ctx, ranked: rankKey(ctx) !== null });
    }
    return out;
  });
  const evalSet = (m: Model) => evals.get().get(m.id)!;

  const cols = computed<Col[]>(() => [
    { key: 'name', label: 'Model', get: (m) => m.name.toLowerCase() },
    { key: 'arch', label: 'Architecture', get: (m) => m.arch, w: '112px' },
    { key: 'classes', label: 'Classes', num: true, get: (m) => m.classes.length, hide: 'md', w: '88px' },
    { key: 'bytes', label: 'Size', num: true, get: (m) => m.bytes, hide: 'md', w: '96px' },
    { key: 'map50_95', label: 'mAP50-95', num: true, get: (m) => finite(m.metrics?.map50_95), w: '136px' },
    { key: 'map50', label: 'mAP50', num: true, get: (m) => finite(m.metrics?.map50), w: '88px' },
    { key: 'source', label: 'Source run', get: (m) => sourceName(m).toLowerCase() || null, hide: 'md', w: '144px' },
    { key: 'created', label: 'Created', num: true, get: (m) => finite(Date.parse(m.created)), w: '112px' },
  ]);

  const back = untrack(() => returnQuery(router.entry, router.route.query));
  if (back !== null) router.go(`/models?${back}`, { replace: true });
  const startQuery = back !== null ? new URLSearchParams(back) : untrack(() => router.route.query);
  const start = readState(startQuery);
  const sortKey = signal<Key>(start.sort);
  const sortDir = signal<'asc' | 'desc'>(start.dir);
  const query = signal(start.q);
  const dsFilter = signal(start.group);
  const norm = (q: URLSearchParams) => writeState(readState(q));
  let written = norm(startQuery);
  onCleanup(() => { if (router.location.name === 'model') leftForModel(router.entry, written); });
  effect(() => {
    const next = writeState({ group: dsFilter.get(), sort: sortKey.get(), dir: sortDir.get(), q: query.get() });
    if (next === written || untrack(() => router.route.name) !== 'models' || untrack(() => router.location.name) !== 'models') return;
    written = next;
    router.go(`/models${next ? `?${next}` : ''}`, { replace: true });
  });
  effect(() => {
    const r = router.route;
    if (r.name !== 'models' || norm(r.query) === written) return;
    const st = readState(r.query);
    written = norm(r.query);
    dsFilter.set(st.group);
    sortKey.set(st.sort);
    sortDir.set(st.dir);
    query.set(st.q);
  });

  function sortBy(c: Col) {
    if (sortKey.peek() === c.key) sortDir.set(sortDir.peek() === 'asc' ? 'desc' : 'asc');
    else {
      sortKey.set(c.key);
      sortDir.set(c.num ? 'desc' : 'asc');
    }
  }

  const matches = (m: Model, q: string) => !q || `${m.name} ${m.arch} ${m.id} ${sourceName(m)} ${evalSet(m).ctx.datasetName ?? ''}`.toLowerCase().includes(q);

  const groups = computed(() => {
    const q = query.get().trim().toLowerCase();
    const all = cols.get();
    const col = all.find((c) => c.key === sortKey.get()) ?? all[0]!;
    const sign = sortDir.get() === 'asc' ? 1 : -1;
    const filter = dsFilter.get();
    const by = new Map<string, Group>();
    for (const m of models.data ?? []) {
      const e = evalSet(m);
      if ((filter !== 'all' && e.key !== filter) || !matches(m, q)) continue;
      if (!by.has(e.key)) by.set(e.key, { ...e, rows: [] });
      by.get(e.key)!.rows.push(m);
    }
    const out = [...by.values()].sort(groupOrder);
    for (const g of out) {
      g.rows.sort((a, b) => {
        const x = col.get(a);
        const y = col.get(b);
        if (x === null || y === null) return x === y ? a.name.localeCompare(b.name) : x === null ? 1 : -1;
        const d = typeof x === 'number' && typeof y === 'number' ? x - y : String(x).localeCompare(String(y));
        return d * sign || a.name.localeCompare(b.name);
      });
    }
    return out;
  });
  const shownCount = computed(() => groups.get().reduce((a, g) => a + g.rows.length, 0));
  const groupPending = computed(() => {
    const cur = dsFilter.get();
    return cur !== 'all' && cur !== '~published' && cur !== '~imported' && ((!runs.data && !runs.error) || (!datasets.data && !datasets.error));
  });
  const hasRows = computed(() => (models.data && !groupPending.get() ? shownCount.get() > 0 : !models.error));
  const hasData = computed(() => (models.data ? models.data.length > 0 : !models.error));
  const phone = new MediaQuery(media.phone, false);

  const best = computed(() => {
    const marks = new Map<string, string>();
    const decimals = new Map<string, number>();
    for (const g of groups.get()) {
      if (!g.ranked || g.rows.length < 2) continue;
      const m = bestMark(g.rows.map((r) => (sameAsBest(r) ? null : r.metrics?.map50_95)));
      for (const i of m.best) marks.set(g.rows[i]!.id, bestWord(m));
      for (const r of g.rows) if (sameAsBest(r)) marks.set(r.id, 'same as best');
      if (m.decimals > 3) for (const r of g.rows) decimals.set(r.id, m.decimals);
    }
    return { marks, decimals };
  });
  const score = (m: Model) => {
    const d = best.get().decimals;
    return m.metrics && d.has(m.id) ? m.metrics.map50_95.toFixed(d.get(m.id)) : metric(m.metrics?.map50_95);
  };

  const dsOptions = computed(() => {
    const keys = new Map<string, EvalSet & { n: number }>();
    for (const m of models.data ?? []) {
      const e = evalSet(m);
      const k = keys.get(e.key) ?? { ...e, n: 0 };
      k.n++;
      keys.set(e.key, k);
    }
    return [
      { value: 'all', label: 'All', meta: String(models.data?.length ?? 0) },
      ...[...keys.values()].sort(groupOrder).map((k) => ({ value: k.key, label: k.filter, meta: String(k.n) })),
    ];
  });
  const segOptions = computed(() => {
    const base = dsOptions.get();
    const cur = dsFilter.get();
    return cur !== 'all' && !groupPending.get() && !base.some((o) => o.value === cur)
      ? [...base, { value: cur, label: 'Unknown group', meta: '0' }]
      : base;
  });
  const pickOptions = computed(() => segOptions.get().map((o) => ({ value: o.value, label: `${o.label} · ${o.meta}` })));
  const activeGroupLabel = computed(() => (dsFilter.get() === 'all' ? null : (dsOptions.get().find((o) => o.value === dsFilter.get())?.label ?? null)));
  const emptySummary = computed(() => emptyFilterSummary({ group: dsFilter.get(), q: query.get() }, activeGroupLabel.get()));
  const facts = computed(() => {
    const all = models.data;
    if (!all?.length) return null;
    const sets = new Set(all.map((m) => evalSet(m).ctx.datasetId).filter(Boolean)).size;
    const size = all.reduce((a, m) => a + m.bytes, 0);
    return [`${all.length} ${all.length === 1 ? 'model' : 'models'}`, sets ? `${sets} ${sets === 1 ? 'dataset' : 'datasets'}` : '', bytes(size, prefs.units)]
      .filter(Boolean)
      .join(' · ');
  });
  const strongScore = computed<Key>(() => (sortKey.get() === 'map50' ? 'map50' : 'map50_95'));

  const groupHead = (g: () => Group) => (
    <>
      {g().ranked && g().ctx.split && g().ctx.datasetId ? (
        <span>{splitLabel(g().ctx.split!)} of <a class="g-name" href={href(`/datasets/${g().ctx.datasetId}`)}>{g().ctx.datasetName}</a></span>
      ) : (
        <span>{g().label}</span>
      )}{' '}
      <span class="faint num">{g().rows.length}</span>{' '}
      {!g().ranked ? <span class="faint">not ranked</span> : null}
    </>
  );

  const bestText = (m: () => Model) =>
    best.get().marks.has(m().id) ? (
      <span class="best" title={sameAsBest(m()) ? 'Best and last are the same epoch: the same weights' : undefined}>{best.get().marks.get(m().id)}</span>
    ) : null;

  const canExport = computed(() => !!models.data && shownCount.get() > 0);
  const searchEl = signal<HTMLInputElement | undefined>(undefined);
  const liveNote = signal('');
  let alive = true;
  let noteSeq = 0;
  onCleanup(() => {
    alive = false;
    noteSeq++;
  });
  function announce(message: string) {
    const seq = ++noteSeq;
    if (liveNote.peek() === message) {
      liveNote.set('');
      queueMicrotask(() => { if (alive && seq === noteSeq) liveNote.set(message); });
    } else liveNote.set(message);
  }
  const hasFiltered = signal(false);
  effect(() => {
    if ((dsFilter.get() !== 'all' || query.get().trim().length > 0) && !hasFiltered.peek()) hasFiltered.set(true);
  });
  const filterStatus = computed(() => {
    const all = models.data;
    if (!all?.length || !hasFiltered.get() || groupPending.get()) return '';
    const n = shownCount.get();
    const w = all.length === 1 ? 'model' : 'models';
    return n < all.length ? `Showing ${n} of ${all.length} ${w}.` : `Showing all ${all.length} ${w}.`;
  });

  function exportList(format: 'csv' | 'json') {
    const list = groups.peek();
    const total = list.reduce((a, g) => a + g.rows.length, 0);
    if (!total) return;
    const payload = modelsExport(list, best.peek().marks, sourceName);
    const ok = format === 'csv'
      ? exportTableCsv(payload.filenameBase, payload.headers, payload.rows)
      : exportTableJson(payload.filenameBase, payload.json);
    if (ok) announce(`Exported ${total} ${total === 1 ? 'model' : 'models'} as ${format.toUpperCase()}.`);
  }
  const exportItems: MenuItem[] = [
    { label: 'Export CSV', icon: Download, onclick: () => exportList('csv') },
    { label: 'Export JSON', icon: Download, onclick: () => exportList('json') },
  ];
  function clearFilters() {
    dsFilter.set('all');
    query.set('');
    announce('Cleared model filters.');
    queueMicrotask(() => {
      const input = alive ? searchEl.peek() : undefined;
      if (input?.isConnected && !input.disabled) input.focus();
    });
  }

  const factsEl = () => <span class="num">{facts.get()}</span>;

  return (
    <Page
      title="Models"
      sub={facts.get() ? factsEl : undefined}
      subPhone={facts.get() ? factsEl : undefined}
      actions={canExport.get() ? () => <Menu icon={Download} text={phone.current ? undefined : 'Export'} label="Export models" items={exportItems} /> : undefined}
    >
      <PhoneSections
        label="Models and benchmarks"
        items={[
          { label: 'Models', path: '/models', current: true },
          { label: 'Benchmarks', path: '/benchmarks', current: false },
        ]}
      />{' '}
      <div class="list-toolbar">
        <div class="lt-filter">
          {models.data?.length ? (
            phone.current ? (
              <div class="ds-pick">
                <label for="models-ds">Group</label>{' '}
                <Select id="models-ds" label={GROUP_LABEL} bind:value={dsFilter} options={pickOptions.get()} />
              </div>
            ) : (
              <div class="seg" data-scrolls>
                <Segmented label={GROUP_NAME} bind:value={dsFilter} options={segOptions.get()} />
              </div>
            )
          ) : models.data || models.error ? (
            phone.current ? (
              <div class="ds-pick">
                <label for="models-ds">Group</label>{' '}
                <Select id="models-ds" label={GROUP_LABEL} value="all" disabled options={[{ value: 'all', label: 'All' }]} />
              </div>
            ) : (
              <div class="seg">
                <Segmented label={GROUP_NAME} value="all" disabled options={[{ value: 'all', label: 'All' }]} />
              </div>
            )
          ) : phone.current ? (
            <div class="ds-pick" aria-hidden="true">
              <span class="ds-label">Group</span>{' '}
              <span class="ctl-sk"><Skeleton h="100%" r="var(--radius-md)" /></span>
            </div>
          ) : (
            <div class="seg ctl-sk" style:width="320px"><Skeleton h="100%" r="var(--radius-md)" /></div>
          )}
        </div>{' '}
        <div class="lt-search">
          <Input bind:el={searchEl} bind:value={query} icon={Search} placeholder="Filter by name, architecture or run" aria-label="Filter models" type="search" disabled={!hasData.get()} />
        </div>
      </div>{' '}
      <Panel pad="none">
        {phone.current && hasRows.get() ? (
          <div class="rows">
            {(!models.data || groupPending.get()) && !models.error ? (
              <For each={SK_GROUPS.map((n, gi) => ({ n, gi }))} key={(g) => g.gi}>
                {(g) => (
                  <section aria-hidden="true">
                    <h2 class="m-group"><Skeleton h="10px" w="96px" /></h2>{' '}
                    <ul>
                      <For each={range(g().n)} key={(i) => i}>
                        {() => (
                          <li>
                            <span class="row-sk">
                              <span class="m-main">
                                <span class="l-name"><Skeleton w="55%" h="14px" /></span>
                                <span class="l-meta"><Skeleton w="75%" h="10px" /></span>
                              </span>{' '}
                              <span class="m-side"><span class="l-name"><Skeleton w="40px" h="14px" /></span></span>
                            </span>
                          </li>
                        )}
                      </For>
                    </ul>
                  </section>
                )}
              </For>
            ) : null}
            <For each={groupPending.get() ? [] : groups.get()} key={(g) => g.key}>
              {(g, gi) => (
                <section aria-label={g().label}>
                  <h2 class="m-group">
                    <span class="g-head">{groupHead(g)}</span>{' '}
                    {gi() === 0 ? <span class="m-col">mAP50-95</span> : null}
                  </h2>{' '}
                  <ul>
                    <For each={g().rows} key={(m) => m.id}>
                      {(m) => (
                        <li>
                          <a href={href(`/models/${m().id}`)} title={m().about}>
                            <span class="m-main">
                              <span class="name truncate">{m().name}</span>{' '}
                              <span class="m-meta num">
                                <Meta line><Ident value={m().arch} /><span>{m().imgsz} px</span><span>{compact(m().params)}</span><span>{bytes(m().bytes, prefs.units)}</span></Meta>
                              </span>
                            </span>{' '}
                            <span class="m-side">
                              <span class="num map">{bestText(m)}<span class="sr-only">mAP50-95 </span>{score(m())}</span>
                            </span>
                          </a>
                        </li>
                      )}
                    </For>
                  </ul>
                </section>
              )}
            </For>
          </div>
        ) : (
          <div class="scroll" class:state={!hasRows.get()}>
            <table class="table models" aria-busy={!models.error && (!models.data || groupPending.get())} aria-label="Models by evaluation dataset" use:rowNav>
              {hasRows.get() ? (
                <thead>
                  <tr>
                    <For each={cols.get()} key={(c) => c.key}>
                      {(c) => (
                        <SortHeader
                          label={c().label}
                          class={hideCls(c())}
                          align={c().num ? 'right' : 'left'}
                          width={c().w}
                          dir={sortKey.get() === c().key ? sortDir.get() : null}
                          disabled={!models.data || groupPending.get()}
                          onsort={() => sortBy(c())}
                        />
                      )}
                    </For>
                  </tr>
                </thead>
              ) : null}
              {models.error && !models.data ? (
                <tbody>
                  <TableState cols={cols.get().length}>
                    <ErrorState error={models.error} retry={() => models.refresh()} title="Could not load models" />
                  </TableState>
                </tbody>
              ) : models.data?.length === 0 ? (
                <tbody>
                  <TableState cols={cols.get().length}>
                    <EmptyState
                      icon={Box}
                      title="No models yet"
                      description={`${noDatasets.get() ? 'Models come from training runs, and a run needs a dataset first.' : 'A training run saves its best weights here when it finishes.'} To import a .folo file, copy it into ${modelsDir.get()} on the server's machine.`}
                      actions={() => <FirstStepAction noDatasets={noDatasets.get()} primary />}
                    />
                  </TableState>
                </tbody>
              ) : models.data && !groupPending.get() && shownCount.get() === 0 ? (
                <tbody>
                  <TableState cols={cols.get().length}>
                    <EmptyState
                      icon={Search}
                      title="No models match"
                      description={emptySummary.get()}
                      actions={() => <Button size="sm" onclick={clearFilters}>Clear filters</Button>}
                    />
                  </TableState>
                </tbody>
              ) : !models.data || groupPending.get() ? (
                <For each={SK_GROUPS.map((n, gi) => ({ n, gi }))} key={(g) => g.gi}>
                  {(g) => (
                    <tbody aria-hidden="true">
                      <tr class="group"><th colspan={cols.get().length}><Skeleton h="10px" w="96px" /></th></tr>
                      <For each={range(g().n)} key={(i) => i}>
                        {() => (
                          <tr>
                            <For each={cols.get()} key={(c) => c.key}>
                              {(c) => <td class={hideCls(c())} class:r={!!c().num}><Skeleton h="12px" w={c().key === 'name' ? '112px' : '40px'} /></td>}
                            </For>
                          </tr>
                        )}
                      </For>
                    </tbody>
                  )}
                </For>
              ) : (
                <For each={groupPending.get() ? [] : groups.get()} key={(g) => g.key}>
                  {(g) => (
                    <tbody>
                      <tr class="group"><th colspan={cols.get().length} scope="colgroup">{groupHead(g)}</th></tr>
                      <For each={g().rows} key={(m) => m.id}>
                        {(m) => {
                          const sz = () => sizeParts(m().bytes, prefs.units);
                          return (
                            <tr class="link" data-row data-id={m().id} aria-label={m().name} onclick={() => router.go(`/models/${m().id}`)}>
                              <td class="name-cell">
                                <a class="name truncate" href={href(`/models/${m().id}`)} title={m().about ? `${m().name} · ${m().about}` : m().name} onclick={(e) => e.stopPropagation()}>
                                  {m().name}
                                </a>
                              </td>
                              <td class="spec"><Ident value={m().arch} /></td>
                              <td class="r spec hide-md" title={m().classes.slice(0, 12).join(', ') + (m().classes.length > 12 ? ', …' : '')}>{m().classes.length}</td>
                              <td class="r spec hide-md">{sz()[0]}{' '}<span class="size-unit">{sz()[1]}</span></td>
                              <td class="r score" class:strong={strongScore.get() === 'map50_95'}>{bestText(m)}{score(m())}</td>
                              <td class="r score" class:strong={strongScore.get() === 'map50'}>{metric(m().metrics?.map50)}</td>
                              <td class="hide-md">
                                {m().run_id ? (
                                  <a class="src" href={href(`/runs/${m().run_id}`)} title={sourceName(m())} onclick={(e) => e.stopPropagation()}>{sourceName(m())}</a>
                                ) : (
                                  <span class="faint">—</span>
                                )}
                              </td>
                              <td class="r spec" title={date(m().created)}>{ago(m().created)}</td>
                            </tr>
                          );
                        }}
                      </For>
                    </tbody>
                  )}
                </For>
              )}
            </table>
          </div>
        )}
      </Panel>{' '}
      {models.data && !groupPending.get() && shownCount.get() < models.data.length ? (
        <p class="list-foot num">{shownCount.get()} of {models.data.length} {models.data.length === 1 ? 'model' : 'models'}</p>
      ) : null}{' '}
      <p class="sr-only" role="status" aria-live="polite" data-filter-status>{filterStatus.get()}</p>{' '}
      <p class="sr-only" role="status" aria-live="polite" data-live-note>{liveNote.get()}</p>{' '}
      {models.data?.length ? (
        <details class="bench">
          <summary>
            <span class="chev" aria-hidden="true"></span>{' '}
            <span class="b-title">Engine benchmarks</span>{' '}
            <span class="b-sum">
              {versusYolo26n.length} reference measurements · {benchUnlike} under different conditions
              {benchHere.get() ? <>{' '}· {benchHere.get()} measured on this server</> : null}
            </span>
          </summary>{' '}
          <div class="b-body"><Versus table={throughput.data} /></div>
        </details>
      ) : null}
    </Page>
  );
}

css`
  .seg { max-width: 100%; overflow-x: auto; scrollbar-width: none; }
  .ds-pick { display: none; align-items: center; gap: var(--space-3); width: 100%; }
  .ds-pick label, .ds-label { flex-shrink: 0; color: var(--text-tertiary); }
  .ds-pick :global(.select), .ds-pick .ctl-sk { flex: 1; }
  .ctl-sk { display: block; max-width: 100%; height: var(--control-md); }
  @media (pointer: coarse) {
    .ctl-sk { height: 44px; }
  }
  .scroll { overflow-x: auto; }
  td.r :global(.sk) { margin-left: auto; }
  .group th {
    height: 32px;
    padding: 0 var(--space-4);
    background: var(--bg-raised);
    color: var(--text-secondary);
    font-size: var(--type-sm-size);
    font-weight: var(--weight-medium);
    text-align: left;
    border-bottom: 1px solid var(--line-subtle);
  }
  .group th .faint { margin-left: var(--space-2); font-weight: var(--weight-regular); }
  .g-name:hover { text-decoration: underline; text-underline-offset: 3px; text-decoration-color: var(--line-strong); }
  .name-cell { max-width: 0; min-width: 160px; }
  .name-cell .name { display: block; }
  .models tbody:not(:last-child) tr:last-child td { border-bottom: 1px solid var(--line-subtle); }
  .spec, .score, .src, td :global(.ident.src) { color: var(--text-secondary); }
  .score.strong { color: var(--text-primary); font-weight: var(--weight-medium); }
  .size-unit { font-size: var(--type-sm-size); color: var(--text-tertiary); }
  .best { margin-right: var(--space-2); font-size: var(--type-sm-size); font-weight: var(--weight-regular); color: var(--text-tertiary); }
  a.src { display: inline-block; max-width: 100%; white-space: normal; overflow-wrap: break-word; }
  .bench { min-width: 0; }
  .bench summary {
    display: flex;
    align-items: center;
    gap: var(--space-2);
    min-height: 40px;
    padding: var(--space-2) var(--space-4);
    border: 1px solid var(--line-panel);
    border-radius: var(--radius-lg);
    background: var(--bg-panel);
    cursor: pointer;
    list-style: none;
    transition: border-color var(--dur-fast) var(--ease-standard);
  }
  .bench summary:hover { border-color: var(--line-strong); }
  .bench summary::-webkit-details-marker { display: none; }
  .bench summary:focus-visible { border-radius: var(--radius-lg); }
  .chev {
    flex-shrink: 0;
    width: 6px;
    height: 6px;
    margin: 0 var(--space-1) 0 2px;
    border-right: 1.5px solid var(--text-tertiary);
    border-bottom: 1.5px solid var(--text-tertiary);
    transform: rotate(-45deg);
    transition: transform var(--dur-fast) var(--ease-standard);
  }
  .bench[open] .chev { transform: rotate(45deg); }
  .b-title { font-size: var(--type-md-size); line-height: var(--type-md-line); font-weight: var(--weight-medium); white-space: nowrap; }
  .b-sum { min-width: 0; font-size: var(--type-sm-size); color: var(--text-tertiary); }
  .bench[open] summary { border-bottom-left-radius: 0; border-bottom-right-radius: 0; }
  .b-body :global(td:first-child) { white-space: normal; }
  .b-body > :global(.panel) { border-top: 0; border-top-left-radius: 0; border-top-right-radius: 0; }
  @media (pointer: coarse) {
    .bench summary { min-height: 44px; }
  }
  .map { font-weight: var(--weight-medium); }
  .rows { display: none; }
  @media (max-width: 767px) {
    .scroll:not(.state), .seg { display: none; }
    .b-sum { flex-basis: 100%; padding-left: 20px; }
    .bench summary { flex-wrap: wrap; row-gap: 0; }
    .rows { display: block; }
    .ds-pick { display: flex; }
    .m-group {
      display: flex;
      align-items: center;
      gap: var(--space-2);
      height: 32px;
      padding: 0 var(--space-4);
      background: var(--bg-raised);
      border-bottom: 1px solid var(--line-subtle);
      font-size: var(--type-sm-size);
      font-weight: var(--weight-medium);
      color: var(--text-secondary);
    }
    section + section .m-group { border-top: 1px solid var(--line-subtle); }
    section:first-child .m-group { border-radius: var(--radius-lg) var(--radius-lg) 0 0; }
    .m-group .faint { font-weight: var(--weight-regular); }
    .g-head { min-width: 0; }
    .g-head .faint { margin-left: var(--space-2); }
    li + li { border-top: 1px solid var(--line-subtle); }
    li a, .row-sk { display: flex; align-items: center; gap: var(--space-3); min-height: 56px; padding: var(--space-2) var(--space-4); }
    li a:active { background: var(--bg-hover); }
    .m-main { flex: 1; min-width: 0; display: grid; }
    .l-name, .l-meta { display: flex; align-items: center; height: 20px; }
    .l-meta { height: 16px; }
    .m-side .l-name { justify-content: flex-end; }
    .m-meta { font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-tertiary); }
    .m-side, .m-side .map { display: grid; justify-items: end; }
    .m-side { flex-shrink: 0; }
    .m-side .best { margin-right: 0; line-height: var(--type-sm-line); }
    .m-col { margin-left: auto; font-weight: var(--weight-regular); color: var(--text-tertiary); }
  }
`;
