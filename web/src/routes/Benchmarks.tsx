// Benchmarks list (`#/benchmarks`): searchable, filterable, sortable table and phone list with CSV/JSON export.
import ChevronDown from '$icons/chevron-down';
import ChevronUp from '$icons/chevron-up';
import Download from '$icons/download';
import Plus from '$icons/plus';
import Search from '$icons/search';
import Target from '$icons/target';
import { computed, css, effect, For, MediaQuery, onCleanup, signal, untrack } from 'fw';
import { hub } from '$lib/api/index';
import { Resource } from '$lib/api/resource';
import type { Bench } from '$lib/api/types';
import { BENCH_FEATURE, isGeneratedBenchSource } from '$lib/bench/rules';
import { media } from '$lib/design/tokens';
import { ago, date, num } from '$lib/format';
import { href, router } from '$lib/router';
import Page from '$lib/shell/Page';
import PhoneSections from '$lib/shell/PhoneSections';
import { ownCreateAction, setCrumbs } from '$lib/shell/crumbs';
import { exportTableCsv, exportTableJson } from '$lib/tableExport';
import Button from '$lib/ui/Button';
import EmptyState from '$lib/ui/EmptyState';
import ErrorState from '$lib/ui/ErrorState';
import Gate from '$lib/ui/Gate';
import Input from '$lib/ui/Input';
import Menu, { type MenuItem } from '$lib/ui/Menu';
import Meta from '$lib/ui/Meta';
import NoValue from '$lib/ui/NoValue';
import { isDisconnected, OFFLINE_REASON } from '$lib/ui/offline';
import Panel from '$lib/ui/Panel';
import { rowNav } from '$lib/ui/rowNav';
import Segmented from '$lib/ui/Segmented';
import Select from '$lib/ui/Select';
import Skeleton from '$lib/ui/Skeleton';
import SortHeader from '$lib/ui/SortHeader';
import StatusBadge from '$lib/ui/StatusBadge';
import TableState from '$lib/ui/TableState';
import { tooltip } from '$lib/ui/tooltip';
import { useAnnounce } from './bench/dialogForm';
import { benchmarksExport } from './bench/export';
import { emptyFilterSummary, leftForBench, readState, returnQuery, writeState, type BenchFilter as Filter, type BenchSortKey as Key } from './bench/listState';
import NewBenchDialog from './bench/NewBenchDialog';
import { cannotBench } from './bench/support';
import Unsupported from './bench/Unsupported';
import { entriesText, entryStatus, imagesText, scoreText, sourceKind } from './bench/words';
import { tickingNow } from './runs/when';

interface Col {
  key: Key;
  label: string;
  num?: boolean;
  get: (b: Bench) => number | string | null;
  hide?: 'md' | 'lg';
  w?: string;
}

const finite = (v: number | null | undefined): number | null => (typeof v === 'number' && Number.isFinite(v) ? v : null);
const cols: Col[] = [
  { key: 'name', label: 'Benchmark', get: (b) => b.name.toLowerCase() },
  { key: 'source', label: 'Images from', get: (b) => b.source_name.toLowerCase(), hide: 'md', w: '176px' },
  { key: 'images', label: 'Images', num: true, get: (b) => b.images, w: '72px' },
  { key: 'classes', label: 'Classes', num: true, get: (b) => b.classes.length, hide: 'lg', w: '72px' },
  { key: 'conditions', label: 'Conditions', num: true, get: (b) => b.plan.conditions.length, hide: 'lg', w: '88px' },
  { key: 'entries', label: 'Entries', num: true, get: (b) => b.entries, w: '72px' },
  { key: 'leader', label: 'Leader', get: (b) => finite(b.best?.score), w: '192px' },
  { key: 'created', label: 'Created', num: true, get: (b) => finite(Date.parse(b.created)), hide: 'md', w: '88px' },
];
const SORT_OPTIONS = cols.map((c) => ({ value: c.key, label: c.label }));
const hideCls = (c: Col) => (c.hide ? `hide-${c.hide}` : '');

const keep = (b: Bench, f: Filter) =>
  f === 'all' || (f === 'active' ? b.active : f === 'generated' ? isGeneratedBenchSource(b.source) : f === 'dataset' ? b.source.kind === 'dataset' && !isGeneratedBenchSource(b.source) : b.source.kind === f);

export default function Benchmarks() {
  const clock = tickingNow();
  setCrumbs({ label: 'Benchmarks' });
  ownCreateAction();

  const system = new Resource((s) => hub.api.system(s));
  const noBench = computed(() => hub.lacks(BENCH_FEATURE) || cannotBench(system.data));
  const benches = new Resource((s) => (noBench.get() ? Promise.resolve<Bench[]>([]) : hub.api.benches(s)), { poll: 10_000 });
  const unsupported = computed(() => noBench.get() || cannotBench(system.data, benches.error));

  const creating = signal(false);
  effect(() => {
    if (router.route.name !== 'benchmarks' || router.route.query.get('new') !== '1' || (hub.mode === 'connecting' && hub.connectError === null)) return;
    untrack(() => {
      if (!unsupported.peek() && hub.mode !== 'connecting') creating.set(true);
      const q = new URLSearchParams(router.route.query);
      q.delete('new');
      router.go(`/benchmarks${q.toString() ? `?${q.toString()}` : ''}`, { replace: true });
    });
  });
  effect(() => {
    if ((unsupported.get() || hub.mode === 'connecting') && creating.peek()) creating.set(false);
  });

  const back = untrack(() => returnQuery(router.entry, router.route.query));
  if (back !== null) router.go(`/benchmarks?${back}`, { replace: true });
  const startQuery = back !== null ? new URLSearchParams(back) : untrack(() => router.route.query);
  const start = readState(startQuery);
  const sortKey = signal<Key>(start.sort);
  const sortDir = signal<'asc' | 'desc'>(start.dir);
  const query = signal(start.q);
  const filter = signal<Filter>(start.filter);

  const defaultDir = (c: Col) => (c.num || c.key === 'leader' ? 'desc' : 'asc');
  function sortBy(c: Col) {
    if (sortKey.peek() === c.key) sortDir.set((d) => (d === 'asc' ? 'desc' : 'asc'));
    else { sortKey.set(c.key); sortDir.set(defaultDir(c)); }
  }
  function pickSortKey(key: Key) {
    const c = cols.find((x) => x.key === key);
    if (c && sortKey.peek() !== key) { sortKey.set(key); sortDir.set(defaultDir(c)); }
  }

  const norm = (q: URLSearchParams) => writeState(readState(q));
  let written = norm(startQuery);
  onCleanup(() => router.location.name === 'benchmark' && leftForBench(router.entry, written));
  effect(() => {
    const next = writeState({ filter: filter.get(), sort: sortKey.get(), dir: sortDir.get(), q: query.get() });
    if (next === written || untrack(() => router.route.name) !== 'benchmarks' || untrack(() => router.location.name) !== 'benchmarks') return;
    written = next;
    const full = writeState({ filter: filter.peek(), sort: sortKey.peek(), dir: sortDir.peek(), q: query.peek() }, untrack(() => router.route.query));
    router.go(`/benchmarks${full ? `?${full}` : ''}`, { replace: true });
  });
  effect(() => {
    if (router.route.name !== 'benchmarks' || router.location.name !== 'benchmarks') return;
    const urlState = norm(router.location.query);
    if (urlState === written && urlState === writeState({ filter: filter.peek(), sort: sortKey.peek(), dir: sortDir.peek(), q: query.peek() })) return;
    const st = readState(router.location.query);
    written = urlState;
    filter.set(st.filter);
    sortKey.set(st.sort);
    sortDir.set(st.dir);
    query.set(st.q);
  });

  const emptySummary = computed(() => emptyFilterSummary({ filter: filter.get(), q: query.get() }));
  const counts = computed(
    () => {
      const c = { all: 0, dataset: 0, label_job: 0, generated: 0, active: 0 };
      for (const b of benches.data ?? []) {
        c.all++;
        if (isGeneratedBenchSource(b.source)) c.generated++;
        else if (b.source.kind === 'dataset') c.dataset++;
        else if (b.source.kind === 'label_job') c.label_job++;
        if (b.active) c.active++;
      }
      return c;
    },
    { equals: (a, b) => a.all === b.all && a.dataset === b.dataset && a.label_job === b.label_job && a.generated === b.generated && a.active === b.active },
  );
  const count = (f: Filter) => counts.get()[f];
  const filtered = computed(() => {
    const q = query.get().trim().toLowerCase();
    const f = filter.get();
    return (benches.data ?? []).filter((b) => keep(b, f) && (!q || `${b.name} ${b.source_name} ${b.classes.join(' ')} ${b.best?.name ?? ''}`.toLowerCase().includes(q)));
  });
  const shown = computed(() => {
    const col = cols.find((c) => c.key === sortKey.get()) ?? cols[0]!;
    const sign = sortDir.get() === 'asc' ? 1 : -1;
    return filtered.get()
      .map((b) => ({ b, k: col.get(b) }))
      .sort((a, b) => {
        if (a.k === null || b.k === null) return a.k === b.k ? a.b.name.localeCompare(b.b.name) : a.k === null ? 1 : -1;
        const d = typeof a.k === 'number' && typeof b.k === 'number' ? a.k - b.k : String(a.k).localeCompare(String(b.k));
        return d * sign || a.b.name.localeCompare(b.b.name);
      })
      .map((x) => x.b);
  });

  const facts = computed<string[] | null>(() => {
    const all = benches.data;
    if (!all?.length) return null;
    const active = count('active');
    return [`${num(all.length)} ${all.length === 1 ? 'benchmark' : 'benchmarks'}`, imagesText(all.reduce((a, b) => a + b.images, 0)), entriesText(all.reduce((a, b) => a + b.entries, 0)), active ? `${active} running` : ''].filter(Boolean);
  });

  const offline = computed(() => !benches.data && isDisconnected(benches.error));
  const hasData = computed(() => (benches.data ? benches.data.length > 0 : !benches.error));
  const hasRows = computed(() => (benches.data ? shown.get().length > 0 : !benches.error));
  const canExport = computed(() => !unsupported.get() && !!benches.data && shown.get().length > 0);
  const phone = new MediaQuery(media.phone, false);
  const searchEl = signal<HTMLInputElement | undefined>(undefined);
  const { liveNote, announce, isAlive } = useAnnounce();

  const hasFiltered = signal(false);
  effect(() => {
    if ((filter.get() !== 'all' || query.get().trim().length > 0) && !hasFiltered.peek()) hasFiltered.set(true);
  });
  const filterStatus = computed(() => {
    const all = benches.data;
    if (!all || !hasFiltered.get()) return '';
    const unit = all.length === 1 ? 'benchmark' : 'benchmarks';
    return shown.get().length < all.length ? `Showing ${shown.get().length} of ${all.length} ${unit}.` : `Showing all ${all.length} ${unit}.`;
  });

  function exportList(format: 'csv' | 'json') {
    const list = shown.peek();
    if (!list.length) return;
    const payload = benchmarksExport(list);
    const ok = format === 'csv' ? exportTableCsv(payload.filenameBase, payload.headers, payload.rows) : exportTableJson(payload.filenameBase, payload.json);
    if (ok) announce(`Exported ${list.length} ${list.length === 1 ? 'benchmark' : 'benchmarks'} as ${format.toUpperCase()}.`);
  }
  const exportItems: MenuItem[] = [
    { label: 'Export CSV', icon: Download, onclick: () => exportList('csv') },
    { label: 'Export JSON', icon: Download, onclick: () => exportList('json') },
  ];
  function clearFilters() {
    query.set('');
    filter.set('all');
    announce('Cleared benchmark filters.');
    queueMicrotask(() => {
      const input = isAlive() ? searchEl.peek() : undefined;
      if (input?.isConnected && !input.disabled) input.focus();
    });
  }

  return (
    <>
      <Page
        title="Benchmarks"
        sub={facts.get() ? () => <span class="num">{facts.get()!.join(' · ')}</span> : undefined}
        subPhone={facts.get() ? () => <span class="num">{facts.get()!.slice(0, 2).join(' · ')}</span> : undefined}
        actions={() => (
          <>
            {canExport.get() ? <Menu icon={Download} text={phone.current ? undefined : 'Export'} label="Export benchmarks" items={exportItems} /> : null}
            {!unsupported.get() ? (
              <Gate reason={offline.get() ? OFFLINE_REASON : hub.mode === 'connecting' ? 'Connecting to server' : null}>
                {(why) => (
                  <Button variant="primary" icon={Plus} disabled={!!why()} aria-describedby={why()} onclick={() => creating.set(true)}>
                    {phone.current ? 'New' : 'New benchmark'}
                  </Button>
                )}
              </Gate>
            ) : null}
          </>
        )}
      >
        <PhoneSections label="Models and benchmarks" items={[{ label: 'Models', path: '/models', current: false }, { label: 'Benchmarks', path: '/benchmarks', current: true }]} />{' '}
        {unsupported.get() ? (
          <Unsupported />
        ) : (
          <>
            <div class="list-toolbar">
              <div class="lt-filter">
                <Segmented
                  label="Filter benchmarks by where their images came from, or by what runs now"
                  bind:value={filter}
                  disabled={!hasData.get()}
                  options={[
                    { value: 'all', label: 'All', meta: benches.data?.length ? String(count('all')) : undefined },
                    { value: 'dataset', label: 'Datasets', meta: benches.data?.length ? String(count('dataset')) : undefined },
                    { value: 'label_job', label: 'Labeling jobs', meta: benches.data?.length ? String(count('label_job')) : undefined },
                    ...(count('generated') > 0 || filter.get() === 'generated' ? [{ value: 'generated' as const, label: 'Generated', meta: benches.data?.length ? String(count('generated')) : undefined }] : []),
                    { value: 'active', label: 'Running', meta: benches.data?.length ? String(count('active')) : undefined },
                  ]}
                />
              </div>{' '}
              {phone.current ? (
                <div class="lt-sort">
                  <label for="benches-sort">Sort</label>
                  <Select id="benches-sort" label="Sort benchmarks" value={sortKey.get()} onchange={pickSortKey} disabled={!hasData.get()} options={SORT_OPTIONS} />
                  <Button
                    variant="secondary"
                    icon={sortDir.get() === 'asc' ? ChevronUp : ChevronDown}
                    aria-label={sortDir.get() === 'asc' ? 'Sort ascending; click for descending' : 'Sort descending; click for ascending'}
                    disabled={!hasData.get()}
                    onclick={() => sortDir.set((d) => (d === 'asc' ? 'desc' : 'asc'))}
                  />
                </div>
              ) : null}{' '}
              <div class="lt-search">
                <Input bind:el={searchEl} bind:value={query} icon={Search} placeholder="Filter by name, source or class" aria-label="Filter benchmarks" type="search" disabled={!hasData.get()} />
              </div>
            </div>{' '}
            <Panel pad="none">
              {phone.current && hasRows.get() ? (
                shown.get().length ? (
                  <ul class="rows" aria-label="Benchmarks">
                    <For each={shown.get()} key={(b) => b.id}>
                      {(b) => (
                        <li>
                          <a href={href(`/benchmarks/${b().id}`)}>
                            <span class="m-main">
                              <span class="nm-row">
                                <span class="name truncate">{b().name}</span>
                                {b().active ? <StatusBadge plain dotOnly state={entryStatus({ status: 'running' })} /> : null}
                              </span>{' '}
                              <span class="m-meta num">
                                <Meta><span>{b().source_name}</span><span>{imagesText(b().images)}</span><span>{entriesText(b().entries)}</span></Meta>
                              </span>
                            </span>{' '}
                            <span class="m-side">
                              {b().best ? (
                                <>
                                  <span class="num m-score">
                                    <span class="sr-only">Leader's score</span>
                                    {b().best!.partial ? <span class="partial">partial</span> : null}
                                    {scoreText(b().best!.score)}
                                  </span>
                                  <span class="m-who truncate">{b().best!.name}</span>
                                </>
                              ) : <NoValue label="no entries yet" />}
                            </span>
                          </a>
                        </li>
                      )}
                    </For>
                  </ul>
                ) : (
                  <ul class="rows" aria-hidden="true">
                    <For each={[0, 1, 2]} key={(i) => i}>
                      {() => (
                        <li><span class="row-sk"><span class="m-main"><Skeleton w="55%" h="14px" /><Skeleton w="70%" h="10px" /></span><Skeleton w="40px" h="14px" /></span></li>
                      )}
                    </For>
                  </ul>
                )
              ) : (
                <div class="scroll" class:state={!hasRows.get()}>
                  <table class="table benches" aria-busy={!benches.data && !benches.error} aria-label="Benchmarks" use:rowNav>
                    {hasRows.get() ? (
                      <thead>
                        <tr>
                          <For each={cols} key={(c) => c.key}>
                            {(c) => (
                              <SortHeader label={c().label} class={hideCls(c())} align={c().num ? 'right' : 'left'} width={c().w} dir={sortKey.get() === c().key ? sortDir.get() : null} disabled={!benches.data} onsort={() => sortBy(c())} />
                            )}
                          </For>
                        </tr>
                      </thead>
                    ) : null}
                    <tbody>
                      {benches.error && !benches.data ? (
                        <TableState cols={cols.length}><ErrorState error={benches.error} title="Could not load benchmarks" retry={() => benches.refresh()} /></TableState>
                      ) : benches.data?.length === 0 ? (
                        <TableState cols={cols.length}>
                          <EmptyState
                            icon={Target}
                            title="No benchmarks yet"
                            description="A benchmark freezes a set of your labeled images and grades any model on them: unchanged, and under haze, low light, blur or whatever your camera meets. Make one to see how a model holds up before you rely on it."
                            actions={() => <Button icon={Plus} onclick={() => creating.set(true)}>New benchmark</Button>}
                          />
                        </TableState>
                      ) : benches.data && shown.get().length === 0 ? (
                        <TableState cols={cols.length}>
                          <EmptyState icon={Search} title="No benchmarks match" description={emptySummary.get()} actions={() => <Button size="sm" onclick={clearFilters}>Clear filters</Button>} />
                        </TableState>
                      ) : !benches.data ? (
                        <For each={[0, 1, 2]} key={(i) => i}>
                          {() => (
                            <tr aria-hidden="true">
                              <For each={cols} key={(c) => c.key}>
                                {(c) => <td class={hideCls(c())} class:r={!!c().num}><Skeleton h="12px" w={c().key === 'name' ? '140px' : c().key === 'leader' || c().key === 'source' ? '120px' : '32px'} /></td>}
                              </For>
                            </tr>
                          )}
                        </For>
                      ) : (
                        <For each={shown.get()} key={(b) => b.id}>
                          {(b) => (
                            <tr class="link" data-row data-id={b().id} aria-label={b().name} onclick={() => router.go(`/benchmarks/${b().id}`)}>
                              <td class="name-cell">
                                <span class="nm-row">
                                  <a class="name truncate" href={href(`/benchmarks/${b().id}`)} onclick={(e) => e.stopPropagation()} title={b().name}>{b().name}</a>{' '}
                                  {b().active ? <span class="run" use:tooltip={'An entry or a loop is running'}><StatusBadge plain dotOnly state={entryStatus({ status: 'running' })} /></span> : null}
                                </span>
                              </td>
                              <td class="hide-md src">
                                <span class="src-row" title={`${b().source_name} · ${sourceKind(b().source)}`}>
                                  <span class="src-name truncate">{b().source_name}</span>
                                  {!isGeneratedBenchSource(b().source) ? <><span class="src-sep" aria-hidden="true">·</span><span class="src-kind">{sourceKind(b().source)}</span></> : null}
                                </span>
                              </td>
                              <td class="r num muted">{num(b().images)}</td>
                              <td class="r num muted hide-lg">{b().classes.length}</td>
                              <td class="r num muted hide-lg">{b().plan.conditions.length}</td>
                              <td class="r num muted">{num(b().entries)}</td>
                              <td class="leader">
                                {b().best ? (
                                  <span class="lead-row">
                                    <span class="l-score num">
                                      {b().best!.partial ? <span class="partial" use:tooltip={'The leader’s score is partial: it compares only loosely with complete entries'}>partial</span> : null}
                                      {scoreText(b().best!.score)}
                                    </span>
                                    <span class="l-name truncate" title={b().best!.name}>{b().best!.name}</span>
                                  </span>
                                ) : <NoValue label={b().entries ? 'no finished entry yet' : 'no entries yet'} />}
                              </td>
                              <td class="r faint hide-md" title={date(b().created)}>{ago(b().created, clock.get())}</td>
                            </tr>
                          )}
                        </For>
                      )}
                    </tbody>
                  </table>
                </div>
              )}
            </Panel>{' '}
            {benches.data && shown.get().length < benches.data.length ? (
              <p class="list-foot num">{shown.get().length} of {benches.data.length} {benches.data.length === 1 ? 'benchmark' : 'benchmarks'}</p>
            ) : null}
            <p class="sr-only" role="status" aria-live="polite" data-filter-status>{filterStatus.get()}</p>
            <p class="sr-only" role="status" aria-live="polite" data-live-note>{liveNote.get()}</p>
          </>
        )}
      </Page>{' '}
      <NewBenchDialog bind:open={creating} />
    </>
  );
}

css`
  .scroll { overflow-x: auto; }
  .name-cell { max-width: 0; min-width: 160px; }
  .name { display: block; }
  .src { max-width: 0; color: var(--text-secondary); }
  .src-row { display: flex; align-items: baseline; gap: var(--space-1); min-width: 0; }
  .src-name { min-width: 0; }
  .src-sep, .src-kind { flex-shrink: 0; font-size: var(--type-sm-size); color: var(--text-tertiary); }
  .lt-sort { display: flex; align-items: center; gap: var(--space-2); flex-basis: 100%; }
  .lt-sort label { flex-shrink: 0; font-size: var(--type-sm-size); color: var(--text-tertiary); }
  .lt-sort :global(.select) { flex: 1; width: auto; }
  .leader { max-width: 0; }
  .lead-row { display: flex; align-items: baseline; gap: var(--space-3); }
  .l-name { flex: 1; min-width: 0; color: var(--text-secondary); }
  .l-score { flex-shrink: 0; color: var(--text-primary); font-weight: var(--weight-medium); }
  .partial { margin-right: var(--space-2); font-size: var(--type-sm-size); font-weight: var(--weight-regular); color: var(--text-tertiary); }
  .nm-row { display: flex; align-items: center; gap: var(--space-2); min-width: 0; }
  .run { flex-shrink: 0; display: inline-flex; }
  .rows { display: none; }
  @media (max-width: 767px) {
    .scroll:not(.state) { display: none; }
    .rows { display: block; }
    .rows li + li { border-top: 1px solid var(--line-subtle); }
    .rows .name { font-weight: var(--weight-medium); }
    .rows li > a, .row-sk { display: flex; align-items: center; gap: var(--space-3); min-height: 56px; padding: var(--space-2) var(--space-4); }
    .rows li > a:active { background: var(--bg-hover); }
    .m-main { flex: 1; min-width: 0; display: grid; }
    .row-sk .m-main { gap: var(--space-2); }
    .m-meta { font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); }
    .m-side { flex-shrink: 0; display: grid; justify-items: end; max-width: 40%; }
    .m-score { font-weight: var(--weight-medium); }
    .m-who { max-width: 100%; font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-tertiary); }
  }
`;
