// The Datasets list (`#/datasets`): registered datasets with class balance, URL-synced filters/sort, and adding one.
import FolderOpen from '$icons/folder-open';
import Images from '$icons/images';
import Plus from '$icons/plus';
import Search from '$icons/search';
import Sparkles from '$icons/sparkles';
import Tags from '$icons/tags';
import { computed, css, effect, For, MediaQuery, onCleanup, signal, untrack } from 'fw';
import { hub } from '$lib/api/index';
import { Resource } from '$lib/api/resource';
import type { Dataset } from '$lib/api/types';
import { media } from '$lib/design/tokens';
import ClassStrip from '$lib/detect/ClassStrip';
import { ago, count } from '$lib/format';
import { LABEL_FEATURE } from '$lib/label';
import { href, router } from '$lib/router';
import Page from '$lib/shell/Page';
import { ownCreateAction, setCrumbs } from '$lib/shell/crumbs';
import Badge from '$lib/ui/Badge';
import Button from '$lib/ui/Button';
import EmptyState from '$lib/ui/EmptyState';
import ErrorState from '$lib/ui/ErrorState';
import Gate from '$lib/ui/Gate';
import Input from '$lib/ui/Input';
import Meta from '$lib/ui/Meta';
import Panel from '$lib/ui/Panel';
import Segmented from '$lib/ui/Segmented';
import Select from '$lib/ui/Select';
import Skeleton from '$lib/ui/Skeleton';
import { isDisconnected, OFFLINE_REASON } from '$lib/ui/offline';
import { imageCount } from './dataset/health';
import AddDatasetDialog from './datasets/AddDatasetDialog';
import DatasetCard, { cardFacts, DatasetCardSkeleton } from './datasets/DatasetCard';
import { datasetChanges, generationEnded, landed, pendingGeneration } from './datasets/changes';
import { datasetProblem, missingError, PROBLEM_LABEL, readDataset, type ListedDataset } from './datasets/problem';

export type Format = 'all' | 'yolo' | 'coco';
export type SortKey = 'name' | 'images' | 'boxes' | 'classes';
export interface DatasetListState { format: Format; sort: SortKey; q: string; view?: 'grid' | 'list'; }

const FORMATS: readonly Format[] = ['all', 'yolo', 'coco'];
const SORTS: readonly SortKey[] = ['name', 'images', 'boxes', 'classes'];
const FORMAT_LABELS: Record<Format, string> = { all: 'All', yolo: 'YOLO', coco: 'COCO' };
export const DEFAULT_STATE: DatasetListState = { format: 'all', sort: 'name', q: '' };

/** Reads view state from URL query params; unknown values fall back to defaults. */
export function readState(query: URLSearchParams): DatasetListState {
  const f = query.get('format'), s = query.get('sort');
  return {
    ...(query.get('view') === 'list' ? { view: 'list' as const } : {}),
    format: f && FORMATS.includes(f as Format) ? (f as Format) : 'all',
    sort: s && SORTS.includes(s as SortKey) ? (s as SortKey) : 'name',
    q: (query.get('q') ?? '').replace(/[\r\n]+/g, ''),
  };
}

/** Serializes list view state to a query string with defaults omitted, preserving unrelated params. */
export function writeState(s: DatasetListState, preserve?: URLSearchParams): string {
  const q = new URLSearchParams();
  if (preserve) for (const [k, v] of preserve.entries()) if (k !== 'format' && k !== 'sort' && k !== 'q' && k !== 'view') q.append(k, v);
  if (s.format !== 'all') q.set('format', s.format);
  if (s.sort !== 'name') q.set('sort', s.sort);
  if (s.q) q.set('q', s.q);
  if (s.view === 'list') q.set('view', s.view);
  return q.toString();
}

/** Describes active filters when zero datasets match. */
export function emptyFilterSummary(s: Pick<DatasetListState, 'format' | 'q'>): string {
  const term = s.q.trim(), fmt = s.format === 'all' ? null : FORMAT_LABELS[s.format];
  if (fmt && term) return `No ${fmt} datasets match "${term}".`;
  if (fmt) return `No ${fmt} datasets found.`;
  if (term) return `No datasets match "${term}".`;
  return 'Try another format or search term.';
}

let leftFor: { entry: number; query: string } | null = null;
/** Remembers list query when navigating into a dataset page so Escape restores it. */
export const leftForDataset = (entry: number, query: string): void => { leftFor = query ? { entry, query } : null; };
/** Restores remembered query once when returning to bare `/datasets` right after a dataset page. */
export function returnQuery(entry: number, query: URLSearchParams): string | null {
  const l = leftFor;
  leftFor = null;
  return l && l.query && !query.toString() && entry === l.entry + 1 ? l.query : null;
}

const SORT_OPTIONS: { value: SortKey; label: string }[] = [
  { value: 'name', label: 'Name' }, { value: 'images', label: 'Most images' },
  { value: 'boxes', label: 'Most boxes' }, { value: 'classes', label: 'Most classes' },
];
const SKELETON_ROWS = [0, 1, 2];
const GENERATION_POLL_MS = 3000;
const cmpName = (a: ListedDataset, b: ListedDataset) =>
  a.name.localeCompare(b.name, undefined, { sensitivity: 'base' }) || a.id.localeCompare(b.id);
const sameBase = (a: Dataset, b: Dataset) =>
  a.name === b.name && a.path === b.path && a.format === b.format &&
  a.splits.train === b.splits.train && a.splits.val === b.splits.val && a.splits.test === b.splits.test &&
  a.classes.length === b.classes.length && a.classes.every((c, i) => c === b.classes[i]);

export default function Datasets() {
  setCrumbs({ label: 'Datasets' });
  ownCreateAction();

  const listed = new Resource((s) => hub.api.datasets(s));
  const details = signal<ReadonlyMap<string, ListedDataset>>(new Map());
  const detailTrigger = signal(0);
  let wantFresh = false, wantRecover = false, detailSeq = 0;
  let detailCtrl: AbortController | null = null;
  onCleanup(() => { detailSeq++; detailCtrl?.abort(); detailCtrl = null; });

  const reread = () => { wantFresh = true; void listed.refresh(); };
  const patchDetail = (id: string, entry: ListedDataset) =>
    details.set((cur) => { const next = new Map(cur); next.set(id, entry); return next; });

  let lastBack = untrack(() => hub.back);
  effect(() => {
    const now = hub.back;
    if (now === lastBack) return;
    lastBack = now;
    if (hub.mode !== 'connecting') wantRecover = true;
  });

  effect(() => {
    const list = listed.data;
    void detailTrigger.get();
    if (!list) {
      detailSeq++; detailCtrl?.abort(); detailCtrl = null; wantFresh = false; wantRecover = false;
      return void details.set(new Map());
    }
    if (untrack(() => listed.error || listed.stale || (listed.refreshing && (wantFresh || wantRecover)))) return;
    const api = untrack(() => hub.api), fresh = wantFresh, recover = wantRecover;
    wantFresh = false; wantRecover = false;
    const seq = ++detailSeq;
    detailCtrl?.abort();
    const ctl = (detailCtrl = new AbortController());
    const prev = untrack(() => details.get());
    const seed = new Map<string, ListedDataset>();
    const toFetch: Dataset[] = [];
    for (const d of list) {
      const existing = prev.get(d.id);
      if (!fresh && !recover && existing && !existing.pending && (existing.stats || existing.problem) && sameBase(existing, d)) {
        seed.set(d.id, existing);
        continue;
      }
      const known = fresh ? undefined : missingError(api, d.id);
      if (known !== undefined) {
        const prob = datasetProblem(known);
        seed.set(d.id, existing && !existing.pending && existing.problem === prob && sameBase(existing, d) ? existing : { ...d, problem: prob });
        continue;
      }
      seed.set(d.id, existing && !existing.pending ? (sameBase(existing, d) ? existing : { ...d, stats: existing.stats, problem: existing.problem }) : { ...d, pending: true });
      toFetch.push(d);
    }
    details.set(seed);
    for (const d of toFetch) {
      void readDataset(api, d.id, () => api.dataset(d.id, ctl.signal), fresh).then(
        (full) => !ctl.signal.aborted && seq === detailSeq && patchDetail(d.id, full),
        (e: unknown) => !ctl.signal.aborted && seq === detailSeq && patchDetail(d.id, { ...d, problem: datasetProblem(e) }),
      );
    }
  });

  let wasRefreshing = false;
  effect(() => {
    const refreshing = listed.refreshing;
    if (wasRefreshing && !refreshing && !!listed.data && !listed.error && !listed.stale && (wantFresh || wantRecover)) {
      untrack(() => detailTrigger.set((n) => n + 1));
    }
    wasRefreshing = refreshing;
  });

  const datasetsData = computed<ListedDataset[] | undefined>(() => {
    const list = listed.data;
    if (!list) return undefined;
    const map = details.get();
    return list.map((d) => map.get(d.id) ?? { ...d, pending: true });
  });

  const seen = datasetChanges.peek();
  effect(() => { if (datasetChanges.get() !== seen) untrack(reread); });

  const waiting = signal<{ what: string; since: number } | null>(null);
  effect(() => {
    const list = listed.data, server = untrack(() => hub.server), g = untrack(() => pendingGeneration(server));
    if (!g || !list || landed(g, list)) {
      waiting.set(null);
      if (g && list) generationEnded(g);
      return;
    }
    waiting.set({ what: g.what ?? `Generating ${g.name}`, since: g.since });
    let live = true, t: ReturnType<typeof setTimeout>;
    const later = () => live && (t = setTimeout(tick, GENERATION_POLL_MS));
    const tick = () => {
      if (!live || !pendingGeneration(server)) return void waiting.set(null);
      waiting.set((w) => w && { ...w });
      if (document.visibilityState !== 'visible' || hub.mode === 'connecting' || listed.loading || listed.refreshing) return later();
      void listed.refresh().finally(later);
    };
    later();
    return () => { live = false; clearTimeout(t); };
  });

  effect(() => {
    const back = () => document.visibilityState === 'visible' && hub.mode !== 'connecting' && !listed.loading && reread();
    document.addEventListener('visibilitychange', back);
    return () => document.removeEventListener('visibilitychange', back);
  });

  const addParam = computed(() => (router.route.name === 'datasets' ? router.route.query.get('add') : null));
  const asked = (p: string | null): p is 'folder' | 'synthetic' => p === 'folder' || p === 'synthetic';
  const first = untrack(() => addParam.get());
  const adding = signal(asked(first));
  const addMode = signal<'folder' | 'synthetic'>(first === 'synthetic' ? 'synthetic' : 'folder');
  let openedFromUrl = asked(first);
  const add = (m: 'folder' | 'synthetic', fromUrl = false) => { openedFromUrl = fromUrl; addMode.set(m); adding.set(true); };
  effect(() => {
    const p = addParam.get();
    if (asked(p)) untrack(() => add(p, true));
    else if (openedFromUrl && untrack(() => adding.get())) { openedFromUrl = false; untrack(() => adding.set(false)); }
  });
  effect(() => {
    if (adding.get()) return;
    openedFromUrl = false;
    const q = untrack(() => router.route.query);
    if (untrack(() => router.route.name) !== 'datasets' || untrack(() => router.location.name) !== 'datasets' || !q.has('add')) return;
    const rest = new URLSearchParams(q);
    rest.delete('add');
    untrack(() => router.go(`/datasets${rest.toString() ? `?${rest}` : ''}`, { replace: true }));
  });

  const back = untrack(() => returnQuery(router.entry, router.route.query));
  if (back !== null) router.go(`/datasets?${back}`, { replace: true });
  const startQuery = back !== null ? new URLSearchParams(back) : untrack(() => router.route.query);
  const start = readState(startQuery);
  const query = signal(start.q), format = signal<Format>(start.format), sort = signal<SortKey>(start.sort);
  const view = signal<'grid' | 'list'>(start.view ?? 'grid');
  const norm = (q: URLSearchParams) => writeState(readState(q));
  let written = norm(startQuery);
  onCleanup(() => { if (router.location.name === 'dataset') leftForDataset(router.entry, written); });
  effect(() => {
    const state = { format: format.get(), sort: sort.get(), q: query.get(), view: view.get() };
    const next = writeState(state);
    if (next === written || untrack(() => router.route.name) !== 'datasets' || untrack(() => router.location.name) !== 'datasets') return;
    written = next;
    const full = writeState(state, untrack(() => router.route.query));
    router.go(`/datasets${full ? `?${full}` : ''}`, { replace: true });
  });
  effect(() => {
    const r = router.route;
    if (r.name !== 'datasets' || norm(r.query) === written) return;
    const st = readState(r.query);
    written = norm(r.query);
    format.set(st.format); sort.set(st.sort); query.set(st.q); view.set(st.view ?? 'grid');
  });

  const searchEl = signal<HTMLInputElement | undefined>(undefined);
  const liveNote = signal('');
  let alive = true, noteSeq = 0;
  onCleanup(() => { alive = false; noteSeq++; });
  function announce(message: string) {
    const seq = ++noteSeq;
    if (liveNote.peek() === message) {
      liveNote.set('');
      queueMicrotask(() => alive && seq === noteSeq && liveNote.set(message));
    } else liveNote.set(message);
  }
  const hasFiltered = signal(false);
  effect(() => { if ((format.get() !== 'all' || query.get().trim().length > 0) && !hasFiltered.peek()) hasFiltered.set(true); });
  function clearFilters() {
    query.set(''); format.set('all');
    announce('Cleared dataset filters.');
    queueMicrotask(() => {
      const input = alive ? searchEl.peek() : undefined;
      if (input?.isConnected && !input.disabled) input.focus();
    });
  }

  const formatCounts = computed(() => {
    const c = { all: 0, yolo: 0, coco: 0 };
    for (const d of listed.data ?? []) { c.all++; if (d.format === 'yolo') c.yolo++; else if (d.format === 'coco') c.coco++; }
    return c;
  }, { equals: (a, b) => a.all === b.all && a.yolo === b.yolo && a.coco === b.coco });
  const shown = computed(() => {
    const q = query.get().trim().toLowerCase(), f = format.get(), s = sort.get();
    return (datasetsData.get() ?? [])
      .filter((d) => (f === 'all' || d.format === f) && (!q || `${d.name} ${d.path} ${d.format} ${d.id}`.toLowerCase().includes(q)))
      .sort((a, b) => {
        if (s === 'images') return (b.problem ? -1 : imageCount(b)) - (a.problem ? -1 : imageCount(a)) || cmpName(a, b);
        if (s === 'boxes') return (b.problem ? -1 : (b.stats?.boxes ?? -1)) - (a.problem ? -1 : (a.stats?.boxes ?? -1)) || cmpName(a, b);
        if (s === 'classes') return b.classes.length - a.classes.length || cmpName(a, b);
        return cmpName(a, b);
      });
  });

  const facts = computed<string[] | null>(() => {
    const list = datasetsData.get();
    if (!list?.length) return null;
    const boxes = list.reduce((a, d) => a + (d.stats?.boxes ?? 0), 0);
    const images = list.reduce((a, d) => a + (d.problem ? 0 : imageCount(d)), 0);
    return [count(list.length, 'dataset'), count(images, 'image'), boxes ? count(boxes, 'box') : ''].filter(Boolean);
  });
  const emptySummary = computed(() => emptyFilterSummary({ format: format.get(), q: query.get() }));
  const filterStatus = computed(() => {
    const all = listed.data;
    if (!all?.length || !hasFiltered.get()) return '';
    const n = shown.get().length;
    return n < all.length ? `Showing ${n} of ${count(all.length, 'dataset')}.` : `Showing all ${count(all.length, 'dataset')}.`;
  });

  const offline = computed(() => !listed.data && isDisconnected(listed.error));
  const hasData = computed(() => (listed.data ? listed.data.length > 0 : !listed.error));
  const hasRows = computed(() => (listed.data ? shown.get().length > 0 : !listed.error));
  const canLabel = computed(() => !hub.lacks(LABEL_FEATURE));
  const phone = new MediaQuery(media.phone, false);

  return (
    <>
      <Page
        title="Datasets"
        more={canLabel.get() ? [{ label: 'Label images', icon: Tags, href: href('/datasets/label') }] : []}
        moreLabel="More dataset actions"
        sub={facts.get() ? () => <span class="num">{facts.get()!.join(' · ')}</span> : undefined}
        subPhone={facts.get() ? () => <span class="num">{facts.get()!.slice(0, 2).join(' · ')}</span> : undefined}
        actions={() => (
          <Gate reason={offline.get() ? OFFLINE_REASON : null}>
            {(why) => <Button variant="primary" icon={Plus} disabled={!!why()} aria-describedby={why()} onclick={() => add('folder')}>Add dataset</Button>}
          </Gate>
        )}
      >
        <div class="list-toolbar">
          <div class="lt-filter">
            <Segmented
              label="Filter datasets by format" bind:value={format} disabled={!hasData.get()}
              options={FORMATS.map((v) => ({ value: v, label: FORMAT_LABELS[v], meta: listed.data?.length ? String(formatCounts.get()[v]) : undefined }))}
            />
          </div>{' '}
          {!phone.current ? (
            <div class="lt-view">
              <Segmented label="Dataset view" bind:value={view} options={[{ value: 'grid', label: 'Grid' }, { value: 'list', label: 'List' }]} />
            </div>
          ) : null}
          <div class="lt-sort">
            <label for="datasets-sort">Sort</label>
            <Select id="datasets-sort" label="Sort datasets" bind:value={sort} disabled={!hasData.get()} options={SORT_OPTIONS} />
          </div>{' '}
          <div class="lt-search">
            <Input bind:el={searchEl} bind:value={query} icon={Search} placeholder="Filter by name or path" aria-label="Filter datasets" type="search" disabled={!hasData.get()} />
          </div>
        </div>{' '}
        {hasRows.get() ? (
          phone.current || view.get() === 'list' ? (
            <div class="dataset-list" class:phone-list={phone.current}>
              <Panel pad="none">
                {listed.data ? (
                  <ul class="rows" aria-label="Datasets">
                    <For each={shown.get()} key={(d) => d.id}>
                      {(d) => (
                        <li class="m-row">
                          <a href={href(`/datasets/${d().id}`)}>
                            <span class="m-main">
                              <span class="name truncate">{d().name}</span>{' '}
                              <span class="m-meta m-total num">
                                <Meta><span>{cardFacts(d())}</span><span>{d().format.toUpperCase()}</span></Meta>
                              </span>
                            </span>
                            {!phone.current ? <span class="split num">{count(d().splits.train, 'training image')} · {count(d().splits.val, 'validation image')}</span> : null}
                          </a>{' '}
                          {d().problem ? (
                            <span class="m-side"><Badge tone="warning">{PROBLEM_LABEL[d().problem!]}</Badge></span>
                          ) : d().stats ? (
                            <span class="m-side"><span class="m-strip"><ClassStrip dataset={d().name} counts={d().stats!.class_counts} classes={d().classes} height={4} named /></span></span>
                          ) : d().pending ? (
                            <span class="m-side"><Skeleton w="104px" h="4px" /></span>
                          ) : null}
                        </li>
                      )}
                    </For>
                  </ul>
                ) : (
                  <ul class="rows" aria-hidden="true">
                    <For each={SKELETON_ROWS} key={(i) => i}>
                      {() => (
                        <li>
                          <span class="row-sk">
                            <span class="m-main"><Skeleton w="55%" h="14px" /><Skeleton w="45%" h="10px" /></span>{' '}
                            <span class="m-side"><Skeleton w="104px" h="4px" /></span>
                          </span>
                        </li>
                      )}
                    </For>
                  </ul>
                )}
              </Panel>
            </div>
          ) : (
            <ul class="cards" class:pairs={shown.get().length === 4} aria-label="Datasets" aria-busy={!listed.data && !listed.error}>
              {listed.data ? (
                <For each={shown.get()} key={(d) => d.id}>{(d) => <DatasetCard dataset={d()} />}</For>
              ) : (
                <For each={SKELETON_ROWS} key={(i) => i}>{() => <DatasetCardSkeleton />}</For>
              )}
            </ul>
          )
        ) : (
          <Panel pad="none">
            <div class="state" aria-label="Datasets">
              {listed.error && !listed.data ? (
                <ErrorState error={listed.error} title="Could not load datasets" retry={() => reread()} />
              ) : listed.data?.length === 0 ? (
                <EmptyState
                  icon={Images} title="No datasets yet"
                  description={canLabel.get()
                    ? 'Register a folder of images you have labeled (YOLO or COCO), try FOLO in a minute with a generated set of shapes, or have an agent label your images.'
                    : 'Register a folder of images you have labeled (YOLO or COCO), or try FOLO in a minute with a generated set of shapes.'}
                  actions={() => (
                    <>
                      <Button icon={FolderOpen} onclick={() => add('folder')}>Register folder</Button>
                      <Button icon={Sparkles} onclick={() => add('synthetic')}>Generate sample set</Button>
                      {canLabel.get() ? <Button icon={Tags} href={href('/datasets/label')}>Label images</Button> : null}
                    </>
                  )}
                />
              ) : (
                <EmptyState icon={Search} title="No datasets match" description={emptySummary.get()} actions={() => <Button size="sm" onclick={clearFilters}>Clear filters</Button>} />
              )}
            </div>
          </Panel>
        )}{' '}
        {listed.data && (shown.get().length < listed.data.length || waiting.get()) ? (
          <p class="list-foot num">
            <Meta>
              {shown.get().length < listed.data.length ? <span>{shown.get().length} of {count(listed.data.length, 'dataset')}</span> : null}{' '}
              {waiting.get() ? (
                <span class="waiting" role="status">
                  {waiting.get()!.what}, started {ago(new Date(waiting.get()!.since).toISOString())}: it shows up here when it is done
                </span>
              ) : null}
            </Meta>
          </p>
        ) : null}
        <p class="sr-only" role="status" aria-live="polite" data-filter-status>{filterStatus.get()}</p>
        <p class="sr-only" role="status" aria-live="polite" data-live-note>{liveNote.get()}</p>
      </Page>{' '}
      <AddDatasetDialog bind:open={adding} bind:mode={addMode} known={listed.data} />
    </>
  );
}

css`
  .lt-sort { display: flex; align-items: center; gap: var(--space-2); margin-left: auto; }
  .lt-sort label { flex-shrink: 0; font-size: var(--type-sm-size); color: var(--text-tertiary); }
  .lt-sort :global(.select) { width: 160px; }
  .list-toolbar .lt-search { margin-left: 0; }
  @media (min-width: 1024px) { .list-toolbar .lt-search { flex: 0 1 240px; min-width: 184px; } }
  @media (max-width: 1023px) { .lt-sort { margin-left: 0; } }
  @media (max-width: 767px) { .lt-sort { flex-basis: 100%; } .lt-sort :global(.select) { flex: 1; width: auto; } }
  .cards { display: grid; grid-template-columns: repeat(auto-fill, minmax(min(100%, 300px), 1fr)); gap: var(--space-4); }
  @media (min-width: 768px) {
    /* Four cards read as two pairs, with enough width to inspect the preview boxes. */
    .cards.pairs { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .dataset-list .m-row > a { align-items: center; gap: var(--space-4); }
    .dataset-list .rows .m-row { min-height: 64px; column-gap: var(--space-6); }
    .dataset-list .m-row:hover { background: var(--bg-hover); }
    .dataset-list .m-row:has(> a:focus-visible) { outline: 2px solid var(--focus); outline-offset: -2px; border-radius: var(--radius-md); }
    .dataset-list .m-row > a:focus-visible { outline: 0; }
    .split { font-size: var(--type-sm-size); color: var(--text-secondary); text-align: right; overflow-wrap: anywhere; max-width: 50%; }
    .dataset-list .m-strip { width: 164px; }
    .dataset-list .name { font-size: var(--type-md-size); font-weight: var(--weight-semibold); }
  }
  @media (max-width: 767px) { .cards { display: none; } }
  .state { display: flex; flex-direction: column; }
  .rows { display: block; border-radius: inherit; }
  .rows li:first-child { border-start-start-radius: inherit; border-start-end-radius: inherit; }
  .rows li:last-child { border-end-start-radius: inherit; border-end-end-radius: inherit; }
  .rows .name { font-weight: var(--weight-medium); }
  .rows li + li { border-top: 1px solid var(--line-subtle); }
  .rows .m-row, .rows .row-sk { position: relative; display: flex; align-items: center; gap: var(--space-3); min-height: 56px; padding: var(--space-2) var(--space-4); }
  .m-row > a { flex: 1; min-width: 0; display: flex; }
  .m-row > a::after { content: ''; position: absolute; inset: 0; }
  .m-row:has(> a:active) { background: var(--bg-hover); }
  .m-main { flex: 1; min-width: 0; display: grid; }
  .row-sk .m-main { gap: var(--space-2); }
  .m-meta { font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-tertiary); }
  .m-total { color: var(--text-secondary); }
  .m-side { position: relative; z-index: 1; display: grid; justify-items: end; gap: var(--space-1); flex-shrink: 0; }
  .m-strip { width: 104px; }
`;
