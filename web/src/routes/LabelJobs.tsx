// Labeling jobs list (`#/datasets/label`) with status/search URL state sync, responsive table/rows, and New job dialog (`?new=1`).
import Plus from '$icons/plus';
import Search from '$icons/search';
import Tags from '$icons/tags';
import { computed, css, effect, For, MediaQuery, onCleanup, signal, untrack } from 'fw';
import { ApiError, hub } from '$lib/api/index';
import { Resource } from '$lib/api/resource';
import type { LabelJob } from '$lib/api/types';
import { media } from '$lib/design/tokens';
import { ago, count as counted, num } from '$lib/format';
import { href, router } from '$lib/router';
import { ownCreateAction, setCrumbs } from '$lib/shell/crumbs';
import Page from '$lib/shell/Page';
import Button from '$lib/ui/Button';
import EmptyState from '$lib/ui/EmptyState';
import ErrorState from '$lib/ui/ErrorState';
import Gate from '$lib/ui/Gate';
import Input from '$lib/ui/Input';
import Meta from '$lib/ui/Meta';
import NoValue from '$lib/ui/NoValue';
import { isDisconnected, OFFLINE_REASON } from '$lib/ui/offline';
import Panel from '$lib/ui/Panel';
import Progress from '$lib/ui/Progress';
import { rowNav } from '$lib/ui/rowNav';
import Segmented from '$lib/ui/Segmented';
import Skeleton from '$lib/ui/Skeleton';
import StatusBadge from '$lib/ui/StatusBadge';
import TableState from '$lib/ui/TableState';
import JobDialog from './label/JobDialog';
import { emptyFilterSummary, leftForLabelJob, readState, returnQuery, writeState, type LabelFilter as Filter } from './label/listState';
import { labelUnavailable } from './label/support';
import Unsupported from './label/Unsupported';
import { jobStatus, runAgent } from './label/words';

const COLS = 7;
const STATUS_FILTERS: readonly [Filter, string][] = [['all', 'All'], ['active', 'Labeling'], ['failed', 'Failed'], ['idle', 'Idle']];
const filterOf = (j: LabelJob): Exclude<Filter, 'all'> => (j.status !== 'idle' ? 'active' : jobStatus(j).status === 'failed' ? 'failed' : 'idle');

export default function LabelJobs() {
  setCrumbs({ label: 'Datasets', path: '/datasets' }, { label: 'Label images' });
  ownCreateAction();

  const system = new Resource((s) => hub.api.system(s));
  const saw501 = signal(false);
  effect(() => {
    void hub.epoch;
    void hub.back;
    saw501.set(false);
  });
  const noLabel = computed(() => labelUnavailable(system.data) || saw501.get());
  const jobs = new Resource<LabelJob[] | undefined>(
    (s) =>
      noLabel.get()
        ? Promise.resolve(undefined)
        : hub.api.labelJobs(s).catch((e) => {
            if (e instanceof ApiError && e.status === 501 && e.code === 'not_implemented') saw501.set(true);
            throw e;
          }),
    { poll: 5000 },
  );
  const agents = new Resource((s) => (noLabel.get() ? Promise.resolve(undefined) : hub.api.labelAgents(s)));
  const unsupported = computed(() => noLabel.get() || labelUnavailable(system.data, jobs.error));

  const creating = signal(false);
  const askedNew = computed(() => router.route.name === 'label-jobs' && router.route.query.get('new') === '1');
  effect(() => {
    if (!askedNew.get() || (hub.mode === 'connecting' && hub.connectError === null)) return;
    untrack(() => {
      if (!unsupported.peek() && hub.mode !== 'connecting') creating.set(true);
      const q = new URLSearchParams(router.route.query);
      q.delete('new');
      const s = q.toString();
      router.go(`/datasets/label${s ? `?${s}` : ''}`, { replace: true });
    });
  });
  effect(() => {
    if ((unsupported.get() || hub.mode === 'connecting') && creating.peek()) creating.set(false);
  });

  // Status filter and search query live in the URL query (./label/listState) so Back, reload, and shared links restore them.
  const back = untrack(() => returnQuery(router.entry, router.route.query));
  if (back !== null) router.go(`/datasets/label?${back}`, { replace: true });
  const startQuery = back !== null ? new URLSearchParams(back) : untrack(() => router.route.query);
  const start = readState(startQuery);
  const query = signal(start.q);
  const filter = signal<Filter>(start.filter);
  const norm = (q: URLSearchParams) => writeState(readState(q));
  let written = norm(startQuery);
  onCleanup(() => { if (router.location.name === 'label-job') leftForLabelJob(router.entry, written); });
  effect(() => {
    const next = writeState({ filter: filter.get(), q: query.get() });
    if (next === written || untrack(() => router.route.name) !== 'label-jobs' || untrack(() => router.location.name) !== 'label-jobs') return;
    written = next;
    const full = writeState({ filter: filter.peek(), q: query.peek() }, untrack(() => router.route.query));
    router.go(`/datasets/label${full ? `?${full}` : ''}`, { replace: true });
  });
  effect(() => {
    const r = router.route;
    const loc = router.location;
    if (r.name !== 'label-jobs' || loc.name !== 'label-jobs') return;
    const urlState = norm(loc.query);
    if (urlState === written && urlState === writeState({ filter: filter.peek(), q: query.peek() })) return;
    const st = readState(loc.query);
    written = urlState;
    filter.set(st.filter);
    query.set(st.q);
  });

  const emptySummary = computed(() => emptyFilterSummary({ filter: filter.get(), q: query.get() }));
  const counts = computed(
    () => {
      const c = { all: 0, active: 0, failed: 0, idle: 0 };
      for (const j of jobs.data ?? []) {
        c.all++;
        c[filterOf(j)]++;
      }
      return c;
    },
    { equals: (a, b) => a.all === b.all && a.active === b.active && a.failed === b.failed && a.idle === b.idle },
  );
  const shown = computed(() => {
    const q = query.get().trim().toLowerCase();
    const f = filter.get();
    return (jobs.data ?? []).filter((j) => (f === 'all' || filterOf(j) === f) && (!q || `${j.name} ${j.classes.join(' ')}`.toLowerCase().includes(q)));
  });
  const totals = computed(() => ({
    images: shown.get().reduce((a, j) => a + j.counts.images, 0),
    labeled: shown.get().reduce((a, j) => a + j.counts.labeled, 0),
  }));

  const offline = computed(() => !jobs.data && isDisconnected(jobs.error));
  const hasData = computed(() => (jobs.data ? jobs.data.length > 0 : !jobs.error));
  const hasRows = computed(() => (jobs.data ? shown.get().length > 0 : !jobs.error));
  const phone = new MediaQuery(media.phone, false);
  const searchEl = signal<HTMLInputElement | undefined>(undefined);
  const clearSeq = signal(0);
  const filterStatus = signal('');
  const jobsReady = computed(() => jobs.data !== undefined);
  let hasFiltered = false;
  let lastClear = 0;
  effect(() => {
    const f = filter.get();
    const q = query.get().trim();
    const active = f !== 'all' || q.length > 0;
    const c = clearSeq.get();
    const ready = jobsReady.get();
    const cleared = c !== lastClear;
    lastClear = c;
    if (active || cleared) hasFiltered = true;
    if (!hasFiltered || !ready) return;
    filterStatus.set(untrack(() => {
      const all = jobs.data;
      if (!all) return '';
      const n = shown.get().length;
      const noun = all.length === 1 ? 'labeling job' : 'labeling jobs';
      const summary = n < all.length ? `Showing ${n} of ${all.length} ${noun}.` : `Showing all ${all.length} ${noun}.`;
      return cleared ? `Cleared labeling job filters. ${summary}` : summary;
    }));
  });

  function clearFilters() {
    clearSeq.set(clearSeq.peek() + 1);
    query.set('');
    filter.set('all');
    queueMicrotask(() => {
      const input = searchEl.peek();
      if (input && input.isConnected && !input.disabled) input.focus();
    });
  }

  return (
    <>
      <Page
        title="Label images"
        sub={() => <span>Unlabeled images, boxed by Claude Code, Codex or Antigravity, reviewed by you, then a dataset.</span>}
        subPhone={() => <span>Agent-drawn boxes.</span>}
        actions={() => (
          <>
            {!unsupported.get() ? (
              <Gate reason={offline.get() ? OFFLINE_REASON : hub.mode === 'connecting' ? 'Connecting to server' : null}>
                {(why) => (
                  <Button variant="primary" icon={Plus} disabled={!!why()} aria-describedby={why()} onclick={() => creating.set(true)}>
                    {phone.current ? 'New job' : 'New labeling job'}
                  </Button>
                )}
              </Gate>
            ) : null}
          </>
        )}
      >
        {unsupported.get() ? (
          <Unsupported />
        ) : (
          <>
            <div class="list-toolbar">
              <div class="lt-filter">
                <Segmented
                  label="Filter labeling jobs by status"
                  bind:value={filter}
                  disabled={!hasData.get()}
                  options={STATUS_FILTERS.map(([value, label]) => ({
                    value,
                    label,
                    meta: jobs.data?.length ? String(counts.get()[value]) : undefined,
                  }))}
                />
              </div>
              <div class="lt-search">
                <Input bind:value={query} bind:el={searchEl} icon={Search} placeholder="Filter by name or class" aria-label="Filter labeling jobs" type="search" disabled={!hasData.get()} />
              </div>
            </div>

            <Panel pad="none">
              {phone.current && hasRows.get() ? (
                shown.get().length ? (
                  <ul class="rows" aria-label="Labeling jobs">
                    <For each={shown.get()} key={(j) => j.id}>
                      {(j) => (
                        <li class="m-row">
                          <a href={href(`/datasets/label/${j().id}`)}>
                            <span class="m-main">
                              <span class="name truncate">{j().name}</span>
                              <span class="m-meta num">
                                <Meta>
                                  <span>{num(j().counts.labeled)} of {num(j().counts.images)} labeled</span>
                                  <span>{ago(j().created)}</span>
                                </Meta>
                              </span>
                            </span>
                            <span class="m-side"><StatusBadge plain state={jobStatus(j())} /></span>
                          </a>
                        </li>
                      )}
                    </For>
                  </ul>
                ) : (
                  <ul class="rows" aria-hidden="true">
                    <For each={[0, 1, 2]}>
                      {() => (
                        <li>
                          <span class="row-sk">
                            <span class="m-main"><Skeleton w="55%" h="14px" /><Skeleton w="45%" h="10px" /></span>
                            <Skeleton w="64px" h="12px" />
                          </span>
                        </li>
                      )}
                    </For>
                  </ul>
                )
              ) : (
                <div class="scroll" class:state={!hasRows.get()}>
                  <table class="table jobs" aria-busy={!jobs.data && !jobs.error} aria-label="Labeling jobs" use:rowNav>
                    {hasRows.get() ? (
                      <thead>
                        <tr>
                          <th scope="col" class="name-col">Name</th>
                          <th scope="col" class="r" style:width="88px">Images</th>
                          <th scope="col" style:width="176px">Labeled</th>
                          <th scope="col" style:width="136px">Status</th>
                          <th scope="col" class="hide-md" style:width="184px">Agent</th>
                          <th scope="col" class="r hide-md" style:width="104px">Created</th>
                          <th class="hide-lg rest" aria-hidden="true"></th>
                        </tr>
                      </thead>
                    ) : null}
                    <tbody>
                      {jobs.error && !jobs.data ? (
                        <TableState cols={COLS}><ErrorState error={jobs.error} title="Could not load labeling jobs" retry={() => jobs.refresh()} /></TableState>
                      ) : jobs.data?.length === 0 ? (
                        <TableState cols={COLS}>
                          <EmptyState
                            icon={Tags}
                            title="No labeling jobs yet"
                            description="Add images, name the classes, and Claude Code, Codex or Antigravity draws the boxes for you to review."
                            actions={() => <Button icon={Plus} onclick={() => creating.set(true)}>New labeling job</Button>}
                          />
                        </TableState>
                      ) : jobs.data && shown.get().length === 0 ? (
                        <TableState cols={COLS}>
                          <EmptyState
                            icon={Search}
                            title="No labeling jobs match"
                            description={emptySummary.get()}
                            actions={() => <Button size="sm" onclick={clearFilters}>Clear filters</Button>}
                          />
                        </TableState>
                      ) : !jobs.data ? (
                        <For each={[0, 1, 2]}>
                          {() => (
                            <tr aria-hidden="true">
                              <td><Skeleton w="120px" h="12px" /></td>
                              <td class="r"><Skeleton w="28px" h="12px" /></td>
                              <td><span class="lab"><Skeleton w="28px" h="12px" /><Skeleton h="4px" r="999px" /></span></td>
                              <td><Skeleton w="64px" h="12px" /></td>
                              <td class="hide-md"><Skeleton w="120px" h="12px" /></td>
                              <td class="r hide-md"><Skeleton w="44px" h="12px" /></td>
                              <td class="hide-lg rest"></td>
                            </tr>
                          )}
                        </For>
                      ) : (
                        <For each={shown.get()} key={(j) => j.id}>
                          {(j) => (
                            <tr class="link" data-row data-id={j().id} aria-label={j().name} onclick={() => router.go(`/datasets/label/${j().id}`)}>
                              <td class="name-cell">
                                <a class="name truncate" href={href(`/datasets/label/${j().id}`)} onclick={(e) => e.stopPropagation()} title={j().name}>{j().name}</a>
                              </td>
                              <td class="r num muted">{num(j().counts.images)}</td>
                              <td>
                                <span class="lab">
                                  <span class="num">{num(j().counts.labeled)}</span>
                                  <Progress
                                    value={j().counts.images ? j().counts.labeled / j().counts.images : 0}
                                    tone={filterOf(j()) === 'active' ? 'accent' : 'neutral'}
                                    label={`${num(j().counts.labeled)} of ${counted(j().counts.images, 'image')} labeled`}
                                  />
                                </span>
                              </td>
                              <td><StatusBadge plain state={jobStatus(j())} /></td>
                              <td class="hide-md agent-cell">
                                {j().run ? (
                                  <Meta line title={runAgent(j().run!, agents.data)[1]}>
                                    <span>{runAgent(j().run!, agents.data)[0]}</span>
                                    <span>{runAgent(j().run!, agents.data)[1]}</span>
                                  </Meta>
                                ) : (
                                  <NoValue label="no run yet" />
                                )}
                              </td>
                              <td class="r faint hide-md">{ago(j().created)}</td>
                              <td class="hide-lg rest" aria-hidden="true"></td>
                            </tr>
                          )}
                        </For>
                      )}
                    </tbody>
                  </table>
                </div>
              )}
            </Panel>
            {jobs.data && shown.get().length ? (
              <p class="list-foot num">
                <Meta>
                  <span>
                    {shown.get().length < jobs.data!.length ? `${shown.get().length} of ${jobs.data!.length}` : shown.get().length}{' '}
                    {jobs.data!.length === 1 ? 'job' : 'jobs'}
                  </span>
                  <span>{counted(totals.get().images, 'image')}</span>
                  <span>{num(totals.get().labeled)} labeled</span>
                </Meta>
              </p>
            ) : null}
            <p class="sr-only" role="status" aria-live="polite" data-filter-status>{filterStatus.get()}</p>
          </>
        )}
      </Page>

      <JobDialog bind:open={creating} />
    </>
  );
}

css`
  .scroll { overflow-x: auto; }
  .name-cell, .agent-cell { max-width: 0; }
  .name { display: block; }
  .rest { padding: 0; }
  .lab { display: grid; grid-template-columns: 40px minmax(0, 1fr); align-items: center; gap: var(--space-2); }
  .rows { display: none; }
  @media (min-width: 1280px) { .name-col { width: 240px; } }
  @media (max-width: 767px) {
    .scroll:not(.state) { display: none; }
    .rows { display: block; }
    .rows li + li { border-top: 1px solid var(--line-subtle); }
    .rows .name { font-weight: var(--weight-medium); }
    .m-row > a, .row-sk { display: flex; align-items: center; gap: var(--space-3); min-height: 56px; padding: var(--space-2) var(--space-4); }
    .m-row > a:active { background: var(--bg-hover); }
    .m-main { flex: 1; min-width: 0; display: grid; }
    .row-sk .m-main { gap: var(--space-2); }
    .m-meta { font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); }
    .m-side { flex-shrink: 0; }
  }
`;
