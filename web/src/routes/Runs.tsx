// Runs list (`#/runs`): URL-synced filter/search/sort/compare selection, queue controls, Stop, and Delete.
import Activity from '$icons/activity';
import Box from '$icons/box';
import CircleStop from '$icons/circle-stop';
import GitCompare from '$icons/git-compare-arrows';
import Plus from '$icons/plus';
import ScanSearch from '$icons/scan-search';
import Search from '$icons/search';
import Trash from '$icons/trash-2';
import X from '$icons/x';
import { computed, css, effect, For, MediaQuery, onCleanup, signal, untrack } from 'fw';
import { hub } from '$lib/api/index';
import { modelsResource } from '$lib/api/models';
import { runProgress, trainingSeconds } from '$lib/api/progress';
import { hasFeature, queuePlace, withQueueMove } from '$lib/api/queue';
import { Resource } from '$lib/api/resource';
import type { Model, QueueRequest, Run } from '$lib/api/types';
import RunSpark from '$lib/charts/RunSpark';
import { media } from '$lib/design/tokens';
import { ago, duration, metric } from '$lib/format';
import { FROM_SCRATCH, origin, type Origin } from '$lib/lineage';
import { failureCause } from '$lib/oom';
import { href, router } from '$lib/router';
import { runDatasetLabel } from '$lib/runDataset';
import { ownCreateAction, setCrumbs } from '$lib/shell/crumbs';
import Page from '$lib/shell/Page';
import { watched } from '$lib/shell/runList';
import Button from '$lib/ui/Button';
import EmptyState from '$lib/ui/EmptyState';
import ErrorState from '$lib/ui/ErrorState';
import Gate from '$lib/ui/Gate';
import Ident from '$lib/ui/Ident';
import Input from '$lib/ui/Input';
import Lineage from '$lib/ui/Lineage';
import Menu, { type MenuItem } from '$lib/ui/Menu';
import Meta from '$lib/ui/Meta';
import NoValue from '$lib/ui/NoValue';
import { isDisconnected, OFFLINE_REASON } from '$lib/ui/offline';
import Panel from '$lib/ui/Panel';
import Progress from '$lib/ui/Progress';
import { rowNav } from '$lib/ui/rowNav';
import Segmented from '$lib/ui/Segmented';
import Skeleton from '$lib/ui/Skeleton';
import SortHeader from '$lib/ui/SortHeader';
import StatusBadge from '$lib/ui/StatusBadge';
import TableState from '$lib/ui/TableState';
import { tooltip } from '$lib/ui/tooltip';
import FirstStepAction, { firstStepHref, firstStepLabel, noDatasetsYet, refreshOnDatasetChange } from './firstStep';
import { followNewDatasets } from './overview/newDatasets';
import DeleteRun from './run/DeleteRun';
import { moveQueued, queueItems, REMOVE_LABEL } from './run/queueActions';
import { ACTIVE } from './run/runModel';
import StopRun, { RemoveQueuedDialog } from './run/StopRun';
import { COMPARE_CAP_TIP, COMPARE_MAX, compareHint, compareReason } from './runs/compareHint';
import { emptyFilterSummary, groups, leftForRun, readState, returnQuery, sortRuns, writeState, type Filter, type SortKey } from './runs/listState';
import RunRows from './runs/RunRows';
import { exactTime, tickingNow } from './runs/when';

const COLS = 11;
const FILTERS: Array<{ value: Filter; label: string }> = [
  { value: 'all', label: 'All' },
  { value: 'active', label: 'Active' },
  { value: 'completed', label: 'Finished' },
  { value: 'failed', label: 'Failed' },
];
const SKELETON_CELLS: Array<{ cls?: string; w?: string; prog?: boolean }> = [
  { cls: 'check' },
  { cls: 'lead', w: '112px' },
  { cls: 'cq-ctx', w: '48px' },
  { cls: 'cq-ctx', w: '72px' },
  { w: '72px' },
  { prog: true },
  { cls: 'r', w: '48px' },
  { cls: 'cq-trend', w: '96px' },
  { cls: 'r cq-dur', w: '48px' },
  { cls: 'r cq-created', w: '56px' },
  { cls: 'act' },
];

export default function Runs() {
  setCrumbs({ label: 'Runs' });
  ownCreateAction();

  const runs = new Resource((s) => hub.api.runs(s), { poll: 3000, startFrom: () => watched.source });
  const datasets = new Resource((s) => hub.api.datasets(s));
  const noDatasets = computed(() => noDatasetsYet(datasets.data));
  refreshOnDatasetChange(datasets);
  const dsName = computed(() => new Map((datasets.data ?? []).map((d) => [d.id, d])));
  const lookingUp = followNewDatasets(datasets, () => runs.data);
  const datasetName = (r: Run) =>
    (lookingUp(r.config.dataset_id) ? r.dataset?.name : runDatasetLabel(r, datasets.data ? dsName.get() : undefined, !!datasets.error)) ?? r.dataset?.name ?? '';

  const models = modelsResource();
  const modelById = computed(() => new Map<string, Model>((models.data ?? []).map((m) => [m.id, m])));
  const system = new Resource((s) => hub.api.system(s));
  const queueCtl = computed(() => hasFeature(system.data, 'queue_control'));
  const waiting = computed(() => (runs.data ?? []).filter((r) => r.status === 'queued' && r.queue_position != null).length);
  const training = computed(() => runs.data?.find((r) => r.status === 'running' || r.status === 'stopping') ?? null);

  let mounted = true;
  onCleanup(() => (mounted = false));

  const placeOf = (r: Run) => (queueCtl.get() && r.status === 'queued' && !r.cloud ? (r.queue_position ?? null) : null);
  function move(r: Run, req: QueueRequest) {
    const epoch = hub.epoch;
    void moveQueued(
      r,
      req,
      () => {
        const list = runs.data;
        const optimistic = list ? withQueueMove(list, r.id, req) : null;
        if (optimistic) runs.set(optimistic);
        return () => {
          if (!mounted || hub.epoch !== epoch) return;
          if (list && runs.data === optimistic) runs.set(list);
          else void runs.refresh();
        };
      },
      () => mounted && hub.epoch === epoch && void runs.refresh(),
      training.get(),
    ).then((done) => done && mounted && hub.epoch === epoch && void runs.refresh());
  }

  const deleting = signal<Run | null>(null);
  const stopping = signal<Run | null>(null);
  const removing = signal<Run | null>(null);

  const rowItems = (r: Run): MenuItem[] => {
    const at = placeOf(r);
    if (at !== null) return queueItems(at, waiting.get(), training.get(), (req) => move(r, req), () => removing.set(r));
    if (ACTIVE.includes(r.status)) {
      const out: MenuItem[] = [{ label: 'Open run', icon: Activity, href: href(`/runs/${r.id}`) }];
      if (r.status === 'running' || (r.cloud && r.status === 'queued')) out.push({ label: 'Stop', icon: CircleStop, danger: true, onclick: () => stopping.set(r) });
      else if (r.status === 'queued') out.push({ label: REMOVE_LABEL, icon: X, danger: true, onclick: () => removing.set(r) });
      return out;
    }
    const out: MenuItem[] = r.model_id
      ? [
          { label: 'Open model', icon: Box, href: href(`/models/${r.model_id}`) },
          { label: 'Try in Playground', icon: ScanSearch, href: href(`/playground?model=${r.model_id}`) },
        ]
      : [];
    out.push({ label: 'Delete run', icon: Trash, danger: true, onclick: () => deleting.set(r) });
    return out;
  };

  // URL-synced filter, search, sort, and Compare selection state.
  const back = untrack(() => returnQuery(router.entry, router.route.query));
  if (back !== null) router.go(`/runs?${back}`, { replace: true });
  const startQuery = back !== null ? new URLSearchParams(back) : untrack(() => router.route.query);
  const start = readState(startQuery);
  const filter = signal<Filter>(start.filter);
  const query = signal(start.q);
  const sortKey = signal<SortKey>(start.sort);
  const sortDir = signal(start.dir);
  const selected = signal<string[]>(start.sel);
  const norm = (q: URLSearchParams) => writeState(readState(q));
  let written = norm(startQuery);

  onCleanup(() => {
    if (router.location.name === 'run') leftForRun(router.entry, written);
  });
  effect(() => {
    const next = writeState({ filter: filter.get(), q: query.get(), sort: sortKey.get(), dir: sortDir.get(), sel: selected.get() });
    if (next === written || untrack(() => router.route.name) !== 'runs' || untrack(() => router.location.name) !== 'runs') return;
    written = next;
    router.go(`/runs${next ? `?${next}` : ''}`, { replace: true });
  });
  effect(() => {
    const r = router.route;
    if (r.name !== 'runs' || norm(r.query) === written) return;
    const st = readState(r.query);
    written = norm(r.query);
    filter.set(st.filter);
    query.set(st.q);
    sortKey.set(st.sort);
    sortDir.set(st.dir);
    selected.set(st.sel);
  });
  effect(() => {
    const ids = runs.data?.map((r) => r.id);
    if (!ids) return;
    const sel = untrack(() => selected.get());
    if (sel.some((id) => !ids.includes(id))) selected.set(sel.filter((id) => ids.includes(id)));
  });

  function sortBy(k: SortKey) {
    if (sortKey.peek() === k) sortDir.set(sortDir.peek() === 'asc' ? 'desc' : 'asc');
    else (sortKey.set(k), sortDir.set('desc'));
  }
  const dirOf = (k: SortKey) => (sortKey.get() === k ? sortDir.get() : null);
  const now = tickingNow();
  const picking = signal(false);
  const choosing = computed(() => picking.get() || selected.get().length > 0);
  const searchEl = signal<HTMLInputElement | undefined>(undefined);
  const liveNote = signal('');
  let noteSeq = 0;
  onCleanup(() => noteSeq++);
  function announce(message: string) {
    const seq = ++noteSeq;
    if (liveNote.peek() === message) {
      liveNote.set('');
      queueMicrotask(() => mounted && seq === noteSeq && liveNote.set(message));
    } else liveNote.set(message);
  }
  const hasFiltered = signal(false);
  effect(() => {
    if ((filter.get() !== 'all' || query.get().trim().length > 0) && !hasFiltered.peek()) hasFiltered.set(true);
  });
  function clearFilters() {
    filter.set('all');
    query.set('');
    announce('Cleared run filters.');
    queueMicrotask(() => {
      if (!mounted) return;
      const input = searchEl.peek();
      if (input && input.isConnected && !input.disabled) input.focus();
    });
  }
  function clearSelection() {
    picking.set(false);
    selected.set([]);
    const input = searchEl.peek();
    if (input && !input.disabled) input.focus();
  }

  const counts = computed(
    () => {
      let all = 0, active = 0, completed = 0, failed = 0;
      for (const r of runs.data ?? []) {
        all++;
        if (ACTIVE.includes(r.status)) active++;
        else if (r.status === 'completed' || r.status === 'stopped') completed++;
        else if (r.status === 'failed') failed++;
      }
      return { all, active, completed, failed };
    },
    { equals: (a, b) => a.all === b.all && a.active === b.active && a.completed === b.completed && a.failed === b.failed },
  );
  const count = (f: Filter) => counts.get()[f];
  const liveDurationRuns = computed(() => (runs.data ?? []).filter((r) => !!r.started && !r.finished));
  const filtered = computed(() => {
    const allowed = groups[filter.get()];
    const q = query.get().trim().toLowerCase();
    return (runs.data ?? []).filter((r) => allowed.includes(r.status) && (!q || `${r.name} ${r.config.arch} ${datasetName(r)} ${r.id}`.toLowerCase().includes(q)));
  });
  const shown = computed(() => {
    const list = filtered.get();
    const key = sortKey.get();
    const t = key === 'duration' && list.some((r) => !!r.started && !r.finished) ? now.get() : 0;
    return sortRuns(list, key, sortDir.get(), t);
  });

  const emptySummary = computed(() => emptyFilterSummary({ filter: filter.get(), q: query.get() }));
  const filterStatus = computed(() => {
    const all = runs.data;
    if (!all?.length || !hasFiltered.get()) return '';
    const n = shown.get().length;
    const noun = all.length === 1 ? 'run' : 'runs';
    return n < all.length ? `Showing ${n} of ${all.length} ${noun}.` : `Showing all ${all.length} ${noun}.`;
  });
  const comparing = computed(() => selected.get().length >= 2);
  const menuSlot = computed(() => shown.get().some((r) => rowItems(r).length > 0));
  const staticTrained = computed(() => {
    let total = 0;
    for (const r of runs.data ?? []) if (r.started && r.finished) total += trainingSeconds(r, 0) ?? 0;
    return total;
  });
  const trained = computed(() => {
    const base = staticTrained.get();
    const live = liveDurationRuns.get();
    if (!live.length) return base;
    const t = now.get();
    return live.reduce((sum, r) => sum + (trainingSeconds(r, t) ?? 0), base);
  });
  const facts = computed<string[] | null>(() => {
    const all = runs.data;
    if (!all?.length) return null;
    const n = (k: number, one: string, many = `${one}s`) => `${k.toLocaleString('en-US')} ${k === 1 ? one : many}`;
    return [n(all.length, 'run'), count('active') ? `${count('active')} active` : '', count('failed') ? `${count('failed')} failed` : '', trained.get() > 0 ? `${duration(trained.get())} of training` : ''].filter(Boolean);
  });

  function toggle(id: string) {
    if (!id) return;
    const cur = selected.get();
    selected.set(cur.includes(id) ? cur.filter((x) => x !== id) : cur.length >= COMPARE_MAX ? cur : [...cur, id]);
  }

  const startedFrom = (f: Origin) => (f.kind === 'scratch' ? FROM_SCRATCH : `From ${f.kind === 'file' ? f.path : f.label}`);
  const tone = (r: Run) => (r.status === 'running' ? 'accent' : 'neutral');
  const offline = computed(() => !runs.data && isDisconnected(runs.error));
  const filterable = computed(() => (runs.data ? runs.data.length > 0 : !runs.error));
  const rowsOrLoading = computed(() => (runs.data ? shown.get().length > 0 : !runs.error));
  const phone = new MediaQuery(media.phone, false);

  const compareButton = (why: () => string | undefined) => (
    <Button
      variant={comparing.get() ? 'primary' : 'secondary'}
      icon={GitCompare}
      disabled={!!why()}
      aria-describedby={why()}
      href={href(`/runs/compare?ids=${selected.get().join(',')}`)}
    >
      Compare{selected.get().length ? <span class="num count">{selected.get().length}</span> : null}
    </Button>
  );

  return (
    <>
      <Page
        title="Runs"
        sub={facts.get() ? () => <span class="num">{facts.get()!.join(' · ')}</span> : undefined}
        subPhone={facts.get() ? () => <span class="num">{facts.get()!.slice(0, 2).join(' · ')}</span> : undefined}
        actions={() => (
          <>
            {runs.data?.length !== 0 ? (
              <>
                <span class="compare">
                  {runs.data && !offline.get() ? <span class="cmp-hint" role="status" data-gate-why>{compareHint(selected.get().length)}</span> : null}
                  {selected.get().length > 0 ? <Button variant="ghost" size="sm" onclick={clearSelection} aria-label="Clear selection">Clear</Button> : null}
                  <Gate reason={offline.get() ? OFFLINE_REASON : compareReason(selected.get().length)}>{compareButton}</Gate>
                </span>
                <Gate reason={offline.get() ? OFFLINE_REASON : null}>
                  {(why) => (
                    <Button variant={comparing.get() ? 'secondary' : 'primary'} icon={Plus} disabled={!!why()} aria-describedby={why()} href={firstStepHref(noDatasets.get())}>
                      {firstStepLabel(noDatasets.get())}
                    </Button>
                  )}
                </Gate>
              </>
            ) : null}
          </>
        )}
      >
        <div class="list-toolbar">
          <div class="lt-filter">
            <Segmented
              label="Filter runs by status"
              bind:value={filter}
              disabled={!filterable.get()}
              options={FILTERS.map((f) => ({ ...f, meta: runs.data?.length ? String(count(f.value)) : undefined }))}
            />
          </div>{' '}
          {runs.data?.length && !offline.get() ? <span class="tool-hint" role="status" data-gate-why>{compareHint(selected.get().length)}</span> : null}{' '}
          <div class="lt-search">
            <Input type="search" icon={Search} bind:value={query} bind:el={searchEl} placeholder="Filter by name, model or dataset" aria-label="Filter runs" disabled={!filterable.get()} />
          </div>
        </div>{' '}
        <Panel pad="none">
          {phone.current && rowsOrLoading.get() ? (
            <RunRows
              runs={shown.get()}
              loading={!runs.data && !runs.error}
              selected={selected.get()}
              toggle={toggle}
              choosing={choosing.get()}
              onpick={() => picking.set(true)}
              oncancel={() => (picking.set(false), selected.set([]))}
              compare={() => <Gate reason={offline.get() ? OFFLINE_REASON : compareReason(selected.get().length)}>{compareButton}</Gate>}
              hint={!offline.get() ? compareHint(selected.get().length) : null}
              menuSlot={menuSlot.get()}
              items={rowItems}
              placeOf={placeOf}
              datasetName={datasetName}
              now={now.get()}
            />
          ) : (
            <div class="scroll" class:state={!rowsOrLoading.get()}>
              <table
                class="table runs"
                class:picking={selected.get().length > 0}
                aria-label="Runs"
                aria-busy={!runs.data && !runs.error}
                use:rowNav={{ toggle: (row: HTMLElement) => toggle(row.dataset.id ?? '') }}
              >
                {rowsOrLoading.get() ? (
                  <thead>
                    <tr>
                      <th class="check"><span class="sr-only">Select for comparison</span></th>
                      <th>Run</th>
                      <th class="cq-ctx" style:width="96px">Architecture</th>
                      <th class="cq-ctx" style:width="120px">Dataset</th>
                      <th style:width="112px">Status</th>
                      <SortHeader label="Progress" width="144px" dir={dirOf('progress')} onsort={() => sortBy('progress')} disabled={!runs.data} />
                      <SortHeader label="Best mAP50-95" align="right" width="128px" dir={dirOf('map')} onsort={() => sortBy('map')} disabled={!runs.data} />
                      <th class="cq-trend" style:width="120px">Trend</th>
                      <SortHeader label="Duration" align="right" width="96px" class="cq-dur" dir={dirOf('duration')} onsort={() => sortBy('duration')} disabled={!runs.data} />
                      <SortHeader label="Created" align="right" width="104px" class="cq-created" dir={dirOf('created')} onsort={() => sortBy('created')} disabled={!runs.data} />
                      <th class="act" style:width="40px"><span class="sr-only">Actions</span></th>
                    </tr>
                  </thead>
                ) : null}
                <tbody>
                  {runs.error && !runs.data ? (
                    <TableState cols={COLS}><ErrorState error={runs.error} retry={() => runs.refresh()} title="Could not load runs" /></TableState>
                  ) : !runs.data ? (
                    <For each={[0, 1, 2, 3, 4]} key={(i) => i}>
                      {() => (
                        <tr aria-hidden="true">
                          {SKELETON_CELLS.map((cell) => (
                            <td class={cell.cls}>
                              {cell.prog ? (
                                <div class="prog"><Skeleton h="2px" /><span><Skeleton w="48px" h="10px" /></span></div>
                              ) : cell.w ? (
                                <Skeleton w={cell.w} h="12px" />
                              ) : null}
                            </td>
                          ))}
                        </tr>
                      )}
                    </For>
                  ) : runs.data.length === 0 ? (
                    <TableState cols={COLS}>
                      <EmptyState
                        icon={Activity}
                        title="No runs yet"
                        description={
                          noDatasets.get()
                            ? 'Training needs a dataset first: add a YOLO or COCO folder, or generate a sample set.'
                            : 'Start one to watch its loss, mAP and samples stream in live.'
                        }
                        actions={() => <FirstStepAction noDatasets={noDatasets.get()} primary />}
                      />
                    </TableState>
                  ) : shown.get().length === 0 ? (
                    <TableState cols={COLS}>
                      <EmptyState
                        icon={Search}
                        title="No runs match"
                        description={emptySummary.get()}
                        actions={() => <Button size="sm" onclick={clearFilters}>Clear filters</Button>}
                      />
                    </TableState>
                  ) : (
                    <For each={shown.get()} key={(r) => r.id}>
                      {(r) => {
                        const on = () => selected.get().includes(r().id);
                        const capped = () => !on() && selected.get().length >= COMPARE_MAX;
                        const from = computed(() => origin(r().config.weights, modelById.get()));
                        const items = computed(() => rowItems(r()));
                        return (
                          <tr class="link" class:on={on()} data-row data-id={r().id} aria-label={r().name} onclick={() => router.go(`/runs/${r().id}`)}>
                            <td class="check" onclick={(e) => e.stopPropagation()}>
                              <label class="hit" use:tooltip={capped() ? COMPARE_CAP_TIP : null}>
                                <input type="checkbox" checked={on()} disabled={capped()} aria-label={`Select ${r().name} for comparison`} onchange={() => toggle(r().id)} />
                              </label>
                            </td>
                            <td class="lead">
                              <a class="name" href={href(`/runs/${r().id}`)} title={r().name} onclick={(e) => e.stopPropagation()}>{r().name}</a>{' '}
                              <span class="sub ctx">
                                <Meta>
                                  <span class="truncate" title={datasetName(r())}>{datasetName(r())}</span>
                                  <Ident value={r().config.arch} />
                                  <span>from <Lineage origin={from.get()} link={false} scratch="scratch" /></span>
                                </Meta>
                              </span>
                            </td>
                            <td class="cq-ctx muted" title={startedFrom(from.get())}><Ident value={r().config.arch} /></td>
                            <td class="cq-ctx muted"><span class="cell-cut" title={datasetName(r())}>{datasetName(r())}</span></td>
                            <td use:tooltip={failureCause(r())}><StatusBadge run={r()} plain /></td>
                            <td>
                              {placeOf(r()) !== null ? (
                                <span class="prog place">{queuePlace(placeOf(r()) ?? 0)}</span>
                              ) : (
                                <div class="prog">
                                  <Progress value={runProgress(r())} size="xs" tone={tone(r())} label={`${r().name} progress`} />{' '}
                                  <span class="num muted">{`${r().epoch} / ${r().epochs}`}</span>
                                </div>
                              )}
                            </td>
                            <td class="r num best" title={r().best ? `Best at epoch ${r().best!.epoch}` : undefined}>
                              {r().best ? metric(r().best!.map50_95) : <NoValue />}
                            </td>
                            <td class="cq-trend"><RunSpark run={r()} width={96} /></td>
                            <td class="r num muted cq-dur">{trainingSeconds(r(), now.get()) === null ? <NoValue /> : duration(trainingSeconds(r(), now.get()))}</td>
                            <td class="r muted cq-created">
                              <time datetime={r().created} title={exactTime(r().created)}>{ago(r().created, now.get())}</time>
                            </td>
                            <td class="act" onclick={(e) => e.stopPropagation()}>
                              {items.get().length ? <Menu label={`${placeOf(r()) !== null ? 'Queue actions' : 'Actions'} for ${r().name}`} items={items.get()} variant="ghost" fixed /> : null}
                            </td>
                          </tr>
                        );
                      }}
                    </For>
                  )}
                </tbody>
              </table>
            </div>
          )}
        </Panel>{' '}
        {runs.data && shown.get().length < runs.data.length ? (
          <p class="list-foot num">{shown.get().length} of {runs.data.length} {runs.data.length === 1 ? 'run' : 'runs'}</p>
        ) : null}
        <p class="sr-only" role="status" aria-live="polite" data-filter-status>{filterStatus.get()}</p>
        <p class="sr-only" role="status" aria-live="polite" data-live-note>{liveNote.get()}</p>
      </Page>{' '}
      <RemoveQueuedDialog run={removing.get()} onclose={() => removing.set(null)} onremoved={() => void runs.refresh()} />{' '}
      <StopRun run={stopping.get()} onclose={() => stopping.set(null)} onstopped={() => void runs.refresh()} />
      <DeleteRun
        run={deleting.get()}
        onclose={() => deleting.set(null)}
        ondeleted={(r) => {
          selected.set(selected.peek().filter((id) => id !== r.id));
          void runs.refresh();
        }}
      />
    </>
  );
}

css`
  .count { font-weight: var(--weight-regular); }
  .compare { display: contents; }
  .cmp-hint, .tool-hint { font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); }
  .cmp-hint { align-self: center; white-space: nowrap; }
  .tool-hint { display: none; }
  @media (min-width: 768px) and (max-width: 1023px) {
    .cmp-hint { display: none; }
    .tool-hint { display: block; margin-left: auto; white-space: nowrap; }
  }
  .scroll { overflow-x: auto; container-type: inline-size; }
  .runs .check { position: relative; width: 32px; min-width: 32px; padding: 0; }
  .runs :is(th, td):nth-child(2) { padding-left: var(--space-2); }
  .hit { position: absolute; inset: 0; display: flex; align-items: center; padding-left: var(--space-3); cursor: pointer; }
  .hit:has(> input:disabled) { cursor: not-allowed; }
  input[type='checkbox'] { width: 14px; height: 14px; margin: 0; accent-color: var(--text-primary); cursor: pointer; }
  input[type='checkbox']:disabled { cursor: not-allowed; pointer-events: none; }
  .runs .check input { opacity: 0; transition: opacity var(--dur-fast) var(--ease-standard); }
  .runs tbody tr:is(:hover, :focus-within, .on) .check input,
  .runs.picking .check input,
  .runs .check input:focus-visible { opacity: 1; }
  @media (pointer: coarse) {
    .runs .check { width: 44px; }
    .runs .check input { opacity: 1; }
    .hit { position: static; min-height: 48px; }
    input[type='checkbox'] { width: 20px; height: 20px; }
    .runs td { height: 48px; }
  }
  .runs { table-layout: fixed; }
  .name { display: block; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .cell-cut { display: block; overflow: hidden; text-overflow: ellipsis; }
  .prog { display: flex; align-items: center; gap: var(--space-3); width: 120px; }
  .prog span { flex-shrink: 0; min-width: 56px; text-align: right; }
  .best { color: var(--text-primary); font-weight: var(--weight-medium); }
  .place { font-size: var(--type-sm-size); color: var(--text-secondary); }
  .runs .act { width: 40px; padding: 0 var(--space-2) 0 0; text-align: right; }
  .ctx { display: none; }
  @container (max-width: 1139px) { .runs :global(.cq-trend) { display: none; } }
  @container (max-width: 1023px) { .runs :global(.cq-dur) { display: none; } }
  @container (max-width: 927px) { .runs :global(.cq-created) { display: none; } }
  @container (max-width: 831px) {
    .runs :global(.cq-ctx) { display: none; }
    .ctx { display: block; }
    .runs td { height: 48px; }
  }
  @media (max-width: 767px) {
    .scroll:not(.state), .compare { display: none; }
  }
`;
