// Runs list (`#/runs`): URL-synced filter/search/sort/compare selection, phone stacked rows, queue controls, Stop, and Delete.
import Activity from '$icons/activity';
import Box from '$icons/box';
import CircleStop from '$icons/circle-stop';
import GitCompare from '$icons/git-compare-arrows';
import Plus from '$icons/plus';
import RefreshCwOff from '$icons/refresh-cw-off';
import ScanSearch from '$icons/scan-search';
import Search from '$icons/search';
import Trash from '$icons/trash-2';
import X from '$icons/x';
import { computed, css, effect, For, MediaQuery, onCleanup, signal, untrack } from 'fw';
import { ApiError } from '$lib/api/client';
import { asOf } from '$lib/api/freshness';
import { hub } from '$lib/api/index';
import { modelsResource } from '$lib/api/models';
import { runProgress, trainingSeconds, workerSilent } from '$lib/api/progress';
import { hasFeature, queuePlace, withQueueMove } from '$lib/api/queue';
import { Resource } from '$lib/api/resource';
import { raceAbort } from '$lib/api/share';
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
import StatusBadge, { statusWord } from '$lib/ui/StatusBadge';
import TableState from '$lib/ui/TableState';
import { tooltip } from '$lib/ui/tooltip';
import FirstStepAction, { firstStepHref, firstStepLabel, noDatasetsYet, refreshOnDatasetChange } from './firstStep';
import { followNewDatasets } from './overview/newDatasets';
import { exactTime, focusInput, tickingNow, useAnnounce, useFilterStatus, useSyncedList } from './routeUi';
import Callout from './run/Callout';
import { moveQueued, queueItems, REMOVE_LABEL } from './run/queueState';
import { ACTIVE } from './run/runModel';
import StopRun, { DeleteRun, RemoveQueuedDialog } from './run/StopRun';
import {
  COMPARE_CAP_TIP, COMPARE_MAX, compareHint, compareReason, emptyFilterSummary, groups,
  leftForRun, readState, returnQuery, sortRuns, writeState, type Filter, type SortKey,
} from './runs/listState';

const COLS = 11;
const SKELETON_ROWS = [0, 1, 2, 3, 4];
const FILTERS: Array<{ value: Filter; label: string }> = [
  { value: 'all', label: 'All' }, { value: 'active', label: 'Active' },
  { value: 'completed', label: 'Finished' }, { value: 'failed', label: 'Failed' },
];
const SKELETON_CELLS: Array<{ cls?: string; w?: string; prog?: boolean }> = [
  { cls: 'check' }, { cls: 'lead', w: '112px' }, { cls: 'cq-ctx', w: '48px' }, { cls: 'cq-ctx', w: '72px' },
  { w: '72px' }, { prog: true }, { cls: 'r', w: '48px' }, { cls: 'cq-trend', w: '96px' },
  { cls: 'r cq-dur', w: '48px' }, { cls: 'r cq-created', w: '56px' }, { cls: 'act' },
];

// A pending read blocks subsequent polls. Bound this page's wait even when a shared
// request outlives our subscription, and report timeout as a failure, not cancellation.
async function fetchRuns(signal: AbortSignal) {
  const deadline = new AbortController();
  const read = AbortSignal.any([signal, deadline.signal]);
  const timer = setTimeout(() => deadline.abort(), 10_000);
  try {
    return await raceAbort(hub.api.runs(read), read);
  } catch (error) {
    if (deadline.signal.aborted) throw new ApiError(0, 'timeout', 'The run list took too long to load.', null, 'GET /api/runs');
    throw error;
  } finally {
    clearTimeout(timer);
  }
}

export default function Runs() {
  setCrumbs({ label: 'Runs' });
  ownCreateAction();

  const runs = new Resource(fetchRuns, { poll: 3000, startFrom: () => watched.source });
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
      r, req,
      () => {
        const list = runs.data, optimistic = list ? withQueueMove(list, r.id, req) : null;
        if (optimistic) runs.set(optimistic);
        return () => { if (mounted && hub.epoch === epoch) list && runs.data === optimistic ? runs.set(list) : void runs.refresh(); };
      },
      () => mounted && hub.epoch === epoch && void runs.refresh(),
      training.get(),
    ).then((done) => done && mounted && hub.epoch === epoch && void runs.refresh());
  }

  const deleting = signal<Run | null>(null), stopping = signal<Run | null>(null), removing = signal<Run | null>(null);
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
      ? [{ label: 'Open model', icon: Box, href: href(`/models/${r.model_id}`) }, { label: 'Try in Playground', icon: ScanSearch, href: href(`/playground?model=${r.model_id}`) }]
      : [];
    out.push({ label: 'Delete run', icon: Trash, danger: true, onclick: () => deleting.set(r) });
    return out;
  };

  // URL-synced filter, search, sort, and Compare selection state.
  const { filter, q: query, sort: sortKey, dir: sortDir, sel: selected } = useSyncedList({
    routeName: 'runs', path: '/runs', childRoute: 'run', read: readState, write: writeState, leave: leftForRun, restore: returnQuery,
  });
  effect(() => {
    const ids = runs.data?.map((r) => r.id);
    if (!ids) return;
    const sel = untrack(() => selected.get());
    if (sel.some((id) => !ids.includes(id))) selected.set(sel.filter((id) => ids.includes(id)));
  });

  const sortBy = (k: SortKey) => (sortKey.peek() === k ? sortDir.set(sortDir.peek() === 'asc' ? 'desc' : 'asc') : (sortKey.set(k), sortDir.set('desc')));
  const dirOf = (k: SortKey) => (sortKey.get() === k ? sortDir.get() : null);
  const now = tickingNow();
  // A health probe can restore connectivity while the replacement list is still pending.
  // Only a successful Runs read advances committedSeq, even when the rows are unchanged.
  const offlineCommit = signal<number | null>(null);
  effect(() => { if (hub.offline) offlineCommit.set(runs.committedSeq); });
  const heldSince = computed(() => runs.stale !== undefined || offlineCommit.get() === runs.committedSeq ? runs.updated : null);
  // Creation and snapshot ages keep ticking. Training time advances only on a fresh list.
  const trainingNow = computed(() => heldSince.get() ?? Math.max(now.get(), runs.updated ?? 0));
  const heldLabel = (r: Run) => heldSince.get() !== null && ACTIVE.includes(r.status) ? `Last known: ${statusWord(r)}` : undefined;
  const phoneStatus = (r: Run) => {
    const place = placeOf(r);
    if (place === null) return heldLabel(r) ?? statusWord(r);
    return heldSince.get() !== null ? `Last known: ${queuePlace(place)}` : queuePlace(place);
  };
  const progressHeld = (r: Run) => heldSince.get() !== null || workerSilent(r);
  const picking = signal(false), choosing = computed(() => picking.get() || selected.get().length > 0);
  const searchEl = signal<HTMLInputElement | undefined>(undefined);
  const { liveNote, announce } = useAnnounce();
  function clearFilters() { filter.set('all'); query.set(''); announce('Cleared run filters.'); focusInput(searchEl, () => mounted); }
  function clearSelection() {
    picking.set(false); selected.set([]);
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
    const allowed = groups[filter.get()], q = query.get().trim().toLowerCase();
    return (runs.data ?? []).filter((r) => allowed.includes(r.status) && (!q || `${r.name} ${r.config.arch} ${datasetName(r)} ${r.id}`.toLowerCase().includes(q)));
  });
  const shown = computed(() => {
    const list = filtered.get(), key = sortKey.get();
    return sortRuns(list, key, sortDir.get(), key === 'duration' && list.some((r) => !!r.started && !r.finished) ? trainingNow.get() : 0);
  });
  const emptySummary = computed(() => emptyFilterSummary({ filter: filter.get(), q: query.get() }));
  const filterStatus = useFilterStatus({
    isFiltered: () => filter.get() !== 'all' || query.get().trim().length > 0,
    total: () => runs.data?.length, shown: () => shown.get().length, one: 'run', many: 'runs', requireNonEmpty: true,
  });
  const comparing = computed(() => selected.get().length >= 2);
  const menuSlot = computed(() => shown.get().some((r) => rowItems(r).length > 0));
  const staticTrained = computed(() => (runs.data ?? []).reduce((s, r) => s + (r.started && r.finished ? (trainingSeconds(r, 0) ?? 0) : 0), 0));
  const trained = computed(() => {
    const live = liveDurationRuns.get();
    return live.length ? live.reduce((s, r) => s + (trainingSeconds(r, trainingNow.get()) ?? 0), staticTrained.get()) : staticTrained.get();
  });
  const facts = computed<string[] | null>(() => {
    const all = runs.data;
    if (!all?.length) return null;
    const n = (k: number, one: string, many = `${one}s`) => `${k.toLocaleString('en-US')} ${k === 1 ? one : many}`;
    return [n(all.length, 'run'), count('active') ? `${count('active')} active` : '', count('failed') ? `${count('failed')} failed` : '', trained.get() > 0 ? `${duration(trained.get())} of training` : ''].filter(Boolean);
  });

  const toggle = (id: string) => {
    if (!id) return;
    const cur = selected.get();
    selected.set(cur.includes(id) ? cur.filter((x) => x !== id) : cur.length >= COMPARE_MAX ? cur : [...cur, id]);
  };
  const startedFrom = (f: Origin) => (f.kind === 'scratch' ? FROM_SCRATCH : `From ${f.kind === 'file' ? f.path : f.label}`);
  const offline = computed(() => !runs.data && isDisconnected(runs.error));
  const filterable = computed(() => (runs.data ? runs.data.length > 0 : !runs.error));
  const rowsOrLoading = computed(() => (runs.data ? shown.get().length > 0 : !runs.error));
  const phone = new MediaQuery(media.phone, false);
  const menuLabel = (r: Run) => `${placeOf(r) !== null ? 'Queue actions' : 'Actions'} for ${r.name}`;
  const rowCheck = (r: () => Run, cls: string) => {
    const on = () => selected.get().includes(r().id), capped = () => !on() && selected.get().length >= COMPARE_MAX;
    return (
      <label class={cls} use:tooltip={capped() ? COMPARE_CAP_TIP : null}>
        <input type="checkbox" checked={on()} disabled={capped()} aria-label={`Select ${r().name} for comparison`} onchange={() => toggle(r().id)} />
      </label>
    );
  };
  const compareGate = () => (
    <Gate reason={offline.get() ? OFFLINE_REASON : compareReason(selected.get().length)}>
      {(why) => (
        <Button variant={comparing.get() ? 'primary' : 'secondary'} icon={GitCompare} disabled={!!why()} aria-describedby={why()} href={href(`/runs/compare?ids=${selected.get().join(',')}`)}>
          Compare{selected.get().length ? <span class="num count">{selected.get().length}</span> : null}
        </Button>
      )}
    </Gate>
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
                  {compareGate()}
                </span>
                <Gate reason={offline.get() ? OFFLINE_REASON : null}>
                  {(why) => <Button variant={comparing.get() ? 'secondary' : 'primary'} icon={Plus} disabled={!!why()} aria-describedby={why()} href={firstStepHref(noDatasets.get())}>{firstStepLabel(noDatasets.get())}</Button>}
                </Gate>
              </>
            ) : null}
          </>
        )}
      >
        {heldSince.get() !== null ? (
          <Callout tone="warning" icon={RefreshCwOff} title="Runs not refreshing" actions={() => <Button size="sm" onclick={() => void runs.refresh()}>Retry</Button>}>
            {`Last updated ${asOf(heldSince.get()!, now.get())}.`}
          </Callout>
        ) : null}{' '}
        <div class="list-toolbar">
          <div class="lt-filter">
            <Segmented label="Filter runs by status" bind:value={filter} disabled={!filterable.get()} options={FILTERS.map((f) => ({ ...f, meta: runs.data?.length ? String(count(f.value)) : undefined }))} />
          </div>{' '}
          {runs.data?.length && !offline.get() ? <span class="tool-hint" role="status" data-gate-why>{compareHint(selected.get().length)}</span> : null}{' '}
          <div class="lt-search">
            <Input type="search" icon={Search} bind:value={query} bind:el={searchEl} placeholder="Filter by name, model or dataset" aria-label="Filter runs" disabled={!filterable.get()} />
          </div>
        </div>{' '}
        <Panel pad="none">
          {phone.current && rowsOrLoading.get() ? (
            shown.get().length ? (
              <>
                <div class="rows-head" class:slot={menuSlot.get() && !choosing.get()}>
                  {choosing.get() ? (
                    <><Button variant="ghost" onclick={() => (picking.set(false), selected.set([]))}>Cancel</Button>{' '}{compareGate()}</>
                  ) : (
                    <Button variant="ghost" icon={GitCompare} onclick={() => picking.set(true)}>Select to compare</Button>
                  )}{' '}
                  <span class="col" aria-hidden="true">Best mAP50-95</span>
                </div>{' '}
                {choosing.get() && !offline.get() ? <p class="rows-hint" role="status" data-gate-why>{compareHint(selected.get().length)}</p> : null}{' '}
                <ul class="rows" class:choosing={choosing.get()}>
                  <For each={shown.get()} key={(r) => r.id}>
                    {(r) => {
                      const on = () => selected.get().includes(r().id), cause = () => failureCause(r()), items = computed(() => rowItems(r()));
                      return (
                        <li class:on={on()}>
                          {rowCheck(r, 'r-check')}{' '}
                          <a class="r-main" href={href(`/runs/${r().id}`)}>
                            <span class="r-text">
                              <span class="r-name"><StatusBadge run={r()} lastKnown={heldLabel(r())} plain dotOnly /><span class="name truncate" title={r().name}>{r().name}</span></span>{' '}
                              {cause() ? <span class="r-cause" data-fact>{cause()}</span> : null}{' '}
                              <span class="r-meta num">
                                <Meta>
                                  {!cause() ? <span>{phoneStatus(r())}</span> : null}
                                  <span>{r().epoch} / {r().epochs}</span>
                                  {!choosing.get() ? <span class="truncate" title={datasetName(r())}>{datasetName(r())}</span> : null}
                                </Meta>
                              </span>
                            </span>{' '}
                            <span class="r-end">
                              <span class="r-val num">{r().best ? metric(r().best!.map50_95) : <NoValue />}</span>
                              <time class="r-age" datetime={r().created} title={exactTime(r().created)}>{ago(r().created, now.get())}</time>
                            </span>
                          </a>{' '}
                          {!choosing.get() && menuSlot.get() ? <span class="r-menu">{items.get().length ? <Menu label={menuLabel(r())} items={items.get()} variant="ghost" fixed /> : null}</span> : null}{' '}
                          {r().status === 'running' ? <span class="r-prog" class:held={progressHeld(r())} aria-hidden="true" style:transform={`scaleX(${runProgress(r())})`}></span> : null}
                        </li>
                      );
                    }}
                  </For>
                </ul>
              </>
            ) : !runs.data && !runs.error ? (
              <ul class="rows sk" aria-hidden="true">
                <For each={SKELETON_ROWS} key={(i) => i}>
                  {() => <li><span class="r-main"><span class="r-text"><Skeleton w="55%" h="14px" /><Skeleton w="75%" h="10px" /></span>{' '}<span class="r-end"><Skeleton w="40px" h="14px" /></span></span></li>}
                </For>
              </ul>
            ) : null
          ) : (
            <div class="scroll" class:state={!rowsOrLoading.get()}>
              <table class="table runs" class:picking={selected.get().length > 0} aria-label="Runs" aria-busy={!runs.data && !runs.error} use:rowNav={{ toggle: (row: HTMLElement) => toggle(row.dataset.id ?? '') }}>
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
                    <For each={SKELETON_ROWS} key={(i) => i}>
                      {() => (
                        <tr aria-hidden="true">
                          {SKELETON_CELLS.map((c) => <td class={c.cls}>{c.prog ? <div class="prog"><Skeleton h="2px" /><span><Skeleton w="48px" h="10px" /></span></div> : c.w ? <Skeleton w={c.w} h="12px" /> : null}</td>)}
                        </tr>
                      )}
                    </For>
                  ) : runs.data.length === 0 ? (
                    <TableState cols={COLS}>
                      <EmptyState
                        icon={Activity} title="No runs yet"
                        description={noDatasets.get() ? 'Training needs a dataset first: add a YOLO or COCO folder, or generate a sample set.' : 'Start one to watch its loss, mAP and samples stream in live.'}
                        actions={() => <FirstStepAction noDatasets={noDatasets.get()} primary />}
                      />
                    </TableState>
                  ) : shown.get().length === 0 ? (
                    <TableState cols={COLS}>
                      <EmptyState icon={Search} title="No runs match" description={emptySummary.get()} actions={() => <Button size="sm" onclick={clearFilters}>Clear filters</Button>} />
                    </TableState>
                  ) : (
                    <For each={shown.get()} key={(r) => r.id}>
                      {(r) => {
                        const on = () => selected.get().includes(r().id), from = computed(() => origin(r().config.weights, modelById.get())), items = computed(() => rowItems(r()));
                        const elapsed = computed(() => trainingSeconds(r(), r().started && !r().finished ? trainingNow.get() : 0));
                        return (
                          <tr class="link" class:on={on()} data-row data-id={r().id} aria-label={r().name} onclick={() => router.go(`/runs/${r().id}`)}>
                            <td class="check" onclick={(e) => e.stopPropagation()}>{rowCheck(r, 'hit')}</td>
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
                            <td class:held-status={!!heldLabel(r())} use:tooltip={failureCause(r())}><StatusBadge run={r()} lastKnown={heldLabel(r())} plain /></td>
                            <td>
                              {placeOf(r()) !== null ? (
                                <span class="prog place">{queuePlace(placeOf(r()) ?? 0)}</span>
                              ) : (
                                <div class="prog">
                                  <Progress value={runProgress(r())} size="xs" tone={r().status === 'running' && !progressHeld(r()) ? 'accent' : 'neutral'} label={`${r().name} progress`} />{' '}
                                  <span class="num muted">{`${r().epoch} / ${r().epochs}`}</span>
                                </div>
                              )}
                            </td>
                            <td class="r num best" title={r().best ? `Best at epoch ${r().best!.epoch}` : undefined}>{r().best ? metric(r().best!.map50_95) : <NoValue />}</td>
                            <td class="cq-trend"><RunSpark run={r()} held={progressHeld(r())} width={96} /></td>
                            <td class="r num muted cq-dur">{elapsed.get() === null ? <NoValue /> : duration(elapsed.get())}</td>
                            <td class="r muted cq-created"><time datetime={r().created} title={exactTime(r().created)}>{ago(r().created, now.get())}</time></td>
                            <td class="act" onclick={(e) => e.stopPropagation()}>{items.get().length ? <Menu label={menuLabel(r())} items={items.get()} variant="ghost" fixed /> : null}</td>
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
        {runs.data && shown.get().length < runs.data.length ? <p class="list-foot num">{shown.get().length} of {runs.data.length} {runs.data.length === 1 ? 'run' : 'runs'}</p> : null}
        <p class="sr-only" role="status" aria-live="polite" data-filter-status>{filterStatus.get()}</p>
        <p class="sr-only" role="status" aria-live="polite" data-live-note>{liveNote.get()}</p>
      </Page>{' '}
      <RemoveQueuedDialog run={removing.get()} onclose={() => removing.set(null)} onremoved={() => void runs.refresh()} />{' '}
      <StopRun run={stopping.get()} onclose={() => stopping.set(null)} onstopped={() => void runs.refresh()} />
      <DeleteRun run={deleting.get()} onclose={() => deleting.set(null)} ondeleted={(r) => { selected.set(selected.peek().filter((id) => id !== r.id)); void runs.refresh(); }} />
    </>
  );
}

css`
  .count { font-weight: var(--weight-regular); }
  .compare { display: contents; }
  .cmp-hint, .tool-hint, .rows-hint { font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); }
  .cmp-hint { align-self: center; white-space: nowrap; }
  .tool-hint, .rows, .rows-head, .rows-hint, .ctx { display: none; }
  @media (min-width: 768px) and (max-width: 1023px) { .cmp-hint { display: none; } .tool-hint { display: block; margin-left: auto; white-space: nowrap; } }
  .scroll { overflow-x: auto; container-type: inline-size; }
  .runs { table-layout: fixed; }
  .runs .check { position: relative; width: 32px; min-width: 32px; padding: 0; }
  .runs :is(th, td):nth-child(2) { padding-left: var(--space-2); }
  .hit { position: absolute; inset: 0; display: flex; align-items: center; padding-left: var(--space-3); cursor: pointer; }
  .hit:has(> input:disabled), .r-check:has(> input:disabled) { cursor: not-allowed; }
  .runs input[type='checkbox'] { width: 16px; height: 16px; margin: 0; accent-color: var(--accent-solid); cursor: pointer; }
  .runs input[type='checkbox']:disabled { cursor: not-allowed; pointer-events: none; }
  .runs .check input { opacity: 0.7; transition: opacity var(--dur-fast) var(--ease-standard); }
  .runs tbody tr:is(:hover, :focus-within, .on) .check input,
  .runs.picking .check input,
  .runs .check input:focus-visible { opacity: 1; }
  @media (pointer: coarse) {
    .runs .check { width: 44px; } .runs .check input { opacity: 1; }
    .hit { position: static; min-height: 48px; } .runs input[type='checkbox'] { width: 20px; height: 20px; } .runs td { height: 48px; }
  }
  .runs .held-status { font-size: var(--type-sm-size); line-height: var(--type-sm-line); padding-right: var(--space-1); }
  .runs .name { display: block; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .cell-cut { display: block; overflow: hidden; text-overflow: ellipsis; }
  .prog { display: flex; align-items: center; gap: var(--space-3); width: 120px; }
  .prog span { flex-shrink: 0; min-width: 56px; text-align: right; }
  .best { color: var(--text-primary); font-weight: var(--weight-medium); }
  .place { font-size: var(--type-sm-size); color: var(--text-secondary); }
  .runs .act { width: 40px; padding: 0 var(--space-2) 0 0; text-align: right; }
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
    .rows { display: block; }
    .rows-head { display: flex; flex-wrap: wrap; align-items: center; gap: var(--space-2); min-height: 48px; padding: var(--space-2) var(--space-4) var(--space-2) var(--space-1); font-size: var(--type-sm-size); color: var(--text-tertiary); border-bottom: 1px solid var(--line-subtle); }
    .rows-head > :global(.gate) { flex-shrink: 0; }
    .rows-head:has(+ .rows-hint) { border-bottom: 0; }
    .rows-head.slot { padding-right: calc(var(--space-4) + 40px); }
    .rows-hint { display: block; padding: 0 var(--space-4) var(--space-3); border-bottom: 1px solid var(--line-subtle); }
    .col { margin-left: auto; white-space: nowrap; }
    .rows li { position: relative; display: flex; align-items: center; min-height: 56px; padding-right: var(--space-4); border-bottom: 1px solid var(--line-subtle); }
    .rows li:last-child { border-bottom: 0; }
    .rows li.on { background: var(--bg-active); box-shadow: var(--select-bar); }
    .rows:not(.choosing) .r-check { display: none; }
    .rows:not(.choosing) li { padding-left: var(--space-4); }
    .r-menu { flex-shrink: 0; display: flex; justify-content: flex-end; width: 32px; margin-left: var(--space-2); }
    .r-check { display: grid; place-items: center; flex-shrink: 0; width: 44px; height: 56px; }
    .r-check input[type='checkbox'] { -webkit-appearance: none; appearance: none; position: relative; width: 44px; height: 44px; margin: 0; border-radius: var(--radius-sm); cursor: pointer; }
    .r-check input[type='checkbox']::before { content: ''; position: absolute; inset: 12px; border-radius: 4px; background: var(--bg-raised); box-shadow: inset 0 0 0 1.5px var(--line-control); }
    .r-check input[type='checkbox']:checked::before { background: var(--text-primary); box-shadow: none; }
    .r-check input[type='checkbox']:checked::after { content: ''; position: absolute; left: 50%; top: 50%; width: 6px; height: 12px; border: solid var(--text-inverse); border-width: 0 2px 2px 0; transform: translate(-50%, -60%) rotate(45deg); }
    .r-check input[type='checkbox']:disabled { cursor: not-allowed; pointer-events: none; }
    .r-check input[type='checkbox']:disabled::before { background: transparent; box-shadow: inset 0 0 0 1.5px color-mix(in srgb, var(--line-control) 50%, transparent); }
    .r-check input[type='checkbox']:focus-visible { outline: none; }
    .r-check input[type='checkbox']:focus-visible::before { outline: var(--size-focus-ring) solid var(--focus); outline-offset: var(--size-focus-offset); }
    .r-main { flex: 1; min-width: 0; display: flex; align-items: center; gap: var(--space-3); min-height: 56px; padding-block: var(--space-2); }
    .r-text { flex: 1; min-width: 0; display: grid; grid-template-columns: minmax(0, 1fr); gap: 2px; }
    .r-name { display: flex; align-items: center; gap: var(--space-2); min-width: 0; }
    .r-name .name, .r-val { min-width: 0; font-weight: var(--weight-medium); }
    .r-meta, .r-cause { font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-tertiary); }
    .r-cause { color: var(--text-secondary); }
    .r-age { font-size: var(--type-sm-size); color: var(--text-tertiary); }
    .sk .r-text { gap: var(--space-2); }
    .r-end { flex-shrink: 0; display: grid; justify-items: end; gap: 2px; }
    .r-prog.held { background: var(--text-tertiary); }
    .r-prog { position: absolute; left: 0; right: 0; bottom: -1px; height: 2px; transform-origin: left; background: var(--accent-line); }
  }
`;
