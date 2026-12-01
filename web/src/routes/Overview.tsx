// Overview (`#/`): live run, activity, recent runs, best models, datasets, and first-run onboarding.
import Activity from '$icons/activity';
import ArrowRight from '$icons/arrow-right';
import Images from '$icons/images';
import Plus from '$icons/plus';
import RefreshCwOff from '$icons/refresh-cw-off';
import WifiOff from '$icons/wifi-off';
import { computed, css, effect, For, Key, onCleanup, signal, tick } from 'fw';
import { readDatasets } from '$lib/api/datasetReads';
import { asOf, Now } from '$lib/api/freshness';
import { hub } from '$lib/api/index';
import { modelsResource } from '$lib/api/models';
import { hasFeature } from '$lib/api/queue';
import { Resource } from '$lib/api/resource';
import type { Dataset, Run, SystemInfo } from '$lib/api/types';
import { count } from '$lib/format';
import { LABEL_FEATURE } from '$lib/label';
import { href } from '$lib/router';
import { runDatasetLabel } from '$lib/runDataset';
import { rankByContext, scoreContext } from '$lib/scoreSummary';
import { setCrumbs } from '$lib/shell/crumbs';
import Page from '$lib/shell/Page';
import { effectiveRuns, noteRunEnded, watched } from '$lib/shell/runList';
import Button from '$lib/ui/Button';
import EmptyState from '$lib/ui/EmptyState';
import ErrorState from '$lib/ui/ErrorState';
import Panel from '$lib/ui/Panel';
import Skeleton from '$lib/ui/Skeleton';
import DatasetCard, { DatasetCardSkeleton } from './datasets/DatasetCard';
import type { ListedDataset } from './datasets/problem';
import FirstStepAction, { refreshOnDatasetChange } from './firstStep';
import AlsoRunning from './overview/AlsoRunning';
import BestModels from './overview/BestModels';
import { bestNote, slotRun, unrankedKinds } from './overview/helpers';
import LiveRunCard from './overview/LiveRunCard';
import { followNewDatasets } from './overview/newDatasets';
import RecentRuns from './overview/RecentRuns';
import Callout from './run/Callout';

const LATER_STEPS = [
  ['2', 'Train', 'Pick a model size; loss, mAP and validation samples stream in live.'],
  ['3', 'Inspect predictions', 'Drop any image into the Playground and tune confidence and IoU instantly.'],
] as const;

function Onboard(props: { system: SystemInfo | undefined; systemError: unknown }) {
  return (
    <section class="onboard" aria-labelledby="onboard-title">
      <div class="ob-head">
        <h2 id="onboard-title">Train your first detector</h2> <p>Three steps from a folder of images to boxes on new ones.</p>
      </div>{' '}
      <ol class="steps">
        <li class="on">
          <span class="n">1</span>{' '}
          <div>
            <b>Add a dataset</b>
            <span>Register a YOLO or COCO folder, or generate a sample set of shapes in seconds.</span>
          </div>{' '}
          <div class="ob-actions">
            <Button variant="primary" icon={Plus} href={href('/datasets?add=folder')}>Add dataset</Button>{' '}
            <Button href={href('/datasets?add=synthetic')}>Generate sample set</Button>
          </div>
          {hasFeature(props.system, LABEL_FEATURE) ? (
            <p class="ob-alt">
              Have images but no labels? <a class="ob-link" href={href('/datasets/label')}>Label them with an agent</a>
            </p>
          ) : !props.system && !props.systemError ? (
            <p class="ob-alt held" aria-hidden="true">
              Have images but no labels? <span class="ob-link">Label them with an agent</span>
            </p>
          ) : null}
        </li>{' '}
        {LATER_STEPS.map(([n, title, desc]) => (
          <>
            <li>
              <span class="n">{n}</span>{' '}
              <div><b>{title}</b><span>{desc}</span></div>
            </li>{' '}
          </>
        ))}
      </ol>
    </section>
  );
}

function DatasetsPanel(props: { datasets: Resource<ListedDataset[]> }) {
  const ds = props.datasets;
  return (
    <Panel
      title="Datasets"
      meta={ds.data ? String(ds.data.length) : undefined}
      pad="none"
      id="datasets"
      actions={() => <Button size="sm" variant="ghost" iconRight={ArrowRight} href={href('/datasets')}>All datasets</Button>}
    >
      {ds.error && !ds.data ? (
        <ErrorState error={ds.error} retry={() => ds.refresh()} title="Could not load datasets" compact />
      ) : !ds.data ? (
        <ul class="cards" aria-busy="true" aria-label="Loading datasets">
          <For each={[0, 1, 2, 3]} key={(i) => i}>{() => <DatasetCardSkeleton compact />}</For>
        </ul>
      ) : ds.data.length === 0 ? (
        <EmptyState
          icon={Images}
          title="No datasets registered"
          description="Register a YOLO or COCO folder, or generate a sample set of shapes."
          actions={() => <Button size="sm" icon={Plus} href={href('/datasets?add=folder')}>Add dataset</Button>}
        />
      ) : (
        <ul class="cards" aria-label="Datasets">
          <For each={ds.data.slice(0, 4)} key={(d) => d.id}>{(d) => <DatasetCard dataset={d()} compact />}</For>
        </ul>
      )}
    </Panel>
  );
}

export default function Overview() {
  setCrumbs({ label: 'Overview' });

  const runs = new Resource((s) => hub.api.runs(s), { poll: 5000, startFrom: () => watched.source });
  const models = modelsResource();
  const datasets = new Resource(readDatasets);
  refreshOnDatasetChange(datasets);
  const system = new Resource((s) => hub.api.system(s));

  const usingWatched = computed(() => !!(watched.runs && (watched.since === null || !runs.data)));
  const runList = computed(() => effectiveRuns(usingWatched.get() ? watched.runs : runs.data, usingWatched.get() ? undefined : runs));
  const runsFailed = computed(() => !!runs.error && !runList.get());
  const live = computed(() => slotRun(runList.get()));
  const recent = computed(() => (runList.get() ?? []).filter((r) => r.id !== live.get()?.id).slice(0, 6));

  const all = [runs, models, datasets];
  const down = computed(() => runsFailed.get() && [models, datasets].every((r) => !!r.error && !r.data));
  const stale = computed(() => !down.get() && all.some((r) => r.stale !== undefined));
  const staleSince = computed(() => Math.min(...all.map((r) => r.updated ?? Infinity)));
  const streamLost = signal<number | null>(null);
  const streaming = computed(() => !!live.get() && streamLost.get() === null);
  const now = new Now(() => stale.get());
  const noDatasets = computed(() => datasets.data?.length === 0);
  const fresh = computed(() => noDatasets.get() && runList.get()?.length === 0 && !!models.data?.every((m) => m.source === 'published'));

  function retryAll() {
    if (hub.mode === 'connecting') return void hub.connect();
    for (const r of all) void r.refresh();
  }

  const dsById = computed(() => new Map<string, Dataset>((datasets.data ?? []).map((d) => [d.id, d])));
  const lookingUp = followNewDatasets(datasets, () => runList.get());
  const dsLabel = (r: Run) =>
    lookingUp(r.config.dataset_id) ? (r.dataset?.name ?? undefined) : runDatasetLabel(r, datasets.data ? dsById.get() : undefined, !!datasets.error);
  const runById = computed(() => new Map<string, Run>((runList.get() ?? []).map((r) => [r.id, r])));

  const ranking = computed(() => {
    const runMap = runById.get();
    const dsMap = dsById.get();
    return rankByContext(models.data ?? [], (m) => scoreContext(m, runMap, dsMap), (m) => m.metrics?.map50_95, (m) => m.created, (m) => m.name);
  });
  const topModels = computed(() => ranking.get().groups.slice(0, 6).map((g) => ({ m: g.items[0]!, ctx: g.ctx })));
  const rankReady = computed(() => !!models.data && (!!runList.get() || !!runs.error) && (!!datasets.data || !!datasets.error));
  const unrankedWhy = computed(() => {
    const failed = [runsFailed.get() && 'runs', !!datasets.error && !datasets.data && 'datasets'].filter(Boolean);
    return failed.length ? `could not load ${failed.join(' and ')}` : 'evaluation split unknown';
  });
  const note = computed(() => {
    const runMap = runById.get();
    const dsMap = dsById.get();
    const kinds = unrankedKinds(ranking.get().unranked.map((m) => scoreContext(m, runMap, dsMap)));
    return bestNote({ more: Math.max(0, ranking.get().groups.length - 6), ...kinds, why: unrankedWhy.get() });
  });
  const facts = computed(() => {
    if (runsFailed.get() && !datasets.data && !models.data) return 'Not connected';
    if (!datasets.data || !models.data || !runList.get()) return null;
    const n = runList.get()!.filter((r) => r.status === 'running' || r.status === 'stopping').length;
    return `${count(datasets.data.length, 'dataset')} · ${count(models.data.length, 'model')} · ${n ? `${count(n, 'run')} training` : 'nothing training'}`;
  });

  const retry = () => <Button size="sm" onclick={retryAll}>Retry</Button>;

  // Preserve keyboard focus across live-slot swaps (run -> next run / idle / error).
  let liveEl: HTMLElement | undefined;
  let focusInLive: 'cta' | 'title' | 'other' | null = null;
  let focusOutGen = 0;
  let alive = true;
  onCleanup(() => (alive = false));
  const onLiveFocusIn = (e: FocusEvent) => {
    if (!(e.target instanceof Element)) return;
    focusOutGen++;
    focusInLive = e.target.closest('.cta') ? 'cta' : e.target.closest('h2') ? 'title' : 'other';
  };
  const onLiveFocusOut = (e: FocusEvent) => {
    if (e.relatedTarget instanceof Node) {
      if (!liveEl?.contains(e.relatedTarget)) {
        focusOutGen++;
        focusInLive = null;
      }
      return;
    }
    const gen = ++focusOutGen;
    queueMicrotask(() => {
      if (alive && gen === focusOutGen && !liveEl?.contains(document.activeElement)) focusInLive = null;
    });
  };
  const liveSlotKey = computed(() => (down.get() ? 'down' : runsFailed.get() ? 'err' : !runList.get() ? 'loading' : live.get() ? `run:${live.get()!.id}` : 'idle'));
  let prevLiveSlot: string | undefined;
  effect(() => {
    const key = liveSlotKey.get();
    if (prevLiveSlot === undefined || key === prevLiveSlot) return void (prevLiveSlot = key);
    prevLiveSlot = key;
    const kind = focusInLive;
    if (!kind) return;
    focusOutGen++;
    void tick().then(() => {
      if (!alive) return;
      const host = liveEl?.isConnected ? liveEl : document.querySelector<HTMLElement>('.page .live');
      const active = document.activeElement;
      if (!host || (active && active !== document.body && active.isConnected && !host.contains(active))) return void (focusInLive = null);
      if (active && host.contains(active) && active !== host) return;
      const pick =
        (kind === 'cta' ? host.querySelector<HTMLElement>('.cta a[href], .cta button:not(:disabled)') : null) ??
        (kind === 'title' ? host.querySelector<HTMLElement>('h2 a[href]') : null) ??
        host.querySelector<HTMLElement>('.cta a[href], h2 a[href], a[href], button:not(:disabled)') ??
        document.querySelector<HTMLElement>('h1[data-route-focus]');
      if (pick) {
        pick.focus({ preventScroll: true });
        if (!host.contains(pick)) focusInLive = null;
      } else focusInLive = null;
    });
  });

  return (
    <Page
      title="Overview"
      sub={facts.get() ? () => <span class="facts num">{facts.get()}</span> : undefined}
      actions={fresh.get() ? undefined : () => <FirstStepAction noDatasets={noDatasets.get()} primary />}
    >
      {fresh.get() ? (
        <>
          <Onboard system={system.data} systemError={system.error} /> <AlsoRunning system={system.data} />
        </>
      ) : down.get() ? (
        <div class="live" ref={(e) => (liveEl = e)} onfocusin={onLiveFocusIn} onfocusout={onLiveFocusOut}>
          <Panel title="Training"><ErrorState error={runs.error} retry={retryAll} title="Could not load the overview" compact /></Panel>
        </div>
      ) : (
        <>
          {stale.get() ? (
            <div class="stale">
              <Callout
                tone="warning"
                icon={streaming.get() ? RefreshCwOff : WifiOff}
                title={streaming.get() ? 'Lists not refreshing' : 'Server not answering'}
                actions={retry}
              >
                {streaming.get()
                  ? `The lists below show what loaded ${asOf(staleSince.get(), now.current)}; the run training now is still live.`
                  : `Showing what loaded ${asOf(staleSince.get(), now.current)}.`}
              </Callout>
            </div>
          ) : null}{' '}
          <div class="live" ref={(e) => (liveEl = e)} onfocusin={onLiveFocusIn} onfocusout={onLiveFocusOut}>
            {runsFailed.get() ? (
              <Panel title="Training"><ErrorState error={runs.error} retry={() => runs.refresh()} title="Could not check what is training" compact /></Panel>
            ) : !runList.get() ? (
              <Panel title="Training">
                <div class="idle-sk" aria-busy="true" aria-label="Loading training">
                  <Skeleton w="24px" h="24px" />
                  <span class="l-20"><Skeleton w="120px" h="12px" /></span>
                  <span class="l-20"><Skeleton w="min(320px, 100%)" h="10px" /></span>
                  <span class="l-20"><Skeleton w="64px" h="10px" /></span>
                  <span class="idle-cta"><Skeleton w="96px" h="var(--control-md)" /></span>
                </div>
              </Panel>
            ) : live.get() ? (
              <Key when={live.get()?.id}>
                <LiveRunCard
                  run={live.get()!}
                  dataset={
                    datasets.data && live.get() && !lookingUp(live.get()!.config.dataset_id)
                      ? (dsById.get().get(live.get()!.config.dataset_id) ?? null)
                      : datasets.error ? null : undefined
                  }
                  datasetName={live.get() ? dsLabel(live.get()!) : null}
                  system={system}
                  bind:lost={streamLost}
                  onended={(r) => noteRunEnded(r, runs)}
                />
              </Key>
            ) : (
              <Panel title="Training">
                <EmptyState
                  icon={Activity}
                  title="Nothing is training"
                  description={
                    noDatasets.get()
                      ? 'Add a dataset to train on, then start a run to watch it here.'
                      : runList.get()!.length
                        ? 'Start a run to watch its loss, mAP and samples update live here.'
                        : 'Train your first detector: pick a dataset, a model size and go.'
                  }
                  actions={noDatasets.get() ? () => <Button icon={Plus} href={href('/datasets?add=folder')}>Add dataset</Button> : undefined}
                />
              </Panel>
            )}
          </div>{' '}
          <AlsoRunning system={system.data} />{' '}
          <div class="cols">
            <div class="col-main">
              <RecentRuns all={runList.get()} recent={recent.get()} failed={runsFailed.get()} error={runs.error} retry={() => runs.refresh()} dsLabel={dsLabel} />
            </div>{' '}
            <div class="col-side">
              <BestModels models={models} ready={rankReady.get()} top={topModels.get()} note={note.get()} /> <DatasetsPanel datasets={datasets} />
            </div>
          </div>
        </>
      )}
    </Page>
  );
}

css`
  .cols { display: grid; grid-template-columns: minmax(0, 2fr) minmax(0, 1fr); gap: var(--space-4); align-items: start; }
  .col-main, .col-side { display: grid; gap: var(--space-4); min-width: 0; }
  .live, .stale { min-width: 0; }
  .l-20 { display: flex; align-items: center; height: 20px; }
  .idle-sk { display: grid; grid-template-columns: 24px minmax(0, 1fr); column-gap: var(--space-3); align-items: center; padding: var(--space-1) 0; }
  .idle-sk > :not(:first-child) { grid-column: 2; }
  .idle-cta { margin-top: var(--space-3); }
  @media (min-width: 1280px) {
    .cols { grid-template-columns: minmax(0, 2fr) minmax(380px, 1fr); align-items: stretch; }
    .col-main, .col-side { display: contents; }
    .cols > .col-side > :global(#datasets) { grid-column: 1 / -1; }
  }
  @media (max-width: 1279px) {
    .cols { grid-template-columns: minmax(0, 1fr); }
  }
  /* Datasets panel */
  .cards { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: var(--space-4); padding: var(--space-4); }
  @media (max-width: 1023px) {
    .cards { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  }
  @media (max-width: 767px) {
    .cards { grid-template-columns: minmax(0, 1fr); gap: var(--space-2); padding: var(--space-3); }
  }
  /* First-run onboarding */
  .onboard { container-type: inline-size; display: grid; gap: var(--space-5); padding: var(--space-4); border-radius: var(--radius-lg); background: var(--bg-panel); border: 1px solid var(--line-panel); }
  .ob-head h2 { font-size: var(--type-lg-size); line-height: var(--type-lg-line); }
  .ob-head p { color: var(--text-secondary); }
  .steps { display: grid; gap: var(--space-2); }
  .steps li { display: grid; grid-template-columns: 28px 1fr; align-items: start; align-content: start; gap: var(--space-3); padding: var(--space-3) var(--space-4) var(--space-3) var(--space-3); border-radius: var(--radius-md); border: 1px solid var(--line-subtle); color: var(--text-tertiary); }
  .steps li.on { border-color: var(--line-strong); background: var(--bg-raised); color: var(--text-secondary); }
  .steps li div:not(.ob-actions) { display: grid; gap: 2px; padding-top: var(--space-1); }
  .steps b { color: var(--text-primary); font-weight: var(--weight-medium); }
  .n { display: grid; place-items: center; width: 28px; height: 28px; border-radius: 50%; border: 1px solid var(--line-strong); font-variant-numeric: tabular-nums; font-size: var(--type-sm-size); color: var(--text-secondary); }
  .on .n { border-color: var(--text-primary); background: var(--text-primary); color: var(--bg-panel); }
  .ob-actions { grid-column: 2; display: flex; gap: var(--space-2); flex-wrap: wrap; margin-top: var(--space-1); }
  .ob-alt { grid-column: 2; font-size: var(--type-sm-size); line-height: var(--type-sm-line); }
  .ob-alt.held { visibility: hidden; }
  .ob-link { color: var(--text-primary); text-decoration: underline; text-decoration-color: var(--line-strong); text-underline-offset: 3px; }
  .ob-link:hover { text-decoration-color: var(--text-secondary); }
  @container (min-width: 840px) {
    .steps { grid-template-columns: repeat(3, minmax(0, 1fr)); gap: var(--space-3); }
    .steps li { padding: var(--space-4); }
    .ob-actions { margin-top: var(--space-2); }
  }
`;
