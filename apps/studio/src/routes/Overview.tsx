// Overview (`#/`): live run, activity, recent runs, best models, datasets, and first-run onboarding.
import Activity from '$icons/activity';
import ArrowRight from '$icons/arrow-right';
import FlaskConical from '$icons/flask-conical';
import ImagePlus from '$icons/image-plus';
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
import DetectionView from '$lib/detect/DetectionView';
import { count } from '$lib/format';
import { LABEL_FEATURE } from '$lib/label';
import { href } from '$lib/router';
import { runDatasetLabel } from '$lib/api/runs';
import { rankByContext, scoreContext } from '$lib/scoreSummary';
import { setCrumbs } from '$lib/shell/crumbs';
import Page from '$lib/shell/Page';
import { effectiveRuns, noteRunEnded, watched } from '$lib/shell/runList';
import Button from '$lib/ui/Button';
import EmptyState from '$lib/ui/EmptyState';
import ErrorState from '$lib/ui/ErrorState';
import { isDisconnected } from '$lib/ui/offline';
import Panel from '$lib/ui/Panel';
import Skeleton from '$lib/ui/Skeleton';
import Switch from '$lib/ui/Switch';
import example from '../../../../design/fasteners.json';
import fasteners from '../../../../design/fasteners.webp';
import DatasetCard, { DatasetCardSkeleton } from './datasets/DatasetCard';
import type { ListedDataset } from './datasets/problem';
import { openPlaygroundImage } from './playground/openImage';
import FirstStepAction, { refreshOnDatasetChange } from './firstStep';
import BestModels from './overview/BestModels';
import LiveRunCard, { AlsoRunning } from './overview/LiveRunCard';
import { bestNote, followNewDatasets, slotRun, unrankedKinds } from './overview/newDatasets';
import RecentRuns from './overview/RecentRuns';
import Callout from './run/Callout';
import { usePhone, useSystem } from './routeUi';

function Guide(props: { children: JSX.Element }) {
  const show = signal(true), loaded = signal(false), failed = signal(false);
  return (
    <div class="guide">
      <div class="layout" class:alone={failed.get()}>
        <div class="copy">{props.children}</div>
        {!failed.get() ? (
          <figure aria-busy={!loaded.get()}>
            <div class="photo">
              {!loaded.get() ? <span class="placeholder">Loading example…</span> : null}
              <DetectionView src={fasteners} width={example.width} height={example.height} alt="A bolt, nut and washer on a work surface" boxes={loaded.get() && show.get() ? example.boxes : []} classes={example.classes} scores={false} onload={(ok) => { loaded.set(ok); failed.set(!ok); }} />
            </div>
            <figcaption class:pending={!loaded.get()}><span>Example annotations</span><Switch label="Show boxes" disabled={!loaded.get()} bind:checked={show} /></figcaption>
          </figure>
        ) : null}
      </div>
    </div>
  );
}

function Onboard(props: { system: SystemInfo | undefined; systemError: unknown; published: boolean }) {
  return (
    <Guide>
      <section class="onboard" aria-labelledby="onboard-title">
        <h2 id="onboard-title">Train your first detector</h2>
        <ol>
          <li>
            <h3>Add a dataset</h3>
            <p>Choose a YOLO or COCO folder, or start with a sample of labeled shapes.</p>
            <div class="ob-actions"><Button size="lg" variant="primary" icon={Plus} href={href('/datasets?add=folder')}>Add dataset</Button>{' '}<Button size="lg" href={href('/datasets?add=synthetic')}>Generate sample set</Button></div>
            {hasFeature(props.system, LABEL_FEATURE) ? <p class="ob-alt">Have images without labels? <a href={href('/datasets/label')}>Label them with an agent</a></p>
              : !props.system && !props.systemError ? <p class="ob-alt held" aria-hidden="true">Have images without labels? Label them with an agent</p> : null}
          </li>
          <li><h3>Train a model</h3><p>Pick a model size and watch validation scores update as it learns.</p></li>
          <li><h3>Inspect predictions</h3><p>Try a new image in the {props.published ? <a href={href('/playground')}>Playground</a> : 'Playground'} and adjust the confidence threshold.</p></li>
        </ol>
      </section>
    </Guide>
  );
}

function Reconnect(props: { error: unknown; retry: () => void }) {
  const demo = new URL(location.href);
  demo.searchParams.set('mock', '1'); demo.searchParams.delete('scenario');
  return isDisconnected(props.error) ? (
    <Guide>
      <ErrorState error={props.error} retry={props.retry} featured />
      <section class="demo"><h3>Explore Studio</h3><p>Browse sample datasets, training runs and models without connecting a server.</p><Button href={demo.href} size="lg" icon={FlaskConical}>Use demo data</Button></section>
    </Guide>
  ) : <Panel title="Training"><ErrorState error={props.error} retry={props.retry} title="Could not load the overview" compact /></Panel>;
}

function DatasetsPanel(props: { datasets: Resource<ListedDataset[]> }) {
  const ds = props.datasets;
  return (
    <Panel title="Datasets" meta={ds.data ? String(ds.data.length) : undefined} pad="none" id="datasets" actions={() => <Button size="sm" variant="ghost" iconRight={ArrowRight} href={href('/datasets')}>All datasets</Button>}>
      {ds.error && !ds.data ? <ErrorState error={ds.error} retry={() => ds.refresh()} title="Could not load datasets" compact />
        : !ds.data ? <ul class="cards" aria-busy="true" aria-label="Loading datasets"><For each={[0, 1, 2, 3]} key={(i) => i}>{() => <DatasetCardSkeleton compact />}</For></ul>
        : ds.data.length === 0 ? <EmptyState icon={Images} title="No datasets registered" description="Register a YOLO or COCO folder, or generate a sample set of shapes." actions={() => <Button size="sm" icon={Plus} href={href('/datasets?add=folder')}>Add dataset</Button>} />
        : <ul class="cards" aria-label="Datasets"><For each={ds.data.slice(0, 4)} key={(d) => d.id}>{(d) => <DatasetCard dataset={d()} compact />}</For></ul>}
    </Panel>
  );
}

export default function Overview() {
  setCrumbs({ label: 'Overview' });
  const phone = usePhone();
  let picker!: HTMLInputElement, pickerEpoch = 0;
  const browse = () => { pickerEpoch = hub.epoch; picker.click(); };

  const runs = new Resource((s) => hub.api.runs(s), { poll: 5000, startFrom: () => watched.source });
  const models = modelsResource(), datasets = new Resource(readDatasets), system = useSystem();
  refreshOnDatasetChange(datasets);

  const usingWatched = computed(() => !!(watched.runs && (watched.since === null || !runs.data)));
  const runList = computed(() => effectiveRuns(usingWatched.get() ? watched.runs : runs.data, usingWatched.get() ? undefined : runs));
  const runsFailed = computed(() => !!runs.error && !runList.get()), live = computed(() => slotRun(runList.get()));
  const recent = computed(() => (runList.get() ?? []).filter((r) => r.id !== live.get()?.id).slice(0, 6));

  const all = [runs, models, datasets];
  const down = computed(() => runsFailed.get() && [models, datasets].every((r) => !!r.error && !r.data));
  const stale = computed(() => !down.get() && all.some((r) => r.stale !== undefined));
  const staleSince = computed(() => Math.min(...all.map((r) => r.updated ?? Infinity)));
  const streamLost = signal<number | null>(null), streaming = computed(() => !!live.get() && streamLost.get() === null);
  const now = new Now(() => stale.get()), noDatasets = computed(() => datasets.data?.length === 0);
  const fresh = computed(() => noDatasets.get() && runList.get()?.length === 0 && !!models.data?.every((m) => m.source === 'published'));
  const retryAll = () => { if (hub.mode === 'connecting') return void hub.connect(); for (const r of all) void r.refresh(); };

  const dsById = computed(() => new Map<string, Dataset>((datasets.data ?? []).map((d) => [d.id, d])));
  const lookingUp = followNewDatasets(datasets, () => runList.get());
  const dsLabel = (r: Run) => (lookingUp(r.config.dataset_id) ? (r.dataset?.name ?? undefined) : runDatasetLabel(r, datasets.data ? dsById.get() : undefined, !!datasets.error));
  const runById = computed(() => new Map<string, Run>((runList.get() ?? []).map((r) => [r.id, r])));

  const ranking = computed(() => { const rMap = runById.get(), dMap = dsById.get(); return rankByContext(models.data ?? [], (m) => scoreContext(m, rMap, dMap), (m) => m.metrics?.map50_95, (m) => m.created, (m) => m.name); });
  const topModels = computed(() => ranking.get().groups.slice(0, 6).map((g) => ({ m: g.items[0]!, ctx: g.ctx })));
  const rankReady = computed(() => !!models.data && (!!runList.get() || !!runs.error) && (!!datasets.data || !!datasets.error));
  const unrankedWhy = computed(() => { const failed = [runsFailed.get() && 'runs', !!datasets.error && !datasets.data && 'datasets'].filter(Boolean); return failed.length ? `could not load ${failed.join(' and ')}` : 'evaluation split unknown'; });
  const note = computed(() => { const rMap = runById.get(), dMap = dsById.get(); return bestNote({ more: Math.max(0, ranking.get().groups.length - 6), ...unrankedKinds(ranking.get().unranked.map((m) => scoreContext(m, rMap, dMap))), why: unrankedWhy.get() }); });
  const facts = computed(() => {
    if (runsFailed.get() && !datasets.data && !models.data) return 'Not connected';
    if (!datasets.data || !models.data || !runList.get()) return null;
    const n = runList.get()!.filter((r) => r.status === 'running' || r.status === 'stopping').length;
    return `${count(datasets.data.length, 'dataset')} · ${count(models.data.length, 'model')} · ${n ? `${count(n, 'run')} training` : 'nothing training'}`;
  });
  const retry = () => <Button size="sm" onclick={retryAll}>Retry</Button>;

  // Preserve keyboard focus across live-slot swaps (run -> next run / idle / error).
  let liveEl: HTMLElement | undefined, focusInLive: 'cta' | 'title' | 'other' | null = null, focusOutGen = 0, alive = true, prevLiveSlot: string | undefined;
  onCleanup(() => (alive = false));
  const onLiveFocusIn = (e: FocusEvent) => { if (e.target instanceof Element) { focusOutGen++; focusInLive = e.target.closest('.cta') ? 'cta' : e.target.closest('h2') ? 'title' : 'other'; } };
  const onLiveFocusOut = (e: FocusEvent) => {
    if (e.relatedTarget instanceof Node) { if (!liveEl?.contains(e.relatedTarget)) { focusOutGen++; focusInLive = null; } return; }
    const gen = ++focusOutGen;
    queueMicrotask(() => { if (alive && gen === focusOutGen && !liveEl?.contains(document.activeElement)) focusInLive = null; });
  };
  const liveSlotKey = computed(() => (down.get() ? 'down' : runsFailed.get() ? 'err' : !runList.get() ? 'loading' : live.get() ? `run:${live.get()!.id}` : 'idle'));
  effect(() => {
    const key = liveSlotKey.get();
    if (prevLiveSlot === undefined || key === prevLiveSlot) return void (prevLiveSlot = key);
    prevLiveSlot = key;
    const kind = focusInLive;
    if (!kind) return;
    focusOutGen++;
    void tick().then(() => {
      if (!alive) return;
      const host = liveEl?.isConnected ? liveEl : document.querySelector<HTMLElement>('.page .live'), active = document.activeElement;
      if (!host || (active && active !== document.body && active.isConnected && !host.contains(active))) return void (focusInLive = null);
      if (active && host.contains(active) && active !== host) return;
      const pick = (kind === 'cta' ? host.querySelector<HTMLElement>('.cta a[href], .cta button:not(:disabled)') : null)
        ?? (kind === 'title' ? host.querySelector<HTMLElement>('h2 a[href]') : null)
        ?? host.querySelector<HTMLElement>('.cta a[href], h2 a[href], a[href], button:not(:disabled)')
        ?? document.querySelector<HTMLElement>('h1[data-route-focus]');
      if (pick) { pick.focus({ preventScroll: true }); if (!host.contains(pick)) focusInLive = null; }
      else focusInLive = null;
    });
  });

  return (
    <Page
      title="Overview" sub={facts.get() ? () => <span class="facts num">{facts.get()}</span> : undefined}
      actions={fresh.get() || down.get() ? undefined : () => (
        <>
          {!phone.current && models.data?.length ? (
            <>
              <input type="file" accept="image/*" ref={(e) => (picker = e)} class="sr-only" tabindex={-1} aria-hidden="true"
                onchange={(e) => { const file = e.currentTarget.files?.[0]; e.currentTarget.value = ''; if (file && pickerEpoch === hub.epoch) openPlaygroundImage(file); }} />
              <Button icon={ImagePlus} onclick={browse} title="Open in Playground. Server inference sends this image to the connected server.">Open image</Button>
            </>
          ) : null}
          <FirstStepAction noDatasets={noDatasets.get()} primary />
        </>
      )}
    >
      {fresh.get() ? <><Onboard system={system.data} systemError={system.error} published={!!models.data?.length} /> <AlsoRunning system={system.data} /></>
        : down.get() ? <div class="live" ref={(e) => (liveEl = e)} onfocusin={onLiveFocusIn} onfocusout={onLiveFocusOut}><Reconnect error={runs.error} retry={retryAll} /></div>
        : (
          <>
            {stale.get() ? (
              <div class="stale">
                <Callout tone="warning" icon={streaming.get() ? RefreshCwOff : WifiOff} title={streaming.get() ? 'Lists not refreshing' : 'Server not answering'} actions={retry}>
                  {streaming.get() ? `The lists below show what loaded ${asOf(staleSince.get(), now.current)}; the run training now is still live.` : `Showing what loaded ${asOf(staleSince.get(), now.current)}.`}
                </Callout>
              </div>
            ) : null}{' '}
            <div class="live" ref={(e) => (liveEl = e)} onfocusin={onLiveFocusIn} onfocusout={onLiveFocusOut}>
              {runsFailed.get() ? <Panel title="Training"><ErrorState error={runs.error} retry={() => runs.refresh()} title="Could not check what is training" compact /></Panel>
                : !runList.get() ? (
                  <Panel title="Training">
                    <div class="idle-sk" aria-busy="true" aria-label="Loading training">
                      <Skeleton w="24px" h="24px" /><span class="l-20"><Skeleton w="120px" h="12px" /></span><span class="l-20"><Skeleton w="min(320px, 100%)" h="10px" /></span><span class="l-20"><Skeleton w="64px" h="10px" /></span><span class="idle-cta"><Skeleton w="96px" h="var(--control-md)" /></span>
                    </div>
                  </Panel>
                ) : live.get() ? (
                  <Key when={live.get()?.id}>
                    <LiveRunCard run={live.get()!} dataset={datasets.data && live.get() && !lookingUp(live.get()!.config.dataset_id) ? (dsById.get().get(live.get()!.config.dataset_id) ?? null) : datasets.error ? null : undefined} datasetName={live.get() ? dsLabel(live.get()!) : null} system={system} bind:lost={streamLost} onended={(r) => noteRunEnded(r, runs)} />
                  </Key>
                ) : (
                  <Panel title="Training">
                    <EmptyState
                      icon={Activity} title="Nothing is training"
                      description={noDatasets.get() ? 'Add a dataset to train on, then start a run to watch it here.' : runList.get()!.length ? 'Start a run to watch its loss, mAP and samples update live here.' : 'Train your first detector: pick a dataset, a model size and go.'}
                      actions={noDatasets.get() ? () => <Button icon={Plus} href={href('/datasets?add=folder')}>Add dataset</Button> : undefined}
                    />
                  </Panel>
                )}
            </div>{' '}
            <AlsoRunning system={system.data} />{' '}
            <div class="cols">
              <div class="col-main"><RecentRuns all={runList.get()} recent={recent.get()} failed={runsFailed.get()} error={runs.error} retry={() => runs.refresh()} dsLabel={dsLabel} /></div>{' '}
              <div class="col-side"><BestModels models={models} ready={rankReady.get()} top={topModels.get()} note={note.get()} /> <DatasetsPanel datasets={datasets} /></div>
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
  @media (min-width: 1280px) { .cols { grid-template-columns: minmax(0, 2fr) minmax(380px, 1fr); align-items: stretch; } .col-main, .col-side { display: contents; } .cols > .col-side > :global(#datasets) { grid-column: 1 / -1; } }
  @media (max-width: 1279px) { .cols { grid-template-columns: minmax(0, 1fr); } }
  .cards { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: var(--space-4); padding: var(--space-4); }
  @media (max-width: 1023px) { .cards { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
  @media (max-width: 767px) { .cards { grid-template-columns: minmax(0, 1fr); gap: var(--space-2); padding: var(--space-3); } }
  .guide { container-type: inline-size; background: var(--bg-panel); border: 1px solid var(--line-panel); border-radius: var(--radius-xl); }
  .guide .layout { display: grid; gap: var(--space-6); align-items: center; padding: var(--space-6); }
  .guide .copy, .guide figure { min-width: 0; }
  .guide .copy { display: grid; gap: var(--space-6); }
  .guide .demo { padding-top: var(--space-5); border-top: 1px solid var(--line-default); }
  .guide .demo p { margin-bottom: var(--space-3); }
  .guide h2 { font-size: var(--type-2xl-size); line-height: var(--type-2xl-line); letter-spacing: var(--type-2xl-tracking); }
  .guide ol { counter-reset: step; margin-top: var(--space-6); }
  .guide li { counter-increment: step; position: relative; padding: var(--space-1) 0 0 var(--space-12); }
  .guide li:not(:last-child) { padding-bottom: var(--space-5); }
  .guide li:not(:last-child)::after { content: ''; position: absolute; top: 40px; bottom: 8px; left: 16px; border-left: 1px solid var(--line-default); }
  .guide li::before { content: counter(step); display: grid; place-items: center; position: absolute; left: 0; top: 0; width: 32px; height: 32px; border-radius: 50%; border: 1px solid var(--line-default); font-weight: var(--weight-semibold); color: var(--text-secondary); }
  .guide li:first-child::before { background: var(--accent-muted); color: var(--accent-text); border-color: transparent; }
  .guide h3 { font-size: var(--type-md-size); line-height: var(--type-md-line); }
  .guide p { margin-top: var(--space-1); max-width: 54ch; color: var(--text-secondary); }
  .ob-actions { display: flex; flex-wrap: wrap; gap: var(--space-2); margin-top: var(--space-4); }
  .ob-alt { margin-top: var(--space-2); font-size: var(--type-sm-size); }
  .ob-alt.held, .guide figcaption.pending { visibility: hidden; }
  .guide p a { color: var(--text-primary); text-decoration: underline; text-decoration-color: var(--line-strong); text-underline-offset: 3px; }
  .guide p a:hover { text-decoration-color: var(--accent-line); }
  .guide figure { margin: 0; }
  .placeholder { position: absolute; inset: 0; display: grid; place-items: center; color: var(--text-secondary); }
  .photo { position: relative; aspect-ratio: 3 / 2; overflow: hidden; border-radius: var(--radius-lg); background: var(--bg-inset); }
  .guide figcaption { display: flex; align-items: center; justify-content: space-between; gap: var(--space-2); flex-wrap: wrap; margin-top: var(--space-3); color: var(--text-secondary); font-size: var(--type-sm-size); }
  @container (min-width: 800px) { .guide .layout:not(.alone) { grid-template-columns: minmax(364px, 1fr) minmax(0, 1.1fr); gap: var(--space-8); padding: var(--space-8); } }
  @container (max-width: 480px) { .guide .layout { padding: var(--space-4); } .guide h2 { font-size: var(--type-xl-size); line-height: var(--type-xl-line); } .ob-actions :global(.btn) { flex: 1; --h: 44px; } }
`;
