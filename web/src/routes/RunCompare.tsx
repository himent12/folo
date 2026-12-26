// Compare runs (`#/runs/compare?ids=a,b`): overlaid curves, missing/stale notices, phone controls, and side-by-side table.
import ChevronRight from '$icons/chevron-right';
import Copy from '$icons/copy';
import Download from '$icons/download';
import GitCompare from '$icons/git-compare-arrows';
import TriangleAlert from '$icons/triangle-alert';
import { computed, css, fade, For, Key, onDocument } from 'fw';
import { asOf, Now } from '$lib/api/freshness';
import ChartSkeleton from '$lib/charts/ChartSkeleton';
import { fitFloor } from '$lib/charts/domain';
import LineChart from '$lib/charts/LineChart';
import { metric } from '$lib/format';
import { isTyping } from '$lib/keys';
import { href } from '$lib/router';
import { setCrumbs } from '$lib/shell/crumbs';
import Page from '$lib/shell/Page';
import { pageKeys } from '$lib/shell/pageCommands';
import Button from '$lib/ui/Button';
import EmptyState from '$lib/ui/EmptyState';
import ErrorState from '$lib/ui/ErrorState';
import Ident from '$lib/ui/Ident';
import InfoButton from '$lib/ui/InfoButton';
import InfoRegion from '$lib/ui/InfoRegion';
import { provideInfoSlot } from '$lib/ui/infoSlot';
import { keyPrefs } from '$lib/ui/keyPrefs';
import Menu, { type MenuItem } from '$lib/ui/Menu';
import { motion } from '$lib/ui/motion';
import Segmented from '$lib/ui/Segmented';
import Select from '$lib/ui/Select';
import CompareTable, { copyRunCompareMarkdown, exportRunCompareCsv } from './compare/CompareTable';
import RunChips, { AddRun, ManageSheet } from './compare/RunChips';
import { compareState, DATA_CAVEAT, METRIC_OPTIONS, PROGRESS_HOW, X_OPTIONS, X_PHONE, Y_OPTIONS } from './compare/state';
import { isEscapeBlocked, useAnnounce, useTimedFlag } from './routeUi';
import Callout from './run/Callout';

export { COMPARE_POLL_MS, startFrom } from './compare/state';

export default function RunCompare() {
  setCrumbs({ label: 'Runs', path: '/runs' }, { label: 'Compare' });

  const s = compareState();
  const now = new Now(() => s.runsStale.get());
  const axisInfo = provideInfoSlot('cmp-axis-info');
  const datasetNotice = () => !s.sameData.get() && s.chosen.get().length > 1
    ? <Callout icon={TriangleAlert} tone="warning" runIn title="Different datasets" label="Run comparison">{DATA_CAVEAT}</Callout> : null;

  const { flag: copiedMd, trigger: markCopiedMd } = useTimedFlag();
  const { liveNote, announce, isAlive } = useAnnounce();
  const exportInput = () => ({
    chosen: s.chosen.peek(), baselineId: s.baselineId.peek(), datasets: s.datasets.data,
    runsUpdated: s.runs.updated ?? undefined, runsStale: s.runsStale.peek(),
    metrics: s.metrics.data, sameData: s.sameData.peek(), startOf: s.startOf,
  });
  function onDownloadCsv() { const msg = exportRunCompareCsv(exportInput()); if (msg) announce(msg); }
  async function onCopyMarkdown() {
    const msg = await copyRunCompareMarkdown(exportInput());
    if (!msg || !isAlive()) return;
    markCopiedMd();
    announce(msg);
  }
  const canExport = computed(() => s.chosen.get().length >= 2);
  const exportItems: MenuItem[] = [
    { label: 'Copy Markdown', icon: Copy, onclick: () => void onCopyMarkdown() },
    { label: 'Download CSV', icon: Download, onclick: () => onDownloadCsv() },
  ];

  pageKeys((k) => {
    if (document.querySelector('[aria-expanded="true"][aria-haspopup], [role="menu"]')) return false;
    const list = s.chosen.peek();
    if (list.length < 2 || k < '1' || k > '4') return false;
    const target = list[Number(k) - 1];
    if (!target) return false;
    s.hovered.set(null);
    s.pinned.set((p) => (p === target.id ? null : target.id));
    return true;
  });

  onDocument('keydown', (e) => {
    if (e.key !== 'Escape' || e.repeat || e.defaultPrevented || e.isComposing || e.ctrlKey || e.metaKey || e.altKey || e.shiftKey || isTyping(e)) return;
    if (!keyPrefs.singleKeys || isEscapeBlocked()) return;
    const p = s.pinned.peek();
    if (p !== null && s.chosen.peek().some((x) => x.id === p)) (e.preventDefault(), s.pinned.set(null));
  });

  const missingNotice = () =>
    s.dropped.get().length ? (
      <p class="caveat stale-note" role="status" data-missing-runs>
        <span>
          {s.dropped.get().length === 1 ? 'Removed missing run from this comparison: ' : `Removed ${s.dropped.get().length} missing runs from this comparison: `}
          <For each={s.dropped.get()} key={(id) => id}>{(id, i) => <>{i() > 0 ? ', ' : null}<Ident value={id()} /></>}</For>.
        </span>{' '}
        <Button size="sm" variant="ghost" onclick={() => s.dropped.set([])}>Dismiss</Button>
      </p>
    ) : null;

  const chips = () => (
    <RunChips
      baselineId={s.baselineId.get() ?? s.chosen.get()[0]?.id}
      hint={s.hint.get()}
      readoutAt={s.readoutAt.get()}
      bind:managing={s.managing}
      chosen={s.chosen.get()}
      valueOf={s.valueOf}
      endOf={s.endOf}
      startOf={s.startOf}
      bind:pinned={s.pinned}
      bind:hovered={s.hovered}
      fill={s.fill}
      slotOf={s.slotOf}
      ids={s.ids.get()}
      setIds={s.setIds}
      narrow={s.narrow()}
      candidates={s.candidates.get()}
      metricErrorOf={(id) => s.metricErrors.get()[id]}
      retryingOf={(id) => !!s.retryingMetric.get()[id]}
      onRetryMetric={(id) => void s.fetchRunMetrics(id)}
    />
  );

  const plot = () => (
    <>
      {s.metrics.stale !== undefined && s.metrics.data ? (
        <p class="caveat stale-note" role="status">
          Could not refresh these runs' metrics: the curves may be behind. Trying again…{' '}
          <Button size="sm" variant="ghost" onclick={() => void s.metrics.refresh()}>Retry</Button>
        </p>
      ) : s.failedRuns.get().length && s.metrics.data ? (
        <p class="caveat stale-note" role="status">
          <span>
            {s.failedWithCache.get()
              ? `Could not refresh these runs' metrics (${s.failedRuns.get().map((r) => r.name).join(', ')}): the curves may be behind. Trying again…`
              : `Could not load metrics for ${s.failedRuns.get().map((r) => r.name).join(', ')}. Other runs are shown.`}
          </span>{' '}
          <For each={s.failedRuns.get()} key={(r) => r.id}>
            {(r) => (
              <Button size="sm" variant="ghost" loading={!!s.retryingMetric.get()[r().id]} onclick={() => void s.fetchRunMetrics(r().id)}>
                {s.failedRuns.get().length === 1 ? 'Retry' : `Retry ${r().name}`}
              </Button>
            )}
          </For>
        </p>
      ) : null}
      {s.metrics.error ? (
        <ErrorState error={s.metrics.error} compact retry={() => s.metrics.refresh()} title="Could not load these runs' metrics" />
      ) : !s.metrics.data || !s.runs.data ? (
        <ChartSkeleton height={s.height.get()} legend={false} />
      ) : (
        <Key when={s.metricId.get()}>
          <div class="swap" in:fade={{ duration: motion(160) }}>
            <LineChart
              series={s.series.get()}
              height={s.height.get()}
              xDomain={s.xDomain.get()}
              xInteger={s.x.get() === 'epoch'}
              yDomain={s.fit.get()?.domain}
              yTickValues={s.fit.get()?.ticks}
              yDecimals={s.fit.get()?.decimals}
              curve="monotone"
              valueFormat={(v) => metric(v)}
              xFormat={(v) => (s.x.get() === 'epoch' ? String(Math.round(v)) : `${Math.round(v)}%`)}
              xTitle={(v) => (s.x.get() === 'epoch' ? `Epoch ${Math.round(v)}` : `${v.toFixed(0)}% through`)}
              yLabel={s.yCaption.get()}
              bind:cursor={s.cursor}
              bind:hint={s.hint}
              legend={false}
              highlight={s.highlight.get()}
              recede
              endDots
              endLabels
              label={`${s.metricDef.get().label} for the compared runs`}
            />
          </div>
        </Key>
      )}
    </>
  );

  return (
    <Page
      title="Compare runs"
      inlineActions
      sub={s.narrow() ? undefined : () => <span>Overlay the curves of up to four runs. Colours follow the run, not its rank.</span>}
      actions={canExport.get() ? () => <Menu icon={Download} text={s.narrow() ? undefined : 'Export'} label="Export run comparison" items={exportItems} /> : undefined}
    >
      <p class="sr-only" role="status" aria-live="polite">{liveNote.get()}</p>
      {s.runsStale.get() && s.runs.updated !== null ? (
        <Callout tone="warning" icon={TriangleAlert} title="Run updates paused"
          actions={() => (
            <Button size="sm" aria-disabled={s.runs.refreshing || undefined} aria-busy={s.runs.refreshing || undefined}
              onclick={() => { if (!s.runs.refreshing) void s.runs.refresh(); }}>Retry</Button>
          )}>
          {`Runs last refreshed ${asOf(s.runs.updated, now.current)}. The comparison and exports may be out of date.`}
        </Callout>
      ) : null}
      {s.runs.error && !s.runs.data ? (
        <section class="compare c-state" aria-label="Curves" style:min-height={`${s.height.get()}px`}>
          <ErrorState error={s.runs.error} retry={() => s.runs.refresh()} compact />
        </section>
      ) : s.ids.get().length === 0 ? (
        <section class="compare c-state" aria-label="Curves" style:min-height={`${s.height.get()}px`}>
          {missingNotice()}
          <EmptyState
            icon={GitCompare}
            title="Pick runs to compare"
            description="Add two to four runs, or select them on the Runs page."
            actions={() => <>{s.candidates.get().length ? <AddRun candidates={s.candidates.get()} ids={s.ids.get()} setIds={s.setIds} /> : <Button href={href('/runs')}>Go to Runs</Button>}</>}
          />
        </section>
      ) : (
        <>
          <section class="compare" aria-label="Curves">
            {missingNotice()}
            {s.narrow() ? (
              <>
                <header class="c-row">
                  <span class="c-metric"><Select label="Metric" bind:value={s.metricId} options={METRIC_OPTIONS} /></span>
                  <span class="c-xi">
                    <span class="c-x"><Select label="X axis" bind:value={s.xBind} options={X_PHONE} /></span>
                    {s.x.get() === 'progress' ? (
                      <span class="i-slot"><InfoButton chart label="About the progress axis" text={s.progressWhy.get()} how={PROGRESS_HOW} /></span>
                    ) : null}
                  </span>
                </header>
                <InfoRegion slot={axisInfo} />
                {chips()}
                {datasetNotice()}
                {plot()}
                <details class="about">
                  <summary><ChevronRight size={14} aria-hidden="true" />{' '}<span>How to read this</span></summary>
                  <div class="about-body">
                    <div class="about-axis">
                      <p>{s.floorNote.get() ? `The y axis starts at ${fitFloor(s.fit.get())}, under where the runs spend most of their length.` : 'The y axis starts at 0.'}</p>
                      <Segmented size="sm" label="Y axis" value={s.yAxis.get()} onchange={s.setY} options={[{ value: 'fit', label: 'Fit' }, { value: 'zero', label: 'From 0' }]} />
                    </div>
                    {s.x.get() === 'progress' ? <p>By progress puts each run over its planned epochs, so a short plan and a long one compare by shape.</p> : null}
                    <p>Each line ends in its run's status: a lime dot while it trains, a square where it was stopped, a cross where it failed.</p>
                    <p>Colours follow the run, not its rank. Tap a run to keep its line in front; Edit shows how each run started (fine-tuned, or from scratch). The table's baseline stays until you make another run the baseline.</p>
                    <p>Tap or drag across the chart to read every run at one point; tap it again or anywhere else to let go.</p>
                  </div>
                </details>
                <ManageSheet bind:managing={s.managing} chosen={s.chosen.get()} startOf={s.startOf} fill={s.fill} slotOf={s.slotOf} ids={s.ids.get()} setIds={s.setIds} candidates={s.candidates.get()} />
              </>
            ) : (
              <>
                {chips()}
                {datasetNotice()}
                <header class="c-head">
                  <span class="c-what">
                    <Segmented label="Metric" bind:value={s.metricId} options={METRIC_OPTIONS} />
                    <span class="qual">{s.floorNote.get() ? `${s.xQual.get()} · ${s.floorNote.get()}` : s.xQual.get()}</span>
                  </span>
                  <span class="c-ctl">
                    <Select size="sm" label="Y axis" value={s.yAxis.get()} onchange={s.setY} options={Y_OPTIONS} />
                    <Segmented size="sm" label="X axis" value={s.x.get()} onchange={s.setX} options={X_OPTIONS} />
                  </span>
                </header>
                {plot()}
              </>
            )}
          </section>
          {s.chosen.get().length ? (
            <CompareTable
              runsUpdated={s.runs.updated ?? undefined}
              runsStale={s.runsStale.get()}
              fill={s.fill}
              chosen={s.chosen.get()}
              ids={s.ids.get()}
              narrow={s.narrow()}
              datasets={s.datasets}
              metrics={s.metrics}
              sameData={s.sameData.get()}
              startOf={s.startOf}
              bind:showSame={s.showSame}
              bind:allRuns={s.allRuns}
              bind:otherAt={s.otherAt}
              bind:baselineId={s.baselineId}
              onCopyMarkdown={() => void onCopyMarkdown()}
              onDownloadCsv={onDownloadCsv}
              copiedMd={copiedMd.get()}
            />
          ) : null}
        </>
      )}
    </Page>
  );
}

css`
  .compare { display: grid; gap: var(--space-3); padding: var(--space-4); background: var(--bg-panel); border: 1px solid var(--line-panel); border-radius: var(--radius-lg); min-width: 0; --info-inset: 0; --info-after: 0; }
  .compare.c-state { place-content: center; justify-items: center; }
  .caveat { font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); }
  .stale-note { display: flex; flex-wrap: wrap; align-items: center; gap: var(--space-2); }
  .c-row { display: flex; flex-wrap: wrap; align-items: center; gap: var(--space-2); }
  .c-metric { flex: 1 1 140px; min-width: 140px; display: flex; }
  .c-metric > :global(.select) { flex: 1; }
  .c-xi { flex: 0 0 auto; display: flex; align-items: center; gap: var(--space-2); }
  .c-x { display: flex; }
  .i-slot { flex: 0 0 44px; display: grid; place-items: center; height: 44px; }
  .c-head { display: grid; grid-template-columns: minmax(0, 1fr) auto; align-items: start; gap: var(--space-3); padding-top: var(--space-3); border-top: 1px solid var(--line-subtle); }
  .c-ctl { display: flex; align-items: center; gap: var(--space-2); }
  .c-what { display: flex; align-items: center; flex-wrap: wrap; gap: var(--space-1) var(--space-3); min-width: 0; }
  .c-what .qual { min-height: var(--control-md); display: inline-flex; align-items: center; }
  .qual { font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-tertiary); }
  .about { border-top: 1px solid var(--line-subtle); }
  .about summary { display: flex; align-items: center; gap: var(--space-2); min-height: 44px; list-style: none; cursor: pointer; font-size: var(--type-sm-size); color: var(--text-secondary); }
  .about summary::-webkit-details-marker { display: none; }
  .about summary :global(svg) { flex-shrink: 0; color: var(--text-tertiary); transition: transform var(--dur-fast) var(--ease-standard); }
  .about[open] summary :global(svg) { transform: rotate(90deg); }
  .about summary:focus-visible { outline-offset: -2px; }
  .about-body { display: grid; gap: var(--space-2); padding-bottom: var(--space-1); font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-tertiary); }
  .about-axis { display: grid; gap: var(--space-2); justify-items: start; }
  .swap { min-width: 0; }
  @media (max-width: 767px) { .compare { gap: var(--space-2); padding: var(--space-3); } }
`;
