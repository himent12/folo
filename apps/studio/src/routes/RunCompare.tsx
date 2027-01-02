// Compare runs (`#/runs/compare?ids=a,b`): overlaid curves, missing/stale notices, phone controls, and side-by-side table.
import ArrowUpRight from '$icons/arrow-up-right';
import ChevronRight from '$icons/chevron-right';
import Copy from '$icons/copy';
import Download from '$icons/download';
import GitCompare from '$icons/git-compare-arrows';
import Plus from '$icons/plus';
import RotateCw from '$icons/rotate-cw';
import TriangleAlert from '$icons/triangle-alert';
import X from '$icons/x';
import { bindable, computed, css, fade, For, Key, onDocument } from 'fw';
import { asOf, Now } from '$lib/api/freshness';
import type { Run } from '$lib/api/types';
import ChartSkeleton from '$lib/charts/ChartSkeleton';
import { fitFloor } from '$lib/charts/domain';
import LineChart, { type Series } from '$lib/charts/LineChart';
import { metric } from '$lib/format';
import { isTyping } from '$lib/keys';
import { FROM_SCRATCH } from '$lib/lineage';
import { href } from '$lib/router';
import { setCrumbs } from '$lib/shell/crumbs';
import Page from '$lib/shell/Page';
import { pageKeys } from '$lib/shell/pageCommands';
import Button from '$lib/ui/Button';
import Dialog from '$lib/ui/Dialog';
import EmptyState from '$lib/ui/EmptyState';
import ErrorState from '$lib/ui/ErrorState';
import Ident from '$lib/ui/Ident';
import InfoButton from '$lib/ui/InfoButton';
import InfoRegion, { provideInfoSlot } from '$lib/ui/InfoRegion';
import { keyPrefs } from '$lib/ui/keyPrefs';
import Menu, { type MenuItem } from '$lib/ui/Menu';
import { motion } from '$lib/ui/motion';
import Segmented from '$lib/ui/Segmented';
import Select from '$lib/ui/Select';
import { statusWord } from '$lib/ui/StatusBadge';
import CompareTable, { copyRunCompareMarkdown, exportRunCompareCsv } from './compare/CompareTable';
import { compareState, DATA_CAVEAT, MAX, METRIC_OPTIONS, PROGRESS_HOW, SLOT_PATTERN, X_OPTIONS, X_PHONE, Y_OPTIONS } from './compare/state';
import { isEscapeBlocked, useAnnounce, useTimedFlag } from './routeUi';
import Callout from './run/Callout';

export { COMPARE_POLL_MS, startFrom } from './compare/state';

function AddRun(props: { candidates: Run[]; ids: string[]; setIds: (next: string[]) => void }) {
  return (
    <label class="add">
      <Plus size={14} strokeWidth={1.75} aria-hidden="true" /><span aria-hidden="true">Add run…</span>
      <select aria-label="Add a run to the comparison" onchange={(e) => { const el = e.currentTarget as HTMLSelectElement; if (el.value) props.setIds([...props.ids, el.value]); el.value = ''; }}>
        <option value="">Add run…</option>
        <For each={props.candidates} key={(c) => c.id}>{(c) => <option value={c().id}>{c().name} · {statusWord(c())}</option>}</For>
      </select>
    </label>
  );
}

function ManageSheet(props: { managing?: boolean; chosen: Run[]; startOf: (r: Run) => string | null; fill: (id: string) => string; slotOf: (id: string) => number; ids: string[]; setIds: (next: string[]) => void; candidates: Run[] }) {
  const managing = bindable(props, 'managing', false);
  return (
    <Dialog bind:open={managing} title="Runs in this comparison" description={`Open a run, take it out, or add another (up to ${MAX}).`}>
      <ul class="m-list">
        <For each={props.chosen} key={(r) => r.id}>
          {(r) => {
            const from = () => props.startOf(r());
            return (
              <li class="m-row" style={{ '--c': props.fill(r().id) }}>
                <i aria-hidden="true" data-pattern={SLOT_PATTERN[props.slotOf(r().id)]}></i>
                <span class="m-what"><span class="m-name">{r().name}</span>{' '}<span class="m-from" class:tuned={!!from()}>{from() ? <>Fine-tuned from <Ident value={from()!} /></> : FROM_SCRATCH}</span></span>
                <a class="m-act" href={href(`/runs/${r().id}`)} aria-label={`Open ${r().name}`} title="Open run"><ArrowUpRight size={16} aria-hidden="true" /></a>
                <button type="button" class="m-act" aria-label={`Remove ${r().name}`} title="Remove from the comparison" onclick={() => props.setIds(props.ids.filter((id) => id !== r().id))}><X size={16} aria-hidden="true" /></button>
              </li>
            );
          }}
        </For>
      </ul>
      {props.ids.length < MAX && props.candidates.length ? <div class="m-add"><AddRun candidates={props.candidates} ids={props.ids} setIds={props.setIds} /></div> : null}
    </Dialog>
  );
}

function RunChips(props: {
  baselineId?: string; hint: string | null; readoutAt: string; managing?: boolean; chosen: Run[]; valueOf: (id: string) => number | null;
  endOf: (id: string) => Series['end']; startOf: (r: Run) => string | null; pinned?: string | null; hovered?: string | null; fill: (id: string) => string;
  slotOf: (id: string) => number; ids: string[]; setIds: (next: string[]) => void; narrow: boolean; candidates: Run[];
  metricErrorOf?: (id: string) => unknown; retryingOf?: (id: string) => boolean; onRetryMetric?: (id: string) => void;
}) {
  const managing = bindable(props, 'managing', false), pinned = bindable(props, 'pinned', null), hovered = bindable(props, 'hovered', null);
  return (
    <div class="chips" role="group" aria-label="Runs being compared">
      <div class="chips-head">
        <span class="at num" class:hint={!!props.hint} aria-hidden="true">{props.hint ?? props.readoutAt}</span>{' '}
        <button type="button" class="manage" aria-haspopup="dialog" aria-expanded={managing.get()} onclick={() => managing.set(true)}>Edit</button>
      </div>
      <For each={props.chosen} key={(r) => r.id}>
        {(r, i) => {
          const v = () => props.valueOf(r().id), from = () => props.startOf(r()), end = () => props.endOf(r().id);
          const failed = () => props.metricErrorOf?.(r().id) !== undefined, retrying = () => !!props.retryingOf?.(r().id);
          return (
            <span class="chip" class:baseline={props.chosen.length > 1 && props.baselineId === r().id} class:pinned={pinned.get() === r().id} style={{ '--c': props.fill(r().id) }} onpointerenter={() => hovered.set(r().id)} onpointerleave={() => hovered.set(null)} onfocusin={() => hovered.set(r().id)} onfocusout={() => hovered.set(null)}>
              <button type="button" class="key" aria-pressed={pinned.get() === r().id} aria-keyshortcuts={keyPrefs.singleKeys && props.chosen.length >= 2 ? String(i() + 1) : undefined} title={pinned.get() === r().id ? 'Let the line fall back' : 'Keep this line in front'} onclick={() => pinned.set(pinned.peek() === r().id ? null : r().id)}>
                <i aria-hidden="true" data-pattern={SLOT_PATTERN[props.slotOf(r().id)]}></i><span class="nm">{r().name}</span>
              </button>{' '}
              <span class="v num">{v() === null ? '—' : metric(v())}{failed() || end() ? <span class="st"><span class="sep">{' · '}</span>{failed() ? 'metrics failed' : end()}</span> : null}</span>{' '}
              <span class="from" class:tuned={!!from()} title={from() ? `Fine-tuned from ${from()}` : FROM_SCRATCH} data-fact>{props.chosen.length > 1 && props.baselineId === r().id ? <span class="tag">Baseline · </span> : null}{from() ? <>From <Ident value={from()!} class="src" /></> : FROM_SCRATCH}</span>{' '}
              <span class="acts">
                <a class="open" href={href(`/runs/${r().id}`)} aria-label={`Open ${r().name}`} title="Open run"><ArrowUpRight size={12} /></a>{' '}
                {failed() && props.onRetryMetric ? <><button type="button" class="rm" aria-label={`Retry metrics for ${r().name}`} title="Retry metrics" disabled={retrying()} onclick={() => props.onRetryMetric?.(r().id)}><RotateCw size={12} /></button>{' '}</> : null}
                <button class="rm" aria-label={`Remove ${r().name}`} onclick={() => props.setIds(props.ids.filter((id) => id !== r().id))}><X size={12} /></button>
              </span>
            </span>
          );
        }}
      </For>
      {!props.narrow && props.ids.length < MAX && props.candidates.length ? <AddRun candidates={props.candidates} ids={props.ids} setIds={props.setIds} /> : null}
    </div>
  );
}

export default function RunCompare() {
  setCrumbs({ label: 'Runs', path: '/runs' }, { label: 'Compare' });

  const s = compareState(), now = new Now(() => s.runsStale.get()), axisInfo = provideInfoSlot('cmp-axis-info');
  const { flag: copiedMd, trigger: markCopiedMd } = useTimedFlag(), { liveNote, announce, isAlive } = useAnnounce();
  const datasetNotice = () => (
    <>{!s.sameData.get() && s.chosen.get().length > 1 ? <Callout icon={TriangleAlert} tone="warning" runIn title="Different datasets" label="Run comparison">{DATA_CAVEAT}</Callout> : null}</>
  );
  const exportInput = () => ({
    chosen: s.chosen.peek(), baselineId: s.baselineId.peek(), datasets: s.datasets.data,
    runsUpdated: s.runs.updated ?? undefined, runsStale: s.runsStale.peek(), metrics: s.metrics.data, sameData: s.sameData.peek(), startOf: s.startOf,
  });
  const onDownloadCsv = () => { const msg = exportRunCompareCsv(exportInput()); if (msg) announce(msg); };
  const onCopyMarkdown = async () => { const msg = await copyRunCompareMarkdown(exportInput()); if (msg && isAlive()) { markCopiedMd(); announce(msg); } };
  const canExport = computed(() => s.chosen.get().length >= 2);
  const exportItems: MenuItem[] = [
    { label: 'Copy Markdown', icon: Copy, onclick: () => void onCopyMarkdown() },
    { label: 'Download CSV', icon: Download, onclick: onDownloadCsv },
  ];

  pageKeys((k) => {
    if (document.querySelector('[aria-expanded="true"][aria-haspopup], [role="menu"]')) return false;
    const list = s.chosen.peek(), target = list.length >= 2 && k >= '1' && k <= '4' ? list[Number(k) - 1] : undefined;
    if (!target) return false;
    s.hovered.set(null); s.pinned.set((p) => (p === target.id ? null : target.id));
    return true;
  });

  onDocument('keydown', (e) => {
    if (e.key !== 'Escape' || e.repeat || e.defaultPrevented || e.isComposing || e.ctrlKey || e.metaKey || e.altKey || e.shiftKey || isTyping(e) || !keyPrefs.singleKeys || isEscapeBlocked()) return;
    const p = s.pinned.peek();
    if (p !== null && s.chosen.peek().some((x) => x.id === p)) (e.preventDefault(), s.pinned.set(null));
  });

  const missingNotice = () => {
    const dropped = () => s.dropped.get();
    return (
      <>
        {dropped().length ? (
          <p class="caveat stale-note" role="status" data-missing-runs>
            <span>
              {dropped().length === 1 ? 'Removed missing run from this comparison: ' : `Removed ${dropped().length} missing runs from this comparison: `}
              <For each={dropped()} key={(id) => id}>{(id, i) => <>{i() > 0 ? ', ' : null}<Ident value={id()} /></>}</For>.
            </span>{' '}
            <Button size="sm" variant="ghost" onclick={() => s.dropped.set([])}>Dismiss</Button>
          </p>
        ) : null}
      </>
    );
  };

  const chips = () => (
    <RunChips baselineId={s.baselineId.get() ?? s.chosen.get()[0]?.id} hint={s.hint.get()} readoutAt={s.readoutAt.get()}
      bind:managing={s.managing} chosen={s.chosen.get()} valueOf={s.valueOf} endOf={s.endOf} startOf={s.startOf}
      bind:pinned={s.pinned} bind:hovered={s.hovered} fill={s.fill} slotOf={s.slotOf} ids={s.ids.get()} setIds={s.setIds}
      narrow={s.narrow()} candidates={s.candidates.get()} metricErrorOf={(id) => s.metricErrors.get()[id]}
      retryingOf={(id) => !!s.retryingMetric.get()[id]} onRetryMetric={(id) => void s.fetchRunMetrics(id)} />
  );

  const plot = () => {
    const failed = () => s.failedRuns.get(), fit = () => s.fit.get(), isEpoch = () => s.x.get() === 'epoch';
    return (
      <>
        {s.metrics.stale !== undefined && s.metrics.data ? (
          <p class="caveat stale-note" role="status">
            Could not refresh these runs' metrics: the curves may be behind. Trying again…{' '}
            <Button size="sm" variant="ghost" onclick={() => void s.metrics.refresh()}>Retry</Button>
          </p>
        ) : failed().length && s.metrics.data ? (
          <p class="caveat stale-note" role="status">
            <span>
              {s.failedWithCache.get()
                ? `Could not refresh these runs' metrics (${failed().map((r) => r.name).join(', ')}): the curves may be behind. Trying again…`
                : `Could not load metrics for ${failed().map((r) => r.name).join(', ')}. Other runs are shown.`}
            </span>{' '}
            <For each={failed()} key={(r) => r.id}>{(r) => (
              <Button size="sm" variant="ghost" loading={!!s.retryingMetric.get()[r().id]} onclick={() => void s.fetchRunMetrics(r().id)}>
                {failed().length === 1 ? 'Retry' : `Retry ${r().name}`}
              </Button>
            )}</For>
          </p>
        ) : null}
        {s.metrics.error ? (
          <ErrorState error={s.metrics.error} compact retry={() => s.metrics.refresh()} title="Could not load these runs' metrics" />
        ) : !s.metrics.data || !s.runs.data ? (
          <ChartSkeleton height={s.height.get()} legend={false} />
        ) : (
          <Key when={s.metricId.get()}>
            <div class="swap" in:fade={{ duration: motion(160) }}>
              <LineChart series={s.series.get()} height={s.height.get()} xDomain={s.xDomain.get()} xInteger={isEpoch()}
                yDomain={fit()?.domain} yTickValues={fit()?.ticks} yDecimals={fit()?.decimals} curve="monotone"
                valueFormat={(v) => metric(v)} xFormat={(v) => (isEpoch() ? String(Math.round(v)) : `${Math.round(v)}%`)}
                xTitle={(v) => (isEpoch() ? `Epoch ${Math.round(v)}` : `${v.toFixed(0)}% through`)}
                yLabel={s.yCaption.get()} bind:cursor={s.cursor} bind:hint={s.hint} legend={false}
                highlight={s.highlight.get()} recede endDots endLabels label={`${s.metricDef.get().label} for the compared runs`} />
            </div>
          </Key>
        )}
      </>
    );
  };

  return (
    <Page title="Compare runs" inlineActions
      sub={s.narrow() ? undefined : () => <span>Overlay the curves of up to four runs. Colours follow the run, not its rank.</span>}
      actions={canExport.get() ? () => <Menu icon={Download} text={s.narrow() ? undefined : 'Export'} label="Export run comparison" items={exportItems} /> : undefined}>
      <p class="sr-only" role="status" aria-live="polite">{liveNote.get()}</p>
      {s.runsStale.get() && s.runs.updated !== null ? (
        <Callout tone="warning" icon={TriangleAlert} title="Run updates paused" actions={() => (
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
          <EmptyState icon={GitCompare} title="Pick runs to compare" description="Add two to four runs, or select them on the Runs page."
            actions={() => <>{s.candidates.get().length ? <AddRun candidates={s.candidates.get()} ids={s.ids.get()} setIds={s.setIds} /> : <Button href={href('/runs')}>Go to Runs</Button>}</>} />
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
                    {s.x.get() === 'progress' ? <span class="i-slot"><InfoButton chart label="About the progress axis" text={s.progressWhy.get()} how={PROGRESS_HOW} /></span> : null}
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
            <CompareTable runsUpdated={s.runs.updated ?? undefined} runsStale={s.runsStale.get()} fill={s.fill}
              chosen={s.chosen.get()} ids={s.ids.get()} narrow={s.narrow()} datasets={s.datasets} metrics={s.metrics}
              sameData={s.sameData.get()} startOf={s.startOf} bind:showSame={s.showSame} bind:allRuns={s.allRuns}
              bind:otherAt={s.otherAt} bind:baselineId={s.baselineId} onCopyMarkdown={() => void onCopyMarkdown()}
              onDownloadCsv={onDownloadCsv} copiedMd={copiedMd.get()} />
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
  .about summary :global(svg) { flex-shrink: 0; color: var(--text-tertiary); transition: transform var(--dur-fast) var(--ease-standard); }
  .about[open] summary :global(svg) { transform: rotate(90deg); }
  .about summary:focus-visible { outline-offset: -2px; }
  .about-body { display: grid; gap: var(--space-2); padding-bottom: var(--space-1); font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-tertiary); }
  .about-axis { display: grid; gap: var(--space-2); justify-items: start; }
  .swap { min-width: 0; }
  @media (max-width: 767px) { .compare { gap: var(--space-2); padding: var(--space-3); } }
  .add { position: relative; display: inline-flex; align-items: center; align-self: center; justify-self: start; gap: var(--space-1-5); height: var(--control-md); padding: 0 var(--space-3); border-radius: var(--radius-md); border: 1px solid var(--line-default); background: var(--bg-raised); box-shadow: var(--shadow-sm); color: var(--text-primary); font-weight: var(--weight-medium); transition: background-color var(--dur-fast) var(--ease-standard), border-color var(--dur-fast) var(--ease-standard); }
  .add:hover { border-color: var(--line-strong); background: color-mix(in srgb, var(--bg-raised), var(--text-primary) 4%); }
  .add select { position: absolute; inset: 0; width: 100%; opacity: 0; cursor: pointer; }
  .add:has(select:focus-visible) { outline: 2px solid var(--focus); outline-offset: 2px; }
  .add select:focus-visible { outline: none; }
  .add option { background: var(--bg-overlay); }
  @media (pointer: coarse) { .add { min-height: 44px; } .add select { font-size: var(--type-lg-size); } }
  .m-list { display: grid; margin: 0 calc(-1 * var(--space-2)); }
  .m-row { display: grid; grid-template-columns: 16px minmax(0, 1fr) 44px 44px; align-items: center; column-gap: var(--space-2); min-height: 56px; padding: var(--space-1) var(--space-2); }
  .m-row + .m-row { border-top: 1px solid var(--line-subtle); }
  .m-row i, .chip i { flex-shrink: 0; width: 16px; height: 4px; border-radius: 2px; background: var(--c); box-shadow: inset 0 0 0 1px var(--chart-swatch-edge); }
  .m-row i { align-self: start; margin-top: 14px; /* grid-ok: on the name line, centred in the 56 px row */ }
  .m-what { display: grid; min-width: 0; }
  .m-name { font-weight: var(--weight-medium); overflow-wrap: break-word; }
  .m-from { font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-tertiary); overflow-wrap: anywhere; }
  .m-from.tuned, .from.tuned, .at.hint { color: var(--text-secondary); }
  .m-from :global(.ident) { font-size: var(--type-sm-size); }
  .m-act { display: grid; place-items: center; width: 44px; height: 44px; border-radius: var(--radius-md); color: var(--text-secondary); }
  .m-act:hover, .open:hover, .chip .rm:hover { background: var(--bg-hover); color: var(--text-primary); }
  .m-add { padding-top: var(--space-3); }
  .chips { display: grid; grid-template-columns: repeat(auto-fill, minmax(232px, 1fr)); gap: var(--space-2); align-items: stretch; }
  .chips-head { grid-column: 1 / -1; display: flex; align-items: center; justify-content: space-between; gap: var(--space-3); }
  .at { font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-tertiary); }
  .chip { position: relative; display: grid; grid-template-columns: minmax(0, 1fr) auto auto; grid-template-rows: auto auto; column-gap: var(--space-1); min-width: 0; padding: var(--space-1) var(--space-1) var(--space-1) var(--space-3); border-radius: var(--radius-md); background: var(--bg-panel); border: 1px solid var(--line-default); transition: border-color var(--dur-fast) var(--ease-standard), background-color var(--dur-fast) var(--ease-standard); }
  .chip:hover { border-color: var(--line-strong); }
  .chip.baseline { border-color: var(--line-strong); }
  .tag { color: var(--text-primary); font-weight: var(--weight-medium); }
  .chip.pinned { background: var(--bg-active); }
  .chip.pinned::before { content: ''; position: absolute; left: -1px; top: -1px; bottom: -1px; width: 2px; border-radius: var(--radius-md) 0 0 var(--radius-md); background: var(--text-primary); }
  .key { grid-column: 1; grid-row: 1 / 3; position: relative; display: flex; align-items: flex-start; gap: var(--space-2); padding: var(--space-1); margin-left: calc(-1 * var(--space-1)); border-radius: var(--radius-sm); min-width: 0; text-align: left; }
  .key:hover { background: var(--bg-hover); }
  .key i { margin-top: 8px; }
  i[data-pattern='dash'] { mask-image: repeating-linear-gradient(90deg, #000 0 5px, transparent 5px 7px); border-radius: 0; }
  i[data-pattern='dot'] { mask-image: repeating-linear-gradient(90deg, #000 0 3px, transparent 3px 5px); border-radius: 0; }
  .nm { font-weight: var(--weight-medium); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .chip .v { grid-column: 2; grid-row: 1; align-self: start; padding: var(--space-1) var(--space-1) 0 0; min-width: 3.2em; color: var(--text-primary); font-weight: var(--weight-medium); font-variant-numeric: tabular-nums; text-align: right; white-space: nowrap; }
  .chip .st { font-size: var(--type-sm-size); font-weight: var(--weight-regular); color: var(--text-tertiary); }
  .from { grid-column: 1 / 3; grid-row: 2; align-self: end; position: relative; min-width: 0; padding: 0 var(--space-1) var(--space-1) var(--space-6); pointer-events: none; font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-tertiary); }
  .from :global(.ident) { font-size: var(--type-sm-size); overflow-wrap: normal; word-break: normal; }
  .acts { grid-column: 3; grid-row: 1 / 3; display: grid; align-content: center; }
  .open, .chip .rm { display: grid; place-items: center; width: 24px; height: 24px; border-radius: var(--radius-sm); color: var(--text-tertiary); }
  .manage { display: none; }
  @media (min-width: 768px) and (max-width: 1279px) { .chips { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
  @media (pointer: coarse) { .chip .rm { position: relative; } .chip .rm::after { content: ''; position: absolute; inset: -8px; } }
  @media (max-width: 767px) {
    .chips { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 0 var(--space-2); }
    .chips-head { min-height: 32px; }
    .manage { display: inline-flex; align-items: center; height: 32px; padding: 0 var(--space-2); margin-right: calc(-1 * var(--space-2)); border-radius: var(--radius-sm); font-size: var(--type-sm-size); color: var(--text-secondary); }
    .manage:hover { color: var(--text-primary); }
    .chips .chip { display: block; min-height: 32px; padding: var(--space-1-5) var(--space-2) var(--space-1-5) calc(var(--space-2) + 18px); text-indent: -18px; border: 0; background: none; font-size: var(--type-sm-size); line-height: var(--type-sm-line); }
    .chips .chip.pinned { background: var(--bg-active); }
    .chips .chip.pinned::before { top: 0; bottom: 0; left: 0; }
    .chips .chip .key { display: inline; position: static; margin: 0 var(--space-1) 0 0; padding: 0; font: inherit; }
    .chips .chip .key:hover { background: none; }
    .chips .chip .key::after { content: ''; position: absolute; inset: 0; border-radius: var(--radius-md); }
    .chips .chip .key:focus-visible { outline: none; }
    .chips .chip .key:focus-visible::after { outline: 2px solid var(--focus); outline-offset: -2px; }
    .chips .chip .key i { display: inline-block; width: 12px; margin: 0 6px 0 0; vertical-align: middle; }
    .chips .nm { white-space: normal; overflow: visible; overflow-wrap: break-word; }
    .chips .chip .v { display: inline-block; min-width: 0; margin: 0; padding: 0; text-align: left; text-indent: 0; white-space: nowrap; pointer-events: none; }
    .chips .chip .from, .chips .chip .acts { display: none; }
  }
  @media (max-width: 767px) and (pointer: coarse) { .chips-head, .manage { min-height: 44px; } }
`;
