/** Dataset statistics tab: report exports, CLI curation, expandable Health findings, KPI strip, class balance, and histograms. */
import ArrowRight from '$icons/arrow-right';
import ChevronDown from '$icons/chevron-down';
import CircleAlert from '$icons/circle-alert';
import CircleCheck from '$icons/circle-check';
import Download from '$icons/download';
import FileJson from '$icons/file-json';
import Info from '$icons/info';
import TriangleAlert from '$icons/triangle-alert';
import X from '$icons/x';
import { computed, css, Dynamic, effect, For, signal } from 'fw';
import type { Dataset, DatasetStats, IssueCounts, IssueSeverity, Split } from '$lib/api/types';
import Histogram from '$lib/charts/Histogram.tsx';
import { classInk } from '$lib/design/classInk';
import { count, num } from '$lib/format';
import { href } from '$lib/router';
import Button from '$lib/ui/Button';
import InfoButton from '$lib/ui/InfoButton';
import Panel from '$lib/ui/Panel';
import DatasetCurateCli from './DatasetCurateCli';
import IssueList from './IssueList';
import { countBinLabel, findingLabel, healthChecks, imageCount, sizeBinLabel, swatchStyle, TINY_SIZE, type Severity } from './health';
import { exportDatasetReportCsv, exportDatasetReportJson } from './reportExport';

export interface StatsTabProps {
  dataset: Dataset;
  stats: DatasetStats;
  counts?: IssueCounts;
  version?: number;
  activeClass?: number;
  activeSplit?: 'all' | Split;
  onclass: (cls: number) => void;
  onclearclass?: () => void;
}

const ICONS = { danger: CircleAlert, warning: TriangleAlert, info: Info, ok: CircleCheck } satisfies Record<Severity, unknown>;
const SEV_WORD: Record<Severity, string> = { danger: 'Error', warning: 'Warning', info: 'Note', ok: 'OK' };
const evidenceNoun = (sev: IssueSeverity) => (sev === 'error' ? 'files' : sev === 'warning' ? 'warnings' : 'images');

function wrapWhenNarrow(node: HTMLElement) {
  const ro = new ResizeObserver(() => {
    node.classList.remove('wrap');
    node.classList.toggle('wrap', node.scrollWidth > node.clientWidth + 1);
  });
  ro.observe(node);
  return { destroy: () => ro.disconnect() };
}

export default function StatsTab(props: StatsTabProps) {
  const images = computed(() => imageCount(props.dataset));
  const health = computed(() => healthChecks(props.dataset, props.stats, props.counts));
  const findings = computed(() => health.get().filter((h) => h.severity !== 'ok'));
  const healthOpen = signal(false);
  const evidence = signal<string | null>(null);
  const curateOpen = signal(false);

  let prevDatasetId = props.dataset.id;
  effect(() => {
    if (props.dataset.id !== prevDatasetId) {
      prevDatasetId = props.dataset.id;
      curateOpen.set(false);
    }
  });

  const balance = computed(() =>
    props.stats.class_counts
      .map((c, cls) => ({ cls, count: c, name: props.dataset.classes[cls] ?? `class ${cls}` }))
      .sort((a, b) => b.count - a.count || a.cls - b.cls),
  );
  const maxCount = computed(() => Math.max(1, ...props.stats.class_counts));
  const ratio = computed(() => {
    const present = props.stats.class_counts.filter((c) => c > 0);
    return present.length >= 2 ? Math.max(...present) / Math.min(...present) : 1;
  });
  const share = (x: number) => (props.stats.boxes ? (x / props.stats.boxes) * 100 : 0);
  const perLast = computed(() => props.stats.boxes_per_image_hist.counts.length - 1);
  const classCount = computed(() => count(props.dataset.classes.length, 'class'));
  const pct = (x: number) => (images.get() ? `${((x / images.get()) * 100).toFixed(1)}% of images` : '');

  const listsEmpty = computed(() => findings.get().some((h) => h.id === 'empty'));
  const listsBroken = computed(() => findings.get().some((h) => h.id === 'broken'));
  const perImage = computed(() => (images.get() ? (props.stats.boxes / images.get()).toFixed(1) : '—'));
  const perImageMax = computed(() => {
    const h = props.stats.boxes_per_image_hist;
    for (let i = h.counts.length - 1; i >= 0; i--) {
      if ((h.counts[i] ?? 0) > 0) return countBinLabel(h.edges[i] ?? 0, h.edges[i + 1] ?? 0, i === h.counts.length - 1);
    }
    return null;
  });
  const presentClasses = computed(() => props.stats.class_counts.filter((c) => c > 0).length);
  const perClass = computed(() => (presentClasses.get() ? Math.round(props.stats.boxes / presentClasses.get()) : 0));

  const kpiCard = (label: string, value: string, sub: JSX.Element | string, subClass = 'k-sub num') => (
    <div class="kpi">
      <span class="k-label">{label}</span>
      <span class="k-value num">{value}</span>
      <span class={subClass}>{sub}</span>
    </div>
  );

  return (
    <div class="stats">
      <div class="report-bar" data-dataset-report-bar>
        <span class="report-title">Health &amp; class-balance report</span>
        <div class="report-actions">
          <Button size="sm" variant="ghost" icon={Download} data-dataset-report-export="csv" aria-label="Export dataset health report CSV" onclick={() => exportDatasetReportCsv(props.dataset, props.stats, props.counts)}>
            Export CSV
          </Button>
          <Button size="sm" variant="ghost" icon={FileJson} data-dataset-report-export="json" aria-label="Export dataset health report JSON" onclick={() => exportDatasetReportJson(props.dataset, props.stats, props.counts)}>
            Export JSON
          </Button>
          <Button size="sm" variant="ghost" aria-expanded={curateOpen.get()} data-stats-curate-toggle onclick={() => curateOpen.set(!curateOpen.peek())}>
            CLI
          </Button>
        </div>
        {curateOpen.get() ? (
          <DatasetCurateCli dataset={props.dataset} stats={props.stats} activeClass={props.activeClass} activeSplit={props.activeSplit} />
        ) : null}
      </div>

      {findings.get().length ? (
        <section class="health" id="ds-health" aria-labelledby="ds-health-title">
          <details bind:open={healthOpen}>
            <summary>
              <span class="h-title" id="ds-health-title">Health</span>
              {healthOpen.get() ? (
                <span class="h-count num">{findingLabel(findings.get().length)}</span>
              ) : (
                <span class="h-sum">
                  <For each={findings.get()} key={(h) => h.id}>
                    {(h) => (
                      <span class={`h-sev ${h().severity}`}>
                        <Dynamic component={ICONS[h().severity]} size={14} strokeWidth={2} aria-hidden="true" />
                        <span class="sr-only">{SEV_WORD[h().severity]}:</span>
                        <span class="wide">{h().short}</span>
                        <span class="narrow">{h().tiny}</span>
                      </span>
                    )}
                  </For>
                </span>
              )}
              <span class="h-more" aria-hidden="true">
                {healthOpen.get() ? 'Hide' : 'Details'}
                <ChevronDown size={14} strokeWidth={1.75} />
              </span>
            </summary>
            <ul class="hitems">
              <For each={findings.get()} key={(h) => h.id}>
                {(h) => {
                  const open = () => evidence.get() === h().id;
                  return (
                    <>
                      <li class={h().severity}>
                        <span class="hicon">
                          <Dynamic component={ICONS[h().severity]} size={16} strokeWidth={1.75} aria-hidden="true" />
                        </span>
                        <div class="htext">
                          <p class="htitle">
                            <span class="sr-only">{SEV_WORD[h().severity]}: </span>
                            {h().title}
                          </p>
                          <p class="hdetail">{h().detail}</p>
                          {h().issues || h().action ? (
                            <p class="hacts">
                              {h().issues ? (
                                <button type="button" class="haction" aria-expanded={open()} aria-controls={`ds-ev-${h().id}`} onclick={() => evidence.set(open() ? null : h().id)}>
                                  {open() ? 'Hide' : 'Show'} the {evidenceNoun(h().issues!)}
                                  <ChevronDown class="ev-chev" size={12} strokeWidth={2} aria-hidden="true" />
                                </button>
                              ) : null}
                              {h().action ? (
                                <a class="haction" href={href(h().action!.path)}>
                                  {h().action!.label}
                                  <ArrowRight size={12} strokeWidth={2} aria-hidden="true" />
                                </a>
                              ) : null}
                            </p>
                          ) : null}
                        </div>
                      </li>
                      {h().issues && open() ? (
                        <li class="evidence" id={`ds-ev-${h().id}`}>
                          <IssueList
                            datasetId={props.dataset.id} path={props.dataset.path} severity={h().issues}
                            kinds={h().kinds} severityFilter={false} counts={props.counts} version={props.version}
                          />
                        </li>
                      ) : null}
                    </>
                  );
                }}
              </For>
            </ul>
          </details>
        </section>
      ) : null}

      <section class="kpis" aria-label="Summary">
        <div class="kpi">
          <span class="k-label">Images</span>
          <span class="k-value num">{num(images.get())}</span>
          <span class="k-sub num splits" use:wrapWhenNarrow>
            <span class="wide">
              <span class="seg">{num(props.dataset.splits.train)} train<span class="sep">{' · '}</span></span>
              <span class="seg">{num(props.dataset.splits.val)} val · {num(props.dataset.splits.test)} test</span>
            </span>
            <span class="narrow">{listsBroken.get() ? `${num(props.dataset.splits.train)} train` : classCount.get()}</span>
          </span>
        </div>
        {kpiCard(
          'Boxes',
          num(props.stats.boxes),
          listsEmpty.get()
            ? `${count(images.get() - props.stats.empty_images, 'image')} with boxes`
            : <>{perImage.get()} per image{!listsBroken.get() ? <span class="wide">{` · ${classCount.get()}`}</span> : null}</>,
        )}
        {kpiCard(
          listsEmpty.get() ? 'Boxes per image' : 'Empty images',
          listsEmpty.get() ? perImage.get() : num(props.stats.empty_images),
          listsEmpty.get() ? (perImageMax.get() ? `mean · busiest ${perImageMax.get()}` : 'mean') : pct(props.stats.empty_images),
        )}
        {kpiCard(
          listsBroken.get() ? 'Classes' : 'Broken labels',
          listsBroken.get() ? num(props.dataset.classes.length) : num(props.stats.broken_labels),
          listsBroken.get() ? `~${count(perClass.get(), 'box')} per class` : 'all labels parse',
          listsBroken.get() ? 'k-sub num' : 'k-sub',
        )}
      </section>

      <Panel
        title="Class balance"
        meta={`boxes per class · ${ratio.get().toFixed(1)}× largest / smallest`}
        pad="none"
        id="ds-balance"
        actions={
          props.activeClass !== undefined && props.onclearclass
            ? () => (
                <button type="button" class="clear-cls" onclick={props.onclearclass}>
                  <span class="sw" style={swatchStyle(props.activeClass!, (props.stats.class_counts[props.activeClass!] ?? 0) === 0)} aria-hidden="true"></span>
                  <span class="truncate">{props.dataset.classes[props.activeClass!] ?? `class ${props.activeClass}`}</span>
                  <span class="clear-sep" aria-hidden="true">·</span>
                  <span class="clear-label">Clear filter</span>
                  <X size={12} strokeWidth={2} aria-hidden="true" />
                </button>
              )
            : undefined
        }
      >
        <ul class="bars">
          <For each={balance.get()} key={(b) => b.cls}>
            {(b) => {
              const active = () => props.activeClass === b().cls;
              return (
                <li>
                  <button
                    type="button" class:active={active()} class:absent={b().count === 0}
                    aria-current={active() ? 'true' : undefined} onclick={() => props.onclass(b().cls)}
                    aria-label={`${b().name}: ${count(b().count, 'box')}, ${share(b().count).toFixed(1)}%. ${active() ? 'Active filter; show images' : 'Show images'}`}
                  >
                    <span class="sw" style={swatchStyle(b().cls, b().count === 0)}></span>
                    <span class="cname truncate">{b().name}</span>
                    <span class="track">
                      <span class="fill sw" style:width={`${(b().count / maxCount.get()) * 100}%`} style:background={classInk(b().cls)}></span>
                    </span>
                    <span class="count num">{num(b().count)}</span>
                    <span class="pct num">{share(b().count).toFixed(1)}<small>%</small></span>
                    <span class="go" aria-hidden="true"><ArrowRight size={12} /></span>
                  </button>
                </li>
              );
            }}
          </For>
        </ul>
      </Panel>

      <div class="two">
        <Panel
          title="Box size"
          meta="boxes by size, % of the image side"
          id="ds-size"
          actions={() => (
            <InfoButton
              chart label="How box size is measured"
              text="A box's size as a share of the image's side: 10% is about a tenth of it."
              how="Size = √(box area ÷ image area). One bar per size range, finer near the 5% tiny-box line; a bar's height is its number of boxes."
            />
          )}
        >
          <Histogram
            edges={props.stats.box_size_hist.edges} counts={props.stats.box_size_hist.counts}
            binLabel={(lo, hi) => sizeBinLabel(lo, hi)} tickLabel={(lo, hi) => sizeBinLabel(lo, hi).replace('%', '')}
            label="Histogram of box sizes relative to the image side (square root of the area share), one bar per size range, with a marker at the 5% tiny-box threshold"
            color="var(--text-tertiary)" hoverColor="var(--text-primary)" height={180} marker={{ x: TINY_SIZE, label: 'tiny' }}
          />
        </Panel>
        <Panel title="Boxes per image" meta="images by their number of boxes" id="ds-per">
          <Histogram
            edges={props.stats.boxes_per_image_hist.edges} counts={props.stats.boxes_per_image_hist.counts}
            binLabel={(lo, hi, i) => countBinLabel(lo, hi, i === perLast.get())}
            label="Histogram of the number of boxes per image"
            color="var(--text-tertiary)" hoverColor="var(--text-primary)" unit="images" height={180}
          />
        </Panel>
      </div>
    </div>
  );
}

css`
  .stats { display: grid; gap: var(--space-4); }
  .report-bar, .health { background: var(--bg-panel); border: 1px solid var(--line-panel); border-radius: var(--radius-lg); }
  .report-bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: var(--space-2) var(--space-3);
    padding: var(--space-2) var(--space-3);
    min-width: 0;
  }
  .report-title { font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); font-weight: var(--weight-medium); }
  .report-actions { display: flex; flex-wrap: wrap; align-items: center; gap: var(--space-1); margin-left: auto; }
  summary {
    display: flex;
    align-items: baseline;
    gap: var(--space-2) var(--space-4);
    min-height: 40px;
    padding: var(--space-2) var(--space-3) var(--space-2) var(--space-4);
    border-radius: calc(var(--radius-lg) - 1px);
    cursor: pointer;
    list-style: none;
    transition: background-color var(--dur-fast) var(--ease-standard);
  }
  summary::-webkit-details-marker { display: none; }
  summary:hover { background: var(--bg-hover); }
  summary:focus-visible { outline-offset: -2px; }
  details[open] summary { border-radius: calc(var(--radius-lg) - 1px) calc(var(--radius-lg) - 1px) 0 0; }
  .h-title { font-size: var(--type-md-size); line-height: var(--type-md-line); font-weight: var(--weight-medium); white-space: nowrap; }
  .h-count { font-size: var(--type-sm-size); color: var(--text-tertiary); white-space: nowrap; }
  .h-sum { display: flex; flex-wrap: wrap; align-items: center; gap: var(--space-1) var(--space-4); min-width: 0; }
  .h-sev { display: inline-flex; align-items: center; gap: 6px; color: var(--text-secondary); white-space: nowrap; }
  .h-sev :global(svg), .hicon, .clear-sep, .clear-label, .clear-cls :global(svg) { flex-shrink: 0; }
  .h-sev.danger { color: var(--text-primary); }
  .danger .hicon, .h-sev.danger :global(svg) { color: var(--danger-text); }
  .warning .hicon, .h-sev.warning :global(svg) { color: var(--warning-text); }
  .info .hicon, .h-sev.info :global(svg) { color: var(--text-tertiary); }
  .h-more {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    margin-left: auto;
    font-size: var(--type-sm-size);
    color: var(--text-tertiary);
    white-space: nowrap;
  }
  .h-more :global(svg), .haction :global(.ev-chev) { transition: transform var(--dur-fast) var(--ease-standard); }
  details[open] .h-more :global(svg), .haction[aria-expanded='true'] :global(.ev-chev) { transform: rotate(180deg); }
  .hitems { display: grid; gap: var(--space-4); padding: var(--space-3) var(--space-4) var(--space-4); border-top: 1px solid var(--line-subtle); }
  .hitems li { display: grid; grid-template-columns: 16px minmax(0, 1fr); gap: var(--space-3); align-items: start; }
  @media (min-width: 768px) {
    .hitems { grid-template-columns: repeat(2, minmax(0, 1fr)); grid-auto-flow: row dense; gap: var(--space-4) var(--space-8); }
  }
  .hicon { display: grid; place-items: center; height: 20px; }
  .htext { display: grid; justify-items: start; gap: 2px; min-width: 0; }
  .hitems li.evidence { display: block; grid-column: 1 / -1; min-width: 0; margin-top: calc(-1 * var(--space-2)); padding-left: calc(16px + var(--space-3)); }
  .htitle, .cname { font-weight: var(--weight-medium); }
  .hdetail { max-inline-size: var(--measure); font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); }
  .hacts { display: flex; flex-wrap: wrap; gap: 0 var(--space-4); margin-top: 2px; }
  .haction { display: inline-flex; align-items: center; gap: 4px; min-height: 24px; font-size: var(--type-sm-size); font-weight: var(--weight-medium); color: var(--text-primary); white-space: nowrap; }
  .haction:hover { text-decoration: underline; text-underline-offset: 3px; text-decoration-color: var(--line-strong); }
  .kpis {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 1px;
    background: var(--line-subtle);
    background-clip: padding-box;
    border: 1px solid var(--line-panel);
    border-radius: var(--radius-lg);
    overflow: hidden;
  }
  .kpi { display: grid; grid-template-rows: 16px 32px minmax(16px, auto); gap: 6px; padding: var(--space-4); background: var(--bg-panel); min-width: 0; }
  .k-label, .k-sub { font-size: var(--type-sm-size); line-height: 16px; color: var(--text-secondary); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .k-value { font-size: var(--type-2xl-size); line-height: 32px; letter-spacing: var(--type-2xl-tracking); font-weight: var(--weight-semibold); }
  .splits:global(.wrap) { white-space: normal; }
  .splits:global(.wrap) .seg { display: block; }
  .splits:global(.wrap) .sep, .narrow { display: none; }
  .two { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: var(--space-4); }
  .bars { padding: 0 var(--space-2) var(--space-2); }
  .bars button {
    width: 100%;
    display: grid;
    grid-template-columns: 10px minmax(72px, 160px) minmax(0, 1fr) 64px 48px 12px;
    align-items: center;
    gap: var(--space-3);
    height: 36px;
    padding: 0 var(--space-2);
    border-radius: var(--radius-md);
    text-align: left;
    transition: background-color var(--dur-fast) var(--ease-standard);
  }
  .bars button:hover { background: var(--bg-hover); }
  .bars button.active { background: var(--bg-active); box-shadow: var(--select-bar); }
  .bars button.active .go { opacity: 1; color: var(--text-primary); }
  .clear-cls {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    max-width: min(240px, 100%);
    height: var(--control-sm);
    padding: 0 var(--space-2);
    border-radius: var(--radius-sm);
    border: 1px solid var(--text-tertiary);
    background: var(--bg-active);
    font-size: var(--type-sm-size);
    font-weight: var(--weight-medium);
    color: var(--text-primary);
    white-space: nowrap;
    transition: background-color var(--dur-fast) var(--ease-standard), border-color var(--dur-fast) var(--ease-standard);
  }
  @media (hover: hover) {
    .clear-cls:hover { background: var(--bg-hover); border-color: var(--line-strong); }
  }
  .clear-cls .truncate { min-width: 0; }
  .clear-sep, .pct small, .go { color: var(--text-tertiary); }
  .bars:hover button:not(:hover) .fill { opacity: 0.45; }
  .sw { width: 10px; height: 10px; border-radius: 2px; flex-shrink: 0; }
  .track { height: 12px; border-radius: 2px; background: var(--bg-active); overflow: hidden; }
  .fill { display: block; height: 100%; border-radius: 2px; transition: opacity var(--dur-fast) var(--ease-standard); }
  .count { text-align: right; }
  .pct { text-align: right; color: var(--text-secondary); }
  .pct small { font-size: var(--type-sm-size); }
  .go { opacity: 0; transition: opacity var(--dur-fast) var(--ease-standard); }
  .bars button:hover .go, .bars button:focus-visible .go { opacity: 1; }
  @media (pointer: coarse) {
    .bars button, summary, .clear-cls, .haction { min-height: 44px; }
    .hacts { margin-block: calc(var(--space-2) * -1); }
  }
  @media (max-width: 1023px) {
    .two { grid-template-columns: minmax(0, 1fr); }
    .wide { display: none; }
    .narrow { display: inline; }
  }
  @media (max-width: 767px) {
    details:not([open]) summary {
      display: grid;
      grid-template-columns: minmax(0, 1fr) auto;
      grid-template-areas: 'title more' 'sum sum';
      gap: var(--space-3);
      padding-block: var(--space-2) var(--space-3);
    }
    .h-title { grid-area: title; }
    .h-more { grid-area: more; }
    .h-sum { grid-area: sum; display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: var(--space-3); }
    .h-sev { white-space: normal; }
    .kpi { grid-template-rows: 16px 28px minmax(16px, auto); gap: 2px; padding: var(--space-3); }
    .k-value { font-size: var(--type-xl-size); line-height: 28px; letter-spacing: var(--type-xl-tracking); }
    .kpis { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .bars button { grid-template-columns: 10px minmax(56px, 88px) minmax(0, 1fr) 48px 44px; gap: var(--space-2); }
    .go { display: none; }
  }
`;
