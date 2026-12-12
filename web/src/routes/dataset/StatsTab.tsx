/** Dataset analytics UI: `StatsTab`, `IssueList` (`folo dataset check` issue reader), and `DatasetInsights` strip. */
import ArrowRight from '$icons/arrow-right';
import ChevronDown from '$icons/chevron-down';
import CircleAlert from '$icons/circle-alert';
import CircleCheck from '$icons/circle-check';
import Download from '$icons/download';
import FileJson from '$icons/file-json';
import Info from '$icons/info';
import TriangleAlert from '$icons/triangle-alert';
import X from '$icons/x';
import { bindable, computed, css, defaults, Dynamic, effect, For, Index, Show, signal, untrack } from 'fw';
import type { Api } from '$lib/api/client';
import { hub } from '$lib/api/index';
import { Resource } from '$lib/api/resource';
import type { Dataset, DatasetIssue, DatasetIssues, DatasetIssuesQuery, DatasetStats, IssueCounts, IssueKind, IssueSeverity, Split } from '$lib/api/types';
import Histogram from '$lib/charts/Histogram.tsx';
import { classInk } from '$lib/design/classInk';
import { compact, count, num } from '$lib/format';
import { href } from '$lib/router';
import { quote } from '$lib/trainCli';
import Button from '$lib/ui/Button';
import CommandLine from '$lib/ui/CommandLine';
import ErrorState from '$lib/ui/ErrorState';
import InfoButton from '$lib/ui/InfoButton';
import Panel from '$lib/ui/Panel';
import Segmented from '$lib/ui/Segmented';
import Select from '$lib/ui/Select';
import Skeleton from '$lib/ui/Skeleton';
import DatasetCurateCli from './DatasetCurateCli';
import {
  computeDatasetInsights, countBinLabel, exportDatasetReportCsv, exportDatasetReportJson, FEW_BOXES, findingLabel,
  healthChecks, imageCount, ISSUE_NOUN, issueAuditTag, issueCaption, KIND_LABEL, kindLabel, KINDS, sizeBinLabel,
  swatchStyle, TINY_SIZE, type InsightTone, type Severity,
} from './health';

export { issueAuditTag, issueCaption, KIND_LABEL, kindLabel, KINDS };

// ---------- IssueList ----------
export interface LoadedIssues {
  total: number;
  list: DatasetIssue[];
  byKind?: Partial<Record<IssueKind, number>>;
  counts?: IssueCounts;
}
type Read = Pick<Api, 'datasetIssues'>;
const byPlace = (a: DatasetIssue, b: DatasetIssue) => (a.file === b.file ? (a.line ?? 0) - (b.line ?? 0) : a.file < b.file ? -1 : 1);
const pickByKind = (severity: IssueSeverity, c: IssueCounts) =>
  Object.fromEntries(KINDS[severity].filter((k) => c.by_kind[k]).map((k) => [k, c.by_kind[k]!]));

async function drainPages(api: Read, id: string, q: DatasetIssuesQuery, cap: number, list: DatasetIssue[], first: DatasetIssues, signal?: AbortSignal) {
  let r = first;
  for (let offset = 0; ; ) {
    list.push(...r.issues.slice(0, Math.max(0, cap - list.length)));
    offset += r.issues.length;
    if (!r.issues.length || offset >= r.total || list.length >= cap) return;
    r = await api.datasetIssues(id, { ...q, offset, limit: 1000 }, signal);
  }
}

/** Loads issues for `severity` (or one `kind`) up to `cap`, falling back to per-kind reads on older servers. */
export async function loadIssues(api: Read, id: string, severity: IssueSeverity, cap = 2000, signal?: AbortSignal, kind?: IssueKind): Promise<LoadedIssues> {
  const list: DatasetIssue[] = [];
  const q: DatasetIssuesQuery = kind ? { kind } : { severity };
  const first = await api.datasetIssues(id, { ...q, offset: 0, limit: 1000 }, signal);
  let out: LoadedIssues;
  if (kind || first.counts) {
    await drainPages(api, id, q, cap, list, first, signal);
    out = { total: first.total, list, counts: first.counts, byKind: first.counts ? pickByKind(severity, first.counts) : undefined };
  } else {
    let total = 0;
    const byKind: Partial<Record<IssueKind, number>> = {};
    for (const k of KINDS[severity]) {
      const kq = { kind: k };
      const r = await api.datasetIssues(id, { ...kq, offset: 0, limit: 1000 }, signal);
      total += r.total;
      if (r.total) byKind[k] = r.total;
      await drainPages(api, id, kq, cap, list, r, signal);
    }
    out = { total, list, byKind };
  }
  list.sort(byPlace);
  return out;
}

/** Loads a subset of kinds within `severity` and merges them in dataset order. */
export async function loadKinds(api: Read, id: string, severity: IssueSeverity, kinds: readonly IssueKind[], cap = 2000, signal?: AbortSignal): Promise<LoadedIssues> {
  const parts = await Promise.all(kinds.map((k) => loadIssues(api, id, severity, cap, signal, k)));
  const byKind: Partial<Record<IssueKind, number>> = {};
  kinds.forEach((k, i) => parts[i]!.total && (byKind[k] = parts[i]!.total));
  return { total: parts.reduce((a, p) => a + p.total, 0), list: parts.flatMap((p) => p.list).sort(byPlace).slice(0, cap), byKind, counts: parts[0]?.counts };
}

export interface IssueListProps {
  datasetId: string; path: string; severity?: IssueSeverity; severityFilter?: boolean;
  counts?: IssueCounts; kinds?: readonly IssueKind[]; version?: number;
}
const ISSUE_PAGE = 50, ISSUE_CAP = 2000;

export function IssueList(props: IssueListProps) {
  const p = defaults(props, { severityFilter: true });
  const severity = bindable(props, 'severity', 'error' as IssueSeverity);
  const sev = computed(() => severity.get());
  const kind = signal<'all' | IssueKind>('all'), shown = signal(ISSUE_PAGE);

  const res = new Resource((s) => {
    void p.version;
    return kind.get() === 'all' && p.kinds
      ? loadKinds(hub.api, p.datasetId, sev.get(), p.kinds, ISSUE_CAP, s)
      : loadIssues(hub.api, p.datasetId, sev.get(), ISSUE_CAP, s, kind.get() === 'all' ? undefined : (kind.get() as IssueKind));
  });
  const list = computed<DatasetIssue[]>(() => res.data?.list ?? []);
  const total = computed(() => res.data?.total ?? 0);
  const known = computed(() => res.data?.counts ?? p.counts);
  const lastByKind = signal<Partial<Record<IssueKind, number>>>({});

  effect.pre(() => { void sev.get(); untrack(() => { kind.set('all'); shown.set(ISSUE_PAGE); lastByKind.set({}); }); });
  effect(() => { const b = res.data?.byKind; if (b && (known.get() || kind.get() === 'all')) lastByKind.set(b); });

  const byKind = computed<Partial<Record<IssueKind, number>>>(() => (known.get() ? pickByKind(sev.get(), known.get()!) : lastByKind.get()));
  const kinds = computed(() => KINDS[sev.get()].filter((k) => byKind.get()[k] && (!p.kinds || p.kinds.includes(k))));
  const sevOptions = computed(() =>
    (['error', 'warning', 'info'] as const).map((v) => ({
      value: v, label: v === 'error' ? 'Errors' : v === 'warning' ? 'Warnings' : 'Notes',
      meta: known.get() ? num(known.get()![v]) : undefined,
    })),
  );
  const kindOptions = computed(() => [
    { value: 'all' as const, label: `All ${ISSUE_NOUN[sev.get()][0]} types` },
    ...kinds.get().map((k) => ({ value: k, label: `${KIND_LABEL[k]} · ${num(byKind.get()[k])}` })),
  ]);
  const where = (i: DatasetIssue) => (i.line !== null ? `${i.file}:${i.line}` : i.file);
  const cli = computed(() => `folo dataset check ${quote(p.path)} --fix-dry-run --json`);

  return (
    <div class="issues">
      {p.severityFilter || kinds.get().length > 1 || kind.get() !== 'all' ? (
        <div class="filters">
          {p.severityFilter ? <Segmented label="Severity" size="sm" value={sev.get()} options={sevOptions.get()} onchange={(v) => severity.set(v)} /> : null}
          {kinds.get().length > 1 || kind.get() !== 'all' ? (
            <span class="kind"><Select size="sm" label="Check type" bind:value={kind} onchange={() => shown.set(ISSUE_PAGE)} options={kindOptions.get()} /></span>
          ) : null}
        </div>
      ) : null}
      {res.error && !res.data ? (
        <ErrorState error={res.error} retry={() => res.refresh()} compact title="Could not load the issues" />
      ) : !res.data || res.loading ? (
        <div class="sk"><Skeleton h="16px" /><Skeleton h="16px" /><Skeleton h="16px" /></div>
      ) : total.get() === 0 ? (
        <p class="none">No {ISSUE_NOUN[sev.get()][1]} in the latest check.</p>
      ) : (
        <>
          {p.severityFilter || kind.get() !== 'all' ? (
            <p class="caption num">{issueCaption(sev.get(), total.get(), kind.get() === 'all' ? undefined : (kind.get() as IssueKind), !p.severityFilter)}</p>
          ) : null}
          <ul>
            <Index each={list.get().slice(0, shown.get())}>
              {(i) => {
                const auditTag = () => issueAuditTag(i());
                const showKindTag = () => kind.get() === 'all' && kinds.get().length > 1;
                return (
                  <li>
                    <span class="file mono" title={where(i())}>{where(i())}</span>
                    <span class="msg">
                      {showKindTag() ? <span class="tag" data-issue-kind={i().kind}>{kindLabel(i().kind)}</span> : null}
                      {auditTag() ? <span class="tag audit" data-issue-audit-tag>{auditTag()}</span> : null}
                      {i().message}
                      {i().fix ? <span class="fix">Fix: {i().fix}</span> : null}
                    </span>
                  </li>
                );
              }}
            </Index>
          </ul>
          {list.get().length > shown.get() ? (
            <button type="button" class="more" onclick={() => shown.set((s) => s + ISSUE_PAGE)}>
              Show {num(Math.min(ISSUE_PAGE, list.get().length - shown.get()))} more of {num(list.get().length - shown.get())}
            </button>
          ) : null}
          {total.get() > list.get().length ? (
            <p class="none">Showing the first {num(list.get().length)} of {num(total.get())}; the command below lists them all.</p>
          ) : null}
        </>
      )}
      <CommandLine command={cli.get()} label="The dataset check command" copied="It prints every issue with its fix as JSON, and changes nothing." />
    </div>
  );
}

// ---------- DatasetInsights ----------
export interface DatasetInsightsProps {
  dataset: Dataset; stats: DatasetStats; counts?: IssueCounts;
  activeClass: number | undefined; activeSplit: 'all' | Split;
  onSelectClass: (cls: number | undefined) => void; onSelectSplit: (split: 'all' | Split) => void; onOpenStats: () => void;
}
const TONE_ICON = { danger: CircleAlert, warning: TriangleAlert, ok: CircleCheck } satisfies Record<InsightTone, unknown>;
const fmtPct = (pct: number) => (pct > 0 && pct < 1 ? '<1%' : `${Math.round(pct)}%`);

export function DatasetInsights(props: DatasetInsightsProps) {
  const data = computed(() => computeDatasetInsights(props.dataset, props.stats, props.counts));
  const d = () => data.get();
  const balanceHeadline = computed(() => {
    const x = d();
    if (x.missingClasses.length > 0) return `${count(x.missingClasses.length, 'class')} unboxed`;
    if (x.imbalanced && x.imbalanceRatio !== null) return `${x.imbalanceRatio.toFixed(1)}× class imbalance`;
    if (x.underrepresented.length > 0) return `${x.underrepresented.length} rare ${x.underrepresented.length === 1 ? 'class' : 'classes'} (<${FEW_BOXES})`;
    if (x.imbalanceRatio !== null) return `${x.imbalanceRatio.toFixed(1)}× balanced`;
    return x.presentClasses.length === 1 ? `1 class · ${compact(x.presentClasses[0]!.count)} boxes` : 'No annotations';
  });
  const jumpTarget = computed<{ cls: number; name: string; label: string; absent: boolean; attr: 'missing' | 'rarest' } | null>(() => {
    const x = d();
    if (x.missingClasses.length > 0) { const m = x.missingClasses[0]!; return { cls: m.cls, name: m.name, label: '0 boxes', absent: true, attr: 'missing' }; }
    const t = x.underrepresented[0] ?? x.rarest ?? null;
    return t ? { cls: t.cls, name: t.name, label: x.underrepresented.length > 0 ? 'Inspect rarest' : 'Rarest', absent: false, attr: 'rarest' } : null;
  });
  const nonZeroSplits = computed(() => d().splits.filter((s) => s.count > 0));
  const isCleanQuality = computed(() => {
    const x = d();
    return x.brokenLabels === 0 && x.imageErrors === 0 && x.emptyImages === 0 && !x.tinyWarn &&
      x.checkErrors === 0 && x.checkWarnings === 0 && x.duplicateImages === 0 && x.duplicateLabels === 0;
  });
  const curateOpen = signal(false);
  let prevDatasetId = props.dataset.id;
  effect(() => { if (props.dataset.id !== prevDatasetId) { prevDatasetId = props.dataset.id; curateOpen.set(false); } });

  return (
    <section class="insights" aria-label="Dataset class balance and annotation quality" data-dataset-insights>
      <div class="seg balance">
        <span class={`headline ${d().balanceTone}`}>
          <Dynamic component={TONE_ICON[d().balanceTone]} size={14} strokeWidth={2} aria-hidden="true" />
          <span class="num">{balanceHeadline.get()}</span>
        </span>
        {d().mostCommon && d().rarest ? (
          <span class="detail num" title={`${d().mostCommon!.name}: ${num(d().mostCommon!.count)} boxes · ${d().rarest!.name}: ${num(d().rarest!.count)} boxes`}>
            <span class="truncate">{d().mostCommon!.name}</span> {compact(d().mostCommon!.count)}
            <span class="sep" aria-hidden="true">vs</span>
            <span class="truncate">{d().rarest!.name}</span> {compact(d().rarest!.count)}
          </span>
        ) : null}
        <Show when={jumpTarget.get()}>
          {(t) => {
            const selected = () => props.activeClass === t().cls;
            return (
              <button
                type="button" class="jump" class:active={selected()} aria-pressed={selected()}
                data-inspect-missing={t().attr === 'missing' ? '' : undefined}
                data-inspect-rarest={t().attr === 'rarest' ? '' : undefined}
                onclick={() => props.onSelectClass(selected() ? undefined : t().cls)}
              >
                <span class="sw" style={swatchStyle(t().cls, t().absent)} aria-hidden="true"></span>
                <span>{t().label}: <b>{t().name}</b></span>
                {selected() ? <X size={12} strokeWidth={2} aria-hidden="true" /> : null}
              </button>
            );
          }}
        </Show>
      </div>

      <div class="seg quality">
        <span class={`headline ${d().qualityTone}`}>
          <Dynamic component={TONE_ICON[d().qualityTone]} size={14} strokeWidth={2} aria-hidden="true" />
          <span>{isCleanQuality.get() ? 'Labels clean' : 'Quality'}</span>
        </span>
        <span class="facts num">
          {d().boxesPerImage !== null ? <span class="fact">{d().boxesPerImage!.toFixed(1)} boxes/img</span> : null}
          {d().brokenLabels > 0 ? <span class="fact danger">{num(d().brokenLabels)} broken</span> : null}
          {d().brokenLabels > 0 && d().imageErrors > 0 ? <span class="fact danger">{num(d().imageErrors)} unreadable</span>
            : d().brokenLabels === 0 && d().checkErrors > 0 ? <span class="fact danger">{count(d().checkErrors, 'file error', 'file errors')}</span> : null}
          {d().emptyImages > 0 ? <span class="fact" class:warn={d().emptyWarn} data-empty-indicator>{num(d().emptyImages)} empty ({fmtPct(d().emptyPct)})</span> : null}
          {d().tinyWarn ? <span class="fact warn">{Math.round(d().tinyBoxPct)}% tiny</span> : null}
          {d().duplicateImages > 0 ? <span class="fact warn" data-duplicate-images>{count(d().duplicateImages, 'duplicate image', 'duplicate images')}</span> : null}
          {d().duplicateLabels > 0 ? <span class="fact warn" data-duplicate-labels>{count(d().duplicateLabels, 'duplicate label', 'duplicate labels')}</span> : null}
          {d().duplicateImages === 0 && d().duplicateLabels === 0 && d().checkWarnings > 0 ? <span class="fact warn">{count(d().checkWarnings, 'warning')}</span>
            : d().otherCheckWarnings > 0 ? <span class="fact warn">{count(d().otherCheckWarnings, 'other warning', 'other warnings')}</span> : null}
        </span>
        <button type="button" class="stats-link" onclick={props.onOpenStats}>Stats<ArrowRight size={12} strokeWidth={2} aria-hidden="true" /></button>
        <button type="button" class="stats-link curate-btn" class:open={curateOpen.get()} aria-expanded={curateOpen.get()} data-curate-toggle onclick={() => curateOpen.set(!curateOpen.peek())}>
          CLI<ChevronDown size={12} strokeWidth={2} aria-hidden="true" />
        </button>
      </div>

      {nonZeroSplits.get().length > 0 ? (
        <div class="seg splits">
          <span class="split-bar" aria-hidden="true">
            <For each={nonZeroSplits.get()} key={(s) => s.split}>{(s) => <span class={`sbar ${s().split}`} style:width={`${Math.max(4, s().pct)}%`}></span>}</For>
          </span>
          <span class="split-pills num" role="group" aria-label="Split breakdown">
            <For each={nonZeroSplits.get()} key={(s) => s.split}>
              {(s) => {
                const active = () => props.activeSplit === s().split;
                return (
                  <button type="button" class="spill" class:active={active()} aria-pressed={active()} onclick={() => props.onSelectSplit(active() ? 'all' : s().split)}>
                    <span class={`sdot ${s().split}`} aria-hidden="true"></span>
                    {s().split} {fmtPct(s().pct)}
                  </button>
                );
              }}
            </For>
            {d().noVal && d().totalImages > 0 ? <span class="no-val">no val</span> : null}
          </span>
        </div>
      ) : null}

      {curateOpen.get() ? <DatasetCurateCli dataset={props.dataset} stats={props.stats} activeClass={props.activeClass} activeSplit={props.activeSplit} /> : null}
    </section>
  );
}

// ---------- StatsTab ----------
export interface StatsTabProps {
  dataset: Dataset; stats: DatasetStats; counts?: IssueCounts; version?: number;
  activeClass?: number; activeSplit?: 'all' | Split;
  onclass: (cls: number) => void; onclearclass?: () => void;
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
  const healthOpen = signal(false), evidence = signal<string | null>(null), curateOpen = signal(false);

  let prevDatasetId = props.dataset.id;
  effect(() => { if (props.dataset.id !== prevDatasetId) { prevDatasetId = props.dataset.id; curateOpen.set(false); } });

  const balance = computed(() =>
    props.stats.class_counts
      .map((c, cls) => ({ cls, count: c, name: props.dataset.classes[cls] ?? `class ${cls}` }))
      .sort((a, b) => b.count - a.count || a.cls - b.cls),
  );
  const maxCount = computed(() => Math.max(1, ...props.stats.class_counts));
  const ratio = computed(() => { const p = props.stats.class_counts.filter((c) => c > 0); return p.length >= 2 ? Math.max(...p) / Math.min(...p) : 1; });
  const share = (x: number) => (props.stats.boxes ? (x / props.stats.boxes) * 100 : 0);
  const perLast = computed(() => props.stats.boxes_per_image_hist.counts.length - 1);
  const classCount = computed(() => count(props.dataset.classes.length, 'class'));
  const pct = (x: number) => (images.get() ? `${((x / images.get()) * 100).toFixed(1)}% of images` : '');
  const listsEmpty = computed(() => findings.get().some((h) => h.id === 'empty'));
  const listsBroken = computed(() => findings.get().some((h) => h.id === 'broken'));
  const perImage = computed(() => (images.get() ? (props.stats.boxes / images.get()).toFixed(1) : '—'));
  const perImageMax = computed(() => {
    const h = props.stats.boxes_per_image_hist;
    for (let i = h.counts.length - 1; i >= 0; i--) if ((h.counts[i] ?? 0) > 0) return countBinLabel(h.edges[i] ?? 0, h.edges[i + 1] ?? 0, i === h.counts.length - 1);
    return null;
  });
  const presentClasses = computed(() => props.stats.class_counts.filter((c) => c > 0).length);
  const perClass = computed(() => (presentClasses.get() ? Math.round(props.stats.boxes / presentClasses.get()) : 0));

  const kpiCard = (label: string, value: string, sub: JSX.Element | string, subClass = 'k-sub num') => (
    <div class="kpi"><span class="k-label">{label}</span><span class="k-value num">{value}</span><span class={subClass}>{sub}</span></div>
  );

  return (
    <div class="stats">
      <div class="report-bar" data-dataset-report-bar>
        <span class="report-title">Health &amp; class-balance report</span>
        <div class="report-actions">
          <Button size="sm" variant="ghost" icon={Download} data-dataset-report-export="csv" aria-label="Export CSV dataset health report" onclick={() => exportDatasetReportCsv(props.dataset, props.stats, props.counts)}>Export CSV</Button>
          <Button size="sm" variant="ghost" icon={FileJson} data-dataset-report-export="json" aria-label="Export JSON dataset health report" onclick={() => exportDatasetReportJson(props.dataset, props.stats, props.counts)}>Export JSON</Button>
          <Button size="sm" variant="ghost" aria-expanded={curateOpen.get()} data-stats-curate-toggle onclick={() => curateOpen.set(!curateOpen.peek())}>CLI</Button>
        </div>
        {curateOpen.get() ? <DatasetCurateCli dataset={props.dataset} stats={props.stats} activeClass={props.activeClass} activeSplit={props.activeSplit} /> : null}
      </div>

      {findings.get().length ? (
        <section class="health" id="ds-health" aria-labelledby="ds-health-title">
          <details bind:open={healthOpen}>
            <summary>
              <span class="h-title" id="ds-health-title">Health</span>
              {healthOpen.get() ? <span class="h-count num">{findingLabel(findings.get().length)}</span> : (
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
              <span class="h-more" aria-hidden="true">{healthOpen.get() ? 'Hide' : 'Details'}<ChevronDown size={14} strokeWidth={1.75} /></span>
            </summary>
            <ul class="hitems">
              <For each={findings.get()} key={(h) => h.id}>
                {(h) => {
                  const open = () => evidence.get() === h().id;
                  return (
                    <>
                      <li class={h().severity}>
                        <span class="hicon"><Dynamic component={ICONS[h().severity]} size={16} strokeWidth={1.75} aria-hidden="true" /></span>
                        <div class="htext">
                          <p class="htitle"><span class="sr-only">{SEV_WORD[h().severity]}: </span>{h().title}</p>
                          <p class="hdetail">{h().detail}</p>
                          {h().issues || h().action ? (
                            <p class="hacts">
                              {h().issues ? (
                                <button type="button" class="haction" aria-expanded={open()} aria-controls={`ds-ev-${h().id}`} onclick={() => evidence.set(open() ? null : h().id)}>
                                  {open() ? 'Hide' : 'Show'} the {evidenceNoun(h().issues!)}
                                  <ChevronDown class="ev-chev" size={12} strokeWidth={2} aria-hidden="true" />
                                </button>
                              ) : null}
                              {h().action ? <a class="haction" href={href(h().action!.path)}>{h().action!.label}<ArrowRight size={12} strokeWidth={2} aria-hidden="true" /></a> : null}
                            </p>
                          ) : null}
                        </div>
                      </li>
                      {h().issues && open() ? (
                        <li class="evidence" id={`ds-ev-${h().id}`}>
                          <IssueList datasetId={props.dataset.id} path={props.dataset.path} severity={h().issues} kinds={h().kinds} severityFilter={false} counts={props.counts} version={props.version} />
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
        {kpiCard('Boxes', num(props.stats.boxes), listsEmpty.get()
          ? `${count(images.get() - props.stats.empty_images, 'image')} with boxes`
          : <>{perImage.get()} per image{!listsBroken.get() ? <span class="wide">{` · ${classCount.get()}`}</span> : null}</>)}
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
        title="Class balance" meta={`boxes per class · ${ratio.get().toFixed(1)}× largest / smallest`} pad="none" id="ds-balance"
        actions={props.activeClass !== undefined && props.onclearclass ? () => (
          <button type="button" class="clear-cls" onclick={props.onclearclass}>
            <span class="sw" style={swatchStyle(props.activeClass!, (props.stats.class_counts[props.activeClass!] ?? 0) === 0)} aria-hidden="true"></span>
            <span class="truncate">{props.dataset.classes[props.activeClass!] ?? `class ${props.activeClass}`}</span>
            <span class="clear-sep" aria-hidden="true">·</span>
            <span class="clear-label">Clear filter</span>
            <X size={12} strokeWidth={2} aria-hidden="true" />
          </button>
        ) : undefined}
      >
        <ul class="bars">
          <For each={balance.get()} key={(b) => b.cls}>
            {(b) => {
              const active = () => props.activeClass === b().cls;
              return (
                <li>
                  <button
                    type="button" class:active={active()} class:absent={b().count === 0} aria-current={active() ? 'true' : undefined}
                    onclick={() => props.onclass(b().cls)}
                    aria-label={`${b().name} ${num(b().count)} ${share(b().count).toFixed(1)}% of all boxes. ${active() ? 'Active filter. Show images' : 'Show images'}`}
                  >
                    <span class="sw" style={swatchStyle(b().cls, b().count === 0)}></span>
                    <span class="cname truncate">{b().name}</span>{' '}
                    <span class="track"><span class="fill sw" style:width={`${(b().count / maxCount.get()) * 100}%`} style:background={classInk(b().cls)}></span></span>
                    <span class="count num">{num(b().count)}</span>{' '}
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
          title="Box size" meta="boxes by size, % of the image side" id="ds-size"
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
  /* IssueList */
  .issues, .issues .sk { display: grid; gap: var(--space-2); min-width: 0; }
  .issues ul { display: grid; border: 1px solid var(--line-subtle); border-radius: var(--radius-md); overflow: hidden; }
  .issues li { display: grid; grid-template-columns: minmax(0, 2fr) minmax(0, 3fr); gap: var(--space-3); align-items: baseline; min-height: 28px; padding: var(--space-1) var(--space-3); border-bottom: 1px solid var(--line-subtle); font-size: var(--type-sm-size); }
  .issues li:last-child { border-bottom: 0; }
  .issues .file { color: var(--text-primary); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .issues .msg { color: var(--text-secondary); }
  .issues .tag { display: inline-block; margin-right: 6px; padding: 0 6px; border-radius: var(--radius-xs); border: 1px solid var(--line-subtle); background: var(--bg-inset); color: var(--text-secondary); font-size: var(--type-sm-size); line-height: var(--type-sm-line); font-weight: var(--weight-medium); vertical-align: baseline; }
  .issues .tag.audit { border-color: color-mix(in srgb, var(--warning-solid) 35%, transparent); background: color-mix(in srgb, var(--warning-solid) 14%, transparent); color: var(--warning-text); }
  .issues .fix { display: block; color: var(--text-tertiary); }
  .issues .filters { display: flex; flex-wrap: wrap; align-items: center; gap: var(--space-2); }
  .issues .kind { min-width: 0; width: 200px; max-width: 100%; }
  .issues .more { justify-self: start; height: 28px; font-size: var(--type-sm-size); color: var(--text-secondary); }
  .issues .more:hover { color: var(--text-primary); }
  .issues .caption { font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); }
  .issues .none { font-size: var(--type-sm-size); color: var(--text-tertiary); }
  /* DatasetInsights */
  .insights { display: flex; flex-wrap: wrap; align-items: center; gap: var(--space-2) var(--space-4); padding: var(--space-2) var(--space-3); border: 1px solid var(--line-panel); border-radius: var(--radius-lg); background: var(--bg-panel); font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); min-width: 0; }
  .insights .seg { display: flex; flex-wrap: wrap; align-items: center; gap: var(--space-2); min-width: 0; }
  .insights .seg.splits { margin-left: auto; }
  .insights .headline { display: inline-flex; align-items: center; gap: 6px; font-weight: var(--weight-medium); color: var(--text-primary); white-space: nowrap; }
  .insights .headline.danger :global(svg) { color: var(--danger-text); }
  .insights .headline.warning :global(svg) { color: var(--warning-text); }
  .insights .headline.ok :global(svg) { color: var(--success-text); }
  .insights .detail { display: inline-flex; align-items: center; gap: 4px; color: var(--text-tertiary); min-width: 0; max-width: 240px; }
  .insights .detail .sep { color: var(--text-tertiary); padding: 0 2px; }
  .insights .jump, .insights .stats-link, .insights .spill { display: inline-flex; align-items: center; height: 24px; border-radius: var(--radius-sm); color: var(--text-secondary); font-size: var(--type-sm-size); white-space: nowrap; }
  .insights .jump { gap: 6px; padding: 0 var(--space-2); border: 1px solid var(--line-default); background: var(--bg-app); transition: border-color var(--dur-fast) var(--ease-standard), background-color var(--dur-fast) var(--ease-standard), color var(--dur-fast) var(--ease-standard); }
  .insights .jump b { color: var(--text-primary); font-weight: var(--weight-medium); }
  .insights .jump:hover { border-color: var(--line-strong); background: var(--bg-hover); color: var(--text-primary); }
  .insights .jump.active { border-color: var(--text-tertiary); background: var(--bg-active); color: var(--text-primary); }
  .insights .sw { width: 8px; height: 8px; border-radius: 2px; flex-shrink: 0; }
  .insights .facts { display: inline-flex; flex-wrap: wrap; align-items: center; gap: var(--space-2); }
  .insights .fact { white-space: nowrap; }
  .insights .fact + .fact::before { content: '·'; margin-right: var(--space-2); color: var(--text-tertiary); }
  .insights .fact.danger { color: var(--danger-text); font-weight: var(--weight-medium); }
  .insights .fact.warn { color: var(--warning-text); font-weight: var(--weight-medium); }
  .insights .stats-link { gap: 4px; padding: 0 var(--space-1); font-weight: var(--weight-medium); }
  .insights .stats-link:hover, .insights .spill:hover { color: var(--text-primary); background: var(--bg-hover); }
  .insights .curate-btn :global(svg) { transition: transform var(--dur-fast) var(--ease-standard); }
  .insights .curate-btn.open { color: var(--text-primary); background: var(--bg-active); }
  .insights .curate-btn.open :global(svg) { transform: rotate(180deg); }
  .insights .split-bar { display: flex; width: 56px; height: 6px; border-radius: var(--radius-xs); overflow: hidden; background: var(--bg-active); gap: 1px; flex-shrink: 0; }
  .insights .sbar { display: block; height: 100%; }
  .insights .sbar.train, .insights .sdot.train { background: var(--accent-solid); }
  .insights .sbar.val, .insights .sdot.val { background: var(--text-secondary); }
  .insights .sbar.test, .insights .sdot.test { background: var(--text-tertiary); }
  .insights .split-pills { display: inline-flex; flex-wrap: wrap; align-items: center; gap: 4px; }
  .insights .spill { gap: 4px; padding: 0 6px; transition: background-color var(--dur-fast) var(--ease-standard), color var(--dur-fast) var(--ease-standard); }
  .insights .spill.active { background: var(--bg-active); color: var(--text-primary); font-weight: var(--weight-medium); }
  .insights .sdot { width: 6px; height: 6px; border-radius: var(--radius-full); flex-shrink: 0; }
  .insights .no-val { color: var(--warning-text); font-weight: var(--weight-medium); white-space: nowrap; padding-left: 4px; }
  /* StatsTab */
  .stats { display: grid; gap: var(--space-4); }
  .report-bar, .health { background: var(--bg-panel); border: 1px solid var(--line-panel); border-radius: var(--radius-lg); }
  .report-bar { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: var(--space-2) var(--space-3); padding: var(--space-2) var(--space-3); min-width: 0; }
  .report-title { font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); font-weight: var(--weight-medium); }
  .report-actions { display: flex; flex-wrap: wrap; align-items: center; gap: var(--space-1); margin-left: auto; }
  .stats summary { display: flex; align-items: baseline; gap: var(--space-2) var(--space-4); min-height: 40px; padding: var(--space-2) var(--space-3) var(--space-2) var(--space-4); border-radius: calc(var(--radius-lg) - 1px); cursor: pointer; list-style: none; transition: background-color var(--dur-fast) var(--ease-standard); }
  .stats summary::-webkit-details-marker { display: none; }
  .stats summary:hover { background: var(--bg-hover); }
  .stats summary:focus-visible { outline-offset: -2px; }
  .stats details[open] summary { border-radius: calc(var(--radius-lg) - 1px) calc(var(--radius-lg) - 1px) 0 0; }
  .h-title { font-size: var(--type-md-size); line-height: var(--type-md-line); font-weight: var(--weight-medium); white-space: nowrap; }
  .h-count { font-size: var(--type-sm-size); color: var(--text-tertiary); white-space: nowrap; }
  .h-sum { display: flex; flex-wrap: wrap; align-items: center; gap: var(--space-1) var(--space-4); min-width: 0; }
  .h-sev { display: inline-flex; align-items: center; gap: 6px; color: var(--text-secondary); white-space: nowrap; }
  .h-sev :global(svg), .hicon, .clear-sep, .clear-label, .clear-cls :global(svg) { flex-shrink: 0; }
  .h-sev.danger { color: var(--text-primary); }
  .stats .danger .hicon, .h-sev.danger :global(svg) { color: var(--danger-text); }
  .stats .warning .hicon, .h-sev.warning :global(svg) { color: var(--warning-text); }
  .stats .info .hicon, .h-sev.info :global(svg) { color: var(--text-tertiary); }
  .h-more { display: inline-flex; align-items: center; gap: 4px; margin-left: auto; font-size: var(--type-sm-size); color: var(--text-tertiary); white-space: nowrap; }
  .h-more :global(svg), .haction :global(.ev-chev) { transition: transform var(--dur-fast) var(--ease-standard); }
  .stats details[open] .h-more :global(svg), .haction[aria-expanded='true'] :global(.ev-chev) { transform: rotate(180deg); }
  .hitems { display: grid; gap: var(--space-4); padding: var(--space-3) var(--space-4) var(--space-4); border-top: 1px solid var(--line-subtle); }
  .hitems > li { display: grid; grid-template-columns: 16px minmax(0, 1fr); gap: var(--space-3); align-items: start; }
  @media (min-width: 768px) { .hitems { grid-template-columns: repeat(2, minmax(0, 1fr)); grid-auto-flow: row dense; gap: var(--space-4) var(--space-8); } }
  .hicon { display: grid; place-items: center; height: 20px; }
  .htext { display: grid; justify-items: start; gap: 2px; min-width: 0; }
  .hitems > li.evidence { display: block; grid-column: 1 / -1; min-width: 0; margin-top: calc(-1 * var(--space-2)); padding-left: calc(16px + var(--space-3)); }
  .htitle, .cname { font-weight: var(--weight-medium); }
  .hdetail { max-inline-size: var(--measure); font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); }
  .hacts { display: flex; flex-wrap: wrap; gap: 0 var(--space-4); margin-top: 2px; }
  .haction { display: inline-flex; align-items: center; gap: 4px; min-height: 24px; font-size: var(--type-sm-size); font-weight: var(--weight-medium); color: var(--text-primary); white-space: nowrap; }
  .haction:hover { text-decoration: underline; text-underline-offset: 3px; text-decoration-color: var(--line-strong); }
  .kpis { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 1px; background: var(--line-subtle); background-clip: padding-box; border: 1px solid var(--line-panel); border-radius: var(--radius-lg); overflow: hidden; }
  .kpi { display: grid; grid-template-rows: 16px 32px minmax(16px, auto); gap: 6px; padding: var(--space-4); background: var(--bg-panel); min-width: 0; }
  .kpi .k-sub:not(.splits) { white-space: normal; text-wrap: pretty; }
  .k-label, .k-sub { font-size: var(--type-sm-size); line-height: 16px; color: var(--text-secondary); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .k-value { font-size: var(--type-2xl-size); line-height: 32px; letter-spacing: var(--type-2xl-tracking); font-weight: var(--weight-semibold); }
  .stats .splits:global(.wrap) { white-space: normal; }
  .stats .splits:global(.wrap) .seg { display: block; }
  .stats .splits:global(.wrap) .sep, .narrow { display: none; }
  .two { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: var(--space-4); }
  .bars { padding: 0 var(--space-2) var(--space-2); }
  .bars button { width: 100%; display: grid; grid-template-columns: 10px minmax(72px, 160px) minmax(0, 1fr) 64px 48px 12px; align-items: center; gap: var(--space-3); height: 36px; padding: 0 var(--space-2); border-radius: var(--radius-md); text-align: left; transition: background-color var(--dur-fast) var(--ease-standard); }
  .bars button:hover { background: var(--bg-hover); }
  .bars button.active { background: var(--bg-active); box-shadow: var(--select-bar); }
  .bars button.active .go { opacity: 1; color: var(--text-primary); }
  .clear-cls { display: inline-flex; align-items: center; gap: 6px; max-width: min(240px, 100%); height: var(--control-sm); padding: 0 var(--space-2); border-radius: var(--radius-sm); border: 1px solid var(--text-tertiary); background: var(--bg-active); font-size: var(--type-sm-size); font-weight: var(--weight-medium); color: var(--text-primary); white-space: nowrap; transition: background-color var(--dur-fast) var(--ease-standard), border-color var(--dur-fast) var(--ease-standard); }
  @media (hover: hover) { .clear-cls:hover { background: var(--bg-hover); border-color: var(--line-strong); } }
  .clear-cls .truncate { min-width: 0; }
  .clear-sep, .pct small, .go { color: var(--text-tertiary); }
  .bars:hover button:not(:hover) .fill { opacity: 0.45; }
  .stats .sw { width: 10px; height: 10px; border-radius: 2px; flex-shrink: 0; }
  .track { height: 12px; border-radius: 2px; background: var(--bg-active); overflow: hidden; }
  .stats .fill { display: block; height: 100%; border-radius: 2px; transition: opacity var(--dur-fast) var(--ease-standard); }
  .count { text-align: right; }
  .pct { text-align: right; color: var(--text-secondary); }
  .pct small { font-size: var(--type-sm-size); }
  .go { opacity: 0; transition: opacity var(--dur-fast) var(--ease-standard); }
  .bars button:hover .go, .bars button:focus-visible .go { opacity: 1; }
  @media (pointer: coarse) {
    .issues .more { height: 44px; }
    .insights .jump, .insights .stats-link, .insights .spill { min-height: 44px; }
    .bars button, .stats summary, .clear-cls, .haction { min-height: 44px; }
    .hacts { margin-block: calc(var(--space-2) * -1); }
  }
  @media (max-width: 1023px) {
    .insights .seg.splits { margin-left: 0; }
    .two { grid-template-columns: minmax(0, 1fr); }
    .wide { display: none; }
    .narrow { display: inline; }
  }
  @media (max-width: 767px) {
    .issues li { grid-template-columns: minmax(0, 1fr); gap: 0; padding: var(--space-2) var(--space-3); }
    .insights { gap: var(--space-2); padding: var(--space-2) var(--space-3); }
    .insights .detail { max-width: 100%; }
    .stats details:not([open]) summary { display: grid; grid-template-columns: minmax(0, 1fr) auto; grid-template-areas: 'title more' 'sum sum'; gap: var(--space-3); padding-block: var(--space-2) var(--space-3); }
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
