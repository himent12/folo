// Side-by-side comparison table, baseline diffs, phone pair pager, and CSV/Markdown report builders for Compare runs.
import ArrowLeftRight from '$icons/arrow-left-right';
import Check from '$icons/check';
import ChevronLeft from '$icons/chevron-left';
import ChevronRight from '$icons/chevron-right';
import Copy from '$icons/copy';
import Download from '$icons/download';
import { bindable, computed, css, effect, For, MediaQuery, signal, tick } from 'fw';
import { trainingSeconds } from '$lib/api/progress';
import type { Resource } from '$lib/api/resource';
import type { Dataset, Run, RunMetrics } from '$lib/api/types';
import { bestMark, bestWord } from '$lib/bestMark';
import { media } from '$lib/design/tokens';
import { conf, count, deviceName, duration, metric } from '$lib/format';
import { FROM_SCRATCH } from '$lib/lineage';
import { pageKeys } from '$lib/shell/pageCommands';
import { exportTableCsv, type CsvCell } from '$lib/tableExport';
import Button from '$lib/ui/Button';
import Ident from '$lib/ui/Ident';
import Meta from '$lib/ui/Meta';
import Note from '$lib/ui/Note';
import Panel from '$lib/ui/Panel';
import StatusBadge, { statusWord } from '$lib/ui/StatusBadge';
import { toast } from '$lib/ui/toast';
import { escMd, finite } from '../routeUi';
import {
  batchSetting, closeMosaicSetting, effectiveBatchSetting, emaSetting, headSetting,
  lrSetting, optimizerSetting, precisionSetting, settingText, warmupSetting, type Setting,
} from '../run/runModel';
import { DATA_CAVEAT } from './state';

type CompareSettingRow = [string, (r: Run) => Setting];
interface RunCompareExportInput {
  runsUpdated?: number; runsStale?: boolean;
  chosen: readonly Run[]; baselineId: string | null; datasets: readonly Dataset[] | undefined;
  metrics: ReadonlyMap<string, RunMetrics> | undefined; sameData: boolean; startOf: (r: Run) => string | null;
}

const EXPORT_KEY = 'run-compare-export', SETTING_COL = 152, PAIR_SETTING_COL = 104, RUN_COL_MIN = 136;
const staleAsOf = (input: RunCompareExportInput) =>
  input.runsStale && input.runsUpdated !== undefined ? new Date(input.runsUpdated).toISOString() : null;
const boldMd = (s: string) => (s.trim() ? `**${escMd(s.trim())}**` : escMd(s));
const dsNameOf = (id: string, datasets: readonly Dataset[] | undefined, runs: readonly Run[]) =>
  datasets?.find((d) => d.id === id)?.name ?? runs.find((r) => r.config.dataset_id === id)?.dataset?.name ?? id;

// Progress and elapsed time are outcomes. They don't make otherwise identical settings differ.
// Use the same run snapshot for the table and both exports, even when polling fails.
const progressRows: [string, (run: Run, runsUpdated?: number) => string][] = [
  ['Epochs', (r) => `${r.epoch} / ${r.epochs}`],
  ['Duration', (r, runsUpdated) => r.started ? duration(trainingSeconds(r, runsUpdated)) : '—'],
];

function buildCompareSettingRows(datasets: readonly Dataset[] | undefined, startOf: (r: Run) => string | null): CompareSettingRow[] {
  const plain = (value: string): Setting => ({ value }), ident = (value: string): Setting => ({ value, ident: true });
  return [
    ['Dataset', (r) => plain(dsNameOf(r.config.dataset_id, datasets, [r]))],
    ['Model', (r) => ident(r.config.arch)],
    ['Start from', (r) => (startOf(r) ? ident(startOf(r)!) : plain(FROM_SCRATCH))],
    ['Batch', (r) => batchSetting(r.config, r.resolved)],
    ['Effective batch', (r) => (r.resolved ? effectiveBatchSetting(r.resolved) : plain('—'))],
    ['Image size', (r) => plain(`${r.config.imgsz} px`)],
    ['Optimizer', (r) => optimizerSetting(r.config, r.resolved)],
    ['LR', (r) => lrSetting(r.config, r.resolved)],
    ['Warmup', (r) => (r.resolved ? warmupSetting(r.resolved) : plain('—'))],
    ['EMA', (r) => (r.resolved ? emaSetting(r.resolved) : null) ?? plain('—')],
    ['Mosaic / mixup', (r) => plain(`${r.config.augment.mosaic} / ${r.config.augment.mixup}`)],
    ['Close mosaic', (r) => closeMosaicSetting(r)],
    ['Precision', (r) => precisionSetting(r.config)],
    ['Head', (r) => headSetting(r.config)],
    ['Seed', (r) => plain(Number.isSafeInteger(r.config.seed) ? String(r.config.seed) : '—')],
    ['Device', (r) => plain(deviceName(r.device))],
  ];
}

/** Orders compared runs with the active baseline first, preserving chip order for the remaining runs. */
export function orderedRunsForExport(chosen: readonly Run[], baselineId: string | null): Run[] {
  const base = chosen.find((r) => r.id === baselineId) ?? chosen[0];
  return base ? [base, ...chosen.filter((r) => r.id !== base.id)] : [];
}

/** Disambiguates runs sharing a display name by appending a short ID suffix. */
export const runExportLabel = (run: Run, all: readonly Run[]) =>
  all.filter((r) => r.name === run.name).length > 1 ? `${run.name} (${run.id.slice(-4)})` : run.name;

function bestMarksFor(runs: readonly Run[], sameData: boolean, datasets: readonly Dataset[] | undefined) {
  const marks = new Map<string, { word: string; decimals: number }>();
  for (const dsId of new Set(runs.map((r) => r.config.dataset_id))) {
    const group = runs.filter((r) => r.config.dataset_id === dsId), m = bestMark(group.map((r) => r.best?.map50_95));
    for (const r of group) if (m.decimals > 3) marks.set(r.id, { word: '', decimals: m.decimals });
    for (const i of m.best) marks.set(group[i]!.id, { word: sameData ? bestWord(m) : `${bestWord(m)} on ${dsNameOf(dsId, datasets, runs)}`, decimals: m.decimals });
  }
  return marks;
}

const bestEpochVal = (run: Run, metrics: ReadonlyMap<string, RunMetrics> | undefined) =>
  run.best ? metrics?.get(run.id)?.epochs.find((e) => e.epoch === run.best?.epoch)?.val : undefined;

function formatPrSummary(run: Run, metrics: ReadonlyMap<string, RunMetrics> | undefined): string {
  const v = bestEpochVal(run, metrics);
  if (!v) return '—';
  const base = `${metric(v.precision)} · ${metric(v.recall)}`;
  return v.precision === 0 && v.recall === 0 ? `${base} (no detections)` : `${base} (${v.best_f1_conf != null ? `conf ${conf(v.best_f1_conf)}` : 'best-F1 conf'}, ep ${run.best?.epoch})`;
}

/** Builds RFC-4180 CSV headers, rows, and a safe filename base for Compare runs. */
export function buildRunCompareCsv(input: RunCompareExportInput): { filenameBase: string; headers: string[]; rows: CsvCell[][] } {
  const ordered = orderedRunsForExport(input.chosen, input.baselineId);
  const headers = ['section', 'measure', 'differs', ...ordered.map((r, i) => (i === 0 ? `${runExportLabel(r, ordered)} (baseline)` : runExportLabel(r, ordered)))];
  const rows: CsvCell[][] = [];
  const push = (section: string, measure: string, vals: CsvCell[]) =>
    rows.push([section, measure, new Set(vals.map((v) => (v === null ? 'null' : String(v)))).size > 1 ? 'yes' : 'no', ...vals]);
  push('result', 'Status', ordered.map((r) => r.status));
  push('result', 'Best mAP50-95', ordered.map((r) => finite(r.best?.map50_95)));
  push('result', 'Best epoch', ordered.map((r) => r.best?.epoch ?? null));
  push('result', 'Precision (best-F1)', ordered.map((r) => finite(bestEpochVal(r, input.metrics)?.precision)));
  push('result', 'Recall (best-F1)', ordered.map((r) => finite(bestEpochVal(r, input.metrics)?.recall)));
  push('result', 'Best-F1 conf', ordered.map((r) => { const v = bestEpochVal(r, input.metrics); return !v || (v.precision === 0 && v.recall === 0) ? null : finite(v.best_f1_conf); }));
  for (const [label, fn] of progressRows) push('result', label, ordered.map((r) => fn(r, input.runsUpdated)).map((v) => v === '—' ? null : v));
  for (const [label, fn] of buildCompareSettingRows(input.datasets, input.startOf)) push('setting', label, ordered.map((r) => settingText(fn(r))));
  const refreshed = staleAsOf(input);
  if (refreshed) {
    push('metadata', 'Run list stale', ordered.map(() => 'yes'));
    push('metadata', 'Run list last refreshed', ordered.map(() => refreshed));
  }
  return { filenameBase: `runs-compare-${ordered[0]?.name ?? 'runs'}-${ordered.length}`, headers, rows };
}

/** Builds a GitHub-Flavored Markdown comparison report for Compare runs. */
export function buildRunCompareMarkdown(input: RunCompareExportInput): string {
  const ordered = orderedRunsForExport(input.chosen, input.baselineId);
  if (!ordered.length) return '';
  const labels = ordered.map((r) => runExportLabel(r, ordered)), marks = bestMarksFor(ordered, input.sameData, input.datasets);
  const cols = labels.map((name, i) => (i === 0 ? `${escMd(name)} (baseline)` : escMd(name)));
  const head = (lead: string) => [`| ${[lead, ...cols].join(' | ')} |`, `| ${['---', ...labels.map(() => '---')].join(' | ')} |`];
  const lines = ['# Run comparison', '', `${ordered.length} ${ordered.length === 1 ? 'run' : 'runs'} · baseline: ${boldMd(labels[0]!)}`];
  const refreshed = staleAsOf(input);
  if (refreshed) lines.push('', `> Run list stale. Last refreshed ${refreshed}.`);
  if (!input.sameData && ordered.length > 1) lines.push('', `> These runs use different datasets. ${escMd(DATA_CAVEAT)}`);
  lines.push(
    '', '## Results', '', ...head('Measure'),
    `| Status | ${ordered.map((r) => escMd(r.status)).join(' | ')} |`,
    `| Best mAP50-95 | ${ordered.map((r) => { const m = marks.get(r.id), val = r.best && m ? r.best.map50_95.toFixed(m.decimals) : metric(r.best?.map50_95); return m?.word ? `**${escMd(val)}** (${escMd(m.word)})` : escMd(val); }).join(' | ')} |`,
    `| Best epoch | ${ordered.map((r) => (r.best ? String(r.best.epoch) : '—')).join(' | ')} |`,
    `| Precision · recall | ${ordered.map((r) => escMd(formatPrSummary(r, input.metrics))).join(' | ')} |`,
    ...progressRows.map(([label, fn]) => `| ${label} | ${ordered.map((r) => escMd(fn(r, input.runsUpdated))).join(' | ')} |`),
  );
  const evalRows = buildCompareSettingRows(input.datasets, input.startOf).map(([label, fn]) => {
    const values = ordered.map((r) => settingText(fn(r)));
    return { label, values, differs: new Set(values).size > 1 };
  });
  const sections: [string, typeof evalRows, boolean][] = [
    ['## Configuration differences', ordered.length > 1 ? evalRows.filter((r) => r.differs) : evalRows, true],
    ['## Identical settings', ordered.length > 1 ? evalRows.filter((r) => !r.differs) : [], false],
  ];
  for (const [title, list, highlight] of sections) {
    if (!list.length) continue;
    lines.push('', title, '', ...head('Setting'));
    for (const row of list) lines.push(`| ${escMd(row.label)} | ${row.values.map((v, i) => (highlight && i > 0 && v !== row.values[0] ? boldMd(v) : escMd(v))).join(' | ')} |`);
  }
  return `${lines.join('\n')}\n`;
}

/** Downloads Compare runs as formula-safe RFC-4180 CSV and returns an announcement string on success. */
export function exportRunCompareCsv(input: RunCompareExportInput): string | null {
  if (input.chosen.length < 2) return null;
  const { filenameBase, headers, rows } = buildRunCompareCsv(input);
  if (!exportTableCsv(filenameBase, headers, rows, EXPORT_KEY)) return null;
  toast.success('Comparison CSV exported', `Saved comparison of ${input.chosen.length} runs.`, undefined, { key: EXPORT_KEY });
  return `Exported comparison of ${input.chosen.length} runs as CSV.`;
}

/** Copies Compare runs as GitHub-Flavored Markdown to the clipboard with toast feedback. */
export async function copyRunCompareMarkdown(input: RunCompareExportInput): Promise<string | null> {
  if (input.chosen.length < 2) return null;
  try {
    await navigator.clipboard.writeText(buildRunCompareMarkdown(input));
    toast.success('Markdown copied', `Comparison of ${input.chosen.length} runs copied to clipboard.`, undefined, { key: EXPORT_KEY });
    return `Copied comparison of ${input.chosen.length} runs as Markdown.`;
  } catch {
    toast.error(new Error('Your browser blocked clipboard access.'), 'Could not copy Markdown', { key: EXPORT_KEY });
    return null;
  }
}

/** Side-by-side comparison table panel for Compare runs. */
export default function CompareTable(props: {
  runsUpdated?: number; runsStale: boolean;
  fill?: (id: string) => string;
  chosen: Run[]; ids: string[]; narrow: boolean; datasets: Resource<Dataset[]>; metrics: Resource<Map<string, RunMetrics>>;
  sameData: boolean; startOf: (r: Run) => string | null; showSame?: boolean; allRuns?: boolean; otherAt?: number;
  baselineId?: string | null; onCopyMarkdown?: () => void; onDownloadCsv?: () => void; copiedMd?: boolean;
}) {
  const showSame = bindable(props, 'showSame', false), allRuns = bindable(props, 'allRuns', false);
  const otherAt = bindable(props, 'otherAt', 0), baselineId = bindable(props, 'baselineId', null);
  const bestOf = computed(() => bestMarksFor(props.chosen, props.sameData, props.datasets.data));
  const bestScore = (r: Run) => (r.best && bestOf.get().get(r.id) ? r.best.map50_95.toFixed(bestOf.get().get(r.id)!.decimals) : metric(r.best?.map50_95));
  const rows = computed(() => buildCompareSettingRows(props.datasets.data, props.startOf));
  const differs = (f: (r: Run) => Setting) => new Set(props.chosen.map((r) => settingText(f(r)))).size > 1;
  const diffRows = computed(() => (props.chosen.length > 1 ? rows.get().filter(([, f]) => differs(f)) : rows.get()));
  const sameRows = computed(() => (props.chosen.length > 1 ? rows.get().filter(([, f]) => !differs(f)) : []));

  const tableEl = signal<HTMLElement>(), tableMore = signal(false), tableRange = signal<{ first: number; last: number } | null>(null);
  function measureTable() {
    const el = tableEl.peek();
    tableMore.set(!!el && el.scrollLeft + el.clientWidth < el.scrollWidth - 1);
    if (!el || el.scrollWidth <= el.clientWidth + 1) return tableRange.set(null);
    const ths = [...el.querySelectorAll<HTMLElement>('thead th')], left = el.scrollLeft + (ths[0]?.offsetWidth ?? 0), right = el.scrollLeft + el.clientWidth;
    let first = 0, last = 0;
    ths.slice(1).forEach((th, i) => { if (th.offsetLeft + th.offsetWidth * 0.2 >= left - 1 && th.offsetLeft + th.offsetWidth * 0.8 <= right) { first ||= i + 1; last = i + 1; } });
    const prev = tableRange.peek();
    if (!first || !prev || prev.first !== first || prev.last !== last) tableRange.set(first ? { first, last } : null);
  }
  const scrollTableEnd = () => tableEl.peek()?.scrollTo({ left: tableEl.peek()!.scrollWidth, behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth' });
  effect(() => {
    const el = tableEl.get();
    if (!el) return;
    void props.chosen.length;
    measureTable();
    const ro = new ResizeObserver(measureTable);
    ro.observe(el);
    return () => ro.disconnect();
  });

  const laptopUp = new MediaQuery(media.laptopUp, true);
  const pairMode = computed(() => props.narrow && props.chosen.length > 2 && !allRuns.get());
  const shared = computed(() => !pairMode.get() && laptopUp.current && props.chosen.length <= 3);
  const base = computed(() => props.chosen.find((r) => r.id === baselineId.get()) ?? props.chosen[0]);
  const others = computed(() => props.chosen.filter((r) => r !== base.get()));
  const setBaseline = (r: Run) => {
    const prev = base.peek();
    const inHeader = tableEl.peek()?.querySelector('thead')?.contains(document.activeElement);
    baselineId.set(r.id);
    otherAt.set(Math.max(0, props.chosen.filter((x) => x !== r).indexOf(prev!)));
    // The selected Swap button is replaced by a label as its column moves to the front.
    if (inHeader) void tick().then(() => {
      tableEl.peek()?.querySelector<HTMLElement>('thead th[tabindex]')?.focus();
    });
  };
  const other = computed(() => others.get()[Math.min(otherAt.get(), others.get().length - 1)]);
  pageKeys((k) => {
    if (document.querySelector('[aria-expanded="true"][aria-haspopup], [role="menu"]')) return false;
    const chosen = props.chosen, b = base.peek();
    if (k.toLowerCase() !== 'b' || chosen.length < 2 || !b) return false;
    setBaseline(chosen[(chosen.indexOf(b) + 1) % chosen.length]!);
    return true;
  });

  const shown = computed(() => (pairMode.get() && base.get() && other.get() ? [base.get()!, other.get()!] : orderedRunsForExport(props.chosen, baselineId.get()))), pairH = signal(0);
  const stepOther = (d: number) => { const n = others.peek().length; otherAt.set((Math.min(otherAt.peek(), n - 1) + d + n) % n); };
  const offBase = (r: Run, f: (r: Run) => Setting) => { const b = base.get(); return r !== b && !!b && settingText(f(r)) !== settingText(f(b)); };
  const cell = (v: () => Setting) => (
    <>
      {v().ident ? <Ident value={v().value} /> : <span class="val" class:whole={v().value.length <= 14 && !/\s/.test(v().value)} data-fact>{v().value}</span>}
      {v().note ? <Note text={v().note!} fact /> : null}
      {v().about ? <span class="k-sub v-about">{v().about}</span> : null}
    </>
  );
  const settingRow = (row: () => CompareSettingRow, markDiff: boolean) => (
    <tr>
      <td class="k">{row()[0]}</td>
      <For each={shown.get()} key={(r) => r.id}>
        {(r) => {
          const off = () => markDiff && offBase(r(), row()[1]), value = () => row()[1](r());
          return (
            <td class="num cfg" class:diff={off()} class:same={markDiff && r() !== base.get() && !off()} class:base={markDiff && r() === base.get()}>
              {off() ? <span class="chg-row"><span class="chg" aria-hidden="true"></span><span>{cell(value)}<span class="sr-only">, differs from the baseline</span></span></span> : cell(value)}
            </td>
          );
        }}
      </For>
    </tr>
  );
  const rangeText = (t: { first: number; last: number }) => (t.first === t.last ? `Run ${t.first}` : `Runs ${t.first}–${t.last}`);
  const showExport = computed(() => props.chosen.length >= 2 && !!(props.onCopyMarkdown || props.onDownloadCsv));

  return (
    <Panel title="Hyperparameters & results" meta={sameRows.get().length ? `${count(diffRows.get().length, 'setting')} ${diffRows.get().length === 1 ? 'differs' : 'differ'}` : undefined} pad="none" id="cmp-table" actions={
      showExport.get() ? (
        <span class="cmp-export-actions" data-run-compare-export-actions>
          {props.onCopyMarkdown ? <Button size="sm" variant="ghost" icon={props.copiedMd ? Check : Copy} data-run-compare-copy-md onclick={props.onCopyMarkdown}>{props.copiedMd ? 'Copied' : 'Copy Markdown'}</Button> : null}
          {props.onDownloadCsv ? <Button size="sm" variant="ghost" icon={Download} data-run-compare-download-csv onclick={props.onDownloadCsv}>Download CSV</Button> : null}
        </span>
      ) : undefined
    }>
      {pairMode.get() && other.get() ? (
        <div class="pair num" bind:offsetHeight={pairH}>
          <button type="button" class="pg" aria-label="Previous run" onclick={() => stepOther(-1)}><ChevronLeft size={16} aria-hidden="true" /></button>
          <span class="pair-what" aria-live="polite">Run {props.chosen.indexOf(other.get()!) + 1} of {props.chosen.length}<span class="faint">{' '}vs baseline</span></span>
          <button type="button" class="pg" aria-label="Next run" onclick={() => stepOther(1)}><ChevronRight size={16} aria-hidden="true" /></button>
          <button type="button" class="more" onclick={() => allRuns.set(true)}>All {props.chosen.length} runs</button>
        </div>
      ) : props.narrow && allRuns.get() && props.chosen.length > 2 ? (
        <p class="t-range num">
          {tableRange.get() ? <>{rangeText(tableRange.get()!)} of {props.chosen.length}<span class="sep" aria-hidden="true">·</span></> : null}
          <button type="button" class="more" onclick={() => allRuns.set(false)}>Two at a time</button>
        </p>
      ) : tableRange.get() ? (
        <p class="t-range num">
          {rangeText(tableRange.get()!)} of {props.chosen.length}
          {tableRange.get()!.last < props.chosen.length ? <><span class="sep" aria-hidden="true">·</span><button type="button" class="more" onclick={scrollTableEnd}>Scroll for {props.chosen.length - tableRange.get()!.last} more →</button></> : null}
        </p>
      ) : null}
      <div class="scroll" class:more={tableMore.get()} class:pairing={pairMode.get() && !!other.get()} style={{ '--pair-h': `${pairH.get()}px` }} ref={tableEl} onscroll={measureTable}>
        <table class="table fixed" class:two={pairMode.get()} style:min-width={pairMode.get() ? undefined : `${SETTING_COL + props.chosen.length * RUN_COL_MIN}px`}>
          <thead>
            <tr>
              <th style:width={shared.get() ? undefined : `${pairMode.get() ? PAIR_SETTING_COL : SETTING_COL}px`} scope="col"><span class="sr-only">Setting</span></th>
              <For each={shown.get()} key={(r) => r.id}>
                {(r) => (
                  <th scope="col" tabindex={r() === base.get() ? -1 : undefined}>
                    <span class="th">
                      <span class="th-name" class:truncate={!pairMode.get()} title={pairMode.get() ? undefined : r().name}>{props.fill ? <i aria-hidden="true" style:background={props.fill(r().id)} /> : null}{r().name}</span>
                      {props.chosen.length > 1 ? (
                        r() === base.get() ? <span class="base-tag">Baseline</span> : (
                          <button type="button" class="set-base" aria-label={`Swap baseline to ${r().name}`} title="Make this run the baseline" onclick={() => setBaseline(r())}><ArrowLeftRight size={12} aria-hidden="true" />Swap</button>
                        )
                      ) : null}
                    </span>
                  </th>
                )}
              </For>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td class="k">{props.runsStale ? 'Last known status' : 'Status'}</td>
              <For each={shown.get()} key={(r) => r.id}>
                {(r) => <td><StatusBadge run={r()} plain lastKnown={props.runsStale ? statusWord(r()) : undefined} /></td>}
              </For>
            </tr>
            <tr>
              <td class="k">Best mAP50-95<span class="k-sub">any epoch</span></td>
              <For each={shown.get()} key={(r) => r.id}>
                {(r) => { const win = () => bestOf.get().get(r().id)?.word; return <td class="num" class:winner={!!win()}>{bestScore(r())}{win() ? <>{' '}<span class="tag" data-fact>{win()}</span></> : null}</td>; }}
              </For>
            </tr>
            <tr>
              <td class="k">Precision · recall</td>
              <For each={shown.get()} key={(r) => r.id}>
                {(r) => {
                  const v = () => bestEpochVal(r(), props.metrics.data);
                  return (
                    <td class="num">
                      {v() ? (
                        <>
                          {metric(v()!.precision)} · {metric(v()!.recall)}
                          <span class="pr-at">{v()!.precision === 0 && v()!.recall === 0 ? 'no detections' : <Meta><span>{v()!.best_f1_conf != null ? `conf ${conf(v()!.best_f1_conf)}` : 'best-F1 conf'}</span><span>ep {r().best?.epoch}</span></Meta>}</span>
                        </>
                      ) : '—'}
                    </td>
                  );
                }}
              </For>
            </tr>
            <For each={progressRows} key={(row) => row[0]}>{(row) => (
              <tr><td class="k">{row()[0]}</td><For each={shown.get()} key={(r) => r.id}>{(r) => <td class="num">{row()[1](r(), props.runsUpdated)}</td>}</For></tr>
            )}</For>
            <For each={diffRows.get()} key={(row) => row[0]}>{(row) => settingRow(row, true)}</For>
            {sameRows.get().length ? (
              <>
                <tr class="fold"><td colspan={shown.get().length + 1}><button aria-expanded={showSame.get()} onclick={() => showSame.set(!showSame.peek())}>{showSame.get() ? 'Hide' : 'Show'} {sameRows.get().length} identical {sameRows.get().length === 1 ? 'setting' : 'settings'}</button></td></tr>
                {showSame.get() ? <For each={sameRows.get()} key={(row) => row[0]}>{(row) => settingRow(row, false)}</For> : null}
              </>
            ) : null}
          </tbody>
        </table>
      </div>
    </Panel>
  );
}

css`
  .cmp-export-actions { display: inline-flex; flex-wrap: wrap; align-items: center; gap: var(--space-2); }
  .t-range { display: flex; flex-wrap: wrap; align-items: center; min-height: 24px; padding: var(--space-2) var(--space-4) 0; font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-tertiary); }
  .t-range .sep { margin-inline: var(--space-2); }
  .t-range .more, .pair .more { min-height: 44px; color: var(--text-secondary); text-decoration: underline; text-decoration-color: var(--line-strong); text-underline-offset: 3px; }
  .t-range .more:hover, .pair .more:hover, .fold button:hover, .set-base:hover { color: var(--text-primary); }
  .pair { position: sticky; top: var(--size-topbar); z-index: var(--z-sticky); background: var(--bg-panel); display: flex; align-items: center; padding: 0 var(--space-4) 0 calc(var(--space-4) - 14px); font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); }
  .pair-what { text-align: center; } .pair .more { margin-left: auto; }
  .pair .pg { flex-shrink: 0; display: grid; place-items: center; width: 44px; height: 44px; border-radius: var(--radius-md); color: var(--text-secondary); }
  .pair .pg:hover { color: var(--text-primary); background: var(--bg-hover); }
  .scroll { overflow-x: auto; } .scroll.pairing { overflow: visible; }
  .scroll.pairing :global(thead th) { position: sticky; top: calc(var(--size-topbar) + var(--pair-h, 0px)); z-index: var(--z-sticky); background: var(--bg-panel); box-shadow: inset 0 -1px 0 var(--line-subtle); }
  table.fixed { table-layout: fixed; width: 100%; }
  .fixed th, .fixed td { overflow: hidden; text-overflow: ellipsis; }
  .fixed td.cfg, .fixed td.cfg :global(.ui-note), .fixed td.winner { white-space: normal; }
  .fixed td.cfg { overflow-wrap: break-word; }
  .fixed thead th, table.two th { height: auto; padding-block: var(--space-2); vertical-align: top; }
  table.two th, table.two td { white-space: normal; overflow-wrap: break-word; vertical-align: top; }
  .val.whole { white-space: nowrap; }
  .th { display: grid; justify-items: start; color: var(--text-primary); font-size: var(--type-sm-size); }
  .th-name { max-width: 100%; }
  .th-name i { display: inline-block; vertical-align: middle; width: 16px; height: 4px; margin-right: var(--space-2); border-radius: 2px; box-shadow: inset 0 0 0 1px var(--chart-swatch-edge); }
  .base-tag, .tag { font-size: var(--type-sm-size); font-weight: var(--weight-regular); color: var(--text-tertiary); }
  .tag { display: inline-block; white-space: nowrap; } .two .tag { white-space: normal; }
  .chg-row { display: block; position: relative; }
  .chg { position: absolute; left: -10px; /* grid-ok: a 6 px dot 4 px before the text */ top: 8px; width: 6px; height: 6px; border-radius: 50%; background: var(--text-primary); }
  .k, td.same { color: var(--text-tertiary); }
  td.cfg.base { color: var(--text-primary); }
  td.diff { color: var(--text-primary); font-weight: var(--weight-medium); }
  .winner { color: var(--text-primary); font-weight: var(--weight-semibold); }
  .k-sub, .pr-at { display: block; font-size: var(--type-sm-size); }
  .pr-at { color: var(--text-tertiary); }
  .v-about { font-weight: var(--weight-regular); color: var(--text-tertiary); }
  .fold td { padding-top: 0; padding-bottom: 0; }
  .fold button { height: 32px; font-size: var(--type-sm-size); color: var(--text-secondary); }
  .set-base { justify-self: start; display: inline-flex; align-items: center; gap: var(--space-1); white-space: nowrap; position: relative; font-size: var(--type-sm-size); font-weight: var(--weight-regular); color: var(--text-secondary); text-decoration: underline; text-decoration-color: var(--line-strong); text-underline-offset: 3px; }
  .set-base::after { content: ''; position: absolute; inset: -14px -8px; /* grid-ok: a 44 px target around the 16 px line */ }
  @media (max-width: 767px) {
    .scroll.more { mask-image: linear-gradient(90deg, #000 calc(100% - 32px), transparent); }
    .scroll :global(th:first-child), .scroll :global(td.k) { position: sticky; left: 0; z-index: 1; background: var(--bg-panel); }
  }
`;
