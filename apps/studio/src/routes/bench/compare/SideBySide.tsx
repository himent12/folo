// BenchCompare state, bounded parallel result loader, SideBySide table/list, DotRows plot, and CompareCli panel.
import Check from '$icons/check';
import ChevronRight from '$icons/chevron-right';
import Copy from '$icons/copy';
import Download from '$icons/download';
import { computed, createUniqueId, css, effect, For, Index, onCleanup, ReactiveMap, signal, untrack } from 'fw';
import { hub } from '$lib/api/index';
import type { BenchEntry, BenchResult } from '$lib/api/types';
import { AXES, AXIS_NAME, isEntryActive } from '$lib/bench/rules';
import { capTicks } from '$lib/charts/domain';
import type { XYSeries } from '$lib/charts/xy';
import { metric, num } from '$lib/format';
import { prefs } from '$lib/prefs';
import { router } from '$lib/router';
import { setCrumbs } from '$lib/shell/crumbs';
import { cliServerUrl, quote, SHELL } from '$lib/trainCli';
import Button from '$lib/ui/Button';
import CommandLine from '$lib/ui/CommandLine';
import NoValue from '$lib/ui/NoValue';
import Panel from '$lib/ui/Panel';
import Segmented from '$lib/ui/Segmented';
import Select from '$lib/ui/Select';
import {
  along, assignSlots, bestAsPrinted, classRows, COMPARE_MAX, compareIds, compareShown, conditionRows, diffAsPrinted,
  dotDomain, dotOffsets, finished, intervalDomain, labelTradeoff, reliabilityPoints, SLOT_PATTERN, SLOTS, stale,
} from '../charts';
import { entryName, useBenchLive } from '../dialogForm';
import { compareCaveats, intervalsVerdict, scoreText } from '../words';

const SHAPES = ['circle', 'square', 'diamond', 'triangle'] as const;
export const CLS_SHOWN = 12;

export interface Row { key: string; label: string; values: (number | null)[]; fmt: (v: number) => string; d: number; }
export type BenchCompareCliFormat = 'table' | 'markdown' | 'csv';
export interface DotKey { id: string; name: string; color: string; shape: 'circle' | 'square' | 'diamond' | 'triangle'; }
interface BenchCompareCliOptions {
  benchId: string; baselineId: string; candidateId: string;
  format?: BenchCompareCliFormat; failOnRegression?: boolean; minDelta?: string; serverUrl?: string | null;
}

class BenchResults {
  #results = new ReactiveMap<string, BenchResult>();
  #errors = new ReactiveMap<string, unknown>();
  #asked = new Set<string>();
  #again = signal(0);
  #gen = 0;
  #ctx: string | null = null;

  constructor(benchId: () => string | null, entries: () => readonly BenchEntry[]) {
    onCleanup(() => { this.#gen++; });
    effect(() => {
      const id = benchId(), ctx = `${hub.epoch}:${id ?? ''}`;
      if (this.#ctx !== null && ctx !== this.#ctx) { this.#gen++; untrack(() => { this.#asked.clear(); this.#results.clear(); this.#errors.clear(); }); }
      this.#ctx = ctx;
      const want = entries().filter(finished);
      if (!id || hub.mode === 'connecting') return;
      void this.#again.get();
      const api = hub.api, myGen = this.#gen;
      untrack(() => {
        const todo = want.filter((e) => !this.#asked.has(e.id));
        for (const e of todo) this.#asked.add(e.id);
        let next = 0;
        const worker = async () => {
          for (let e = todo[next++]; e; e = todo[next++]) {
            if (myGen !== this.#gen) return;
            try { const res = await api.benchResult(id, e.id); if (myGen !== this.#gen) return; this.#results.set(e.id, res); this.#errors.delete(e.id); }
            catch (err) { if (myGen !== this.#gen) return; this.#errors.set(e.id, err); }
          }
        };
        for (let k = 0; k < Math.min(4, todo.length); k++) void worker();
      });
    });
  }
  get = (entryId: string) => this.#results.get(entryId);
  error = (entryId: string) => this.#errors.get(entryId);
  retry() { for (const id of this.#errors.keys()) this.#asked.delete(id); this.#errors.clear(); this.#again.set((n) => n + 1); }
}

/** Disambiguates duplicate entry names in a comparison using version, score, or entry ID. */
export function entryLabels(shown: readonly BenchEntry[], old: readonly boolean[]): Map<string, string> {
  const count = (xs: readonly string[]) => { const m = new Map<string, number>(); for (const x of xs) m.set(x, (m.get(x) ?? 0) + 1); return m; };
  const names = count(shown.map(entryName));
  const draft = shown.map((e, i) => {
    const nm = entryName(e);
    if ((names.get(nm) ?? 0) <= 1) return { id: e.id, label: nm };
    const parts = [old[i] ? 'earlier version' : null, e.score ? `score ${scoreText(e.score.total)}` : null].filter(Boolean);
    return { id: e.id, label: parts.length ? `${nm} · ${parts.join(' · ')}` : `${nm} · ${e.id}` };
  });
  const labels = count(draft.map((d) => d.label));
  return new Map(draft.map((d) => [d.id, (labels.get(d.label) ?? 0) > 1 ? `${d.label} (${d.id})` : d.label]));
}

/** Reactive state, URL sync, and derived chart/table datasets for the BenchCompare screen. */
export function compareState() {
  const id = computed(() => router.route.params.id ?? ''), ids = computed(() => compareIds(router.route.query));
  const { live, entryLabel, unsupported, whenBench } = useBenchLive(() => id.get());
  const catalog = whenBench((s) => hub.api.benchCatalog(s)), bench = () => live.bench;
  const picked = computed(() => { const all = compareShown(ids.get(), live.entries); return { shown: all.shown.slice(0, COMPARE_MAX), missing: all.missing }; });
  const shown = computed(() => picked.get().shown);
  const pending = computed(() => {
    const room = Math.max(0, COMPARE_MAX - shown.get().length);
    if (!room) return [];
    const byId = new Map(live.entries.map((e) => [e.id, e]));
    return picked.get().missing.map((eid) => byId.get(eid)).filter((e): e is BenchEntry => !!e && isEntryActive(e)).slice(0, room);
  });
  const canAdd = computed(() => shown.get().length + pending.get().length < COMPARE_MAX), dropped = signal<string[]>([]);
  const missingCount = computed(() => new Set([...dropped.get(), ...picked.get().missing]).size);

  let prevCtx = untrack(() => `${hub.epoch}:${id.get()}`), lastIdsKey = untrack(() => ids.get().join(',')), prunedKey: string | null = null;
  onCleanup(router.onEntry(() => { prunedKey = null; untrack(() => dropped.set([])); }));
  effect(() => {
    const ctx = `${hub.epoch}:${id.get()}`, key = ids.get().join(',');
    if (ctx !== prevCtx) { prevCtx = ctx; lastIdsKey = key; prunedKey = null; untrack(() => dropped.set([])); return; }
    if (key !== lastIdsKey) { lastIdsKey = key; const wasPruned = key === prunedKey; prunedKey = null; if (!wasPruned) untrack(() => dropped.set([])); }
  });
  effect(() => {
    const b = bench();
    if (live.loading || live.error || !b || b.id !== id.get() || !picked.get().missing.length) return;
    const activeIds = new Set(live.entries.filter(isEntryActive).map((e) => e.id));
    const unavailable = picked.get().missing.filter((eid) => !activeIds.has(eid));
    if (!unavailable.length) return;
    const dropSet = new Set(unavailable);
    untrack(() => {
      if (router.route.name !== 'bench-compare' || router.location.name !== 'bench-compare' || router.location.params.id !== id.peek()) return;
      const keep = ids.peek().filter((eid) => !dropSet.has(eid));
      prunedKey = keep.join(','); dropped.set([...new Set([...dropped.peek(), ...unavailable])]); setIds(keep);
    });
  });

  const results = new BenchResults(() => id.get() || null, () => shown.get());
  effect(() => setCrumbs({ label: 'Benchmarks', path: '/benchmarks' }, { label: bench()?.name ?? id.get(), path: `/benchmarks/${id.get()}` }, { label: 'Compare entries' }));

  const setIds = (next: string[]) => {
    if (router.location.name === 'bench-compare' && router.location.params.id === id.peek())
      router.go(`/benchmarks/${encodeURIComponent(id.peek())}/compare${next.length ? `?entries=${next.map(encodeURIComponent).join(',')}` : ''}`, { replace: true });
  };
  const candidates = computed(() => { const now = new Set(shown.get().map((e) => e.id)); return live.entries.filter((e) => finished(e) && !now.has(e.id)); });
  const old = computed(() => shown.get().map((e) => !!bench() && stale(e, bench()!.fingerprint)));
  const labels = computed(() => entryLabels(shown.get(), old.get())), labelOf = (e: BenchEntry) => labels.get().get(e.id) ?? entryLabel(e);

  let lastSlots: Record<string, number> = {};
  const slots = computed(() => (lastSlots = assignSlots(shown.get().map((e) => e.id), lastSlots)));
  const slotOf = (eid: string) => slots.get()[eid] ?? Math.max(0, shown.get().findIndex((e) => e.id === eid));
  const color = (eid: string) => `var(--chart-${SLOTS[slotOf(eid)] ?? 1})`, fill = (eid: string) => `var(--chart-fill-${SLOTS[slotOf(eid)] ?? 1})`;
  const keys = computed<DotKey[]>(() => shown.get().map((e) => ({ id: e.id, name: labelOf(e), color: color(e.id), shape: SHAPES[slotOf(e.id)] ?? 'circle' })));

  const hovered = signal<string | null>(null), pinned = signal<string | null>(null);
  effect(() => {
    const cur = shown.get();
    if (pinned.peek() !== null && !cur.some((e) => e.id === pinned.peek())) pinned.set(null);
    if (hovered.peek() !== null && !cur.some((e) => e.id === hovered.peek())) hovered.set(null);
  });
  const highlight = computed(() => [hovered.get(), pinned.get()].find((x) => x !== null && shown.get().some((e) => e.id === x)) ?? null);

  const res = computed(() => shown.get().map((e) => results.get(e.id)));
  const loaded = computed(() => shown.get().length > 0 && res.get().every(Boolean)), canCompare = computed(() => shown.get().length >= 2);
  const exportReady = computed(() => !!bench() && canCompare.get() && loaded.get() && !catalog.loading);
  const failedResult = computed(() => shown.get().map((e) => ({ e, err: results.error(e.id) })).find((x) => x.err !== undefined));
  const caveats = computed(() => (bench() ? compareCaveats(shown.get(), bench()!) : []));
  const nameOf = (cid: string) => catalog.data?.conditions.find((c) => c.id === cid)?.name ?? cid;

  const rows = computed<Row[]>(() => {
    const s = shown.get();
    return [
      { key: 'score', label: 'Score', values: s.map((e) => e.score!.total), fmt: scoreText, d: 1 },
      ...AXES.map((a, k) => ({ key: a, label: a === 'accuracy' ? 'Accuracy · mAP50-95' : AXIS_NAME[a], values: s.map((e) => e.score!.axes[k]?.value ?? null), fmt: (v: number) => (a === 'accuracy' ? metric(v) : num(v, 2)), d: a === 'accuracy' ? 3 : 2 })),
    ];
  });
  const best = (key: string, values: (number | null)[], d: number) => {
    const o = old.get(), entries = shown.get(), accuracy = key === 'accuracy';
    return bestAsPrinted(values.map((v, i) => (o[i] || (accuracy && !entries[i]?.scored) ? null : v)), d, accuracy ? entries.map((e) => e.ci95) : null);
  };
  const shownIds = () => shown.peek().map((e) => e.id), pendingIds = () => pending.peek().map((e) => e.id);
  const makeBaseline = (eid: string) => setIds([eid, ...shownIds().filter((x) => x !== eid), ...pendingIds()]);
  const rotateBaseline = () => { const cur = shownIds(); if (cur.length >= 2) setIds([...cur.slice(1), cur[0]!, ...pendingIds()]); };
  const appendEntry = (eid: string): boolean => {
    const cur = shownIds(), active = pendingIds();
    if (cur.length + active.length >= COMPARE_MAX || cur.includes(eid) || active.includes(eid)) return false;
    setIds([...cur, eid, ...active]); return true;
  };
  const dropShown = (eid: string) => setIds([...shownIds().filter((x) => x !== eid), ...pendingIds()]);

  const ivDomain = computed(() => intervalDomain(shown.get().flatMap((e) => (e.ci95 ? [e.ci95] : []))));
  const verdict = computed(() => intervalsVerdict(shown.get().flatMap((e, i) => (e.scored && !old.get()[i] && e.map50_95 != null ? [{ name: labelOf(e), map: e.map50_95, ci: e.ci95 }] : []))));
  const condRows = computed(() => (bench() && loaded.get() ? conditionRows(bench()!.plan.conditions.map((c) => c.condition), res.get()) : []));
  const condDomain = computed(() => dotDomain(condRows.get().flatMap((r) => r.values)));
  const noRobust = computed(() => shown.get().filter((_, i) => !res.get()[i]?.robustness));
  const calSeries = computed<XYSeries[]>(() => shown.get().flatMap((e, i) => {
    const c = res.get()[i]?.calibration;
    return c ? [{ id: e.id, label: labelOf(e), color: color(e.id), pattern: SLOT_PATTERN[slotOf(e.id)], points: reliabilityPoints(c, 3.5) }] : [];
  }));
  const noCal = computed(() => shown.get().filter((_, i) => res.get()[i] && !res.get()[i]!.calibration));
  const calCursor = signal<number | null>(null);
  const slSeries = computed<XYSeries[]>(() => shown.get().flatMap((e, i) => {
    const s = res.get()[i]?.self_labeling;
    if (!s) return [];
    const pts = labelTradeoff(s.curve);
    return [{ id: e.id, label: labelOf(e), color: color(e.id), pattern: SLOT_PATTERN[slotOf(e.id)], points: pts, dots: pts.length === 1, line: pts.length > 1 }];
  }));
  const slMarks = computed(() => shown.get().flatMap((_, i) => { const s = res.get()[i]?.self_labeling; return s && s.recall > 0 ? [{ x: s.recall, y: s.precision, label: '' }] : []; }));
  const clsRows = computed(() => (bench() && loaded.get() ? classRows(bench()!.classes, bench()!.class_boxes, res.get()) : []));
  const allClasses = signal(false), clsShown = computed(() => (allClasses.get() ? clsRows.get() : clsRows.get().slice(0, CLS_SHOWN)));
  const clsDomain = computed(() => dotDomain(clsRows.get().flatMap((r) => r.values)));

  return {
    id, live, entryLabel, bench, unsupported, picked, shown, pending, canAdd, dropped, missingCount, results, setIds,
    appendEntry, dropShown, rotateBaseline, candidates, slotOf, color, fill, keys, hovered, pinned, highlight,
    res, loaded, canCompare, exportReady, failedResult, caveats, nameOf, rows, old, labelOf, best, makeBaseline,
    ivDomain, verdict, condRows, condDomain, noRobust, calSeries, noCal, calCursor, slSeries, slMarks,
    clsRows, allClasses, clsShown, clsDomain,
  };
}

/** Validates an optional `--min-delta` input string (empty = default `0.0`, finite numbers including negatives allowed). */
export function parseMinDelta(raw: string | undefined): { value: number | null; error: string | null } {
  const trimmed = (raw ?? '').trim();
  if (!trimmed) return { value: null, error: null };
  const n = Number(trimmed);
  return Number.isFinite(n) ? { value: Object.is(n, -0) ? 0 : n, error: null } : { value: null, error: 'Enter a finite score delta in points (e.g. 0 or -0.5).' };
}

/** Builds a shell-safe `folo bench compare` command matching `crates/folo-cli/src/cli/bench.rs` (attaching negative values as `--flag=-v`). */
export function buildBenchCompareCli(opts: BenchCompareCliOptions): { argv: string[]; line: string; minDeltaError: string | null } {
  const format = opts.format ?? 'table', fail = !!opts.failOnRegression;
  const parsed = fail ? parseMinDelta(opts.minDelta) : { value: null, error: null };
  const argv = ['bench', 'compare'], parts = ['folo bench compare'];
  const pushOpt = (flag: string, value: string) =>
    value.startsWith('-') ? (argv.push(`${flag}=${value}`), parts.push(quote(`${flag}=${value}`))) : (argv.push(flag, value), parts.push(`${flag} ${quote(value)}`));
  const pos = [opts.benchId, opts.baselineId, opts.candidateId], endFlags = pos.some((p) => p.startsWith('-'));
  if (!endFlags) (argv.push(...pos), parts.push(...pos.map(quote)));
  if (format !== 'table') pushOpt('--format', format);
  if (fail) { argv.push('--fail-on-regression'); parts.push('--fail-on-regression'); if (parsed.value !== null) pushOpt('--min-delta', String(parsed.value)); }
  const server = opts.serverUrl?.trim();
  if (server) pushOpt('--server', server);
  if (endFlags) (argv.push('--', ...pos), parts.push('--', ...pos.map(quote)));
  return { argv, line: parts.join(' '), minDeltaError: parsed.error };
}

const FORMATS: { value: BenchCompareCliFormat; label: string }[] = [
  { value: 'table', label: 'Table' }, { value: 'markdown', label: 'Markdown' }, { value: 'csv', label: 'CSV' },
];

function CompareCli(props: { benchId: string; shown: readonly BenchEntry[]; old: readonly boolean[]; labelOf: (e: BenchEntry) => string }) {
  const uid = createUniqueId(), open = signal(false), format = signal<BenchCompareCliFormat>('table');
  const failOnRegression = signal(true), minDelta = signal(''), pickedCandidate = signal('');
  const baseline = computed(() => props.shown[0]), candidates = computed(() => props.shown.slice(1));
  effect(() => { const list = candidates.get(); if (list.length && !list.some((e) => e.id === untrack(() => pickedCandidate.get()))) pickedCandidate.set(list[0]!.id); });
  const candidate = computed(() => candidates.get().find((e) => e.id === pickedCandidate.get()) ?? candidates.get()[0]);
  const candidateOptions = computed(() => candidates.get().map((e) => ({ value: e.id, label: props.labelOf(e) })));
  const serverUrl = computed(() => cliServerUrl(prefs.serverUrl, hub.mode));
  const cli = computed(() => {
    const base = baseline.get(), cand = candidate.get();
    return base && cand ? buildBenchCompareCli({ benchId: props.benchId, baselineId: base.id, candidateId: cand.id, format: format.get(), failOnRegression: failOnRegression.get(), minDelta: minDelta.get(), serverUrl: serverUrl.get() }) : null;
  });
  const hasStalePair = computed(() => {
    const cand = candidate.get(), idx = cand ? props.shown.findIndex((e) => e.id === cand.id) : -1;
    return !!cand && (!!props.old[0] || (idx >= 0 && !!props.old[idx]));
  });

  return (
    <div class="cmp-cli" data-bench-compare-cli>
      <button type="button" class="cmp-cli-toggle" aria-expanded={open.get()} aria-controls={open.get() ? `${uid}-body` : undefined} data-compare-cli-toggle onclick={() => open.set(!open.peek())}>
        <ChevronRight size={14} class={open.get() ? 'chev open' : 'chev'} aria-hidden="true" />
        <span class="cmp-cli-title">CI regression gate</span>
        <span class="cmp-cli-meta mono">folo bench compare</span>
      </button>
      {open.get() && baseline.get() && candidate.get() && cli.get() ? (
        <div class="cmp-cli-body" id={`${uid}-body`}>
          <div class="cmp-cli-head"><span class="cmp-cli-shell">In {SHELL}:</span><Segmented label="Output format" size="sm" bind:value={format} options={FORMATS} /></div>
          <div class="cmp-cli-controls">
            {candidates.get().length > 1 ? (
              <div class="cmp-cli-field"><label class="cmp-cli-lbl" for={`${uid}-cand`}>Candidate (vs {props.labelOf(baseline.get()!)})</label><Select id={`${uid}-cand`} size="sm" value={candidate.get()!.id} options={candidateOptions.get()} onchange={(eid) => eid && pickedCandidate.set(eid)} /></div>
            ) : <p class="cmp-cli-pair">Comparing <span class="pair-name">{props.labelOf(candidate.get()!)}</span> against baseline <span class="pair-name">{props.labelOf(baseline.get()!)}</span>.</p>}
            <div class="cmp-cli-gate">
              <label class="cmp-cli-check"><input type="checkbox" data-compare-cli-fail bind:checked={failOnRegression} /><span class="cbox" aria-hidden="true"><Check size={11} strokeWidth={2.5} /></span><span>Fail on regression (<span class="mono">--fail-on-regression</span>)</span></label>
              {failOnRegression.get() ? (
                <div class="cmp-cli-delta"><label class="cmp-cli-lbl" for={`${uid}-min-delta`}>Min delta (pts)</label><input id={`${uid}-min-delta`} type="text" inputmode="decimal" class="delta-in num" class:invalid={!!cli.get()!.minDeltaError} placeholder="0.0" aria-invalid={cli.get()!.minDeltaError ? 'true' : undefined} aria-describedby={cli.get()!.minDeltaError ? `${uid}-min-delta-err` : undefined} data-compare-cli-min-delta bind:value={minDelta} /></div>
              ) : null}
            </div>
          </div>
          {cli.get()!.minDeltaError ? <p class="cmp-cli-err" id={`${uid}-min-delta-err`} role="alert">{cli.get()!.minDeltaError}</p>
            : <CommandLine command={cli.get()!.line} label="Benchmark compare CLI command" copied={failOnRegression.get() ? 'Run this command in CI or a terminal to fail if the candidate score regresses.' : 'Run this command in a terminal to print the head-to-head comparison.'} />}
          {hasStalePair.get() ? <p class="cmp-cli-note">One of these entries is from an earlier benchmark fingerprint; <span class="mono">folo bench compare</span> will print a comparability warning.</p> : null}
          {serverUrl.get() ? <p class="cmp-cli-note">Targets <span class="mono">{serverUrl.get()}</span>; if this server requires a token, set <span class="mono">FOLO_TOKEN</span> in your terminal or CI.</p> : null}
        </div>
      ) : null}
    </div>
  );
}

interface SideBySideProps {
  benchId?: string; shown: BenchEntry[]; rows: Row[]; old: boolean[]; labelOf: (e: BenchEntry) => string;
  best: (key: string, values: (number | null)[], d: number) => Set<number>; makeBaseline: (eid: string) => void;
  keyMark: (eid: string) => JSX.Element; color: (eid: string) => string;
  onCopyMarkdown?: () => void; onDownloadCsv?: () => void; copiedMd?: boolean; exportDisabled?: boolean;
}

export default function SideBySide(props: SideBySideProps) {
  const baseId = `${createUniqueId()}-base`, baselineOptions = computed(() => props.shown.map((e) => ({ value: e.id, label: props.labelOf(e) })));
  let tableEl: HTMLTableElement | undefined;
  const diffOf = (row: () => Row, v: () => number, i: number) =>
    props.old[i] || props.old[0] || (row().key === 'accuracy' && (!props.shown[i]?.scored || !props.shown[0]?.scored)) ? null : diffAsPrinted(v(), row().values[0] ?? null, row().d);

  function swapBaseline(eid: string) {
    props.makeBaseline(eid);
    queueMicrotask(() => { if (document.activeElement && document.activeElement !== document.body && tableEl?.contains(document.activeElement)) return; (tableEl?.querySelector<HTMLButtonElement>('button.swap') ?? tableEl)?.focus(); });
  }
  const showExport = computed(() => props.shown.length >= 2 && !!(props.onCopyMarkdown || props.onDownloadCsv)), comparable = computed(() => !props.old.some(Boolean));
  const scoreBar = (entry: () => BenchEntry | undefined) => (
    <span class="score-track" aria-hidden="true"><span style:width={`${Math.max(0, Math.min(100, entry()?.score?.total ?? 0))}%`} style:background={entry() ? props.color(entry()!.id) : undefined} /></span>
  );
  return (
    <Panel title="Side by side" meta="change from baseline" pad="none" actions={showExport.get() ? () => (
      <span class="sbs-export-actions" data-compare-export-actions>
        {props.onCopyMarkdown ? <Button size="sm" variant="ghost" icon={props.copiedMd ? Check : Copy} disabled={props.exportDisabled} data-compare-copy-md onclick={props.onCopyMarkdown}>{props.copiedMd ? 'Copied' : 'Copy Markdown'}</Button> : null}
        {props.onDownloadCsv ? <Button size="sm" variant="ghost" icon={Download} disabled={props.exportDisabled} data-compare-download-csv onclick={props.onDownloadCsv} aria-label="Download CSV"><span class="csv-label">Download </span>CSV</Button> : null}
      </span>
    ) : undefined}>
      <div class="scroll">
        <table ref={(el) => (tableEl = el)} tabindex={-1} class="table cmp" aria-label="Scores and axes side by side">
          <thead>
            <tr>
              <th scope="col" class="lead m-col"><span class="sr-only">Measure</span></th>
              <For each={props.shown} key={(e) => e.id}>{(e, i) => (
                <th scope="col" class="r e-col"><span class="eh">{props.keyMark(e().id)}<span class="eh-n">{props.labelOf(e())}</span></span>{' '}<span class="role">{i() === 0 ? 'Baseline' : <button type="button" class="swap" aria-label={`Make baseline: ${props.labelOf(e())}`} onclick={() => swapBaseline(e().id)}>Make baseline</button>}</span></th>
              )}</For>
            </tr>
          </thead>
          <tbody>
            <For each={props.rows} key={(r) => r.key}>{(row) => {
              const b = computed(() => props.best(row().key, row().values, row().d));
              return (
                <tr class:total={row().key === 'score'}>
                  <th scope="row" class="lead">{row().label}</th>
                  <Index each={row().values}>{(v, i) => (
                    <td class="r num" class:top={b.get().has(i)}>{v() === null ? <NoValue label="not measured" /> : <>{b.get().has(i) ? <span class="best">best</span> : null}{row().fmt(v()!)}{' '}{i > 0 && diffOf(row, v as () => number, i) ? <span class="dd">{diffOf(row, v as () => number, i)}</span> : null}{row().key === 'score' && comparable.get() ? scoreBar(() => props.shown[i]) : null}</>}</td>
                  )}</Index>
                </tr>
              );
            }}</For>
          </tbody>
        </table>
      </div>
      {props.shown.length >= 2 ? <div class="sbs-base"><label class="sbs-base-lbl" for={baseId}>Baseline</label><Select id={baseId} size="sm" value={props.shown[0]!.id} options={baselineOptions.get()} onchange={(eid) => eid && eid !== props.shown[0]?.id && props.makeBaseline(eid)} /></div> : null}
      <ul class="sbs" aria-label="Scores and axes, entry by entry">
        <For each={props.rows} key={(r) => r.key}>{(row) => {
          const b = computed(() => props.best(row().key, row().values, row().d));
          return (
            <li class:total={row().key === 'score'}>
              <span class="sbs-h">{row().label}</span>{' '}
              <span class="sbs-g">
                <For each={props.shown} key={(e) => e.id}>{(e, i) => {
                  const v = () => row().values[i()] ?? null;
                  return (
                    <span class="sbs-v" class:top={b.get().has(i())}>
                      <span class="sbs-n">{props.keyMark(e().id)}<span>{props.labelOf(e())}</span></span>{' '}
                      <span class="num">{v() === null ? <NoValue label="not measured" /> : <>{row().fmt(v()!)}<span class="sbs-notes">{i() > 0 ? (diffOf(row, v as () => number, i()) ? <span class="dd">{diffOf(row, v as () => number, i())}</span> : null) : <span class="dd">baseline</span>}{b.get().has(i()) ? <span class="dd">best</span> : null}</span></>}</span>
                      {row().key === 'score' && comparable.get() && v() !== null ? scoreBar(e) : null}
                    </span>
                  );
                }}</For>
              </span>
            </li>
          );
        }}</For>
      </ul>
      {props.benchId && props.shown.length >= 2 ? <CompareCli benchId={props.benchId} shown={props.shown} old={props.old} labelOf={props.labelOf} /> : null}
    </Panel>
  );
}

interface DotRow { key: string; name: string; values: (number | null)[]; note?: string; graded?: (number | null)[]; truths?: number; }
interface DotRowsProps {
  rows: DotRow[]; inline?: boolean; keys: DotKey[]; domain: [number, number];
  format: (v: number) => string; tickFormat?: (v: number) => string; label: string; highlight?: string | null; sub?: (key: string) => string;
}
const dotShape = (k: () => DotKey) => (
  <>{k().shape === 'circle' ? <circle r="4.5" style:fill={k().color} /> : k().shape === 'square' ? <rect x="-4" y="-4" width="8" height="8" style:fill={k().color} /> : k().shape === 'diamond' ? <path d="M0 -5.5 L5.5 0 L0 5.5 L-5.5 0 Z" style:fill={k().color} /> : <path d="M0 -5 L5 4.5 L-5 4.5 Z" style:fill={k().color} />}</>
);
const dotGlyph = (k: () => DotKey) => <svg class="g" width="12" height="12" viewBox="-6 -6 12 12" aria-hidden="true">{dotShape(k)}</svg>;

/** Aligned dot plot: one row per condition or class, one shaped mark per compared entry on a shared scale. */
export function DotRows(props: DotRowsProps) {
  const highlight = () => props.highlight ?? null, trackWidth = signal(0), pointed = signal<string | null>(null), spoken = signal('');
  const ticks = computed(() => capTicks(props.domain[0], props.domain[1], Math.max(2, Math.min(5, 1 + Math.floor(trackWidth.get() / 32)))));
  const pos = (v: number) => `${(along(props.domain, v) * 100).toFixed(2)}%`, read = computed(() => props.rows.find((r) => r.key === pointed.get()));
  const hasCoverage = computed(() => props.rows.some((r) => !!r.graded)), legendHeight = signal(0);
  let listEl: HTMLUListElement | undefined, lastPointer: [number, number] | undefined;

  function inspect(e: PointerEvent, row: DotRow) {
    if (props.inline || e.pointerType === 'touch' || (lastPointer?.[0] === e.clientX && lastPointer[1] === e.clientY)) return;
    lastPointer = [e.clientX, e.clientY]; pointed.set(row.key);
  }
  const coverage = (row: DotRow | undefined, i: number) => {
    const n = row?.graded?.[i];
    return n == null ? '' : `${num(n)}${row?.truths != null && row.truths > n ? ` of ${num(row.truths)}` : ''} graded`;
  };
  function readRow(row: DotRow) {
    pointed.set(row.key);
    if (props.inline) queueMicrotask(() => { if (pointed.peek() === row.key) listEl?.querySelector('.row.on')?.scrollIntoView?.({ block: 'nearest' }); });
    spoken.set([row.name, ...props.keys.map((k, i) => [k.name, row.values[i] == null ? 'not run' : props.format(row.values[i]!), coverage(row, i)].filter(Boolean).join(' '))].join(', '));
  }
  function onkeydown(e: KeyboardEvent) {
    const rows = props.rows; if (!rows.length) return;
    const i = rows.findIndex((r) => r.key === pointed.peek());
    if (e.key === 'Escape') { if (i >= 0) e.preventDefault(); pointed.set(null); spoken.set(''); return; }
    const j = e.key === 'ArrowDown' ? Math.min(rows.length - 1, i + 1) : e.key === 'ArrowUp' ? (i < 0 ? 0 : Math.max(0, i - 1)) : e.key === 'Home' ? 0 : e.key === 'End' ? rows.length - 1 : -1;
    if (j < 0) return;
    e.preventDefault(); readRow(rows[j]!); if (!props.inline) listEl?.children[j]?.scrollIntoView?.({ block: 'nearest' });
  }
  const order = computed(() => { const h = highlight(); return props.keys.map((k, i) => ({ k, i })).sort((a, b) => Number(a.k.id === h) - Number(b.k.id === h)); });
  const readText = (i: number) => (!read.get() ? '' : read.get()!.values[i] === null ? 'not run' : props.format(read.get()!.values[i]!));
  const tickText = (t: number) => (props.tickFormat ?? props.format)(t);
  const inlineReadout = () => (
    <p class="readout num" aria-hidden="true">
      {read.get() ? <><span class="t">{read.get()?.name}</span><For each={props.keys} key={(k) => k.id}>{(k, i) => <span class="rv">{dotGlyph(k)}<span class="entry">{k().name}</span>{read.get()?.graded ? <span class="sample">{coverage(read.get(), i())}</span> : null}<span class="score">{readText(i())}</span></span>}</For></>
        : <span class="t">Tap or point at a row to read its values.</span>}
    </p>
  );
  return (
    <div class="dots" role="group" aria-roledescription="chart" aria-label={`${props.label}. Focus and use the up and down arrow keys to read each row.`} tabindex={0} onkeydown={onkeydown} onblur={() => pointed.set(null)}>
      {props.inline ? <div class="legend" aria-hidden="true"><For each={props.keys} key={(k) => k.id}>{(k) => <span class="rv">{dotGlyph(k)}{k().name}</span>}</For></div> : (
        <div class="readout readings" bind:offsetHeight={legendHeight} style={{ '--entries': props.keys.length }} aria-hidden="true">
          <span class="t">{read.get()?.name ?? 'Point to a row or use ↑ ↓'}</span>
          <For each={props.keys} key={(k) => k.id}>{(k, i) => <div class="rv">{dotGlyph(k)}<span class="entry">{k().name}</span><span class="num score">{read.get() ? readText(i()) : '—'}</span>{hasCoverage.get() ? <span class="num sample">{coverage(read.get(), i())}</span> : null}</div>}</For>
        </div>
      )}
      <div class="row axis" aria-hidden="true"><span /><span class="scale" bind:clientWidth={trackWidth}><For each={ticks.get()} key={(t) => t}>{(t) => <span class="tk num" style:left={pos(t())}>{tickText(t())}</span>}</For></span></div>
      <ul ref={(el) => (listEl = el)} style={{ '--legend-h': props.inline ? '0px' : `${legendHeight.get()}px` }}>
        <For each={props.rows} key={(r) => r.key}>{(r) => {
          const offset = computed(() => dotOffsets(props.domain, r().values, trackWidth.get()));
          return (
            <li class="row" class:on={pointed.get() === r().key} onpointermove={(e) => inspect(e, r())} onclick={() => readRow(r())}>
              <span class="name"><span class="nm">{r().name}</span>{props.sub ? <span class="sub">{props.sub(r().key)}</span> : null}</span>
              <span class="track" style:height={`${Math.max(28, ...offset.get().map((v) => 2 * Math.abs(v) + 16))}px`}>
                <For each={ticks.get()} key={(t) => t}>{(t) => <span class="grid" style:left={pos(t())} />}</For>
                <For each={order.get()} key={(o) => o.k.id}>{(o) => {
                  const v = () => r().values[o().i] ?? null;
                  return <>{v() !== null ? <svg class="m" class:dim={highlight() !== null && highlight() !== o().k.id} style:left={pos(v()!)} style:transform={`translateY(${offset.get()[o().i] ?? 0}px)`} width="12" height="12" viewBox="-6 -6 12 12" aria-hidden="true">{dotShape(() => o().k)}</svg> : null}</>;
                }}</For>
              </span>
              {props.inline && pointed.get() === r().key ? inlineReadout() : null}
            </li>
          );
        }}</For>
      </ul>
      <p class="sr-only" aria-live="polite">{spoken.get()}</p>
      {props.inline && !read.get() ? inlineReadout() : null}
    </div>
  );
}

css`
  .cmp { table-layout: fixed; }
  .m-col { width: 200px; }
  .cmp thead th { height: auto; padding-top: var(--space-2); padding-bottom: var(--space-2); vertical-align: bottom; }
  .eh { display: inline-flex; align-items: center; justify-content: flex-end; gap: var(--space-2); max-width: 100%; color: var(--text-primary); font-weight: var(--weight-medium); white-space: normal; }
  .eh-n { overflow-wrap: anywhere; text-align: right; }
  .role { display: block; font-weight: var(--weight-regular); color: var(--text-tertiary); }
  .swap { color: var(--text-secondary); text-decoration: underline; text-decoration-color: var(--line-strong); text-underline-offset: 3px; }
  .cmp tbody th.lead { font-size: var(--type-base-size); line-height: var(--type-base-line); color: var(--text-primary); }
  .cmp tbody tr:last-child th { border-bottom: 0; }
  .cmp tr.total :is(th, td), .top { font-weight: var(--weight-semibold); }
  .cmp tr.total td, .sbs .total .num { font-size: var(--type-lg-size); font-weight: var(--weight-semibold); }
  .cmp tr.total td { padding: var(--space-3); vertical-align: bottom; }
  .score-track { display: block; height: 6px; margin-top: var(--space-2); overflow: hidden; border-radius: var(--radius-full); background: var(--bg-active); }
  .score-track > span { display: block; height: 100%; border-radius: inherit; }
  .best { margin-right: var(--space-2); font-size: var(--type-sm-size); font-weight: var(--weight-regular); color: var(--text-tertiary); }
  .dd { display: inline-block; min-width: 4.5em; margin-left: var(--space-2); font-size: var(--type-sm-size); font-weight: var(--weight-regular); color: var(--text-tertiary); text-align: right; }
  .sbs-export-actions { display: inline-flex; flex-wrap: wrap; align-items: center; gap: var(--space-2); }
  .sbs, .sbs-base { display: none; }
  .dots { display: grid; min-width: 0; }
  .legend { display: flex; flex-wrap: wrap; gap: var(--space-2) var(--space-4); margin-bottom: var(--space-3); padding-inline: var(--space-2); font-size: var(--type-sm-size); line-height: var(--type-sm-line); overflow-wrap: anywhere; }
  .dots .row { display: grid; grid-template-columns: minmax(120px, 200px) minmax(0, 1fr); align-items: center; gap: var(--space-4); min-height: 32px; padding: 0 var(--space-2); border-radius: var(--radius-sm); }
  .dots li.row { border-top: 1px solid var(--line-subtle); border-radius: 0; }
  .dots li.row.on { background: var(--bg-hover); }
  .dots .row.axis { min-height: 20px; }
  .dots .name { display: grid; min-width: 0; }
  .dots .nm, .dots .t, .readings .entry, .dots .row .entry { overflow-wrap: anywhere; }
  .dots .sub { font-size: var(--type-sm-size); line-height: 14px; color: var(--text-tertiary); }
  .dots .scale, .dots .track { position: relative; display: block; margin: 0 8px; }
  .dots .scale { height: 16px; }
  .dots .track { height: 28px; }
  .dots .tk { position: absolute; top: 0; transform: translateX(-50%); color: var(--chart-label); /* small: chart tick */ font-size: var(--type-xs-size); }
  .dots .grid { position: absolute; top: 2px; bottom: 2px; width: 1px; background: var(--chart-grid); }
  .dots .m { position: absolute; top: 50%; margin: -6px 0 0 -6px; overflow: visible; }
  .dots .m :global(:is(circle, rect, path)) { stroke: var(--bg-panel); stroke-width: 1.5; }
  .dots .m.dim { opacity: 0.35; }
  .dots .readout { display: flex; flex-wrap: wrap; align-items: center; gap: var(--space-1) var(--space-4); min-height: 32px; padding: var(--space-2) var(--space-2) 0; font-size: var(--type-sm-size); line-height: var(--type-sm-line); border-top: 1px solid var(--line-subtle); }
  .dots .t { color: var(--text-secondary); }
  .dots .rv { display: inline-flex; align-items: center; gap: 6px; color: var(--text-primary); }
  .dots .g { flex-shrink: 0; }
  .dots .readings { display: grid; grid-template-columns: minmax(96px, 140px) repeat(var(--entries), minmax(0, 1fr)); position: sticky; top: var(--size-topbar); z-index: 2; padding-block: var(--space-2); margin-bottom: var(--space-2); border-top: none; border-bottom: 1px solid var(--line-subtle); background: var(--bg-panel); }
  .readings .t { font-weight: var(--weight-medium); }
  .readings .rv { display: grid; grid-template-columns: 12px minmax(0, 1fr); gap: 0 var(--space-1-5); align-content: start; align-self: stretch; }
  .readings .score, .readings .sample { grid-column: 2; min-height: var(--type-sm-line); }
  .readings .score { font-weight: var(--weight-semibold); font-size: var(--type-md-size); line-height: var(--type-md-line); }
  .readings .sample, .dots .row .sample { color: var(--text-secondary); }
  .dots:has(.readings) li { scroll-margin-top: calc(var(--legend-h) + var(--space-2)); }
  .cmp-cli { border-top: 1px solid var(--line-subtle); padding: var(--space-3) var(--space-4); display: grid; gap: var(--space-2); min-width: 0; }
  .cmp-cli-toggle { display: flex; align-items: center; gap: var(--space-2); width: 100%; min-height: var(--control-sm); padding: 0; color: var(--text-primary); text-align: left; }
  .cmp-cli-toggle :global(svg.chev) { flex-shrink: 0; color: var(--text-tertiary); transition: transform var(--dur-fast) var(--ease-standard); }
  .cmp-cli-toggle :global(svg.chev.open) { transform: rotate(90deg); }
  .cmp-cli-title { font-size: var(--type-sm-size); font-weight: var(--weight-medium); color: var(--text-secondary); }
  .cmp-cli-meta { margin-left: auto; font-size: var(--type-sm-size); color: var(--text-tertiary); }
  .cmp-cli-body { display: grid; gap: var(--space-3); padding-top: var(--space-1); min-width: 0; }
  .cmp-cli-head, .cmp-cli-controls { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: var(--space-2) var(--space-3); }
  .cmp-cli-shell, .cmp-cli-pair, .cmp-cli-note, .cmp-cli-lbl, .cmp-cli-err { font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-tertiary); }
  .cmp-cli-lbl, .cmp-cli-note .mono, .cmp-cli-check .mono { color: var(--text-secondary); }
  .pair-name { color: var(--text-secondary); font-weight: var(--weight-medium); }
  .cmp-cli-field, .cmp-cli-delta { display: inline-flex; flex-wrap: wrap; align-items: center; gap: var(--space-2); min-width: 0; }
  .cmp-cli-gate { display: flex; flex-wrap: wrap; align-items: center; gap: var(--space-3); }
  .cmp-cli-check { position: relative; display: inline-flex; align-items: center; gap: var(--space-2); font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); cursor: pointer; width: fit-content; }
  .cmp-cli-check input { position: absolute; opacity: 0; width: 1px; height: 1px; }
  .cbox { display: grid; place-items: center; width: 14px; height: 14px; border-radius: var(--radius-xs); border: 1px solid var(--line-control); background: var(--bg-inset); color: transparent; flex-shrink: 0; }
  .cmp-cli-check input:checked + .cbox { border-color: var(--text-primary); background: var(--text-primary); color: var(--bg-panel); }
  .cmp-cli-check input:focus-visible + .cbox { outline: var(--size-focus-ring) solid var(--focus); outline-offset: 2px; }
  .delta-in { width: 80px; height: var(--control-sm); padding: 0 var(--space-2); border-radius: var(--radius-sm); border: 1px solid var(--line-control); background: var(--bg-inset); color: var(--text-primary); font-size: var(--type-sm-size); font-family: var(--font-mono); }
  .delta-in:focus-visible { outline: var(--size-focus-ring) solid var(--focus); outline-offset: 1px; }
  .delta-in.invalid { border-color: var(--danger-solid); }
  .cmp-cli-err { color: var(--danger-text); }
  @media (pointer: coarse) {
    .cmp-cli-toggle, .cmp-cli-check { min-height: 44px; }
    .delta-in { height: 44px; font-size: var(--type-lg-size); }
  }
  @media (max-width: 1279px) { .cmp .dd { display: block; min-width: 0; margin-left: 0; } }
  @media (max-width: 767px) {
    .sbs-export-actions :global(.btn) { --h: 44px; padding: 0 var(--space-2); }
    .csv-label, .scroll:has(.cmp), .dots .row .readout .t { display: none; }
    .sbs-base { display: flex; align-items: center; gap: var(--space-3); padding: var(--space-3) var(--space-4); border-bottom: 1px solid var(--line-subtle); }
    .sbs-base-lbl { flex-shrink: 0; font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); }
    .sbs-base :global(.select) { flex: 1; }
    .sbs { display: grid; }
    .sbs li { display: grid; gap: var(--space-2); padding: var(--space-3) var(--space-4); border-top: 1px solid var(--line-subtle); }
    .sbs li:first-child { border-top: 0; }
    .sbs-h { font-weight: var(--weight-medium); }
    .sbs-g { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: var(--space-2) var(--space-4); }
    .sbs-v { display: grid; grid-template-rows: 1fr auto; min-width: 0; row-gap: var(--space-1); }
    .sbs-n { display: flex; align-items: baseline; gap: var(--space-2); min-width: 0; font-size: var(--type-sm-size); line-height: var(--type-sm-line); color: var(--text-secondary); overflow-wrap: anywhere; }
    .sbs-v .score-track { margin-top: var(--space-1); }
    .sbs-notes { display: flex; gap: var(--space-2); min-height: var(--type-sm-line); line-height: var(--type-sm-line); }
    .sbs-v .dd { margin: 0; min-width: 0; }
    .dots .row { grid-template-columns: minmax(84px, 112px) minmax(0, 1fr); gap: var(--space-2); }
    .dots li.row { min-height: 44px; }
    .dots li.on { padding-block: var(--space-2); }
    .dots .row .readout { display: grid; grid-column: 1 / -1; padding: 0; border-top: none; min-height: 0; }
    .dots .row .rv { display: grid; grid-template-columns: 12px minmax(0, 1fr) auto; gap: 0 var(--space-2); }
    .dots .row .sample { grid-column: 2; }
    .dots .row .score { grid-column: 3; grid-row: 1; font-weight: var(--weight-medium); }
  }
`;
