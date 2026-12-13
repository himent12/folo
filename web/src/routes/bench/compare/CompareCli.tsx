// Collapsible `folo bench compare` CI regression-gate CLI panel inside SideBySide.
import Check from '$icons/check';
import ChevronRight from '$icons/chevron-right';
import { computed, createUniqueId, css, effect, signal, untrack } from 'fw';
import { hub } from '$lib/api/index';
import type { BenchEntry } from '$lib/api/types';
import { prefs } from '$lib/prefs';
import { cliServerUrl, quote, SHELL } from '$lib/trainCli';
import CommandLine from '$lib/ui/CommandLine';
import Segmented from '$lib/ui/Segmented';
import Select from '$lib/ui/Select';

export type BenchCompareCliFormat = 'table' | 'markdown' | 'csv';
interface BenchCompareCliOptions {
  benchId: string; baselineId: string; candidateId: string;
  format?: BenchCompareCliFormat; failOnRegression?: boolean; minDelta?: string; serverUrl?: string | null;
}

/** Validates an optional `--min-delta` input string (empty = default `0.0`, finite numbers including negatives allowed). */
export function parseMinDelta(raw: string | undefined): { value: number | null; error: string | null } {
  const trimmed = (raw ?? '').trim();
  if (!trimmed) return { value: null, error: null };
  const n = Number(trimmed);
  return Number.isFinite(n)
    ? { value: Object.is(n, -0) ? 0 : n, error: null }
    : { value: null, error: 'Enter a finite score delta in points (e.g. 0 or -0.5).' };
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
  if (fail) {
    argv.push('--fail-on-regression'); parts.push('--fail-on-regression');
    if (parsed.value !== null) pushOpt('--min-delta', String(parsed.value));
  }
  const server = opts.serverUrl?.trim();
  if (server) pushOpt('--server', server);
  if (endFlags) (argv.push('--', ...pos), parts.push('--', ...pos.map(quote)));
  return { argv, line: parts.join(' '), minDeltaError: parsed.error };
}

interface CompareCliProps { benchId: string; shown: readonly BenchEntry[]; old: readonly boolean[]; labelOf: (e: BenchEntry) => string; }

const FORMATS: { value: BenchCompareCliFormat; label: string }[] = [
  { value: 'table', label: 'Table' }, { value: 'markdown', label: 'Markdown' }, { value: 'csv', label: 'CSV' },
];

export default function CompareCli(props: CompareCliProps) {
  const uid = createUniqueId(), open = signal(false), format = signal<BenchCompareCliFormat>('table');
  const failOnRegression = signal(true), minDelta = signal(''), pickedCandidate = signal('');
  const baseline = computed(() => props.shown[0]), candidates = computed(() => props.shown.slice(1));

  effect(() => {
    const list = candidates.get();
    if (list.length && !list.some((e) => e.id === untrack(() => pickedCandidate.get()))) pickedCandidate.set(list[0]!.id);
  });

  const candidate = computed(() => candidates.get().find((e) => e.id === pickedCandidate.get()) ?? candidates.get()[0]);
  const candidateOptions = computed(() => candidates.get().map((e) => ({ value: e.id, label: props.labelOf(e) })));
  const serverUrl = computed(() => cliServerUrl(prefs.serverUrl, hub.mode));
  const cli = computed(() => {
    const base = baseline.get(), cand = candidate.get();
    return base && cand
      ? buildBenchCompareCli({ benchId: props.benchId, baselineId: base.id, candidateId: cand.id, format: format.get(), failOnRegression: failOnRegression.get(), minDelta: minDelta.get(), serverUrl: serverUrl.get() })
      : null;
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
          <div class="cmp-cli-head">
            <span class="cmp-cli-shell">In {SHELL}:</span>
            <Segmented label="Output format" size="sm" bind:value={format} options={FORMATS} />
          </div>
          <div class="cmp-cli-controls">
            {candidates.get().length > 1 ? (
              <div class="cmp-cli-field">
                <label class="cmp-cli-lbl" for={`${uid}-cand`}>Candidate (vs {props.labelOf(baseline.get()!)})</label>
                <Select id={`${uid}-cand`} size="sm" value={candidate.get()!.id} options={candidateOptions.get()} onchange={(eid) => eid && pickedCandidate.set(eid)} />
              </div>
            ) : (
              <p class="cmp-cli-pair">Comparing <span class="pair-name">{props.labelOf(candidate.get()!)}</span> against baseline <span class="pair-name">{props.labelOf(baseline.get()!)}</span>.</p>
            )}
            <div class="cmp-cli-gate">
              <label class="cmp-cli-check">
                <input type="checkbox" data-compare-cli-fail bind:checked={failOnRegression} />
                <span class="cbox" aria-hidden="true"><Check size={11} strokeWidth={2.5} /></span>
                <span>Fail on regression (<span class="mono">--fail-on-regression</span>)</span>
              </label>
              {failOnRegression.get() ? (
                <div class="cmp-cli-delta">
                  <label class="cmp-cli-lbl" for={`${uid}-min-delta`}>Min delta (pts)</label>
                  <input id={`${uid}-min-delta`} type="text" inputmode="decimal" class="delta-in num" class:invalid={!!cli.get()!.minDeltaError} placeholder="0.0" aria-invalid={cli.get()!.minDeltaError ? 'true' : undefined} aria-describedby={cli.get()!.minDeltaError ? `${uid}-min-delta-err` : undefined} data-compare-cli-min-delta bind:value={minDelta} />
                </div>
              ) : null}
            </div>
          </div>
          {cli.get()!.minDeltaError ? (
            <p class="cmp-cli-err" id={`${uid}-min-delta-err`} role="alert">{cli.get()!.minDeltaError}</p>
          ) : (
            <CommandLine command={cli.get()!.line} label="Benchmark compare CLI command" copied={failOnRegression.get() ? 'Run this command in CI or a terminal to fail if the candidate score regresses.' : 'Run this command in a terminal to print the head-to-head comparison.'} />
          )}
          {hasStalePair.get() ? <p class="cmp-cli-note">One of these entries is from an earlier benchmark fingerprint; <span class="mono">folo bench compare</span> will print a comparability warning.</p> : null}
          {serverUrl.get() ? <p class="cmp-cli-note">Targets <span class="mono">{serverUrl.get()}</span>; if this server requires a token, set <span class="mono">FOLO_TOKEN</span> in your terminal or CI.</p> : null}
        </div>
      ) : null}
    </div>
  );
}

css`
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
`;
