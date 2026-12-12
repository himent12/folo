// Pure CLI command builder for `folo bench compare` with output format and CI regression-gate flags.
import { quote } from '$lib/trainCli';

export type BenchCompareCliFormat = 'table' | 'markdown' | 'csv';
interface BenchCompareCliOptions {
  benchId: string; baselineId: string; candidateId: string;
  format?: BenchCompareCliFormat; failOnRegression?: boolean; minDelta?: string; serverUrl?: string | null;
}
interface BenchCompareCliResult { argv: string[]; line: string; minDeltaError: string | null; }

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
export function buildBenchCompareCli(opts: BenchCompareCliOptions): BenchCompareCliResult {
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
