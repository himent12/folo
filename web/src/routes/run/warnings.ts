// Trainer short-run/warmup schedule warning detection, plain-language formatting, and incremental log scanner.
import type { AppendLog, LogCursor } from '$lib/api/appendLog';
import type { LogLine } from '$lib/api/types';
import { count, num } from '$lib/format';

const SCHEDULE = [/^this run takes only \d+ optimizer steps?\b/, /^warmup takes \d+ of the run's \d+ optimizer steps?\b/];
const SHORT = /^this run takes only (\d+) optimizer steps? \((\d+) epochs? × (\d+):/;
const WARMUP = /^warmup takes (\d+) of the run's (\d+) optimizer steps?\b/;
const ROUND_EPOCHS = [10, 20, 30, 50, 100, 150, 200, 300, 500, 1000, 2000, 5000, 10000];

/** Minimum optimizer steps a from-scratch run needs to learn (`folo_vision::train::SHORT_RUN_STEPS`). */
export const SHORT_RUN_STEPS = 200;

/** Best mAP50-95 threshold above which a warned short run is considered to have learned. */
export const LEARNED_MAP = 0.2;

const isScheduleWarn = (l: LogLine) => l.level === 'warn' && SCHEDULE.some((re) => re.test(l.message));

/** Deduplicated schedule warnings from `logs`, in order. */
export function scheduleWarnings(logs: readonly LogLine[]): string[] {
  const out: string[] = [];
  for (const l of logs) if (isScheduleWarn(l) && !out.includes(l.message)) out.push(l.message);
  return out;
}

/** Minimum epochs that clear the short-run warning (`ceil(200 / spe)` or message fallback), or null. */
export function minimumEpochs(warnings: readonly string[]): number | null {
  for (const w of warnings) {
    const s = SHORT.exec(w);
    if (s && Number(s[3]) > 0) return Math.ceil(SHORT_RUN_STEPS / Number(s[3]));
    const m = /\bTrain for at least (\d+) epochs?\b/i.exec(w);
    if (m) return Number(m[1]);
  }
  return null;
}

/** Suggested round epoch count clearing the short-run warning and at least 2× current epochs, or null. */
export function suggestedEpochs(warnings: readonly string[], epochs: number): number | null {
  const min = minimumEpochs(warnings);
  if (min === null) return null;
  const want = Math.max(min, 2 * epochs);
  return ROUND_EPOCHS.find((n) => n >= want) ?? ROUND_EPOCHS[ROUND_EPOCHS.length - 1]!;
}

/** Callout title for schedule warnings. */
export function scheduleTitle(warnings: readonly string[], learned = false): string {
  if (!warnings.some((w) => SHORT.test(w))) return 'Mostly warmup:';
  return learned ? 'More epochs would likely improve this:' : 'Too short to learn:';
}

/** One-line cause summarizing the primary schedule warning. */
export function shortCause(warnings: readonly string[]): string {
  for (const w of warnings) {
    const s = SHORT.exec(w);
    if (s) return count(Number(s[1]), 'optimizer step');
  }
  for (const w of warnings) {
    const m = WARMUP.exec(w);
    if (m) return `warmup takes ${num(Number(m[1]))} of ${count(Number(m[2]), 'optimizer step')}`;
  }
  return '';
}

/** Rewrites an engine warning in plain sentences without config key jargon. */
export function plain(message: string, learned = false): string {
  const text = (learned ? message.replace(/\bto learn anything, so expect an mAP near 0\b/, 'before it stops improving') : message)
    .replace(/\b1 optimizer steps\b/g, '1 optimizer step')
    .replace(/\(\d+ epochs? × (\d+): /, (_, spe: string) => `(${spe} per epoch: `)
    .replace(/\bthe learning rate reaches lr0\b/g, 'the learning rate reaches its initial value')
    .replace(/\blr0\b/g, 'the initial learning rate')
    .replace(/\blower warmup_epochs \(now ([\d.]+)\)/g, (_, n: string) => `shorten the warmup (now ${n} ${n === '1' ? 'epoch' : 'epochs'})`)
    .replace(/\bwarmup_epochs\b/g, 'the warmup');
  return sentences(text);
}

/** Formats semicolon-separated engine clauses as capitalised sentences. */
export function sentences(message: string): string {
  const body = message
    .trim()
    .split(/;\s+/)
    .map((s) => {
      const clean = s.replace(/[.\s]+$/, '');
      return clean.charAt(0).toUpperCase() + clean.slice(1);
    })
    .join('. ');
  return body ? `${body}.` : '';
}

/** Incremental schedule-warning tracker over `AppendLog<LogLine>` preserving array identity when unchanged. */
export class WarningsLog {
  #cursor: LogCursor | null = null;
  #kept: { line: LogLine; at: number }[] = [];
  #out: string[] = [];

  /** Returns the current schedule warnings matching `scheduleWarnings(log.items)`. */
  sync(log: AppendLog<LogLine>): string[] {
    const r = log.read(this.#cursor);
    this.#cursor = r.cursor;
    let changed = false;
    if (r.reset) {
      changed = this.#kept.length > 0;
      this.#kept = [];
    } else if (r.dropped) {
      let n = 0;
      while (n < this.#kept.length && this.#kept[n]!.at < r.cursor.start) n++;
      if (n) {
        this.#kept.splice(0, n);
        changed = true;
      }
    }
    let at = r.cursor.end - r.added.length;
    for (const line of r.added) {
      if (isScheduleWarn(line)) {
        this.#kept.push({ line, at });
        changed = true;
      }
      at++;
    }
    if (changed) {
      const next = scheduleWarnings(this.#kept.map((k) => k.line));
      if (next.length !== this.#out.length || next.some((w, i) => w !== this.#out[i])) this.#out = next;
    }
    return this.#out;
  }
}
