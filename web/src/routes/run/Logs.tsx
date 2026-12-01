// Streaming training log: level filter, search, copy visible, whole-line follow pinning, batched announcements, and tokenizer.
import ArrowDownToLine from '$icons/arrow-down-to-line';
import Copy from '$icons/copy';
import Search from '$icons/search';
import Volume2 from '$icons/volume-2';
import VolumeOff from '$icons/volume-off';
import { batch, computed, css, effect, For, signal, untrack } from 'fw';
import type { AppendLog, LogCursor } from '$lib/api/appendLog';
import type { LogLevel, LogLine } from '$lib/api/types';
import { clock } from '$lib/format';
import Button from '$lib/ui/Button';
import { feedback } from '$lib/ui/feedback';
import Input from '$lib/ui/Input';
import Panel from '$lib/ui/Panel';
import Segmented from '$lib/ui/Segmented';
import { tooltip } from '$lib/ui/tooltip';

export interface LogsProps {
  log: AppendLog<LogLine>;
  version: number;
  live: boolean;
  earlier?: number;
}

/** Token piece of a log message indicating whitespace or long breakable spans. */
export interface LogPiece {
  text: string;
  space?: boolean;
  long?: boolean;
}

/** Character length threshold above which a token may break mid-word on narrow lines. */
export const LONG = 32;

const VALUE_RE = /^[-+]?(\d[\d.,:/]*|\.\d+)(e[-+]?\d+)?[a-z%]*[,;)]?$/i;
const KEY_RE = /^[(]?[a-z][\w.\-/]*[:=]?$/i;
const FLAG_RE = /^--?[a-z][\w-]*$/i;

/** Splits a log message into wrap-safe pieces keeping key/value and flag/arg pairs together. */
export function logPieces(message: string): LogPiece[] {
  const parts = message.split(/(\s+)/).filter((p) => p !== '');
  const out: LogPiece[] = [];
  for (let i = 0; i < parts.length; i++) {
    const p = parts[i]!;
    if (/^\s+$/.test(p)) {
      out.push({ text: p, space: true });
      continue;
    }
    const next = parts[i + 2];
    const pair = parts[i + 1] === ' ' && next !== undefined && ((FLAG_RE.test(p) && !next.startsWith('-')) || (KEY_RE.test(p) && !FLAG_RE.test(p) && VALUE_RE.test(next)));
    const text = pair ? `${p} ${next}` : p;
    if (pair) i += 2;
    out.push(text.length > LONG ? { text, long: true } : { text });
  }
  return out;
}

const order: Record<LogLevel, number> = { debug: 0, info: 1, warn: 2, error: 3 };
const SHOWN = 500;
const INSET = 8;
const ANNOUNCE_MS = 10_000;

interface Kept {
  line: LogLine;
  at: number;
}

function dropBefore(list: Kept[], start: number) {
  let n = 0;
  while (n < list.length && list[n]!.at < start) n++;
  if (n) list.splice(0, n);
}

/** Incremental warn/error index over `AppendLog<LogLine>`. */
export class LevelIndex {
  #log: AppendLog<LogLine> | null = null;
  #cursor: LogCursor | null = null;
  warnUp: Kept[] = [];
  errors: Kept[] = [];

  get cursor(): LogCursor | null {
    return this.#cursor;
  }

  sync(log: AppendLog<LogLine>): void {
    if (log !== this.#log) {
      this.#log = log;
      this.#cursor = null;
    }
    const r = log.read(this.#cursor);
    this.#cursor = r.cursor;
    if (r.reset) {
      this.warnUp = [];
      this.errors = [];
    } else if (r.dropped) {
      dropBefore(this.warnUp, r.cursor.start);
      dropBefore(this.errors, r.cursor.start);
    }
    let at = r.cursor.end - r.added.length;
    for (const line of r.added) {
      const o = order[line.level];
      if (o >= 2) this.warnUp.push({ line, at });
      if (o >= 3) this.errors.push({ line, at });
      at++;
    }
  }

  get warn(): number {
    return this.warnUp.length - this.errors.length;
  }
  get error(): number {
    return this.errors.length;
  }
}

const lastLines = (list: Kept[], n: number) => list.slice(-n).map((k) => k.line);
const lineCount = (n: number) => `${n.toLocaleString('en-US')} ${n === 1 ? 'line' : 'lines'}`;
const matchesNeedle = (l: LogLine, q: string) => l.message.toLowerCase().includes(q) || l.level.includes(q);

export default function Logs(props: LogsProps) {
  const notify = feedback();
  const level = signal<'all' | 'warn' | 'error'>('all');
  const query = signal('');
  const needle = computed(() => query.get().trim().toLowerCase());
  const cap = signal(SHOWN);
  const follow = signal(true);
  const box = signal<HTMLDivElement>();
  const inner = signal<HTMLDivElement>();

  let emptyFocused = false;
  const preserveEmptyFocus = (el: HTMLElement) => ({
    destroy() {
      const hadFocus = emptyFocused || el.contains(document.activeElement);
      emptyFocused = false;
      const logEl = box.peek();
      if (hadFocus && logEl?.isConnected && (!document.activeElement || document.activeElement === document.body || el.contains(document.activeElement))) {
        logEl.focus({ preventScroll: true });
      }
    },
  });

  // Scoped span templates cloned per immutable token so rendering 500+ lines creates zero per-token effects.
  const wordTpl = (<span class="w" />) as HTMLSpanElement;
  const longTpl = (<span class="w long" />) as HTMLSpanElement;
  function fillMessage(el: HTMLSpanElement, message: string) {
    el.textContent = '';
    const frag = document.createDocumentFragment();
    for (const p of logPieces(message)) {
      if (p.space) frag.appendChild(document.createTextNode(p.text));
      else {
        const span = (p.long ? longTpl : wordTpl).cloneNode(false) as HTMLSpanElement;
        span.textContent = p.text;
        frag.appendChild(span);
      }
    }
    el.appendChild(frag);
  }

  const index = new LevelIndex();
  const counts = computed(
    () => {
      void props.version;
      index.sync(props.log);
      return { held: props.log.length, earlier: props.earlier ?? 0, warn: index.warn, error: index.error };
    },
    { equals: (a, b) => a.held === b.held && a.earlier === b.earlier && a.warn === b.warn && a.error === b.error },
  );
  const total = () => counts.get().held + counts.get().earlier;

  let shownKey = '';
  let shownLog: AppendLog<LogLine> | null = null;
  let shownState: { lines: LogLine[]; matched: number } = { lines: [], matched: 0 };
  const filtered = computed(() => {
    void props.version;
    const ct = counts.get();
    const lv = level.get();
    const q = needle.get();
    const n = cap.get();
    const c = index.cursor;
    const key = c ? `${c.gen}|${c.start}|${c.end}|${lv}|${n}|${q}` : `${lv}|${n}|${q}`;
    if (key !== shownKey || shownLog !== props.log) {
      shownKey = key;
      shownLog = props.log;
      if (!q) {
        const lines = lv === 'all' ? props.log.items.slice(-n) : lastLines(lv === 'warn' ? index.warnUp : index.errors, n);
        const matched = lv === 'all' ? ct.held : lv === 'warn' ? ct.warn + ct.error : ct.error;
        shownState = { lines, matched };
      } else {
        const src = lv === 'all' ? props.log.items : (lv === 'warn' ? index.warnUp : index.errors).map((k) => k.line);
        const matchedLines = src.filter((line) => matchesNeedle(line, q));
        shownState = { lines: matchedLines.length > n ? matchedLines.slice(-n) : matchedLines, matched: matchedLines.length };
      }
    }
    return shownState;
  });
  const shown = computed(() => filtered.get().lines);
  const before = computed(() => {
    const f = filtered.get();
    return { hidden: Math.max(0, f.matched - f.lines.length), older: level.get() === 'all' || needle.get() ? counts.get().earlier : 0 };
  });

  const hasMatches = computed(() => filtered.get().matched > 0);
  const hasEarlier = computed(() => counts.get().earlier > 0);
  const searchStatus = signal('');
  effect(() => {
    const q = needle.get();
    const lv = level.get();
    if (!q) return searchStatus.set('');
    void hasMatches.get();
    void hasEarlier.get();
    untrack(() => {
      const m = filtered.get().matched;
      const ct = counts.get();
      const raw = query.peek().trim();
      const scope = lv !== 'all' ? ` at ${lv} level` : '';
      const older = ct.earlier ? ` (${lineCount(ct.earlier)} earlier are in log.jsonl)` : '';
      searchStatus.set(m ? `${m === 1 ? '1 line matches' : `${lineCount(m)} match`} "${raw}"${scope}${older}.` : `No log lines match "${raw}"${scope}${older}.`);
    });
  });

  async function copyVisible() {
    const lines = shown.peek();
    if (!lines.length) return;
    try {
      await navigator.clipboard.writeText(lines.map((l) => `${clock(l.t)} ${l.level} ${l.message}`).join('\n'));
      notify.success('Logs copied', lineCount(lines.length));
    } catch (e) {
      notify.error(e, 'Could not copy the log lines');
    }
  }

  let pad = 0;
  let pinEl: HTMLDivElement | undefined;
  function pin() {
    const el = box.peek();
    if (!el) return;
    if (el !== pinEl) {
      pinEl = el;
      pad = 0;
    }
    const end = el.scrollHeight - pad - el.clientHeight;
    let next = 0;
    if (end > 0) {
      const kids = inner.peek()?.children;
      if (kids?.length) {
        let lo = kids[0]!.classList.contains('earlier') ? 1 : 0;
        if (lo < kids.length && kids[lo]!.classList.contains('line')) {
          let hi = kids.length;
          while (lo < hi) {
            const mid = (lo + hi) >> 1;
            if ((kids[mid] as HTMLElement).offsetTop - INSET >= end - 0.5) hi = mid;
            else lo = mid + 1;
          }
          const top = lo < kids.length ? (kids[lo] as HTMLElement) : undefined;
          next = top ? Math.max(0, top.offsetTop - INSET - end) : 0;
        }
      }
    }
    const targetScroll = Math.max(0, end + next);
    if (next <= pad) {
      el.scrollTop = targetScroll;
      if (next !== pad) el.style.setProperty('--tail', `${(pad = next)}px`);
    } else {
      el.style.setProperty('--tail', `${(pad = next)}px`);
      el.scrollTop = targetScroll;
    }
  }

  effect(() => {
    shown.get();
    if (follow.get()) pin();
    else {
      const el = box.peek();
      if (el && el.clientHeight > 0 && el.scrollHeight - el.scrollTop - el.clientHeight < 24) follow.set(true);
    }
  });
  effect(() => {
    const el = box.get();
    const content = inner.get();
    if (!el || !content) return;
    let frame = 0;
    const ro = new ResizeObserver(() => {
      cancelAnimationFrame(frame);
      frame = requestAnimationFrame(() => follow.peek() && pin());
    });
    ro.observe(el);
    ro.observe(content);
    return () => (cancelAnimationFrame(frame), ro.disconnect());
  });

  function onscroll() {
    const el = box.peek();
    if (el) follow.set(el.scrollHeight - el.scrollTop - el.clientHeight < 24);
  }

  const announce = signal(false);
  const said = signal('');
  let heard: LogLine | undefined;
  const lineText = (l: LogLine) => (l.level === 'info' ? l.message : `${l.level}: ${l.message}`);
  function flushSaid() {
    const logs = props.log.items;
    const at = heard ? logs.lastIndexOf(heard) : -1;
    const min = level.peek() === 'all' ? 0 : order[level.peek() as 'warn' | 'error'];
    const since = at >= 0 || !heard ? logs.slice(at + 1) : logs.filter((l) => l.t > heard!.t);
    const fresh = since.filter((l) => order[l.level] >= min);
    heard = logs.at(-1) ?? heard;
    if (!fresh.length) return;
    const last = fresh.at(-1)!;
    said.set(fresh.length === 1 ? lineText(last) : `${fresh.length} new log lines. Latest: ${lineText(last)}`);
  }
  effect(() => {
    if (!announce.get() || !props.live) return;
    untrack(() => {
      heard = props.log.items.at(-1);
      said.set('');
    });
    const t = setInterval(flushSaid, ANNOUNCE_MS);
    return () => clearInterval(t);
  });

  const levels = () => (
    <>
      {props.live ? (
        <span class="announce" use:tooltip={announce.get() ? 'Stop announcing new lines' : 'Announce new lines'}>
          <Button
            size="sm"
            variant="ghost"
            icon={announce.get() ? Volume2 : VolumeOff}
            aria-pressed={announce.get()}
            aria-label="Announce new lines"
            onclick={() => announce.set(!announce.peek())}
          />
        </span>
      ) : null}
      <Segmented
        size="sm"
        label="Log level"
        bind:value={level}
        options={[
          { value: 'all', label: 'All' },
          { value: 'warn', label: 'Warn', meta: counts.get().warn ? String(counts.get().warn) : undefined },
          { value: 'error', label: 'Error', meta: counts.get().error ? String(counts.get().error) : undefined },
        ]}
      />
    </>
  );

  return (
    <Panel title="Logs" meta={total() ? String(total()) : undefined} pad="none" id="logs" actions={total() ? levels : undefined}>
      {total() === 0 ? (
        <p class="none">No log lines yet.</p>
      ) : (
        <div class="wrap">
          <div class="toolbar">
            <Input class="search" size="sm" type="search" icon={Search} placeholder="Search logs" aria-label="Search logs" bind:value={query} />
            {needle.get() ? <span class="matches">{lineCount(filtered.get().matched)}</span> : null}
            <Button class="copy" size="sm" variant="ghost" icon={Copy} disabled={shown.get().length === 0} onclick={copyVisible}>
              Copy visible
            </Button>
          </div>
          <div class="log" ref={box} onscroll={onscroll} role="log" aria-live="off" aria-label="Training log" tabindex={0}>
            <div ref={inner}>
              {before.get().hidden || (before.get().older && (!needle.get() || shown.get().length > 0)) ? (
                <p class="earlier">
                  {before.get().hidden ? (
                    <>
                      {lineCount(before.get().hidden + (needle.get() ? 0 : before.get().older))} earlier{' '}
                      <Button size="sm" variant="ghost" onclick={() => cap.set(Infinity)}>
                        Show {before.get().older ? lineCount(before.get().hidden) : 'them'}
                      </Button>
                      {needle.get() && before.get().older ? ` (${lineCount(before.get().older)} older are in the run folder's log.jsonl).` : null}
                    </>
                  ) : needle.get() ? (
                    <>Search covers the latest {lineCount(counts.get().held)}; {lineCount(before.get().older)} earlier are in the run folder's log.jsonl.</>
                  ) : (
                    <>{lineCount(before.get().older)} earlier are in the run folder's log.jsonl.</>
                  )}
                </p>
              ) : null}
              <For
                each={shown.get()}
                key={(l) => l}
                fallback={
                  <div
                    class="empty"
                    use:preserveEmptyFocus
                    onfocusin={() => (emptyFocused = true)}
                    onfocusout={(e) => {
                      if (!e.currentTarget.contains(e.relatedTarget as Node | null)) emptyFocused = false;
                    }}
                  >
                    <p>
                      {needle.get()
                        ? `No log lines match "${query.get().trim()}"${level.get() !== 'all' ? ` at ${level.get()} level` : ''}${
                            counts.get().earlier ? ` in the latest ${lineCount(counts.get().held)} (${lineCount(counts.get().earlier)} earlier are in the run folder's log.jsonl)` : ''
                          }.`
                        : `No log lines${level.get() !== 'all' ? ` at ${level.get()} level` : ''} yet.`}
                    </p>
                    {needle.get() || level.get() !== 'all' ? (
                      <Button
                        size="sm"
                        onclick={() => {
                          batch(() => {
                            query.set('');
                            level.set('all');
                          });
                          box.peek()?.focus({ preventScroll: true });
                        }}
                      >
                        Clear filters
                      </Button>
                    ) : null}
                  </div>
                }
              >
                {(l) => {
                  const item = untrack(l);
                  return (
                    <p class={`line ${item.level}`}>
                      <span class="t">{clock(item.t)}</span>
                      <span class="lv">{item.level}</span>
                      <span class="m" ref={(el) => fillMessage(el, item.message)}></span>
                    </p>
                  );
                }}
              </For>
            </div>
          </div>
          <p class="sr-only" role="status">{announce.get() && props.live ? said.get() : ''}</p>
          <p class="sr-only" aria-live="polite" aria-atomic="true">{searchStatus.get()}</p>
          {!follow.get() ? (
            <div class="jump">
              <Button size="sm" icon={ArrowDownToLine} onclick={() => (follow.set(true), pin(), box.peek()?.focus({ preventScroll: true }))}>
                Follow
              </Button>
            </div>
          ) : null}
        </div>
      )}
    </Panel>
  );
}

css`
  .earlier {
    display: flex;
    align-items: center;
    gap: var(--space-2);
    margin: 0;
    padding: 0 var(--space-4) var(--space-2);
    color: var(--text-tertiary);
    font-size: var(--type-sm-size);
    scroll-snap-align: start;
  }
  .announce { display: inline-flex; }
  .wrap { position: relative; flex: 1 1 auto; display: flex; flex-direction: column; min-height: 0; }
  .toolbar { display: flex; align-items: center; flex-wrap: wrap; gap: var(--space-2); padding: var(--space-2) var(--space-3); background: var(--bg-panel); }
  .toolbar :global(.search) { flex: 1 1 160px; max-width: 320px; }
  .matches { font-size: var(--type-sm-size); color: var(--text-tertiary); font-variant-numeric: tabular-nums; }
  .toolbar :global(.copy) { margin-left: auto; }
  .log {
    position: relative;
    flex: 1 1 auto;
    height: var(--log-h, 300px);
    overflow: auto;
    padding: var(--space-2) 0 calc(var(--space-2) + var(--tail, 0px));
    scroll-snap-type: y proximity;
    scroll-padding-top: var(--space-2);
    background: var(--bg-inset);
    border-top: 1px solid var(--line-subtle);
    border-radius: 0 0 var(--radius-lg) var(--radius-lg);
    font-family: var(--font-mono);
    font-size: var(--type-sm-size);
    line-height: 18px;
  }
  .log::before {
    content: '';
    position: sticky;
    top: calc(-1 * var(--space-2));
    z-index: 1;
    display: block;
    height: var(--space-2);
    margin: calc(-1 * var(--space-2)) 0 0;
    background: var(--bg-inset);
  }
  .log:focus-visible { outline-offset: -2px; }
  .line { display: flex; align-items: baseline; gap: var(--space-3); padding: 0 var(--space-4); scroll-snap-align: start; }
  .m { white-space: pre-wrap; color: var(--text-secondary); min-width: 0; }
  .w { white-space: nowrap; }
  .w.long { white-space: pre-wrap; overflow-wrap: anywhere; }
  .line:hover { background: var(--bg-hover); }
  .t { color: var(--text-tertiary); flex-shrink: 0; }
  .lv { width: 40px; flex-shrink: 0; color: var(--text-tertiary); }
  .debug .m { color: var(--text-tertiary); }
  .warn .lv, .warn .m { color: var(--warning-text); }
  .error .lv, .error .m { color: var(--danger-text); }
  .none { padding: 0 var(--space-4) var(--space-4); color: var(--text-tertiary); }
  .empty { display: flex; flex-direction: column; align-items: flex-start; gap: var(--space-2); padding: var(--space-4); color: var(--text-tertiary); font-family: var(--font-sans); }
  .jump { position: absolute; right: var(--space-4); bottom: var(--space-3); }
  @media (max-width: 767px) {
    .line { display: grid; grid-template-columns: auto minmax(0, 1fr); align-items: start; gap: 2px var(--space-2); padding: 6px var(--space-3); }
    .line + .line { border-top: 1px solid var(--line-subtle); }
    .t, .lv { font-family: var(--font-sans); font-size: var(--type-sm-size); line-height: 16px; font-variant-numeric: tabular-nums; }
    .lv { width: auto; }
    .lv::before { content: '·'; margin-right: var(--space-2); color: var(--text-tertiary); }
    .m { grid-column: 1 / -1; }
  }
`;
