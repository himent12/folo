// Live training run view (`LiveRun`) and shared reactive live-stream primitives used by `LiveBench` and `LiveLabelJob`.
import { batch, computed, effect, ReactiveSet, signal, untrack } from 'fw';
import { AppendLog } from './appendLog';
import { ApiError, defaultBackoff } from './client';
import { hub } from './index';
import { heldResults, isActiveRunStatus, type HeldResults, workerSilent } from './progress';
import type { Epoch, LogLine, Run, RunCloud, RunLogs, RunMetrics, RunStatus, Step } from './types';

export const MAX_LOGS = 2000;
export const LOG_TRIM_BATCH = 200;
/** Stream disconnect grace window (ms) before marking a live view as "Last known". */
export const STREAM_GRACE_MS = 5000;

/** Union of two lists sorted by `key`, preferring `b` on equal keys. */
export function mergeBy<T>(a: T[], b: T[], key: (x: T) => number): T[] {
  if (!b.length) return a;
  if (!a.length) return b;
  const out: T[] = [];
  for (let i = 0, j = 0; i < a.length || j < b.length; ) {
    const [x, y] = [a[i], b[j]];
    if (y === undefined || (x !== undefined && key(x) < key(y))) out.push(a[i++]!);
    else if (x === undefined || key(y) < key(x)) out.push(b[j++]!);
    else { out.push(y); i++; j++; }
  }
  return out;
}

function withLength(run: Run, spe?: number, ep?: number): Run {
  const nextSpe = spe && spe > 0 && spe !== run.steps_per_epoch ? spe : null;
  const nextEp = ep && ep > 0 && ep !== run.epochs ? ep : null;
  return nextSpe === null && nextEp === null ? run : { ...run, ...(nextSpe !== null ? { steps_per_epoch: nextSpe } : {}), ...(nextEp !== null ? { epochs: nextEp } : {}) };
}

/** Preserves a learned non-zero `steps_per_epoch` over an older snapshot of the same run that still says 0. */
export function keepStepsPerEpoch(next: Run, cur: Run | null | undefined): Run {
  return !(next.steps_per_epoch > 0) && cur?.id === next.id && cur.steps_per_epoch > 0 ? { ...next, steps_per_epoch: cur.steps_per_epoch } : next;
}

/** How many items of a list sorted by `key` come before `limit`, counted from the end, where a replay lands. */
function countBefore<T>(list: readonly T[], key: (x: T) => number, limit: number): number {
  let n = list.length;
  while (n > 0 && key(list[n - 1]!) >= limit) n--;
  return n;
}
/** Those items: the list itself when that is all of them, else a new list, which tells an `AppendLog` that history changed. */
function before<T>(list: T[], key: (x: T) => number, limit: number): T[] {
  const n = countBefore(list, key, limit);
  return n === list.length ? list : list.slice(0, n);
}
const stepOf = (s: Step) => s.step, epochOf = (e: Epoch) => e.epoch;

/** Applies replayed steps, then replayed epochs, over a history: each one replaces everything held from its own position on. */
export function applyReplay(steps: Step[], epochs: Epoch[], replay: { steps: readonly Step[]; epochs: readonly Epoch[] }): [Step[], Epoch[]] {
  [steps, epochs] = [[...steps], [...epochs]];
  for (const s of replay.steps) { steps.length = countBefore(steps, stepOf, s.step); steps.push(s); epochs.length = countBefore(epochs, epochOf, s.epoch); }
  for (const e of replay.epochs) { epochs.length = countBefore(epochs, epochOf, e.epoch); epochs.push(e); }
  return [steps, epochs];
}

/** Merges two log lists oldest-first, deduplicating by timestamp+message, capped to the latest `MAX_LOGS`. */
export function mergeLogs(a: LogLine[], b: LogLine[]): LogLine[] {
  const seen = new Set(a.map((l) => `${l.t}|${l.message}`));
  return [...a, ...b.filter((l) => !seen.has(`${l.t}|${l.message}`))].sort((x, y) => x.t.localeCompare(y.t)).slice(-MAX_LOGS);
}

/** Applies keyed upserts/removals (`null`) in one pass: updates stay in place, new items append in order. */
export function applyById<T extends { id: string }>(items: readonly T[], changes: Iterable<readonly [string, T | null]>): T[] {
  const left = new Map(changes);
  if (!left.size) return [...items];
  const out: T[] = [];
  for (const x of items) {
    if (!left.has(x.id)) out.push(x);
    else { const v = left.get(x.id); left.delete(x.id); if (v) out.push(v); }
  }
  for (const v of left.values()) if (v) out.push(v);
  return out;
}

const isGoneError = (e: unknown, include501 = true) =>
  e instanceof ApiError && (e.status === 404 || (include501 && e.status === 501 && e.code === 'not_implemented'));

export function createFrameBatcher(onFlush: () => void) {
  let raf = 0;
  const cancel = () => { if (raf) cancelAnimationFrame(raf); raf = 0; };
  const flush = () => { cancel(); onFlush(); };
  const bump = () => {
    if (typeof requestAnimationFrame === 'undefined') return onFlush();
    if (!raf) raf = requestAnimationFrame(() => { raf = 0; onFlush(); });
  };
  return { bump, flush, cancel };
}

/** Shared reactive connection/error/loading/lost/retry state and SSE session lifecycle for live views. */
export class LiveBase {
  protected errorSig = signal<unknown>(undefined);
  protected loadingSig = signal(true);
  protected connectionSig = signal<'idle' | 'open' | 'reconnecting'>('idle');
  protected lostSig = signal<number | null>(null);
  protected retrySig = signal(0);
  protected viewSeq = 0;
  protected entitySeq = 0;

  get error() { return this.errorSig.get(); }
  set error(v: unknown) { this.errorSig.set(v); }
  get loading() { return this.loadingSig.get(); }
  set loading(v: boolean) { this.loadingSig.set(v); if (!v) this.onSettled(); }
  get connection() { return this.connectionSig.get(); }
  set connection(v: 'idle' | 'open' | 'reconnecting') { this.connectionSig.set(v); }
  get lost() { return this.lostSig.get(); }
  set lost(v: number | null) { this.lostSig.set(v); if (v === null) this.onSettled(); }

  protected onSettled(): void {}
  protected handleConnecting(hasData: boolean): boolean {
    if (hub.mode !== 'connecting') return false;
    const err = hub.connectError;
    untrack(() => { if (!hasData) { this.error = err ?? undefined; this.loading = err === null; } });
    return true;
  }
  protected resetCommon(loading: boolean, error?: unknown): void { this.error = error; this.loading = loading; this.lost = null; this.connection = 'idle'; }
  /** Reloads from scratch (or reconnects hub if connecting with error). */
  retry(): void {
    if (hub.mode === 'connecting') { if (hub.connectError !== null) void hub.connect(); return; }
    this.retrySig.set((n) => n + 1);
  }
  protected async actItem<T extends { id: string }>(call: () => Promise<T>, getCur: () => T | undefined, setCur: (v: T) => void): Promise<T> {
    const [epoch, view, seq] = [hub.epoch, this.viewSeq, this.entitySeq];
    const item = await call();
    if (hub.epoch === epoch && hub.mode !== 'connecting' && this.viewSeq === view && this.entitySeq === seq && getCur()?.id === item.id) setCur(item);
    return item;
  }
  protected watchEntity(id: () => string | null, opts: { feature: string; hasData: () => boolean; reset: () => void; mount: (entityId: string) => () => void }): void {
    const lacks = computed(() => hub.lacks(opts.feature));
    effect(() => {
      const entityId = id();
      if (!entityId) return opts.reset();
      if (this.handleConnecting(opts.hasData())) return;
      if (lacks.get()) return opts.reset();
      void hub.epoch; void this.retrySig.get();
      return opts.mount(entityId);
    });
  }
  protected beginSession(opts: { isGone?: (e: unknown) => boolean; onGone: (e: unknown) => void; ping?: (signal: AbortSignal) => Promise<unknown>; onStop?: () => void; refreshOnOpen?: boolean }) {
    let [closed, checking, heard] = [false, false, Date.now()];
    let graceTimer: ReturnType<typeof setTimeout> | undefined, syncTimer: ReturnType<typeof setTimeout> | undefined, unsub = (): void => {};
    const view = new AbortController();
    const clearGrace = () => { clearTimeout(graceTimer); graceTimer = undefined; };
    const clearSync = () => { clearTimeout(syncTimer); syncTimer = undefined; };
    const scheduleSync = (ms: number, fn: () => void) => { clearSync(); syncTimer = setTimeout(() => { syncTimer = undefined; if (!closed) fn(); }, ms); };
    const stop = () => { closed = true; view.abort(); clearGrace(); clearSync(); opts.onStop?.(); unsub(); };
    const gone = (e: unknown): boolean => {
      if (closed || !(opts.isGone ? opts.isGone(e) : isGoneError(e))) return false;
      stop(); opts.onGone(e); return true;
    };
    return {
      signal: view.signal, get closed() { return closed; }, setUnsub: (fn: () => void) => { unsub = fn; }, stop, gone,
      check: () => { if (!checking && !closed && opts.ping) { checking = true; opts.ping(view.signal).then(() => { checking = false; }, (e) => { checking = false; gone(e); }); } },
      touch: (clearLost = true) => { heard = Date.now(); if (clearLost) this.lost = null; },
      noteLoaded: () => { heard = Date.now(); if (this.lost !== null) this.lost = this.connection === 'reconnecting' ? heard : null; },
      clearSync, scheduleSync,
      retryBackoff: (attempt: number, fn: () => void) => scheduleSync(defaultBackoff.delay(attempt), fn),
      syncWith: (load: () => Promise<unknown>, onErr?: (e: unknown) => void) => {
        const run = (attempt = 0) => { if (!closed) { clearSync(); load().catch((e) => { if (!closed && !gone(e)) { onErr?.(e); scheduleSync(defaultBackoff.delay(attempt), () => run(attempt + 1)); } }); } };
        return run;
      },
      onConnection: (s: 'open' | 'reconnecting', onOpenIdle?: () => void, onReconnect?: () => void) => {
        if (closed) return;
        if (s === 'open' && this.connectionSig.peek() === 'idle') onOpenIdle?.();
        this.connection = s;
        if (s === 'reconnecting') onReconnect?.();
        if (s === 'open') { clearGrace(); if (opts.refreshOnOpen && this.lostSig.peek() === null) heard = Date.now(); }
        else if (this.lostSig.peek() === null && graceTimer === undefined) {
          const since = heard;
          graceTimer = setTimeout(() => { graceTimer = undefined; if (!closed && this.connection === 'reconnecting') this.lost = since; }, STREAM_GRACE_MS);
        }
      },
    };
  }
}

const streams = new ReactiveSet<LiveRun>();
function findStream(id: string | undefined): LiveRun | undefined {
  if (!id) return undefined;
  for (const s of streams) if (s.runId === id && s.lost === null && !s.loading) return s;
  return undefined;
}
/** Returns the live `Run` from a mounted, up-to-date `LiveRun` stream for `id`, or undefined. */
export const streamedRun = (id: string | undefined): Run | undefined => findStream(id)?.run;
/** Returns only the status of a live mounted stream for `id`, without tracking 10 Hz step progress updates. */
export const streamedStatus = (id: string | undefined): RunStatus | undefined => findStream(id)?.status;
/** Track worker availability for status indicators independently of 10 Hz progress events. */
export const streamedWorkerSilent = (id: string): boolean | undefined => findStream(id)?.workerSilent;

/** Steps and epochs that may be newer than a loaded history. */
type Tail = { readonly steps: readonly Step[]; readonly epochs: readonly Epoch[] };
type SnapHandle = { run: Run; claim: () => boolean };
type EndCb = (run: Run | null, terminal: { status: RunStatus; error: string | null }) => void;

/** Reactive live view of a training run backed by SSE + snapshot/metrics/logs reconciliation. */
export class LiveRun extends LiveBase {
  #run = signal<Run | undefined>(undefined);
  #runId = signal<string | undefined>(undefined);
  #status = signal<RunStatus | undefined>(undefined);
  #server = signal<Run | undefined>(undefined);
  #silent = signal(false);
  #short = signal(0);
  #waiting = signal<number | null>(null);
  #version = signal(0);

  get run(): Run | undefined { return this.#run.get(); }
  set run(v: Run | undefined) { this.#run.set(v); this.#runId.set(v?.id); this.#status.set(v?.status); this.#silent.set(!!v && workerSilent(v)); this.#notifyEnded(); }
  get workerSilent() { return this.#silent.get(); }
  get runId() { return this.#runId.get(); }
  get status() { return this.#status.get(); }
  get server() { return this.#server.get(); }
  get shortAnswers() { return this.#short.get(); }
  get results(): HeldResults | undefined { void this.#version.get(); const s = this.#server.get() ?? this.run; return s && heldResults(s, this.epochs.at(-1)?.epoch ?? 0, this.#short.get()); }
  get waiting() { return this.#waiting.get(); }
  get version() { return this.#version.get(); }

  readonly stepsLog = new AppendLog<Step>();
  readonly epochsLog = new AppendLog<Epoch>();
  readonly logsLog = new AppendLog<LogLine>();
  get steps() { return this.stepsLog.items; }
  get epochs() { return this.epochsLog.items; }
  get logs() { return this.logsLog.items; }

  logsEarlier = 0;
  #streamedLogs = 0;
  #streamedTail: LogLine[] = [];
  #pendingStep: { step: number; epoch: number; eta_s: number | null; steps_per_epoch?: number; epochs?: number } | null = null;
  #statusSeq = 0; #lastStatus: Pick<Run, 'status' | 'error'> | null = null;
  #queueSeq = 0; #lastQueue: number | null = null;
  #cloudSeq = 0; #lastCloud: RunCloud | null = null;
  #gen = 0; #attempt = 0;
  #replay: { until: number; steps: Step[]; epochs: Epoch[] } | null = null;
  /** The last step and epoch streamed on this connection. One at or below it is a repeat: the run went back to its checkpoint. */
  #seen = { step: 0, epoch: 0 };
  /** The last cloud phase streamed on this connection. A loaded run may name a phase before its event comes. */
  #phase: RunCloud['phase'] | null = null;
  /** Open while asking whether the run went back unseen: the step held when asking, and what was streamed since. */
  #check: { held: number; again: boolean; steps: Step[]; epochs: Epoch[] } | null = null;
  #onEnded: EndCb | undefined;
  #currentId: string | null = null;
  #endedId: string | null = null;
  #frame = createFrameBatcher(() => this.#flush());

  protected override onSettled(): void { this.#notifyEnded(); }

  #notifyEnded(terminal?: { status: RunStatus; error: string | null }) {
    if (!this.#onEnded) return;
    const r = this.#run.peek(), id = r?.id ?? this.#currentId;
    if (!id) return;
    if (terminal ? isActiveRunStatus(terminal.status) : !!(r && isActiveRunStatus(r.status))) { if (this.#endedId === id) this.#endedId = null; return; }
    if ((!terminal && (!r || this.loadingSig.peek() || this.lostSig.peek() !== null)) || this.#endedId === id) return;
    this.#endedId = id;
    const endedRun = terminal ? (r ? { ...r, status: terminal.status, error: terminal.error, queue_position: null } : null) : r!;
    untrack(() => this.#onEnded?.(endedRun, terminal ?? { status: r!.status, error: r!.error }));
  }

  #resetState(loading: boolean, error: unknown, immediate: boolean, clearEvents: boolean) {
    this.#endedId = null;
    if (clearEvents) { this.#lastStatus = null; this.#lastQueue = null; this.#lastCloud = null; this.#replay = null; this.#check = null; this.#seen = { step: 0, epoch: 0 }; }
    this.#frame.cancel(); this.#pendingStep = null;
    untrack(() => {
      // Clear `this.run` first so resetting `lost`/`loading` cannot re-trigger `onEnded` for a previous run.
      this.run = undefined; this.#waiting.set(null); this.#server.set(undefined); this.#short.set(0);
      this.resetCommon(loading, error);
      this.stepsLog.replace([]); this.epochsLog.replace([]); this.logsLog.replace([]);
      this.logsEarlier = 0; this.#streamedTail = [];
      if (immediate) this.#frame.flush(); else this.#frame.bump();
    });
  }

  constructor(id: () => string | null, opts?: { logs?: boolean; onEnded?: EndCb }) {
    super();
    const withLogs = opts?.logs ?? true;
    this.#onEnded = opts?.onEnded;
    effect(() => (untrack(() => streams.add(this)), () => void streams.delete(this)));
    effect(() => {
      const runId = id();
      if (!runId) { this.viewSeq++; this.#currentId = null; this.#resetState(false, undefined, true, true); return; }
      if (this.handleConnecting(this.#run.peek() !== undefined)) return;
      void hub.epoch; void this.retrySig.get();
      this.viewSeq++; this.#currentId = runId;
      const api = hub.api;
      this.#resetState(true, undefined, false, true);

      let [snapIssued, snapApplied, loadIssued, loadApplied, logsApplied] = [0, 0, 0, 0, 0];
      let sawActive = false, postOpenSnap: Promise<SnapHandle> | null = null, replayTimer: ReturnType<typeof setTimeout> | undefined;

      const sess = this.beginSession({
        isGone: (e) => isGoneError(e, false) && !(e as { metricsOnly?: boolean }).metricsOnly,
        onGone: (e) => this.#resetState(false, e, true, false),
        ping: (s) => api.run(runId, s),
        onStop: () => { this.viewSeq++; clearTimeout(replayTimer); },
        refreshOnOpen: true,
      });

      const snapshot = (): Promise<SnapHandle> => {
        const my = ++snapIssued;
        return api.run(runId, sess.signal).then((run) => ({ run, claim: () => (my < snapApplied ? false : ((snapApplied = my), this.#server.set(run), true)) }));
      };

      const askRunOnce = () => {
        let asked = false;
        return (apply: (r: Run) => boolean) => { if (!asked) { asked = true; api.run(runId, sess.signal).then((r) => { if (sess.closed || !this.run || !apply(r)) asked = false; }, () => { asked = false; }); } };
      };
      const [askResolved, askSpe] = [askRunOnce(), askRunOnce()];
      const settledCompleted = () => !sawActive && !this.#replay && this.#run.peek()?.status === 'completed' && !untrack(() => this.#pending()) && loadApplied > 0;

      const load = async (loadOpts?: { onSnap?: (snap: SnapHandle) => void; trackPostOpen?: boolean }): Promise<boolean> => {
        const [seq, queueSeq, cloudSeq, gen, my, asked, check] = [this.#statusSeq, this.#queueSeq, this.#cloudSeq, this.#gen, ++loadIssued, this.#streamedLogs, this.#check];
        if (withLogs) {
          api.runLogs(runId, MAX_LOGS, sess.signal).then((l: RunLogs) => {
            if (sess.closed || my < logsApplied || gen !== this.#gen) return;
            logsApplied = my;
            const tail = this.#streamedTail, since = Math.min(tail.length, this.#streamedLogs - asked), seen = new Set(l.lines.map((x) => `${x.t}|${x.message}`));
            const newer = tail.slice(tail.length - since).filter((x) => !seen.has(`${x.t}|${x.message}`)).length, before = this.logs.length;
            this.logsLog.replace(mergeLogs(l.lines, this.logs));
            if (l.total !== undefined) this.logsEarlier = Math.max(0, l.total + newer - this.logs.length);
            else if (before > this.logs.length) this.logsEarlier += before - this.logs.length;
            this.#frame.bump();
          }, () => {});
        }
        let snap: SnapHandle, metrics: RunMetrics;
        const snapP = snapshot();
        if (loadOpts?.onSnap) snapP.then(loadOpts.onSnap, () => {});
        if (loadOpts?.trackPostOpen) postOpenSnap = snapP;
        try { [snap, metrics] = await Promise.all([snapP, api.runMetrics(runId, sess.signal)]); }
        catch (e) {
          if (my !== loadIssued) return false;
          if (e instanceof ApiError && e.status === 404 && e.code !== 'run_not_found') {
            const snapErr = await snapP.then(() => null, (se) => se);
            if (my !== loadIssued) return false;
            if (snapErr instanceof ApiError && snapErr.status === 404) throw snapErr;
            throw Object.assign(new ApiError(e.status, e.code, e.message, e.hint, e.request), { metricsOnly: true });
          }
          throw e;
        } finally { if (postOpenSnap === snapP) postOpenSnap = null; }
        if (sess.closed || my < loadApplied) return false;
        if (gen !== this.#gen) return (sync(), false);
        loadApplied = my;
        const answered = metrics.epochs.at(-1)?.epoch ?? 0, ended = !isActiveRunStatus(snap.run.status);
        if (!ended) sawActive = true;
        this.#short.set((n) => (ended && heldResults(snap.run, answered, 0).pending ? n + 1 : 0));
        const final = ended && !heldResults(snap.run, answered, this.#short.get()).pending;
        const { steps, epochs } = metrics, end = steps.at(-1)?.step ?? 0;
        let askAgain = false, tail: Tail | undefined;
        if (check && check === this.#check) {
          // Only both together mean a rollback: `Run.step` alone can be old after a server restart, the history alone behind the stream.
          const lower = ended ? 0 : Number(snap.run.step < check.held) + Number(end < check.held);
          // Back at the checkpoint, or past all that was held: either way only what was streamed since can be newer than this answer.
          if (!ended && lower !== 1) { this.#replay = null; tail = check; }
          askAgain = lower === 1 && !check.again;
          if (askAgain) check.again = true; else this.#check = null;
        }
        this.#absorb(snap.claim() ? snap.run : (this.run ?? snap.run), steps, epochs, seq, queueSeq, cloudSeq, final, tail);
        clearTimeout(replayTimer);
        if (this.#replay && this.run && isActiveRunStatus(this.run.status)) { replayTimer = setTimeout(() => sync(), 3000); }
        this.loading = false; this.error = undefined; sess.noteLoaded(); this.#frame.flush();
        if (askAgain) return (sync(), false);
        return this.#pending();
      };

      const sync = (attempt = 0, syncOpts?: { onSnap?: (snap: SnapHandle) => void; trackPostOpen?: boolean }) => {
        sess.clearSync();
        const later = (owed = false) => sess.retryBackoff(attempt, () => { if (!owed || this.#pending()) sync(attempt + 1); });
        load(syncOpts).then(
          (owed) => { if (owed && !sess.closed) later(true); },
          (e) => { if (sess.closed || sess.gone(e)) return; if (this.loading || this.#pending()) { this.error = e; this.loading = false; } later(); },
        );
      };

      const checkRollback = (syncOpts?: { trackPostOpen?: boolean }) => {
        this.#seen = { step: 0, epoch: 0 };
        this.#check = { held: this.steps.at(-1)?.step ?? 0, again: false, steps: [], epochs: [] };
        sync(0, syncOpts);
      };

      sess.setUnsub(api.runEvents(runId, {
        connection: (s) => {
          this.#phase = null;
          // The first load started before the stream, so the run can have gone back in between.
          sess.onConnection(s, () => { if (!settledCompleted()) checkRollback({ trackPostOpen: true }); }, () => sess.check());
        },
        status: ({ status, error, steps_per_epoch, epochs }) => {
          if (sess.closed) return;
          const prev = this.#run.peek(), was = (prev ?? this.#lastStatus)?.status, wasSettled = settledCompleted();
          sess.touch(); this.#statusSeq++; this.#lastStatus = { status, error };
          if (isActiveRunStatus(status)) { sawActive = true; postOpenSnap = null; }
          if (was && !isActiveRunStatus(was) && isActiveRunStatus(status)) { this.#rewind(); sync(); }
          if (this.run) {
            const next = withLength({ ...this.#takePendingStep(this.run), status, error }, steps_per_epoch, epochs);
            this.run = status !== 'queued' && next.queue_position != null ? { ...next, queue_position: null } : next;
          } else this.#notifyEnded({ status, error });
          if (status === 'running' && this.run && this.run.resolved == null)
            askResolved((r) => !!(r.resolved && (this.run = { ...this.#takePendingStep(this.run!), resolved: r.resolved })));
          if (!isActiveRunStatus(status)) {
            const stale = (seq: number, gen: number) => sess.closed || seq !== this.#statusSeq || gen !== this.#gen;
            const applySnap = (seq: number, gen: number, cloudSeq: number) => (snap: SnapHandle) => {
              if (stale(seq, gen) || !snap.claim()) return;
              this.#pendingStep = null; this.run = this.#clouded(keepStepsPerEpoch(snap.run, this.run), cloudSeq);
            };
            const terminalSync = () => { this.#replay = null; this.#gen++; this.#frame.flush(); sync(0, { onSnap: applySnap(this.#statusSeq, this.#gen, this.#cloudSeq) }); };
            if (wasSettled && status === 'completed' && prev?.error === error) { postOpenSnap = null; return; }
            if (status === 'completed' && !sawActive && !this.#replay && postOpenSnap) {
              const inFlight = postOpenSnap, [seq, gen, cloudSeq] = [this.#statusSeq, this.#gen, this.#cloudSeq];
              postOpenSnap = null;
              inFlight.then(
                (snap) => { if (!stale(seq, gen)) { if (snap.run.status === 'completed' && snap.run.error === error) applySnap(seq, gen, cloudSeq)(snap); else terminalSync(); } },
                () => { if (!stale(seq, gen)) terminalSync(); },
              );
              return;
            }
            terminalSync();
          }
        },
        step: (s) => {
          if (sess.closed) return;
          sawActive = true; postOpenSnap = null; sess.touch();
          if (s.step <= this.#seen.step) { this.#repeat(s.step); sync(); }
          this.#seen.step = s.step; this.#check?.steps.push(s);
          const last = this.steps.at(-1);
          if (this.#replay) {
            this.#replay.steps.push(s);
            this.stepsLog.replace(before(this.steps, stepOf, s.step)); this.steps.push(s);
            this.epochsLog.replace(before(this.epochs, epochOf, s.epoch));
            if (s.step > this.#replay.until) { this.#replay = null; this.#gen++; sync(); }
          } else { if (last && s.step <= last.step) return; this.steps.push(s); }
          const prev = this.#pendingStep;
          this.#pendingStep = { step: s.step, epoch: s.epoch, eta_s: s.eta_s, steps_per_epoch: s.steps_per_epoch && s.steps_per_epoch > 0 ? s.steps_per_epoch : prev?.steps_per_epoch, epochs: s.epochs && s.epochs > 0 ? s.epochs : prev?.epochs };
          if (this.run && (this.#pendingStep.steps_per_epoch ?? this.run.steps_per_epoch) === 0 && s.steps_per_epoch === undefined)
            askSpe((r) => (r.steps_per_epoch <= 0 ? false : (this.run = { ...this.#takePendingStep(this.run!), steps_per_epoch: r.steps_per_epoch }, this.#frame.bump(), true)));
          this.#frame.bump();
        },
        epoch: (e) => {
          if (sess.closed) return;
          sawActive = true; postOpenSnap = null; sess.touch(false);
          if (e.epoch <= this.#seen.epoch) { this.#repeat(); sync(); }
          this.#seen.epoch = e.epoch; this.#check?.epochs.push(e);
          const last = this.epochs.at(-1);
          if (this.#replay) { this.#replay.epochs.push(e); this.epochsLog.replace(before(this.epochs, epochOf, e.epoch)); this.epochs.push(e); }
          else { if (last && e.epoch <= last.epoch) return; this.epochs.push(e); }
          const best = this.run?.best;
          if (this.run && (!best || e.val.map50_95 > best.map50_95)) this.run = { ...this.#takePendingStep(this.run), best: { epoch: e.epoch, map50_95: e.val.map50_95 } };
          this.#frame.bump();
        },
        queue: ({ position, waiting }) => {
          if (sess.closed) return;
          sess.touch(false); this.#queueSeq++; this.#lastQueue = position; this.#waiting.set(waiting);
          if (this.run?.status === 'queued') this.run = { ...this.#takePendingStep(this.run), queue_position: position };
        },
        cloud: (c) => {
          if (sess.closed) return;
          const phase = this.#phase;
          sess.touch(false); this.#cloudSeq++; this.#lastCloud = c; this.#phase = c.phase;
          if (this.run) this.run = { ...this.#takePendingStep(this.run), cloud: c };
          // A lost worker: the server has already gone back to the checkpoint. The same phase comes again with every cost update.
          if (c.phase === 'provisioning' && phase !== 'provisioning') checkRollback();
        },
        log: (l) => {
          if (sess.closed) return;
          sess.touch(false);
          if (!withLogs) return;
          this.#streamedLogs++; this.#streamedTail.push(l);
          if (this.#streamedTail.length >= MAX_LOGS + LOG_TRIM_BATCH) this.#streamedTail.splice(0, this.#streamedTail.length - MAX_LOGS);
          this.logs.push(l); this.logsEarlier += this.logsLog.trimTo(MAX_LOGS, LOG_TRIM_BATCH); this.#frame.bump();
        },
        reconnect: () => { if (!sess.closed) checkRollback({ trackPostOpen: !sawActive && !this.#replay }); },
      }));

      load().then(
        (owed) => { if (owed && !sess.closed) sess.scheduleSync(1000, () => { if (this.#pending()) sync(1); }); },
        (e) => { if (!sess.closed && !sess.gone(e)) { this.error = e; this.loading = false; } },
      );
      return () => { sess.stop(); this.#endedId = null; this.#frame.cancel(); this.#pendingStep = null; };
    });
  }

  /** Resumes the run via `call`, rewinding once and letting any newer SSE status win. */
  async resume(call: () => Promise<Run>): Promise<Run> {
    const [view, seq, queueSeq, cloudSeq] = [this.viewSeq, this.#statusSeq, this.#queueSeq, this.#cloudSeq];
    const r = await call();
    if (this.viewSeq !== view) return r;
    this.#server.set(r);
    if (this.#statusSeq === seq && this.run && !isActiveRunStatus(this.run.status)) this.#rewind();
    const cur = this.run ? this.#takePendingStep(this.run) : undefined;
    const status = this.#statusSeq === seq ? { status: r.status, error: r.error } : (this.#lastStatus ?? { status: r.status, error: r.error });
    this.run = this.#clouded(this.#placed({ ...r, ...(cur ? { step: cur.step, epoch: cur.epoch, best: cur.best } : {}), ...status }, queueSeq), cloudSeq);
    return r;
  }

  /** Stops the run via `call`, applying its answer only if no newer status/snapshot/resume arrived meanwhile. */
  async stop(call: () => Promise<Run | null>): Promise<Run | null> {
    const [view, seq, attempt, before] = [this.viewSeq, this.#statusSeq, this.#attempt, this.run?.status];
    const r = await call();
    if (this.viewSeq !== view || !r) return r;
    const cur = this.run ? this.#takePendingStep(this.run) : undefined;
    if (cur && (seq !== this.#statusSeq || attempt !== this.#attempt || cur.status !== before)) { if (cur !== this.run) this.run = cur; return cur; }
    this.run = keepStepsPerEpoch(r, cur);
    return this.run ?? r;
  }

  #rewind() {
    this.#gen++; this.#attempt++; this.#pendingStep = null; this.#check = null; this.#seen = { step: 0, epoch: 0 };
    this.#replay = { until: this.steps[this.steps.length - 1]?.step ?? 0, steps: [], epochs: [] };
    const done = this.epochs[this.epochs.length - 1]?.epoch ?? 0;
    this.stepsLog.replace(this.steps.filter((s) => s.epoch <= done));
    if (this.run) this.run = { ...this.run, step: this.steps[this.steps.length - 1]?.step ?? 0, epoch: done };
    this.#frame.bump();
  }

  /** The stream repeats: rewinds, or, while still catching up from the last rewind, drops what the lost attempt streamed since. */
  #repeat(step = Infinity) {
    if (!this.#replay) return this.#rewind();
    const lost = new Set(this.#replay.steps);
    this.#gen++; this.#check = null; this.#seen = { step: 0, epoch: 0 };
    this.#replay.steps = []; this.#replay.epochs = [];
    this.stepsLog.replace(before(this.steps.filter((s) => !lost.has(s)), stepOf, step));
  }

  #pending = (): boolean => !!this.run && !isActiveRunStatus(this.run.status) && !!untrack(() => this.results?.pending);

  #absorb(run: Run, steps: Step[], epochs: Epoch[], statusSeqAtStart: number, queueSeqAtStart: number, cloudSeqAtStart: number, final: boolean, tail?: Tail) {
    // The server goes back before it tells anyone, so an answer asked for since shows the new attempt: the stream only adds to its end.
    if (!tail && this.#replay) { const [s, e] = applyReplay([], [], this.#replay); tail = { steps: s, epochs: e }; }
    const newer = tail ?? this;
    const live = !final, [hs, he] = [steps[steps.length - 1]?.step ?? 0, epochs[epochs.length - 1]?.epoch ?? 0];
    this.stepsLog.replace([...steps, ...(live ? newer.steps.filter((s) => s.step > hs) : [])]);
    this.epochsLog.replace([...epochs, ...(live ? newer.epochs.filter((e) => e.epoch > he) : [])]);
    let next = run;
    const last = this.steps[this.steps.length - 1];
    if (last && last.step > next.step && (next.status === 'running' || next.status === 'stopping')) next = { ...next, step: last.step, epoch: last.epoch, eta_s: last.eta_s };
    if (live && this.#pendingStep) next = withLength(next, this.#pendingStep.steps_per_epoch, this.#pendingStep.epochs);
    this.#pendingStep = null;
    next = keepStepsPerEpoch(next, this.run);
    if (this.#replay && live) next = { ...next, step: last?.step ?? 0, epoch: last?.epoch ?? this.epochs[this.epochs.length - 1]?.epoch ?? 0 };
    if (this.#replay && hs >= this.#replay.until) this.#replay = null;
    for (const e of this.epochs) if (!next.best || e.val.map50_95 > next.best.map50_95) next = { ...next, best: { epoch: e.epoch, map50_95: e.val.map50_95 } };
    if (this.#statusSeq !== statusSeqAtStart && this.#lastStatus) next = { ...next, ...this.#lastStatus };
    this.run = this.#clouded(this.#placed(next, queueSeqAtStart), cloudSeqAtStart);
  }

  queueToken() { return { viewSeq: this.viewSeq, statusSeq: this.#statusSeq, queueSeq: this.#queueSeq }; }

  applyQueueSnapshot(id: string, r: Run, atStart: { viewSeq: number; statusSeq: number; queueSeq: number }) {
    if (this.viewSeq !== atStart.viewSeq) return;
    const cur = this.#run.peek();
    if (!cur || cur.id !== id || (r.status === 'queued' && cur.status !== 'queued')) return;
    let next: Run = { ...cur, status: r.status, started: r.started, queue_position: r.queue_position ?? null, resolved: r.resolved ?? cur.resolved };
    if (this.#statusSeq !== atStart.statusSeq && this.#lastStatus) next = { ...next, ...this.#lastStatus };
    this.run = this.#placed(next, atStart.queueSeq);
  }

  #placed(run: Run, queueSeqAtStart: number): Run {
    if (run.status !== 'queued') return run.queue_position != null ? { ...run, queue_position: null } : run;
    return this.#queueSeq !== queueSeqAtStart && this.#lastQueue !== null ? { ...run, queue_position: this.#lastQueue } : run;
  }
  #clouded = (run: Run, cloudSeqAtStart: number): Run => (this.#cloudSeq !== cloudSeqAtStart && this.#lastCloud ? { ...run, cloud: this.#lastCloud } : run);
  #takePendingStep(run: Run): Run {
    const s = this.#pendingStep;
    if (!s) return run;
    this.#pendingStep = null;
    return withLength({ ...run, step: s.step, epoch: s.epoch, eta_s: s.eta_s }, s.steps_per_epoch, s.epochs);
  }
  #flush() {
    batch(() => {
      if (this.#pendingStep) { const cur = this.#run.peek(); if (cur) this.#run.set(this.#takePendingStep(cur)); }
      this.#version.set((v) => v + 1);
    });
  }
}
