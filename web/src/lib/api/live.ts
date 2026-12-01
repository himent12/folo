// Live training run view (`LiveRun`): subscribes to SSE before loading snapshot/history, merges out-of-order responses,
// handles resume replay/rewinds, and publishes frame-batched updates via `version` and `AppendLog` cursors.
import { batch, effect, ReactiveSet, signal, untrack } from 'fw';
import { AppendLog } from './appendLog';
import { ApiError } from './client';
import { hub } from './index';
import { heldResults, type HeldResults } from './progress';
import { defaultBackoff } from './sse';
import type { Epoch, LogLine, Run, RunCloud, RunLogs, RunMetrics, RunStatus, Step } from './types';

/** Max log lines retained by a live view. */
export const MAX_LOGS = 2000;
/** Chunk size for amortised log buffer trimming. */
export const LOG_TRIM_BATCH = 200;
/** Stream disconnect grace window (ms) before marking a live view as "Last known". */
export const STREAM_GRACE_MS = 5000;
const ACTIVE: readonly string[] = ['queued', 'running', 'stopping'];

/** Union of two lists sorted by `key`, preferring `b` on equal keys. */
export function mergeBy<T>(a: T[], b: T[], key: (x: T) => number): T[] {
  if (!b.length) return a;
  if (!a.length) return b;
  const out: T[] = [];
  let i = 0;
  let j = 0;
  while (i < a.length || j < b.length) {
    const x = a[i];
    const y = b[j];
    if (y === undefined || (x !== undefined && key(x) < key(y))) { out.push(x as T); i++; }
    else if (x === undefined || key(y) < key(x)) { out.push(y); j++; }
    else { out.push(y); i++; j++; }
  }
  return out;
}

function withLength(run: Run, stepsPerEpoch: number | undefined, epochs: number | undefined): Run {
  const spe = stepsPerEpoch !== undefined && stepsPerEpoch > 0 && stepsPerEpoch !== run.steps_per_epoch ? stepsPerEpoch : null;
  const ep = epochs !== undefined && epochs > 0 && epochs !== run.epochs ? epochs : null;
  return spe === null && ep === null ? run : { ...run, ...(spe !== null ? { steps_per_epoch: spe } : {}), ...(ep !== null ? { epochs: ep } : {}) };
}

/** Preserves a learned non-zero `steps_per_epoch` over an older snapshot of the same run that still says 0. */
export function keepStepsPerEpoch(next: Run, cur: Run | null | undefined): Run {
  return !(next.steps_per_epoch > 0) && cur?.id === next.id && cur.steps_per_epoch > 0 ? { ...next, steps_per_epoch: cur.steps_per_epoch } : next;
}

const replaceFrom = (steps: Step[], epochs: Epoch[], s: Step): [Step[], Epoch[]] =>
  [[...steps.filter((x) => x.step < s.step), s], epochs.filter((e) => e.epoch < s.epoch)];

/** Merges two log lists oldest-first, deduplicating by timestamp+message, capped to the latest `MAX_LOGS`. */
export function mergeLogs(a: LogLine[], b: LogLine[]): LogLine[] {
  const seen = new Set(a.map((l) => `${l.t}|${l.message}`));
  const out = [...a, ...b.filter((l) => !seen.has(`${l.t}|${l.message}`))];
  out.sort((x, y) => x.t.localeCompare(y.t));
  return out.slice(-MAX_LOGS);
}

/** Applies keyed upserts/removals (`null`) in one pass: updates stay in place, new items append in order. */
export function applyById<T extends { id: string }>(items: readonly T[], changes: Iterable<readonly [string, T | null]>): T[] {
  const left = new Map(changes);
  if (!left.size) return [...items];
  const out: T[] = [];
  for (const x of items) {
    if (!left.has(x.id)) out.push(x);
    else {
      const v = left.get(x.id);
      left.delete(x.id);
      if (v) out.push(v);
    }
  }
  for (const v of left.values()) if (v) out.push(v);
  return out;
}

/** Internal shared helpers for `LiveRun`, `LiveLabelJob`, and `LiveBench`. */
export function retryHubOr(bump: () => void): void {
  if (hub.mode === 'connecting') { if (hub.connectError !== null) void hub.connect(); return; }
  bump();
}
export const isGoneError = (e: unknown, include501 = true) =>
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
export function createGraceTimer(onLost: (since: number) => void) {
  let timer: ReturnType<typeof setTimeout> | undefined;
  return {
    arm(since: number) {
      if (timer !== undefined) return;
      timer = setTimeout(() => { timer = undefined; onLost(since); }, STREAM_GRACE_MS);
    },
    clear() { clearTimeout(timer); timer = undefined; },
  };
}

const streams = new ReactiveSet<LiveRun>();

/** Returns the live `Run` from a mounted, up-to-date `LiveRun` stream for `id`, or undefined. */
export function streamedRun(id: string | undefined): Run | undefined {
  if (!id) return undefined;
  for (const s of streams) if (s.run?.id === id && s.lost === null && !s.loading) return s.run;
  return undefined;
}

/** Returns only the status of a live mounted stream for `id`, without tracking 10 Hz step progress updates. */
export function streamedStatus(id: string | undefined): RunStatus | undefined {
  if (!id) return undefined;
  for (const s of streams) if (s.runId === id && s.lost === null && !s.loading) return s.status;
  return undefined;
}

type SnapHandle = { run: Run; claim: () => boolean };
type EndCb = (run: Run | null, terminal: { status: RunStatus; error: string | null }) => void;

/** Reactive live view of a training run backed by SSE + snapshot/metrics/logs reconciliation. */
export class LiveRun {
  #run = signal<Run | undefined>(undefined);
  #runId = signal<string | undefined>(undefined);
  #status = signal<RunStatus | undefined>(undefined);
  #error = signal<unknown>(undefined);
  #loading = signal(true);
  #connection = signal<'idle' | 'open' | 'reconnecting'>('idle');
  #lost = signal<number | null>(null);
  #server = signal<Run | undefined>(undefined);
  #short = signal(0);
  #waiting = signal<number | null>(null);
  #version = signal(0);

  get run(): Run | undefined { return this.#run.get(); }
  set run(v: Run | undefined) { this.#run.set(v); this.#runId.set(v?.id); this.#status.set(v?.status); this.#notifyEnded(); }
  get runId(): string | undefined { return this.#runId.get(); }
  get status(): RunStatus | undefined { return this.#status.get(); }
  get error(): unknown { return this.#error.get(); }
  set error(v: unknown) { this.#error.set(v); }
  get loading(): boolean { return this.#loading.get(); }
  set loading(v: boolean) { this.#loading.set(v); if (!v) this.#notifyEnded(); }
  get connection(): 'idle' | 'open' | 'reconnecting' { return this.#connection.get(); }
  set connection(v: 'idle' | 'open' | 'reconnecting') { this.#connection.set(v); }
  /** Epoch ms when the stream was last heard from once down past `STREAM_GRACE_MS`, else null. */
  get lost(): number | null { return this.#lost.get(); }
  set lost(v: number | null) { this.#lost.set(v); if (v === null) this.#notifyEnded(); }
  /** Latest applied server snapshot (unmodified by SSE events). */
  get server(): Run | undefined { return this.#server.get(); }
  /** Consecutive ended-run history answers that came back short of validated epochs. */
  get shortAnswers(): number { return this.#short.get(); }
  /** Pending/final/short state of an ended run's validation results. */
  get results(): HeldResults | undefined {
    void this.#version.get();
    const s = this.#server.get() ?? this.run;
    return s && heldResults(s, this.epochs[this.epochs.length - 1]?.epoch ?? 0, this.#short.get());
  }
  /** Number of runs waiting in the training queue from the latest `queue` event, or null. */
  get waiting(): number | null { return this.#waiting.get(); }
  set waiting(v: number | null) { this.#waiting.set(v); }
  /** Frame-batched reactive version bumped when steps, epochs, or logs change. */
  get version(): number { return this.#version.get(); }
  set version(v: number) { this.#version.set(v); }

  readonly stepsLog = new AppendLog<Step>();
  readonly epochsLog = new AppendLog<Epoch>();
  readonly logsLog = new AppendLog<LogLine>();
  get steps(): Step[] { return this.stepsLog.items; }
  set steps(v: Step[]) { this.stepsLog.replace(v); }
  get epochs(): Epoch[] { return this.epochsLog.items; }
  set epochs(v: Epoch[]) { this.epochsLog.replace(v); }
  get logs(): LogLine[] { return this.logsLog.items; }
  set logs(v: LogLine[]) { this.logsLog.replace(v); }

  /** Count of older log lines preceding the retained `MAX_LOGS` tail. */
  logsEarlier = 0;
  #streamedLogs = 0;
  #streamedTail: LogLine[] = [];
  #pendingStep: { step: number; epoch: number; eta_s: number | null; steps_per_epoch?: number; epochs?: number } | null = null;
  #retry = signal(0);
  #heard = 0;
  #statusSeq = 0;
  #lastStatus: Pick<Run, 'status' | 'error'> | null = null;
  #queueSeq = 0;
  #lastQueue: number | null = null;
  #cloudSeq = 0;
  #lastCloud: RunCloud | null = null;
  #gen = 0;
  #attempt = 0;
  #viewSeq = 0;
  #replay: { until: number; steps: Step[]; epochs: Epoch[] } | null = null;
  #onEnded: EndCb | undefined;
  #currentId: string | null = null;
  #endedId: string | null = null;
  #frame = createFrameBatcher(() => this.#flush());

  #notifyEnded(terminal?: { status: RunStatus; error: string | null }) {
    if (!this.#onEnded) return;
    const r = this.#run.peek();
    const id = r?.id ?? this.#currentId;
    if (!id) return;
    const active = terminal ? ACTIVE.includes(terminal.status) : !!(r && ACTIVE.includes(r.status));
    if (active) { if (this.#endedId === id) this.#endedId = null; return; }
    if (!terminal && (!r || this.#loading.peek() || this.#lost.peek() !== null)) return;
    if (this.#endedId === id) return;
    this.#endedId = id;
    const endedRun = terminal ? (r ? { ...r, status: terminal.status, error: terminal.error, queue_position: null } : null) : r!;
    const term = terminal ?? { status: r!.status, error: r!.error };
    untrack(() => this.#onEnded?.(endedRun, term));
  }

  #resetState(loading: boolean, error: unknown, immediate: boolean, clearEvents: boolean) {
    this.#endedId = null;
    if (clearEvents) {
      this.#lastStatus = null;
      this.#lastQueue = null;
      this.#lastCloud = null;
      this.#replay = null;
    }
    this.#frame.cancel();
    this.#pendingStep = null;
    untrack(() => {
      this.lost = null;
      this.waiting = null;
      this.#server.set(undefined);
      this.#short.set(0);
      this.loading = loading;
      this.error = error;
      this.run = undefined;
      this.steps = [];
      this.epochs = [];
      this.logs = [];
      this.logsEarlier = 0;
      this.#streamedTail = [];
      this.connection = 'idle';
      if (immediate) this.#frame.flush();
      else this.#frame.bump();
    });
  }

  constructor(id: () => string | null, opts?: { logs?: boolean; onEnded?: EndCb }) {
    const withLogs = opts?.logs ?? true;
    this.#onEnded = opts?.onEnded;
    effect(() => (untrack(() => streams.add(this)), () => void streams.delete(this)));
    effect(() => {
      const runId = id();
      if (!runId) {
        this.#viewSeq++;
        this.#currentId = null;
        this.#resetState(false, undefined, true, true);
        return;
      }
      if (hub.mode === 'connecting') {
        const err = hub.connectError;
        untrack(() => { if (this.#run.peek() === undefined) { this.error = err ?? undefined; this.loading = err === null; } });
        return;
      }
      void hub.epoch;
      void this.#retry.get();
      this.#viewSeq++;
      this.#currentId = runId;
      const api = hub.api;
      let closed = false;
      const view = new AbortController();
      this.#heard = Date.now();
      this.#resetState(true, undefined, false, true);

      let snapIssued = 0;
      let snapApplied = 0;
      const snapshot = (): Promise<SnapHandle> => {
        const my = ++snapIssued;
        return api.run(runId, view.signal).then((run) => ({
          run,
          claim: () => (my < snapApplied ? false : ((snapApplied = my), this.#server.set(run), true)),
        }));
      };

      let loadIssued = 0;
      let loadApplied = 0;
      let logsApplied = 0;
      let sawActive = false;
      let postOpenSnap: Promise<SnapHandle> | null = null;
      let syncTimer: ReturnType<typeof setTimeout> | undefined;
      let replayTimer: ReturnType<typeof setTimeout> | undefined;
      let speAsked = false;
      let resolvedAsked = false;
      let unsub = (): void => {};
      const grace = createGraceTimer((since) => { if (!closed && this.connection === 'reconnecting') this.lost = since; });

      const stopAll = () => {
        closed = true;
        this.#viewSeq++;
        view.abort();
        grace.clear();
        clearTimeout(syncTimer);
        clearTimeout(replayTimer);
        unsub();
      };

      const gone = (e: unknown): boolean => {
        if (closed || !isGoneError(e, false) || (e as { metricsOnly?: boolean }).metricsOnly) return false;
        stopAll();
        this.#resetState(false, e, true, false);
        return true;
      };

      let checking = false;
      const check = () => {
        if (checking || closed) return;
        checking = true;
        api.run(runId, view.signal).then(() => void (checking = false), (e) => { checking = false; gone(e); });
      };

      const load = async (loadOpts?: { onSnap?: (snap: SnapHandle) => void; trackPostOpen?: boolean }): Promise<boolean> => {
        const seq = this.#statusSeq;
        const queueSeq = this.#queueSeq;
        const cloudSeq = this.#cloudSeq;
        const gen = this.#gen;
        const my = ++loadIssued;
        const asked = this.#streamedLogs;
        if (withLogs) {
          api.runLogs(runId, MAX_LOGS, view.signal).then((l: RunLogs) => {
            if (closed || my < logsApplied || gen !== this.#gen) return;
            logsApplied = my;
            const tail = this.#streamedTail;
            const since = Math.min(tail.length, this.#streamedLogs - asked);
            const seen = new Set(l.lines.map((x) => `${x.t}|${x.message}`));
            const newer = tail.slice(tail.length - since).filter((x) => !seen.has(`${x.t}|${x.message}`)).length;
            const before = this.logs.length;
            this.logs = mergeLogs(l.lines, this.logs);
            if (l.total !== undefined) this.logsEarlier = Math.max(0, l.total + newer - this.logs.length);
            else if (before > this.logs.length) this.logsEarlier += before - this.logs.length;
            this.#frame.bump();
          }, () => {});
        }
        let snap: SnapHandle, metrics: RunMetrics;
        const snapP = snapshot();
        if (loadOpts?.onSnap) snapP.then(loadOpts.onSnap, () => {});
        if (loadOpts?.trackPostOpen) postOpenSnap = snapP;
        try {
          [snap, metrics] = await Promise.all([snapP, api.runMetrics(runId, view.signal)]);
        } catch (e) {
          if (my !== loadIssued) return false;
          // Generic proxy 404 on /metrics alone must not tear down a live stream unless /runs/{id} also returned 404.
          if (e instanceof ApiError && e.status === 404 && e.code !== 'run_not_found') {
            const snapErr = await snapP.then(() => null, (se) => se);
            if (my !== loadIssued) return false;
            if (snapErr instanceof ApiError && snapErr.status === 404) throw snapErr;
            throw Object.assign(new ApiError(e.status, e.code, e.message, e.hint, e.request), { metricsOnly: true });
          }
          throw e;
        } finally {
          if (postOpenSnap === snapP) postOpenSnap = null;
        }
        if (closed || my < loadApplied) return false;
        if (gen !== this.#gen) return (sync(), false);
        loadApplied = my;
        const answered = metrics.epochs[metrics.epochs.length - 1]?.epoch ?? 0;
        const ended = !ACTIVE.includes(snap.run.status);
        if (!ended) sawActive = true;
        this.#short.set((n) => (ended && heldResults(snap.run, answered, 0).pending ? n + 1 : 0));
        const final = ended && !heldResults(snap.run, answered, this.#short.get()).pending;
        this.#absorb(snap.claim() ? snap.run : (this.run ?? snap.run), metrics.steps, metrics.epochs, seq, queueSeq, cloudSeq, final);
        if (this.#replay && this.run && ACTIVE.includes(this.run.status)) {
          clearTimeout(replayTimer);
          replayTimer = setTimeout(() => sync(), 3000);
        }
        this.loading = false;
        this.error = undefined;
        this.#heard = Date.now();
        if (this.lost !== null) this.lost = this.connection === 'reconnecting' ? this.#heard : null;
        this.#frame.flush();
        return this.#pending();
      };

      const sync = (attempt = 0, syncOpts?: { onSnap?: (snap: SnapHandle) => void; trackPostOpen?: boolean }) => {
        clearTimeout(syncTimer);
        const later = (owed = false) => {
          clearTimeout(syncTimer);
          syncTimer = setTimeout(() => void ((!owed || this.#pending()) && sync(attempt + 1)), defaultBackoff.delay(attempt));
        };
        load(syncOpts).then(
          (owed) => void (owed && !closed && later(true)),
          (e) => {
            if (closed || gone(e)) return;
            if (this.loading || this.#pending()) { this.error = e; this.loading = false; }
            later();
          },
        );
      };

      unsub = api.runEvents(runId, {
        connection: (s) => {
          if (closed) return;
          const cur = this.#run.peek();
          const settledCompleted = !sawActive && !this.#replay && cur?.status === 'completed' && !untrack(() => this.#pending()) && loadApplied > 0;
          if (s === 'open' && this.#connection.peek() === 'idle' && !settledCompleted) sync(0, { trackPostOpen: true });
          this.connection = s;
          if (s === 'reconnecting') check();
          if (s === 'open') { grace.clear(); if (this.lost === null) this.#heard = Date.now(); }
          else if (this.lost === null) grace.arm(this.#heard);
        },
        status: ({ status, error, steps_per_epoch, epochs }) => {
          if (closed) return;
          const prev = this.#run.peek();
          this.#heard = Date.now();
          this.lost = null;
          this.#statusSeq++;
          this.#lastStatus = { status, error };
          if (ACTIVE.includes(status)) { sawActive = true; postOpenSnap = null; }
          if (this.run && !ACTIVE.includes(this.run.status) && ACTIVE.includes(status)) { this.#rewind(); sync(); }
          if (this.run) {
            const next = withLength({ ...this.#takePendingStep(this.run), status, error }, steps_per_epoch, epochs);
            this.run = status !== 'queued' && next.queue_position != null ? { ...next, queue_position: null } : next;
          } else {
            this.#notifyEnded({ status, error });
          }
          if (status === 'running' && this.run && this.run.resolved == null && !resolvedAsked) {
            resolvedAsked = true;
            api.run(runId, view.signal).then(
              (r) => {
                if (closed || !this.run || !r.resolved) return void (resolvedAsked = false);
                this.run = { ...this.#takePendingStep(this.run), resolved: r.resolved };
              },
              () => (resolvedAsked = false),
            );
          }
          if (!ACTIVE.includes(status)) {
            const applySnap = (seq: number, gen: number, cloudSeq: number) => (snap: SnapHandle) => {
              if (closed || seq !== this.#statusSeq || gen !== this.#gen || !snap.claim()) return;
              this.#pendingStep = null;
              this.run = this.#clouded(keepStepsPerEpoch(snap.run, this.run), cloudSeq);
            };
            const terminalSync = () => {
              this.#replay = null;
              this.#gen++;
              this.#frame.flush();
              sync(0, { onSnap: applySnap(this.#statusSeq, this.#gen, this.#cloudSeq) });
            };
            if (!sawActive && !this.#replay && status === 'completed' && prev?.status === 'completed' && prev.error === error && !untrack(() => this.#pending()) && loadApplied > 0) {
              postOpenSnap = null;
              return;
            }
            if (status === 'completed' && !sawActive && !this.#replay && postOpenSnap) {
              const inFlight = postOpenSnap;
              postOpenSnap = null;
              const seq = this.#statusSeq;
              const gen = this.#gen;
              const cloudSeq = this.#cloudSeq;
              inFlight.then(
                (snap) => {
                  if (closed || seq !== this.#statusSeq || gen !== this.#gen) return;
                  if (snap.run.status === 'completed' && snap.run.error === error) applySnap(seq, gen, cloudSeq)(snap);
                  else terminalSync();
                },
                () => { if (!closed && seq === this.#statusSeq && gen === this.#gen) terminalSync(); },
              );
              return;
            }
            terminalSync();
          }
        },
        step: (s) => {
          if (closed) return;
          sawActive = true;
          postOpenSnap = null;
          this.#heard = Date.now();
          this.lost = null;
          const last = this.steps[this.steps.length - 1];
          if (this.#replay) {
            this.#replay.steps.push(s);
            [this.steps, this.epochs] = replaceFrom(this.steps, this.epochs, s);
            if (s.step > this.#replay.until) { this.#replay = null; this.#gen++; sync(); }
          } else {
            if (last && s.step <= last.step) return;
            this.steps.push(s);
          }
          const prev = this.#pendingStep;
          this.#pendingStep = {
            step: s.step,
            epoch: s.epoch,
            eta_s: s.eta_s,
            steps_per_epoch: s.steps_per_epoch !== undefined && s.steps_per_epoch > 0 ? s.steps_per_epoch : prev?.steps_per_epoch,
            epochs: s.epochs !== undefined && s.epochs > 0 ? s.epochs : prev?.epochs,
          };
          const curSpe = this.#pendingStep.steps_per_epoch ?? this.run?.steps_per_epoch;
          if (this.run && curSpe === 0 && s.steps_per_epoch === undefined && !speAsked) {
            speAsked = true;
            api.run(runId, view.signal).then(
              (r) => {
                if (closed || !this.run || r.steps_per_epoch <= 0) return void (speAsked = false);
                this.run = { ...this.#takePendingStep(this.run), steps_per_epoch: r.steps_per_epoch };
                this.#frame.bump();
              },
              () => (speAsked = false),
            );
          }
          this.#frame.bump();
        },
        epoch: (e) => {
          if (closed) return;
          sawActive = true;
          postOpenSnap = null;
          this.#heard = Date.now();
          const last = this.epochs[this.epochs.length - 1];
          if (this.#replay) {
            this.#replay.epochs.push(e);
            this.epochs = [...this.epochs.filter((x) => x.epoch < e.epoch), e];
          } else {
            if (last && e.epoch <= last.epoch) return;
            this.epochs.push(e);
          }
          const best = this.run?.best;
          if (this.run && (!best || e.val.map50_95 > best.map50_95))
            this.run = { ...this.#takePendingStep(this.run), best: { epoch: e.epoch, map50_95: e.val.map50_95 } };
          this.#frame.bump();
        },
        queue: ({ position, waiting }) => {
          if (closed) return;
          this.#heard = Date.now();
          this.#queueSeq++;
          this.#lastQueue = position;
          this.waiting = waiting;
          if (this.run && this.run.status === 'queued') this.run = { ...this.#takePendingStep(this.run), queue_position: position };
        },
        cloud: (c) => {
          if (closed) return;
          this.#heard = Date.now();
          this.#cloudSeq++;
          this.#lastCloud = c;
          if (this.run) this.run = { ...this.#takePendingStep(this.run), cloud: c };
        },
        log: (l) => {
          if (closed) return;
          this.#heard = Date.now();
          if (!withLogs) return;
          this.#streamedLogs++;
          this.#streamedTail.push(l);
          if (this.#streamedTail.length >= MAX_LOGS + LOG_TRIM_BATCH) this.#streamedTail.splice(0, this.#streamedTail.length - MAX_LOGS);
          this.logs.push(l);
          this.logsEarlier += this.logsLog.trimTo(MAX_LOGS, LOG_TRIM_BATCH);
          this.#frame.bump();
        },
        reconnect: () => { if (!closed) sync(0, { trackPostOpen: !sawActive && !this.#replay }); },
      });

      load().then(
        (owed) => void (owed && !closed && (syncTimer = setTimeout(() => void (this.#pending() && sync(1)), 1000))),
        (e) => { if (!closed && !gone(e)) { this.error = e; this.loading = false; } },
      );

      return () => {
        stopAll();
        this.#endedId = null;
        this.#frame.cancel();
        this.#pendingStep = null;
      };
    });
  }

  /** Reloads from scratch (or reconnects hub if connecting with error). */
  retry() { retryHubOr(() => this.#retry.set((n) => n + 1)); }

  /** Resumes the run via `call`, rewinding once and letting any newer SSE status win. */
  async resume(call: () => Promise<Run>): Promise<Run> {
    const view = this.#viewSeq;
    const seq = this.#statusSeq;
    const queueSeq = this.#queueSeq;
    const cloudSeq = this.#cloudSeq;
    const r = await call();
    if (this.#viewSeq !== view) return r;
    this.#server.set(r);
    if (this.#statusSeq === seq && this.run && !ACTIVE.includes(this.run.status)) this.#rewind();
    const cur = this.run ? this.#takePendingStep(this.run) : undefined;
    const status = this.#statusSeq === seq ? { status: r.status, error: r.error } : (this.#lastStatus ?? { status: r.status, error: r.error });
    this.run = this.#clouded(this.#placed({ ...r, ...(cur ? { step: cur.step, epoch: cur.epoch, best: cur.best } : {}), ...status }, queueSeq), cloudSeq);
    return r;
  }

  /** Stops the run via `call`, applying its answer only if no newer status/snapshot/resume arrived meanwhile. */
  async stop(call: () => Promise<Run | null>): Promise<Run | null> {
    const view = this.#viewSeq;
    const seq = this.#statusSeq;
    const attempt = this.#attempt;
    const before = this.run?.status;
    const r = await call();
    if (this.#viewSeq !== view) return r;
    if (!r) return null;
    const cur = this.run ? this.#takePendingStep(this.run) : undefined;
    if (cur && (seq !== this.#statusSeq || attempt !== this.#attempt || cur.status !== before)) {
      if (cur !== this.run) this.run = cur;
      return cur;
    }
    this.run = keepStepsPerEpoch(r, cur);
    return this.run ?? r;
  }

  #rewind() {
    this.#gen++;
    this.#attempt++;
    this.#pendingStep = null;
    this.#replay = { until: this.steps[this.steps.length - 1]?.step ?? 0, steps: [], epochs: [] };
    const done = this.epochs[this.epochs.length - 1]?.epoch ?? 0;
    this.steps = this.steps.filter((s) => s.epoch <= done);
    const kept = this.steps[this.steps.length - 1]?.step ?? 0;
    if (this.run) this.run = { ...this.run, step: kept, epoch: done };
    this.#frame.bump();
  }

  #pending(): boolean { return !!this.run && !ACTIVE.includes(this.run.status) && !!untrack(() => this.results?.pending); }

  #absorb(run: Run, steps: Step[], epochs: Epoch[], statusSeqAtStart: number, queueSeqAtStart: number, cloudSeqAtStart: number, final: boolean) {
    if (this.#replay) {
      for (const r of this.#replay.steps) [steps, epochs] = replaceFrom(steps, epochs, r);
      for (const r of this.#replay.epochs) epochs = [...epochs.filter((x) => x.epoch < r.epoch), r];
    }
    const live = !final;
    const hs = steps[steps.length - 1]?.step ?? 0;
    const he = epochs[epochs.length - 1]?.epoch ?? 0;
    this.steps = [...steps, ...(live ? this.steps.filter((s) => s.step > hs) : [])];
    this.epochs = [...epochs, ...(live ? this.epochs.filter((e) => e.epoch > he) : [])];
    let next = run;
    const last = this.steps[this.steps.length - 1];
    if (last && last.step > next.step && ['running', 'stopping'].includes(next.status))
      next = { ...next, step: last.step, epoch: last.epoch, eta_s: last.eta_s };
    if (live && this.#pendingStep) next = withLength(next, this.#pendingStep.steps_per_epoch, this.#pendingStep.epochs);
    this.#pendingStep = null;
    next = keepStepsPerEpoch(next, this.run);
    if (this.#replay && live) next = { ...next, step: last?.step ?? 0, epoch: last?.epoch ?? this.epochs[this.epochs.length - 1]?.epoch ?? 0 };
    for (const e of this.epochs)
      if (!next.best || e.val.map50_95 > next.best.map50_95) next = { ...next, best: { epoch: e.epoch, map50_95: e.val.map50_95 } };
    if (this.#statusSeq !== statusSeqAtStart && this.#lastStatus) next = { ...next, ...this.#lastStatus };
    this.run = this.#clouded(this.#placed(next, queueSeqAtStart), cloudSeqAtStart);
  }

  /** Captures current SSE sequence counters before issuing an out-of-band queue/detail request. */
  queueToken(): { viewSeq: number; statusSeq: number; queueSeq: number } {
    return { viewSeq: this.#viewSeq, statusSeq: this.#statusSeq, queueSeq: this.#queueSeq };
  }

  /** Applies a queue-reconciliation snapshot without moving the run backwards relative to newer SSE events. */
  applyQueueSnapshot(id: string, r: Run, atStart: { viewSeq: number; statusSeq: number; queueSeq: number }) {
    if (this.#viewSeq !== atStart.viewSeq) return;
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
  #clouded(run: Run, cloudSeqAtStart: number): Run {
    return this.#cloudSeq !== cloudSeqAtStart && this.#lastCloud ? { ...run, cloud: this.#lastCloud } : run;
  }
  #takePendingStep(run: Run): Run {
    const s = this.#pendingStep;
    if (!s) return run;
    this.#pendingStep = null;
    return withLength({ ...run, step: s.step, epoch: s.epoch, eta_s: s.eta_s }, s.steps_per_epoch, s.epochs);
  }
  #flush() {
    batch(() => {
      if (this.#pendingStep) {
        const cur = this.#run.peek();
        if (cur) this.#run.set(this.#takePendingStep(cur));
      }
      this.#version.set((v) => v + 1);
    });
  }
}
