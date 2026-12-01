// Live labeling job view (`LiveLabelJob`): subscribes to SSE before paging images/logs, merges concurrent events,
// handles bulk reloads and optimistic edits, and frame-batches SSE bursts.
import { batch, computed, effect, signal, untrack } from 'fw';
import { LABEL_FEATURE } from '../label';
import { AppendLog } from './appendLog';
import { defaultBackoff } from './client';
import { hub } from './index';
import { applyById, createFrameBatcher, createGraceTimer, isGoneError, LiveBase, LOG_TRIM_BATCH, MAX_LOGS, mergeLogs } from './live';
import type { LabelImage, LabelJob, LogLine } from './types';

const PAGE = 1000;
const LOAD_ATTEMPTS = 3;

/** Replaces `img` in place by id, or appends it at the end. */
export const upsertImage = (images: readonly LabelImage[], img: LabelImage): LabelImage[] => applyById(images, [[img.id, img]]);
/** Applies keyed image updates/removals (`null`) in one pass, keeping order. */
export const applyChanges = (images: readonly LabelImage[], changes: Iterable<readonly [string, LabelImage | null]>): LabelImage[] => applyById(images, changes);
/** Whether a labeling job's agent run is active (`running` or `stopping`). */
export const isActive = (job: LabelJob | undefined) => !!job && job.status !== 'idle';

/** Reactive live view of an agent labeling job backed by SSE + paginated image/log loads. */
export class LiveLabelJob extends LiveBase {
  #job = signal<LabelJob | undefined>(undefined);
  #images = signal<LabelImage[]>([]);
  #version = signal(0);

  get job(): LabelJob | undefined { return this.#job.get(); }
  set job(v: LabelJob | undefined) { this.#job.set(v); }
  get images(): LabelImage[] { return this.#images.get(); }
  set images(v: LabelImage[]) { this.#pendingImages.clear(); this.#setImages(v); }
  get version(): number { return this.#version.get(); }
  set version(v: number) { this.#version.set(v); }

  readonly logsLog = new AppendLog<LogLine>();
  get logs(): LogLine[] { return this.logsLog.items; }
  set logs(v: LogLine[]) { this.logsLog.replace(v); }

  #jobSeq = 0;
  #viewSeq = 0;
  #inflight = new Set<{ sent: number; changes: Map<string, LabelImage | null> }>();
  #imageSeq = 0;
  #heard = new Map<string, number>();
  #loaded = 0;
  #removals = 0;
  #imageIndex = new Map<string, number>();
  #pendingImages = new Map<string, LabelImage | null>();
  #logsDirty = false;
  #frame = createFrameBatcher(() => this.#flush());

  #resetState(loading: boolean, error?: unknown) {
    this.#viewSeq++;
    this.#heard.clear();
    this.#loaded = ++this.#imageSeq;
    this.#cancelFrame();
    untrack(() => {
      this.job = undefined;
      this.images = [];
      this.logs = [];
      this.error = error;
      this.loading = loading;
      this.lost = null;
      this.connection = 'idle';
      this.#version.set((v) => v + 1);
    });
  }

  constructor(id: () => string | null) {
    super();
    const lacksLabel = computed(() => hub.lacks(LABEL_FEATURE));
    effect(() => {
      const jobId = id();
      if (!jobId) return this.#resetState(false);
      if (this.handleConnecting(this.#job.peek() !== undefined)) return;
      if (lacksLabel.get()) return this.#resetState(false);
      void hub.epoch;
      void this.retrySig.get();
      this.#resetState(true);
      const api = hub.api;
      let closed = false;
      const view = new AbortController();
      let heard = Date.now();
      let syncTimer: ReturnType<typeof setTimeout> | undefined;
      let unsub = (): void => {};
      const grace = createGraceTimer((since) => { if (!closed && this.connection === 'reconnecting') this.lost = since; });

      const allImages = async () => {
        for (let attempt = 1; ; attempt++) {
          const removals = this.#removals;
          const out: LabelImage[] = [];
          let pages = 0;
          for (let total = Infinity; out.length < total; pages++) {
            if (closed) return out;
            const page = await api.labelImages(jobId, { offset: out.length, limit: PAGE }, view.signal);
            out.push(...page.images);
            total = page.images.length ? page.total : out.length;
          }
          if (closed || pages <= 1 || this.#removals === removals || attempt >= LOAD_ATTEMPTS) return out;
        }
      };

      let [issued, applied] = [0, 0];
      const load = async () => {
        if (closed) return;
        const [my, seq] = [++issued, this.#jobSeq];
        const flight = { sent: ++this.#imageSeq, changes: new Map<string, LabelImage | null>() };
        this.#inflight.add(flight);
        try {
          const [job, images, logs] = await Promise.all([api.labelJob(jobId, view.signal), allImages(), api.labelLogs(jobId, 500, view.signal).catch(() => ({ lines: [] }))]);
          if (closed || my < applied) return;
          applied = my;
          this.#cancelFrame();
          batch(() => {
            if (this.#jobSeq === seq || !this.job) this.job = job;
            this.images = applyById(images, flight.changes);
            this.#loaded = flight.sent;
            this.logs = mergeLogs(logs.lines, this.logs);
            this.#version.set((v) => v + 1);
            this.loading = false;
            this.error = undefined;
            heard = Date.now();
            if (this.lost !== null) this.lost = this.connection === 'reconnecting' ? heard : null;
          });
        } finally { this.#inflight.delete(flight); }
      };

      const stopAll = () => { closed = true; view.abort(); grace.clear(); clearTimeout(syncTimer); unsub(); };
      const gone = (e: unknown): boolean => { if (closed || !isGoneError(e)) return false; stopAll(); this.#resetState(false, e); return true; };

      let checking = false;
      const check = () => {
        if (checking || closed) return;
        checking = true;
        api.labelJob(jobId, view.signal).then(() => void (checking = false), (e) => { checking = false; gone(e); });
      };

      const sync = (attempt = 0) => {
        if (closed) return;
        clearTimeout(syncTimer);
        load().catch((e) => {
          if (closed || gone(e)) return;
          clearTimeout(syncTimer);
          syncTimer = setTimeout(() => sync(attempt + 1), defaultBackoff.delay(attempt));
        });
      };

      const image = (imgId: string, img: LabelImage | null) => {
        if (closed) return;
        heard = Date.now();
        this.lost = null;
        this.#heard.set(imgId, ++this.#imageSeq);
        if (!img) this.#removals++;
        for (const f of this.#inflight) f.changes.set(imgId, img);
        if (!img && !this.#imageIndex.has(imgId)) { this.#pendingImages.delete(imgId); return; }
        this.#pendingImages.set(imgId, img);
        this.#frame.bump();
      };

      unsub = untrack(() => api.labelEvents(jobId, {
        connection: (s) => {
          if (closed) return;
          if (s === 'open' && this.connectionSig.peek() === 'idle') sync();
          this.connection = s;
          if (s === 'reconnecting') check();
          if (s === 'open') grace.clear();
          else if (this.lostSig.peek() === null) grace.arm(heard);
        },
        job: (j) => { if (!closed) { heard = Date.now(); this.lost = null; this.#jobSeq++; this.job = j; } },
        image: (img) => image(img.id, img),
        removed: ({ id: rid }) => image(rid, null),
        reload: () => { if (!closed) sync(); },
        log: (l) => {
          if (closed) return;
          heard = Date.now();
          const last = this.logs.at(-1);
          if (last === undefined || last.t.localeCompare(l.t) < 0) { this.logs.push(l); this.logsLog.trimTo(MAX_LOGS, LOG_TRIM_BATCH); }
          else this.logs = mergeLogs(this.logs, [l]);
          this.#logsDirty = true;
          this.#frame.bump();
        },
        reconnect: () => { if (!closed) sync(); },
      }));

      load().catch((e) => { if (!closed && applied === 0 && !gone(e)) { this.error = e; this.loading = false; } });
      return () => { this.#viewSeq++; this.#cancelFrame(); stopAll(); };
    });
  }

  async act(call: () => Promise<LabelJob>): Promise<LabelJob> {
    const [epoch, view, seq] = [hub.epoch, this.#viewSeq, this.#jobSeq];
    const job = await call();
    if (hub.epoch === epoch && hub.mode !== 'connecting' && this.#viewSeq === view && this.#jobSeq === seq && this.job?.id === job.id) this.job = job;
    return job;
  }

  mark = (): number => this.#imageSeq;

  put(images: readonly LabelImage[], since: number) {
    batch(() => {
      if (this.#pendingImages.size) this.#flushImages();
      const fresh = images.filter((img) => (this.#heard.get(img.id) ?? 0) <= since);
      if (!fresh.length) return;
      const changes = fresh.map((img) => [img.id, img] as const);
      for (const f of this.#inflight) if (f.sent <= since) for (const [id, img] of changes) f.changes.set(id, img);
      if (this.#loaded <= since) this.images = applyById(this.images, changes);
    });
  }

  drop(id: string) {
    batch(() => {
      if (this.#pendingImages.size) this.#flushImages();
      for (const f of this.#inflight) f.changes.set(id, null);
      if (this.#imageIndex.has(id)) this.images = this.images.filter((x) => x.id !== id);
    });
  }

  #setImages(v: LabelImage[]) {
    this.#imageIndex.clear();
    for (let i = 0; i < v.length; i++) this.#imageIndex.set(v[i]!.id, i);
    this.#images.set(v);
  }

  #flushImages() {
    if (!this.#pendingImages.size) return;
    const pending = this.#pendingImages;
    const cur = this.#images.peek();
    let hasRemoval = false;
    for (const [id, img] of pending) if (img === null && this.#imageIndex.has(id)) { hasRemoval = true; break; }
    if (!hasRemoval) {
      let next: LabelImage[] | null = null;
      for (const [id, img] of pending) {
        if (!img) continue;
        next ??= cur.slice();
        const idx = this.#imageIndex.get(id);
        if (idx !== undefined) next[idx] = img;
        else { this.#imageIndex.set(id, next.length); next.push(img); }
      }
      pending.clear();
      if (next) this.#images.set(next);
    } else {
      const next = applyById(cur, pending);
      pending.clear();
      this.#setImages(next);
    }
  }

  #cancelFrame() { this.#frame.cancel(); this.#pendingImages.clear(); this.#logsDirty = false; }
  #flush() {
    batch(() => {
      this.#flushImages();
      if (this.#logsDirty) { this.#logsDirty = false; this.#version.set((v) => v + 1); }
    });
  }
}
