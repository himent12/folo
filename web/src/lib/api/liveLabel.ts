// Live labeling job view (`LiveLabelJob`): subscribes to SSE before paging images/logs, merges concurrent events,
// handles bulk reloads and optimistic edits, and frame-batches SSE bursts.
import { batch, signal, untrack } from 'fw';
import { LABEL_FEATURE } from '../label';
import { AppendLog } from './appendLog';
import { hub } from './index';
import { applyById, createFrameBatcher, LiveBase, LOG_TRIM_BATCH, MAX_LOGS, mergeLogs } from './live';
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
  get images(): LabelImage[] { return this.#images.get(); }
  get version(): number { return this.#version.get(); }

  readonly logsLog = new AppendLog<LogLine>();
  get logs(): LogLine[] { return this.logsLog.items; }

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
    this.viewSeq++;
    this.#heard.clear();
    this.#loaded = ++this.#imageSeq;
    this.#cancelFrame();
    untrack(() => {
      this.#job.set(undefined);
      this.#setImages([]);
      this.logsLog.replace([]);
      this.error = error;
      this.loading = loading;
      this.lost = null;
      this.connection = 'idle';
      this.#version.set((v) => v + 1);
    });
  }

  constructor(id: () => string | null) {
    super();
    this.watchEntity(id, {
      feature: LABEL_FEATURE,
      hasData: () => this.#job.peek() !== undefined,
      reset: () => this.#resetState(false),
      mount: (jobId) => {
        this.#resetState(true);
        const api = hub.api;
        let [issued, applied] = [0, 0];
        const sess = this.beginSession({
          onGone: (e) => this.#resetState(false, e),
          ping: (s) => api.labelJob(jobId, s),
        });

        const allImages = async () => {
          for (let attempt = 1; ; attempt++) {
            const removals = this.#removals;
            const out: LabelImage[] = [];
            let pages = 0;
            for (let total = Infinity; out.length < total; pages++) {
              if (sess.closed) return out;
              const page = await api.labelImages(jobId, { offset: out.length, limit: PAGE }, sess.signal);
              out.push(...page.images);
              total = page.images.length ? page.total : out.length;
            }
            if (sess.closed || pages <= 1 || this.#removals === removals || attempt >= LOAD_ATTEMPTS) return out;
          }
        };

        const load = async () => {
          if (sess.closed) return;
          const [my, seq] = [++issued, this.entitySeq];
          const flight = { sent: ++this.#imageSeq, changes: new Map<string, LabelImage | null>() };
          this.#inflight.add(flight);
          try {
            const [job, images, logs] = await Promise.all([api.labelJob(jobId, sess.signal), allImages(), api.labelLogs(jobId, 500, sess.signal).catch(() => ({ lines: [] }))]);
            if (sess.closed || my < applied) return;
            applied = my;
            this.#cancelFrame();
            batch(() => {
              if (this.entitySeq === seq || !this.job) this.#job.set(job);
              this.#setImages(applyById(images, flight.changes));
              this.#loaded = flight.sent;
              this.logsLog.replace(mergeLogs(logs.lines, this.logs));
              this.#version.set((v) => v + 1);
              this.loading = false;
              this.error = undefined;
              sess.noteLoaded();
            });
          } finally { this.#inflight.delete(flight); }
        };

        const sync = (attempt = 0) => {
          if (sess.closed) return;
          sess.clearSync();
          load().catch((e) => { if (!sess.closed && !sess.gone(e)) sess.retryBackoff(attempt, () => sync(attempt + 1)); });
        };

        const image = (imgId: string, img: LabelImage | null) => {
          if (sess.closed) return;
          sess.touch();
          this.#heard.set(imgId, ++this.#imageSeq);
          if (!img) this.#removals++;
          for (const f of this.#inflight) f.changes.set(imgId, img);
          if (!img && !this.#imageIndex.has(imgId)) { this.#pendingImages.delete(imgId); return; }
          this.#pendingImages.set(imgId, img);
          this.#frame.bump();
        };

        sess.setUnsub(untrack(() => api.labelEvents(jobId, {
          connection: (s) => sess.onConnection(s, () => sync(), () => sess.check()),
          job: (j) => { if (!sess.closed) { sess.touch(); this.entitySeq++; this.#job.set(j); } },
          image: (img) => image(img.id, img),
          removed: ({ id: rid }) => image(rid, null),
          reload: () => { if (!sess.closed) sync(); },
          log: (l) => {
            if (sess.closed) return;
            sess.touch(false);
            const last = this.logs.at(-1);
            if (last === undefined || last.t.localeCompare(l.t) < 0) { this.logs.push(l); this.logsLog.trimTo(MAX_LOGS, LOG_TRIM_BATCH); }
            else this.logsLog.replace(mergeLogs(this.logs, [l]));
            this.#logsDirty = true;
            this.#frame.bump();
          },
          reconnect: () => { if (!sess.closed) sync(); },
        })));

        load().catch((e) => { if (!sess.closed && applied === 0 && !sess.gone(e)) { this.error = e; this.loading = false; } });
        return () => { this.viewSeq++; this.#cancelFrame(); sess.stop(); };
      },
    });
  }

  act = (call: () => Promise<LabelJob>): Promise<LabelJob> => this.actItem(call, () => this.job, (j) => this.#job.set(j));
  mark = (): number => this.#imageSeq;

  put(images: readonly LabelImage[], since: number) {
    batch(() => {
      if (this.#pendingImages.size) this.#flushImages();
      const fresh = images.filter((img) => (this.#heard.get(img.id) ?? 0) <= since);
      if (!fresh.length) return;
      const changes = fresh.map((img) => [img.id, img] as const);
      for (const f of this.#inflight) if (f.sent <= since) for (const [id, img] of changes) f.changes.set(id, img);
      if (this.#loaded <= since) this.#setImages(applyById(this.images, changes));
    });
  }

  drop(id: string) {
    batch(() => {
      if (this.#pendingImages.size) this.#flushImages();
      for (const f of this.#inflight) f.changes.set(id, null);
      if (this.#imageIndex.has(id)) this.#setImages(this.images.filter((x) => x.id !== id));
    });
  }

  #setImages(v: LabelImage[]) {
    this.#pendingImages.clear();
    this.#imageIndex.clear();
    for (let i = 0; i < v.length; i++) this.#imageIndex.set(v[i]!.id, i);
    this.#images.set(v);
  }

  #flushImages() {
    const pending = this.#pendingImages;
    if (!pending.size) return;
    const cur = this.#images.peek();
    let hasRemoval = false;
    for (const [id, img] of pending) if (img === null && this.#imageIndex.has(id)) { hasRemoval = true; break; }
    if (hasRemoval) return this.#setImages(applyById(cur, pending));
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
  }

  #cancelFrame() { this.#frame.cancel(); this.#pendingImages.clear(); this.#logsDirty = false; }
  #flush() {
    batch(() => {
      this.#flushImages();
      if (this.#logsDirty) { this.#logsDirty = false; this.#version.set((v) => v + 1); }
    });
  }
}
