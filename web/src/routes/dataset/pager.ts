// Per-page LRU-cached image pager for a dataset filter (split, class) with per-page reactivity and reload support.
import { batch, createSubscriber, isTracking, signal } from 'fw';
import { hub } from '$lib/api/index';
import type { DatasetImage, Split } from '$lib/api/types';

export const PAGE = 100;
const SCAN = 500;
/** Maximum cached pages in LRU order. */
export const MAX_CACHED_PAGES = 50;

export class ImagePager {
  #total = signal<number | null>(null);
  #error = signal<unknown>(undefined);
  #pageSlots = new Map<number, () => void>();
  #pageUpdaters = new Map<number, Set<() => void>>();
  #bumpSeq = 0;
  #indexVersion = signal(0);
  #pages = new Map<number, DatasetImage[]>();
  #inflight = new Map<number, Promise<DatasetImage[] | undefined>>();
  #index = new Map<string, number>();
  #failed = new Set<number>();
  #stale = new Set<number>();
  #gen = 0;
  #disposed = false;
  #revision = signal(0);
  #ctrl = new AbortController();
  #pageRev = new Map<number, number>();
  #refreshed = signal(0);
  readonly maxPages: number;

  get total() { return this.#total.get(); }
  set total(v: number | null) { this.#total.set(v); }
  get error() { return this.#error.get(); }
  set error(v: unknown) { this.#error.set(v); }
  get refreshed() { return this.#refreshed.get(); }
  get revision() { return this.#revision.get(); }
  get cachedPages() { return this.#pages.size; }

  constructor(
    readonly datasetId: string,
    readonly split: Split | undefined,
    readonly cls: number | undefined,
    readonly splitStart = 0,
    maxPages = MAX_CACHED_PAGES,
  ) {
    this.maxPages = Math.max(1, maxPages);
  }

  /** Revision that image `i`'s page was loaded at. */
  revisionOf(i: number): number {
    if (i < 0) return 0;
    const p = Math.floor(i / PAGE);
    this.#trackPage(p);
    return this.#pageRev.get(p) ?? 0;
  }

  /** Cancels in-flight requests and marks the pager disposed. */
  dispose() {
    this.#disposed = true;
    this.#gen++;
    this.#ctrl.abort();
    this.#inflight.clear();
  }

  get(i: number): DatasetImage | undefined {
    if (i < 0) return undefined;
    const p = Math.floor(i / PAGE);
    this.#trackPage(p);
    if (this.#stale.has(p) && !this.#failed.has(p)) void this.#load(p);
    const page = this.#pages.get(p);
    if (page !== undefined) this.#touch(p, page);
    return page?.[i % PAGE];
  }

  /** Cached page-0 sample for aspect-ratio inference without triggering a stale reload. */
  sampleFirstPage(limit = 64): readonly DatasetImage[] | undefined {
    this.#trackPage(0);
    const page = this.#pages.get(0);
    if (!page || page.length === 0 || limit <= 0) return undefined;
    return page.length <= limit ? page : page.slice(0, limit);
  }

  indexOf(id: string): number {
    void this.#indexVersion.get();
    return this.#index.get(id) ?? -1;
  }

  /** Ensures pages covering [lo, hi) are loading, prioritizing visible pages [visLo, visHi). */
  ensure(lo: number, hi: number, visLo = lo, visHi = hi): void {
    const max = this.total ?? Infinity;
    if (this.total === null) {
      hi = Math.max(hi, 1);
      visHi = Math.max(visHi, 1);
    }
    if (lo >= hi) return;
    const a = Math.max(0, Math.floor(lo / PAGE));
    const b = Math.floor((Math.min(hi, max) - 1) / PAGE);
    if (a > b) return;
    const va = Math.max(a, Math.floor(visLo / PAGE));
    const vb = Math.min(b, Math.floor((Math.min(visHi, max) - 1) / PAGE));
    if (va <= vb) {
      for (let p = va; p <= vb; p++) void this.#load(p);
      for (let p = a; p < va; p++) void this.#load(p);
      for (let p = vb + 1; p <= b; p++) void this.#load(p);
    } else {
      for (let p = a; p <= b; p++) void this.#load(p);
    }
  }

  /** Returns the image at `i`, loading its page if needed. */
  async at(i: number): Promise<DatasetImage | undefined> {
    if (this.#disposed || i < 0 || (this.total !== null && i >= this.total)) return undefined;
    const p = Math.floor(i / PAGE);
    const gen = this.#gen;
    const loaded = await this.#load(p);
    if (this.#disposed) return undefined;
    const page = this.#pages.get(p);
    if (page !== undefined) {
      this.#touch(p, page);
      return page[i % PAGE];
    }
    return gen === this.#gen ? loaded?.[i % PAGE] : undefined;
  }

  /** Finds an image id in this filter: cached index, numeric id guess, page 0, then scan. Returns -1 if absent. */
  async find(id: string): Promise<number> {
    const freshHit = () => {
      const h = this.#index.get(id);
      return h !== undefined && this.#fresh(Math.floor(h / PAGE)) ? h : -1;
    };
    if (this.#disposed) return -1;
    const hit = this.#index.get(id);
    if (hit !== undefined) {
      if (!this.#fresh(Math.floor(hit / PAGE))) await this.#load(Math.floor(hit / PAGE));
      if (this.#disposed) return -1;
      const now = freshHit();
      if (now >= 0) return now;
    }
    const n = /(\d+)$/.exec(id);
    if (n && this.cls === undefined) {
      const guess = Number(n[1]) - this.splitStart;
      if (guess >= 0) {
        await this.at(guess).catch(() => undefined);
        if (this.#disposed) return -1;
        const g = freshHit();
        if (g >= 0) return g;
      }
    }
    if (this.total === null) {
      const initGen = this.#gen;
      await this.#load(0);
      if (this.#disposed) return -1;
      if (initGen !== this.#gen) return this.find(id);
      const hit0 = freshHit();
      if (hit0 >= 0) return hit0;
    }
    const total = this.total ?? 0;
    for (let off = 0; off < total; off += SCAN) {
      if (this.#disposed) return -1;
      const pages = Array.from({ length: SCAN / PAGE }, (_, k) => off / PAGE + k).filter((p) => p * PAGE < total);
      if (pages.every((p) => this.#fresh(p))) continue;
      const gen = this.#gen;
      const res = await hub.api.datasetImages(this.datasetId, this.#query(off, SCAN), this.#ctrl.signal).catch((e: unknown) => {
        if (this.#disposed || gen !== this.#gen) return undefined;
        throw e;
      });
      if (this.#disposed) return -1;
      if (!res || gen !== this.#gen) return this.find(id);
      const sliceOf = (p: number) => res.images.slice((p - off / PAGE) * PAGE, (p - off / PAGE + 1) * PAGE);
      const found = res.images.findIndex((im) => im.id === id);
      if (found >= 0) {
        const idx = off + found;
        this.#store(Math.floor(idx / PAGE), sliceOf(Math.floor(idx / PAGE)), res.total);
        return idx;
      }
      this.#total.set(res.total);
      for (const p of pages) {
        if (this.#pages.size >= this.maxPages) break;
        this.#store(p, sliceOf(p), res.total);
      }
    }
    return -1;
  }

  #trackPage(p: number): void {
    if (!isTracking()) return;
    let watch = this.#pageSlots.get(p);
    if (!watch) {
      let seenSeq = this.#bumpSeq;
      watch = createSubscriber((update) => {
        let set = this.#pageUpdaters.get(p);
        if (!set) this.#pageUpdaters.set(p, (set = new Set()));
        set.add(update);
        if (!this.#pageSlots.has(p)) this.#pageSlots.set(p, watch!);
        if (seenSeq !== this.#bumpSeq) {
          seenSeq = this.#bumpSeq;
          update();
        }
        return () => {
          seenSeq = this.#bumpSeq;
          set!.delete(update);
          if (set!.size === 0) this.#pageUpdaters.delete(p);
          if (this.#pageSlots.get(p) === watch) this.#pageSlots.delete(p);
        };
      });
    }
    watch();
  }

  #bumpPage(p: number): void {
    this.#bumpSeq++;
    const set = this.#pageUpdaters.get(p);
    if (set) for (const update of [...set]) update();
  }

  #touch(p: number, images: DatasetImage[]): void {
    this.#pages.delete(p);
    this.#pages.set(p, images);
  }

  #dropIndex(p: number, images?: readonly DatasetImage[]) {
    if (!images) return;
    for (let k = 0; k < images.length; k++) {
      if (this.#index.get(images[k]!.id) === p * PAGE + k) this.#index.delete(images[k]!.id);
    }
  }

  #evict(keep?: number): void {
    while (this.#pages.size > this.maxPages) {
      let oldest: number | undefined;
      let fallback: number | undefined;
      for (const p of this.#pages.keys()) {
        if (p === keep) continue;
        if (!this.#pageUpdaters.has(p)) {
          oldest = p;
          break;
        }
        fallback ??= p;
      }
      oldest ??= fallback;
      if (oldest === undefined) break;
      const dropped = this.#pages.get(oldest);
      this.#pages.delete(oldest);
      this.#stale.delete(oldest);
      this.#pageRev.delete(oldest);
      this.#dropIndex(oldest, dropped);
      if (this.#pageUpdaters.has(oldest)) this.#bumpPage(oldest);
    }
  }

  #query = (offset: number, limit: number) => ({ split: this.split, class: this.cls, offset, limit });
  #fresh = (p: number) => this.#pages.has(p) && !this.#stale.has(p);

  #store(p: number, images: DatasetImage[], total: number) {
    if (this.#fresh(p)) return;
    const was = this.#stale.has(p);
    this.#dropIndex(p, this.#pages.get(p));
    this.#stale.delete(p);
    this.#pageRev.set(p, this.#gen);
    this.#touch(p, images);
    for (let k = 0; k < images.length; k++) this.#index.set(images[k]!.id, p * PAGE + k);
    this.#evict(p);
    batch(() => {
      this.#total.set(total);
      this.#bumpPage(p);
      this.#indexVersion.set((v) => v + 1);
      if (was) this.#refreshed.set((n) => n + 1);
    });
  }

  #load(p: number): Promise<DatasetImage[] | undefined> {
    if (this.#disposed) return Promise.resolve(undefined);
    if (this.#fresh(p)) {
      const page = this.#pages.get(p)!;
      this.#touch(p, page);
      return Promise.resolve(page);
    }
    const pending = this.#inflight.get(p);
    if (pending) return pending;
    const gen = this.#gen;
    const req = hub.api
      .datasetImages(this.datasetId, this.#query(p * PAGE, PAGE), this.#ctrl.signal)
      .then(
        (res) => {
          if (this.#disposed || gen !== this.#gen) return undefined;
          this.#failed.delete(p);
          if (this.#failed.size === 0) this.#error.set(undefined);
          this.#store(p, res.images, res.total);
          return res.images;
        },
        (e: unknown) => {
          if (this.#disposed || gen !== this.#gen || (e instanceof DOMException && e.name === 'AbortError')) return undefined;
          this.#failed.add(p);
          this.#error.set(e);
          return undefined;
        },
      )
      .finally(() => {
        if (this.#inflight.get(p) === req) this.#inflight.delete(p);
      });
    this.#inflight.set(p, req);
    return req;
  }

  /** Marks cached/observed pages stale after an on-disk dataset change and aborts stale reads. */
  reload() {
    this.#gen++;
    this.#ctrl.abort();
    this.#ctrl = new AbortController();
    for (const src of [this.#inflight.keys(), this.#pages.keys(), this.#failed, this.#pageUpdaters.keys()]) {
      for (const p of src) this.#stale.add(p);
    }
    this.#inflight.clear();
    this.#failed.clear();
    if (!this.total) void this.#load(0);
    batch(() => {
      this.#error.set(undefined);
      this.#revision.set(this.#gen);
      this.#indexVersion.set((v) => v + 1);
      for (const p of this.#stale) this.#bumpPage(p);
    });
  }

  /** Clears the error and retries failed pages (or page 0 when empty). */
  retry() {
    this.#error.set(undefined);
    const pages = this.#failed.size ? [...this.#failed] : [0];
    this.#failed.clear();
    for (const p of pages) void this.#load(p);
  }
}
