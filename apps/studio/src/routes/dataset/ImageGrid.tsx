/** Per-page LRU-cached dataset `ImagePager` and virtualised thumbnail `ImageGrid`. */
import { batch, computed, createSubscriber, css, effect, isTracking, onCleanup, signal, untrack } from 'fw';
import { hub } from '$lib/api/index';
import type { DatasetImage as ImageInfo, Split } from '$lib/api/types';
import DatasetImage from '$lib/detect/DatasetImage';
import { count } from '$lib/format';
import TileGrid, { dominantAspect, type Density } from '$lib/ui/TileGrid';
import { stem } from './health';

export const PAGE = 100, MAX_CACHED_PAGES = 50;
const SCAN = 500;

export class ImagePager {
  #total = signal<number | null>(null);
  #error = signal<unknown>(undefined);
  #pageSlots = new Map<number, () => void>();
  #pageUpdaters = new Map<number, Set<() => void>>();
  #bumpSeq = 0;
  #indexVersion = signal(0);
  #pages = new Map<number, ImageInfo[]>();
  #inflight = new Map<number, Promise<ImageInfo[] | undefined>>();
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

  constructor(readonly datasetId: string, readonly split: Split | undefined, readonly cls: number | undefined, readonly splitStart = 0, maxPages = MAX_CACHED_PAGES) { this.maxPages = Math.max(1, maxPages); }
  /** Revision that image `i`'s page was loaded at. */
  revisionOf(i: number): number { if (i < 0) return 0; const p = Math.floor(i / PAGE); this.#trackPage(p); return this.#pageRev.get(p) ?? 0; }
  dispose() { this.#disposed = true; this.#gen++; this.#ctrl.abort(); this.#inflight.clear(); }

  get(i: number): ImageInfo | undefined {
    if (i < 0) return undefined;
    const p = Math.floor(i / PAGE); this.#trackPage(p);
    if (this.#stale.has(p) && !this.#failed.has(p)) void this.#load(p);
    const page = this.#pages.get(p);
    if (page !== undefined) this.#touch(p, page);
    return page?.[i % PAGE];
  }
  /** Cached page-0 sample for aspect-ratio inference without triggering a stale reload. */
  sampleFirstPage(limit = 64): readonly ImageInfo[] | undefined {
    this.#trackPage(0); const page = this.#pages.get(0);
    return !page?.length || limit <= 0 ? undefined : page.length <= limit ? page : page.slice(0, limit);
  }
  indexOf(id: string): number { void this.#indexVersion.get(); return this.#index.get(id) ?? -1; }

  /** Ensures pages covering [lo, hi) are loading, prioritizing visible pages [visLo, visHi). */
  ensure(lo: number, hi: number, visLo = lo, visHi = hi): void {
    const max = this.total ?? Infinity;
    if (this.total === null) { hi = Math.max(hi, 1); visHi = Math.max(visHi, 1); }
    const a = Math.max(0, Math.floor(lo / PAGE)), b = Math.floor((Math.min(hi, max) - 1) / PAGE);
    if (lo >= hi || a > b) return;
    const va = Math.max(a, Math.floor(visLo / PAGE)), vb = Math.min(b, Math.floor((Math.min(visHi, max) - 1) / PAGE));
    if (va <= vb) { for (let p = va; p <= vb; p++) void this.#load(p); for (let p = a; p < va; p++) void this.#load(p); for (let p = vb + 1; p <= b; p++) void this.#load(p); }
    else for (let p = a; p <= b; p++) void this.#load(p);
  }

  /** Returns the image at `i`, loading its page if needed. */
  async at(i: number): Promise<ImageInfo | undefined> {
    if (this.#disposed || i < 0 || (this.total !== null && i >= this.total)) return undefined;
    const p = Math.floor(i / PAGE), gen = this.#gen, loaded = await this.#load(p);
    if (this.#disposed) return undefined;
    const page = this.#pages.get(p);
    if (page !== undefined) { this.#touch(p, page); return page[i % PAGE]; }
    return gen === this.#gen ? loaded?.[i % PAGE] : undefined;
  }

  /** Finds an image in this filter. Returns -1 if absent or cancelled, rejects on a failed lookup. */
  async find(id: string, signal?: AbortSignal): Promise<number> {
    const stopped = () => this.#disposed || signal?.aborted;
    const freshHit = () => { const h = this.#index.get(id); return h !== undefined && this.#fresh(Math.floor(h / PAGE)) ? h : -1; };
    if (stopped()) return -1;
    const hit = this.#index.get(id);
    if (hit !== undefined) {
      if (!this.#fresh(Math.floor(hit / PAGE))) await this.#load(Math.floor(hit / PAGE));
      if (stopped()) return -1;
      const now = freshHit(); if (now >= 0) return now;
    }
    const n = /(\d+)$/.exec(id);
    if (n && this.cls === undefined) {
      const guess = Number(n[1]) - this.splitStart;
      if (guess >= 0) { await this.at(guess).catch(() => undefined); if (stopped()) return -1; const g = freshHit(); if (g >= 0) return g; }
    }
    if (this.total === null) {
      const initGen = this.#gen; await this.#load(0);
      if (stopped()) return -1;
      if (initGen !== this.#gen) return this.find(id, signal);
      // A failed grid read leaves the count unknown. Only a successful read can prove absence.
      if (this.total === null) throw this.error;
      const hit0 = freshHit(); if (hit0 >= 0) return hit0;
    }
    // The grid shares page loads. Only the scan belongs to this lookup.
    const scan = signal ? AbortSignal.any([this.#ctrl.signal, signal]) : this.#ctrl.signal, total = this.total;
    for (let off = 0; off < total; off += SCAN) {
      const pages = Array.from({ length: SCAN / PAGE }, (_, k) => off / PAGE + k).filter((p) => p * PAGE < total);
      if (pages.every((p) => this.#fresh(p))) continue;
      const gen = this.#gen;
      const res = await hub.api.datasetImages(this.datasetId, this.#query(off, SCAN), scan).catch((e: unknown) => { if (stopped() || gen !== this.#gen) return undefined; throw e; });
      if (stopped()) return -1;
      if (!res || gen !== this.#gen) return this.find(id, signal);
      const sliceOf = (p: number) => res.images.slice((p - off / PAGE) * PAGE, (p - off / PAGE + 1) * PAGE);
      const found = res.images.findIndex((im) => im.id === id);
      if (found >= 0) { const idx = off + found; this.#store(Math.floor(idx / PAGE), sliceOf(Math.floor(idx / PAGE)), res.total); return idx; }
      this.#total.set(res.total);
      for (const p of pages) { if (this.#pages.size >= this.maxPages) break; this.#store(p, sliceOf(p), res.total); }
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
        set.add(update); if (!this.#pageSlots.has(p)) this.#pageSlots.set(p, watch!);
        if (seenSeq !== this.#bumpSeq) { seenSeq = this.#bumpSeq; update(); }
        return () => {
          seenSeq = this.#bumpSeq; set!.delete(update);
          if (!set!.size) this.#pageUpdaters.delete(p);
          if (this.#pageSlots.get(p) === watch) this.#pageSlots.delete(p);
        };
      });
    }
    watch();
  }

  #bumpPage(p: number): void { this.#bumpSeq++; const set = this.#pageUpdaters.get(p); if (set) for (const update of [...set]) update(); }
  #touch(p: number, images: ImageInfo[]): void { this.#pages.delete(p); this.#pages.set(p, images); }
  #dropIndex(p: number, images?: readonly ImageInfo[]) { if (images) for (let k = 0; k < images.length; k++) if (this.#index.get(images[k]!.id) === p * PAGE + k) this.#index.delete(images[k]!.id); }
  #evict(keep?: number): void {
    while (this.#pages.size > this.maxPages) {
      let oldest: number | undefined, fallback: number | undefined;
      for (const p of this.#pages.keys()) { if (p === keep) continue; if (!this.#pageUpdaters.has(p)) { oldest = p; break; } fallback ??= p; }
      oldest ??= fallback;
      if (oldest === undefined) break;
      const dropped = this.#pages.get(oldest);
      this.#pages.delete(oldest); this.#stale.delete(oldest); this.#pageRev.delete(oldest); this.#dropIndex(oldest, dropped);
      if (this.#pageUpdaters.has(oldest)) this.#bumpPage(oldest);
    }
  }

  #query = (offset: number, limit: number) => ({ split: this.split, class: this.cls, offset, limit });
  #fresh = (p: number) => this.#pages.has(p) && !this.#stale.has(p);

  #store(p: number, images: ImageInfo[], total: number) {
    if (this.#fresh(p)) return;
    const was = this.#stale.has(p);
    this.#dropIndex(p, this.#pages.get(p)); this.#stale.delete(p); this.#pageRev.set(p, this.#gen); this.#touch(p, images);
    for (let k = 0; k < images.length; k++) this.#index.set(images[k]!.id, p * PAGE + k);
    this.#evict(p);
    batch(() => { this.#total.set(total); this.#bumpPage(p); this.#indexVersion.set((v) => v + 1); if (was) this.#refreshed.set((n) => n + 1); });
  }

  #load(p: number): Promise<ImageInfo[] | undefined> {
    if (this.#disposed) return Promise.resolve(undefined);
    if (this.#fresh(p)) { const page = this.#pages.get(p)!; this.#touch(p, page); return Promise.resolve(page); }
    const pending = this.#inflight.get(p);
    if (pending) return pending;
    const gen = this.#gen;
    const req = hub.api.datasetImages(this.datasetId, this.#query(p * PAGE, PAGE), this.#ctrl.signal).then(
      (res) => { if (this.#disposed || gen !== this.#gen) return undefined; this.#failed.delete(p); if (!this.#failed.size) this.#error.set(undefined); this.#store(p, res.images, res.total); return res.images; },
      (e: unknown) => { if (this.#disposed || gen !== this.#gen || (e instanceof DOMException && e.name === 'AbortError')) return undefined; this.#failed.add(p); this.#error.set(e); return undefined; },
    ).finally(() => { if (this.#inflight.get(p) === req) this.#inflight.delete(p); });
    this.#inflight.set(p, req);
    return req;
  }

  reload() {
    this.#gen++; this.#ctrl.abort(); this.#ctrl = new AbortController();
    for (const src of [this.#inflight.keys(), this.#pages.keys(), this.#failed, this.#pageUpdaters.keys()]) for (const p of src) this.#stale.add(p);
    this.#inflight.clear(); this.#failed.clear();
    if (!this.total) void this.#load(0);
    batch(() => { this.#error.set(undefined); this.#revision.set(this.#gen); this.#indexVersion.set((v) => v + 1); for (const p of this.#stale) this.#bumpPage(p); });
  }

  retry() { this.#error.set(undefined); const pages = this.#failed.size ? [...this.#failed] : [0]; this.#failed.clear(); for (const p of pages) void this.#load(p); }
}

const NO_BOXES: never[] = [];

/**
 * Collects callbacks for the next animation frame and runs them in one frame callback, so the tiles they mount share one
 * flush and, as nothing else writes between, one layout. A frame request per tile forces a layout per tile. A new `seq`
 * (a scroll step) starts a new batch behind the frame requests made before it, as the grid's own measurement must run
 * first.
 */
export function frameBatch() {
  let open: { seq: number; fns: Set<() => void>; id: number; fired: boolean } | null = null;
  return (seq: number, fn: () => void): (() => void) => {
    if (open?.seq !== seq) {
      const next = { seq, fns: new Set<() => void>(), id: 0, fired: false };
      next.id = requestAnimationFrame(() => {
        next.fired = true;
        if (open === next) open = null;
        try { for (const f of next.fns) f(); } finally { next.fns.clear(); }
      });
      open = next;
    }
    const batch = open;
    batch.fns.add(fn);
    return () => {
      if (!batch.fns.delete(fn) || batch.fns.size || batch.fired) return;
      cancelAnimationFrame(batch.id);
      if (open === batch) open = null;
    };
  };
}

export default function ImageGrid(props: {
  pager: ImagePager; classes: readonly string[]; density: Density; boxes: boolean;
  only: ReadonlySet<number> | null; onopen: (index: number, id: string) => void; reveal?: { i: number } | null;
}) {
  let lastAspect = 4 / 3, openSeq = 0;
  onCleanup(() => openSeq++);
  const aspect = computed(() => { const s = props.pager.sampleFirstPage(64); if (s) lastAspect = dominantAspect(s); return lastAspect; });
  const label = (i: number) => { const img = props.pager.get(i); return img ? `${stem(img.file)}, ${img.split}, ${count(img.boxes.length, 'box')}` : 'Loading image'; };
  const open = (i: number) => {
    const seq = ++openSeq, img = props.pager.get(i);
    if (img) props.onopen(i, img.id);
    else void props.pager.at(i).then((loaded) => loaded && seq === openSeq && props.onopen(i, loaded.id));
  };

  const nextFrame = frameBatch();
  const tile = (i: () => number, inView: () => boolean, scrollSeq: () => number) => {
    const img = computed(() => props.pager.get(i())), initImg = untrack(() => img.get()), initOn = untrack(inView) && !!initImg;
    let readyKey = initOn ? `${initImg.id}:${untrack(() => props.pager.revisionOf(i()))}` : '', last: ImageInfo | undefined;
    const ready = signal(initOn);
    effect(() => {
      const cur = img.get();
      if (!cur) { readyKey = ''; ready.set(false); return; }
      const key = `${cur.id}:${props.pager.revisionOf(i())}`;
      if (inView() || typeof requestAnimationFrame === 'undefined') { readyKey = key; ready.set(true); return; }
      if (readyKey === key && ready.peek()) return;
      const seq = scrollSeq(); ready.set(false);
      return nextFrame(seq, () => { if (untrack(scrollSeq) === seq) { readyKey = key; ready.set(true); } });
    });
    const im = () => (last = img.get() ?? last)!;
    return (
      <>
        {img.get() && ready.get() ? (
          <span class="tile" class:bare={im().boxes.length === 0}>
            <DatasetImage datasetId={props.pager.datasetId} imageId={im().id} rev={props.pager.revisionOf(i())}
              width={im().width} height={im().height} thumb={256} priority={inView() ? 'high' : 'low'}
              boxes={props.boxes ? im().boxes : NO_BOXES} classes={props.classes} only={props.only} compact fit="contain" alt="" />
            {props.density !== 's' ? <span class="meta"><span class="file mono truncate">{stem(im().file)}</span><span class="n num">{im().boxes.length}</span></span> : null}
          </span>
        ) : <span class="ph" class:still={!!props.pager.error}></span>}
      </>
    );
  };

  return (
    <TileGrid total={props.pager.total ?? 0} density={props.density} aspect={aspect.get()} label={label}
      onopen={open} onrange={(lo, hi, visLo, visHi) => props.pager.ensure(lo, hi, visLo, visHi)} toolbar=".ds-toolbar" directional reveal={props.reveal} tile={tile} />
  );
}

css`
  .tile, .ph { position: absolute; inset: 0; }
  .meta { position: absolute; left: 4px; right: 4px; bottom: 4px; display: flex; align-items: center; justify-content: space-between; gap: var(--space-1); pointer-events: none; opacity: 0; transform: translateY(2px); transition: opacity var(--dur-fast) var(--ease-standard), transform var(--dur-fast) var(--ease-standard); }
  .meta > span { height: 18px; display: inline-flex; align-items: center; padding: 0 4px; border-radius: var(--radius-xs); background: var(--bg-scrim); color: var(--text-primary); font-size: var(--type-micro-size); /* small: image chip (the thumbnail's box count) */ backdrop-filter: blur(4px); }
  :global([data-theme='light']) .meta > span { background: color-mix(in srgb, var(--bg-overlay) 88%, transparent); color: var(--text-primary); }
  :global(.cell:hover) .meta, :global(.cell:focus-visible) .meta, .tile.bare .meta { opacity: 1; transform: none; }
  :global(.cell:not(:hover, :focus-visible)) .tile.bare .meta .file { visibility: hidden; }
  .ph { background: linear-gradient(90deg, transparent, var(--bg-hover), transparent); background-size: 200% 100%; animation: shimmer 1.4s linear 6; }
  .ph.still { animation: none; }
  @keyframes shimmer { from { background-position: 100% 0; } to { background-position: -100% 0; } }
`;
