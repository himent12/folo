// Cursor-tracked append log for live step/epoch/log lists so consumers process only incremental additions and trims.

/** Reader position in an `AppendLog`. */
export interface LogCursor {
  readonly gen: number;
  readonly start: number;
  readonly end: number;
}

/** Incremental delta returned by `AppendLog.read(cursor)`. */
export interface LogRead<T> {
  reset: boolean;
  added: readonly T[];
  dropped: number;
  cursor: LogCursor;
}

/** Append-mostly array with generation tracking and front-trim accounting. */
export class AppendLog<T> {
  #items: T[] = [];
  #gen = 0;
  #start = 0;

  get items(): T[] { return this.#items; }
  get length(): number { return this.#items.length; }
  get gen(): number { return this.#gen; }

  push(...items: T[]): void { this.#items.push(...items); }

  /** Replaces the list (preserving identity as an append if `next` starts with the exact current elements). */
  replace(next: T[]): void {
    const cur = this.#items;
    if (next === cur) return;
    let prefix = next.length >= cur.length;
    for (let i = 0; prefix && i < cur.length; i++) if (next[i] !== cur[i]) prefix = false;
    if (prefix) {
      for (let i = cur.length; i < next.length; i++) cur.push(next[i] as T);
      return;
    }
    this.#items = next;
    this.#gen++;
    this.#start = 0;
  }

  /** Drops up to `n` oldest items and returns the count removed. */
  trimFront(n: number): number {
    const drop = Math.min(n, this.#items.length);
    if (!(drop > 0)) return 0;
    this.#items.splice(0, drop);
    this.#start += drop;
    return drop;
  }

  /** Trims oldest items back to `cap` once length exceeds `cap + batch - 1`. */
  trimTo(cap: number, batch = 1): number {
    const over = this.#items.length - cap;
    return over <= 0 || over < batch ? 0 : this.trimFront(over);
  }

  /** Returns items added and dropped since `cursor` (or a full reset when null/stale). */
  read(cursor: LogCursor | null | undefined): LogRead<T> {
    const items = this.#items;
    const start = this.#start;
    const next: LogCursor = { gen: this.#gen, start, end: start + items.length };
    if (!cursor || cursor.gen !== this.#gen || cursor.end < start) return { reset: true, added: items.slice(), dropped: 0, cursor: next };
    return { reset: false, added: items.slice(cursor.end - start), dropped: start - cursor.start, cursor: next };
  }
}
