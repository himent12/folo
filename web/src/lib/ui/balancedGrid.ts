// Balanced card grid action (`use:balanced`) setting `--cols` so the last row never leaves an orphan card.

/** Widest column count up to `max` for `n` items whose last row does not leave a single orphan. */
export function balancedColumns(n: number, max: number): number {
  for (let c = Math.max(1, Math.min(n, Math.floor(max))); c > 1; c--) if (n % c !== 1) return c;
  return 1;
}

/** Number of columns of at least `min` px fitting in `width` with `gap` between them. */
export const fitColumns = (width: number, min: number, gap: number): number => Math.max(1, Math.floor((width + gap) / (min + gap)));

export interface BalancedOptions {
  /** Number of grid items. */
  n: number;
  /** Minimum column width (px). */
  min: number;
  /** Column gap (px, default 16). */
  gap?: number;
  /** Maximum column count cap. */
  max?: number;
}

/** Action (`use:balanced`) computing `--cols` on resize. */
export function balanced(node: HTMLElement, opts: BalancedOptions) {
  let o = opts;
  const apply = () => node.style.setProperty('--cols', String(balancedColumns(o.n, Math.min(fitColumns(node.clientWidth, o.min, o.gap ?? 16), o.max ?? Infinity))));
  const ro = typeof ResizeObserver === 'undefined' ? null : new ResizeObserver(apply);
  ro?.observe(node);
  apply();
  return {
    update(next: BalancedOptions) { o = next; apply(); },
    destroy() { ro?.disconnect(); },
  };
}
