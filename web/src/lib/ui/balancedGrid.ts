// Balanced card grid action (`use:balanced`) setting `--cols` so the last row never leaves an orphan card.
export function balancedColumns(n: number, max: number): number {
  for (let c = Math.max(1, Math.min(n, Math.floor(max))); c > 1; c--) if (n % c !== 1) return c;
  return 1;
}

export const fitColumns = (width: number, min: number, gap: number): number => Math.max(1, Math.floor((width + gap) / (min + gap)));
export interface BalancedOptions { n: number; min: number; gap?: number; max?: number; }

export function balanced(node: HTMLElement, opts: BalancedOptions) {
  let o = opts;
  const apply = () => node.style.setProperty('--cols', String(balancedColumns(o.n, Math.min(fitColumns(node.clientWidth, o.min, o.gap ?? 16), o.max ?? Infinity))));
  const ro = typeof ResizeObserver === 'undefined' ? null : new ResizeObserver(apply);
  ro?.observe(node); apply();
  return { update(next: BalancedOptions) { o = next; apply(); }, destroy() { ro?.disconnect(); } };
}
