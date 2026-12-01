// Run timestamps: exact local tooltip string and ticking clock signal for relative times.
import { effect, signal } from 'fw';

/** Formats an ISO timestamp in local 24h time for tooltips, or undefined if invalid. */
export function exactTime(iso: string | null | undefined): string | undefined {
  if (!iso) return undefined;
  const d = new Date(iso);
  return Number.isNaN(d.getTime())
    ? undefined
    : d.toLocaleString('en-US', { year: 'numeric', month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: false });
}

/** Reactive epoch-ms clock ticking every `every` ms while mounted. */
export function tickingNow(every = 30_000) {
  const now = signal(Date.now());
  effect(() => {
    const t = setInterval(() => now.set(Date.now()), every);
    return () => clearInterval(t);
  });
  return now;
}
