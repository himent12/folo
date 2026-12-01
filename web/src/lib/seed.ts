// Seed parsing, arrow-stepping, and safe-integer (> 2^53 - 1) handling shared across forms and run copies.
import { num } from './format';

/** The largest seed Studio holds exactly: 9,007,199,254,740,991. */
export const MAX_SEED = Number.MAX_SAFE_INTEGER;

/** Parses a strict non-negative integer seed within `0..MAX_SEED` (digits only; no signs, decimals, exponents, or separators). */
export function parseSeed(text: string): number | null {
  const t = text.trim();
  if (!/^\d+$/.test(t)) return null;
  const v = Number(t);
  return Number.isSafeInteger(v) ? v : null;
}

/** Keyboard handler stepping a valid seed field by ±1 on ArrowUp/ArrowDown within `0..MAX_SEED`. */
export function seedArrows(seed: { get(): string; set(v: string): void }) {
  return (e: KeyboardEvent) => {
    const by = e.key === 'ArrowUp' ? 1 : e.key === 'ArrowDown' ? -1 : 0;
    const v = parseSeed(seed.get());
    if (!by || v === null || e.altKey || e.ctrlKey || e.metaKey) return;
    e.preventDefault();
    seed.set(String(Math.min(MAX_SEED, Math.max(0, v + by))));
  };
}

/** Validation message for a seed field, or null when valid. */
export const seedError = (text: string): string | null => (parseSeed(text) === null ? `A whole number from 0 to ${num(MAX_SEED)}.` : null);

/** Whether a server-supplied seed is exact in JS (`0..MAX_SEED`, not rounded). */
export const exactSeed = (v: number) => Number.isSafeInteger(v) && v >= 0;

/** Returns `c` with `seed` omitted when it is not an exact JS safe integer. */
export function withoutInexactSeed<T extends { seed?: number }>(c: T): T {
  if (c.seed === undefined || exactSeed(c.seed)) return c;
  const { seed: _, ...rest } = c;
  return rest as T;
}

/** Display string for a seed exceeding `MAX_SEED`. */
export const OVER_SEED = `Over ${num(MAX_SEED)}`;

/** Error shown in New run when copying a run whose seed exceeds `MAX_SEED`. */
export const COPIED_SEED_ERROR = `The copied run's seed is over ${num(MAX_SEED)}, more than Studio holds exactly. Enter a seed.`;

/** Note shown when Copy JSON omits a seed exceeding `MAX_SEED`. */
export const SEED_LEFT_OUT = `Its seed is left out: it is over ${num(MAX_SEED)}, more than Studio can copy exactly.`;
