// Seed parsing, arrow-stepping, and safe-integer (> 2^53 - 1) handling shared across forms and run copies.
import { num } from './format';

export const MAX_SEED = Number.MAX_SAFE_INTEGER;
const MAX_LABEL = num(MAX_SEED);

export function parseSeed(text: string): number | null {
  const t = text.trim();
  if (!/^\d+$/.test(t)) return null;
  const v = Number(t);
  return Number.isSafeInteger(v) ? v : null;
}

export const seedArrows = (seed: { get(): string; set(v: string): void }) => (e: KeyboardEvent) => {
  const by = e.key === 'ArrowUp' ? 1 : e.key === 'ArrowDown' ? -1 : 0, v = parseSeed(seed.get());
  if (!by || v === null || e.altKey || e.ctrlKey || e.metaKey) return;
  e.preventDefault();
  seed.set(String(Math.min(MAX_SEED, Math.max(0, v + by))));
};

export const seedError = (text: string): string | null => (parseSeed(text) === null ? `A whole number from 0 to ${MAX_LABEL}.` : null);
export const exactSeed = (v: number) => Number.isSafeInteger(v) && v >= 0;

export function withoutInexactSeed<T extends { seed?: number }>(c: T): T {
  if (c.seed === undefined || exactSeed(c.seed)) return c;
  const { seed: _, ...rest } = c;
  return rest as T;
}

export const OVER_SEED = `Over ${MAX_LABEL}`;
export const COPIED_SEED_ERROR = `The copied run's seed is over ${MAX_LABEL}, more than Studio holds exactly. Enter a seed.`;
export const SEED_LEFT_OUT = `Its seed is left out: it is over ${MAX_LABEL}, more than Studio can copy exactly.`;
