// Seeded randomness: pure functions of ids, indices, and seeds (shared by the mock and RunNew preview).

/** mulberry32 PRNG. */
export function rng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** FNV-1a hash of a string. */
export function hash(s: string): number {
  let h = 0x811c9dc5;
  for (let i = 0; i < s.length; i++) h = Math.imul(h ^ s.charCodeAt(i), 0x01000193);
  return h >>> 0;
}

/** Byte-content fingerprint (length + two FNV-1a hashes). */
export function hashBytes(b: Uint8Array): string {
  let [h1, h2] = [0x811c9dc5, 0x050c5d1f];
  for (let i = 0; i < b.length; i++) {
    h1 = Math.imul(h1 ^ b[i]!, 0x01000193);
    h2 = Math.imul(h2 ^ b[i]!, 0x01000193) ^ (h2 >>> 13);
  }
  return `${b.length}:${(h1 >>> 0).toString(16)}:${(h2 >>> 0).toString(16)}`;
}

export const range = (r: () => number, lo: number, hi: number) => lo + (hi - lo) * r();
export const gauss = (r: () => number) => r() + r() + r() + r() - 2;

export function weighted(r: () => number, weights: readonly number[]): number {
  let x = r() * weights.reduce((a, b) => a + b, 0);
  for (let i = 0; i < weights.length; i++) if ((x -= weights[i] ?? 0) <= 0) return i;
  return weights.length - 1;
}

export function smoothNoise(seed: number, x: number): number {
  const i = Math.floor(x);
  const f = x - i;
  const a = rng(seed + i * 7919)() * 2 - 1;
  const b = rng(seed + (i + 1) * 7919)() * 2 - 1;
  return a + (b - a) * f * f * (3 - 2 * f);
}
