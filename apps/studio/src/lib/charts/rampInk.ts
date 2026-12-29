// Text on color-mix(in oklab, text.primary <share>, bg.panel), choosing black or white by luminance crossover.
import type { BuiltinTheme } from '$lib/design/tokens';

function cubeRoots(hex: string) {
  const ch = (i: number) => { const v = Number.parseInt(hex.slice(i, i + 2), 16) / 255; return v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; };
  const r = ch(1), g = ch(3), b = ch(5);
  return [
    Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b),
    Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b),
    Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b),
  ] as const;
}

/** Share where the ramp changes label ink. Compute once per palette, outside the loop over cells. */
export function rampFlip({ color, mode }: Pick<BuiltinTheme, 'color' | 'mode'>): number {
  const a = cubeRoots(color.bg.panel), b = cubeRoots(color.text.primary);
  const mix = (i: 0 | 1 | 2, t: number) => (a[i] + t * (b[i] - a[i])) ** 3;
  const clamp = (v: number) => Math.min(1, Math.max(0, v)), crossover = Math.sqrt(1.05 * 0.05) - 0.05;
  let lo = 0, hi = 1;
  for (let i = 0; i < 16; i++) {
    const t = (lo + hi) / 2, l = mix(0, t), m = mix(1, t), s = mix(2, t);
    const lum = 0.2126 * clamp(4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s)
      + 0.7152 * clamp(-1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s)
      + 0.0722 * clamp(-0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s);
    if ((lum < crossover) === (mode === 'dark')) lo = t; else hi = t;
  }
  return (lo + hi) / 2;
}
