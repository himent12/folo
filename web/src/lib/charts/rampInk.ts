// Text on color-mix(in oklab, text.primary <share>, bg.panel). As in Desktop's confusion_ink.rs,
// use black or white, whichever contrasts more. A fixed share cannot cover every theme.
import type { BuiltinTheme } from '$lib/design/tokens';

function cubeRoots(hex: string) {
  const channel = (i: number) => {
    const v = Number.parseInt(hex.slice(i, i + 2), 16) / 255;
    return v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4;
  };
  const r = channel(1), g = channel(3), b = channel(5);
  return [
    Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b),
    Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b),
    Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b),
  ] as const;
}

/** Share where the ramp changes label ink. Compute once per palette, outside the loop over cells. */
export function rampFlip({ color, mode }: Pick<BuiltinTheme, 'color' | 'mode'>): number {
  const a = cubeRoots(color.bg.panel), b = cubeRoots(color.text.primary);
  // The last OKLab transform is linear, so mixing the cube roots of LMS gives the same result.
  const mix = (i: 0 | 1 | 2, t: number) => (a[i] + t * (b[i] - a[i])) ** 3;
  const clamp = (v: number) => Math.min(1, Math.max(0, v));
  const crossover = Math.sqrt(1.05 * 0.05) - 0.05;
  let low = 0, high = 1;
  for (let i = 0; i < 16; i++) {
    const t = (low + high) / 2;
    const l = mix(0, t), m = mix(1, t), s = mix(2, t);
    const r = clamp(4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s);
    const g = clamp(-1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s);
    const blue = clamp(-0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s);
    const luminance = 0.2126 * r + 0.7152 * g + 0.0722 * blue;
    if ((luminance < crossover) === (mode === 'dark')) low = t;
    else high = t;
  }
  return (low + high) / 2;
}
