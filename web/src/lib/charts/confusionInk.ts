// Confusion-matrix cell luminance ramp, label contrast flip, and percentage formatting.

/** Row-share thresholds for the stepped floor (<1%, 1–5%, 5–10%) before the linear ramp from 10%. */
export const FLOOR = [0.01, 0.05, 0.1] as const;
/** Ink mix share per floor step and linear range (`from` at 10% to `end` at 100%). */
export const RAMP = {
  dark: { steps: [0.2, 0.3, 0.4], from: 0.48, end: 0.94 },
  light: { steps: [0.12, 0.2, 0.28], from: 0.36, end: 0.94 },
} as const;
/** Ink share above which cell labels flip to the high-ramp contrast ink. */
export const CONFUSION_FLIP = { dark: 0.5, light: 0.52 } as const;

/** Ink share mixed into the panel for row share `v`; 0 for empty cells. */
export function rampShare(v: number, theme: 'dark' | 'light'): number {
  if (!(v > 0)) return 0;
  const r = RAMP[theme];
  if (v < FLOOR[0]) return r.steps[0];
  if (v < FLOOR[1]) return r.steps[1];
  if (v < FLOOR[2]) return r.steps[2];
  return r.from + ((Math.min(1, v) - FLOOR[2]) / (1 - FLOOR[2])) * (r.end - r.from);
}

/** Whether a cell of share `v` uses the high-ramp label ink. */
export const labelHigh = (v: number, theme: 'dark' | 'light') => rampShare(v, theme) > CONFUSION_FLIP[theme];

/** Whole percentage text for a row share ("<1" below 0.5%, "" for 0; callers append "%"). */
export const sharePct = (v: number): string => (!(v > 0) ? '' : v < 0.005 ? '<1' : String(Math.max(1, Math.round(v * 100))));
