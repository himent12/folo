// Sequential ink ramp for the robustness heat table (keeps >= 4.5:1 label contrast).
export const LOST_FULL = 0.6;
const RAMP = { dark: { from: 0.1, end: 0.9 }, light: { from: 0.07, end: 0.9 } } as const;
const FLIP = { dark: 0.5, light: 0.52 } as const;

export function heatShare(kept: number, theme: 'dark' | 'light'): number {
  const lost = 1 - Math.min(1, Math.max(0, kept));
  if (lost < 0.005) return 0;
  const r = RAMP[theme];
  return r.from + Math.min(1, lost / LOST_FULL) * (r.end - r.from);
}

export const heatLabelHigh = (kept: number, theme: 'dark' | 'light') => heatShare(kept, theme) > FLIP[theme];
