// Maps 3:1 series mark tokens (`--chart-N`, `--chart-fill-N`) to 4.5:1 text ink (`--chart-text-N`).

const SERIES = /^var\(--chart-(?:fill-)?([1-6])\)$/;

/** Returns `--chart-text-N` for a series colour token, or `color` unchanged. */
export const seriesText = (color: string): string => {
  const m = SERIES.exec(color.trim());
  return m ? `var(--chart-text-${m[1]})` : color;
};
