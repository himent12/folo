// Line-end mark shapes, ink rules, and best-marker merge distance.

export type EndKind = 'live' | 'stopped' | 'failed' | undefined;
/** Clear edge-to-edge space (px) below which a best ring merges around its line's end mark. */
export const MERGE_PX = 2;
/** Outer radius of the best-epoch ring (px). */
export const BEST_R = 5.25;
/** Extra radius (px) of a live run's filled lime dot over the 3 px end dot. */
export const LIVE_GROW = 1;
/** Live run end-dot ink. */
export const LIVE_INK = 'var(--accent-line)';

export interface EndAt {
  id: string;
  end: EndKind;
  x: number;
  y: number;
  r: number;
}

/** For each marker (px), returns the nearest end-mark id within `within` px edge-to-edge, else null. */
export function mergedEnds(markers: readonly { x: number; y: number }[], ends: readonly EndAt[], within = MERGE_PX): (string | null)[] {
  return markers.map((m) => {
    let best: string | null = null;
    let d = within;
    for (const e of ends) {
      const k = Math.hypot(e.x - m.x, e.y - m.y) - BEST_R - e.r;
      if (k < d) {
        d = k;
        best = e.id;
      }
    }
    return best;
  });
}

const SERIES_HUE = /^var\(--chart-(?:(?:fill-|text-)?[1-6]|context)\)$/;

/** End-mark ink: lime when live, danger red for failed ink lines, otherwise the line's own hue. */
export function endMarkInk(end: EndKind, line: string): string {
  if (end === 'live') return LIVE_INK;
  return end === 'failed' && !SERIES_HUE.test(line.trim()) ? 'var(--danger-text)' : line;
}
