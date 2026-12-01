// Identifies best / joint-best values in comparable groups and picks enough decimals to distinguish the best from runners-up.

export interface BestMark {
  best: Set<number>;
  joint: boolean;
  decimals: number;
}

/** Finds highest finite positive value(s) among ≥2 values and expands `decimals` (up to `max`) to break display ties. */
export function bestMark(values: readonly (number | null | undefined)[], decimals = 3, max = 6): BestMark {
  const finite = values.flatMap((v, i) => (v != null && Number.isFinite(v) ? [{ v, i }] : []));
  const top = finite.length >= 2 ? Math.max(...finite.map((f) => f.v)) : 0;
  if (!(top > 0)) return { best: new Set(), joint: false, decimals };
  const best = new Set(finite.filter((f) => f.v === top).map((f) => f.i));
  const rest = finite.filter((f) => f.v !== top).map((f) => f.v);
  let d = decimals;
  while (d < max && rest.some((v) => v.toFixed(d) === top.toFixed(d))) d++;
  return { best, joint: best.size > 1, decimals: d };
}

/** The word beside a best value: "best", or "joint best" for a tie. */
export const bestWord = (m: Pick<BestMark, 'joint'>) => (m.joint ? 'joint best' : 'best');
