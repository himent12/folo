// Confusion-matrix helpers for the Model view.

/** Row/column of model class `cls` in a full or reduced confusion matrix, or null when folded into Other. */
export function cmIndex(cls: number, ids: readonly number[] | undefined): number | null {
  if (cls < 0) return null;
  if (!ids) return cls;
  const i = ids.indexOf(cls);
  return i >= 0 ? i : null;
}

export interface ConfusionEntry {
  kind: 'confused' | 'missed';
  r: number;
  c: number;
  count: number;
  total: number;
  v: number;
}

/** Strongest confusions and misses of an (n+1)x(n+1) matrix (last row/col background), ranked by true-class share. */
export function rankConfusions(conf: readonly (readonly number[])[], limit = 8, minRow = 20): ConfusionEntry[] {
  const k = conf.length - 1;
  const out: ConfusionEntry[] = [];
  for (let r = 0; r < k; r++) {
    const row = conf[r] ?? [];
    const total = row.reduce((a, b) => a + b, 0);
    if (total < minRow) continue;
    for (let c = 0; c <= k; c++) {
      const count = row[c] ?? 0;
      if (c !== r && count > 0) out.push({ kind: c === k ? 'missed' : 'confused', r, c, count, total, v: count / total });
    }
  }
  return out.sort((a, b) => b.v - a.v || b.count - a.count).slice(0, limit);
}
