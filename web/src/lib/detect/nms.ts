// Client-side post-processing for Playground: class-aware greedy NMS & per-class confidence filtering mirroring `folo-vision`.
export interface NmsBox { class: number; score: number; x1: number; y1: number; x2: number; y2: number }
export interface FilterOptions { conf: number; iou: number; maxDet: number; perClassConf?: Readonly<Record<number, number>> | null; confInclusive?: boolean }

export function iou(a: NmsBox, b: NmsBox): number {
  const iw = Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1), ih = Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1);
  if (iw <= 0 || ih <= 0) return 0;
  const inter = iw * ih, union = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter;
  return union > 0 ? inter / union : 0;
}

export function nms<T extends NmsBox>(boxes: readonly T[], iouThreshold: number, maxDet = Infinity): T[] {
  const order = boxes.map((_, i) => i).sort((i, j) => boxes[j]!.score - boxes[i]!.score || i - j);
  const kept: T[] = [], byClass = new Map<number, T[]>();
  for (const i of order) {
    if (kept.length >= maxDet) break;
    const b = boxes[i]!, same = byClass.get(b.class);
    if (same?.some((k) => iou(k, b) > iouThreshold)) continue;
    kept.push(b);
    if (same) same.push(b); else byClass.set(b.class, [b]);
  }
  return kept;
}

export function thresholdForClass(classId: number, globalConf: number, perClassConf?: Readonly<Record<number, number>> | null): number {
  const override = perClassConf?.[classId];
  return typeof override === 'number' && Number.isFinite(override) ? override : globalConf;
}

export function effectiveMinConf(globalConf: number, perClassConf?: Readonly<Record<number, number>> | null): number {
  let min = globalConf;
  if (perClassConf) for (const v of Object.values(perClassConf)) if (typeof v === 'number' && Number.isFinite(v) && v < min) min = v;
  return min;
}

export function filterDetections<T extends NmsBox>(boxes: readonly T[], o: FilterOptions): T[] {
  const inclusive = o.confInclusive ?? true, map = o.perClassConf, hasMap = !!map && Object.keys(map).length > 0;
  return nms(
    boxes.filter((b) => { const t = hasMap ? thresholdForClass(b.class, o.conf, map) : o.conf; return inclusive ? b.score >= t : b.score > t; }),
    o.iou, Math.max(0, Math.floor(o.maxDet)),
  );
}
