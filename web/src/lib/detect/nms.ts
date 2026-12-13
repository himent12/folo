// Client-side post-processing for Playground: class-aware greedy NMS & per-class confidence filtering mirroring `folo-vision`.
import { iou } from '../bench/match';

export { iou };
export interface NmsBox { class: number; score: number; x1: number; y1: number; x2: number; y2: number }
export interface FilterOptions { conf: number; iou: number; maxDet: number; perClassConf?: Readonly<Record<number, number>> | null; confInclusive?: boolean }

export function nms<T extends NmsBox>(boxes: readonly T[], iouThreshold: number, maxDet = Infinity): T[] {
  const kept: T[] = [], byClass = new Map<number, T[]>();
  for (const i of boxes.map((_, k) => k).sort((a, b) => boxes[b]!.score - boxes[a]!.score || a - b)) {
    if (kept.length >= maxDet) break;
    const b = boxes[i]!, same = byClass.get(b.class);
    if (same?.some((k) => iou(k, b) > iouThreshold)) continue;
    kept.push(b);
    if (same) same.push(b); else byClass.set(b.class, [b]);
  }
  return kept;
}

export const thresholdForClass = (classId: number, globalConf: number, perClassConf?: Readonly<Record<number, number>> | null): number => {
  const v = perClassConf?.[classId];
  return typeof v === 'number' && Number.isFinite(v) ? v : globalConf;
};

export function effectiveMinConf(globalConf: number, perClassConf?: Readonly<Record<number, number>> | null): number {
  let min = globalConf;
  if (perClassConf) for (const v of Object.values(perClassConf)) if (typeof v === 'number' && Number.isFinite(v) && v < min) min = v;
  return min;
}

export function filterDetections<T extends NmsBox>(boxes: readonly T[], o: FilterOptions): T[] {
  const inc = o.confInclusive ?? true, map = o.perClassConf, hasMap = !!map && Object.keys(map).length > 0;
  return nms(boxes.filter((b) => { const t = hasMap ? thresholdForClass(b.class, o.conf, map) : o.conf; return inc ? b.score >= t : b.score > t; }), o.iou, Math.max(0, Math.floor(o.maxDet)));
}
