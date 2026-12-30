// Label-chip placement for DetectionView, in screen pixels. Pure, so it can be tested without a DOM.
export const CHIP_H = 16, BELOW_GAP = 10, MAX_NUDGE = 40;
export interface ChipBox { x: number; y: number; w: number; bw?: number; bh?: number; reserve?: boolean }
export interface ChipBounds { minX: number; maxX: number; minY: number; maxY: number }
export type ChipSide = 'above' | 'inside' | 'below' | 'beside';
export interface ChipOptions { small?: boolean }
export interface Placement { dx: number; dy: number; side: ChipSide; inside: boolean; leader: number; hidden: boolean }

/** What a placement run was given and gave: enough for the next one to redo only the chips a change can reach. */
interface Run { boxes: readonly (ChipBox | null)[]; b: ChipBounds; H: number; small: boolean; out: (Placement | null)[]; keptX: Float64Array; keptY: Float64Array }

/** Where a box or a chip has left or come to since the last run: its left, right, top and end edges. */
interface Moved { l: number; r: number; t: number; e: number; chip: boolean }

/** Places a label chip per box, first box first: off the chips placed before it, and over as few other boxes as it can. */
export function placeChips(boxes: readonly (ChipBox | null)[], b: ChipBounds, chipH = CHIP_H, opts: ChipOptions = {}): (Placement | null)[] {
  return place(boxes, b, chipH, !!opts.small, null).out;
}

/**
 * `placeChips` for boxes that change a few at a time (one being dragged): the same placements, and the
 * same object for a chip that stays put. It keeps `boxes` to compare with the next ones, so they must not be changed in place.
 */
export function memoPlaceChips(): typeof placeChips {
  let last: Run | null = null;
  return (boxes, b, chipH = CHIP_H, opts = {}) => (last = place(boxes, b, chipH, !!opts.small, last)).out;
}

const sameBox = (p: ChipBox | null, q: ChipBox | null) =>
  p === q || (!!p && !!q && p.x === q.x && p.y === q.y && p.w === q.w && p.bw === q.bw && p.bh === q.bh && p.reserve === q.reserve);
const samePlace = (p: Placement | null, q: Placement | null) =>
  !!p && !!q && p.dx === q.dx && p.dy === q.dy && p.side === q.side && p.hidden === q.hidden && p.leader === q.leader;

function place(boxes: readonly (ChipBox | null)[], b: ChipBounds, H: number, small: boolean, last: Run | null): Run {
  const maxY = b.maxY - H, n = boxes.length;
  // The sized boxes' edges, in plain columns: every chip row below reads all of them.
  const left = new Float64Array(n), right = new Float64Array(n), top = new Float64Array(n), bottom = new Float64Array(n), boxOf = new Int32Array(n);
  let sized = 0;
  for (let i = 0; i < n; i++) {
    const o = boxes[i];
    if (o?.bw === undefined || o.bh === undefined) continue;
    left[sized] = o.x; right[sized] = o.x + o.bw; top[sized] = o.y; bottom[sized] = o.y + o.bh; boxOf[sized++] = i;
  }

  // Chips placed so far, and what is in reach of the row being tried: placed chips to keep off, boxes to rather not cover.
  const chipX = new Float64Array(n), chipY = new Float64Array(n), chipR = new Float64Array(n), hitL = new Float64Array(n), hitR = new Float64Array(n), coverL = new Float64Array(n), coverR = new Float64Array(n);
  let placed = 0, hits = 0, covers = 0;
  const rows: { side: ChipSide; y: number; rank: number }[] = [], xs = new Set<number>(), out: (Placement | null)[] = new Array(n);
  // Where each box's chip keeps others off. NaN: nowhere.
  const keptX = new Float64Array(n).fill(NaN), keptY = new Float64Array(n).fill(NaN);

  // Since the last run: which boxes changed, and every place a box or chip has left or come to.
  const prev = last && last.out.length === n && last.H === H && last.small === small && last.b.minX === b.minX && last.b.maxX === b.maxX && last.b.minY === b.minY && last.b.maxY === b.maxY ? last : null;
  const dirty = new Uint8Array(n), moved: Moved[] = [];
  const movedBox = (o: ChipBox | null) => { if (o?.bw !== undefined && o.bh !== undefined) moved.push({ l: o.x, r: o.x + o.bw, t: o.y, e: o.y + o.bh, chip: false }); };
  const movedChip = (x: number, y: number, w: number) => { if (!Number.isNaN(x)) moved.push({ l: x, r: x + w, t: y, e: y + H, chip: true }); };
  if (prev) for (let i = 0; i < n; i++) if (!sameBox(prev.boxes[i]!, boxes[i]!)) { dirty[i] = 1; movedBox(prev.boxes[i]!); movedBox(boxes[i]!); }

  const hitsRow = (x: number, w: number) => {
    for (let k = 0; k < hits; k++) if (x < hitR[k]! && x + w > hitL[k]!) return true;
    return false;
  };
  /** What a chip costs that covers `count` boxes. Always summed in this order: chips can tie but for the last bit. */
  const costOf = (count: number, rank: number, slid: number) => count * 100 + rank + slid;
  /** Boxes a chip at `x` covers. Stops counting once its cost reaches `limit`. */
  const coversRow = (x: number, w: number, rank: number, slid: number, limit: number) => {
    let count = 0;
    for (let k = 0; k < covers; k++) if (x < coverR[k]! && x + w > coverL[k]! && costOf(++count, rank, slid) >= limit) break;
    return count;
  };

  for (let idx = 0; idx < n; idx++) {
    const box = boxes[idx], was = prev ? prev.boxes[idx]! : null;
    if (!box) { out[idx] = null; if (was) movedChip(prev!.keptX[idx]!, prev!.keptY[idx]!, was.w); continue; }
    const w = box.w, own = box.bw !== undefined && box.bh !== undefined ? { x: box.x, y: box.y, w: box.bw, h: box.bh, r: box.x + box.bw, b: box.y + box.bh } : null;
    const maxClampX = b.maxX - w, clampX = (x: number) => Math.max(b.minX, Math.min(maxClampX, x)), x0 = clampX(box.x - 2);
    /** Whether a chip may slide to `x`: within reach of its box, or along its edge, and over at least part of it. */
    const reaches = (x: number) => {
      const nudge = Math.abs(x - x0);
      return nudge === 0 || ((nudge <= MAX_NUDGE || (x >= own!.x - 2 && x + w <= own!.r + 2)) && Math.min(x + w, own!.r) - Math.max(x, own!.x) >= Math.min(8, own!.w));
    };
    const add = (x: number) => { if (reaches(x)) xs.add(x); };
    // Every x tried is one of these: where the chip starts out, slid along its box, or beside it. A pixel wider, as sums round.
    const from = (own ? Math.min(x0 - MAX_NUDGE, own.x - w - 3) : x0) - 1, to = (own ? Math.max(x0 + MAX_NUDGE, own.r + 3) : x0) + w + 1;
    /** A box around this one is no obstacle to its chip. */
    const surrounds = (l: number, r: number, t: number, e: number) => own !== null && l <= own.x && t <= own.y && r >= own.r && e >= own.b;
    rows.length = 0;
    const above = box.y - H - 1;
    if (above >= b.minY) rows.push({ side: 'above', y: above, rank: 0 });
    const short = own !== null && own.h < 2 * H, fitsIn = own !== null && own.w >= w + 4 && !short;
    rows.push({ side: 'inside', y: Math.max(b.minY, Math.min(maxY, box.y)), rank: small && fitsIn ? -1 : short ? 3 : 1 });
    if (own) {
      const below = box.y + own.h + BELOW_GAP;
      if (below <= maxY) rows.push({ side: 'below', y: below, rank: 2 });
      if (small) {
        const yTop = own.y, yBot = own.y + own.h - H;
        if (yTop >= b.minY && yTop <= maxY) rows.push({ side: 'beside', y: yTop, rank: 2.5 });
        if (yBot !== yTop && yBot >= b.minY && yBot <= maxY) rows.push({ side: 'beside', y: yBot, rank: 2.5 });
      }
    }

    /** Whether something that moved is, or was, in this chip's way in some row, or gives it another place to slide to. */
    const matters = (m: Moved) => (m.chip || !surrounds(m.l, m.r, m.t, m.e)) && rows.some((row) => row.y < m.e && row.y + H > m.t &&
      ((m.l < to && m.r > from) || (own !== null && row.side !== 'beside' && (reaches(clampX(m.r + 2)) || reaches(clampX(m.l - w - 2))))));
    if (prev && !dirty[idx] && !moved.some(matters)) {
      out[idx] = prev.out[idx]!;
      const x = (keptX[idx] = prev.keptX[idx]!), y = (keptY[idx] = prev.keptY[idx]!);
      if (!Number.isNaN(x)) { chipX[placed] = x; chipY[placed] = y; chipR[placed++] = x + w; }
      continue;
    }

    let hasBest = false, bestX = 0, bestY = 0, bestSide: ChipSide = 'inside', bestCost = 0;
    let hasFallback = false, fbX = 0, fbY = 0, fbSide: ChipSide = 'inside', fbCost = 0;
    const consider = (x: number, y: number, side: ChipSide, rank: number, slid: number, uncovered: boolean) => {
      // The fallback never costs more than the best, so a chip that cannot beat the best changes neither.
      if (hasBest && costOf(0, rank, slid) >= bestCost) return;
      const hit = hitsRow(x, w), cv = coversRow(x, w, rank, slid, hasBest ? bestCost : hit && hasFallback ? fbCost : Infinity), cost = costOf(cv, rank, slid);
      if (!hasFallback || cost < fbCost) (hasFallback = true, fbX = x, fbY = y, fbSide = side, fbCost = cost);
      if (!hit && (!uncovered || !cv) && (!hasBest || cost < bestCost)) (hasBest = true, bestX = x, bestY = y, bestSide = side, bestCost = cost);
    };

    for (let r = 0; r < rows.length; r++) {
      const row = rows[r]!, ry = row.y, ry2 = ry + H, rank = row.rank * 10;
      if (hasBest && rank >= bestCost) continue;
      const slides = own !== null && row.side !== 'beside';
      hits = covers = 0;
      xs.clear(); xs.add(x0);
      if (slides) add(clampX(own!.r + 2 - w));
      for (let k = 0; k < placed; k++) {
        const px = chipX[k]!, pr = chipR[k]!;
        if (!(ry < chipY[k]! + H && ry2 > chipY[k]!)) continue;
        if (px < to && pr > from) { hitL[hits] = px; hitR[hits++] = pr; }
        if (slides) { add(clampX(pr + 2)); add(clampX(px - w - 2)); }
      }
      for (let k = 0; k < sized; k++) {
        const t = top[k]!, e = bottom[k]!;
        if (!(ry < e && ry2 > t)) continue;
        const l = left[k]!, rt = right[k]!;
        if (boxOf[k] === idx || surrounds(l, rt, t, e)) continue;
        if (ry < e - 2 && ry2 > t + 2 && l + 2 < to && rt - 2 > from) { coverL[covers] = l + 2; coverR[covers++] = rt - 2; }
        if (slides) { add(clampX(rt + 2)); add(clampX(l - w - 2)); }
      }

      if (row.side === 'beside') {
        for (let s = 0; s < 2; s++) {
          const x = s === 0 ? own!.x - w - 3 : own!.r + 3;
          if (x < b.minX || x + w > b.maxX) continue;
          consider(x, ry, 'beside', rank, 0, true);
        }
        continue;
      }
      for (const x of xs) { const nudge = Math.abs(x - x0); consider(x, ry, row.side, rank, nudge > 0 ? 5 + nudge / 100 : 0, small); }
    }

    const pickX = hasBest ? bestX : fbX, pickY = hasBest ? bestY : fbY, pickSide = (hasBest ? bestSide : fbSide) as ChipSide;
    if (hasBest && box.reserve !== false) { chipX[placed] = keptX[idx] = pickX; chipY[placed] = keptY[idx] = pickY; chipR[placed++] = pickX + w; }
    const at: Placement = { dx: pickX - box.x, dy: pickY - box.y, side: pickSide, inside: pickSide === 'inside', leader: pickSide === 'below' ? BELOW_GAP : 0, hidden: !hasBest };
    out[idx] = prev && samePlace(prev.out[idx]!, at) ? prev.out[idx]! : at;
    if (prev && !(was?.w === w && Object.is(prev.keptX[idx], keptX[idx]) && Object.is(prev.keptY[idx], keptY[idx]))) {
      if (was) movedChip(prev.keptX[idx]!, prev.keptY[idx]!, was.w);
      movedChip(keptX[idx]!, keptY[idx]!, w);
    }
  }
  return { boxes, b, H, small, out, keptX, keptY };
}
