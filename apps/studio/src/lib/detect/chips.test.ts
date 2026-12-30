import { describe, expect, it } from 'vitest';
import { BELOW_GAP, CHIP_H, MAX_NUDGE, memoPlaceChips, placeChips, type ChipBounds, type ChipBox, type ChipSide, type Placement } from './chips';

const random = (seed: number) => () => { seed = (seed + 0x6d2b79f5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };

interface Spot { x: number; y: number; side: ChipSide; cost: number }
/** The placement rules written out: every row, every x in it, the first of the cheapest wins. */
function plain(boxes: (ChipBox | null)[], b: ChipBounds, H: number, small: boolean): (Placement | null)[] {
  const placed: { x: number; y: number; w: number }[] = [], maxY = b.maxY - H;
  return boxes.map((box) => {
    if (!box) return null;
    const { w, bw, bh } = box, own = bw !== undefined && bh !== undefined ? { l: box.x, t: box.y, r: box.x + bw, b: box.y + bh, w: bw, h: bh } : null;
    const clamp = (x: number) => Math.max(b.minX, Math.min(b.maxX - w, x)), x0 = clamp(box.x - 2);
    const others = boxes.flatMap((o) => (o && o !== box && o.bw !== undefined && o.bh !== undefined ? [{ l: o.x, t: o.y, r: o.x + o.bw, b: o.y + o.bh }] : []))
      .filter((o) => !(own && o.l <= own.l && o.t <= own.t && o.r >= own.r && o.b >= own.b));
    const short = !!own && own.h < 2 * H, rows: [ChipSide, number, number][] = [];
    if (box.y - H - 1 >= b.minY) rows.push(['above', box.y - H - 1, 0]);
    rows.push(['inside', Math.max(b.minY, Math.min(maxY, box.y)), small && own && own.w >= w + 4 && !short ? -1 : short ? 3 : 1]);
    if (own && own.b + BELOW_GAP <= maxY) rows.push(['below', box.y + own.h + BELOW_GAP, 2]);
    if (own && small) for (const y of new Set([own.t, own.t + own.h - H])) if (y >= b.minY && y <= maxY) rows.push(['beside', y, 2.5]);
    let best: Spot | null = null, any: Spot | null = null;
    for (const [side, y, rank] of rows) {
      const chips = placed.filter((c) => y < c.y + H && y + H > c.y), near = others.filter((o) => y < o.b && y + H > o.t);
      const slid = !own ? [] : [own.r + 2 - w, ...chips.flatMap((c) => [c.x + c.w + 2, c.x - w - 2]), ...near.flatMap((o) => [o.r + 2, o.l - w - 2])].map(clamp)
        .filter((x) => (Math.abs(x - x0) <= MAX_NUDGE || (x >= own.l - 2 && x + w <= own.r + 2)) && Math.min(x + w, own.r) - Math.max(x, own.l) >= Math.min(8, own.w));
      const xs = side === 'beside' ? [own!.l - w - 3, own!.r + 3].filter((x) => x >= b.minX && x + w <= b.maxX) : new Set([x0, ...slid]);
      for (const x of xs) {
        const covers = near.filter((o) => y < o.b - 2 && y + H > o.t + 2 && x < o.r - 2 && x + w > o.l + 2).length, nudge = side === 'beside' ? 0 : Math.abs(x - x0);
        const at: Spot = { x, y, side, cost: covers * 100 + rank * 10 + (nudge > 0 ? 5 + nudge / 100 : 0) };
        if (!any || at.cost < any.cost) any = at;
        if (!chips.some((c) => x < c.x + c.w && x + w > c.x) && !(covers && (small || side === 'beside')) && (!best || at.cost < best.cost)) best = at;
      }
    }
    const at = (best ?? any)!;
    if (best && box.reserve !== false) placed.push({ x: at.x, y: at.y, w });
    return { dx: at.x - box.x, dy: at.y - box.y, side: at.side, inside: at.side === 'inside', leader: at.side === 'below' ? BELOW_GAP : 0, hidden: !best };
  });
}

const anyBox = (r: () => number, W: number, H: number, max: number, snap: number): ChipBox | null => {
  const at = (v: number) => (snap ? Math.round(v / snap) * snap : v), chip = { x: at(r() * W - 10), y: at(r() * H - 10), w: at(20 + r() * 70) };
  return r() < 0.04 ? null : r() < 0.06 ? chip : { ...chip, bw: at(4 + r() * max), bh: at(4 + r() * max), reserve: r() < 0.9 };
};

describe('label chips', () => {
  it('go where the plain rules put them, however crowded the image is', () => {
    const r = random(1);
    for (let scene = 0; scene < 240; scene++) {
      const W = 200 + r() * 900, H = 150 + r() * 600, max = [30, 120, 500][scene % 3]!, snap = [0, 1, 8][(scene >> 1) % 3]!, small = scene % 2 === 1, h = small ? 14 : CHIP_H;
      const boxes = Array.from({ length: 1 + Math.floor(r() * 50) }, () => anyBox(r, W, H, max, snap)), bounds = { minX: 4, maxX: W - 4, minY: 2, maxY: H - 2 };
      expect(placeChips(boxes, bounds, h, { small }), `scene ${scene}`).toEqual(plain(boxes, bounds, h, small));
    }
  });

  it('break a near tie as the rules do, on whole-pixel boxes shown at a fraction of their size', () => {
    const bounds = { minX: 4, maxX: 636, minY: 2, maxY: 478 }, shown = (x: number, y: number, r: number, b: number, w: number): ChipBox => ({ x: x * 0.8, y: y * 0.8, bw: (r - x) * 0.8, bh: (b - y) * 0.8, w, reserve: Math.min(r - x, b - y) * 0.8 >= 20 });
    // Two slides cost 215.27 but for the last bit, and lie 54 px apart.
    const tie = [shown(620, 5, 704, 575, 44), shown(641, 5, 652, 80, 38), shown(5, 5, 795, 60, 38)];
    expect([placeChips(tie, bounds)[0]!.dx, memoPlaceChips()(tie, bounds)[0]!.dx]).toEqual([25.200000000000045, 25.200000000000045]);
    const r = random(9), near = (v: number, by: number) => v + Math.floor(r() * (2 * by + 1)) - by;
    for (let scene = 0; scene < 1500; scene++) {
      const boxes = [shown(near(620, 12), near(5, 3), near(704, 12), 575, near(44, 6)), shown(near(641, 12), 5, near(664, 12), near(80, 9), 38), shown(5, 5, 795, near(60, 9), 38)];
      expect(placeChips(boxes, bounds), `scene ${scene}`).toEqual(plain(boxes, bounds, CHIP_H, false));
    }
  });

  it('land in the same places when only what an edit can reach is placed again, and keep their object when they stay', () => {
    const r = random(7);
    let kept = 0, total = 0;
    for (let session = 0; session < 60; session++) {
      const W = 200 + r() * 900, H = 150 + r() * 600, max = [30, 120, 500][session % 3]!, snap = [0, 1, 8][(session >> 1) % 3]!, opts = { small: session % 2 === 1 }, h = opts.small ? 14 : CHIP_H, place = memoPlaceChips();
      let boxes = Array.from({ length: 1 + Math.floor(r() * 50) }, () => anyBox(r, W, H, max, snap)), bounds = { minX: 4, maxX: W - 4, minY: 2, maxY: H - 2 }, before: (Placement | null)[] = [];
      for (let step = 0; step < 24; step++) {
        const got = place(boxes, bounds, h, opts);
        expect(got, `session ${session}, step ${step}`).toEqual(placeChips(boxes, bounds, h, opts));
        got.forEach((p, i) => { if (!p || !before[i]) return; total++; if (p === before[i]) kept++; });
        before = got; boxes = boxes.slice();
        const u = r(), i = Math.floor(r() * boxes.length), o = boxes[i], unit = snap || 1, dx = Math.round((r() - 0.5) * 20) * unit, dy = Math.round((r() - 0.5) * 20) * unit;
        if (u < 0.7) { if (o) boxes[i] = u < 0.4 || o.bw === undefined || o.bh === undefined ? { ...o, x: o.x + dx, y: o.y + dy } : { ...o, bw: Math.max(1, o.bw + dx), bh: Math.max(1, o.bh + dy) }; }
        else if (u < 0.8) boxes[i] = anyBox(r, W, H, max, snap);
        else if (u < 0.85) boxes.push(anyBox(r, W, H, max, snap));
        else if (u < 0.9) { if (boxes.length > 1) boxes.splice(i, 1); }
        else if (u < 0.94) bounds = { ...bounds, maxX: bounds.maxX - 8 };
        else if (o) boxes[i] = { ...o, reserve: !o.reserve };
      }
    }
    expect(kept / total).toBeGreaterThan(0.6);
  });
});
