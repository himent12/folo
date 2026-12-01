import { describe, expect, it } from 'vitest';
import { BELOW_GAP, CHIP_H, placeChips, type ChipBox, type ChipBounds, type Placement } from './chips';

const bounds = { minX: 4, maxX: 196, minY: 2, maxY: 98 };
type Rect = { x: number; y: number; w: number };

const rect = (box: ChipBox, p: { dx: number; dy: number }): Rect => ({ x: box.x + p.dx, y: box.y + p.dy, w: box.w });
const contains = (o: ChipBox, own: ChipBox) =>
  o.x <= own.x && o.y <= own.y && o.x + o.bw! >= own.x + own.bw! && o.y + o.bh! >= own.y + own.bh!;
const chipsOverlap = (a: Rect, b: Rect, h: number) => a.x < b.x + b.w && a.x + a.w > b.x && a.y < b.y + h && a.y + h > b.y;
const coversBox = (r: Rect, o: ChipBox, h = CHIP_H) =>
  r.x < o.x + o.bw! - 2 && r.x + r.w > o.x + 2 && r.y < o.y + o.bh! - 2 && r.y + h > o.y + 2;

function expectInBounds(r: Rect, b: ChipBounds, h = CHIP_H) {
  expect(r.x).toBeGreaterThanOrEqual(b.minX);
  expect(r.x + r.w).toBeLessThanOrEqual(b.maxX);
  expect(r.y).toBeGreaterThanOrEqual(b.minY);
  expect(r.y + h).toBeLessThanOrEqual(b.maxY);
}

/** Vertical gap between a placed chip and its own box (0 when they overlap or touch). */
function gap(box: ChipBox, p: Placement) {
  const y = box.y + p.dy;
  return Math.max(0, box.y - (y + CHIP_H), y - (box.y + (box.bh ?? 0)));
}

/** Deterministic PRNG (mulberry32) so property scenes match across runs. */
function rng(seed: number) {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function scene(seed: number, n: number, b: ChipBounds): ChipBox[] {
  const r = rng(seed);
  return Array.from({ length: n }, () => {
    const bw = 12 + Math.round(r() * 140);
    const bh = 12 + Math.round(r() * 140);
    return {
      x: b.minX + Math.round(r() * (b.maxX - b.minX - bw)),
      y: b.minY + Math.round(r() * (b.maxY - b.minY - bh)),
      w: 40 + Math.round(r() * 50),
      bw,
      bh,
    };
  });
}

describe('placeChips', () => {
  it('puts a chip above its box and clamps it horizontally', () => {
    const [p] = placeChips([{ x: 180, y: 50, w: 60 }], bounds);
    expect(p).toMatchObject({ side: 'above', dy: -CHIP_H - 1, leader: 0 });
    expect(180 + p!.dx + 60).toBeLessThanOrEqual(196);
  });

  it('goes inside at the top edge', () => {
    const [p] = placeChips([{ x: 20, y: 4, w: 50 }], bounds);
    expect(p).toMatchObject({ inside: true, dy: 0 });
  });

  it('never runs past the bottom of the image, and hides a label rather than moving it away', () => {
    const ps = placeChips([{ x: 20, y: 90, w: 50 }, { x: 22, y: 90, w: 50 }], bounds);
    for (const p of ps) expect(90 + p!.dy + CHIP_H).toBeLessThanOrEqual(98);
    expect(ps.map((p) => p!.hidden)).toEqual([false, true]);
  });

  it('hides a label that has no free slot instead of covering another', () => {
    const ps = placeChips([{ x: 5, y: 20, w: 50 }, { x: 6, y: 20, w: 50 }, { x: 7, y: 20, w: 50 }], { minX: 4, maxX: 60, minY: 2, maxY: 40 });
    expect(ps[0]!.hidden).toBe(false);
    expect(ps.some((p) => p!.hidden)).toBe(true);
  });

  it('hangs a chip below a short box, with a leader, rather than over a neighbouring box', () => {
    const ps = placeChips(
      [{ x: 60, y: 10, w: 40, bw: 30, bh: 40 }, { x: 30, y: 52, w: 60, bw: 20, bh: 20 }],
      { minX: 4, maxX: 196, minY: 2, maxY: 198 },
    );
    expect(ps[1]).toMatchObject({ side: 'below', dy: 20 + BELOW_GAP, leader: BELOW_GAP, hidden: false });
  });

  it('goes inside a tall box rather than over the box above it', () => {
    const boxes = [{ x: 30, y: 20, w: 50, bw: 60, bh: 38 }, { x: 50, y: 60, w: 60, bw: 80, bh: 60 }];
    const ps = placeChips(boxes, { minX: 4, maxX: 196, minY: 2, maxY: 198 });
    expect(ps[1]!.side).toBe('inside');
    expect(coversBox(rect(boxes[1]!, ps[1]!), boxes[0]!)).toBe(false);
  });

  it('slides along its own top edge to clear a neighbouring box', () => {
    const boxes = [{ x: 20, y: 20, w: 50, bw: 60, bh: 60 }, { x: 70, y: 70, w: 50, bw: 120, bh: 60 }];
    const ps = placeChips(boxes, { minX: 4, maxX: 296, minY: 2, maxY: 198 });
    expect(ps[1]!.side).toBe('above');
    expect(70 + ps[1]!.dx).toBeGreaterThanOrEqual(80);
    expect(coversBox(rect(boxes[1]!, ps[1]!), boxes[0]!)).toBe(false);
  });

  it('nudges sideways past an earlier chip before going inside', () => {
    const ps = placeChips(
      [{ x: 20, y: 50, w: 60, bw: 100, bh: 40 }, { x: 60, y: 50, w: 60, bw: 100, bh: 40 }],
      { minX: 4, maxX: 296, minY: 2, maxY: 198 },
    );
    expect(ps[1]).toMatchObject({ side: 'above', hidden: false });
    expect(60 + ps[1]!.dx).toBe(18 + 60 + 2);
  });

  it('does not count the box that contains this one as covered', () => {
    const ps = placeChips(
      [{ x: 10, y: 10, w: 50, bw: 180, bh: 180 }, { x: 50, y: 80, w: 50, bw: 40, bh: 40 }],
      { minX: 4, maxX: 196, minY: 2, maxY: 198 },
    );
    expect(ps[1]).toMatchObject({ side: 'above', dx: -2 });
  });

  it('clamps a non-reserving chip at the edges and keeps its slot free', () => {
    const b = { minX: 4, maxX: 796, minY: 2, maxY: 398 };
    const [top] = placeChips([{ x: 10, y: 0, w: 60, bw: 15, bh: 15, reserve: false }], b);
    expect(top!.dy).toBeGreaterThanOrEqual(2);
    const [right] = placeChips([{ x: 790, y: 100, w: 60, bw: 6, bh: 6, reserve: false }], b);
    expect(790 + right!.dx + 60).toBeLessThanOrEqual(796);
    const ps = placeChips([{ x: 50, y: 50, w: 60, reserve: false }, { x: 50, y: 50, w: 60 }], b);
    expect(ps[1]!.dy).toBe(ps[0]!.dy);
  });

  describe('ownership in crowded scenes', () => {
    const b = { minX: 4, maxX: 636, minY: 2, maxY: 478 };
    const seeds = Array.from({ length: 40 }, (_, i) => i + 1);

    it('keeps every chip next to its own box, overlapping it horizontally', () => {
      for (const seed of seeds) {
        const boxes = scene(seed, 14, b);
        placeChips(boxes, b).forEach((p, i) => {
          const box = boxes[i]!;
          const x = box.x + p!.dx;
          expect(gap(box, p!), `seed ${seed} box ${i}`).toBeLessThanOrEqual(BELOW_GAP);
          expect(Math.min(x + box.w, box.x + box.bw!) - Math.max(x, box.x), `seed ${seed} box ${i}`).toBeGreaterThan(0);
          expect(p!.leader).toBe(p!.side === 'below' ? BELOW_GAP : 0);
        });
      }
    });

    it('never lets two shown chips overlap, and stays inside the image', () => {
      for (const seed of seeds) {
        const boxes = scene(seed, 14, b);
        const rects = placeChips(boxes, b).flatMap((p, i) => (p!.hidden ? [] : [rect(boxes[i]!, p!)]));
        for (const r of rects) expectInBounds(r, b);
        for (let i = 0; i < rects.length; i++)
          for (let j = i + 1; j < rects.length; j++) expect(chipsOverlap(rects[i]!, rects[j]!, CHIP_H), `seed ${seed}`).toBe(false);
      }
    });

    it('covers another box only when every adjacent slot would', () => {
      for (const seed of seeds) {
        const boxes = scene(seed, 6, b);
        const ps = placeChips(boxes, b);
        ps.forEach((p, i) => {
          if (p!.hidden) return;
          const own = boxes[i]!;
          if (!boxes.some((o, j) => j !== i && !contains(o, own) && coversBox(rect(own, p!), o))) return;
          const solo = placeChips(boxes.map((o, j) => (j === i ? o : { ...o, reserve: false })), b)[i]!;
          const soloR = rect(own, solo);
          if (boxes.some((o, j) => j !== i && !contains(o, own) && coversBox(soloR, o))) return;
          const blocked = ps.some((q, j) => j < i && !q!.hidden && chipsOverlap(soloR, rect(boxes[j]!, q!), CHIP_H));
          expect(blocked, `seed ${seed} box ${i}`).toBe(true);
        });
      }
    });

    it('shows most labels', () => {
      let shown = 0, total = 0;
      for (const seed of seeds) {
        const ps = placeChips(scene(seed, 8, b), b);
        total += ps.length;
        shown += ps.filter((p) => !p!.hidden).length;
      }
      expect(shown / total).toBeGreaterThan(0.8);
    });
  });
});

describe('placeChips on a small view (phones)', () => {
  const b = { minX: 4, maxX: 354, minY: 2, maxY: 460 };
  const H = 14;

  it('puts a chip inside its box when it fits there, outside otherwise', () => {
    const [big, narrow] = placeChips(
      [{ x: 60, y: 60, w: 70, bw: 120, bh: 110 }, { x: 220, y: 200, w: 70, bw: 40, bh: 90 }],
      b,
      H,
      { small: true },
    );
    expect(big!.side).toBe('inside');
    expect(narrow!.side).not.toBe('inside');
  });

  it('never covers another box: flips beside its box, or waits for a tap (round 26: "hexagon 0.33" over a circle)', () => {
    const boxes: ChipBox[] = [
      { x: 57, y: 215, w: 66, bw: 114, bh: 115 },
      { x: 71, y: 352, w: 66, bw: 83, bh: 80 },
      { x: 29, y: 281, w: 79, bw: 54, bh: 61 },
    ];
    placeChips(boxes, b, H, { small: true }).forEach((p, i) => {
      if (p!.hidden) return;
      const r = rect(boxes[i]!, p!);
      boxes.forEach((o, j) => {
        if (j !== i && !contains(o, boxes[i]!)) expect(coversBox(r, o, H), `chip ${i} over box ${j}`).toBe(false);
      });
    });
  });

  it('keeps every shown chip off other boxes and other chips in crowded scenes', () => {
    for (let seed = 1; seed <= 40; seed++) {
      const boxes = scene(seed, 10, b);
      const shown = placeChips(boxes, b, H, { small: true }).flatMap((p, i) => (p!.hidden ? [] : [{ i, r: rect(boxes[i]!, p!) }]));
      for (const { i, r } of shown) {
        expect(r.x).toBeGreaterThanOrEqual(b.minX);
        expect(r.x + r.w).toBeLessThanOrEqual(b.maxX);
        boxes.forEach((o, j) => {
          if (j !== i && !contains(o, boxes[i]!)) expect(coversBox(r, o, H), `seed ${seed}: chip ${i} over box ${j}`).toBe(false);
        });
        for (const q of shown) if (q.i !== i) expect(chipsOverlap(r, q.r, H), `seed ${seed}`).toBe(false);
      }
    }
  });

  it('handles sparse null entries and dense 80-box scenes without overlap or out-of-bounds chips', () => {
    const bigBounds = { minX: 4, maxX: 956, minY: 2, maxY: 638 };
    const dense = scene(77, 80, bigBounds).map((box, i) => (i % 7 === 0 ? null : i % 11 === 0 ? { x: box.x, y: box.y, w: box.w } : box));
    const ps = placeChips(dense, bigBounds);
    expect(ps).toHaveLength(dense.length);
    const shown: Rect[] = [];
    for (let i = 0; i < dense.length; i++) {
      const box = dense[i];
      const p = ps[i];
      if (!box) {
        expect(p).toBeNull();
        continue;
      }
      expect(p).not.toBeNull();
      const r = rect(box, p!);
      expectInBounds(r, bigBounds);
      if (!p!.hidden) {
        for (const q of shown) expect(chipsOverlap(r, q, CHIP_H)).toBe(false);
        shown.push(r);
      }
    }
    expect(shown.length).toBeGreaterThan(20);
  });
});
