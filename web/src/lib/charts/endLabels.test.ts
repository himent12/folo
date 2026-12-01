import { describe, expect, it } from 'vitest';
import { CLEAR, columnCapacity, GUTTER_SLOT, KEY_W, LABEL_GAP, LABEL_H, labelWidth, leaderOf, MAX_REACH, memoPlaceEndLabels, MORE_ID, needsLeader, placeEndLabels, type EndPoint, type Placed, type PlaceOptions } from './endLabels';

const bounds = { x0: 0, y0: 0, x1: 600, y1: 300 };
const line = (pts: [number, number][]) => pts.map(([x, y]) => ({ x, y }));
const flat = (y: number, x1 = 500) => line([[0, y], [x1, y]]);
const place = (ends: readonly EndPoint[], curves: readonly (readonly { x: number; y: number }[])[] = [], gutter?: number, opts?: PlaceOptions, b = bounds) =>
  placeEndLabels(ends, curves, b, 2, gutter, opts);
const clearance = (a: Placed, b: Placed) => Math.max(Math.max(b.x - (a.x + a.w), a.x - (b.x + b.w)), Math.abs(a.y - b.y) - LABEL_H);

function assertDisjoint(placed: Placed[]) {
  for (let i = 0; i < placed.length; i++)
    for (let j = i + 1; j < placed.length; j++) {
      const A = placed[i]!;
      const B = placed[j]!;
      expect(Math.abs(A.y - B.y) >= 14 || A.x + labelWidth(A.label) <= B.x || B.x + labelWidth(B.label) <= A.x).toBe(true);
    }
}

function distance(p: Placed, c: { x: number; y: number }[]): number {
  const box = { x0: p.x, x1: p.x + p.w, y0: p.y - LABEL_H / 2, y1: p.y + LABEL_H / 2 };
  let d = Infinity;
  for (let i = 1; i < c.length; i++) {
    const [a, b] = [c[i - 1]!, c[i]!];
    for (let t = 0; t <= 1; t += 1 / 200)
      d = Math.min(d, Math.hypot(Math.max(box.x0 - (a.x + (b.x - a.x) * t), 0, a.x + (b.x - a.x) * t - box.x1), Math.max(box.y0 - (a.y + (b.y - a.y) * t), 0, a.y + (b.y - a.y) * t - box.y1)));
  }
  return d;
}

function crosses(l: { x1: number; y1: number; x2: number; y2: number }, c: { x: number; y: number }[]): boolean {
  const o = (p1: { x: number; y: number }, q: { x: number; y: number }, r: { x: number; y: number }) => Math.sign((q.x - p1.x) * (r.y - p1.y) - (q.y - p1.y) * (r.x - p1.x));
  const [L1, L2] = [{ x: l.x1, y: l.y1 }, { x: l.x2, y: l.y2 }];
  for (let i = 1; i < c.length; i++) if (o(c[i - 1]!, c[i]!, L1) !== o(c[i - 1]!, c[i]!, L2) && o(L1, L2, c[i - 1]!) !== o(L1, L2, c[i]!)) return true;
  return false;
}

describe('placeEndLabels', () => {
  it('places beside clear ends, ties moved labels with leaders, avoids other lines, and drops unplaceable labels', () => {
    const [p] = place([{ id: 'a', label: 'run-a', x: 300, y: 100 }], [line([[0, 200], [300, 100]])]);
    expect(p).toEqual({ id: 'a', label: 'run-a', x: 306, y: 100, ax: 300, ay: 100, w: labelWidth('run-a') });
    expect(needsLeader(p!)).toBe(false);

    const [moved] = place([{ id: 'a', label: 'shapes-hard-m · failed', x: 300, y: 100 }], [line([[0, 200], [300, 100]]), flat(100, 600), line([[300, 85], [600, 85]]), line([[300, 115], [600, 115]])]);
    const l = leaderOf(moved!, 5)!;
    expect(l).not.toBeNull();
    expect(Math.hypot(l.x1 - 300, l.y1 - 100)).toBeCloseTo(5, 5);
    expect(Math.abs(l.y2 - moved!.y)).toBeLessThanOrEqual(LABEL_H / 2 + 2);

    const [off] = place([{ id: 'a', label: 'run-a', x: 300, y: 100 }], [line([[0, 200], [300, 100]]), line([[0, 220], [300, 100], [600, 100]])]);
    expect(off!.y + 6 <= 98 || off!.y - 6 >= 102).toBe(true);

    const ends = [{ id: 'a', label: 'shapes-hard-s', x: 590, y: 150 }, { id: 'b', label: 'shapes-hard-m', x: 590, y: 151 }];
    const placed = place(ends);
    assertDisjoint(placed);
    expect(placed.length).toBe(2);
    expect(place([...ends, { id: 'c', label: 'x', x: 590, y: 150 }], [], undefined, undefined, { x0: 560, y0: 130, x1: 600, y1: 170 }).length).toBeLessThan(3);
  });

  it('labels all four runs even past MAX_REACH and prefers covering own line over far gutter', () => {
    const hatch = Array.from({ length: 31 }, (_, i) => flat(i * 10));
    const [far] = place([{ id: 'a', label: 'run-a', x: 300, y: 150 }], hatch);
    expect(far!.x).toBeGreaterThanOrEqual(500);
    expect(needsLeader(far!)).toBe(true);

    const [near] = place([{ id: 'a', label: 'run-a', x: 600 - labelWidth('run-a') - MAX_REACH + 10, y: 150 }], hatch);
    expect(near!.x).toBeGreaterThanOrEqual(500);
    expect(near!.x + labelWidth('run-a')).toBeLessThanOrEqual(600);

    const ends = ['fasteners-s', 'fasteners-n', 'shapes-hard-s', 'shapes-hard-m'].map((label, i) => ({ id: label, label, x: 200 + i * 4, y: 120 + i * 3 }));
    const placed = place(ends, [line([[0, 280], [200, 120]]), line([[0, 280], [600, 110]])]);
    expect(placed.map((q) => q.id).sort()).toEqual(ends.map((e) => e.id).sort());
    assertDisjoint(placed);

    const zigzag = hatch.flat().map((p, i) => ({ x: (i % 2) * 500, y: p.y }));
    const [own] = place([{ id: 'a', label: 'run-a', x: 300, y: 150, curve: 0 }], [zigzag]);
    expect(own!.x).toBeLessThan(500);
    expect(Math.abs(own!.y - 150)).toBeLessThanOrEqual(20);
  });
});

describe('placeEndLabels: the gutter column', () => {
  it('stacks edge labels in order, keeps crowded columns inside bounds, and folds overflow into "+N more"', () => {
    const ends = [{ id: 'total', label: 'total', x: 500, y: 100, curve: 0 }, { id: 'box', label: 'box', x: 500, y: 170, curve: 1 }, { id: 'cls', label: 'cls', x: 500, y: 200, curve: 2 }, { id: 'dfl', label: 'dfl', x: 500, y: 171, curve: 3 }];
    const placed = place(ends, [...ends.map((e) => flat(e.y)), ...Array.from({ length: 31 }, (_, i) => flat(i * 10))], 500);
    const at = Object.fromEntries(placed.map((p) => [p.id, p]));
    expect(Object.keys(at).sort()).toEqual(['box', 'cls', 'dfl', 'total']);
    for (const e of ends) {
      expect(Math.abs(at[e.id]!.y - e.y)).toBeLessThanOrEqual(28);
      expect(at[e.id]!.x).toBe(506);
    }
    assertDisjoint(placed);
    expect(at.total!.y < at.box!.y && at.box!.y < at.dfl!.y && at.dfl!.y < at.cls!.y).toBe(true);

    const low = ['a', 'b', 'c', 'd'].map((id, i) => ({ id, label: id, x: 500, y: 296 + i * 0.5 }));
    const lowPlaced = place(low, low.map((e) => flat(e.y)), 500);
    expect(lowPlaced).toHaveLength(4);
    for (const p of lowPlaced) expect(p.y + LABEL_H / 2).toBeLessThanOrEqual(300);

    const cap = columnCapacity(300);
    expect(cap).toBe(Math.floor((300 - LABEL_H) / GUTTER_SLOT) + 1);
    const mk = (n: number) => Array.from({ length: n }, (_, i) => ({ id: `r${i}`, label: `run ${i}`, x: 500, y: 150 + i * 0.2 }));
    const inside = (ps: Placed[], maxY = 300) => {
      for (const p of ps) { expect(p.y - LABEL_H / 2).toBeGreaterThanOrEqual(0); expect(p.y + LABEL_H / 2).toBeLessThanOrEqual(maxY); }
      const ys = ps.map((p) => p.y).sort((a, b) => a - b);
      for (let i = 1; i < ys.length; i++) expect(ys[i]! - ys[i - 1]!).toBeGreaterThanOrEqual(GUTTER_SLOT - 1e-9);
    };
    const full = place(mk(cap), [], 500);
    expect(full).toHaveLength(cap);
    expect(full.some((p) => p.id === MORE_ID)).toBe(false);
    inside(full);

    const over = place(mk(cap + 1), [], 500);
    expect(over).toHaveLength(cap);
    expect(over.at(-1)!).toMatchObject({ id: MORE_ID, label: '+2 more', detached: true, more: [`r${cap - 1}`, `r${cap}`] });
    expect(over.slice(0, -1).map((p) => p.id)).toEqual(Array.from({ length: cap - 1 }, (_, i) => `r${i}`));
    inside(over);

    const many = place(mk(30), [], 500, undefined, { x0: 0, y0: 0, x1: 600, y1: 120 });
    expect(many).toHaveLength(columnCapacity(120));
    inside(many, 120);
    expect(many.at(-1)!.label).toBe(`+${30 - columnCapacity(120) + 1} more`);
    expect(place(mk(3), [], 500, undefined, { x0: 0, y0: 0, x1: 600, y1: 10 })).toEqual([]);
  });

  it('uses 16 px slots with no leaders when close, gutter-only leaders when fanned out, and beside-edge placement when uncrowded', () => {
    const ends3 = [{ id: 'box', label: 'box', x: 500, y: 170, curve: 0 }, { id: 'dfl', label: 'dfl', x: 500, y: 171, curve: 1 }, { id: 'cls', label: 'cls', x: 500, y: 210, curve: 2 }];
    const p3 = place(ends3, ends3.map((e) => flat(e.y)), 500, { gap: 10, lead: 14 });
    const at = Object.fromEntries(p3.map((p) => [p.id, p]));
    expect(at.dfl!.y - at.box!.y).toBe(GUTTER_SLOT);
    for (const e of ends3) expect(Math.abs(at[e.id]!.y - e.y)).toBeLessThanOrEqual(GUTTER_SLOT / 2);
    expect(p3.some(needsLeader)).toBe(false);
    for (const p of p3) { expect(p.x).toBe(506); expect(p.x + labelWidth(p.label)).toBeLessThanOrEqual(600); }

    const ends4 = ['a', 'b', 'c', 'd'].map((id, i) => ({ id, label: id, x: 500, y: 150 + i * 0.5, curve: i }));
    const p4 = place(ends4, ends4.map((e) => flat(e.y)), 500, { lead: 14 });
    expect(p4).toHaveLength(4);
    const ys = p4.map((p) => p.y).sort((a, b) => a - b);
    for (let i = 1; i < ys.length; i++) expect(ys[i]! - ys[i - 1]!).toBeCloseTo(GUTTER_SLOT, 6);
    expect(p4.some(needsLeader)).toBe(true);
    for (const p of p4) {
      expect(p.x).toBe(514);
      const l = leaderOf(p);
      if (l) expect(Math.min(l.x1, l.x2)).toBeGreaterThanOrEqual(500);
    }

    const [single] = place([{ id: 'total', label: 'total', x: 500, y: 100, curve: 0 }], [flat(100)], 500, { gap: 10, lead: 14 });
    expect(single).toMatchObject({ x: 506, y: 100 });
    expect(needsLeader(single!)).toBe(false);
  });
});

describe('placeEndLabels: gaps, obstacles, leaders, and cost', () => {
  it('enforces 12 px plot gap and 16 px column slots across 200 seeded trials plus loss box/dfl pairing', () => {
    let seed = 7;
    const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
    const names = ['total', 'box', 'cls', 'dfl', 'fasteners-s', 'shapes-hard-m · failed'];
    for (let trial = 0; trial < 200; trial++) {
      const n = 2 + Math.floor(rnd() * 4);
      const atEdge = rnd() < 0.5;
      const ends = Array.from({ length: n }, (_, i) => ({ id: `l${i}`, label: names[(trial + i) % names.length]!, x: atEdge ? 500 : 300 + Math.floor(rnd() * 200), y: 120 + Math.floor(rnd() * 60), curve: i }));
      const gap = [undefined, 2, 4, 10, 12, 16][trial % 6];
      const placed = place(ends, [...ends.map((e) => line([[0, e.y + 40], [e.x, e.y]])), flat(60)], atEdge ? 500 : undefined, { gap, lead: 14 });
      for (let i = 0; i < placed.length; i++)
        for (let j = i + 1; j < placed.length; j++) {
          const [A, B] = [placed[i]!, placed[j]!];
          if (atEdge && A.x >= 500 && B.x >= 500) expect(Math.abs(A.y - B.y), `trial ${trial}`).toBeGreaterThanOrEqual(GUTTER_SLOT - 1e-9);
          else expect(clearance(A, B), `trial ${trial}`).toBeGreaterThanOrEqual(Math.max(gap ?? 0, LABEL_GAP) - 1e-9);
        }
    }

    const lossEnds = [{ id: 'total', label: 'total', x: 500, y: 100, curve: 0 }, { id: 'box', label: 'box', x: 500, y: 176, curve: 1 }, { id: 'dfl', label: 'dfl', x: 500, y: 177, curve: 2 }, { id: 'cls', label: 'cls', x: 500, y: 243, curve: 3 }];
    const at = Object.fromEntries(place(lossEnds, lossEnds.map((e) => flat(e.y)), 500, { lead: 14 }).map((p) => [p.id, p]));
    expect(at.dfl!.y - at.box!.y).toBe(GUTTER_SLOT);
    expect(needsLeader(at.box!) || needsLeader(at.dfl!)).toBe(false);
  });

  it('respects 6 px curve clearance, detached gutter fallback, beside-end placement, and clash promotion', () => {
    const other = line([[0, 290], [190, 120], [300, 112], [600, 112]]);
    const [p] = place([{ id: 'a', label: 'fasteners-s · live', x: 200, y: 100, curve: 0 }], [line([[0, 280], [200, 100]]), other]);
    expect(distance(p!, other)).toBeGreaterThanOrEqual(CLEAR - 1e-6);

    const own = line([[0, 280], [200, 150]]);
    const [q] = place([{ id: 'a', label: 'shapes-hard-m · failed', x: 200, y: 150, curve: 0 }], [own, other]);
    if (leaderOf(q!, 5)) expect(crosses(leaderOf(q!, 5)!, other)).toBe(false);

    const [g] = place([{ id: 'a', label: 'shapes-hard-m · failed', x: 200, y: 150, curve: 0 }], [own, line([[100, 140], [440, 140]]), ...[160, 175, 190].map((y) => line([[100, y], [440, y]]))], 440);
    expect(g).toMatchObject({ y: 150, detached: true });
    expect(g!.x).toBeGreaterThanOrEqual(440);
    expect(leaderOf(g!)).toBeNull();

    const above = line([[100, 140], [600, 140]]);
    const below = [160, 175, 190].map((y) => line([[100, y], [600, y]]));
    const [f] = place([{ id: 'a', label: 'shapes-hard-m · failed', x: 200, y: 150, curve: 0 }], [own, above, ...below]);
    expect(f!.y).toBeLessThan(140);
    expect([above, ...below].filter((c) => crosses(leaderOf(f!, 5)!, c))).toEqual([above]);
    for (const c of [above, ...below]) expect(distance(f!, c)).toBeGreaterThanOrEqual(CLEAR - 1e-6);

    const at = Object.fromEntries(place([{ id: 'a', label: 'shapes-hard-s · stopped', x: 200, y: 150, curve: 0 }, { id: 'b', label: 'fasteners-n', x: 500, y: 120, curve: 1 }], [own, line([[0, 270], [500, 120]])], 500, { lead: 14 }).map((x) => [x.id, x]));
    expect(at.a!.x).toBeLessThan(500);
    expect(Math.hypot(at.a!.x - 200, at.a!.y - 150)).toBeLessThan(30);
    expect(needsLeader(at.a!)).toBe(false);
    expect(at.a!.detached).toBeUndefined();
    expect(at.b!.x).toBeGreaterThanOrEqual(500);

    const [k] = place([{ id: 'f', label: 'shapes-hard-m · failed', x: 200, y: 146, curve: 0, w: 140 }], [line([[0, 300], [200, 146]]), ...Array.from({ length: 12 }, (_, i) => flat(100 + i * 8))], 500, { lead: 14 });
    expect(k).toMatchObject({ detached: true, w: 140 + KEY_W });
    expect(k!.x).toBeGreaterThanOrEqual(500);
    expect(leaderOf(k!)).toBeNull();

    const [c1, c2] = place([{ id: 'a', label: 'fasteners-s · live', x: 480, y: 150, curve: 0 }, { id: 'b', label: 'fasteners-n', x: 500, y: 152, curve: 1 }], [line([[0, 200], [480, 150]]), line([[0, 260], [500, 152]])], 500, { lead: 14 });
    expect(clearance(c1!, c2!) >= LABEL_GAP || (c1!.x === c2!.x && Math.abs(c1!.y - c2!.y) >= GUTTER_SLOT)).toBe(true);
    expect(place([{ id: 'a', label: 'shapes-hard-m · failed', x: 200, y: 150, curve: 0 }], [own, ...[150, 132, 168].map((y) => line([[100, y], [500, y]]))], 500)).toHaveLength(1);
    expect(needsLeader(place([{ id: 'a', label: 'shapes-hard-m · failed', x: 200, y: 150, curve: 0 }], [own], 500)[0]!)).toBe(false);
  });

  it('never draws a leader across another label or line across 150 seeded trials', () => {
    let seed = 11;
    const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
    const names = ['fasteners-s · live', 'box', 'shapes-hard-m · failed', 'dfl'];
    for (let trial = 0; trial < 150; trial++) {
      const n = 2 + Math.floor(rnd() * 3);
      const ends = Array.from({ length: n }, (_, i) => ({ id: `l${i}`, label: names[i % 4]!, x: rnd() < 0.5 ? 440 : 100 + Math.floor(rnd() * 340), y: 100 + Math.floor(rnd() * 60), curve: i }));
      const curves = ends.map((e) => line([[0, e.y + 40 + rnd() * 40], [e.x * 0.5, e.y + rnd() * 20 - 10], [e.x, e.y]]));
      const placed = place(ends, curves, 440, { lead: 14 });
      expect(placed, `trial ${trial}`).toHaveLength(n);
      for (const p of placed) {
        const l = leaderOf(p);
        if (!l) continue;
        const k = ends.findIndex((e) => e.id === p.id);
        curves.forEach((c, j) => j !== k && expect(crosses(l, c), `trial ${trial}`).toBe(false));
        for (const q of placed) {
          if (q === p) continue;
          const [t, b] = [q.y - LABEL_H / 2, q.y + LABEL_H / 2];
          expect(crosses(l, line([[q.x, t], [q.x + q.w, t], [q.x + q.w, b], [q.x, b], [q.x, t]])), `trial ${trial}`).toBe(false);
        }
      }
    }
  });

  it('places four labels among four 300-point lines quickly and memoises unchanged inputs', () => {
    let seed = 7;
    const rand = () => (seed = (seed * 1664525 + 1013904223) >>> 0) / 2 ** 32;
    const curves = [360, 820, 500, 820].map((xe, k) => {
      let y = 60 + k * 50;
      return Array.from({ length: 300 }, (_, i) => ({ x: 40 + ((xe - 40) * i) / 299, y: (y = Math.min(270, Math.max(15, y + (rand() - 0.5) * 40))) }));
    });
    const points = curves.map((c, k) => ({ id: `r${k}`, label: `shapes-hard-${k} · failed`, x: c[299]!.x, y: c[299]!.y, curve: k }));
    const b = { x0: 40, y0: 8, x1: 958, y1: 278 };
    const timed = (gutter?: number) => {
      let best = Infinity;
      for (let i = 0; i < 5; i++) { const t = performance.now(); placeEndLabels(points, curves, b, 2, gutter, { lead: 14 }); best = Math.min(best, performance.now() - t); }
      return best;
    };
    const free = placeEndLabels(points, curves, b, 2, undefined, { lead: 14 });
    expect(free).toHaveLength(4);
    expect(free.some(needsLeader)).toBe(true);
    expect(timed()).toBeLessThan(50);

    const placed = placeEndLabels(points, curves, b, 2, 820, { lead: 14 });
    expect(placed).toHaveLength(4);
    expect(placed.some((p) => p.detached)).toBe(true);
    expect(timed(820)).toBeLessThan(50);

    const memo = memoPlaceEndLabels();
    const first = memo(points, curves, b, 2, 820, { lead: 14 });
    expect(first).toEqual(placed);
    const copy = <T extends object>(v: T[]) => v.map((o) => ({ ...o }));
    expect(memo(copy(points), curves.map(copy), { ...b }, 2, 820, { lead: 14 })).toBe(first);
    expect(memo(points, curves.map((c, k) => (k === 1 ? c.map((p) => ({ x: p.x, y: p.y + 1 })) : c)), b, 2, 820, { lead: 14 })).not.toBe(first);
    const again = memo(points, curves, b, 2, 820, { lead: 14 });
    expect(again).not.toBe(first);
    expect(again).toEqual(first);
    expect(memo(points, curves, { ...b, x1: 900 }, 2, 820, { lead: 14 })).not.toBe(again);
    expect(memo(points.map((p, k) => (k === 0 ? { ...p, label: 'renamed' } : p)), curves, { ...b, x1: 900 }, 2, 820, { lead: 14 })[0]!.label).toBe('renamed');
  });
});
