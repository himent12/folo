import { describe, expect, it } from 'vitest';
import { dominantAspect } from '$lib/ui/TileGrid';
import { containFit, edgeRoom, insetFit, placeBox } from './frame';

function checkFit(cw: number, ch: number, w: number, h: number) {
  const f = containFit(cw, ch, w, h)!;
  const img = placeBox(f, { x1: 0, y1: 0, x2: w, y2: h });
  expect(img.left).toBeGreaterThanOrEqual(-1e-9);
  expect(img.top).toBeGreaterThanOrEqual(-1e-9);
  expect(img.left + img.width).toBeLessThanOrEqual(cw + 1e-9);
  expect(img.top + img.height).toBeLessThanOrEqual(ch + 1e-9);
  expect(Math.max(img.width / cw, img.height / ch)).toBeCloseTo(1, 9);
  expect(img.left).toBeCloseTo(cw - img.left - img.width, 9);
  expect(img.top).toBeCloseTo(ch - img.top - img.height, 9);
  expect(img.width / img.height).toBeCloseTo(w / h, 9);
  const b = placeBox(f, { x1: w * 0.25, y1: h * 0.5, x2: w * 0.75, y2: h });
  expect(b.left).toBeCloseTo(img.left + img.width * 0.25, 9);
  expect(b.top).toBeCloseTo(img.top + img.height * 0.5, 9);
  expect(b.left + b.width).toBeCloseTo(img.left + img.width * 0.75, 9);
  expect(b.top + b.height).toBeCloseTo(img.top + img.height, 9);
  return img;
}

describe('frame fit, dominant aspect, and edge room', () => {
  it('fits landscape, portrait, panorama, exact, and square frames and guards zero sizes', () => {
    const land = checkFit(216, 162, 640, 427);
    expect(land.width).toBeCloseTo(216, 9);
    expect(land.top).toBeGreaterThan(0);
    const port = checkFit(216, 162, 427, 640);
    expect(port.height).toBeCloseTo(162, 9);
    expect(port.left).toBeGreaterThan(50);
    expect(checkFit(216, 162, 1600, 520).width).toBeCloseTo(216, 9);
    const own = checkFit(640, 427, 640, 427);
    expect([own.left, own.top]).toEqual([0, 0]);
    checkFit(358, 358, 960, 640);
    checkFit(358, 358, 720, 1280);
    expect([containFit(0, 100, 640, 480), containFit(100, 100, 0, 480)]).toEqual([null, null]);

    expect(
      dominantAspect([
        { width: 427, height: 640 }, { width: 640, height: 427 }, { width: 640, height: 480 },
        { width: 640, height: 427 }, { width: 640, height: 427 }, { width: 480, height: 640 },
      ]),
    ).toBeCloseTo(1.5, 2);
    expect(dominantAspect([{ width: 1600, height: 520 }])).toBeCloseTo(16 / 9, 9);
    expect(dominantAspect([])).toBeCloseTo(4 / 3, 9);
  });

  it('keeps room for marks near frame edges and leaves interior/banded boxes untouched (issue #382)', () => {
    const inside = (r: ReturnType<typeof placeBox>, cw: number, ch: number, reach: number) =>
      r.left >= reach - 1e-9 && r.top >= reach - 1e-9 && r.left + r.width <= cw - reach + 1e-9 && r.top + r.height <= ch - reach + 1e-9;
    const f = containFit(216, 162, 640, 480)!;
    const whole = { x1: 0, y1: 0, x2: 640, y2: 480, reach: 2 };
    expect(edgeRoom(f, 216, 162, [whole])).toBe(2);
    expect(inside(placeBox(insetFit(216, 162, 640, 480, 2)!, whole), 216, 162, 2)).toBe(true);

    const sliver = { x1: 638, y1: 100, x2: 640, y2: 200, reach: 2 };
    const wrong = { x1: 0, y1: 0, x2: 50, y2: 50, reach: 5 };
    expect(edgeRoom(f, 216, 162, [sliver, wrong])).toBe(5);
    const h = insetFit(216, 162, 640, 480, 5)!;
    expect([inside(placeBox(h, sliver), 216, 162, 2), inside(placeBox(h, wrong), 216, 162, 5)]).toEqual([true, true]);

    expect(edgeRoom(f, 216, 162, [{ x1: 64, y1: 48, x2: 320, y2: 240, reach: 5 }])).toBe(0);
    expect(insetFit(216, 162, 640, 480, 0)).toEqual(f);
    const band = containFit(216, 162, 640, 427)!;
    expect(edgeRoom(band, 216, 162, [{ x1: 100, y1: 0, x2: 200, y2: 50, reach: 2 }])).toBe(0);
    expect(edgeRoom(band, 216, 162, [{ x1: 0, y1: 100, x2: 50, y2: 200, reach: 2 }])).toBe(2);
  });
});
