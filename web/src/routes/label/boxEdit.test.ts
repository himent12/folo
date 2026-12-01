// Box geometry, drag/keyboard editing, and 200-step History stack unit tests.
import { describe, expect, it } from 'vitest';
import type { Box } from '$lib/api/types';
import {
  CLICK_SLOP, clampBox, dragTo, fit, grab, handleAt, History, HISTORY_MAX, isClick,
  keyStep, MIN_SIDE, newBox, nudge, sameBoxes, settle, stretch, tidy, toImage, toScreen, tooSmall, type Drag,
} from './boxEdit';

const box = (x1: number, y1: number, x2: number, y2: number, cls = 0): Box => ({ class: cls, x1, y1, x2, y2 });
const W = 640;
const H = 480;

describe('boxEdit geometry & gestures', () => {
  it('fits the image in the view, centred, and maps both ways', () => {
    const p = fit(640, 480, 800, 800);
    expect(p).toEqual({ s: 1.25, ox: 0, oy: 100 });
    expect(toScreen(p, 320, 240)).toEqual([400, 400]);
    expect(toImage(p, 400, 400)).toEqual([320, 240]);
    expect(toImage(p, 0, 100)).toEqual([0, 0]);
  });

  it('grabs selected handles first, then smallest box under point, else draw', () => {
    const boxes = [box(100, 100, 300, 300), box(150, 150, 200, 200)];
    expect(grab(boxes, 0, 103, 98, 6)).toEqual({ kind: 'resize', index: 0, handle: 'nw' });
    expect(grab(boxes, 0, 300, 201, 6)).toEqual({ kind: 'resize', index: 0, handle: 'e' });
    expect(grab(boxes, 0, 200, 305, 6)).toEqual({ kind: 'resize', index: 0, handle: 's' });
    expect(handleAt(boxes[0]!, 'se')).toEqual([300, 300]);
    expect(grab(boxes, null, 175, 175, 6)).toEqual({ kind: 'move', index: 1 });
    expect(grab(boxes, null, 120, 250, 6)).toEqual({ kind: 'move', index: 0 });
    expect(grab(boxes, null, 100, 100, 6)).toEqual({ kind: 'move', index: 0 });
    expect(grab(boxes, 1, 400, 50, 6)).toEqual({ kind: 'draw' });
    expect(grab([], null, 1, 1, 6)).toEqual({ kind: 'draw' });
  });

  it('moves, resizes (including flipping), and draws clamped boxes', () => {
    const start = box(100, 100, 200, 160, 2);
    const mv: Drag = { grip: { kind: 'move', index: 0 }, from: [150, 130], start, cls: 0 };
    expect(dragTo(mv, 170, 120, W, H)).toEqual(box(120, 90, 220, 150, 2));
    expect(dragTo(mv, -500, 130, W, H)).toEqual(box(0, 100, 100, 160, 2));
    expect(dragTo(mv, 2000, 2000, W, H)).toEqual(box(540, 420, 640, 480, 2));

    const at = (handle: 'se' | 'n' | 'w', x: number, y: number) =>
      dragTo({ grip: { kind: 'resize', index: 0, handle }, from: handleAt(start, handle), start, cls: 0 }, x, y, W, H);
    expect(at('se', 260, 200)).toEqual(box(100, 100, 260, 200, 2));
    expect(at('n', 999, 40)).toEqual(box(100, 40, 200, 160, 2));
    expect(at('n', 150, -50)).toEqual(box(100, 0, 200, 160, 2));
    expect(at('w', 260, 130)).toEqual(box(200, 100, 260, 160, 2));

    expect(dragTo({ grip: { kind: 'draw' }, from: [600, 400], start: null, cls: 3 }, 700, 300, W, H)).toEqual(box(600, 300, 640, 400, 3));
  });

  it('settles drawn/moved/resized boxes and treats clicks as pure selection', () => {
    const boxes = [box(10, 10, 50, 50)];
    const draw: Drag = { grip: { kind: 'draw' }, from: [100, 100], start: null, cls: 1 };
    expect(settle(boxes, draw, box(100, 100, 140, 130, 1))).toEqual({ boxes: [...boxes, box(100, 100, 140, 130, 1)], selected: 1 });
    expect(settle(boxes, draw, box(100, 100, 101, 130, 1))).toEqual({ boxes, selected: null });
    expect(settle(boxes, draw, box(100, 100, 129, 129, 1), true)).toEqual({ boxes, selected: null });

    const resize: Drag = { grip: { kind: 'resize', index: 0, handle: 'e' }, from: [50, 30], start: boxes[0]!, cls: 0 };
    expect(settle(boxes, resize, box(10, 10, 80, 50))).toEqual({ boxes: [box(10, 10, 80, 50)], selected: 0 });
    expect(settle(boxes, resize, box(10, 10, 11, 50))).toEqual({ boxes, selected: 0 });

    const move: Drag = { grip: { kind: 'move', index: 0 }, from: [30, 30], start: boxes[0]!, cls: 0 };
    const r = settle(boxes, move, box(10, 10, 50, 50.00000000000001), true);
    expect([r.selected, r.boxes[0]]).toEqual([0, boxes[0]]);
    expect(isClick([10, 10], [10 + CLICK_SLOP - 1, 10 - CLICK_SLOP + 1])).toBe(true);
    expect(isClick([10, 10], [10, 10 + CLICK_SLOP])).toBe(false);
  });

  it('clamps, compares, rounds, and handles keyboard steps, newBox, nudge, stretch, and degenerate inputs', () => {
    expect(clampBox(box(700, -5, 600, 20), W, H)).toEqual(box(600, 0, 640, 20));
    expect([tooSmall(box(0, 0, 1.9, 10)), tooSmall(box(0, 0, 2, 2))]).toEqual([true, false]);
    expect([sameBoxes([box(1, 2, 3, 4)], [box(1, 2, 3, 4)]), sameBoxes([box(1, 2, 3, 4)], [box(1, 2, 3, 4, 1)]), sameBoxes([], [box(1, 2, 3, 4)])]).toEqual([true, false, false]);
    expect(tidy(box(1.04, 2.06, 3.15, 4.449))).toEqual(box(1, 2.1, 3.2, 4.4));

    expect([keyStep(0.069), keyStep(1.3), keyStep(20), keyStep(0)]).toEqual([14, 1, 1, 1]);
    expect(newBox(W, H, 2)).toEqual(box(260, 180, 380, 300, 2));
    const tiny3 = newBox(3, 5, 0);
    expect([tooSmall(tiny3), clampBox(tiny3, 3, 5)]).toEqual([false, tiny3]);
    expect(newBox(1, 1, 0)).toEqual(box(0, 0, 1, 1, 0));

    const b = box(100, 100, 200, 150, 1);
    expect(nudge(b, 1, 0, W, H)).toEqual(box(101, 100, 201, 150, 1));
    expect(nudge(b, -10, 10, W, H)).toEqual(box(90, 110, 190, 160, 1));
    expect(nudge(box(0, 0, 50, 50), -1, -10, W, H)).toEqual(box(0, 0, 50, 50));
    expect(nudge(box(600, 470, 640, 480), 10, 10, W, H)).toEqual(box(600, 470, 640, 480));

    const s = box(100, 100, 200, 150);
    expect(stretch(s, 1, 0, W, H)).toEqual(box(100, 100, 201, 150));
    expect(stretch(s, -10, 10, W, H)).toEqual(box(100, 100, 190, 160));
    expect(stretch(s, 1000, 1000, W, H)).toEqual(box(100, 100, W, H));
    expect(stretch(s, -1000, -1000, W, H)).toEqual(box(100, 100, 100 + MIN_SIDE, 100 + MIN_SIDE));

    expect([fit(0, 480, 320, 240), fit(640, -1, 320, 240)]).toEqual([{ s: 0, ox: 0, oy: 0 }, { s: 0, ox: 0, oy: 0 }]);
    expect(toImage({ s: 0, ox: 10, oy: 20 }, 100, 100)).toEqual([0, 0]);
    const oversized = box(700, -20, -10, 600, 2);
    expect(dragTo({ grip: { kind: 'move', index: 0 }, from: [50, 50], start: oversized, cls: 2 }, 120, 80, W, H)).toEqual(box(0, 0, W, H, 2));
    expect(nudge(oversized, 15, -15, W, H)).toEqual(box(0, 0, W, H, 2));
    expect(stretch(box(W + 10, H + 5, W + 20, H + 15), -5, -5, W, H)).toEqual(box(W, H, W, H));
  });
});

describe('History', () => {
  it('undoes/redoes in order, coalesces matching kinds, and caps at HISTORY_MAX', () => {
    const h = new History<string>();
    h.record('a');
    h.record('b');
    expect([h.undo('c'), h.undo('b'), h.undo('a')]).toEqual(['b', 'a', undefined]);
    expect([h.redo('a'), h.redo('b'), h.redo('c')]).toEqual(['b', 'c', undefined]);
    h.undo('c');
    h.record('b');
    expect(h.future).toEqual([]);

    const hn = new History<number>();
    hn.record(0, 'move 1');
    hn.record(1, 'move 1');
    hn.record(2, 'move 1');
    hn.record(3, 'move 2');
    expect(hn.past).toEqual([0, 3]);
    expect(hn.undo(4)).toBe(3);
    hn.record(3, 'move 2');
    expect(hn.past).toEqual([0, 3]);
    hn.record(5, null);
    hn.record(6, null);
    expect(hn.past).toEqual([0, 3, 5, 6]);

    const cap = new History<number>();
    for (let i = 0; i < HISTORY_MAX + 5; i++) cap.record(i);
    expect([cap.past.length, cap.past[0]]).toEqual([HISTORY_MAX, 5]);
  });
});
