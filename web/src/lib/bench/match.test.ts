import { describe, expect, it } from 'vitest';
import { MockApi } from '../api/mock/index';
import { iou, matchImage } from './match';

const box = (c: number, x1: number, y1: number, x2: number, y2: number, score?: number) => ({ class: c, x1, y1, x2, y2, ...(score === undefined ? {} : { score }) });

describe('iou & matchImage', () => {
  it('computes IoU, matches greedily by score, and resolves IoU ties to the later true box', () => {
    expect(iou(box(0, 0, 0, 10, 10), box(0, 0, 0, 10, 10))).toBe(1);
    expect(iou(box(0, 0, 0, 10, 10), box(0, 5, 0, 15, 10))).toBeCloseTo(50 / 150);
    expect(iou(box(0, 0, 0, 10, 10), box(0, 20, 20, 30, 30))).toBe(0);

    const m = matchImage(
      [box(0, 0, 0, 10, 10), box(1, 50, 50, 60, 60), box(0, 100, 100, 110, 110)],
      [box(0, 1, 0, 11, 10, 0.4), box(0, 0, 0, 10, 10, 0.9), box(0, 50, 50, 60, 60, 0.8), box(0, 100, 100, 104, 104, 0.7)],
    );
    expect(m.detections.map((d) => d.truth)).toEqual([null, 0, null, null]);
    expect([m.found, m.missed, m.wrong]).toEqual([[1, null, null], 2, 3]);

    const tie = matchImage([box(0, 0, 0, 10, 10), box(0, 5, 0, 15, 10)], [box(0, 0, 0, 15, 10, 0.9), box(0, 0, 0, 10, 10, 0.8)]);
    expect(tie.detections.map((d) => d.truth)).toEqual([1, 0]);
    expect([tie.missed, tie.wrong]).toEqual([0, 0]);
  });

  it('agrees with the counts the server sends for every image of an entry', async () => {
    const api = new MockApi('normal', 0);
    for (const [b, e] of [['bn_3c90', 'be_f101'], ['bn_3c90', 'be_f104'], ['bn_7a41', 'be_p201']] as const) {
      for (const im of (await api.benchEntryImages(b, e, { limit: 1000 })).images) {
        const m = matchImage(im.image.boxes, im.detections);
        expect([m.missed, m.wrong]).toEqual([im.missed, im.wrong]);
      }
    }
  });
});
