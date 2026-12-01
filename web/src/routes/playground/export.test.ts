// @vitest-environment happy-dom
import { afterEach, describe, expect, it, vi } from 'vitest';
import { pendingBlobRevokeCount, revokePendingBlobUrls } from '$lib/tableExport';
import { compareBadgeText, drawAnnotations, exportComparePng, exportDetectionsJson, exportFilename } from './export';
import { visibleTruthBoxes } from './exportActions';
import { cleanupPlayground, makeFileSource, mockCanvas2d, mockDownloads } from './testHelpers';

afterEach(cleanupPlayground);

describe('playground/export', () => {
  it('normalizes filenames, formats compare captions, and filters truth boxes by hidden classes', () => {
    expect(exportFilename('Sample Image (01) vs Model B', 'png')).toBe('sample-image-01-vs-model-b.png');
    expect(exportFilename('Sample Image (01)', 'json')).toBe('sample-image-01.json');
    expect(exportFilename('   ', 'png')).toBe('export.png');

    expect(compareBadgeText('A', 'shapes-s', 1, 14.2)).toBe('A · shapes-s · 1 det · 14.2 ms');
    expect(compareBadgeText('B', 'shapes-n', 4, null)).toBe('B · shapes-n · 4 dets');
    expect(compareBadgeText('B', 'shapes-n', null, null)).toBe('B · shapes-n · unavailable');

    const truth = [
      { class: 0, x1: 0, y1: 0, x2: 10, y2: 10 },
      { class: 1, x1: 20, y1: 20, x2: 30, y2: 30 },
      { class: 2, x1: 40, y1: 40, x2: 50, y2: 50 },
    ];
    expect(visibleTruthBoxes(truth, null).map((b) => b.class)).toEqual([0, 1, 2]);
    expect(visibleTruthBoxes(truth, new Set([1, 2])).map((b) => b.class)).toEqual([1, 2]);
    expect(visibleTruthBoxes(truth, new Set([0, 1])).map((b) => b.class)).toEqual([0, 1]);
  });

  it('draws ground-truth boxes, predicted boxes, and label chips onto a 2D canvas context', () => {
    const { ctx, calls } = mockCanvas2d({ stubPrototype: false });
    drawAnnotations(
      ctx,
      {
        boxes: [
          { class: 0, x1: 20, y1: 40, x2: 120, y2: 140, score: 0.91 },
          { class: 1, x1: 200, y1: 80, x2: 300, y2: 180, score: 0.77 },
        ],
        truth: [{ class: 0, x1: 18, y1: 38, x2: 118, y2: 138 }],
        classes: ['circle', 'square'],
        labels: true,
        scores: true,
      },
      { ox: 0, oy: 0, width: 640, height: 480 },
    );
    expect(calls).toContain('setLineDash');
    expect(calls.filter((c) => c === 'strokeRect')).toHaveLength(5);
    expect(calls).toContain('fillText:circle 0.91');
    expect(calls).toContain('fillText:square 0.77');
  });

  it('downloads structured JSON via Blob object URL and revokes it', () => {
    const dl = mockDownloads('blob:mock-json-');
    expect(exportDetectionsJson('frame-01-shapes-s', { model_id: 'm_1', boxes: [] })).toBe(true);
    expect(dl.createUrl).toHaveBeenCalledTimes(1);
    expect(dl.clickSpy).toHaveBeenCalledTimes(1);
    expect(pendingBlobRevokeCount()).toBe(1);
    revokePendingBlobUrls();
    expect(pendingBlobRevokeCount()).toBe(0);
    expect(dl.revokeUrl).toHaveBeenCalledWith('blob:mock-json-1');
  });

  it('renders a side-by-side compare canvas with both panes, captions, and clean blob download', async () => {
    let canvasW = 0;
    let canvasH = 0;
    const { ctx, texts, drawImageCalls } = mockCanvas2d({ stubPrototype: false });
    const origCreate = document.createElement.bind(document);
    vi.spyOn(document, 'createElement').mockImplementation(((tag: string) => {
      const el = origCreate(tag);
      if (tag === 'canvas') {
        const c = el as HTMLCanvasElement;
        vi.spyOn(c, 'getContext').mockReturnValue(ctx);
        vi.spyOn(c, 'toBlob').mockImplementation((cb) => {
          canvasW = c.width;
          canvasH = c.height;
          cb(new Blob(['png-bytes'], { type: 'image/png' }));
        });
      }
      return el;
    }) as typeof document.createElement);

    vi.stubGlobal('createImageBitmap', vi.fn(async () => ({ width: 320, height: 240, close: vi.fn() })));
    const dl = mockDownloads('blob:side-by-side-png-');

    const ok = await exportComparePng({
      source: makeFileSource('frame.png', { file: new File(['x'], 'frame.png', { type: 'image/png' }), width: 320, height: 240 }),
      src: null, width: 320, height: 240, view: 'side-by-side', splitPct: 50,
      layerA: { boxes: [{ class: 0, x1: 10, y1: 10, x2: 50, y2: 50, score: 0.9 }], classes: ['circle'], labels: true, scores: true, caption: compareBadgeText('A', 'shapes-s', 1, 12) },
      layerB: { boxes: [], classes: ['circle'], labels: true, scores: true, caption: compareBadgeText('B', 'shapes-n', null, null) },
      filenameBase: 'frame-shapes-s-vs-shapes-n',
    });
    expect(ok).toBe(true);
    expect([canvasW, canvasH]).toEqual([644, 272]);
    expect(drawImageCalls).toEqual([[0, 32, 320, 240], [324, 32, 320, 240]]);
    expect(texts).toContain('A · shapes-s · 1 det · 12.0 ms');
    expect(texts).toContain('B · shapes-n · unavailable');
    expect(dl.clickSpy).toHaveBeenCalledTimes(1);
    expect(pendingBlobRevokeCount()).toBe(1);
    revokePendingBlobUrls();
    expect(pendingBlobRevokeCount()).toBe(0);
  });
});
