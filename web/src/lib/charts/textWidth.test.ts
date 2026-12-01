// @vitest-environment happy-dom
import { afterEach, describe, expect, it, vi } from 'vitest';
import { labelWidth } from './endLabels';
import { createChartEnv } from './testHelpers.testing';
import { resetTextMeasurerCache, textMeasurer } from './textWidth';

const env = createChartEnv();
afterEach(() => {
  env.teardown();
  resetTextMeasurerCache();
  delete document.documentElement.dataset.theme;
  delete document.documentElement.dataset.themeId;
  document.documentElement.style.cssText = '';
});

const stubFontStyle = (size = () => '12px') =>
  vi.spyOn(window, 'getComputedStyle').mockImplementation(
    () =>
      ({
        getPropertyValue: (prop: string) =>
          prop === '--weight-semibold' ? '600' : prop === '--weight-regular' ? '400' : prop === '--type-sm-size' ? size() : prop === '--font-sans' ? 'Geist' : '',
      }) as CSSStyleDeclaration,
  );

describe('textMeasurer', () => {
  it('falls back to labelWidth when 2D canvas is unavailable', () => {
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(null);
    expect(textMeasurer('semibold')('mAP@50')).toBe(labelWidth('mAP@50'));
  });

  it('reuses a single shared canvas and caches per-font widths across measurers', () => {
    const measureText = vi.fn((t: string) => ({ width: t.length * 7.2 }) as TextMetrics);
    const fakeCtx = { font: '', measureText } as unknown as CanvasRenderingContext2D;
    const origCreate = document.createElement.bind(document);
    let canvases = 0;
    vi.spyOn(document, 'createElement').mockImplementation(((tag: string, opts?: ElementCreationOptions) => {
      const el = origCreate(tag, opts);
      if (tag.toLowerCase() === 'canvas') {
        canvases++;
        vi.spyOn(el as HTMLCanvasElement, 'getContext').mockReturnValue(fakeCtx);
      }
      return el;
    }) as typeof document.createElement);
    stubFontStyle();

    const bold1 = textMeasurer('semibold');
    const bold2 = textMeasurer('semibold');
    const reg = textMeasurer('regular');
    expect(bold1('loss')).toBe(Math.ceil(4 * 7.2) + 4);
    expect(bold2('loss')).toBe(Math.ceil(4 * 7.2) + 4);
    expect(reg('loss')).toBe(Math.ceil(4 * 7.2));
    expect(reg('loss')).toBe(Math.ceil(4 * 7.2));
    expect(canvases).toBe(1);
    expect(measureText).toHaveBeenCalledTimes(2);
  });

  it('re-resolves font tokens when theme attributes change', () => {
    let size = '12px';
    const measureText = vi.fn(() => ({ width: size === '14px' ? 40 : 30 }) as TextMetrics);
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue({ font: '', measureText } as unknown as CanvasRenderingContext2D);
    const getCS = stubFontStyle(() => size);

    const m = textMeasurer('regular');
    document.documentElement.dataset.theme = 'dark';
    expect(m('box')).toBe(30);
    expect(getCS).toHaveBeenCalledTimes(1);
    expect(m('cls')).toBe(30);
    expect(getCS).toHaveBeenCalledTimes(1);
    size = '14px';
    document.documentElement.dataset.theme = 'light';
    expect(m('box')).toBe(40);
    expect(getCS).toHaveBeenCalledTimes(2);
  });

  it('invalidates cached widths when web fonts finish loading', async () => {
    let loaded = false;
    const measureText = vi.fn(() => ({ width: loaded ? 40 : 30 }) as TextMetrics);
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue({ font: '', measureText } as unknown as CanvasRenderingContext2D);
    stubFontStyle();

    const listeners = new Set<() => void>();
    let resolveReady!: () => void;
    const ready = new Promise<void>((r) => (resolveReady = r));
    env.patchProp(document, 'fonts', {
      value: { ready, addEventListener: (_t: string, fn: () => void) => listeners.add(fn), removeEventListener: (_t: string, fn: () => void) => listeners.delete(fn) },
    });
    env.defer(resetTextMeasurerCache);

    const m = textMeasurer('regular');
    expect(m('mAP@50')).toBe(30);
    expect(measureText).toHaveBeenCalledTimes(1);
    loaded = true;
    for (const fn of listeners) fn();
    expect(m('mAP@50')).toBe(40);
    expect(measureText).toHaveBeenCalledTimes(2);
    loaded = false;
    resolveReady();
    await ready;
    expect(m('mAP@50')).toBe(30);
    expect(measureText).toHaveBeenCalledTimes(3);
  });
});
