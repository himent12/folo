// @vitest-environment happy-dom
import { flush as flushSync, signal } from 'fw';
import { afterEach, describe, expect, it } from 'vitest';
import Histogram, { binAt, categoryBars, edgeX, type HistogramProps } from './Histogram.tsx';
import { createChartEnv, makeRect, sendKey, sendPtr, tapAt } from './testHelpers.testing';

const env = createChartEnv();
afterEach(() => env.teardown());

const mountHist = (props: Partial<HistogramProps> = {}, width?: number) =>
  env.mount(
    () => <Histogram edges={[0, 0.05, 0.1, 1]} counts={[30, 50, 20]} label="Box sizes" unit="boxes" yLabel="Boxes" {...props} />,
    width !== undefined ? { width, plotSelector: '.hist', protoWidth: true } : {},
  );

const readoutOf = (t: Element) => t.querySelector('.readout')?.textContent?.replace(/\s+/g, ' ').trim();

describe('Histogram geometry', () => {
  it('spaces category bins evenly, maps edgeX proportionally/clamped, and resolves binAt across gaps', () => {
    expect(categoryBars(4, 40, 440)).toEqual([{ x: 40, w: 100 }, { x: 140, w: 100 }, { x: 240, w: 100 }, { x: 340, w: 100 }]);
    expect(categoryBars(0, 0, 100)).toEqual([]);

    const edges = [0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1];
    const bars = categoryBars(7, 0, 700);
    expect(edgeX(edges, bars, 0.05)).toBeCloseTo(300);
    expect(edgeX(edges, bars, 0)).toBe(0);
    expect(edgeX(edges, bars, 1)).toBe(700);
    expect(edgeX(edges, bars, 0.35)).toBeCloseTo(550);
    expect(edgeX(edges, bars, -1)).toBe(0);
    expect(edgeX(edges, bars, 3)).toBe(700);

    const gapped = [{ x: 40, w: 10 }, { x: 51, w: 30 }, { x: 82, w: 4 }];
    expect([45, 60, 84, 50.4, 50.8, 87, 10, 200].map((px) => binAt(gapped, px))).toEqual([0, 1, 2, 0, 1, 2, null, null]);
  });
});

describe('Histogram', () => {
  it('draws evenly spaced named categories with bar height as count', () => {
    const { svg } = mountHist({ binLabel: (lo, hi) => (hi >= 1 ? `≥${lo * 100}%` : `${lo * 100}–${hi * 100}%`) }, 340);
    expect(svg).not.toBeNull();
    expect([...svg.querySelectorAll('text.tick')].map((t) => t.textContent)).toEqual(expect.arrayContaining(['0–5%', '5–10%', '≥10%']));
    const xs = [...svg.querySelectorAll('path.bar')].map((p) => Number(p.getAttribute('d')!.match(/^M([\d.]+)/)![1]));
    expect(xs[1]! - xs[0]!).toBeCloseTo(xs[2]! - xs[1]!);
  });

  it('keeps the hidden data table with every bin, count and share', () => {
    const { target } = mountHist({ binLabel: (lo, hi) => `${lo * 100}–${hi * 100}%` });
    expect([...target.querySelectorAll('tbody tr')].map((r) => [...r.children].map((x) => x.textContent).join(' '))).toEqual([
      '0–5% 30 30.0%',
      '5–10% 50 50.0%',
      '10–100% 20 20.0%',
    ]);
  });

  it('reads a bin out in the row when the keyboard moves to it, with its actual count', () => {
    const { target, svg } = mountHist({}, 400);
    expect(readoutOf(target)).toBe('100 boxes');
    svg.dispatchEvent(new FocusEvent('focus'));
    sendKey(svg, 'ArrowRight');
    expect(readoutOf(target)).toContain('50 boxes');
    expect(readoutOf(target)).toContain('50.0%');
    sendKey(svg, 'Escape');
    expect(readoutOf(target)).toBe('100 boxes');
  });

  it('consumes Escape only while active, defers to open popovers, steps 5 bins on Shift+Arrow, and stays idle when shrunk to empty', () => {
    const counts = signal([0, 30, 50, 20, 10, 5, 15]);
    const edges = signal([0, 0.02, 0.05, 0.1, 0.2, 0.4, 0.7, 1]);
    const outOfBoundsLabels: number[] = [];
    const { target, svg } = env.mount(
      () => (
        <Histogram
          edges={edges.get()}
          counts={counts.get()}
          binLabel={(lo, hi, i) => {
            if (i >= counts.peek().length) outOfBoundsLabels.push(i);
            return `${lo}–${hi}`;
          }}
          label="Box sizes"
          unit="boxes"
        />
      ),
      { width: 400, plotSelector: '.hist', protoWidth: true },
    );

    expect(sendKey(svg, 'Escape').defaultPrevented).toBe(false);
    expect(sendKey(svg, 'ArrowLeft', { altKey: true }).defaultPrevented).toBe(false);
    expect(readoutOf(target)).toBe('130 boxes');

    sendKey(svg, 'ArrowRight');
    expect(readoutOf(target)).toContain('30 boxes');
    sendKey(svg, 'ArrowRight', { shiftKey: true });
    expect(readoutOf(target)).toContain('15 boxes');

    env.withBlocker(Object.assign(document.createElement('div'), { className: 'info-pop open' }), () => {
      expect(sendKey(svg, 'Escape').defaultPrevented).toBe(false);
      expect(readoutOf(target)).toContain('15 boxes');
    });

    expect(sendKey(svg, 'Escape').defaultPrevented).toBe(true);
    expect(readoutOf(target)).toBe('130 boxes');

    sendKey(svg, 'ArrowLeft');
    expect(readoutOf(target)).toContain('15 boxes');
    expect(sendKey(svg, 'Escape').defaultPrevented).toBe(true);

    svg.getBoundingClientRect = () => makeRect(0, 0, 400, 160);
    tapAt(svg, 36 + 4.5 * (360 / 7), 80);
    expect(readoutOf(target)).toContain('10 boxes');

    edges.set([0, 0.5, 1]);
    counts.set([10, 15]);
    flushSync();
    expect(readoutOf(target)).toBe('25 boxes');
    expect(sendKey(document, 'Escape', { bubbles: false }).defaultPrevented).toBe(false);
    expect(sendKey(svg, 'Escape').defaultPrevented).toBe(false);
    expect(outOfBoundsLabels).toEqual([]);

    edges.set([]);
    counts.set([]);
    flushSync();
    expect(svg.getAttribute('tabindex')).toBe('-1');
    svg.dispatchEvent(new FocusEvent('focus'));
    flushSync();
    expect(readoutOf(target)).toBe('0 boxes');
    expect(outOfBoundsLabels).toEqual([]);
  });

  it('self-heals cached SVG rect on pointermove after an external vertical layout shift', () => {
    const { target, svg } = mountHist({ edges: [0, 0.25, 0.5, 0.75, 1], counts: [10, 20, 30, 40] }, 400);
    let top = 0;
    svg.getBoundingClientRect = () => makeRect(0, top, 400, 160);
    sendPtr(svg, 'pointerenter', { clientX: 80, clientY: 80, pointerType: 'mouse' });
    sendPtr(svg, 'pointermove', { clientX: 80, clientY: 80, pointerType: 'mouse' });
    expect(readoutOf(target)).toContain('10 boxes');
    top = 250;
    sendPtr(svg, 'pointermove', { clientX: 350, clientY: 330, pointerType: 'mouse' });
    expect(readoutOf(target)).toContain('40 boxes');
  });
});
