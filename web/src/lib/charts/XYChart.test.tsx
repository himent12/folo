// @vitest-environment happy-dom
import { flush, signal, type Signal } from 'fw';
import { afterAll, afterEach, beforeAll, describe, expect, it, vi } from 'vitest';
import XYChart, { type XYChartProps } from './XYChart';
import { createChartEnv, makeRect, sendKey, sendPtr, tapAt } from './testHelpers.testing';

const SERIES = [{ id: 'a', label: 'model A', color: 'var(--chart-1)', points: [{ x: 0, y: 0.2 }, { x: 0.5, y: 0.6 }, { x: 1, y: 0.9 }] }];
const observers = new Set<{ cb: ResizeObserverCallback; targets: Set<Element> }>();
const OrigRO = globalThis.ResizeObserver;

beforeAll(() => {
  globalThis.ResizeObserver = class {
    #rec: { cb: ResizeObserverCallback; targets: Set<Element> };
    constructor(cb: ResizeObserverCallback) {
      this.#rec = { cb, targets: new Set() };
      observers.add(this.#rec);
    }
    observe(target: Element) { this.#rec.targets.add(target); }
    unobserve(target: Element) { this.#rec.targets.delete(target); }
    disconnect() {
      this.#rec.targets.clear();
      observers.delete(this.#rec);
    }
  } as unknown as typeof ResizeObserver;
});
afterAll(() => { globalThis.ResizeObserver = OrigRO; });

const env = createChartEnv();
afterEach(() => env.teardown());

const mountXY = (
  o: {
    label?: string;
    series?: XYChartProps['series'];
    stops?: () => number[] | undefined;
    highlight?: () => string | null | undefined;
    xTicks?: number[];
    yTicks?: number[];
    strip?: XYChartProps['strip'];
    readout?: XYChartProps['readout'];
    table?: XYChartProps['table'];
    cursor?: Signal<number | null>;
  } = {},
) => {
  const readout: XYChartProps['readout'] = o.readout ?? ((cur, hint) => <span class="out">{cur() !== null ? `x=${cur()}` : (hint() ?? 'idle')}</span>);
  const table = o.table ?? { caption: 'PR', head: ['x', 'y'], rows: [['0', '0.2']] };
  return env.mount(
    () =>
      o.cursor ? (
        <XYChart label={o.label ?? 'Precision vs Recall'} series={o.series ?? SERIES} xDomain={[0, 1]} yDomain={[0, 1]} xTicks={o.xTicks ?? [0, 0.5, 1]} yTicks={o.yTicks ?? [0, 0.5, 1]} stops={o.stops?.()} highlight={o.highlight?.()} strip={o.strip} bind:cursor={o.cursor} readout={readout} table={table} />
      ) : (
        <XYChart label={o.label ?? 'Precision vs Recall'} series={o.series ?? SERIES} xDomain={[0, 1]} yDomain={[0, 1]} xTicks={o.xTicks ?? [0, 0.5, 1]} yTicks={o.yTicks ?? [0, 0.5, 1]} stops={o.stops?.()} highlight={o.highlight?.()} strip={o.strip} readout={readout} table={table} />
      ),
    { width: 480 },
  );
};

describe('XYChart', () => {
  it('hides the keyboard inspect hint on touch/phone media queries', () => {
    vi.spyOn(window, 'matchMedia').mockImplementation(
      (query: string) => ({ matches: query.includes('max-width') || query.includes('pointer: coarse'), media: query, addEventListener: () => {}, removeEventListener: () => {} }) as unknown as MediaQueryList,
    );
    const { target, svg } = mountXY();
    svg.matches = ((sel: string) => sel === ':focus-visible') as unknown as typeof svg.matches;
    svg.dispatchEvent(new FocusEvent('focus'));
    flush();
    expect(target.querySelector('.out')!.textContent).not.toContain('← → to inspect');
  });

  it('caches the SVG DOMRect across pointermove bursts and invalidates when readout height changes', async () => {
    const { target, svg } = mountXY();
    await Promise.resolve();
    const readout = target.querySelector<HTMLElement>('.readout')!;
    let readoutHeight = 20;
    Object.defineProperty(readout, 'clientHeight', { get: () => readoutHeight, configurable: true });
    const rectSpy = vi.spyOn(svg, 'getBoundingClientRect');
    sendPtr(svg, 'pointerenter');
    for (let px = 50; px < 300; px += 25) sendPtr(svg, 'pointermove', { clientX: px, clientY: 80 });
    expect(rectSpy).toHaveBeenCalledTimes(1);

    readoutHeight = 40;
    for (const o of observers)
      if (o.targets.has(readout)) o.cb([{ target: readout } as unknown as ResizeObserverEntry], {} as ResizeObserver);
    flush();
    sendPtr(svg, 'pointermove', { clientX: 100, clientY: 80 });
    expect(rectSpy).toHaveBeenCalledTimes(2);

    sendPtr(svg, 'pointerleave');
    sendPtr(svg, 'pointermove', { clientX: 120, clientY: 80 });
    expect(rectSpy).toHaveBeenCalledTimes(3);

    rectSpy.mockImplementation(() => makeRect(0, 80, 480, 240));
    sendPtr(svg, 'pointermove', { clientX: 200, clientY: 260 });
    expect(target.querySelector('.out')!.textContent).toContain('x=');
    expect(rectSpy).toHaveBeenCalledTimes(4);
    expect(OrigRO).toBeDefined();
  });

  it('ignores modifier-held arrows, consumes Escape only while active, and clears speech on blur/pointermove', () => {
    const { target, svg } = mountXY();
    const live = target.querySelector('[aria-live]')!;
    expect(sendKey(svg, 'ArrowLeft', { altKey: true }).defaultPrevented).toBe(false);
    expect(target.querySelector('.out')!.textContent).toBe('idle');
    expect(sendKey(svg, 'Escape').defaultPrevented).toBe(false);

    sendKey(svg, 'ArrowRight');
    expect(target.querySelector('.out')!.textContent).toBe('x=0');
    expect(live.textContent).not.toBe('');

    expect(sendKey(svg, 'Escape').defaultPrevented).toBe(true);
    expect(target.querySelector('.out')!.textContent).toBe('idle');
    expect(live.textContent).toBe('');

    sendKey(svg, 'End');
    expect(live.textContent).not.toBe('');
    sendPtr(svg, 'pointermove', { clientX: 120, clientY: 80 });
    expect(live.textContent).toBe('');

    sendKey(svg, 'End');
    expect(live.textContent).not.toBe('');
    svg.dispatchEvent(new FocusEvent('blur'));
    flush();
    expect(live.textContent).toBe('');
    expect(target.querySelector('.out')!.textContent).toBe('idle');

    tapAt(svg, 200, 80);
    expect(target.querySelector('.cursor.pinned')).toBeTruthy();
    env.withBlocker(Object.assign(document.createElement('div'), { className: 'info-pop open' }), () => {
      expect(sendKey(document, 'Escape', { bubbles: false }).defaultPrevented).toBe(false);
      expect(target.querySelector('.cursor.pinned')).toBeTruthy();
    });
    expect(sendKey(document, 'Escape', { bubbles: false }).defaultPrevented).toBe(true);
    expect(target.querySelector('.cursor')).toBeNull();
  });

  it('does not arm a phantom touch pin when stops is empty and clears pinned/speech on external cursor reset', () => {
    tapAt(mountXY({ label: 'Empty stops', stops: () => [], xTicks: [0, 1], yTicks: [0, 1], readout: () => <span>idle</span>, table: { caption: 'Empty', head: ['x', 'y'], rows: [] } }).svg, 200, 80);
    expect(sendKey(document, 'Escape', { bubbles: false }).defaultPrevented).toBe(false);

    const cursor = signal<number | null>(null);
    const { target, svg } = mountXY({ label: 'Synced', readout: (cur) => <span class="out">{cur() ?? 'idle'}</span>, cursor });
    const live = target.querySelector('[aria-live]')!;
    tapAt(svg, 200, 80);
    sendKey(svg, 'End');
    expect(target.querySelector('.cursor.pinned')).toBeTruthy();
    expect(live.textContent).not.toBe('');
    cursor.set(null);
    flush();
    expect(target.querySelector('.cursor')).toBeNull();
    expect(live.textContent).toBe('');
  });

  it('disables keyboard tab stop and hint when stops is empty, clears stale pins if stops disappear, and dims receded cursor dots', () => {
    const stopsSig = signal<number[]>([]);
    const highlightSig = signal<string | null>(null);
    const series = [...SERIES, { id: 'b', label: 'model B', color: 'var(--chart-2)', points: [{ x: 0, y: 0.4 }, { x: 0.5, y: 0.7 }, { x: 1, y: 0.8 }] }];
    const { target, svg } = mountXY({ label: 'Comparison', series, stops: () => stopsSig.get(), highlight: () => highlightSig.get(), table: { caption: 'Compare', head: ['x', 'y'], rows: [['0', '0.2']] } });
    expect(svg.getAttribute('tabindex')).toBe('-1');
    expect(svg.getAttribute('aria-label')).toBe('Comparison');
    svg.matches = ((sel: string) => sel === ':focus-visible') as unknown as typeof svg.matches;
    svg.dispatchEvent(new FocusEvent('focus'));
    flush();
    expect(target.querySelector('.out')!.textContent).toBe('idle');

    stopsSig.set([0, 0.5, 1]);
    highlightSig.set('a');
    flush();
    expect(svg.getAttribute('tabindex')).toBe('0');
    expect(svg.getAttribute('aria-label')).toContain('arrow keys');
    tapAt(svg, 240, 80);
    expect(target.querySelector('.cursor.pinned')).toBeTruthy();
    const dots = [...target.querySelectorAll<SVGCircleElement>('circle.dot')];
    expect(dots).toHaveLength(2);
    expect([dots[0]!.style.fill, dots[1]!.style.fill]).toEqual(['var(--chart-1)', 'var(--chart-context)']);

    stopsSig.set([]);
    flush();
    expect(target.querySelector('.cursor')).toBeNull();
    expect(sendKey(document, 'Escape', { bubbles: false }).defaultPrevented).toBe(false);
  });

  it('ignores non-finite points, whiskers, and strip values without emitting NaN in SVG attributes', () => {
    const { target, svg } = mountXY({
      label: 'Non-finite resilience',
      series: [{ id: 'a', label: 'model A', color: 'var(--chart-1)', points: [{ x: NaN, y: 0.2 }, { x: 0.2, y: Infinity }, { x: 0.5, y: 0.6, lo: NaN, hi: Infinity }, { x: 0.8, y: 0.9, lo: 0.7, hi: 0.95 }] }],
      stops: () => [NaN, 0.5, Infinity, 0.8],
      strip: { items: [{ x0: 0.45, x1: 0.55, v: NaN }, { x0: 0.55, x1: 0.65, v: -5 }, { x0: 0.75, x1: 0.85, v: 4 }], unit: 'detections' },
      readout: (cur) => <span class="out">{cur() ?? 'idle'}</span>,
      table: { caption: 'Non-finite', head: ['x', 'y'], rows: [['0.5', '0.6']] },
    });
    expect(svg.innerHTML).not.toContain('NaN');
    expect(svg.innerHTML).not.toContain('Infinity');
    expect(target.querySelectorAll('g.whisker')).toHaveLength(1);
    sendKey(svg, 'ArrowRight');
    expect(target.querySelector('.out')!.textContent).toBe('0.5');
  });
});
