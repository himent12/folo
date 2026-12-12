// @vitest-environment happy-dom
// Consolidated DOM suites for ConfusionMatrix, Histogram, XYChart, LossOptions, and Sparkline.
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { flush as flushSync, signal, tick, type Signal } from 'fw';
import { afterAll, afterEach, beforeAll, describe, expect, it, vi } from 'vitest';
import ConfusionMatrix, { type ConfusionMatrixApi, type ConfusionMatrixProps } from './ConfusionMatrix';
import Histogram, { binAt, categoryBars, edgeX, type HistogramProps } from './Histogram.tsx';
import LossOptions, { type LossOptionsProps } from './LossOptions';
import Sparkline, { sparklinePaths } from './Sparkline';
import { createChartEnv, makeRect, sendKey, sendPtr, tapAt } from './testHelpers.testing';
import XYChart, { type XYChartProps } from './XYChart';

const env = createChartEnv();
afterEach(() => env.teardown());
const roObservers = new Set<{ cb: ResizeObserverCallback; targets: Set<Element> }>();
const OrigRO = globalThis.ResizeObserver;
beforeAll(() => {
  globalThis.ResizeObserver = class {
    #rec: { cb: ResizeObserverCallback; targets: Set<Element> };
    constructor(cb: ResizeObserverCallback) { this.#rec = { cb, targets: new Set() }; roObservers.add(this.#rec); }
    observe(t: Element) { this.#rec.targets.add(t); }
    unobserve(t: Element) { this.#rec.targets.delete(t); }
    disconnect() { this.#rec.targets.clear(); roObservers.delete(this.#rec); }
  } as unknown as typeof ResizeObserver;
});
afterAll(() => { globalThis.ResizeObserver = OrigRO; });

describe('ConfusionMatrix', () => {
  const mountCM = (props: ConfusionMatrixProps) => {
    let api!: ConfusionMatrixApi;
    const { target } = env.mount(() => <ConfusionMatrix {...props} expose={(a) => (api = a)} />);
    return { target, reveal: (r: number, c: number) => api.reveal(r, c), cell: (r: number, c: number) => target.querySelector<HTMLElement>(`[data-r="${r}"][data-c="${c}"]`)! };
  };

  it('keeps focus and reverses instant column jumps before the browser delivers a scroll event', async () => {
    const { target } = env.mount(
      () => <ConfusionMatrix classes={['cat', 'dog']} matrix={[[8, 1, 1], [2, 6, 2], [1, 0, 0]]} minCell={32} />,
      { width: 166, plotSelector: '.cm', protoWidth: true },
    );
    await tick(); flushSync();
    const grid = target.querySelector<HTMLElement>('.cm')!, jump = target.querySelector<HTMLButtonElement>('.jump')!;
    vi.stubGlobal('matchMedia', () => ({ matches: true }));
    Object.defineProperty(grid, 'scrollWidth', { value: 200 });
    grid.scrollTo = (o: ScrollToOptions | number = {}) => {
      grid.scrollLeft = Math.min(34, typeof o === 'number' ? o : o.left ?? 0);
    };
    jump.focus();
    jump.click(); flushSync();
    expect(jump.textContent).toContain('First columns');
    const labels = target.querySelector<HTMLElement>('.headers')!;
    expect(labels.scrollLeft).toBe(34);
    expect(grid.querySelector('[tabindex="0"]')?.getAttribute('data-c')).toBe('2');
    jump.click(); flushSync();
    expect(grid.scrollLeft).toBe(0);
    expect(labels.scrollLeft).toBe(0);
    expect(jump.textContent).toContain('Background');
    expect(document.activeElement).toBe(jump);
    expect(grid.querySelector('[tabindex="0"]')?.getAttribute('data-c')).toBe('0');
    const next = target.querySelector<HTMLButtonElement>('button[aria-label^="Next columns"]')!;
    next.focus();
    next.click(); flushSync();
    expect(next.getAttribute('aria-disabled')).toBe('true');
    expect(document.activeElement).toBe(next);
    expect(grid.querySelector('[tabindex="0"]')?.getAttribute('data-c')).toBe('1');
  });

  it('reveals active cells, formats whole-percentage labels/aria, delegates pointer/focus, and throttles scroll', () => {
    const a = mountCM({ classes: ['cat', 'dog'], matrix: [[8, 1, 1], [2, 6, 2], [1, 0, 0]], minCell: 32 });
    a.reveal(1, 2); flushSync();
    const c = a.cell(1, 2);
    expect(document.activeElement).toBe(c);
    expect(c.classList.contains('pin')).toBe(true);
    expect(c.tabIndex).toBe(0);
    expect(a.target.querySelectorAll('.cell.pin').length).toBe(1);
    expect(a.target.querySelector('.readout')!.textContent).toMatch(/dog\s+missed:\s+2 of\s+10\s+\(20%\)/);
    env.teardown();

    const b = mountCM({ classes: ['bolt', 'nut', 'bearing'], matrix: [[40, 0, 0, 0], [0, 30, 0, 0], [2, 5, 50, 3], [1, 0, 0, 0]], minCell: 32 });
    expect([b.cell(2, 1).textContent!.trim(), b.cell(2, 3).textContent!.trim(), b.cell(2, 2).textContent!.trim()]).toEqual(['8', '5', '83']);
    expect(b.cell(2, 0).getAttribute('aria-label')).toBe('bearing predicted as bolt: 2 of 60, 3%');
    expect(b.cell(0, 1).getAttribute('aria-label')).toBe('bolt predicted as nut: 0 of 40, 0%');
    expect(b.cell(3, 0).getAttribute('aria-label')).toBe('False detection of bolt: 1 of 1 false detection, 100%');
    expect(b.cell(3, 3).getAttribute('aria-label')).toContain('not applicable');
    for (const el of b.target.querySelectorAll('.cell:not([data-r="3"][data-c="3"])')) expect(el.getAttribute('aria-label')).toMatch(/: \d+ of \d+(?: false detections?)?, (<1|\d+)%$/);
    env.teardown();

    vi.useFakeTimers(); env.defer(() => vi.useRealTimers());
    const d = mountCM({ classes: ['cat', 'dog'], matrix: [[8, 2, 0], [1, 9, 0], [0, 0, 0]], minCell: 32 });
    const grid = d.target.querySelector<HTMLElement>('.cm')!, c00 = d.cell(0, 0), c00Val = c00.querySelector<HTMLElement>('.v')!, c01 = d.cell(0, 1);
    sendPtr(c00, 'pointermove', { relatedTarget: grid });
    expect(c00.classList.contains('hl')).toBe(true);
    expect(d.target.querySelector('.readout')!.textContent).toMatch(/cat\s+predicted as\s+cat/);
    sendPtr(c00, 'pointerout', { relatedTarget: c00Val });
    sendPtr(c00Val, 'pointerover', { relatedTarget: c00 });
    expect(c00.classList.contains('hl')).toBe(true);
    c01.dispatchEvent(new FocusEvent('focusin', { bubbles: true })); flushSync();
    expect(c01.classList.contains('pin')).toBe(true);
    sendPtr(c00, 'pointerout', { relatedTarget: d.target });
    expect(d.target.querySelector('.readout')!.textContent).toMatch(/cat\s+predicted as\s+dog/);
    c01.dispatchEvent(new FocusEvent('focusout', { bubbles: true, relatedTarget: d.target })); flushSync();
    expect(d.target.querySelectorAll('.cell.pin')).toHaveLength(0);
    const rafSpy = vi.spyOn(window, 'requestAnimationFrame');
    for (let i = 0; i < 3; i++) grid.dispatchEvent(new Event('scroll'));
    expect(rafSpy).toHaveBeenCalledTimes(1);
    vi.advanceTimersByTime(20);
  });

  it('distinguishes correct predictions from errors inside the collapsed diagonal', () => {
    const cm = mountCM({ classes: ['Other', 'Other'], classIds: [3, -1], groupedCorrect: 6,
      matrix: [[1, 2, 0], [1, 9, 0], [0, 1, 0]], minCell: 32 });
    cm.reveal(1, 1); flushSync();
    const detail = '6 correct · 3 confused with another grouped class';
    expect(cm.cell(1, 1).getAttribute('aria-label')).toContain(detail);
    expect(cm.target.querySelector('.readout')!.textContent).toContain(detail);
    expect(cm.cell(0, 0).getAttribute('aria-label')).not.toContain('grouped');
  });

  it('keeps the keyboard reading when a scroll puts another cell under the mouse', () => {
    const { target, cell } = mountCM({ classes: ['cat', 'dog'], matrix: [[8, 1, 1], [2, 6, 2], [1, 0, 0]], minCell: 32 });
    const position = { clientX: 110, clientY: 350, pointerType: 'mouse' };
    sendPtr(cell(0, 2), 'pointerdown', position);
    cell(0, 2).focus();
    sendKey(cell(0, 2), 'ArrowDown');
    sendPtr(cell(0, 0), 'pointerover', position);
    sendPtr(cell(0, 0), 'pointermove', position);
    expect(document.activeElement).toBe(cell(1, 2));
    expect(target.querySelector('.readout')!.textContent).toMatch(/dog missed: 2 of 10/);
    sendPtr(cell(0, 0), 'pointermove', { ...position, clientX: 111 });
    expect(target.querySelector('.readout')!.textContent).toContain('cat predicted as cat');
    sendPtr(cell(0, 0), 'pointerout', { relatedTarget: target });
    expect(target.querySelector('.readout')!.textContent).toContain('dog missed');
  });

  it('supports Ctrl+Home/End, Escape blockers, ignores Alt+Arrow, and clamps roving focus when classes shrink', () => {
    const classes = signal(['cat', 'dog', 'bird']), matrix = signal([[8, 1, 0, 1], [1, 7, 1, 1], [0, 1, 9, 0], [1, 0, 0, 0]]);
    const { target } = env.mount(() => <ConfusionMatrix classes={classes.get()} matrix={matrix.get()} minCell={32} />);
    const grid = target.querySelector<HTMLElement>('.cm')!, cell = (r: number, c: number) => target.querySelector<HTMLElement>(`[data-r="${r}"][data-c="${c}"]`)!;
    expect(sendKey(grid, 'ArrowLeft', { altKey: true }).defaultPrevented).toBe(false);
    expect(sendKey(grid, 'Escape').defaultPrevented).toBe(false);
    sendKey(grid, 'End', { ctrlKey: true });
    const lastCell = cell(3, 3);
    expect(lastCell.tabIndex).toBe(0);
    expect(document.activeElement).toBe(lastCell);
    expect(lastCell.classList.contains('pin')).toBe(true);
    env.withBlocker(Object.assign(document.createElement('div'), { className: 'info-pop open' }), () => {
      expect(sendKey(grid, 'Escape').defaultPrevented).toBe(false);
      expect(lastCell.classList.contains('pin')).toBe(true);
    });
    expect(sendKey(grid, 'Escape').defaultPrevented).toBe(true);
    expect(target.querySelectorAll('.cell.pin')).toHaveLength(0);
    lastCell.dispatchEvent(new MouseEvent('click', { bubbles: true })); flushSync();
    expect(lastCell.classList.contains('pin')).toBe(true);
    sendKey(grid, 'Escape');
    expect(target.querySelectorAll('.cell.pin')).toHaveLength(0);
    sendKey(grid, 'ArrowRight');
    expect(lastCell.classList.contains('pin')).toBe(true);

    classes.set(['cat']); matrix.set([[5, 1], [0, 0]]); flushSync();
    const clampedCell = cell(1, 1);
    expect(clampedCell.tabIndex).toBe(0);
    expect(document.activeElement).toBe(clampedCell);
    expect(target.querySelectorAll('.cell[tabindex="0"]')).toHaveLength(1);
    env.withBlocker(document.createElement('button'), () => {
      const outside = document.body.lastElementChild as HTMLButtonElement;
      outside.focus();
      classes.set([]); matrix.set([[0]]); flushSync();
      expect(document.activeElement).toBe(outside);
      expect(cell(0, 0).tabIndex).toBe(0);
    });
    classes.set(['cat', 'dog']); matrix.set([[8, 1, 1], [1, 7, 2], [0, 0, 0]]); flushSync();
    sendKey(grid, 'End', { ctrlKey: true }); expect(cell(2, 2).tabIndex).toBe(0);
    sendKey(grid, 'Home', { ctrlKey: true }); expect(cell(0, 0).tabIndex).toBe(0);
  });
});

describe('Histogram', () => {
  const mountHist = (props: Partial<HistogramProps> = {}, width?: number) =>
    env.mount(() => <Histogram edges={[0, 0.05, 0.1, 1]} counts={[30, 50, 20]} label="Box sizes" unit="boxes" yLabel="Boxes" {...props} />, width !== undefined ? { width, plotSelector: '.hist', protoWidth: true } : {});
  const readoutOf = (t: Element) => t.querySelector('.readout')?.textContent?.replace(/\s+/g, ' ').trim();

  it('computes category geometry, draws spaced bars, keeps SR table, and reads keyboard/pointer bins with rect self-healing', () => {
    expect(categoryBars(4, 40, 440)).toEqual([{ x: 40, w: 100 }, { x: 140, w: 100 }, { x: 240, w: 100 }, { x: 340, w: 100 }]);
    expect(categoryBars(0, 0, 100)).toEqual([]);
    const bars = categoryBars(7, 0, 700), edges7 = [0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1];
    expect(edgeX(edges7, bars, 0.05)).toBeCloseTo(300);
    expect([edgeX(edges7, bars, 0), edgeX(edges7, bars, 1), edgeX(edges7, bars, -1), edgeX(edges7, bars, 3)]).toEqual([0, 700, 0, 700]);
    expect(edgeX(edges7, bars, 0.35)).toBeCloseTo(550);
    const gapped = [{ x: 40, w: 10 }, { x: 51, w: 30 }, { x: 82, w: 4 }];
    expect([45, 60, 84, 50.4, 50.8, 87, 10, 200].map((px) => binAt(gapped, px))).toEqual([0, 1, 2, 0, 1, 2, null, null]);

    const a = mountHist({ binLabel: (lo, hi) => (hi >= 1 ? `≥${lo * 100}%` : `${lo * 100}–${hi * 100}%`) }, 340);
    expect(a.svg).not.toBeNull();
    expect([...a.svg.querySelectorAll('text.tick')].map((t) => t.textContent)).toEqual(expect.arrayContaining(['0–5%', '5–10%', '≥10%']));
    const xs = [...a.svg.querySelectorAll('path.bar')].map((p) => Number(p.getAttribute('d')!.match(/^M([\d.]+)/)![1]));
    expect(xs[1]! - xs[0]!).toBeCloseTo(xs[2]! - xs[1]!);
    env.teardown();

    const b = mountHist({ binLabel: (lo, hi) => `${lo * 100}–${hi * 100}%` });
    expect([...b.target.querySelectorAll('tbody tr')].map((r) => [...r.children].map((x) => x.textContent).join(' '))).toEqual(['0–5% 30 30.0%', '5–10% 50 50.0%', '10–100% 20 20.0%']);
    env.teardown();

    const c = mountHist({}, 400);
    expect(readoutOf(c.target)).toBe('100 boxes');
    c.svg.dispatchEvent(new FocusEvent('focus'));
    sendKey(c.svg, 'ArrowRight');
    expect(readoutOf(c.target)).toContain('50 boxes');
    expect(readoutOf(c.target)).toContain('50.0%');
    sendKey(c.svg, 'Escape');
    expect(readoutOf(c.target)).toBe('100 boxes');
    env.teardown();

    const d = mountHist({ edges: [0, 0.25, 0.5, 0.75, 1], counts: [10, 20, 30, 40] }, 400);
    let top = 0;
    d.svg.getBoundingClientRect = () => makeRect(0, top, 400, 160);
    sendPtr(d.svg, 'pointerenter', { clientX: 80, clientY: 80, pointerType: 'mouse' });
    sendPtr(d.svg, 'pointermove', { clientX: 80, clientY: 80, pointerType: 'mouse' });
    expect(readoutOf(d.target)).toContain('10 boxes');
    top = 250;
    sendPtr(d.svg, 'pointermove', { clientX: 350, clientY: 330, pointerType: 'mouse' });
    expect(readoutOf(d.target)).toContain('40 boxes');
  });

  it('handles Escape blockers, Shift+Arrow stepping, touch pin, and shrinking to empty without out-of-bounds calls', () => {
    const counts = signal([0, 30, 50, 20, 10, 5, 15]), edges = signal([0, 0.02, 0.05, 0.1, 0.2, 0.4, 0.7, 1]), outOfBounds: number[] = [];
    const { target, svg } = env.mount(() => <Histogram edges={edges.get()} counts={counts.get()} binLabel={(lo, hi, i) => { if (i >= counts.peek().length) outOfBounds.push(i); return `${lo}–${hi}`; }} label="Box sizes" unit="boxes" />, { width: 400, plotSelector: '.hist', protoWidth: true });
    expect(sendKey(svg, 'Escape').defaultPrevented).toBe(false);
    expect(sendKey(svg, 'ArrowLeft', { altKey: true }).defaultPrevented).toBe(false);
    expect(readoutOf(target)).toBe('130 boxes');
    sendKey(svg, 'ArrowRight'); expect(readoutOf(target)).toContain('30 boxes');
    sendKey(svg, 'ArrowRight', { shiftKey: true }); expect(readoutOf(target)).toContain('15 boxes');
    env.withBlocker(Object.assign(document.createElement('div'), { className: 'info-pop open' }), () => {
      expect(sendKey(svg, 'Escape').defaultPrevented).toBe(false);
      expect(readoutOf(target)).toContain('15 boxes');
    });
    expect(sendKey(svg, 'Escape').defaultPrevented).toBe(true);
    expect(readoutOf(target)).toBe('130 boxes');
    sendKey(svg, 'ArrowLeft'); expect(readoutOf(target)).toContain('15 boxes');
    expect(sendKey(svg, 'Escape').defaultPrevented).toBe(true);
    svg.getBoundingClientRect = () => makeRect(0, 0, 400, 160);
    tapAt(svg, 36 + 4.5 * (360 / 7), 80);
    expect(readoutOf(target)).toContain('10 boxes');
    edges.set([0, 0.5, 1]); counts.set([10, 15]); flushSync();
    expect(readoutOf(target)).toBe('25 boxes');
    expect(sendKey(document, 'Escape', { bubbles: false }).defaultPrevented).toBe(false);
    expect(sendKey(svg, 'Escape').defaultPrevented).toBe(false);
    expect(outOfBounds).toEqual([]);
    edges.set([]); counts.set([]); flushSync();
    expect(svg.getAttribute('tabindex')).toBe('-1');
    svg.dispatchEvent(new FocusEvent('focus')); flushSync();
    expect(readoutOf(target)).toBe('0 boxes');
    expect(outOfBounds).toEqual([]);
  });
});

describe('XYChart', () => {
  const SERIES = [{ id: 'a', label: 'model A', color: 'var(--chart-1)', points: [{ x: 0, y: 0.2 }, { x: 0.5, y: 0.6 }, { x: 1, y: 0.9 }] }];

  const mountXY = (o: { label?: string; series?: XYChartProps['series']; stops?: () => number[] | undefined; highlight?: () => string | null | undefined; xTicks?: number[]; yTicks?: number[]; strip?: XYChartProps['strip']; readout?: XYChartProps['readout']; table?: XYChartProps['table']; cursor?: Signal<number | null> } = {}) => {
    const readout: XYChartProps['readout'] = o.readout ?? ((cur, hint) => <span class="out">{cur() !== null ? `x=${cur()}` : (hint() ?? 'idle')}</span>);
    const table = o.table ?? { caption: 'PR', head: ['x', 'y'], rows: [['0', '0.2']] };
    return env.mount(
      () => o.cursor
        ? <XYChart label={o.label ?? 'Precision vs Recall'} series={o.series ?? SERIES} xDomain={[0, 1]} yDomain={[0, 1]} xTicks={o.xTicks ?? [0, 0.5, 1]} yTicks={o.yTicks ?? [0, 0.5, 1]} stops={o.stops?.()} highlight={o.highlight?.()} strip={o.strip} bind:cursor={o.cursor} readout={readout} table={table} />
        : <XYChart label={o.label ?? 'Precision vs Recall'} series={o.series ?? SERIES} xDomain={[0, 1]} yDomain={[0, 1]} xTicks={o.xTicks ?? [0, 0.5, 1]} yTicks={o.yTicks ?? [0, 0.5, 1]} stops={o.stops?.()} highlight={o.highlight?.()} strip={o.strip} readout={readout} table={table} />,
      { width: 480 },
    );
  };

  it('hides touch hints, caches SVG rect across moves/readout resizes, and handles keyboard/touch/blockers', async () => {
    vi.spyOn(window, 'matchMedia').mockImplementation((query: string) => ({ matches: query.includes('max-width') || query.includes('pointer: coarse'), media: query, addEventListener: () => {}, removeEventListener: () => {} }) as unknown as MediaQueryList);
    const h = mountXY();
    h.svg.matches = ((sel: string) => sel === ':focus-visible') as unknown as typeof h.svg.matches;
    h.svg.dispatchEvent(new FocusEvent('focus')); flushSync();
    expect(h.target.querySelector('.out')!.textContent).not.toContain('← → to inspect');
    env.teardown();

    const c = mountXY();
    await Promise.resolve();
    const readout = c.target.querySelector<HTMLElement>('.readout')!;
    let readoutHeight = 20;
    Object.defineProperty(readout, 'clientHeight', { get: () => readoutHeight, configurable: true });
    const rectSpy = vi.spyOn(c.svg, 'getBoundingClientRect');
    sendPtr(c.svg, 'pointerenter');
    for (let px = 50; px < 300; px += 25) sendPtr(c.svg, 'pointermove', { clientX: px, clientY: 80 });
    expect(rectSpy).toHaveBeenCalledTimes(1);
    readoutHeight = 40;
    for (const o of roObservers) if (o.targets.has(readout)) o.cb([{ target: readout } as unknown as ResizeObserverEntry], {} as ResizeObserver);
    flushSync();
    sendPtr(c.svg, 'pointermove', { clientX: 100, clientY: 80 });
    expect(rectSpy).toHaveBeenCalledTimes(2);
    sendPtr(c.svg, 'pointerleave');
    sendPtr(c.svg, 'pointermove', { clientX: 120, clientY: 80 });
    expect(rectSpy).toHaveBeenCalledTimes(3);
    rectSpy.mockImplementation(() => makeRect(0, 80, 480, 240));
    sendPtr(c.svg, 'pointermove', { clientX: 200, clientY: 260 });
    expect(c.target.querySelector('.out')!.textContent).toContain('x=');
    expect(rectSpy).toHaveBeenCalledTimes(4);
    expect(OrigRO).toBeDefined();
    env.teardown();

    const k = mountXY(), live = k.target.querySelector('[aria-live]')!;
    expect(sendKey(k.svg, 'ArrowLeft', { altKey: true }).defaultPrevented).toBe(false);
    expect(k.target.querySelector('.out')!.textContent).toBe('idle');
    expect(sendKey(k.svg, 'Escape').defaultPrevented).toBe(false);
    sendKey(k.svg, 'ArrowRight');
    expect(k.target.querySelector('.out')!.textContent).toBe('x=0');
    expect(live.textContent).not.toBe('');
    expect(sendKey(k.svg, 'Escape').defaultPrevented).toBe(true);
    expect(k.target.querySelector('.out')!.textContent).toBe('idle');
    expect(live.textContent).toBe('');
    sendKey(k.svg, 'End'); expect(live.textContent).not.toBe('');
    sendPtr(k.svg, 'pointermove', { clientX: 120, clientY: 80 }); expect(live.textContent).toBe('');
    sendKey(k.svg, 'End'); expect(live.textContent).not.toBe('');
    k.svg.dispatchEvent(new FocusEvent('blur')); flushSync();
    expect(live.textContent).toBe('');
    expect(k.target.querySelector('.out')!.textContent).toBe('idle');
    tapAt(k.svg, 200, 80); expect(k.target.querySelector('.cursor.pinned')).toBeTruthy();
    env.withBlocker(Object.assign(document.createElement('div'), { className: 'info-pop open' }), () => {
      expect(sendKey(document, 'Escape', { bubbles: false }).defaultPrevented).toBe(false);
      expect(k.target.querySelector('.cursor.pinned')).toBeTruthy();
    });
    expect(sendKey(document, 'Escape', { bubbles: false }).defaultPrevented).toBe(true);
    expect(k.target.querySelector('.cursor')).toBeNull();
  });

  it('handles empty/dynamic stops, external cursor reset, receded dots, and non-finite resilience', () => {
    tapAt(mountXY({ label: 'Empty stops', stops: () => [], xTicks: [0, 1], yTicks: [0, 1], readout: () => <span>idle</span>, table: { caption: 'Empty', head: ['x', 'y'], rows: [] } }).svg, 200, 80);
    expect(sendKey(document, 'Escape', { bubbles: false }).defaultPrevented).toBe(false);
    const cursor = signal<number | null>(null);
    const s = mountXY({ label: 'Synced', readout: (cur) => <span class="out">{cur() ?? 'idle'}</span>, cursor }), live = s.target.querySelector('[aria-live]')!;
    tapAt(s.svg, 200, 80); sendKey(s.svg, 'End');
    expect(s.target.querySelector('.cursor.pinned')).toBeTruthy();
    expect(live.textContent).not.toBe('');
    cursor.set(null); flushSync();
    expect(s.target.querySelector('.cursor')).toBeNull();
    expect(live.textContent).toBe('');
    env.teardown();

    const stopsSig = signal<number[]>([]), highlightSig = signal<string | null>(null);
    const cmp = mountXY({ label: 'Comparison', series: [...SERIES, { id: 'b', label: 'model B', color: 'var(--chart-2)', points: [{ x: 0, y: 0.4 }, { x: 0.5, y: 0.7 }, { x: 1, y: 0.8 }] }], stops: () => stopsSig.get(), highlight: () => highlightSig.get(), table: { caption: 'Compare', head: ['x', 'y'], rows: [['0', '0.2']] } });
    expect(cmp.svg.getAttribute('tabindex')).toBe('-1');
    expect(cmp.svg.getAttribute('aria-label')).toBe('Comparison');
    cmp.svg.matches = ((sel: string) => sel === ':focus-visible') as unknown as typeof cmp.svg.matches;
    cmp.svg.dispatchEvent(new FocusEvent('focus')); flushSync();
    expect(cmp.target.querySelector('.out')!.textContent).toBe('idle');
    stopsSig.set([0, 0.5, 1]); highlightSig.set('a'); flushSync();
    expect(cmp.svg.getAttribute('tabindex')).toBe('0');
    expect(cmp.svg.getAttribute('aria-label')).toContain('arrow keys');
    tapAt(cmp.svg, 240, 80); expect(cmp.target.querySelector('.cursor.pinned')).toBeTruthy();
    const dots = [...cmp.target.querySelectorAll<SVGCircleElement>('circle.dot')];
    expect(dots).toHaveLength(2);
    expect([dots[0]!.style.fill, dots[1]!.style.fill]).toEqual(['var(--chart-1)', 'var(--chart-context)']);
    stopsSig.set([]); flushSync();
    expect(cmp.target.querySelector('.cursor')).toBeNull();
    expect(sendKey(document, 'Escape', { bubbles: false }).defaultPrevented).toBe(false);
    env.teardown();

    const nf = mountXY({
      label: 'Non-finite resilience',
      series: [{ id: 'a', label: 'model A', color: 'var(--chart-1)', points: [{ x: NaN, y: 0.2 }, { x: 0.2, y: Infinity }, { x: 0.5, y: 0.6, lo: NaN, hi: Infinity }, { x: 0.8, y: 0.9, lo: 0.7, hi: 0.95 }] }],
      stops: () => [NaN, 0.5, Infinity, 0.8],
      strip: { items: [{ x0: 0.45, x1: 0.55, v: NaN }, { x0: 0.55, x1: 0.65, v: -5 }, { x0: 0.75, x1: 0.85, v: 4 }], unit: 'detections' },
      readout: (cur) => <span class="out">{cur() ?? 'idle'}</span>,
      table: { caption: 'Non-finite', head: ['x', 'y'], rows: [['0.5', '0.6']] },
    });
    expect(nf.svg.innerHTML).not.toContain('NaN');
    expect(nf.svg.innerHTML).not.toContain('Infinity');
    expect(nf.target.querySelectorAll('g.whisker')).toHaveLength(1);
    sendKey(nf.svg, 'ArrowRight');
    expect(nf.target.querySelector('.out')!.textContent).toBe('0.5');
  });
});

describe('LossOptions & Sparkline', () => {
  const mountLO = (props: LossOptionsProps) => env.mount(() => <LossOptions {...props} />);
  const choose = (root: ParentNode, value: string) => {
    const input = root.querySelector<HTMLInputElement>(`input[value="${value}"]`)!;
    input.checked = true;
    input.dispatchEvent(new Event('change', { bubbles: true }));
    flushSync();
  };

  it('opens desktop popover, applies choices, handles logDisabled/logNote, Escape, and phone modal sheet', async () => {
    const a = mountLO({ smoothing: '0.9', scale: 'log' }), btn = a.target.querySelector<HTMLButtonElement>('button.trigger')!;
    expect(btn.getAttribute('aria-expanded')).toBe('false');
    btn.click(); flushSync(); await tick();
    expect(btn.getAttribute('aria-expanded')).toBe('true');
    const checked = a.target.querySelector<HTMLInputElement>('input:checked')!;
    expect(document.activeElement).toBe(checked);
    expect(checked.value).toBe('0.9');
    expect(a.target.querySelectorAll('fieldset').length).toBe(2);
    choose(a.target, 'lin');
    expect(btn.textContent).toContain('EMA 0.9 · Linear');
    sendKey(a.target.querySelector('[role="dialog"]')!, 'Escape');
    expect(a.target.querySelector('[role="dialog"]')).toBeNull();
    expect(document.activeElement).toBe(btn);
    btn.click(); flushSync(); await tick();
    btn.focus(); sendKey(btn, 'Escape');
    expect(a.target.querySelector('[role="dialog"]')).toBeNull();
    expect(btn.getAttribute('aria-expanded')).toBe('false');
    expect(document.activeElement).toBe(btn);
    env.teardown();

    const b = mountLO({ smoothing: '0.98', scale: 'log', logDisabled: true }), bBtn = b.target.querySelector<HTMLButtonElement>('button.trigger')!;
    expect(bBtn.textContent).toContain('EMA 0.98 · Linear');
    bBtn.click(); flushSync(); await tick();
    expect(b.target.querySelector<HTMLInputElement>('input[value="log"]')!.disabled).toBe(true);
    expect(b.target.querySelector<HTMLInputElement>('input[value="lin"]')!.checked).toBe(true);
    expect(b.target.querySelector('.scale-note')?.textContent).toContain('positive values');
    env.teardown();

    const c = mountLO({ smoothing: '0', scale: 'log', logNote: 'Values ≤ 0 are omitted on a log scale.' });
    c.target.querySelector<HTMLButtonElement>('button.trigger')!.click(); flushSync(); await tick();
    expect(c.target.querySelector('.scale-note')?.textContent).toBe('Values ≤ 0 are omitted on a log scale.');
    env.teardown();

    const origWidth = window.innerWidth;
    const setWidth = (w: number) => (window as unknown as { happyDOM: { setViewport(v: { width: number }): void } }).happyDOM.setViewport({ width: w });
    if (!HTMLDialogElement.prototype.showModal) env.patchProp(HTMLDialogElement.prototype, 'showModal', { value(this: HTMLDialogElement) { this.open = true; } });
    if (!HTMLDialogElement.prototype.close) env.patchProp(HTMLDialogElement.prototype, 'close', { value(this: HTMLDialogElement) { this.open = false; this.dispatchEvent(new Event('close')); } });
    setWidth(390); env.defer(() => setWidth(origWidth));
    const ph = mountLO({ smoothing: '0.9', scale: 'log' }), phBtn = ph.target.querySelector<HTMLButtonElement>('button.trigger')!;
    phBtn.focus(); phBtn.click(); flushSync(); await tick();
    const dialog = document.querySelector<HTMLDialogElement>('dialog')!, done = dialog.querySelector<HTMLButtonElement>('button[aria-label="Close"]')!, ch = dialog.querySelector<HTMLInputElement>('input:checked')!;
    expect(dialog.open).toBe(true);
    expect(ph.target.querySelector('div[role="dialog"]')).toBeNull();
    expect(done).not.toBeNull();
    expect(document.activeElement).toBe(ch);
    ch.dispatchEvent(new FocusEvent('focusout', { bubbles: true, relatedTarget: done })); flushSync();
    expect(dialog.open).toBe(true);
    choose(dialog, 'lin');
    expect(phBtn.textContent).toContain('EMA 0.9 · Linear');
    done.click(); flushSync();
    expect(dialog.open).toBe(false);
    expect(phBtn.getAttribute('aria-expanded')).toBe('false');
    expect(document.activeElement).toBe(phBtn);
  });

  it('computes and renders zero-d3 Sparkline paths, domain/length, NaN gaps, and dashed fallback', () => {
    expect(readFileSync(resolve(process.cwd(), 'src/lib/charts/Sparkline.tsx'), 'utf8')).not.toMatch(/from ['"]d3-/);
    expect(sparklinePaths([0, 5, 10], 80, 24)).toEqual({ d: 'M1,22L39,12L77,2', a: 'M1,22L39,12L77,2L77,24L1,24Z', last: [77, 2] });
    expect(sparklinePaths([0.25, 0.75], 80, 24, [0, 1], 5)!.last).toEqual([20, 7]);
    expect(sparklinePaths([4, 4, 4], 80, 24)!.d).toBe('M1,22L39,22L77,22');
    const gapped = sparklinePaths([0, 10, Number.NaN, 5, 10], 80, 24)!;
    expect(gapped.d).toContain('M1,22L20,2M58,12L77,2');
    expect(gapped.d).not.toContain('NaN');
    expect(gapped.a).not.toContain('NaN');
    expect([sparklinePaths([1], 80, 24), sparklinePaths([Number.NaN, 3, Number.POSITIVE_INFINITY], 80, 24)]).toEqual([null, null]);

    const a = env.mount(() => <Sparkline values={[1, 3, 2]} width={80} height={24} endColor="var(--status-live)" />);
    expect(a.target.querySelector('path.l')?.getAttribute('d')).toBe('M1,22L39,2L77,12');
    expect(a.target.querySelector('path.a')?.getAttribute('d')).toBe('M1,22L39,2L77,12L77,24L1,24Z');
    expect(a.target.querySelector('circle')?.getAttribute('cx')).toBe('77');
    expect(a.target.querySelector('circle')?.getAttribute('cy')).toBe('12');
    const b = env.mount(() => <Sparkline values={[1]} width={80} height={24} />);
    expect(b.target.querySelector('line.none')).toBeTruthy();
    expect(b.target.querySelector('path.l')).toBeNull();
  });
});
