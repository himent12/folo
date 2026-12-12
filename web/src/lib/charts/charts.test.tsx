// @vitest-environment happy-dom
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

  it('handles instant column jumps, reveal/labels, grouped diagonal, pointer/keyboard precedence, and Escape/shrinking focus', async () => {
    const j = env.mount(() => <ConfusionMatrix classes={['cat', 'dog']} matrix={[[8, 1, 1], [2, 6, 2], [1, 0, 0]]} minCell={32} />, { width: 166, plotSelector: '.cm', protoWidth: true });
    await tick(); flushSync();
    const grid = j.target.querySelector<HTMLElement>('.cm')!, jump = j.target.querySelector<HTMLButtonElement>('.jump')!;
    vi.stubGlobal('matchMedia', () => ({ matches: true }));
    Object.defineProperty(grid, 'scrollWidth', { value: 200 });
    grid.scrollTo = (o: ScrollToOptions | number = {}) => { grid.scrollLeft = Math.min(34, typeof o === 'number' ? o : o.left ?? 0); };
    jump.focus(); jump.click(); flushSync();
    expect([jump.textContent?.includes('First columns'), j.target.querySelector<HTMLElement>('.headers')!.scrollLeft, grid.querySelector('[tabindex="0"]')?.getAttribute('data-c')]).toEqual([true, 34, '2']);
    jump.click(); flushSync();
    expect([grid.scrollLeft, jump.textContent?.includes('Background'), document.activeElement === jump]).toEqual([0, true, true]);
    env.teardown();

    const a = mountCM({ classes: ['bolt', 'nut', 'bearing'], matrix: [[40, 0, 0, 0], [0, 30, 0, 0], [2, 5, 50, 3], [1, 0, 0, 0]], minCell: 32 });
    a.reveal(2, 3); flushSync();
    expect([document.activeElement === a.cell(2, 3), a.cell(2, 3).classList.contains('pin'), a.cell(2, 0).getAttribute('aria-label'), a.cell(3, 0).getAttribute('aria-label')]).toEqual([
      true, true, 'bearing predicted as bolt: 2 of 60, 3%', 'False detection of bolt: 1 of 1 false detection, 100%',
    ]);
    env.teardown();

    const g = mountCM({ classes: ['Other', 'Other'], classIds: [3, -1], groupedCorrect: 6, matrix: [[1, 2, 0], [1, 9, 0], [0, 1, 0]], minCell: 32 });
    g.reveal(1, 1); flushSync();
    expect(g.cell(1, 1).getAttribute('aria-label')).toContain('6 correct · 3 confused with another grouped class');
    env.teardown();

    const classes = signal(['cat', 'dog', 'bird']), matrix = signal([[8, 1, 0, 1], [1, 7, 1, 1], [0, 1, 9, 0], [1, 0, 0, 0]]);
    const { target } = env.mount(() => <ConfusionMatrix classes={classes.get()} matrix={matrix.get()} minCell={32} />);
    const cm = target.querySelector<HTMLElement>('.cm')!, cell = (r: number, c: number) => target.querySelector<HTMLElement>(`[data-r="${r}"][data-c="${c}"]`)!;
    const pos = { clientX: 110, clientY: 350, pointerType: 'mouse' };
    sendPtr(cell(0, 2), 'pointerdown', pos); cell(0, 2).focus(); sendKey(cell(0, 2), 'ArrowDown');
    sendPtr(cell(0, 0), 'pointermove', pos);
    expect(document.activeElement).toBe(cell(1, 2));
    sendPtr(cell(0, 0), 'pointermove', { ...pos, clientX: 111 });
    expect(target.querySelector('.readout')!.textContent).toContain('cat predicted as cat');
    sendKey(cm, 'End', { ctrlKey: true });
    expect([cell(3, 3).tabIndex, cell(3, 3).classList.contains('pin')]).toEqual([0, true]);
    env.withBlocker(Object.assign(document.createElement('div'), { className: 'info-pop open' }), () => {
      expect(sendKey(cm, 'Escape').defaultPrevented).toBe(false);
    });
    expect(sendKey(cm, 'Escape').defaultPrevented).toBe(true);
    expect(target.querySelectorAll('.cell.pin')).toHaveLength(0);
    sendKey(cm, 'End', { ctrlKey: true });
    classes.set(['cat']); matrix.set([[5, 1], [0, 0]]); flushSync();
    expect([cell(1, 1).tabIndex, document.activeElement === cell(1, 1)]).toEqual([0, true]);
  });
});

describe('Histogram', () => {
  const mountHist = (props: Partial<HistogramProps> = {}, width?: number) =>
    env.mount(() => <Histogram edges={[0, 0.05, 0.1, 1]} counts={[30, 50, 20]} label="Box sizes" unit="boxes" yLabel="Boxes" {...props} />, width !== undefined ? { width, plotSelector: '.hist', protoWidth: true } : {});
  const readoutOf = (t: Element) => t.querySelector('.readout')?.textContent?.replace(/\s+/g, ' ').trim();

  it('computes geometry, renders SR table/bars, reads pointer/keyboard/touch, and survives shrinking to empty', () => {
    const bars = categoryBars(7, 0, 700), edges7 = [0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1];
    expect([categoryBars(2, 40, 240), edgeX(edges7, bars, 0.05), edgeX(edges7, bars, 0.35), binAt([{ x: 40, w: 10 }, { x: 51, w: 30 }], 50.8)]).toEqual([
      [{ x: 40, w: 100 }, { x: 140, w: 100 }], 300, 550, 1,
    ]);
    const a = mountHist({ binLabel: (lo, hi) => `${lo * 100}–${hi * 100}%` }, 340);
    expect([...a.target.querySelectorAll('tbody tr')].map((r) => [...r.children].map((x) => x.textContent).join(' '))).toEqual(['0–5% 30 30.0%', '5–10% 50 50.0%', '10–100% 20 20.0%']);
    env.teardown();

    const counts = signal([0, 30, 50, 20, 10, 5, 15]), edges = signal([0, 0.02, 0.05, 0.1, 0.2, 0.4, 0.7, 1]), oob: number[] = [];
    const { target, svg } = env.mount(() => <Histogram edges={edges.get()} counts={counts.get()} binLabel={(lo, hi, i) => { if (i >= counts.peek().length) oob.push(i); return `${lo}–${hi}`; }} label="Box sizes" unit="boxes" />, { width: 400, plotSelector: '.hist', protoWidth: true });
    let top = 0; svg.getBoundingClientRect = () => makeRect(0, top, 400, 160);
    sendKey(svg, 'ArrowRight'); expect(readoutOf(target)).toContain('30 boxes');
    sendKey(svg, 'ArrowRight', { shiftKey: true }); expect(readoutOf(target)).toContain('15 boxes');
    env.withBlocker(Object.assign(document.createElement('div'), { className: 'info-pop open' }), () => { expect(sendKey(svg, 'Escape').defaultPrevented).toBe(false); });
    expect([sendKey(svg, 'Escape').defaultPrevented, readoutOf(target)]).toEqual([true, '130 boxes']);
    sendPtr(svg, 'pointermove', { clientX: 120, clientY: 80, pointerType: 'mouse' });
    top = 250; sendPtr(svg, 'pointermove', { clientX: 350, clientY: 330, pointerType: 'mouse' });
    expect(readoutOf(target)).toContain('15 boxes');
    top = 0; tapAt(svg, 36 + 4.5 * (360 / 7), 80); expect(readoutOf(target)).toContain('10 boxes');
    edges.set([]); counts.set([]); flushSync();
    expect([svg.getAttribute('tabindex'), readoutOf(target), oob]).toEqual(['-1', '0 boxes', []]);
  });
});

describe('XYChart', () => {
  const SERIES = [{ id: 'a', label: 'model A', color: 'var(--chart-1)', points: [{ x: 0, y: 0.2 }, { x: 0.5, y: 0.6 }, { x: 1, y: 0.9 }] }];
  const mountXY = (o: { label?: string; series?: XYChartProps['series']; stops?: () => number[] | undefined; highlight?: () => string | null | undefined; strip?: XYChartProps['strip']; cursor?: Signal<number | null> } = {}) => {
    const readout: XYChartProps['readout'] = (cur, hint) => <span class="out">{cur() !== null ? `x=${cur()}` : (hint() ?? 'idle')}</span>;
    const table = { caption: 'PR', head: ['x', 'y'], rows: [['0', '0.2']] };
    return env.mount(() => o.cursor
      ? <XYChart label={o.label ?? 'PR'} series={o.series ?? SERIES} xDomain={[0, 1]} yDomain={[0, 1]} xTicks={[0, 0.5, 1]} yTicks={[0, 0.5, 1]} stops={o.stops?.()} highlight={o.highlight?.()} strip={o.strip} bind:cursor={o.cursor} readout={readout} table={table} />
      : <XYChart label={o.label ?? 'PR'} series={o.series ?? SERIES} xDomain={[0, 1]} yDomain={[0, 1]} xTicks={[0, 0.5, 1]} yTicks={[0, 0.5, 1]} stops={o.stops?.()} highlight={o.highlight?.()} strip={o.strip} readout={readout} table={table} />, { width: 480 });
  };

  it('caches SVG rect across moves/resizes, handles keyboard/touch/blockers/cursor sync, and sanitizes non-finite inputs', async () => {
    const c = mountXY(); await Promise.resolve();
    const readout = c.target.querySelector<HTMLElement>('.readout')!, rectSpy = vi.spyOn(c.svg, 'getBoundingClientRect');
    let h = 20; Object.defineProperty(readout, 'clientHeight', { get: () => h, configurable: true });
    sendPtr(c.svg, 'pointerenter');
    for (let px = 50; px < 250; px += 50) sendPtr(c.svg, 'pointermove', { clientX: px, clientY: 80 });
    expect(rectSpy).toHaveBeenCalledTimes(1);
    h = 40; for (const o of roObservers) if (o.targets.has(readout)) o.cb([{ target: readout } as unknown as ResizeObserverEntry], {} as ResizeObserver); flushSync();
    sendPtr(c.svg, 'pointermove', { clientX: 100, clientY: 80 });
    expect(rectSpy).toHaveBeenCalledTimes(2);
    expect(OrigRO).toBeDefined();
    env.teardown();

    const cursor = signal<number | null>(null), stopsSig = signal<number[]>([0, 0.5, 1]), highlightSig = signal<string | null>('a');
    const k = mountXY({ series: [...SERIES, { id: 'b', label: 'model B', color: 'var(--chart-2)', points: [{ x: 0, y: 0.4 }, { x: 0.5, y: 0.7 }, { x: 1, y: 0.8 }] }], stops: () => stopsSig.get(), highlight: () => highlightSig.get(), cursor });
    const live = k.target.querySelector('[aria-live]')!;
    sendKey(k.svg, 'ArrowRight'); expect([k.target.querySelector('.out')!.textContent, live.textContent !== '']).toEqual(['x=0', true]);
    env.withBlocker(Object.assign(document.createElement('div'), { className: 'info-pop open' }), () => {
      tapAt(k.svg, 240, 80); expect(sendKey(document, 'Escape', { bubbles: false }).defaultPrevented).toBe(false);
    });
    expect([...k.target.querySelectorAll<SVGCircleElement>('circle.dot')].map((d) => d.style.fill)).toEqual(['var(--chart-1)', 'var(--chart-context)']);
    cursor.set(null); flushSync();
    expect([k.target.querySelector('.cursor'), live.textContent]).toEqual([null, '']);
    stopsSig.set([]); flushSync(); expect(k.svg.getAttribute('tabindex')).toBe('-1');
    env.teardown();

    const nf = mountXY({
      series: [{ id: 'a', label: 'A', color: 'var(--chart-1)', points: [{ x: NaN, y: 0.2 }, { x: 0.5, y: 0.6, lo: NaN, hi: Infinity }, { x: 0.8, y: 0.9, lo: 0.7, hi: 0.95 }] }],
      stops: () => [NaN, 0.5, Infinity, 0.8], strip: { items: [{ x0: 0.45, x1: 0.55, v: NaN }, { x0: 0.75, x1: 0.85, v: 4 }], unit: 'detections' },
    });
    expect([nf.svg.innerHTML.includes('NaN'), nf.svg.innerHTML.includes('Infinity'), nf.target.querySelectorAll('g.whisker').length]).toEqual([false, false, 1]);
  });
});

describe('LossOptions & Sparkline', () => {
  const choose = (root: ParentNode, value: string) => {
    const input = root.querySelector<HTMLInputElement>(`input[value="${value}"]`)!;
    input.checked = true; input.dispatchEvent(new Event('change', { bubbles: true })); flushSync();
  };

  it('opens desktop popover and phone sheet, updates choices, respects logDisabled/logNote, and renders zero-d3 Sparkline', async () => {
    const a = env.mount(() => <LossOptions smoothing="0.9" scale="log" />), btn = a.target.querySelector<HTMLButtonElement>('button.trigger')!;
    btn.click(); flushSync(); await tick();
    expect([btn.getAttribute('aria-expanded'), (document.activeElement as HTMLInputElement).value]).toEqual(['true', '0.9']);
    choose(a.target, 'lin'); expect(btn.textContent).toContain('EMA 0.9 · Linear');
    sendKey(a.target.querySelector('[role="dialog"]')!, 'Escape');
    expect([a.target.querySelector('[role="dialog"]'), document.activeElement === btn]).toEqual([null, true]);
    env.teardown();

    const b = env.mount(() => <LossOptions smoothing="0.98" scale="log" logDisabled />);
    b.target.querySelector<HTMLButtonElement>('button.trigger')!.click(); flushSync(); await tick();
    expect([b.target.querySelector<HTMLInputElement>('input[value="log"]')!.disabled, b.target.querySelector('.scale-note')?.textContent]).toEqual([true, expect.stringContaining('positive values')]);
    env.teardown();
    const c = env.mount(() => <LossOptions smoothing="0" scale="log" logNote="Positive only" />);
    c.target.querySelector<HTMLButtonElement>('button.trigger')!.click(); flushSync(); await tick();
    expect(c.target.querySelector('.scale-note')?.textContent).toBe('Positive only');
    env.teardown();

    const origWidth = window.innerWidth;
    const setWidth = (w: number) => (window as unknown as { happyDOM: { setViewport(v: { width: number }): void } }).happyDOM.setViewport({ width: w });
    if (!HTMLDialogElement.prototype.showModal) env.patchProp(HTMLDialogElement.prototype, 'showModal', { value(this: HTMLDialogElement) { this.open = true; } });
    if (!HTMLDialogElement.prototype.close) env.patchProp(HTMLDialogElement.prototype, 'close', { value(this: HTMLDialogElement) { this.open = false; this.dispatchEvent(new Event('close')); } });
    setWidth(390); env.defer(() => setWidth(origWidth));
    const ph = env.mount(() => <LossOptions smoothing="0.9" scale="log" />), phBtn = ph.target.querySelector<HTMLButtonElement>('button.trigger')!;
    phBtn.focus(); phBtn.click(); flushSync(); await tick();
    const dialog = document.querySelector<HTMLDialogElement>('dialog')!, done = dialog.querySelector<HTMLButtonElement>('button[aria-label="Close"]')!;
    expect(dialog.open).toBe(true); choose(dialog, 'lin'); done.click(); flushSync();
    expect([dialog.open, phBtn.textContent?.includes('Linear'), document.activeElement === phBtn]).toEqual([false, true, true]);
    env.teardown();

    expect(readFileSync(resolve(process.cwd(), 'src/lib/charts/Sparkline.tsx'), 'utf8')).not.toMatch(/from ['"]d3-/);
    expect([sparklinePaths([0, 5, 10], 80, 24), sparklinePaths([0.25, 0.75], 80, 24, [0, 1], 5)!.last, sparklinePaths([1], 80, 24)]).toEqual([
      { d: 'M1,22L39,12L77,2', a: 'M1,22L39,12L77,2L77,24L1,24Z', last: [77, 2] }, [20, 7], null,
    ]);
    expect(sparklinePaths([0, 10, NaN, 5, 10], 80, 24)!.d).toContain('M1,22L20,2M58,12L77,2');
    const sp = env.mount(() => <Sparkline values={[1, 3, 2]} width={80} height={24} endColor="var(--status-live)" />);
    expect([sp.target.querySelector('path.l')?.getAttribute('d'), sp.target.querySelector('circle')?.getAttribute('cx')]).toEqual(['M1,22L39,2L77,12', '77']);
    expect(env.mount(() => <Sparkline values={[1]} width={80} height={24} />).target.querySelector('line.none')).toBeTruthy();
  });
});
