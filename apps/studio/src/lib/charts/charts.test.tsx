// @vitest-environment happy-dom
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { curveLinear, line } from 'd3-shape';
import { flush as flushSync, signal, tick, type Signal } from 'fw';
import { afterAll, beforeAll, describe, expect, it, vi } from 'vitest';
import { customTheme } from '../design/themes';
import { themeIds, themes } from '../design/tokens';
import { BestPulse, CompleteFocus } from './bestPulse';
import { rampShare, sharePct } from './confusionInk';
import ConfusionMatrix, { overviewGeometry, overviewHit, overviewWindow, pageFit, pageRange, type ConfusionMatrixApi, type ConfusionMatrixProps } from './ConfusionMatrix';
import { capTicks, FIT_BELOW, fitFloorNote, holdDomain, logDomain, logMinors, logTicks, MAX_TICKS, niceDomain, prDomain, PR_ZOOM, stepDecimals, unitDomain, unitFitDomain, unitTop, unitZoomed, withLabelRow } from './domain';
import { downsample, nearest, smooth, ticks, type Pt } from './downsample';
import { CLEAR, columnCapacity, GUTTER_SLOT, KEY_W, LABEL_GAP, LABEL_H, labelWidth, leaderOf, MAX_REACH, memoPlaceEndLabels, MORE_ID, needsLeader, placeEndLabels, resetTextMeasurerCache, textMeasurer, type EndPoint, type Placed, type PlaceOptions } from './endLabels';
import { finiteXGrown, sampleGrown } from './grown';
import Histogram, { binAt, categoryBars, edgeX, type HistogramProps } from './Histogram.tsx';
import { runHorizon } from './horizon';
import { BEST_R, endMarkInk, LIVE_INK, memoPathsOf, MERGE_PX, mergedEnds, paintOrder, pathsOf, seriesText, type Series } from './lineAxes';
import { legendColumns } from './LineChart';
import { coordText, linePath } from './linePath';
import LossOptions from './LossOptions';
import { chartHint, claimOnce, KEY_HINT, SCRUB_SLOP, TAP_HINT, TAP_HIT, TouchGesture } from './pin';
import { rampFlip } from './rampInk';
import { axisReason, defaultAxis, lengthRatio, runEnd, runLength, runX } from './runAxis';
import Sparkline, { sparklinePaths } from './Sparkline';
import { createTestScope, firePointer, makeRect, pressKey as sendKey, tapAt, withBlocker } from '../../../framework/testing';
import XYChart, { type XYChartProps } from './XYChart';

const env = createTestScope({
  autoAfterEach: true, restoreMocks: true,
  afterMocks: () => { resetTextMeasurerCache(); delete document.documentElement.dataset.theme; delete document.documentElement.dataset.themeId; document.documentElement.style.cssText = ''; },
});
const mount = env.mountChart, teardown = env.reset;
const sendPtr = (el: EventTarget, type: string, init: PointerEventInit = {}) => firePointer(el, type, init, true);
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
    const { target } = mount(() => <ConfusionMatrix {...props} expose={(a) => (api = a)} />);
    return { target, reveal: (r: number, c: number) => api.reveal(r, c), cell: (r: number, c: number) => target.querySelector<HTMLElement>(`[data-r="${r}"][data-c="${c}"]`)! };
  };

  it('handles instant column jumps, reveal/labels, grouped diagonal, pointer/keyboard precedence, and Escape/shrinking focus', async () => {
    const j = mount(() => <ConfusionMatrix classes={['cat', 'dog']} matrix={[[8, 1, 1], [2, 6, 2], [1, 0, 0]]} minCell={32} />, { width: 166, plotSelector: '.cm', protoWidth: true });
    await tick(); flushSync();
    const grid = j.target.querySelector<HTMLElement>('.cm')!, jump = j.target.querySelector<HTMLButtonElement>('.jump')!;
    vi.stubGlobal('matchMedia', () => ({ matches: true }));
    Object.defineProperty(grid, 'scrollWidth', { value: 200 });
    grid.scrollTo = (o: ScrollToOptions | number = {}) => { grid.scrollLeft = Math.min(34, typeof o === 'number' ? o : o.left ?? 0); };
    jump.focus(); jump.click(); flushSync();
    expect([jump.textContent?.includes('First columns'), j.target.querySelector<HTMLElement>('.headers')!.scrollLeft, grid.querySelector('[tabindex="0"]')?.getAttribute('data-c')]).toEqual([true, 34, '2']);
    jump.click(); flushSync();
    expect([grid.scrollLeft, jump.textContent?.includes('Background'), document.activeElement === jump]).toEqual([0, true, true]);
    teardown();

    const a = mountCM({ classes: ['bolt', 'nut', 'bearing'], matrix: [[40, 0, 0, 0], [0, 30, 0, 0], [2, 5, 50, 3], [1, 0, 0, 0]], minCell: 32 });
    a.reveal(2, 3); flushSync();
    expect([document.activeElement === a.cell(2, 3), a.cell(2, 3).classList.contains('pin'), a.cell(2, 0).getAttribute('aria-label'), a.cell(3, 0).getAttribute('aria-label')]).toEqual([
      true, true, 'bearing predicted as bolt: 2 of 60, 3%', 'False detection of bolt: 1 of 1 false detection, 100%',
    ]);
    teardown();

    const g = mountCM({ classes: ['Other', 'Other'], classIds: [3, -1], groupedCorrect: 6, matrix: [[1, 2, 0], [1, 9, 0], [0, 1, 0]], minCell: 32 });
    g.reveal(1, 1); flushSync();
    expect(g.cell(1, 1).getAttribute('aria-label')).toContain('6 correct · 3 confused with another grouped class');
    teardown();

    const classes = signal(['cat', 'dog', 'bird']), matrix = signal([[8, 1, 0, 1], [1, 7, 1, 1], [0, 1, 9, 0], [1, 0, 0, 0]]);
    const { target } = mount(() => <ConfusionMatrix classes={classes.get()} matrix={matrix.get()} minCell={32} />);
    const cm = target.querySelector<HTMLElement>('.cm')!, cell = (r: number, c: number) => target.querySelector<HTMLElement>(`[data-r="${r}"][data-c="${c}"]`)!;
    const pos = { clientX: 110, clientY: 350, pointerType: 'mouse' };
    sendPtr(cell(0, 2), 'pointerdown', pos); cell(0, 2).focus(); sendKey(cell(0, 2), 'ArrowDown');
    sendPtr(cell(0, 0), 'pointermove', pos);
    expect(document.activeElement).toBe(cell(1, 2));
    sendPtr(cell(0, 0), 'pointermove', { ...pos, clientX: 111 });
    expect(target.querySelector('.readout')!.textContent).toContain('cat predicted as cat');
    sendKey(cm, 'End', { ctrlKey: true });
    expect([cell(3, 3).tabIndex, cell(3, 3).classList.contains('pin')]).toEqual([0, true]);
    withBlocker(Object.assign(document.createElement('div'), { className: 'info-pop open' }), () => {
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
    mount(() => <Histogram edges={[0, 0.05, 0.1, 1]} counts={[30, 50, 20]} label="Box sizes" unit="boxes" yLabel="Boxes" {...props} />, width !== undefined ? { width, plotSelector: '.hist', protoWidth: true } : {});
  const readoutOf = (t: Element) => t.querySelector('.readout')?.textContent?.replace(/\s+/g, ' ').trim();

  it('computes geometry, renders SR table/bars, reads pointer/keyboard/touch, and survives shrinking to empty', () => {
    const bars = categoryBars(7, 0, 700), edges7 = [0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1];
    expect([categoryBars(2, 40, 240), edgeX(edges7, bars, 0.05), edgeX(edges7, bars, 0.35), binAt([{ x: 40, w: 10 }, { x: 51, w: 30 }], 50.8)]).toEqual([
      [{ x: 40, w: 100 }, { x: 140, w: 100 }], 300, 550, 1,
    ]);
    const a = mountHist({ binLabel: (lo, hi) => `${lo * 100}–${hi * 100}%` }, 340);
    expect([...a.target.querySelectorAll('tbody tr')].map((r) => [...r.children].map((x) => x.textContent).join(' '))).toEqual(['0–5% 30 30.0%', '5–10% 50 50.0%', '10–100% 20 20.0%']);
    teardown();

    const counts = signal([0, 30, 50, 20, 10, 5, 15]), edges = signal([0, 0.02, 0.05, 0.1, 0.2, 0.4, 0.7, 1]), oob: number[] = [];
    const { target, svg } = mount(() => <Histogram edges={edges.get()} counts={counts.get()} binLabel={(lo, hi, i) => { if (i >= counts.peek().length) oob.push(i); return `${lo}–${hi}`; }} label="Box sizes" unit="boxes" />, { width: 400, plotSelector: '.hist', protoWidth: true });
    let top = 0; svg.getBoundingClientRect = () => makeRect(0, top, 400, 160);
    sendKey(svg, 'ArrowRight'); expect(readoutOf(target)).toContain('30 boxes');
    sendKey(svg, 'ArrowRight', { shiftKey: true }); expect(readoutOf(target)).toContain('15 boxes');
    withBlocker(Object.assign(document.createElement('div'), { className: 'info-pop open' }), () => { expect(sendKey(svg, 'Escape').defaultPrevented).toBe(false); });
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
    return mount(() => o.cursor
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
    teardown();

    const cursor = signal<number | null>(null), stopsSig = signal<number[]>([0, 0.5, 1]), highlightSig = signal<string | null>('a');
    const k = mountXY({ series: [...SERIES, { id: 'b', label: 'model B', color: 'var(--chart-2)', points: [{ x: 0, y: 0.4 }, { x: 0.5, y: 0.7 }, { x: 1, y: 0.8 }] }], stops: () => stopsSig.get(), highlight: () => highlightSig.get(), cursor });
    const live = k.target.querySelector('[aria-live]')!;
    sendKey(k.svg, 'ArrowRight'); expect([k.target.querySelector('.out')!.textContent, live.textContent !== '']).toEqual(['x=0', true]);
    withBlocker(Object.assign(document.createElement('div'), { className: 'info-pop open' }), () => {
      tapAt(k.svg, 240, 80); expect(sendKey(document, 'Escape', { bubbles: false }).defaultPrevented).toBe(false);
    });
    expect([...k.target.querySelectorAll<SVGCircleElement>('circle.dot')].map((d) => d.style.fill)).toEqual(['var(--chart-1)', 'var(--chart-context)']);
    cursor.set(null); flushSync();
    expect([k.target.querySelector('.cursor'), live.textContent]).toEqual([null, '']);
    stopsSig.set([]); flushSync(); expect(k.svg.getAttribute('tabindex')).toBe('-1');
    teardown();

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
    const a = mount(() => <LossOptions smoothing="0.9" scale="log" />), btn = a.target.querySelector<HTMLButtonElement>('button.trigger')!;
    btn.click(); flushSync(); await tick();
    expect([btn.getAttribute('aria-expanded'), (document.activeElement as HTMLInputElement).value]).toEqual(['true', '0.9']);
    choose(a.target, 'lin'); expect(btn.textContent).toContain('EMA 0.9 · Linear');
    sendKey(a.target.querySelector('[role="dialog"]')!, 'Escape');
    expect([a.target.querySelector('[role="dialog"]'), document.activeElement === btn]).toEqual([null, true]);
    teardown();

    const b = mount(() => <LossOptions smoothing="0.98" scale="log" logDisabled />);
    b.target.querySelector<HTMLButtonElement>('button.trigger')!.click(); flushSync(); await tick();
    expect([b.target.querySelector<HTMLInputElement>('input[value="log"]')!.disabled, b.target.querySelector('.scale-note')?.textContent]).toEqual([true, expect.stringContaining('positive values')]);
    teardown();
    const c = mount(() => <LossOptions smoothing="0" scale="log" logNote="Positive only" />);
    c.target.querySelector<HTMLButtonElement>('button.trigger')!.click(); flushSync(); await tick();
    expect(c.target.querySelector('.scale-note')?.textContent).toBe('Positive only');
    teardown();

    env.stubDialog({ dispatchClose: true }); env.setViewportWidth(390);
    const ph = mount(() => <LossOptions smoothing="0.9" scale="log" />), phBtn = ph.target.querySelector<HTMLButtonElement>('button.trigger')!;
    phBtn.focus(); phBtn.click(); flushSync(); await tick();
    const dialog = document.querySelector<HTMLDialogElement>('dialog')!, done = dialog.querySelector<HTMLButtonElement>('button[aria-label="Close"]')!;
    expect(dialog.open).toBe(true); choose(dialog, 'lin'); done.click(); flushSync();
    expect([dialog.open, phBtn.textContent?.includes('Linear'), document.activeElement === phBtn]).toEqual([false, true, true]);
    teardown();

    expect(readFileSync(resolve(process.cwd(), 'src/lib/charts/Sparkline.tsx'), 'utf8')).not.toMatch(/from ['"]d3-/);
    expect([sparklinePaths([0, 5, 10], 80, 24), sparklinePaths([0.25, 0.75], 80, 24, [0, 1], 5)!.last, sparklinePaths([1], 80, 24)]).toEqual([
      { d: 'M1,22L39,12L77,2', a: 'M1,22L39,12L77,2L77,24L1,24Z', last: [77, 2] }, [20, 7], null,
    ]);
    expect(sparklinePaths([0, 10, NaN, 5, 10], 80, 24)!.d).toContain('M1,22L20,2M58,12L77,2');
    const sp = mount(() => <Sparkline values={[1, 3, 2]} width={80} height={24} endColor="var(--status-live)" />);
    expect([sp.target.querySelector('path.l')?.getAttribute('d'), sp.target.querySelector('circle')?.getAttribute('cx')]).toEqual(['M1,22L39,2L77,12', '77']);
    expect(mount(() => <Sparkline values={[1]} width={80} height={24} />).target.querySelector('line.none')).toBeTruthy();
  });
});

describe('domain, endLabels, confusionInk, areaOpacity & chart helpers', () => {
  it('fits unitDomain, niceDomain, log/hold/pr/unitFitDomain, endLabels, textMeasurer, contrast/opacity, and axis helpers', async () => {
    expect([unitDomain(0.494, 290), unitDomain(0.803, 122), unitDomain(1, 290), unitTop(0.99)]).toEqual([
      { domain: [0, 0.52], ticks: [0, 0.25, 0.5], decimals: 2 }, { domain: [0, 0.86], ticks: [0, 0.4, 0.8], decimals: 1 }, { domain: [0, 1], ticks: [0, 0.25, 0.5, 0.75, 1], decimals: 2 }, 1,
    ]);
    for (const max of [0.004, 0.081, 0.27, 0.63, 0.803, 0.97, 1]) {
      const wide = unitDomain(max, 360), step = wide.ticks[1]!;
      expect([max === 1 || max / wide.domain[1] > 0.8, wide.ticks.length >= 3 && wide.ticks.length <= MAX_TICKS, wide.ticks.at(-1)! / wide.domain[1] >= 0.7]).toEqual([true, true, true]);
      for (const px of [96, 122, 210, 290]) {
        const f = unitDomain(max, px), gap = f.ticks[1]! - f.ticks[0]!;
        expect([f.domain, f.decimals, f.ticks.every((t) => wide.ticks.includes(t)), f.ticks.length >= 2]).toEqual([wide.domain, wide.decimals, true, true]);
        expect(Math.round(gap / step) * step).toBeCloseTo(gap, 9);
      }
    }
    expect([unitZoomed(unitDomain(0.081, 170)), unitZoomed(unitDomain(0.3, 170)), unitZoomed(null), unitDomain(NaN, 290).domain, unitDomain(0, 290).domain]).toEqual([true, false, false, [0, 1], [0, 1]]);
    expect([niceDomain(0.42, 3.1), niceDomain(0, 0.0098), niceDomain(Infinity, -Infinity).domain, capTicks(0, 1), capTicks(0, 0.7), capTicks(3, 3), capTicks(0, Infinity)]).toEqual([
      { domain: [0, 4], ticks: [0, 1, 2, 3, 4], decimals: 0 }, { domain: [0, 0.01], ticks: [0, 0.0025, 0.005, 0.0075, 0.01], decimals: 4 }, [0, 1], [0, 0.25, 0.5, 0.75, 1], [0, 0.2, 0.4, 0.6], [3], [],
    ]);
    const tiny = niceDomain(0, 9e-7);
    expect([tiny.domain[1] > tiny.domain[0], new Set(tiny.ticks).size === tiny.ticks.length, tiny.ticks.at(-1)! >= 9e-7, [5, 0.2, 0.25, 0.0025, 2e-7].map(stepDecimals)]).toEqual([true, true, true, [0, 1, 2, 4, 7]]);
    expect([logTicks(0.2, 10), logTicks(0.1, 100), logTicks(0, 1), logMinors(0.01, 10), logMinors(0.2, 10), logDomain(0.43, 3.2), logDomain(0, 3)]).toEqual([[0.2, 0.5, 1, 2, 5, 10], [0.1, 1, 10, 100], [], [0.02, 0.05, 0.2, 0.5, 2, 5], [], [0.2, 5], [0.1, 1]]);
    const dom = (a: number, b: number) => ({ domain: [a, b] as [number, number] }), h = holdDomain(holdDomain(null, 'ep3', dom(0, 4)), 'ep3', dom(0, 3.5));
    expect([h.value.domain, holdDomain(h, 'ep4', dom(0, 3.5)).value.domain, holdDomain(holdDomain(null, 'ep3', dom(0, 300)), 'ep3', dom(0, 400)).value.domain, (1 - 0.606 / unitDomain(withLabelRow(0.606, 360), 360).domain[1]) * 360 >= 24, withLabelRow(0, 360), withLabelRow(0.5, 40)]).toEqual([[0, 4], [0, 3.5], [0, 400], true, 0, 0.5]);
    const curve = (pts: [number, number][]) => pts.map(([x, y]) => ({ x, y }));
    const good = [curve([[0, 1], [0.5, 0.998], [0.9, 0.99], [0.97, 0.93], [0.99, 0.6]]), curve([[0, 1], [0.94, 0.95], [0.98, 0.4]])];
    expect([prDomain(good), prDomain([...good, curve([[0, 1], [0.6, 0.88], [0.9, 0.5]])]), prDomain([[]])]).toEqual([{ domain: [PR_ZOOM.floor, 1], ticks: [0.8, 0.85, 0.9, 0.95, 1], decimals: 2 }, null, null]);
    const climb = (n: number, end: number) => Array.from({ length: n }, (_, i) => end * (1 - Math.exp(-(i + 1) / (n * 0.12))));
    const runs = [climb(37, 0.597), climb(150, 0.604), climb(61, 0.595), climb(23, 0.494)], values = runs.flat(), ends0 = runs.map((r) => r.at(-1)!), f = unitFitDomain(values, ends0, 0.606, 360, true);
    expect([f.domain[0] > 0.3, ends0.every((e) => e > f.domain[0]), values.filter((v) => v < f.domain[0]).length / values.length <= FIT_BELOW + 0.02, fitFloorNote(f)]).toEqual([true, true, true, `y from ${f.domain[0].toFixed(2)}`]);
    expect(unitFitDomain([...Array(30).fill(0.2), ...Array(70).fill(0.425), 0.61], [0.5, 0.604], 0.61, 360, true)).toMatchObject({ domain: [0.4, 0.625], ticks: [0.4, 0.45, 0.5, 0.55, 0.6] });
    expect([unitFitDomain(values, [...ends0, 0.08], 0.606, 360), unitFitDomain([], [], 0.606, 360), fitFloorNote(unitDomain(0.606, 360))]).toEqual([unitDomain(0.606, 360), unitDomain(0.606, 360), null]);
    for (const [lo, max] of [[0.31, 0.42], [0.47, 0.64], [0.68, 0.85], [0.81, 0.98]] as const) {
      const vs = [...Array(30).fill(lo * 0.5), ...Array(70).fill(lo), max], wide = unitFitDomain(vs, [max], max, 360), sub = unitFitDomain(vs, [max], max, 122);
      expect([wide.ticks.length >= 3 && wide.ticks.length <= 5, wide.domain[0] <= lo, wide.domain[1] > max, sub.domain, sub.decimals, sub.ticks.every((t) => wide.ticks.includes(t))]).toEqual([true, true, true, wide.domain, wide.decimals, true]);
    }

    // placeEndLabels + textMeasurer
    const bounds = { x0: 0, y0: 0, x1: 600, y1: 300 }, flat = (y: number, x1 = 500) => curve([[0, y], [x1, y]]);
    const place = (ends: readonly EndPoint[], curves: readonly (readonly { x: number; y: number }[])[] = [], gutter?: number, opts?: PlaceOptions, b = bounds) => placeEndLabels(ends, curves, b, 2, gutter, opts);
    const clearance = (a: Placed, b: Placed) => Math.max(Math.max(b.x - (a.x + a.w), a.x - (b.x + b.w)), Math.abs(a.y - b.y) - LABEL_H);
    const crosses = (l: { x1: number; y1: number; x2: number; y2: number }, c: { x: number; y: number }[]) => {
      const o = (p1: { x: number; y: number }, q: { x: number; y: number }, r: { x: number; y: number }) => Math.sign((q.x - p1.x) * (r.y - p1.y) - (q.y - p1.y) * (r.x - p1.x));
      const [L1, L2] = [{ x: l.x1, y: l.y1 }, { x: l.x2, y: l.y2 }];
      return c.some((_, i) => i > 0 && o(c[i - 1]!, c[i]!, L1) !== o(c[i - 1]!, c[i]!, L2) && o(L1, L2, c[i - 1]!) !== o(L1, L2, c[i]!));
    };
    const [p] = place([{ id: 'a', label: 'run-a', x: 300, y: 100 }], [curve([[0, 200], [300, 100]])]);
    expect([p, needsLeader(p!)]).toEqual([{ id: 'a', label: 'run-a', x: 306, y: 100, ax: 300, ay: 100, w: labelWidth('run-a') }, false]);
    const [moved] = place([{ id: 'a', label: 'shapes-hard-m · failed', x: 300, y: 100 }], [curve([[0, 200], [300, 100]]), flat(100, 600), curve([[300, 85], [600, 85]]), curve([[300, 115], [600, 115]])]);
    const l = leaderOf(moved!, 5)!; expect(Math.hypot(l.x1 - 300, l.y1 - 100)).toBeCloseTo(5, 5);
    const hatch = Array.from({ length: 31 }, (_, i) => flat(i * 10));
    const [far] = place([{ id: 'a', label: 'run-a', x: 300, y: 150 }], hatch), [near] = place([{ id: 'a', label: 'run-a', x: 600 - labelWidth('run-a') - MAX_REACH + 10, y: 150 }], hatch);
    expect([far!.x >= 500, needsLeader(far!), near!.x >= 500 && near!.x + labelWidth('run-a') <= 600]).toEqual([true, true, true]);
    const cap = columnCapacity(300), mkEnds = (n: number) => Array.from({ length: n }, (_, i) => ({ id: `r${i}`, label: `run ${i}`, x: 500, y: 150 + i * 0.2 }));
    const over = place(mkEnds(cap + 1), [], 500);
    expect([over.length, over.at(-1), place(mkEnds(3), [], 500, undefined, { x0: 0, y0: 0, x1: 600, y1: 10 })]).toEqual([cap, expect.objectContaining({ id: MORE_ID, label: '+2 more', detached: true, more: [`r${cap - 1}`, `r${cap}`] }), []]);
    const ends3 = [{ id: 'box', label: 'box', x: 500, y: 170, curve: 0 }, { id: 'dfl', label: 'dfl', x: 500, y: 171, curve: 1 }, { id: 'cls', label: 'cls', x: 500, y: 210, curve: 2 }];
    const p3 = place(ends3, ends3.map((e) => flat(e.y)), 500, { gap: 10, lead: 14 }), at3 = Object.fromEntries(p3.map((x) => [x.id, x]));
    const [det] = place([{ id: 'f', label: 'shapes-hard-m · failed', x: 200, y: 146, curve: 0, w: 140 }], [curve([[0, 300], [200, 146]]), ...Array.from({ length: 12 }, (_, i) => flat(100 + i * 8))], 500, { lead: 14 });
    expect([at3.dfl!.y - at3.box!.y, p3.some(needsLeader), p3.every((x) => x.x === 506), det, leaderOf(det!)]).toEqual([GUTTER_SLOT, false, true, expect.objectContaining({ detached: true, w: 140 + KEY_W }), null]);
    let seed = 11; const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647, names = ['fasteners-s · live', 'box', 'shapes-hard-m · failed', 'dfl'];
    for (let trial = 0; trial < 40; trial++) {
      const n = 2 + Math.floor(rnd() * 3), atEdge = trial % 2 === 0;
      const es = Array.from({ length: n }, (_, i) => ({ id: `l${i}`, label: names[i % 4]!, x: atEdge ? 440 : 120 + Math.floor(rnd() * 300), y: 100 + Math.floor(rnd() * 60), curve: i }));
      const cs = es.map((e) => curve([[0, e.y + 40 + rnd() * 40], [e.x * 0.5, e.y + rnd() * 20 - 10], [e.x, e.y]])), placed = place(es, cs, 440, { gap: [undefined, 4, 10][trial % 3], lead: 14 });
      expect(placed).toHaveLength(n);
      for (let i = 0; i < placed.length; i++) {
        const x = placed[i]!, ld = leaderOf(x); if (ld) cs.forEach((c, j) => j !== i && expect(crosses(ld, c)).toBe(false));
        for (let j = i + 1; j < placed.length; j++) expect(x.x >= 440 && placed[j]!.x >= 440 ? Math.abs(x.y - placed[j]!.y) >= GUTTER_SLOT - 1e-9 : clearance(x, placed[j]!) >= LABEL_GAP - 1e-9).toBe(true);
      }
    }
    const curves = [360, 820].map((xe, k) => Array.from({ length: 60 }, (_, i) => ({ x: 40 + ((xe - 40) * i) / 59, y: 60 + k * 60 })));
    const points = curves.map((c, k) => ({ id: `r${k}`, label: `run-${k}`, x: c.at(-1)!.x, y: c.at(-1)!.y, curve: k }));
    const b = { x0: 40, y0: 8, x1: 958, y1: 278 }, memo = memoPlaceEndLabels(), first = memo(points, curves, b, 2, 820, { lead: 14 }), copy = <T extends object>(v: T[]) => v.map((o) => ({ ...o }));
    expect([memo(copy(points), curves.map(copy), { ...b }, 2, 820, { lead: 14 }) === first, memo(points, curves, { ...b, x1: 900 }, 2, 820, { lead: 14 }) !== first, CLEAR > 0]).toEqual([true, true, true]);

    let size = '12px', loaded = false;
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(null); expect(textMeasurer('semibold')('mAP@50')).toBe(labelWidth('mAP@50')); env.reset();
    const measure = vi.fn((t: string) => ({ width: loaded ? 40 : size === '14px' ? 40 : t.length * 7.2 }) as TextMetrics);
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue({ font: '', measureText: measure } as unknown as CanvasRenderingContext2D);
    const getCS = vi.spyOn(window, 'getComputedStyle').mockImplementation(() => ({ getPropertyValue: (pr: string) => ({ '--weight-semibold': '600', '--weight-regular': '400', '--type-sm-size': size, '--font-sans': 'Geist' }[pr] ?? '') }) as CSSStyleDeclaration);
    const listeners = new Set<() => void>(); let resolveReady!: () => void; const ready = new Promise<void>((r) => (resolveReady = r));
    env.stubProp(document, 'fonts', { value: { ready, addEventListener: (_t: string, fn: () => void) => listeners.add(fn), removeEventListener: (_t: string, fn: () => void) => listeners.delete(fn) } });
    const bold = textMeasurer('semibold'), reg = textMeasurer('regular'); document.documentElement.dataset.theme = 'dark';
    expect([bold('loss'), bold('loss'), reg('loss'), measure.mock.calls.length, getCS.mock.calls.length]).toEqual([33, 33, 29, 2, 2]);
    size = '14px'; document.documentElement.dataset.theme = 'light'; expect([reg('loss'), getCS.mock.calls.length]).toEqual([40, 3]);
    size = '12px'; loaded = true; listeners.forEach((fn) => fn()); expect(reg('loss')).toBe(40);
    loaded = false; resolveReady(); await ready; expect(reg('loss')).toBe(29);

    // confusionInk + area_opacity
    const rgb = (hx: string) => [1, 3, 5].map((i) => parseInt(hx.slice(i, i + 2), 16) / 255);
    const lin = (c: number) => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4), gam = (c: number) => (c <= 0.0031308 ? 12.92 * c : 1.055 * c ** (1 / 2.4) - 0.055);
    const toOklab = (c: number[]) => { const [r, g, bl] = c.map(lin) as [number, number, number]; const l0 = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * bl), m0 = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * bl), s0 = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * bl); return [0.2104542553 * l0 + 0.793617785 * m0 - 0.0040720468 * s0, 1.9779984951 * l0 - 2.428592205 * m0 + 0.4505937099 * s0, 0.0259040371 * l0 + 0.7827717662 * m0 - 0.808675766 * s0]; };
    const fromOklab = ([L, a, bl]: number[]) => { const l0 = (L! + 0.3963377774 * a! + 0.2158037573 * bl!) ** 3, m0 = (L! - 0.1055613458 * a! - 0.0638541728 * bl!) ** 3, s0 = (L! - 0.0894841775 * a! - 1.291485548 * bl!) ** 3; return [4.0767416621 * l0 - 3.3077115913 * m0 + 0.2309699292 * s0, -1.2684380046 * l0 + 2.6097574011 * m0 - 0.3413193965 * s0, -0.0041960863 * l0 - 0.7034186147 * m0 + 1.707614701 * s0].map((x) => Math.min(1, Math.max(0, gam(x)))); };
    const lum = (c: number[]) => { const [r, g, bl] = c.map(lin) as [number, number, number]; return 0.2126 * r + 0.7152 * g + 0.0722 * bl; };
    const contrast = (a: number[], bl: number[]) => (Math.max(lum(a), lum(bl)) + 0.05) / (Math.min(lum(a), lum(bl)) + 0.05);
    for (const id of themeIds) {
      const { mode: theme, color } = themes[id], cutoff = rampFlip(themes[id]), ink = toOklab(rgb(color.text.primary)), panel = rgb(color.bg.panel), base = toOklab(panel);
      const cell = (v: number) => fromOklab(ink.map((x, k) => x * rampShare(v, theme) + base[k]! * (1 - rampShare(v, theme))));
      const [lo, hi] = theme === 'dark' ? [[1, 1, 1], [0, 0, 0]] : [[0, 0, 0], [1, 1, 1]];
      let worst = Infinity; for (let i = 1; i <= 200; i++) worst = Math.min(worst, contrast(rampShare(i / 200, theme) > cutoff ? hi! : lo!, cell(i / 200)));
      expect(worst, id).toBeGreaterThanOrEqual(4.5);
      expect([rampShare(0, theme), rampShare(0.02, theme) === rampShare(0.04, theme), contrast(cell(0.001), panel) >= (theme === 'dark' ? 1.5 : 1.3)]).toEqual([0, true, true]);
    }
    expect([0, 0.0049, 0.006, 0.085, 1].map(sharePct)).toEqual(['', '<1', '1', '9', '100']);
    const read = (fp: string) => readFileSync(new URL(fp, import.meta.url), 'utf8'), cssText = read('../design/tokens.css');
    const modeVal = (m: 'dark' | 'light', n: string) => { const sel = m === 'dark' ? ':root,\n:root[data-theme="dark"] {' : ':root[data-theme="light"] {'; return Number(new RegExp(`  ${n}: ([\\d.]+);`).exec(cssText.slice(cssText.indexOf(sel), cssText.indexOf('}', cssText.indexOf(sel))))![1]); };
    const evalCalc = (calc: string, vars: Record<string, number>) => Function(`return ${calc.replace(/^calc\(|\)$/g, '').replace(/var\((--[\w-]+)\)/g, (_, n: string) => String(vars[n]))}`)() as number;
    for (const m of ['dark', 'light'] as const) expect([modeVal(m, '--chart-area-opacity-default'), modeVal(m, '--chart-area-opacity')]).toEqual([themes[m].color.chart.area_opacity, themes[m].color.chart.area_opacity]);
    for (const [file, sel, prop, before] of [['./LineChart.tsx', '.area-top', 'stop-opacity', 0.16], ['./Sparkline.tsx', '.a', 'opacity', 0.12]] as const) {
      const calc = new RegExp(`\\${sel} \\{[^}]*?${prop}: (calc\\([^;]*\\));`).exec(read(file))![1]!;
      expect(evalCalc(calc, { '--chart-area-opacity': 0, '--chart-area-opacity-default': themes.dark.color.chart.area_opacity })).toBe(0);
      expect(evalCalc(calc, { '--chart-area-opacity': 0.28, '--chart-area-opacity-default': themes.dark.color.chart.area_opacity })).toBeCloseTo(before * 2, 10);
    }
    expect(customTheme({ folo_theme: 1, id: 'x', name: 'X', mode: 'dark', color: { chart: { area_opacity: 0 } } }).vars).toEqual([['--chart-area-opacity', '0']]);

    // endMarks, downsample, horizon, runAxis, paintOrder, TouchGesture, pulses, cmOverview, legendColumns
    const ends = [{ id: 'a', end: 'live' as const, x: 100, y: 50, r: 4.25 }, { id: 'b', end: undefined, x: 300, y: 50, r: 3.75 }], edge = BEST_R + 4.25 + MERGE_PX;
    expect([mergedEnds([{ x: 100 - edge + 0.1, y: 50 }], ends), mergedEnds([{ x: 100 - edge, y: 50 }], ends), mergedEnds([{ x: 299, y: 50 }, { x: 10, y: 10 }], ends)]).toEqual([['a'], [null], ['b', null]]);
    expect([endMarkInk('live', 'ink'), endMarkInk('failed', 'var(--text-primary)'), endMarkInk('failed', 'var(--chart-4)'), endMarkInk('stopped', 'var(--chart-4)')]).toEqual([LIVE_INK, 'var(--danger-text)', 'var(--chart-4)', 'var(--chart-4)']);
    const pts = (ys: number[]) => ys.map((y, x) => ({ x, y })), out = downsample(pts(Array.from({ length: 1000 }, (_, i) => (i === 517 ? 50 : Math.sin(i / 20)))), 50);
    expect([out.length <= 101, out.some((pt) => pt.y === 50), out.at(-1)!.x, smooth(pts([10, 0, 0, 0]), 0.6)[3]!.y < 10, nearest(pts([0, 0, 0, 0, 0]), 2.6), nearest([], 1), ticks(0, 100, 5)]).toEqual([true, true, 999, true, 3, -1, [0, 20, 40, 60, 80, 100]]);
    expect([[23.4, 100, 'observed'], [38, 100, 'full'], [0, 0, 'observed']].map(([o, pl, md]) => runHorizon(o as number, pl as number, md as 'observed' | 'full'))).toEqual([[0, 24], [0, 100], [0, 1]]);
    const live = { status: 'running', epoch: 38, epochs: 100 }, done = { status: 'completed', epoch: 150, epochs: 150 }, sr = (id: string, end: number, extra: object = {}) => ({ id, points: [{ x: 0 }, { x: end }], ...extra });
    expect([runLength(live), runLength({ status: 'completed', epoch: 12, epochs: 0 }), lengthRatio([live, done]), axisReason([live, done]), defaultAxis([live, done]), runX(150, done, 'progress'), runEnd('stopping'), runEnd('failed')]).toEqual([100, 12, 1.5, 'span', 'progress', 100, 'live', 'failed']);
    expect([paintOrder([sr('mean', 1, { emphasis: true }), sr('c0', 1, { context: true }), sr('lit', 0.5, { emphasis: true })], (t) => t).map((t) => t.id), paintOrder([sr('done', 150), sr('live', 38, { end: 'live' }), sr('stopped', 61, { pattern: 'dash', end: 'stopped' }), sr('failed', 23, { end: 'failed' })], (t) => t).map((t) => t.id)]).toEqual([['c0', 'mean', 'lit'], ['done', 'live', 'failed', 'stopped']]);
    const g = new TouchGesture(100, 50, null), m = new Map<string, string>(), st = { getItem: (k: string) => m.get(k) ?? null, setItem: (k: string, val: string) => void m.set(k, val) } as Storage;
    expect([new TouchGesture(120, 50, 110).up(120), new TouchGesture(110 + TAP_HIT + 1, 50, 110).up(110 + TAP_HIT + 1), g.move(100 + SCRUB_SLOP, 51), g.up(140)]).toEqual([{ kind: 'clear' }, { kind: 'set', px: 110 + TAP_HIT + 1 }, { kind: 'set', px: 100 + SCRUB_SLOP }, { kind: 'none' }]);
    expect([claimOnce('k', () => st), claimOnce('k', () => st), claimOnce('k', () => { throw new Error('blocked'); }), chartHint({ reading: false, keyFocus: true, tap: true }), chartHint({ reading: false, keyFocus: false, tap: true }), chartHint({ reading: true, keyFocus: true, tap: true })]).toEqual([true, false, false, KEY_HINT, TAP_HINT, null]);
    const p1 = new BestPulse(), f1 = new CompleteFocus(), f2 = new CompleteFocus(), g14 = overviewGeometry(14, 168), g9 = overviewGeometry(9, 168);
    expect([p1.see(12, true), p1.see(13, true), p1.see(14, false), f1.see('completed'), f2.see('running'), f2.see('completed'), g14, overviewHit(18, 40, g9, 9), overviewHit(-1, 4, g9, 9), overviewWindow(1, 6, g14), pageFit(324, 98, 32, 2, 9)!.cols, pageFit(1200, 98, 32, 2, 9), pageRange(108, 36, 6, 9), seriesText('var(--chart-1)'), seriesText('var(--chart-fill-4)'), legendColumns(4, 3), legendColumns(6, 4), legendColumns(3, 0)]).toEqual([0, 1, 1, 0, 0, 1, { cell: 11, gap: 1, size: 167 }, { r: 2, c: 1 }, null, { x: 0, w: 71 }, 6, null, { first: 4, last: 9 }, 'var(--chart-text-1)', 'var(--chart-text-4)', 2, 3, 1]);
  });
});

describe('charts of a run that grows', () => {
  const random = (seed: number) => () => { seed = (seed + 0x6d2b79f5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  const drawn = (positive: boolean) => (p: Pt) => Number.isFinite(p.x) && Number.isFinite(p.y) && (!positive || p.y > 0);
  const same = (a: readonly Pt[], b: readonly Pt[]) => a.length === b.length && a.every((p, i) => p === b[i]);

  it('draws the points and the path a full pass would, through gaps, bursts, resizes, log axes and a restarted list', () => {
    const r = random(3), x = (v: number) => v * 0.7317 - 3, y = (v: number) => 200 - v * 3.3331;
    for (let run = 0; run < 120; run++) {
      const pts: Pt[] = [], gaps = [0, 0.01, 0.2, 0.7][run % 4]!, widths = [2 + Math.floor(r() * 60), 32 + Math.floor(r() * 300)];
      const next = (): Pt => ({
        x: r() < gaps / 4 ? NaN : pts.length,
        y: r() < gaps ? [NaN, Infinity, -Infinity, 0, -1][Math.floor(r() * 5)]! : run % 5 === 0 ? Math.floor(r() * 3) : run % 3 === 0 ? 100 / (pts.length + 1) + r() * 0.01 : (r() - 0.2) * 10,
      });
      for (let step = 0; step < 30; step++) {
        for (let k = r() < 0.7 ? 1 : Math.floor(r() * (r() < 0.2 ? 2000 : 60)); k > 0; k--) pts.push(next());
        if (r() < 0.03) pts.length = Math.floor(pts.length * r());
        const buckets = widths[r() < 0.85 ? 0 : 1]!, log = r() < 0.3, ok = drawn(log), want = downsample(pts, buckets, ok), got = sampleGrown(pts, buckets, log);
        expect(same(got, want), `run ${run}, step ${step}: points`).toBe(true);
        expect(linePath(got, ok, x, y) === line<Pt>().defined(ok).x((p) => x(p.x)).y((p) => y(p.y)).curve(curveLinear)(want), `run ${run}, step ${step}: path`).toBe(true);
        expect(finiteXGrown(pts)).toBe(pts.every((p) => Number.isFinite(p.x)));
      }
    }
  });

  it('writes coordinates as d3 does', () => {
    const r = random(5), d3 = (v: number) => String(Math.round(v * 1000) / 1000), wrong: number[] = [];
    for (let i = 0; i < 50_000; i++) { const v = (r() - 0.4) * 10 ** Math.floor(r() * 14 - 5); if (coordText(v) !== d3(v)) wrong.push(v); }
    for (const v of [0, -0, -0.0004, 0.0005, -1.5, 12, 0.1, 0.01, 0.12, 999.9995, 2147483.647, 2147483.648, -2147483.648, 1e21, NaN, Infinity, -Infinity]) if (coordText(v) !== d3(v)) wrong.push(v);
    expect(wrong).toEqual([]);
  });

  it('samples a series once for every y scale it eases through, and again when it grows, resizes or turns to a log axis', () => {
    const points = Array.from({ length: 5000 }, (_, i) => ({ x: i, y: Math.sin(i / 9) + 1 })), margin = { top: 8, right: 12, bottom: 22, left: 40 }, x = (v: number) => v / 10, scale = (k: number) => (v: number) => v * k;
    for (const grows of [true, false]) {
      const memo = memoPathsOf(), at = (width: number, k: number, log = false, rev = 0) => {
        const series: Series[] = [{ id: 'a', label: 'a', color: 'red', points, rev, grows }], y = scale(k), got = memo(series, 'linear', width, margin, 200, x, y, log);
        expect(got).toEqual(pathsOf([{ ...series[0]!, grows: false }], 'linear', width, margin, 200, x, y, log).map((o) => ({ ...o, s: series[0]! })));
        return got[0]!.sampled;
      };
      const first = at(400, -50);
      expect(at(400, -51)).toBe(first);
      expect(at(500, -51)).not.toBe(first);
      expect(at(500, -51, true)).not.toBe(at(500, -52));
      const before = at(500, -53); points.push({ x: points.length, y: 9 });
      expect(at(500, -53, false, 1)).not.toBe(before);
    }
    const loose: Series[] = [{ id: 'a', label: 'a', color: 'red', points: Array.from({ length: 1000 }, (_, i) => ({ x: i, y: 1 })) }], memo = memoPathsOf();
    memo(loose, 'linear', 300, margin, 200, x, scale(1), false); loose[0]!.points[501] = { x: 501, y: 500 };
    expect(memo(loose, 'linear', 300, margin, 200, x, scale(0.5), false)).toEqual(pathsOf(loose, 'linear', 300, margin, 200, x, scale(0.5), false));
  });
});
