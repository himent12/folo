// @vitest-environment happy-dom
// Consolidated LineChart DOM, interaction, perf, path memoisation, and end-label cadence tests.
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { deep, field, flush as flushSync, signal, tick } from 'fw';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { gChord } from '$lib/shell/shortcuts';
import { memoPathsOf, pathsOf, seriesSummary, type Series } from './lineAxes';
import { createChartEnv, makeRect, sendKey, sendKeyAsync, sendPtr, tapAt } from './testHelpers.testing';

const placed = vi.hoisted(() => ({ n: 0 }));
vi.mock('./endLabels', async (load) => {
  const real = await load<typeof import('./endLabels')>();
  return {
    ...real,
    memoPlaceEndLabels: () => {
      const place = real.memoPlaceEndLabels();
      let last: unknown;
      return (...args: Parameters<typeof real.placeEndLabels>) => {
        const out = place(...args);
        if (out !== last) placed.n++;
        last = out;
        return out;
      };
    },
  };
});

const { default: LineChart } = await import('./LineChart');
type LineChartProps = Parameters<typeof LineChart>[0];
const env = createChartEnv();
afterEach(() => env.teardown());

function mountAt(props: Record<string, unknown>, w = 640) {
  const live = new Proxy({} as LineChartProps, {
    get: (_, k) => props[k as string],
    has: (_, k) => k in props,
    ownKeys: () => Reflect.ownKeys(props),
    getOwnPropertyDescriptor: (_, k) => (k in props ? { configurable: true, enumerable: true, get: () => props[k as string] } : undefined),
  });
  return env.mount(() => <LineChart {...live} bind:picked={field(props as unknown as LineChartProps, 'picked')} />, { width: w });
}

const pts = (f: (x: number) => number, n = 30) => Array.from({ length: n }, (_, x) => ({ x, y: f(x) }));
const copy = (series: Series[]) => series.map((s) => ({ ...s, points: s.points.map((p) => ({ ...p })) }));
const yTicks = (t: Element) => [...t.querySelectorAll('.ticks text[text-anchor="end"]')].map((e) => e.textContent);
const lineA = (n = 4, label = 'mAP') => [{ id: 'a', label, color: 'red', points: pts((x) => x / 10, n) }];

describe('LineChart keyboard and touch', () => {
  it('speaks keyboard-scrubbed values, hints on keyboard focus only, handles arrows/Escape, and clears on external cursor reset', async () => {
    const { target, svg } = mountAt({ series: lineA(), label: 'test chart', xTitle: (x: number) => `Epoch ${x}` }, 400);
    const live = target.querySelector('[aria-live]')!;
    expect(svg.getAttribute('role')).toBe('group');
    await sendKeyAsync(svg, 'End');
    expect(live.textContent).toContain('Epoch 3');
    sendPtr(svg, 'pointermove', { clientX: 10 });
    expect(live.textContent).toBe('');
    await sendKeyAsync(svg, 'End');
    await sendKeyAsync(svg, 'Escape');
    expect(live.textContent).toBe('');
    await sendKeyAsync(svg, 'End');
    expect(live.textContent).toContain('Epoch 3');
    env.teardown();

    const f = mountAt({ series: [{ id: 'a', label: 'a', color: 'red', points: pts((x) => x / 30) }], label: 't', legendNote: 'Last' });
    const note = () => f.target.querySelector('.legend .note')!.textContent;
    f.svg.matches = (() => false) as unknown as typeof f.svg.matches;
    f.svg.dispatchEvent(new FocusEvent('focus')); flushSync();
    expect(note()).toBe('Last');
    f.svg.dispatchEvent(new FocusEvent('blur'));
    f.svg.matches = ((sel: string) => sel === ':focus-visible') as unknown as typeof f.svg.matches;
    f.svg.dispatchEvent(new FocusEvent('focus')); flushSync();
    expect(note()).toBe('← → to inspect');
    sendKey(f.svg, 'ArrowLeft'); await tick();
    expect(note()).toMatch(/^\d+$/);
    f.svg.dispatchEvent(new FocusEvent('blur')); flushSync();
    expect(note()).toBe('Last');
    env.teardown();

    const n = mountAt({ series: lineA(), label: 'nav', xTitle: (x: number) => `Epoch ${x}`, legendNote: 'Latest' }, 400);
    const nLive = n.target.querySelector('[aria-live]')!;
    expect(sendKey(n.svg, 'ArrowLeft', { altKey: true }).defaultPrevented).toBe(false);
    expect(n.target.querySelector('.cursor')).toBeNull();
    expect(sendKey(n.svg, 'Escape').defaultPrevented).toBe(false);
    await sendKeyAsync(n.svg, 'ArrowRight');
    expect(nLive.textContent).toContain('Epoch 0');
    expect(sendKey(n.svg, 'Escape').defaultPrevented).toBe(true);
    expect(n.target.querySelector('.cursor')).toBeNull();
    expect(nLive.textContent).toBe('');
    await sendKeyAsync(n.svg, 'ArrowLeft');
    expect(nLive.textContent).toContain('Epoch 3');
    n.svg.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowLeft', bubbles: true, cancelable: true }));
    n.svg.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true, cancelable: true }));
    flushSync(); await tick(); await tick();
    expect(nLive.textContent).toBe('');
    env.teardown();

    const cursor = signal<number | null>(null);
    const s = env.mount(() => <LineChart series={lineA(3)} label="synced" xTitle={(x) => `Epoch ${x}`} bind:cursor={cursor} />, { width: 400 });
    await sendKeyAsync(s.svg, 'End');
    expect(s.target.querySelector('[aria-live]')!.textContent).toContain('Epoch 2');
    cursor.set(null); flushSync();
    expect(s.target.querySelector('[aria-live]')!.textContent).toBe('');
  });

  it('pins on tap, keeps on leave/blur, releases on outside/re-tap/Escape (deferring to blockers), and avoids phantom pins', () => {
    const t1 = mountAt({ series: lineA(5, 'long'), label: 'touch', xTitle: (x: number) => `Epoch ${x}` }, 400);
    tapAt(t1.svg, 300);
    sendPtr(t1.svg, 'pointerleave', { pointerType: 'touch', clientX: 300, clientY: 50 });
    t1.svg.dispatchEvent(new FocusEvent('blur')); flushSync();
    expect(t1.target.querySelector('.cursor.pinned')).toBeTruthy();
    expect(t1.target.querySelector('.pill text')!.textContent).toMatch(/^Epoch \d$/);
    sendPtr(document.body, 'pointerdown', { pointerType: 'touch' });
    expect(t1.target.querySelector('.cursor')).toBeNull();
    env.teardown();

    const t2 = mountAt({ series: lineA(5, 'a'), label: 'touch' }, 600);
    tapAt(t2.svg, 300);
    tapAt(t2.svg, Number(t2.target.querySelector('.cursor')!.getAttribute('x1')) + 4);
    expect(t2.target.querySelector('.cursor')).toBeNull();
    tapAt(t2.svg, 300);
    expect(t2.target.querySelector('.cursor.pinned')).toBeTruthy();
    const tip = Object.assign(document.createElement('div'), { id: 'folo-tooltip' });
    tip.setAttribute('data-show', '');
    for (const el of [Object.assign(document.createElement('dialog'), { open: true }), Object.assign(document.createElement('div'), { className: 'info-pop open' }), tip]) {
      env.withBlocker(el, () => {
        expect(sendKey(document, 'Escape', { bubbles: false }).defaultPrevented).toBe(false);
        expect(t2.target.querySelector('.cursor.pinned')).toBeTruthy();
      });
    }
    env.withBlocker(document.createElement('input'), () => {
      expect(sendKey(document.body.lastElementChild!, 'Escape').defaultPrevented).toBe(false);
      expect(t2.target.querySelector('.cursor.pinned')).toBeTruthy();
    });
    gChord.set(true); env.defer(() => gChord.set(false));
    expect(sendKey(document, 'Escape', { bubbles: false }).defaultPrevented).toBe(false);
    expect(t2.target.querySelector('.cursor.pinned')).toBeTruthy();
    gChord.set(false);
    expect(sendKey(document, 'Escape', { bubbles: false }).defaultPrevented).toBe(true);
    expect(t2.target.querySelector('.cursor')).toBeNull();
    env.teardown();

    tapAt(mountAt({ series: [], label: 'empty' }, 400).svg, 200);
    expect(sendKey(document, 'Escape', { bubbles: false }).defaultPrevented).toBe(false);
    const props = deep({ series: lineA(3), label: 'live', xDomain: [0, 20] as [number, number], picked: null as string | null });
    const t3 = mountAt(props, 400);
    tapAt(t3.svg, 350);
    expect(t3.target.querySelector('.cursor')).toBeNull();
    expect(sendKey(document, 'Escape', { bubbles: false }).defaultPrevented).toBe(false);
    tapAt(t3.svg, 60);
    expect(t3.target.querySelector('.cursor.pinned')).toBeTruthy();
    props.series = []; flushSync();
    expect(sendKey(document, 'Escape', { bubbles: false }).defaultPrevented).toBe(false);
  });
});

describe('LineChart pick, ticks, annotations, end labels, and marks', () => {
  it('picks nearest pickable line and formats ticks and colliding xMark/xEvent annotations', () => {
    const flat = (id: string, y: number) => ({ id, label: id, color: 'grey', context: true, points: [0, 5, 10].map((x) => ({ x, y })) });
    const picks: string[] = [];
    const props = deep({
      series: [flat('c0', 0.2), flat('c1', 0.8), { id: 'mean', label: 'mean', color: 'black', points: [0, 10].map((x) => ({ x, y: 0.5 })) }],
      label: 'pr', height: 200, yDomain: [0, 1] as [number, number], legend: false,
      pick: (s: { id: string }) => s.id.startsWith('c'), picked: null as string | null, onpick: (id: string) => picks.push(id),
    });
    const { svg } = mountAt(props, 400);
    sendPtr(svg, 'pointermove', { clientX: 200, clientY: 47 }); expect(props.picked).toBe('c1');
    sendPtr(svg, 'pointerup', { clientX: 200, clientY: 47, button: 0 }); expect(picks).toEqual(['c1']);
    sendPtr(svg, 'pointermove', { clientX: 200, clientY: 140 }); expect(props.picked).toBe('c0');
    sendPtr(svg, 'pointermove', { clientX: 200, clientY: 93 }); expect(props.picked).toBeNull();
    sendPtr(svg, 'pointerup', { clientX: 200, clientY: 93, button: 0 }); expect(picks).toEqual(['c1']);
    env.teardown();

    const xs = [...mountAt({ series: [{ id: 'a', label: 'loss', color: 'red', points: [0, 0.25, 0.5].map((x) => ({ x, y: 1 - x })) }], label: 'short', xDomain: [0, 1] }, 600).target.querySelectorAll('.ticks text')].map((t) => t.textContent).slice(-6);
    expect(new Set(xs).size).toBe(xs.length);
    expect(yTicks(mountAt({ series: [{ id: 'a', label: 'a', color: 'red', points: pts((x) => x / 30) }], label: 't', yDomain: [0, 1] }).target)).toEqual(['0.00', '0.25', '0.50', '0.75', '1.00']);
    const logOne = (d: [number, number]) => mountAt({ series: [{ id: 'a', label: 'a', color: 'red', points: pts((x) => 0.3 + x / 3) }], label: 't', yLog: true, yDomain: d });
    const la = logOne([0.2, 10]), lb = logOne([0.01, 10]);
    expect(yTicks(la.target)).toEqual(['0.2', '0.5', '1', '2', '5', '10']);
    expect(la.target.querySelectorAll('.grid line').length).toBe(6);
    expect(yTicks(lb.target)).toEqual(['0.01', '0.1', '1', '10']);
    expect(lb.target.querySelectorAll('.grid line.minor').length).toBe(6);
    env.teardown();

    const series = [{ id: 'a', label: 'a', color: 'red', points: pts((x) => x), end: 'failed' }];
    expect(mountAt({ series, label: 't', xMark: { x: 25, label: 'mosaic off' } }).target.querySelector('.mark-line')).not.toBeNull();
    expect(mountAt({ series, label: 't', xMark: { x: 40, label: 'mosaic off' } }).target.querySelector('.mark-line')).toBeNull();
    const labels = (t: Element) => [...t.querySelectorAll('text.mark-label')].map((l) => ({ text: l.textContent, y: Number(l.getAttribute('y')), anchor: l.getAttribute('text-anchor') }));
    const alone = mountAt({ series, label: 't', xDomain: [0, 29], xEvent: { x: 29, label: 'failed during epoch 30' } });
    expect(alone.target.querySelectorAll('.mark-line').length).toBe(1);
    expect(labels(alone.target)[0]).toMatchObject({ text: 'failed during epoch 30', anchor: 'end' });
    const [m1, e1] = labels(mountAt({ series, label: 't', xDomain: [0, 29], xMark: { x: 3, label: 'mosaic off' }, xEvent: { x: 29, label: 'failed during epoch 30' } }).target);
    expect(m1!.text).toBe('mosaic off'); expect(e1!.y).toBe(m1!.y);
    const [m2, e2] = labels(mountAt({ series, label: 't', xDomain: [0, 29], xMark: { x: 26, label: 'mosaic off' }, xEvent: { x: 29, label: 'failed during epoch 30' } }).target);
    expect(e2!.y).toBeGreaterThan(m2!.y);
    expect(labels(mountAt({ series, label: 't', xDomain: [0, 29], xEvent: { x: 40, label: 'failed during epoch 41' } }).target)).toEqual([]);
  });

  it('renders status end labels, merged best rings, incremental pulse/focus, compositor-only beats, and self-healing rect', () => {
    const series = [
      { id: 'a', label: 'fasteners-s', color: 'red', end: 'live' as const, points: pts((x) => x / 30).slice(0, 12) },
      { id: 'b', label: 'shapes-hard-s', color: 'blue', end: 'stopped' as const, points: pts((x) => x / 40).slice(0, 20) },
      { id: 'c', label: 'a-very-long-run-name-indeed', color: 'green', end: 'failed' as const, points: pts((x) => x / 50).slice(0, 8) },
      { id: 'd', label: 'fasteners-n', color: 'orange', points: pts((x) => x / 35) },
    ];
    expect([...mountAt({ series, label: 'cmp', endLabels: true, endDots: true, xDomain: [0, 29] }, 900).target.querySelectorAll('.end-label')].map((t) => t.textContent).sort()).toEqual([
      'a-very-long-run-n… · failed', 'fasteners-n', 'fasteners-s · live', 'shapes-hard-s · stopped',
    ]);
    expect(mountAt({ series, label: 'cmp', endLabels: true, endDots: true, xDomain: [0, 29] }, 340).target.querySelector('.end-label')).toBeNull();
    const failed = mountAt({
      series: [{ id: 'm', label: 'mAP50-95', color: 'ink', end: 'failed' as const, points: Array.from({ length: 23 }, (_, i) => ({ x: i + 1, y: 0.1 + i / 100 })) }],
      label: 'failed', endDots: true, markers: [{ x: 23, y: 0.1 + 22 / 100, label: 'best', quiet: true }], xDomain: [0, 100],
    });
    expect(failed.target.querySelector<SVGElement>('path.end-x')?.style.stroke).toBe('var(--danger-text)');
    expect(failed.target.querySelectorAll('.marker .ring')).toHaveLength(1);
    expect(failed.target.querySelector('circle.end-live')).toBeNull();
    expect([...failed.target.querySelectorAll('.marker, path.end-x')].map((m) => m.tagName.toLowerCase())).toEqual(['g', 'path']);
    env.teardown();

    const marker = { x: 20, y: 0.66, label: 'best', quiet: true };
    const props = deep({ series: [{ id: 'd', label: 'd', color: 'ink', points: pts((x) => x / 30) }], label: 'best', markers: [{ ...marker, pulse: 3, focus: 1 }] as (typeof marker & { pulse?: number; focus?: number })[] });
    const best = mountAt(props);
    expect(best.target.querySelector('.marker .ring')).toBeTruthy();
    expect(best.target.querySelector('.marker .pulse')).toBeNull();
    expect(best.target.querySelector('.marker .focus')).toBeNull();
    props.markers = [{ ...marker, pulse: 4, focus: 2 }]; flushSync();
    const ringEl = best.target.querySelector('.marker .ring'), pulseEl = best.target.querySelector('.marker .pulse'), focusEl = best.target.querySelector('.marker .focus');
    expect(ringEl).toBeTruthy(); expect(pulseEl).toBeTruthy(); expect(focusEl).toBeTruthy();
    props.markers = [{ ...marker, pulse: 4, focus: 2 }]; flushSync();
    expect(best.target.querySelector('.marker .ring')).toBe(ringEl);
    expect(best.target.querySelector('.marker .pulse')).toBe(pulseEl);
    expect(best.target.querySelector('.marker .focus')).toBe(focusEl);

    const live = mountAt({ series: [{ id: 'live', label: 'mAP50-95', color: 'ink', end: 'live' as const, points: pts((x) => x / 30) }], label: 'live', endDots: true });
    expect(live.target.querySelector('svg .end-beat')).toBeNull();
    const layer = live.target.querySelector<HTMLElement>('.plot > .end-beat-layer'), wrap = layer?.querySelector<HTMLElement>('span.end-beat-wrap'), beat = wrap?.querySelector<HTMLElement>('span.end-beat'), dot = live.target.querySelector('circle.end-dot.end-live');
    expect(layer?.getAttribute('aria-hidden')).toBe('true');
    expect(wrap?.style.transform).toBe(`translate(${dot?.getAttribute('cx')}px, ${dot?.getAttribute('cy')}px)`);
    expect([beat?.style.width, beat?.style.height]).toEqual(['9.5px', '9.5px']);
    const cssText = readFileSync(resolve(import.meta.dirname, 'LineChart.tsx'), 'utf8').replace(/\/\*[\s\S]*?\*\//g, '');
    expect(cssText).not.toContain('transform-box: fill-box');
    expect(cssText).toContain('.end-beat-layer');
    expect(cssText).toContain('will-change: transform, opacity;');
    expect(cssText).toContain('pointer-events: none;');

    const { target, svg } = mountAt({ series: [{ id: 'a', label: 'Loss', color: 'ink', points: [{ x: 1, y: 1 }, { x: 2, y: 0.5 }, { x: 3, y: 0.2 }] }], label: 'loss', yLabel: 'Loss', yTickValues: [], legendNote: 'Last' });
    expect(target.querySelector('text.x-label')?.getAttribute('y')).toBe('10');
    let left = 0, top = 0;
    svg.getBoundingClientRect = () => makeRect(left, top, 640, 180);
    sendPtr(svg, 'pointerenter', { clientX: 60, clientY: 90, pointerType: 'mouse' });
    sendPtr(svg, 'pointermove', { clientX: 60, clientY: 90, pointerType: 'mouse' });
    expect(target.querySelector('.legend .note')?.textContent).toBe('1');
    sendPtr(svg, 'pointermove', { clientX: 340, clientY: 90, pointerType: 'mouse' });
    expect(target.querySelector('.legend .note')?.textContent).toBe('2');
    left = 200; top = 300;
    sendPtr(svg, 'pointermove', { clientX: 260, clientY: 390, pointerType: 'mouse' });
    expect(target.querySelector('.legend .note')?.textContent).toBe('1');
  });
});

describe('LineChart perf, end-label cadence, and memoPathsOf', () => {
  it('avoids rAF on unchanged polls, places end labels once per domain change, keeps line DOM static on hover, and caches SVG rect', async () => {
    vi.useFakeTimers({ toFake: ['requestAnimationFrame', 'cancelAnimationFrame', 'performance'] });
    env.defer(() => vi.useRealTimers());
    const raf = vi.spyOn(window, 'requestAnimationFrame');
    const s2 = [{ id: 'a', label: 'box', color: 'red', points: pts((x) => 2 - x / 40, 40) }, { id: 'b', label: 'cls', color: 'blue', points: pts((x) => 1.5 - x / 60, 40) }];
    const p1 = deep({ series: s2 });
    env.mount(() => <LineChart series={p1.series} label="perf" endDots />, { width: 640 });
    raf.mockClear();
    for (let i = 0; i < 10; i++) { p1.series = copy(s2); flushSync(); vi.advanceTimersByTime(250); }
    expect(raf.mock.calls.length).toBe(0);
    p1.series = [...copy(s2), { id: 'c', label: 'dfl', color: 'green', points: pts((x) => 4 - x / 20, 40) }];
    flushSync(); vi.advanceTimersByTime(400);
    const eased = raf.mock.calls.length;
    expect(eased).toBeGreaterThan(5);
    vi.advanceTimersByTime(1000);
    expect(raf.mock.calls.length).toBe(eased);
    env.teardown();

    vi.useFakeTimers({ toFake: ['requestAnimationFrame', 'cancelAnimationFrame', 'performance'] });
    env.defer(() => vi.useRealTimers());
    const elSeries = [{ id: 'a', label: 'fasteners-s', color: 'red', points: pts((x) => 0.1 + x / 60) }, { id: 'b', label: 'shapes-hard-s', color: 'blue', points: pts((x) => 0.05 + x / 120) }];
    const p2 = deep({ series: elSeries, label: 'cmp', endLabels: true, yDomain: [0, 1] as [number, number] });
    const elView = env.mount(() => <LineChart series={p2.series} label={p2.label} endLabels={p2.endLabels} yDomain={p2.yDomain} />, { width: 900 });
    const yOf = (t: string) => Number([...elView.target.querySelectorAll<SVGElement>('.end-label')].find((e) => e.textContent === t)!.getAttribute('y'));
    const before = placed.n, startY = yOf('fasteners-s');
    p2.yDomain = [0, 2]; flushSync();
    const seenY = new Set<number>();
    for (let t = 0; t < 400; t += 16) { vi.advanceTimersByTime(16); flushSync(); seenY.add(yOf('fasteners-s')); }
    expect(seenY.size).toBeGreaterThan(2);
    expect(yOf('fasteners-s')).toBeGreaterThan(startY);
    expect(placed.n - before).toBe(1);
    p2.series = copy(elSeries); flushSync();
    expect(placed.n - before).toBe(1);
    env.teardown();

    const hoverSeries = [{ id: 'a', label: 'box', color: 'red', area: true, points: pts((x) => 2 - x / 40, 40) }, { id: 'b', label: 'cls', color: 'blue', pattern: 'dot' as const, end: 'live' as const, points: pts((x) => 1.5 - x / 60, 30) }];
    const h = env.mount(() => <LineChart series={hoverSeries} label="perf" endDots />, { width: 640 });
    const data = h.target.querySelector('g[clip-path]')!, lines = [...data.querySelectorAll('path')], ends = [...h.svg.querySelectorAll('.end-dot')], beats = [...h.target.querySelectorAll('.end-beat-wrap')];
    expect(lines.length).toBeGreaterThan(2); expect(ends.length).toBe(2); expect(beats.length).toBe(1);
    const seen: MutationRecord[] = [], watch = new MutationObserver((m) => seen.push(...m));
    env.defer(() => watch.disconnect());
    watch.observe(data, { subtree: true, childList: true, attributes: true, characterData: true });
    for (const e of [...ends, ...beats]) watch.observe(e, { attributes: true });
    for (let px = 60; px < 600; px += 20) sendPtr(h.svg, 'pointermove', { clientX: px, clientY: 50 });
    expect(h.target.querySelector('.cursor')).not.toBeNull();
    seen.push(...watch.takeRecords());
    expect(seen).toEqual([]);
    expect([...data.querySelectorAll('path')]).toEqual(lines);
    expect([...h.svg.querySelectorAll('.end-dot')]).toEqual(ends);
    expect([...h.target.querySelectorAll('.end-beat-wrap')]).toEqual(beats);
    env.teardown();

    const rc = env.mount(() => <LineChart series={[{ id: 'a', label: 'box', color: 'red', points: pts((x) => 2 - x / 20, 20) }]} label="perf" endDots />, { width: 640 });
    await Promise.resolve();
    const rectSpy = vi.spyOn(rc.svg, 'getBoundingClientRect');
    sendPtr(rc.svg, 'pointerenter');
    sendPtr(rc.svg, 'pointermove', { clientX: 60, clientY: 50 });
    rectSpy.mockClear();
    for (let px = 80; px < 300; px += 20) sendPtr(rc.svg, 'pointermove', { clientX: px, clientY: 50 });
    expect(rectSpy).toHaveBeenCalledTimes(1);
    window.dispatchEvent(new Event('scroll'));
    sendPtr(rc.svg, 'pointermove', { clientX: 120, clientY: 50 });
    expect(rectSpy).toHaveBeenCalledTimes(2);
    sendPtr(rc.svg, 'pointerleave');
    sendPtr(rc.svg, 'pointermove', { clientX: 140, clientY: 50 });
    expect(rectSpy).toHaveBeenCalledTimes(3);
  });

  it('memoises per-series paths, detects in-place appends/slices, and computes seriesSummary', () => {
    const scale = (k: number) => (v: number) => v * k, x = scale(10), y = scale(-50), margin = { top: 8, right: 12, bottom: 22, left: 40 };
    const run = (id: string, n: number) => ({ id, label: id, color: 'red', points: pts((i) => Math.sin(i / 50) + i / 1e4, n) });
    const memo = memoPathsOf();
    const runs: Series[] = [run('a', 5000), run('b', 5000), run('c', 5000), { ...run('d', 600), lower: pts((i) => i / 1e3, 600) }];
    expect(memo(runs, 'linear', 900, margin, 200, x, y, false)).toEqual(pathsOf(runs, 'linear', 900, margin, 200, x, y, false));
    memo.stats.built = 0;
    expect(memo(copy(runs), 'linear', 900, margin, 200, x, y, false)).toEqual(pathsOf(runs, 'linear', 900, margin, 200, x, y, false));
    expect(memo.stats.built).toBe(0);
    const grown = [...runs.slice(0, 3), { ...runs[3]!, points: [...runs[3]!.points, { x: 600, y: 0.4 }], lower: [...runs[3]!.lower!, { x: 600, y: 0.3 }] }];
    expect(memo(grown, 'linear', 900, margin, 200, x, y, false)).toEqual(pathsOf(grown, 'linear', 900, margin, 200, x, y, false));
    expect(memo.stats.built).toBe(1);
    expect(memo(grown, 'linear', 900, margin, 200, scale(11), y, false)).toEqual(pathsOf(grown, 'linear', 900, margin, 200, scale(11), y, false));
    expect(memo.stats.built).toBe(5);

    const m2 = memoPathsOf(), sharedPts = [{ x: 0, y: 1.5 }, { x: 1, y: 1.2 }], rev = 1;
    const make = (): Series[] => [{ id: 'loss', label: 'loss', color: 'red', points: sharedPts, bounds: { lo: 1.2, hi: 1.5 }, rev }];
    expect(m2(make(), 'linear', 900, margin, 200, x, y, false)).toEqual(pathsOf(make(), 'linear', 900, margin, 200, x, y, false));
    expect(seriesSummary(make())[0]).toMatchObject({ last: 1.2, lo: 1.2, hi: 1.5 });
    sharedPts.push({ x: 2, y: 0.4 });
    m2.stats.built = 0;
    const sliced: Series[] = [{ id: 'loss', label: 'loss', color: 'red', points: sharedPts.slice(), rev }];
    expect(m2(sliced, 'linear', 900, margin, 200, x, y, false)).toEqual(pathsOf(sliced, 'linear', 900, margin, 200, x, y, false));
    expect(m2.stats.built).toBe(1);

    const mutable = [{ x: 0, y: 1 }, { x: 1, y: 9 }, { x: 2, y: 2 }], s1: Series[] = [{ id: 'm', label: 'm', color: 'red', points: mutable }];
    expect(seriesSummary(s1)[0]).toMatchObject({ lo: 1, hi: 9, last: 2 });
    mutable[1] = { x: 1, y: 3 }; mutable.push({ x: 3, y: 4 });
    expect(seriesSummary(s1)[0]).toMatchObject({ lo: 1, hi: 4, last: 4 });
  });
});
