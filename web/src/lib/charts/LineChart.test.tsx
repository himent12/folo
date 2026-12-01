// @vitest-environment happy-dom
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { deep, field, flush as flushSync, signal, tick } from 'fw';
import { afterEach, describe, expect, it } from 'vitest';
import { gChord } from '$lib/shell/shortcuts';
import LineChart, { type LineChartProps } from './LineChart';
import { createChartEnv, makeRect, sendKey, sendKeyAsync, sendPtr, tapAt } from './testHelpers.testing';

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
const yTicks = (t: Element) => [...t.querySelectorAll('.ticks text[text-anchor="end"]')].map((e) => e.textContent);
const lineA = (n = 4, label = 'mAP') => [{ id: 'a', label, color: 'red', points: pts((x) => x / 10, n) }];

describe('LineChart keyboard', () => {
  it('speaks keyboard-scrubbed values and goes quiet on pointer movement', async () => {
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
  });

  it('hints at the arrow keys while the plot has keyboard focus, until a value is read out; never on a mouse focus', async () => {
    const { target, svg } = mountAt({ series: [{ id: 'a', label: 'a', color: 'red', points: pts((x) => x / 30) }], label: 't', legendNote: 'Last' });
    const note = () => target.querySelector('.legend .note')!.textContent;
    svg.matches = (() => false) as unknown as typeof svg.matches;
    svg.dispatchEvent(new FocusEvent('focus'));
    flushSync();
    expect(note()).toBe('Last');
    svg.dispatchEvent(new FocusEvent('blur'));
    svg.matches = ((sel: string) => sel === ':focus-visible') as unknown as typeof svg.matches;
    svg.dispatchEvent(new FocusEvent('focus'));
    flushSync();
    expect(note()).toBe('← → to inspect');
    sendKey(svg, 'ArrowLeft');
    await tick();
    expect(note()).toMatch(/^\d+$/);
    svg.dispatchEvent(new FocusEvent('blur'));
    flushSync();
    expect(note()).toBe('Last');
  });

  it('starts from the first point on ArrowRight and last point on ArrowLeft, ignores modifier-held arrows, and consumes Escape only while active', async () => {
    const { target, svg } = mountAt({ series: lineA(), label: 'nav', xTitle: (x: number) => `Epoch ${x}`, legendNote: 'Latest' }, 400);
    const live = target.querySelector('[aria-live]')!;
    expect(sendKey(svg, 'ArrowLeft', { altKey: true }).defaultPrevented).toBe(false);
    expect(target.querySelector('.cursor')).toBeNull();
    expect(sendKey(svg, 'Escape').defaultPrevented).toBe(false);

    await sendKeyAsync(svg, 'ArrowRight');
    expect(live.textContent).toContain('Epoch 0');
    expect(sendKey(svg, 'Escape').defaultPrevented).toBe(true);
    expect(target.querySelector('.cursor')).toBeNull();
    expect(live.textContent).toBe('');

    await sendKeyAsync(svg, 'ArrowLeft');
    expect(live.textContent).toContain('Epoch 3');
    svg.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowLeft', bubbles: true, cancelable: true }));
    svg.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true, cancelable: true }));
    flushSync();
    await tick();
    await tick();
    expect(live.textContent).toBe('');
  });

  it('clears spoken text when an external bound cursor resets to null', async () => {
    const cursor = signal<number | null>(null);
    const { target, svg } = env.mount(() => <LineChart series={lineA(3)} label="synced" xTitle={(x) => `Epoch ${x}`} bind:cursor={cursor} />, { width: 400 });
    const live = target.querySelector('[aria-live]')!;
    await sendKeyAsync(svg, 'End');
    expect(live.textContent).toContain('Epoch 2');
    cursor.set(null);
    flushSync();
    expect(live.textContent).toBe('');
  });
});

describe('LineChart touch readout', () => {
  it('pins the cursor on a tap, keeps it when the finger lifts or focus blurs, and lets go on a tap outside', () => {
    const { target, svg } = mountAt({ series: lineA(5, 'long'), label: 'touch', xTitle: (x: number) => `Epoch ${x}` }, 400);
    tapAt(svg, 300);
    sendPtr(svg, 'pointerleave', { pointerType: 'touch', clientX: 300, clientY: 50 });
    svg.dispatchEvent(new FocusEvent('blur'));
    flushSync();
    expect(target.querySelector('.cursor.pinned')).toBeTruthy();
    expect(target.querySelector('.pill text')!.textContent).toMatch(/^Epoch \d$/);
    sendPtr(document.body, 'pointerdown', { pointerType: 'touch' });
    expect(target.querySelector('.cursor')).toBeNull();
  });

  it('lets go when the pinned cursor is tapped again, or on Escape (deferring to dialogs, popovers, tooltips, inputs, and gChord)', () => {
    const { target, svg } = mountAt({ series: lineA(5, 'a'), label: 'touch' }, 600);
    tapAt(svg, 300);
    tapAt(svg, Number(target.querySelector('.cursor')!.getAttribute('x1')) + 4);
    expect(target.querySelector('.cursor')).toBeNull();
    tapAt(svg, 300);
    expect(target.querySelector('.cursor.pinned')).toBeTruthy();

    const tip = Object.assign(document.createElement('div'), { id: 'folo-tooltip' });
    tip.setAttribute('data-show', '');
    for (const el of [Object.assign(document.createElement('dialog'), { open: true }), Object.assign(document.createElement('div'), { className: 'info-pop open' }), tip]) {
      env.withBlocker(el, () => {
        expect(sendKey(document, 'Escape', { bubbles: false }).defaultPrevented).toBe(false);
        expect(target.querySelector('.cursor.pinned')).toBeTruthy();
      });
    }
    env.withBlocker(document.createElement('input'), () => {
      expect(sendKey(document.body.lastElementChild!, 'Escape').defaultPrevented).toBe(false);
      expect(target.querySelector('.cursor.pinned')).toBeTruthy();
    });
    gChord.set(true);
    env.defer(() => gChord.set(false));
    expect(sendKey(document, 'Escape', { bubbles: false }).defaultPrevented).toBe(false);
    expect(target.querySelector('.cursor.pinned')).toBeTruthy();
    gChord.set(false);
    expect(sendKey(document, 'Escape', { bubbles: false }).defaultPrevented).toBe(true);
    expect(target.querySelector('.cursor')).toBeNull();
  });

  it('does not arm a phantom touch pin on an empty chart or in a live chart future band, and drops the pin if data clears', () => {
    tapAt(mountAt({ series: [], label: 'empty' }, 400).svg, 200);
    expect(sendKey(document, 'Escape', { bubbles: false }).defaultPrevented).toBe(false);

    const props = deep({ series: lineA(3), label: 'live', xDomain: [0, 20] as [number, number], picked: null as string | null });
    const { target, svg } = mountAt(props, 400);
    tapAt(svg, 350);
    expect(target.querySelector('.cursor')).toBeNull();
    expect(sendKey(document, 'Escape', { bubbles: false }).defaultPrevented).toBe(false);

    tapAt(svg, 60);
    expect(target.querySelector('.cursor.pinned')).toBeTruthy();
    props.series = [];
    flushSync();
    expect(sendKey(document, 'Escape', { bubbles: false }).defaultPrevented).toBe(false);
  });
});

describe('LineChart pick', () => {
  it('picks out the line nearest the pointer where it is drawn, and a click acts on it', () => {
    const flat = (id: string, y: number) => ({ id, label: id, color: 'grey', context: true, points: [0, 5, 10].map((x) => ({ x, y })) });
    const picks: string[] = [];
    const props = deep({
      series: [flat('c0', 0.2), flat('c1', 0.8), { id: 'mean', label: 'mean', color: 'black', points: [0, 10].map((x) => ({ x, y: 0.5 })) }],
      label: 'pr', height: 200, yDomain: [0, 1] as [number, number], legend: false,
      pick: (s: { id: string }) => s.id.startsWith('c'), picked: null as string | null, onpick: (id: string) => picks.push(id),
    });
    const { svg } = mountAt(props, 400);
    sendPtr(svg, 'pointermove', { clientX: 200, clientY: 47 });
    expect(props.picked).toBe('c1');
    sendPtr(svg, 'pointerup', { clientX: 200, clientY: 47, button: 0 });
    expect(picks).toEqual(['c1']);
    sendPtr(svg, 'pointermove', { clientX: 200, clientY: 140 });
    expect(props.picked).toBe('c0');
    sendPtr(svg, 'pointermove', { clientX: 200, clientY: 93 });
    expect(props.picked).toBeNull();
    sendPtr(svg, 'pointerup', { clientX: 200, clientY: 93, button: 0 });
    expect(picks).toEqual(['c1']);
  });
});

describe('LineChart ticks', () => {
  it('formats short x domains with decimals, fixed linear y domains in nice steps, and log 1-2-5/decade ticks', () => {
    const xs = [...mountAt({ series: [{ id: 'a', label: 'loss', color: 'red', points: [0, 0.25, 0.5].map((x) => ({ x, y: 1 - x })) }], label: 'short', xDomain: [0, 1] }, 600).target.querySelectorAll('.ticks text')].map((t) => t.textContent).slice(-6);
    expect(new Set(xs).size).toBe(xs.length);
    expect(yTicks(mountAt({ series: [{ id: 'a', label: 'a', color: 'red', points: pts((x) => x / 30) }], label: 't', yDomain: [0, 1] }).target)).toEqual(['0.00', '0.25', '0.50', '0.75', '1.00']);

    const logOne = (d: [number, number]) => mountAt({ series: [{ id: 'a', label: 'a', color: 'red', points: pts((x) => 0.3 + x / 3) }], label: 't', yLog: true, yDomain: d });
    const a = logOne([0.2, 10]);
    expect(yTicks(a.target)).toEqual(['0.2', '0.5', '1', '2', '5', '10']);
    expect(a.target.querySelectorAll('.grid line').length).toBe(6);
    const b = logOne([0.01, 10]);
    expect(yTicks(b.target)).toEqual(['0.01', '0.1', '1', '10']);
    expect(b.target.querySelectorAll('.grid line.minor').length).toBe(6);
  });

  it('renders xMark and xEvent annotations inside the domain, placing colliding events inside the plot top', () => {
    const series = [{ id: 'a', label: 'a', color: 'red', points: pts((x) => x), end: 'failed' }];
    expect(mountAt({ series, label: 't', xMark: { x: 25, label: 'mosaic off' } }).target.querySelector('.mark-line')).not.toBeNull();
    expect(mountAt({ series, label: 't', xMark: { x: 40, label: 'mosaic off' } }).target.querySelector('.mark-line')).toBeNull();

    const labels = (t: Element) => [...t.querySelectorAll('text.mark-label')].map((l) => ({ text: l.textContent, y: Number(l.getAttribute('y')), anchor: l.getAttribute('text-anchor') }));
    const alone = mountAt({ series, label: 't', xDomain: [0, 29], xEvent: { x: 29, label: 'failed during epoch 30' } });
    expect(alone.target.querySelectorAll('.mark-line').length).toBe(1);
    expect(labels(alone.target)[0]).toMatchObject({ text: 'failed during epoch 30', anchor: 'end' });
    const [m1, e1] = labels(mountAt({ series, label: 't', xDomain: [0, 29], xMark: { x: 3, label: 'mosaic off' }, xEvent: { x: 29, label: 'failed during epoch 30' } }).target);
    expect(m1!.text).toBe('mosaic off');
    expect(e1!.y).toBe(m1!.y);
    const [m2, e2] = labels(mountAt({ series, label: 't', xDomain: [0, 29], xMark: { x: 26, label: 'mosaic off' }, xEvent: { x: 29, label: 'failed during epoch 30' } }).target);
    expect(e2!.y).toBeGreaterThan(m2!.y);
    expect(labels(mountAt({ series, label: 't', xDomain: [0, 29], xEvent: { x: 40, label: 'failed during epoch 41' } }).target)).toEqual([]);
  });
});

describe('LineChart end labels and marks', () => {
  it('names the status after a label, never cuts status, hides labels on narrow plots, and layers merged best ring under failed cross', () => {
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
    const cross = failed.target.querySelector<SVGElement>('path.end-x');
    expect(cross?.style.stroke).toBe('var(--danger-text)');
    expect(failed.target.querySelectorAll('.marker .ring')).toHaveLength(1);
    expect(failed.target.querySelector('circle.end-live')).toBeNull();
    expect([...failed.target.querySelectorAll('.marker, path.end-x')].map((m) => m.tagName.toLowerCase())).toEqual(['g', 'path']);
  });

  it('pulses/focuses best markers only when counts increment, renders compositor-only live heartbeat overlay, and self-heals cached SVG rect', () => {
    const marker = { x: 20, y: 0.66, label: 'best', quiet: true };
    const props = deep({ series: [{ id: 'd', label: 'd', color: 'ink', points: pts((x) => x / 30) }], label: 'best', markers: [{ ...marker, pulse: 3, focus: 1 }] as (typeof marker & { pulse?: number; focus?: number })[] });
    const best = mountAt(props);
    expect(best.target.querySelector('.marker .ring')).toBeTruthy();
    expect(best.target.querySelector('.marker .pulse')).toBeNull();
    expect(best.target.querySelector('.marker .focus')).toBeNull();
    props.markers = [{ ...marker, pulse: 4, focus: 2 }];
    flushSync();
    const ringEl = best.target.querySelector('.marker .ring');
    const pulseEl = best.target.querySelector('.marker .pulse');
    const focusEl = best.target.querySelector('.marker .focus');
    expect(ringEl).toBeTruthy();
    expect(pulseEl).toBeTruthy();
    expect(focusEl).toBeTruthy();
    props.markers = [{ ...marker, pulse: 4, focus: 2 }];
    flushSync();
    expect(best.target.querySelector('.marker .ring')).toBe(ringEl);
    expect(best.target.querySelector('.marker .pulse')).toBe(pulseEl);
    expect(best.target.querySelector('.marker .focus')).toBe(focusEl);

    const live = mountAt({ series: [{ id: 'live', label: 'mAP50-95', color: 'ink', end: 'live' as const, points: pts((x) => x / 30) }], label: 'live', endDots: true });
    expect(live.target.querySelector('svg .end-beat')).toBeNull();
    const layer = live.target.querySelector<HTMLElement>('.plot > .end-beat-layer');
    const wrap = layer?.querySelector<HTMLElement>('span.end-beat-wrap');
    const beat = wrap?.querySelector<HTMLElement>('span.end-beat');
    const dot = live.target.querySelector('circle.end-dot.end-live');
    expect(layer?.getAttribute('aria-hidden')).toBe('true');
    expect(wrap?.style.transform).toBe(`translate(${dot?.getAttribute('cx')}px, ${dot?.getAttribute('cy')}px)`);
    expect([beat?.style.width, beat?.style.height]).toEqual(['9.5px', '9.5px']);
    const cssText = readFileSync(resolve(import.meta.dirname, 'LineEnds.tsx'), 'utf8').replace(/\/\*[\s\S]*?\*\//g, '');
    expect(cssText).not.toContain('transform-box: fill-box');
    expect(cssText).toContain('.end-beat-layer');
    expect(cssText).toContain('will-change: transform, opacity;');
    expect(cssText).toContain('pointer-events: none;');

    const { target, svg } = mountAt({ series: [{ id: 'a', label: 'Loss', color: 'ink', points: [{ x: 1, y: 1 }, { x: 2, y: 0.5 }, { x: 3, y: 0.2 }] }], label: 'loss', yLabel: 'Loss', yTickValues: [], legendNote: 'Last' });
    expect(target.querySelector('text.x-label')?.getAttribute('y')).toBe('10');
    let left = 0;
    let top = 0;
    svg.getBoundingClientRect = () => makeRect(left, top, 640, 180);
    sendPtr(svg, 'pointerenter', { clientX: 60, clientY: 90, pointerType: 'mouse' });
    sendPtr(svg, 'pointermove', { clientX: 60, clientY: 90, pointerType: 'mouse' });
    expect(target.querySelector('.legend .note')?.textContent).toBe('1');
    sendPtr(svg, 'pointermove', { clientX: 340, clientY: 90, pointerType: 'mouse' });
    expect(target.querySelector('.legend .note')?.textContent).toBe('2');
    left = 200;
    top = 300;
    sendPtr(svg, 'pointermove', { clientX: 260, clientY: 390, pointerType: 'mouse' });
    expect(target.querySelector('.legend .note')?.textContent).toBe('1');
  });
});
