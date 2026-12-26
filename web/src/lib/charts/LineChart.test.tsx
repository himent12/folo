// @vitest-environment happy-dom
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { deep, field, flush as flushSync, signal, tick } from 'fw';
import { describe, expect, it, vi } from 'vitest';
import { gChord } from '$lib/shell/shortcuts';
import { memoPathsOf, pathsOf, seriesSummary, type Series } from './lineAxes';
import { createTestScope, firePointer, makeRect, pressKey as sendKey, pressKeyAsync as sendKeyAsync, tapAt, withBlocker } from '../../../framework/testing';

const placed = vi.hoisted(() => ({ n: 0, vertices: 0 }));
vi.mock('./endLabels', async (load) => {
  const real = await load<typeof import('./endLabels')>();
  return {
    ...real,
    memoPlaceEndLabels: () => {
      const place = real.memoPlaceEndLabels();
      let last: unknown;
      return (...args: Parameters<typeof real.placeEndLabels>) => {
        placed.vertices = args[1].reduce((n, curve) => n + curve.length, 0);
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
const env = createTestScope({ autoAfterEach: true, restoreMocks: true });
const sendPtr = (el: EventTarget, type: string, init: PointerEventInit = {}) => firePointer(el, type, init, true);

function mountAt(props: Record<string, unknown>, w = 640) {
  const live = new Proxy({} as LineChartProps, {
    get: (_, k) => props[k as string], has: (_, k) => k in props, ownKeys: () => Reflect.ownKeys(props),
    getOwnPropertyDescriptor: (_, k) => (k in props ? { configurable: true, enumerable: true, get: () => props[k as string] } : undefined),
  });
  return env.mountChart(() => <LineChart {...live} bind:picked={field(props as unknown as LineChartProps, 'picked')} />, { width: w });
}

const pts = (f: (x: number) => number, n = 30) => Array.from({ length: n }, (_, x) => ({ x, y: f(x) }));
const copy = (series: Series[]) => series.map((s) => ({ ...s, points: s.points.map((p) => ({ ...p })) }));
const yTicks = (t: Element) => [...t.querySelectorAll('.ticks text[text-anchor="end"]')].map((e) => e.textContent);
const lineA = (n = 4, label = 'mAP') => [{ id: 'a', label, color: 'red', points: pts((x) => x / 10, n) }];

describe('LineChart keyboard and touch', () => {
  it('speaks keyboard-scrubbed values, shows focus-visible hints, syncs bound cursor, and pins/releases touch with blockers', async () => {
    const cursor = signal<number | null>(null);
    const s = env.mountChart(() => <LineChart series={lineA(4)} label="synced" xTitle={(x) => `Epoch ${x}`} legendNote="Last" bind:cursor={cursor} />, { width: 400 });
    const live = s.target.querySelector('[aria-live]')!, note = () => s.target.querySelector('.legend .note')!.textContent;
    expect(s.svg.getAttribute('role')).toBe('group');
    s.svg.matches = ((sel: string) => sel === ':focus-visible') as unknown as typeof s.svg.matches;
    s.svg.dispatchEvent(new FocusEvent('focus')); flushSync(); expect(note()).toBe('← → to inspect');
    expect(sendKey(s.svg, 'ArrowLeft', { altKey: true }).defaultPrevented).toBe(false);
    await sendKeyAsync(s.svg, 'End'); expect(live.textContent).toContain('Epoch 3');
    sendPtr(s.svg, 'pointermove', { clientX: 10 }); expect(live.textContent).toBe('');
    await sendKeyAsync(s.svg, 'End'); cursor.set(null); flushSync(); expect(live.textContent).toBe('');
    env.reset();

    const props = deep({ series: lineA(5, 'long'), label: 'touch', xTitle: (x: number) => `Epoch ${x}`, picked: null as string | null });
    const t = mountAt(props, 400);
    tapAt(t.svg, 300);
    sendPtr(t.svg, 'pointerleave', { pointerType: 'touch', clientX: 300, clientY: 50 });
    expect([!!t.target.querySelector('.cursor.pinned'), t.target.querySelector('.pill text')!.textContent]).toEqual([true, expect.stringMatching(/^Epoch \d$/)]);
    const tip = Object.assign(document.createElement('div'), { id: 'folo-tooltip' }); tip.setAttribute('data-show', '');
    for (const el of [Object.assign(document.createElement('dialog'), { open: true }), Object.assign(document.createElement('div'), { className: 'info-pop open' }), tip]) {
      withBlocker(el, () => { expect(sendKey(document, 'Escape', { bubbles: false }).defaultPrevented).toBe(false); });
    }
    gChord.set(true); env.defer(() => gChord.set(false));
    expect(sendKey(document, 'Escape', { bubbles: false }).defaultPrevented).toBe(false);
    gChord.set(false);
    expect([sendKey(document, 'Escape', { bubbles: false }).defaultPrevented, t.target.querySelector('.cursor')]).toEqual([true, null]);
    tapAt(t.svg, 300);
    tapAt(t.svg, Number(t.target.querySelector('.cursor')!.getAttribute('x1')) + 4);
    expect(t.target.querySelector('.cursor')).toBeNull();
    props.series = []; flushSync();
    expect(sendKey(document, 'Escape', { bubbles: false }).defaultPrevented).toBe(false);
  });
});

describe('LineChart pick, ticks, annotations, end labels, marks, and perf', () => {
  it('keeps gap boundaries in line, area, labels and pinned readings without sampling the cursor', () => {
    const missing = { id: 'a', label: 'A', color: 'red', area: true, points: pts((x) => x >= 4000 && x < 6000 ? NaN : 1, 10_000) };
    const other = { id: 'b', label: 'B', color: 'blue', points: pts((x) => x / 10_000, 10_000) };
    const { target, svg } = env.mountChart(() => (
      <LineChart label="rollout" series={[missing, other]} endLabels xDomain={[0, 10_000]} valueFormat={(v) => v.toFixed(4)} />
    ), { width: 720 });
    const paths = [...svg.querySelectorAll('.line')].map((l) => l.getAttribute('d')!);
    for (const d of [paths[0]!, svg.querySelector('.area')!.getAttribute('d')!]) {
      expect(d.match(/M/g)).toHaveLength(2);
      expect(d).not.toMatch(/NaN|Infinity/);
    }
    expect(placed.vertices).toBe(paths.join('').match(/[ML]/g)!.length);
    const values = () => [...target.querySelectorAll('.legend .val')].map((el) => el.textContent);
    const axis = svg.querySelector('.axis')!;
    const mid = (Number(axis.getAttribute('x1')) + Number(axis.getAttribute('x2'))) / 2;
    tapAt(svg, mid);
    expect(svg.querySelector('.cursor.pinned')).not.toBeNull();
    expect(svg.querySelectorAll('.dot')).toHaveLength(1);
    expect(values()).toEqual(['—', '0.5000']);
    sendKey(svg, 'ArrowRight');
    expect(values()).toEqual(['—', '0.5001']);
  });

  it('keeps hover, touch pin, and dashes when every series is missing at the cursor', async () => {
    const single = [{ id: 'psnr', label: 'PSNR', color: 'red', points: [{ x: 1, y: 28 }, { x: 4, y: NaN }, { x: 8, y: 24 }, { x: 16, y: 20 }] }];
    const s1 = env.mountChart(() => (
      <LineChart label="psnr" series={single} xTitle={(x) => `${x}-step`} valueFormat={(v) => `${v.toFixed(1)} dB`} />
    ), { width: 640 });
    await Promise.resolve();
    const axis1 = s1.svg.querySelector('.axis')!;
    const [x1, x2] = [Number(axis1.getAttribute('x1')), Number(axis1.getAttribute('x2'))];
    const gapPx = x1 + ((4 - 1) / (16 - 1)) * (x2 - x1);
    const val1 = () => s1.target.querySelector('.legend .val')!.textContent;
    expect(val1()).toBe('20.0 dB');

    sendPtr(s1.svg, 'pointermove', { clientX: gapPx, clientY: 50 });
    expect([
      s1.target.querySelector('.legend .at')?.textContent,
      val1(),
      s1.svg.querySelectorAll('.dot').length,
      Number.isFinite(Number(s1.svg.querySelector('.cursor')?.getAttribute('x1'))),
      s1.svg.innerHTML.includes('NaN') || s1.svg.innerHTML.includes('Infinity'),
    ]).toEqual(['4-step', '—', 0, true, false]);
    sendPtr(s1.svg, 'pointerleave');
    expect([val1(), s1.svg.querySelector('.cursor')]).toEqual(['20.0 dB', null]);

    tapAt(s1.svg, gapPx);
    expect([
      s1.svg.querySelector('.cursor.pinned') !== null,
      s1.target.querySelector('.legend .at')?.textContent,
      val1(),
      s1.svg.querySelectorAll('.dot').length,
      s1.svg.innerHTML.includes('NaN') || s1.svg.innerHTML.includes('Infinity'),
    ]).toEqual([true, '4-step', '—', 0, false]);
    tapAt(s1.svg, Number(s1.svg.querySelector('.cursor')!.getAttribute('x1')));
    expect([s1.svg.querySelector('.cursor'), val1()]).toEqual([null, '20.0 dB']);
    await sendKeyAsync(s1.svg, 'Home');
    await sendKeyAsync(s1.svg, 'ArrowRight');
    expect([s1.target.querySelector('.legend .at')?.textContent, val1()]).toEqual(['8-step', '24.0 dB']);
    env.reset();

    const both = [
      { id: 'h1', label: '1-step', color: 'red', points: pts((x) => x >= 40 && x < 60 ? NaN : 25 + x / 100, 100) },
      { id: 'h4', label: '4-step', color: 'blue', points: pts((x) => x >= 40 && x < 60 ? NaN : 20 + x / 100, 100) },
    ];
    const s2 = env.mountChart(() => (
      <LineChart label="rollout" series={both} xDomain={[0, 150]} valueFormat={(v) => v.toFixed(2)} />
    ), { width: 640 });
    const axis2 = s2.svg.querySelector('.axis')!;
    const [a1, a2] = [Number(axis2.getAttribute('x1')), Number(axis2.getAttribute('x2'))];
    const allGapPx = a1 + (50 / 150) * (a2 - a1);
    const futurePx = a1 + (130 / 150) * (a2 - a1);
    const vals2 = () => [...s2.target.querySelectorAll('.legend .val')].map((el) => el.textContent);
    expect(vals2()).toEqual(['25.99', '20.99']);

    sendPtr(s2.svg, 'pointermove', { clientX: allGapPx, clientY: 50 });
    expect([
      s2.target.querySelector('.legend .at')?.textContent,
      vals2(),
      s2.svg.querySelectorAll('.dot').length,
      s2.svg.innerHTML.includes('NaN') || s2.svg.innerHTML.includes('Infinity'),
    ]).toEqual(['50', ['—', '—'], 0, false]);

    tapAt(s2.svg, allGapPx);
    expect([s2.svg.querySelector('.cursor.pinned') !== null, vals2(), s2.svg.querySelectorAll('.dot').length]).toEqual([true, ['—', '—'], 0]);
    sendKey(document, 'Escape', { bubbles: false });
    expect([s2.svg.querySelector('.cursor'), vals2()]).toEqual([null, ['25.99', '20.99']]);

    // Outside every series' x-span (e.g. untrained future) still refuses to pin and shows latest values.
    tapAt(s2.svg, futurePx);
    expect([s2.svg.querySelector('.cursor'), vals2()]).toEqual([null, ['25.99', '20.99']]);
    env.reset();

    // When one series has an explicit gap closer to the cursor than another series' finite reading,
    // keep the cursor at the gap x so the title and dashed reading match the hovered position.
    const staggered = [
      { id: 'a', label: 'A', color: 'red', points: [{ x: 1, y: 28 }, { x: 2, y: NaN }, { x: 3, y: 24 }] },
      { id: 'b', label: 'B', color: 'blue', points: [{ x: 1, y: 25 }, { x: 3, y: 21 }] },
    ];
    const s3 = env.mountChart(() => (
      <LineChart label="staggered" series={staggered} xTitle={(x) => `Epoch ${x}`} valueFormat={(v) => v.toFixed(0)} />
    ), { width: 640 });
    const axis3 = s3.svg.querySelector('.axis')!;
    const mid3 = (Number(axis3.getAttribute('x1')) + Number(axis3.getAttribute('x2'))) / 2;
    tapAt(s3.svg, mid3);
    expect([
      s3.svg.querySelector('.cursor.pinned') !== null,
      s3.target.querySelector('.legend .at')?.textContent,
      [...s3.target.querySelectorAll('.legend .val')].map((el) => el.textContent),
      s3.svg.querySelectorAll('.dot').length,
    ]).toEqual([true, 'Epoch 2', ['—', '25'], 1]);
  });

  it('never connects extrema separated within one bucket, even with alternating gaps', () => {
    const points = pts((x) => x % 2 === 0 ? 0 : x, 10_000);
    points[5]!.y = 20_000;
    points[9999]!.y = 9900; // final reading, neither minimum nor maximum in its bucket
    const series = [{ id: 'a', label: 'A', color: 'red', points }];
    const scale = (v: number) => v;
    const { d } = pathsOf(series, 'linear', 48, { top: 0, left: 0, right: 0, bottom: 0 }, 200, scale, scale, true)[0]!;
    expect(d).not.toMatch(/L|NaN|Infinity/);
    expect(d).toContain('M1,1');
    expect(d).toContain('M5,20000');
    expect(d).toContain('M9999,9900');
    expect(d.match(/M/g)!.length).toBeLessThanOrEqual(2 * 32 + 1);
  });

  it.each([0, NaN])('keeps a loss label beside its anchor across a sampled log gap (%s)', (gap) => {
    const total = { id: 'total', label: 'total', color: 'red', points: pts(() => 1, 8_600) };
    const raw = { id: 'raw', label: 'raw', color: 'grey', ghost: true, points: pts((x) => x >= 8_000 && x < 9_800 ? gap : 1.2, 10_000) };
    const series = signal<Series[]>([raw, total]);
    const { target } = env.mountChart(() => (
      <LineChart label="loss" series={series.get()} endLabels endDots yLog yDomain={[0.1, 10]} xDomain={[0, 12_000]} />
    ), { width: 720 });
    const offset = () => Number(target.querySelector('.end-label')!.getAttribute('y')) - Number(target.querySelector('.end-dot')!.getAttribute('cy'));
    expect(target.querySelector('.line.ghost')!.getAttribute('d')!.match(/M/g)).toHaveLength(2);
    expect(offset()).toBe(0);

    // Identical projected vertices, but only the continuous stroke should displace the label.
    const sparse = [0, 7_999, 9_800, 9_999].map((i) => raw.points[i]!);
    series.set([{ ...raw, points: sparse }, total]); flushSync();
    expect(offset()).not.toBe(0);
    series.set([{ ...raw, points: [...sparse.slice(0, 2), raw.points[8_000]!, ...sparse.slice(2)] }, total]); flushSync();
    expect(offset()).toBe(0);
  });

  it('checks loss labels against the drawn vertices while inspecting every step across live appends', () => {
    const points = pts((x) => 1 + x / 10_000, 10_000);
    const loss = (rev: number) => [{ id: 'loss', label: 'loss', color: 'red', points, rev }];
    const series = signal(loss(1));
    const { target, svg } = env.mountChart(() => (
      <LineChart label="loss" series={series.get()} endLabels xDomain={[0, 12_000]} yDomain={[0, 3]} valueFormat={(y) => y.toFixed(4)} />
    ), { width: 720 });
    const vertices = () => target.querySelector('.line')!.getAttribute('d')!.match(/[ML]/g)!.length;
    expect(vertices()).toBeLessThan(1_000);
    expect(placed.vertices).toBe(vertices());
    sendKey(svg, 'Home');
    sendKey(svg, 'ArrowRight');
    expect(target.querySelector('.legend .val')!.textContent).toBe('1.0001');
    const end = () => target.querySelector('.end-label')!.getAttribute('y');
    const before = end();
    points.push({ x: 10_000, y: 2.5 });
    series.set(loss(2)); flushSync();
    expect(placed.vertices).toBe(vertices());
    expect(end()).not.toBe(before);
    expect(target.querySelector('.legend .val')!.textContent).toBe('1.0001');
    sendKey(svg, 'End');
    expect(target.querySelector('.legend .val')!.textContent).toBe('2.5000');
  });

  it('picks pickable lines, formats linear/log ticks & colliding annotations, and renders end labels, markers, and compositor beats', () => {
    const flat = (id: string, y: number) => ({ id, label: id, color: 'grey', context: true, points: [0, 5, 10].map((x) => ({ x, y })) });
    const picks: string[] = [];
    const pickProps = deep({ series: [flat('c0', 0.2), flat('c1', 0.8)], label: 'pr', height: 200, yDomain: [0, 1] as [number, number], legend: false, pick: (s: { id: string }) => s.id.startsWith('c'), picked: null as string | null, onpick: (id: string) => picks.push(id) });
    const { svg } = mountAt(pickProps, 400);
    sendPtr(svg, 'pointermove', { clientX: 200, clientY: 47 });
    sendPtr(svg, 'pointerup', { clientX: 200, clientY: 47, button: 0 });
    expect([pickProps.picked, picks]).toEqual(['c1', ['c1']]);
    env.reset();

    expect(yTicks(mountAt({ series: [{ id: 'a', label: 'a', color: 'red', points: pts((x) => x / 30) }], label: 't', yDomain: [0, 1] }).target)).toEqual(['0.00', '0.25', '0.50', '0.75', '1.00']);
    const lb = mountAt({ series: [{ id: 'a', label: 'a', color: 'red', points: pts((x) => 0.3 + x / 3) }], label: 't', yLog: true, yDomain: [0.01, 10] });
    expect([yTicks(lb.target), lb.target.querySelectorAll('.grid line.minor').length]).toEqual([['0.01', '0.1', '1', '10'], 6]);
    const ann = mountAt({ series: [{ id: 'a', label: 'a', color: 'red', points: pts((x) => x), end: 'failed' }], label: 't', xDomain: [0, 29], xMark: { x: 26, label: 'mosaic off' }, xEvent: { x: 29, label: 'failed during epoch 30' } });
    const ys = [...ann.target.querySelectorAll('text.mark-label')].map((l) => Number(l.getAttribute('y')));
    expect(ys[1]!).toBeGreaterThan(ys[0]!);
    env.reset();

    const endSeries = [
      { id: 'a', label: 'fasteners-s', color: 'red', end: 'live' as const, points: pts((x) => x / 30).slice(0, 12) },
      { id: 'b', label: 'a-very-long-run-name-indeed', color: 'green', end: 'failed' as const, points: pts((x) => x / 50).slice(0, 8) },
    ];
    expect([...mountAt({ series: endSeries, label: 'cmp', endLabels: true, endDots: true, xDomain: [0, 29] }, 900).target.querySelectorAll('.end-label')].map((t) => t.textContent).sort()).toEqual(['a-very-long-run-n… · failed', 'fasteners-s · live']);
    expect(mountAt({ series: endSeries, label: 'cmp', endLabels: true, endDots: true, xDomain: [0, 29] }, 340).target.querySelector('.end-label')).toBeNull();

    const marker = { x: 20, y: 0.66, label: 'best', quiet: true };
    const mp = deep({ series: [{ id: 'd', label: 'd', color: 'ink', end: 'live' as const, points: pts((x) => x / 30) }], label: 'best', endDots: true, markers: [{ ...marker, pulse: 3, focus: 1 }] });
    const best = mountAt(mp);
    expect([!!best.target.querySelector('.marker .ring'), best.target.querySelector('.marker .pulse'), best.target.querySelector('svg .end-beat')]).toEqual([true, null, null]);
    mp.markers = [{ ...marker, pulse: 4, focus: 2 }]; flushSync();
    expect([!!best.target.querySelector('.marker .pulse'), !!best.target.querySelector('.marker .focus'), best.target.querySelector('.plot > .end-beat-layer')?.getAttribute('aria-hidden')]).toEqual([true, true, 'true']);
    const cssText = readFileSync(resolve(import.meta.dirname, 'LineChart.tsx'), 'utf8').replace(/\/\*[\s\S]*?\*\//g, '');
    expect([cssText.includes('transform-box: fill-box'), cssText.includes('.end-beat-layer'), cssText.includes('will-change: transform, opacity;')]).toEqual([false, true, true]);
  });

  it('avoids rAF on unchanged polls, places end labels once per domain change, keeps lines static on hover, caches rect, and memoises paths', async () => {
    vi.useFakeTimers({ toFake: ['requestAnimationFrame', 'cancelAnimationFrame', 'performance'] });
    env.defer(() => vi.useRealTimers());
    const raf = vi.spyOn(window, 'requestAnimationFrame');
    const s2 = [{ id: 'a', label: 'box', color: 'red', points: pts((x) => 2 - x / 40, 40) }, { id: 'b', label: 'cls', color: 'blue', points: pts((x) => 1.5 - x / 60, 40) }];
    const p1 = deep({ series: s2, yDomain: [0, 2] as [number, number] });
    const elView = env.mountChart(() => <LineChart series={p1.series} label="perf" endDots endLabels yDomain={p1.yDomain} />, { width: 900 });
    raf.mockClear();
    const before = placed.n;
    for (let i = 0; i < 4; i++) { p1.series = copy(s2); flushSync(); vi.advanceTimersByTime(250); }
    expect([raf.mock.calls.length, placed.n - before]).toEqual([0, 0]);
    p1.yDomain = [0, 4]; flushSync();
    for (let t = 0; t < 400; t += 16) { vi.advanceTimersByTime(16); flushSync(); }
    expect([raf.mock.calls.length > 5, placed.n - before]).toEqual([true, 1]);
    env.reset();

    const h = env.mountChart(() => <LineChart series={[{ id: 'a', label: 'box', color: 'red', area: true, end: 'live', points: pts((x) => 2 - x / 40, 40) }]} label="perf" endDots />, { width: 640 });
    const data = h.target.querySelector('g[clip-path]')!, seen: MutationRecord[] = [], watch = new MutationObserver((m) => seen.push(...m));
    env.defer(() => watch.disconnect());
    watch.observe(data, { subtree: true, childList: true, attributes: true, characterData: true });
    await Promise.resolve();
    const rectSpy = vi.spyOn(h.svg, 'getBoundingClientRect');
    sendPtr(h.svg, 'pointerenter');
    sendPtr(h.svg, 'pointermove', { clientX: 60, clientY: 50 });
    rectSpy.mockClear();
    for (let px = 80; px < 300; px += 40) sendPtr(h.svg, 'pointermove', { clientX: px, clientY: 50 });
    expect([!!h.target.querySelector('.cursor'), [...seen, ...watch.takeRecords()], rectSpy.mock.calls.length]).toEqual([true, [], 1]);
    window.dispatchEvent(new Event('scroll'));
    sendPtr(h.svg, 'pointermove', { clientX: 120, clientY: 50 });
    expect(rectSpy).toHaveBeenCalledTimes(2);

    const scale = (k: number) => (v: number) => v * k, x = scale(10), y = scale(-50), margin = { top: 8, right: 12, bottom: 22, left: 40 };
    const run = (id: string, n: number) => ({ id, label: id, color: 'red', points: pts((i) => Math.sin(i / 50) + i / 1e4, n) });
    const memo = memoPathsOf(), runs: Series[] = [run('a', 500), { ...run('d', 200), lower: pts((i) => i / 1e3, 200) }];
    expect(memo(runs, 'linear', 900, margin, 200, x, y, false)).toEqual(pathsOf(runs, 'linear', 900, margin, 200, x, y, false));
    memo.stats.built = 0;
    expect(memo(copy(runs), 'linear', 900, margin, 200, x, y, false)).toEqual(pathsOf(runs, 'linear', 900, margin, 200, x, y, false));
    expect(memo.stats.built).toBe(0);
    const grown = [runs[0]!, { ...runs[1]!, points: [...runs[1]!.points, { x: 200, y: 0.4 }], lower: [...runs[1]!.lower!, { x: 200, y: 0.3 }] }];
    expect(memo(grown, 'linear', 900, margin, 200, x, y, false)).toEqual(pathsOf(grown, 'linear', 900, margin, 200, x, y, false));
    expect(memo.stats.built).toBe(1);
    const mutable = [{ x: 0, y: 1 }, { x: 1, y: 9 }, { x: 2, y: 2 }];
    expect(seriesSummary([{ id: 'm', label: 'm', color: 'red', points: mutable }])[0]).toMatchObject({ lo: 1, hi: 9, last: 2 });
    mutable[1] = { x: 1, y: 3 }; mutable.push({ x: 3, y: 4 });
    expect(seriesSummary([{ id: 'm', label: 'm', color: 'red', points: mutable }])[0]).toMatchObject({ lo: 1, hi: 4, last: 4 });
  });
});
