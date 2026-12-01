// @vitest-environment happy-dom
// Live-metrics performance invariants: zero rAF on unchanged domain, per-series path memoisation, and zero line DOM mutations on cursor move.
import { deep, flush } from 'fw';
import { afterEach, describe, expect, it, vi } from 'vitest';
import LineChart from './LineChart';
import { memoPathsOf, pathsOf } from './linePaths';
import { seriesSummary, type Series } from './lineSeries';
import { createChartEnv, sendPtr } from './testHelpers.testing';

const env = createChartEnv();
afterEach(() => env.teardown());

const pts = (n: number, f: (x: number) => number) => Array.from({ length: n }, (_, x) => ({ x, y: f(x) }));
const copy = (series: Series[]) => series.map((s) => ({ ...s, points: s.points.map((p) => ({ ...p })) }));
const mountAt = (props: { series: Series[]; yDomain?: [number, number] }, w = 640) =>
  env.mount(() => <LineChart series={props.series} yDomain={props.yDomain} label="perf" endDots />, { width: w });

describe('LineChart on a live page', () => {
  it('schedules no animation frame when a poll brings an unchanged domain, and stops its loop once an ease ends', () => {
    vi.useFakeTimers({ toFake: ['requestAnimationFrame', 'cancelAnimationFrame', 'performance'] });
    env.defer(() => vi.useRealTimers());
    const raf = vi.spyOn(window, 'requestAnimationFrame');
    const series = [
      { id: 'a', label: 'box', color: 'red', points: pts(40, (x) => 2 - x / 40) },
      { id: 'b', label: 'cls', color: 'blue', points: pts(40, (x) => 1.5 - x / 60) },
    ];
    const props = deep({ series });
    mountAt(props);
    raf.mockClear();
    for (let i = 0; i < 10; i++) {
      props.series = copy(series);
      flush();
      vi.advanceTimersByTime(250);
    }
    expect(raf.mock.calls.length).toBe(0);

    props.series = [...copy(series), { id: 'c', label: 'dfl', color: 'green', points: pts(40, (x) => 4 - x / 20) }];
    flush();
    vi.advanceTimersByTime(400);
    const eased = raf.mock.calls.length;
    expect(eased).toBeGreaterThan(5);
    vi.advanceTimersByTime(1000);
    expect(raf.mock.calls.length).toBe(eased);
  });

  it('leaves every line, area and end mark untouched while the cursor moves', () => {
    const series = [
      { id: 'a', label: 'box', color: 'red', area: true, points: pts(40, (x) => 2 - x / 40) },
      { id: 'b', label: 'cls', color: 'blue', pattern: 'dot' as const, end: 'live' as const, points: pts(30, (x) => 1.5 - x / 60) },
    ];
    const { target, svg } = mountAt({ series });
    const data = target.querySelector('g[clip-path]')!;
    const lines = [...data.querySelectorAll('path')];
    const ends = [...svg.querySelectorAll('.end-dot')];
    const beats = [...target.querySelectorAll('.end-beat-wrap')];
    expect(lines.length).toBeGreaterThan(2);
    expect(ends.length).toBe(2);
    expect(beats.length).toBe(1);
    const seen: MutationRecord[] = [];
    const watch = new MutationObserver((m) => seen.push(...m));
    env.defer(() => watch.disconnect());
    watch.observe(data, { subtree: true, childList: true, attributes: true, characterData: true });
    for (const e of [...ends, ...beats]) watch.observe(e, { attributes: true });
    for (let px = 60; px < 600; px += 20) sendPtr(svg, 'pointermove', { clientX: px, clientY: 50 });
    expect(target.querySelector('.cursor')).not.toBeNull();
    seen.push(...watch.takeRecords());
    expect(seen).toEqual([]);
    expect([...data.querySelectorAll('path')]).toEqual(lines);
    expect([...svg.querySelectorAll('.end-dot')]).toEqual(ends);
    expect([...target.querySelectorAll('.end-beat-wrap')]).toEqual(beats);
  });

  it('caches the SVG DOMRect across pointermove bursts and invalidates on leave or scroll', async () => {
    const { svg } = mountAt({ series: [{ id: 'a', label: 'box', color: 'red', points: pts(20, (x) => 2 - x / 20) }] });
    await Promise.resolve();
    const rectSpy = vi.spyOn(svg, 'getBoundingClientRect');
    sendPtr(svg, 'pointerenter');
    sendPtr(svg, 'pointermove', { clientX: 60, clientY: 50 });
    rectSpy.mockClear();
    for (let px = 80; px < 300; px += 20) sendPtr(svg, 'pointermove', { clientX: px, clientY: 50 });
    expect(rectSpy).toHaveBeenCalledTimes(1);
    window.dispatchEvent(new Event('scroll'));
    sendPtr(svg, 'pointermove', { clientX: 120, clientY: 50 });
    expect(rectSpy).toHaveBeenCalledTimes(2);
    sendPtr(svg, 'pointerleave');
    sendPtr(svg, 'pointermove', { clientX: 140, clientY: 50 });
    expect(rectSpy).toHaveBeenCalledTimes(3);
  });
});

describe('memoPathsOf', () => {
  const scale = (k: number) => (v: number) => v * k;
  const x = scale(10);
  const y = scale(-50);
  const margin = { top: 8, right: 12, bottom: 22, left: 40 };
  const run = (id: string, n: number) => ({ id, label: id, color: 'red', points: pts(n, (i) => Math.sin(i / 50) + i / 1e4) });

  it('draws what pathsOf draws, and rebuilds only the line whose points changed', () => {
    const memo = memoPathsOf();
    const runs: Series[] = [run('a', 5000), run('b', 5000), run('c', 5000), { ...run('d', 600), lower: pts(600, (i) => i / 1e3) }];
    expect(memo(runs, 'linear', 900, margin, 200, x, y, false)).toEqual(pathsOf(runs, 'linear', 900, margin, 200, x, y, false));
    memo.stats.built = 0;
    expect(memo(copy(runs), 'linear', 900, margin, 200, x, y, false)).toEqual(pathsOf(runs, 'linear', 900, margin, 200, x, y, false));
    expect(memo.stats.built).toBe(0);
    const grown = [...runs.slice(0, 3), { ...runs[3]!, points: [...runs[3]!.points, { x: 600, y: 0.4 }], lower: [...runs[3]!.lower!, { x: 600, y: 0.3 }] }];
    expect(memo(grown, 'linear', 900, margin, 200, x, y, false)).toEqual(pathsOf(grown, 'linear', 900, margin, 200, x, y, false));
    expect(memo.stats.built).toBe(1);
    expect(memo(grown, 'linear', 900, margin, 200, scale(11), y, false)).toEqual(pathsOf(grown, 'linear', 900, margin, 200, scale(11), y, false));
    expect(memo.stats.built).toBe(5);
  });

  it('detects in-place point appends (including when followed by a fresh slice) and interior updates', () => {
    const memo = memoPathsOf();
    const sharedPts = [{ x: 0, y: 1.5 }, { x: 1, y: 1.2 }];
    const rev = 1;
    const make = (): Series[] => [{ id: 'loss', label: 'loss', color: 'red', points: sharedPts, bounds: { lo: 1.2, hi: 1.5 }, rev }];
    expect(memo(make(), 'linear', 900, margin, 200, x, y, false)).toEqual(pathsOf(make(), 'linear', 900, margin, 200, x, y, false));
    expect(seriesSummary(make())[0]).toMatchObject({ last: 1.2, lo: 1.2, hi: 1.5 });

    sharedPts.push({ x: 2, y: 0.4 });
    memo.stats.built = 0;
    const sliced: Series[] = [{ id: 'loss', label: 'loss', color: 'red', points: sharedPts.slice(), rev }];
    expect(memo(sliced, 'linear', 900, margin, 200, x, y, false)).toEqual(pathsOf(sliced, 'linear', 900, margin, 200, x, y, false));
    expect(memo.stats.built).toBe(1);

    const mutable = [{ x: 0, y: 1 }, { x: 1, y: 9 }, { x: 2, y: 2 }];
    const s1: Series[] = [{ id: 'm', label: 'm', color: 'red', points: mutable }];
    expect(seriesSummary(s1)[0]).toMatchObject({ lo: 1, hi: 9, last: 2 });
    mutable[1] = { x: 1, y: 3 };
    mutable.push({ x: 3, y: 4 });
    expect(seriesSummary(s1)[0]).toMatchObject({ lo: 1, hi: 4, last: 4 });
  });
});
