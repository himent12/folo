// @vitest-environment happy-dom
import { deep, flush as flushSync } from 'fw';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { createChartEnv } from './testHelpers.testing';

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
const env = createChartEnv();
afterEach(() => env.teardown());

describe('LineChart end labels', () => {
  it('places them once per change of domain, not on every frame of its ease, each label riding with its line', () => {
    vi.useFakeTimers({ toFake: ['requestAnimationFrame', 'cancelAnimationFrame', 'performance'] });
    env.defer(() => vi.useRealTimers());
    const pts = (f: (x: number) => number) => Array.from({ length: 30 }, (_, x) => ({ x, y: f(x) }));
    const series = [
      { id: 'a', label: 'fasteners-s', color: 'red', points: pts((x) => 0.1 + x / 60) },
      { id: 'b', label: 'shapes-hard-s', color: 'blue', points: pts((x) => 0.05 + x / 120) },
    ];
    const props = deep({ series, label: 'cmp', endLabels: true, yDomain: [0, 1] as [number, number] });
    const { target } = env.mount(() => <LineChart series={props.series} label={props.label} endLabels={props.endLabels} yDomain={props.yDomain} />, { width: 900 });
    const yOf = (t: string) => Number([...target.querySelectorAll<SVGElement>('.end-label')].find((e) => e.textContent === t)!.getAttribute('y'));
    const before = placed.n;
    const startY = yOf('fasteners-s');

    props.yDomain = [0, 2];
    flushSync();
    const seen = new Set<number>();
    for (let t = 0; t < 400; t += 16) {
      vi.advanceTimersByTime(16);
      flushSync();
      seen.add(yOf('fasteners-s'));
    }
    expect(seen.size).toBeGreaterThan(2);
    expect(yOf('fasteners-s')).toBeGreaterThan(startY);
    expect(placed.n - before).toBe(1);

    props.series = series.map((s) => ({ ...s, points: s.points.map((p) => ({ ...p })) }));
    flushSync();
    expect(placed.n - before).toBe(1);
  });
});
