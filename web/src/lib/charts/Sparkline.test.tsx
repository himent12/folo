// @vitest-environment happy-dom
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import Sparkline, { sparklinePaths } from './Sparkline';
import { createChartEnv } from './testHelpers.testing';

const env = createChartEnv();
afterEach(() => env.teardown());

describe('sparklinePaths', () => {
  it('computes linear line and area SVG paths without d3 imports', () => {
    expect(readFileSync(resolve(process.cwd(), 'src/lib/charts/Sparkline.tsx'), 'utf8')).not.toMatch(/from ['"]d3-/);
    expect(sparklinePaths([0, 5, 10], 80, 24)).toEqual({ d: 'M1,22L39,12L77,2', a: 'M1,22L39,12L77,2L77,24L1,24Z', last: [77, 2] });
  });

  it('respects explicit domain and planned length for live runs', () => {
    expect(sparklinePaths([0.25, 0.75], 80, 24, [0, 1], 5)!.last).toEqual([20, 7]);
  });

  it('handles flat series and non-finite gaps cleanly', () => {
    expect(sparklinePaths([4, 4, 4], 80, 24)!.d).toBe('M1,22L39,22L77,22');
    const gapped = sparklinePaths([0, 10, Number.NaN, 5, 10], 80, 24)!;
    expect(gapped.d).toContain('M1,22L20,2M58,12L77,2');
    expect(gapped.d).not.toContain('NaN');
    expect(gapped.a).not.toContain('NaN');
    expect(sparklinePaths([1], 80, 24)).toBeNull();
    expect(sparklinePaths([Number.NaN, 3, Number.POSITIVE_INFINITY], 80, 24)).toBeNull();
  });
});

describe('Sparkline component', () => {
  it('renders paths and end dot when enough finite points exist, or a dashed fallback line otherwise', () => {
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
