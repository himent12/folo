// @vitest-environment happy-dom
import { readFileSync } from 'node:fs';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { customTheme } from '../design/themes';
import { themeIds, themes } from '../design/tokens';
import { BestPulse, CompleteFocus } from './bestPulse';
import { rampShare, sharePct } from './confusionInk';
import { rampFlip } from './rampInk';
import { overviewGeometry, overviewHit, overviewWindow, pageFit, pageRange } from './ConfusionMatrix';
import { capTicks, FIT_BELOW, fitFloorNote, holdDomain, logDomain, logMinors, logTicks, MAX_TICKS, niceDomain, prDomain, PR_ZOOM, stepDecimals, unitDomain, unitFitDomain, unitTop, unitZoomed, withLabelRow } from './domain';
import { downsample, nearest, smooth, ticks } from './downsample';
import { CLEAR, columnCapacity, GUTTER_SLOT, KEY_W, LABEL_GAP, LABEL_H, labelWidth, leaderOf, MAX_REACH, memoPlaceEndLabels, MORE_ID, needsLeader, placeEndLabels, resetTextMeasurerCache, textMeasurer, type EndPoint, type Placed, type PlaceOptions } from './endLabels';
import { runHorizon } from './horizon';
import { BEST_R, endMarkInk, LIVE_INK, MERGE_PX, mergedEnds, paintOrder, seriesText } from './lineAxes';
import { legendColumns } from './LineChart';
import { chartHint, claimOnce, KEY_HINT, SCRUB_SLOP, TAP_HINT, TAP_HIT, TouchGesture } from './pin';
import { axisReason, defaultAxis, lengthRatio, runEnd, runLength, runX } from './runAxis';
import { createChartEnv } from './testHelpers.testing';

const env = createChartEnv();
afterEach(() => { env.teardown(); resetTextMeasurerCache(); delete document.documentElement.dataset.theme; delete document.documentElement.dataset.themeId; document.documentElement.style.cssText = ''; });

describe('domain', () => {
  it('fits unitDomain, niceDomain, logTicks/Domain, holdDomain, prDomain, and unitFitDomain invariants', () => {
    expect([unitDomain(0.494, 290), unitDomain(0.803, 122), unitDomain(1, 290), unitTop(0.99)]).toEqual([
      { domain: [0, 0.52], ticks: [0, 0.25, 0.5], decimals: 2 },
      { domain: [0, 0.86], ticks: [0, 0.4, 0.8], decimals: 1 },
      { domain: [0, 1], ticks: [0, 0.25, 0.5, 0.75, 1], decimals: 2 },
      1,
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
    expect([niceDomain(0.42, 3.1), niceDomain(0, 0.0098), niceDomain(Infinity, -Infinity).domain]).toEqual([
      { domain: [0, 4], ticks: [0, 1, 2, 3, 4], decimals: 0 }, { domain: [0, 0.01], ticks: [0, 0.0025, 0.005, 0.0075, 0.01], decimals: 4 }, [0, 1],
    ]);
    expect([capTicks(0, 1), capTicks(0, 0.7), capTicks(3, 3), capTicks(0, Infinity)]).toEqual([[0, 0.25, 0.5, 0.75, 1], [0, 0.2, 0.4, 0.6], [3], []]);
    const tiny = niceDomain(0, 9e-7);
    expect([tiny.domain[1] > tiny.domain[0], new Set(tiny.ticks).size === tiny.ticks.length, tiny.ticks.at(-1)! >= 9e-7]).toEqual([true, true, true]);
    expect([5, 0.2, 0.25, 0.0025, 2e-7].map(stepDecimals)).toEqual([0, 1, 2, 4, 7]);
    expect([logTicks(0.2, 10), logTicks(0.1, 100), logTicks(0, 1), logMinors(0.01, 10), logMinors(0.2, 10), logDomain(0.43, 3.2), logDomain(0, 3)]).toEqual([
      [0.2, 0.5, 1, 2, 5, 10], [0.1, 1, 10, 100], [], [0.02, 0.05, 0.2, 0.5, 2, 5], [], [0.2, 5], [0.1, 1],
    ]);
    const d = (a: number, b: number) => ({ domain: [a, b] as [number, number] });
    const h = holdDomain(holdDomain(null, 'ep3', d(0, 4)), 'ep3', d(0, 3.5));
    expect([h.value.domain, holdDomain(h, 'ep4', d(0, 3.5)).value.domain, holdDomain(holdDomain(null, 'ep3', d(0, 300)), 'ep3', d(0, 400)).value.domain]).toEqual([[0, 4], [0, 3.5], [0, 400]]);
    expect((1 - 0.606 / unitDomain(withLabelRow(0.606, 360), 360).domain[1]) * 360).toBeGreaterThanOrEqual(24);
    expect([withLabelRow(0, 360), withLabelRow(0.5, 40)]).toEqual([0, 0.5]);
    const curve = (pts: [number, number][]) => pts.map(([x, y]) => ({ x, y }));
    const good = [curve([[0, 1], [0.5, 0.998], [0.9, 0.99], [0.97, 0.93], [0.99, 0.6]]), curve([[0, 1], [0.94, 0.95], [0.98, 0.4]])];
    expect([prDomain(good), prDomain([...good, curve([[0, 1], [0.6, 0.88], [0.9, 0.5]])]), prDomain([[]])]).toEqual([{ domain: [PR_ZOOM.floor, 1], ticks: [0.8, 0.85, 0.9, 0.95, 1], decimals: 2 }, null, null]);

    const climb = (n: number, end: number) => Array.from({ length: n }, (_, i) => end * (1 - Math.exp(-(i + 1) / (n * 0.12))));
    const runs = [climb(37, 0.597), climb(150, 0.604), climb(61, 0.595), climb(23, 0.494)], values = runs.flat(), ends = runs.map((r) => r.at(-1)!);
    const f = unitFitDomain(values, ends, 0.606, 360, true);
    expect([f.domain[0] > 0.3, ends.every((e) => e > f.domain[0]), values.filter((v) => v < f.domain[0]).length / values.length <= FIT_BELOW + 0.02, fitFloorNote(f)]).toEqual([true, true, true, `y from ${f.domain[0].toFixed(2)}`]);
    expect(unitFitDomain([...Array(30).fill(0.2), ...Array(70).fill(0.425), 0.61], [0.5, 0.604], 0.61, 360, true)).toMatchObject({ domain: [0.4, 0.625], ticks: [0.4, 0.45, 0.5, 0.55, 0.6] });
    expect([unitFitDomain(values, [...ends, 0.08], 0.606, 360), unitFitDomain([], [], 0.606, 360), fitFloorNote(unitDomain(0.606, 360))]).toEqual([unitDomain(0.606, 360), unitDomain(0.606, 360), null]);
    for (const [lo, max] of [[0.31, 0.42], [0.47, 0.64], [0.68, 0.85], [0.81, 0.98]] as const) {
      const vs = [...Array(30).fill(lo * 0.5), ...Array(70).fill(lo), max], wide = unitFitDomain(vs, [max], max, 360);
      expect([wide.ticks.length >= 3 && wide.ticks.length <= 5, wide.domain[0] <= lo, wide.domain[1] > max]).toEqual([true, true, true]);
      const sub = unitFitDomain(vs, [max], max, 122);
      expect([sub.domain, sub.decimals, sub.ticks.every((t) => wide.ticks.includes(t))]).toEqual([wide.domain, wide.decimals, true]);
    }
  });
});

describe('placeEndLabels & textMeasurer', () => {
  const bounds = { x0: 0, y0: 0, x1: 600, y1: 300 };
  const line = (pts: [number, number][]) => pts.map(([x, y]) => ({ x, y }));
  const flat = (y: number, x1 = 500) => line([[0, y], [x1, y]]);
  const place = (ends: readonly EndPoint[], curves: readonly (readonly { x: number; y: number }[])[] = [], gutter?: number, opts?: PlaceOptions, b = bounds) => placeEndLabels(ends, curves, b, 2, gutter, opts);
  const clearance = (a: Placed, b: Placed) => Math.max(Math.max(b.x - (a.x + a.w), a.x - (b.x + b.w)), Math.abs(a.y - b.y) - LABEL_H);
  const crosses = (l: { x1: number; y1: number; x2: number; y2: number }, c: { x: number; y: number }[]) => {
    const o = (p1: { x: number; y: number }, q: { x: number; y: number }, r: { x: number; y: number }) => Math.sign((q.x - p1.x) * (r.y - p1.y) - (q.y - p1.y) * (r.x - p1.x));
    const [L1, L2] = [{ x: l.x1, y: l.y1 }, { x: l.x2, y: l.y2 }];
    return c.some((_, i) => i > 0 && o(c[i - 1]!, c[i]!, L1) !== o(c[i - 1]!, c[i]!, L2) && o(L1, L2, c[i - 1]!) !== o(L1, L2, c[i]!));
  };

  it('places clear/moved/gutter/+N more/detached labels, avoids crossing leaders, and memoises', () => {
    const [p] = place([{ id: 'a', label: 'run-a', x: 300, y: 100 }], [line([[0, 200], [300, 100]])]);
    expect([p, needsLeader(p!)]).toEqual([{ id: 'a', label: 'run-a', x: 306, y: 100, ax: 300, ay: 100, w: labelWidth('run-a') }, false]);
    const [moved] = place([{ id: 'a', label: 'shapes-hard-m · failed', x: 300, y: 100 }], [line([[0, 200], [300, 100]]), flat(100, 600), line([[300, 85], [600, 85]]), line([[300, 115], [600, 115]])]);
    const l = leaderOf(moved!, 5)!;
    expect(Math.hypot(l.x1 - 300, l.y1 - 100)).toBeCloseTo(5, 5);

    const hatch = Array.from({ length: 31 }, (_, i) => flat(i * 10));
    const [far] = place([{ id: 'a', label: 'run-a', x: 300, y: 150 }], hatch);
    const [near] = place([{ id: 'a', label: 'run-a', x: 600 - labelWidth('run-a') - MAX_REACH + 10, y: 150 }], hatch);
    expect([far!.x >= 500, needsLeader(far!), near!.x >= 500 && near!.x + labelWidth('run-a') <= 600]).toEqual([true, true, true]);

    const cap = columnCapacity(300), mk = (n: number) => Array.from({ length: n }, (_, i) => ({ id: `r${i}`, label: `run ${i}`, x: 500, y: 150 + i * 0.2 }));
    const over = place(mk(cap + 1), [], 500);
    expect([over.length, over.at(-1)]).toEqual([cap, expect.objectContaining({ id: MORE_ID, label: '+2 more', detached: true, more: [`r${cap - 1}`, `r${cap}`] })]);
    expect(place(mk(3), [], 500, undefined, { x0: 0, y0: 0, x1: 600, y1: 10 })).toEqual([]);

    const ends3 = [{ id: 'box', label: 'box', x: 500, y: 170, curve: 0 }, { id: 'dfl', label: 'dfl', x: 500, y: 171, curve: 1 }, { id: 'cls', label: 'cls', x: 500, y: 210, curve: 2 }];
    const p3 = place(ends3, ends3.map((e) => flat(e.y)), 500, { gap: 10, lead: 14 }), at3 = Object.fromEntries(p3.map((x) => [x.id, x]));
    expect([at3.dfl!.y - at3.box!.y, p3.some(needsLeader), p3.every((x) => x.x === 506)]).toEqual([GUTTER_SLOT, false, true]);
    const [det] = place([{ id: 'f', label: 'shapes-hard-m · failed', x: 200, y: 146, curve: 0, w: 140 }], [line([[0, 300], [200, 146]]), ...Array.from({ length: 12 }, (_, i) => flat(100 + i * 8))], 500, { lead: 14 });
    expect([det, leaderOf(det!)]).toEqual([expect.objectContaining({ detached: true, w: 140 + KEY_W }), null]);

    let seed = 11;
    const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
    const names = ['fasteners-s · live', 'box', 'shapes-hard-m · failed', 'dfl'];
    for (let trial = 0; trial < 40; trial++) {
      const n = 2 + Math.floor(rnd() * 3), atEdge = trial % 2 === 0;
      const ends = Array.from({ length: n }, (_, i) => ({ id: `l${i}`, label: names[i % 4]!, x: atEdge ? 440 : 120 + Math.floor(rnd() * 300), y: 100 + Math.floor(rnd() * 60), curve: i }));
      const curves = ends.map((e) => line([[0, e.y + 40 + rnd() * 40], [e.x * 0.5, e.y + rnd() * 20 - 10], [e.x, e.y]]));
      const placed = place(ends, curves, 440, { gap: [undefined, 4, 10][trial % 3], lead: 14 });
      expect(placed).toHaveLength(n);
      for (let i = 0; i < placed.length; i++) {
        const x = placed[i]!, ld = leaderOf(x);
        if (ld) curves.forEach((c, j) => j !== i && expect(crosses(ld, c)).toBe(false));
        for (let j = i + 1; j < placed.length; j++) {
          const y = placed[j]!;
          expect((x.x >= 440 && y.x >= 440 ? Math.abs(x.y - y.y) >= GUTTER_SLOT - 1e-9 : clearance(x, y) >= LABEL_GAP - 1e-9)).toBe(true);
        }
      }
    }

    const curves = [360, 820].map((xe, k) => Array.from({ length: 60 }, (_, i) => ({ x: 40 + ((xe - 40) * i) / 59, y: 60 + k * 60 })));
    const points = curves.map((c, k) => ({ id: `r${k}`, label: `run-${k}`, x: c.at(-1)!.x, y: c.at(-1)!.y, curve: k }));
    const b = { x0: 40, y0: 8, x1: 958, y1: 278 }, memo = memoPlaceEndLabels(), first = memo(points, curves, b, 2, 820, { lead: 14 });
    const copy = <T extends object>(v: T[]) => v.map((o) => ({ ...o }));
    expect(memo(copy(points), curves.map(copy), { ...b }, 2, 820, { lead: 14 })).toBe(first);
    expect(memo(points, curves, { ...b, x1: 900 }, 2, 820, { lead: 14 })).not.toBe(first);
    expect(CLEAR).toBeGreaterThan(0);
  });

  it('caches canvas textMeasurer per font and invalidates on theme/font load with null fallback', async () => {
    let size = '12px', loaded = false;
    const stubFont = () => vi.spyOn(window, 'getComputedStyle').mockImplementation(() => ({
      getPropertyValue: (p: string) => ({ '--weight-semibold': '600', '--weight-regular': '400', '--type-sm-size': size, '--font-sans': 'Geist' }[p] ?? ''),
    }) as CSSStyleDeclaration);
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(null);
    expect(textMeasurer('semibold')('mAP@50')).toBe(labelWidth('mAP@50'));
    env.teardown(); resetTextMeasurerCache();

    const measure = vi.fn((t: string) => ({ width: loaded ? 40 : size === '14px' ? 40 : t.length * 7.2 }) as TextMetrics);
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue({ font: '', measureText: measure } as unknown as CanvasRenderingContext2D);
    const getCS = stubFont();
    const listeners = new Set<() => void>();
    let resolveReady!: () => void;
    const ready = new Promise<void>((r) => (resolveReady = r));
    env.patchProp(document, 'fonts', { value: { ready, addEventListener: (_t: string, fn: () => void) => listeners.add(fn), removeEventListener: (_t: string, fn: () => void) => listeners.delete(fn) } });
    const bold = textMeasurer('semibold'), reg = textMeasurer('regular');
    document.documentElement.dataset.theme = 'dark';
    expect([bold('loss'), bold('loss'), reg('loss'), measure.mock.calls.length, getCS.mock.calls.length]).toEqual([33, 33, 29, 2, 2]);
    size = '14px'; document.documentElement.dataset.theme = 'light';
    expect([reg('loss'), getCS.mock.calls.length]).toEqual([40, 3]);
    size = '12px'; loaded = true; listeners.forEach((fn) => fn());
    expect(reg('loss')).toBe(40);
    loaded = false; resolveReady(); await ready;
    expect(reg('loss')).toBe(29);
  });
});

describe('confusionInk, areaOpacity, endMarks, and chart helpers', () => {
  it('enforces >= 4.5:1 confusion-matrix contrast across built-in themes and area_opacity token scaling', () => {
    const rgb = (h: string) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16) / 255);
    const lin = (c: number) => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);
    const gam = (c: number) => (c <= 0.0031308 ? 12.92 * c : 1.055 * c ** (1 / 2.4) - 0.055);
    const toOklab = (c: number[]) => {
      const [r, g, b] = c.map(lin) as [number, number, number];
      const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b), m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b), s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
      return [0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s, 1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s, 0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s];
    };
    const fromOklab = ([L, a, b]: number[]) => {
      const l = (L! + 0.3963377774 * a! + 0.2158037573 * b!) ** 3, m = (L! - 0.1055613458 * a! - 0.0638541728 * b!) ** 3, s = (L! - 0.0894841775 * a! - 1.291485548 * b!) ** 3;
      return [4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s, -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s, -0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s].map((x) => Math.min(1, Math.max(0, gam(x))));
    };
    const lum = (c: number[]) => { const [r, g, b] = c.map(lin) as [number, number, number]; return 0.2126 * r + 0.7152 * g + 0.0722 * b; };
    const contrast = (a: number[], b: number[]) => (Math.max(lum(a), lum(b)) + 0.05) / (Math.min(lum(a), lum(b)) + 0.05);
    for (const id of themeIds) {
      const { mode: theme, color } = themes[id], cutoff = rampFlip(themes[id]), ink = toOklab(rgb(color.text.primary)), panel = rgb(color.bg.panel), base = toOklab(panel);
      const cell = (v: number) => fromOklab(ink.map((x, k) => x * rampShare(v, theme) + base[k]! * (1 - rampShare(v, theme))));
      const [lo, hi] = theme === 'dark' ? [[1, 1, 1], [0, 0, 0]] : [[0, 0, 0], [1, 1, 1]];
      let worst = Infinity;
      for (let i = 1; i <= 200; i++) worst = Math.min(worst, contrast(rampShare(i / 200, theme) > cutoff ? hi! : lo!, cell(i / 200)));
      expect(worst, id).toBeGreaterThanOrEqual(4.5);
      expect([rampShare(0, theme), rampShare(0.02, theme) === rampShare(0.04, theme), contrast(cell(0.001), panel) >= (theme === 'dark' ? 1.5 : 1.3)]).toEqual([0, true, true]);
    }
    expect([0, 0.0049, 0.006, 0.085, 1].map(sharePct)).toEqual(['', '<1', '1', '9', '100']);

    const read = (p: string) => readFileSync(new URL(p, import.meta.url), 'utf8'), cssText = read('../design/tokens.css');
    const modeVal = (m: 'dark' | 'light', n: string) => {
      const sel = m === 'dark' ? ':root,\n:root[data-theme="dark"] {' : ':root[data-theme="light"] {';
      return Number(new RegExp(`  ${n}: ([\\d.]+);`).exec(cssText.slice(cssText.indexOf(sel), cssText.indexOf('}', cssText.indexOf(sel))))![1]);
    };
    const evalCalc = (calc: string, vars: Record<string, number>) => Function(`return ${calc.replace(/^calc\(|\)$/g, '').replace(/var\((--[\w-]+)\)/g, (_, n: string) => String(vars[n]))}`)() as number;
    for (const m of ['dark', 'light'] as const) expect([modeVal(m, '--chart-area-opacity-default'), modeVal(m, '--chart-area-opacity')]).toEqual([themes[m].color.chart.area_opacity, themes[m].color.chart.area_opacity]);
    for (const [file, sel, prop, before] of [['./LineChart.tsx', '.area-top', 'stop-opacity', 0.16], ['./Sparkline.tsx', '.a', 'opacity', 0.12]] as const) {
      const calc = new RegExp(`\\${sel} \\{[^}]*?${prop}: (calc\\([^;]*\\));`).exec(read(file))![1]!;
      expect(evalCalc(calc, { '--chart-area-opacity': 0, '--chart-area-opacity-default': themes.dark.color.chart.area_opacity })).toBe(0);
      expect(evalCalc(calc, { '--chart-area-opacity': 0.28, '--chart-area-opacity-default': themes.dark.color.chart.area_opacity })).toBeCloseTo(before * 2, 10);
    }
    expect(customTheme({ folo_theme: 1, id: 'x', name: 'X', mode: 'dark', color: { chart: { area_opacity: 0 } } }).vars).toEqual([['--chart-area-opacity', '0']]);
  });

  it('exercises endMarks, downsample, horizon, runAxis, paintOrder, TouchGesture, hint, pulses, cmOverview, seriesText, and legendColumns', () => {
    const ends = [{ id: 'a', end: 'live' as const, x: 100, y: 50, r: 4.25 }, { id: 'b', end: undefined, x: 300, y: 50, r: 3.75 }];
    const edge = BEST_R + 4.25 + MERGE_PX;
    expect([mergedEnds([{ x: 100 - edge + 0.1, y: 50 }], ends), mergedEnds([{ x: 100 - edge, y: 50 }], ends), mergedEnds([{ x: 299, y: 50 }, { x: 10, y: 10 }], ends)]).toEqual([['a'], [null], ['b', null]]);
    expect([endMarkInk('live', 'ink'), endMarkInk('failed', 'var(--text-primary)'), endMarkInk('failed', 'var(--chart-4)'), endMarkInk('stopped', 'var(--chart-4)')]).toEqual([LIVE_INK, 'var(--danger-text)', 'var(--chart-4)', 'var(--chart-4)']);

    const pts = (ys: number[]) => ys.map((y, x) => ({ x, y }));
    const out = downsample(pts(Array.from({ length: 1000 }, (_, i) => (i === 517 ? 50 : Math.sin(i / 20)))), 50);
    expect([out.length <= 101, out.some((p) => p.y === 50), out.at(-1)!.x, smooth(pts([10, 0, 0, 0]), 0.6)[3]!.y < 10]).toEqual([true, true, 999, true]);
    expect([nearest(pts([0, 0, 0, 0, 0]), 2.6), nearest([], 1), ticks(0, 100, 5)]).toEqual([3, -1, [0, 20, 40, 60, 80, 100]]);
    expect([[23.4, 100, 'observed'], [38, 100, 'full'], [0, 0, 'observed']].map(([o, pl, md]) => runHorizon(o as number, pl as number, md as 'observed' | 'full'))).toEqual([[0, 24], [0, 100], [0, 1]]);

    const live = { status: 'running', epoch: 38, epochs: 100 }, done = { status: 'completed', epoch: 150, epochs: 150 }, failed = { status: 'failed', epoch: 23.4, epochs: 100 };
    expect([runLength(live), runLength({ status: 'completed', epoch: 12, epochs: 0 }), lengthRatio([live, done]), axisReason([live, done]), defaultAxis([live, done]), runX(150, done, 'progress'), runEnd('stopping'), runEnd('failed')]).toEqual([100, 12, 1.5, 'span', 'progress', 100, 'live', 'failed']);
    const sr = (id: string, end: number, extra: object = {}) => ({ id, points: [{ x: 0 }, { x: end }], ...extra });
    expect(paintOrder([sr('mean', 1, { emphasis: true }), sr('c0', 1, { context: true }), sr('lit', 0.5, { emphasis: true })], (t) => t).map((t) => t.id)).toEqual(['c0', 'mean', 'lit']);
    expect(paintOrder([sr('done', 150), sr('live', 38, { end: 'live' }), sr('stopped', 61, { pattern: 'dash', end: 'stopped' }), sr('failed', 23, { end: 'failed' })], (t) => t).map((t) => t.id)).toEqual(['done', 'live', 'failed', 'stopped']);

    const g = new TouchGesture(100, 50, null);
    expect([new TouchGesture(120, 50, 110).up(120), new TouchGesture(110 + TAP_HIT + 1, 50, 110).up(110 + TAP_HIT + 1), g.move(100 + SCRUB_SLOP, 51), g.up(140)]).toEqual([{ kind: 'clear' }, { kind: 'set', px: 110 + TAP_HIT + 1 }, { kind: 'set', px: 100 + SCRUB_SLOP }, { kind: 'none' }]);
    const m = new Map<string, string>();
    const st = { getItem: (k: string) => m.get(k) ?? null, setItem: (k: string, val: string) => void m.set(k, val) } as Storage;
    expect([claimOnce('k', () => st), claimOnce('k', () => st), claimOnce('k', () => { throw new Error('blocked'); }), chartHint({ reading: false, keyFocus: true, tap: true }), chartHint({ reading: false, keyFocus: false, tap: true }), chartHint({ reading: true, keyFocus: true, tap: true })]).toEqual([true, false, false, KEY_HINT, TAP_HINT, null]);

    const p1 = new BestPulse(), f1 = new CompleteFocus(), f2 = new CompleteFocus();
    expect([p1.see(12, true), p1.see(13, true), p1.see(14, false), f1.see('completed'), f2.see('running'), f2.see('completed')]).toEqual([0, 1, 1, 0, 0, 1]);
    const g14 = overviewGeometry(14, 168), g9 = overviewGeometry(9, 168);
    expect([g14, overviewHit(18, 40, g9, 9), overviewHit(-1, 4, g9, 9), overviewWindow(1, 6, g14), pageFit(324, 98, 32, 2, 9)!.cols, pageFit(1200, 98, 32, 2, 9), pageRange(108, 36, 6, 9)]).toEqual([
      { cell: 11, gap: 1, size: 167 }, { r: 2, c: 1 }, null, { x: 0, w: 71 }, 6, null, { first: 4, last: 9 },
    ]);
    expect([seriesText('var(--chart-1)'), seriesText('var(--chart-fill-4)'), legendColumns(4, 3), legendColumns(6, 4), legendColumns(3, 0)]).toEqual(['var(--chart-text-1)', 'var(--chart-text-4)', 2, 3, 1]);
  });
});
