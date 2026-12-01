// Verifies chart.area_opacity scales LineChart and Sparkline area fills identically to default tokens.
import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { customTheme } from '../design/themes';
import { themeIds, themes } from '../design/tokens';

const read = (path: string) => readFileSync(new URL(path, import.meta.url), 'utf8');
const cssText = read('../design/tokens.css');

function calcOf(file: string, selector: string, property: string): string {
  const rule = new RegExp(`\\${selector} \\{[^}]*?${property}: (calc\\([^;]*\\));`).exec(read(file));
  if (!rule) throw new Error(`${file}: no ${property} on ${selector}`);
  return rule[1]!;
}

function evaluate(calc: string, vars: Record<string, number>): number {
  const expr = calc.replace(/^calc\(|\)$/g, '').replace(/var\((--[\w-]+)\)/g, (_, name: string) => {
    if (!(name in vars)) throw new Error(`no ${name}`);
    return String(vars[name]);
  });
  if (!/^[\d.\s*/]+$/.test(expr)) throw new Error(`not a product: ${expr}`);
  return Function(`return ${expr}`)() as number;
}

function modeValue(mode: 'dark' | 'light', name: string): number {
  const sel = mode === 'dark' ? ':root,\n:root[data-theme="dark"] {' : ':root[data-theme="light"] {';
  const block = cssText.slice(cssText.indexOf(sel), cssText.indexOf('}', cssText.indexOf(sel)));
  const m = new RegExp(`  ${name}: ([\\d.]+);`).exec(block);
  if (!m) throw new Error(`tokens.css: no ${name} in the ${mode} block`);
  return Number(m[1]);
}

describe('chart.area_opacity', () => {
  it("each mode block holds its default theme's value", () => {
    for (const mode of ['dark', 'light'] as const) {
      expect(modeValue(mode, '--chart-area-opacity-default')).toBe(themes[mode].color.chart.area_opacity);
      expect(modeValue(mode, '--chart-area-opacity')).toBe(themes[mode].color.chart.area_opacity);
    }
  });

  for (const [file, selector, property, before] of [
    ['./LineChart.tsx', '.area-top', 'stop-opacity', 0.08],
    ['./Sparkline.tsx', '.a', 'opacity', 0.12],
  ] as const) {
    it(`${file} draws ${before} for default themes and scales with custom themes`, () => {
      const calc = calcOf(file, selector, property);
      for (const id of themeIds) {
        const t = themes[id];
        const vars = { '--chart-area-opacity': t.color.chart.area_opacity, '--chart-area-opacity-default': themes[t.mode].color.chart.area_opacity };
        if (vars['--chart-area-opacity'] === vars['--chart-area-opacity-default']) expect(evaluate(calc, vars), id).toBe(before);
      }
      expect(customTheme({ folo_theme: 1, id: 'x', name: 'X', mode: 'dark', color: { chart: { area_opacity: 0 } } }).vars).toEqual([['--chart-area-opacity', '0']]);
      const at = (area: number) => evaluate(calc, { '--chart-area-opacity': area, '--chart-area-opacity-default': themes.dark.color.chart.area_opacity });
      expect(at(0)).toBe(0);
      expect(at(0.28)).toBeCloseTo(before * 2, 10);
    });
  }
});
