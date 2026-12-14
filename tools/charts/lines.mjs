// Line chart over consecutive epochs or explicit sample positions on a shared linear axis.
import { cardRect, drawFooter, drawTitle, frame, line, n, runs, text, textWidth, vAreaGrad } from './lib.mjs';

const W = 840, PAD = 24, CARD_PAD_X = 20, CARD_PAD_Y = 18, PLOT_H = 240, LEFT = 38, RIGHT = 118;

export function linesFigure(spec, t) {
  const out = [], defs = [];
  drawTitle(out, spec, t, W, PAD);
  let y = PAD + 46, lx = PAD;
  spec.series.forEach((s, i) => {
    out.push(`<rect x="${n(lx)}" y="${n(y + 4)}" width="14" height="3" rx="1.5" fill="${t.series[i]}"/>`, text(lx + 20, y + 9.5, s.label, { size: 12, fill: t.ink2 }));
    lx += 40 + textWidth(s.label, 12);
  });
  if (lx - 20 > W - PAD) throw new Error(`${spec.title}: the legend does not fit`);
  y += 22;

  const cardX = PAD, cardW = W - 2 * PAD, cardH = CARD_PAD_Y + PLOT_H + 42 + CARD_PAD_Y - 6;
  out.push(cardRect(cardX, y, cardW, cardH, t));
  const plotTop = y + CARD_PAD_Y, x0 = cardX + CARD_PAD_X + LEFT, x1 = cardX + cardW - CARD_PAD_X - RIGHT;
  const xMax = spec.xMax ?? spec.xTicks.at(-1), yMax = spec.yMax ?? spec.yTicks.at(-1);
  if (![xMax, yMax].every((v) => Number.isFinite(v) && v > 0)) {
    throw new Error(`${spec.title}: axis maxima must be finite and positive`);
  }
  if (!spec.series.length || spec.series.some((s) => !s.values.length)) {
    throw new Error(`${spec.title}: expected at least one series and one sample per series`);
  }
  for (const s of spec.series) {
    if (s.values.some((v) => !Number.isFinite(v) || v < 0 || v > yMax)) {
      throw new Error(`${spec.title}: expected finite values in [0, ${yMax}] for ${s.label}`);
    }
  }
  const px = (v) => x0 + (v / xMax) * (x1 - x0), py = (v) => plotTop + PLOT_H - (v / yMax) * PLOT_H;

  for (const tick of spec.yTicks) {
    const gy = Math.round(py(tick)) + 0.5;
    out.push(line(x0, gy, x1, gy, tick === 0 ? t.axis : t.grid, 1, tick === 0 ? '' : '3 3'), text(x0 - 10, gy + 4, spec.yFormat(tick), { size: 11.5, fill: t.tick, anchor: 'end', mono: true }));
  }
  for (const tick of spec.xTicks) {
    if (tick > 0) out.push(line(Math.round(px(tick)) + 0.5, plotTop + PLOT_H, Math.round(px(tick)) + 0.5, plotTop + PLOT_H + 4, t.axis));
    out.push(text(px(tick), plotTop + PLOT_H + 18, String(tick), { size: 11.5, fill: t.tick, anchor: 'middle', mono: true }));
  }
  out.push(text((x0 + x1) / 2, plotTop + PLOT_H + 36, spec.xTitle, { size: 11.5, fill: t.ink3, anchor: 'middle' }));

  const xs = spec.xValues;
  if (xs && (spec.series.some((s) => s.values.length !== xs.length) ||
    xs.some((x, i) => !Number.isFinite(x) || x < 0 || x > xMax || (i > 0 && x <= xs[i - 1])))) {
    throw new Error(`${spec.title}: expected one increasing x coordinate per sample within the plot`);
  }
  const sampleX = (k) => px(xs ? xs[k] : k + 1);
  const pathOf = (vals) => vals.map((v, k) => `${k ? 'L' : 'M'}${n(sampleX(k))} ${n(py(v))}`).join('');
  const leadIndex = spec.series.reduce((best, s, i) => (s.values.at(-1) > spec.series[best].values.at(-1) ? i : best), 0), lead = spec.series[leadIndex];
  defs.push(vAreaGrad('area-lead', t.series[leadIndex], t.mode === 'dark' ? 0.16 : 0.12));
  out.push(`<path d="${pathOf(lead.values)}L${n(sampleX(lead.values.length - 1))} ${n(py(0))}L${n(sampleX(0))} ${n(py(0))}Z" fill="url(#area-lead)"/>`);

  spec.series.forEach((s, i) => out.push(`<path d="${pathOf(s.values)}" stroke="${t.series[i]}" stroke-width="2.25" fill="none" stroke-linejoin="round" stroke-linecap="round"/>`));
  spec.series.forEach((s, i) => {
    if (xs) s.values.slice(0, -1).forEach((v, k) => {
      out.push(`<circle cx="${n(sampleX(k))}" cy="${n(py(v))}" r="3.5" fill="${t.series[i]}" stroke="${t.card}" stroke-width="1.5"/>`);
    });
    const ex = sampleX(s.values.length - 1), ey = py(s.values.at(-1)), endVal = spec.yFormat(s.values.at(-1), true), at = s.labelAt === 'below' ? ex - 6 : ex + 10;
    out.push(`<circle cx="${n(ex)}" cy="${n(ey)}" r="4.5" fill="${t.series[i]}" stroke="${t.card}" stroke-width="2"/>`);
    if (at + textWidth(endVal, 12, 600, true) + textWidth(` ${s.short}`, 12) > cardX + cardW - CARD_PAD_X + 4) throw new Error(`${spec.title}: the end label of "${s.label}" does not fit`);
    out.push(runs(at, s.labelAt === 'below' ? ey + 21 : ey + 4, [[endVal, { weight: 600, fill: t.ink, mono: true }], [` ${s.short}`, { fill: t.ink2 }]], { size: 12 }));
  });
  y = drawFooter(out, spec.footer, t, W, PAD, y + cardH + 14);
  return frame(W, y + PAD - 10, t, { title: spec.title, desc: spec.desc, defs }, out);
}
