// Line chart of series over a shared x axis (epochs) inside a raised card.
import { cardRect, drawFooter, frame, line, n, runs, text, textWidth, vAreaGrad } from './lib.mjs';

const W = 840, PAD = 24, CARD_PAD_X = 20, CARD_PAD_Y = 18, PLOT_H = 240, LEFT = 38, RIGHT = 118;

export function linesFigure(spec, t) {
  const out = [], defs = [];
  let y = PAD;

  for (const [what, str, size] of [['title', spec.title, 17], ['subtitle', spec.subtitle, 12]]) {
    if (textWidth(str, size, size === 17 ? 600 : 400) > W - 2 * PAD) throw new Error(`${spec.title}: the ${what} does not fit`);
  }
  out.push(text(PAD, y + 16, spec.title, { size: 17, weight: 600, fill: t.ink, tracking: '-0.015em' }));
  out.push(text(PAD, y + 35, spec.subtitle, { size: 12, fill: t.ink3 }));

  y += 46;
  let lx = PAD;
  spec.series.forEach((s, i) => {
    out.push(`<rect x="${n(lx)}" y="${n(y + 4)}" width="14" height="3" rx="1.5" fill="${t.series[i]}"/>`);
    out.push(text(lx + 20, y + 9.5, s.label, { size: 12, fill: t.ink2 }));
    lx += 20 + textWidth(s.label, 12) + 20;
  });
  if (lx - 20 > W - PAD) throw new Error(`${spec.title}: the legend does not fit`);
  y += 22;

  const cardX = PAD, cardW = W - 2 * PAD, cardH = CARD_PAD_Y + PLOT_H + 42 + CARD_PAD_Y - 6;
  out.push(cardRect(cardX, y, cardW, cardH, t));

  const plotTop = y + CARD_PAD_Y, x0 = cardX + CARD_PAD_X + LEFT, x1 = cardX + cardW - CARD_PAD_X - RIGHT;
  const xMax = spec.xMax ?? spec.xTicks.at(-1), yMax = spec.yMax ?? spec.yTicks.at(-1);
  const px = (v) => x0 + (v / xMax) * (x1 - x0), py = (v) => plotTop + PLOT_H - (v / yMax) * PLOT_H;

  for (const tick of spec.yTicks) {
    const gy = Math.round(py(tick)) + 0.5;
    out.push(line(x0, gy, x1, gy, tick === 0 ? t.axis : t.grid, 1, tick === 0 ? '' : '3 3'));
    out.push(text(x0 - 10, gy + 4, spec.yFormat(tick), { size: 11.5, fill: t.tick, anchor: 'end', mono: true }));
  }
  for (const tick of spec.xTicks) {
    const gx = Math.round(px(tick)) + 0.5;
    if (tick > 0) out.push(line(gx, plotTop + PLOT_H, gx, plotTop + PLOT_H + 4, t.axis));
    out.push(text(px(tick), plotTop + PLOT_H + 18, String(tick), { size: 11.5, fill: t.tick, anchor: 'middle', mono: true }));
  }
  out.push(text((x0 + x1) / 2, plotTop + PLOT_H + 36, spec.xTitle, { size: 11.5, fill: t.ink3, anchor: 'middle' }));

  const pathOf = (vals) => vals.map((v, k) => `${k ? 'L' : 'M'}${n(px(k + 1))} ${n(py(v))}`).join('');
  const leadIndex = spec.series.reduce((best, s, i) => (s.values.at(-1) > spec.series[best].values.at(-1) ? i : best), 0);
  const lead = spec.series[leadIndex];
  defs.push(vAreaGrad('area-lead', t.series[leadIndex], t.mode === 'dark' ? 0.16 : 0.12));
  out.push(`<path d="${pathOf(lead.values)}L${n(px(lead.values.length))} ${n(py(0))}L${n(px(1))} ${n(py(0))}Z" fill="url(#area-lead)"/>`);

  spec.series.forEach((s, i) => {
    out.push(`<path d="${pathOf(s.values)}" stroke="${t.series[i]}" stroke-width="2.25" fill="none" stroke-linejoin="round" stroke-linecap="round"/>`);
  });
  spec.series.forEach((s, i) => {
    const ex = px(s.values.length), ey = py(s.values.at(-1)), endVal = spec.yFormat(s.values.at(-1), true);
    out.push(`<circle cx="${n(ex)}" cy="${n(ey)}" r="4.5" fill="${t.series[i]}" stroke="${t.card}" stroke-width="2"/>`);
    const at = s.labelAt === 'below' ? ex - 6 : ex + 10;
    if (at + textWidth(endVal, 12, 600, true) + textWidth(` ${s.short}`, 12) > cardX + cardW - CARD_PAD_X + 4) {
      throw new Error(`${spec.title}: the end label of "${s.label}" does not fit`);
    }
    out.push(runs(at, s.labelAt === 'below' ? ey + 21 : ey + 4, [[endVal, { weight: 600, fill: t.ink, mono: true }], [` ${s.short}`, { fill: t.ink2 }]], { size: 12 }));
  });
  y = drawFooter(out, spec.footer, t, W, PAD, y + cardH + 14);
  return frame(W, y + PAD - 10, t, { title: spec.title, desc: spec.desc, defs }, out);
}
