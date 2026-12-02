// Horizontal grouped bars (used for multi-size speedups in docs/BENCHMARKS.md).
import { assertFits, bar, cardRect, drawFooter, drawHeader, drawRowLabel, frame, line, n, seriesDefs, seriesFill, text, textWidth } from './lib.mjs';

const W = 840, PAD = 24, CARD_PAD_X = 18, CARD_PAD_Y = 16, LABEL_W = 224, ROW_H = 44, BAR_H = 11, BAR_GAP = 4, VALUE_SIZE = 12, SMALL = 11.5;

export function barsFigure(spec, t) {
  const out = [], defs = seriesDefs(spec.series, t);
  let y = drawHeader(out, spec, t, { width: W, pad: PAD, subtitleFitSize: 12.5, swatchW: 15, gap: 18 });

  const cardX = PAD, cardW = W - 2 * PAD, barX = cardX + CARD_PAD_X + LABEL_W, valRightX = cardX + cardW - CARD_PAD_X;
  const valueText = (panel, row, i) => `${row.text[i]}${panel.unit ? ` ${panel.unit}` : ''}`;
  const extents = spec.panels.map((panel) => {
    const labelRoom = Math.ceil(Math.max(...panel.rows.flatMap((row) => row.values.map((_, i) => textWidth(valueText(panel, row, i), VALUE_SIZE, 600, true))))) + 14;
    const top = Math.max(panel.refLine?.value ?? 0, ...panel.rows.flatMap((row) => row.values));
    if (!(top > 0)) throw new Error(`${spec.title} / ${panel.title}: scale must be positive (got ${top})`);
    return { width: valRightX - barX - labelRoom, top };
  });
  const shared = spec.sharedScale ? Math.min(...extents.map((e) => e.width)) / Math.max(...extents.map((e) => e.top)) : null;

  for (const [index, panel] of spec.panels.entries()) {
    const panelH = CARD_PAD_Y + 28 + panel.rows.length * ROW_H + (panel.refLine ? 22 : 6) + CARD_PAD_Y - 6;
    out.push(cardRect(cardX, y, cardW, panelH, t));

    const hx = cardX + CARD_PAD_X;
    let py = y + CARD_PAD_Y;
    assertFits(spec.title, `header of "${panel.title}"`, textWidth(panel.title, 13, 600) + (panel.hint ? textWidth(panel.hint, SMALL) + 12 : 0), cardW - 2 * CARD_PAD_X);
    out.push(text(hx, py + 12, panel.title, { size: 13, weight: 600, fill: t.ink }));
    if (panel.hint) out.push(text(valRightX, py + 12, panel.hint, { size: SMALL, fill: t.ink3, anchor: 'end' }));
    py += 26;

    const scale = shared ?? extents[index].width / extents[index].top, barMaxW = extents[index].width;
    const x = (v) => barX + v * scale, rowsTop = py, rowsBottom = py + panel.rows.length * ROW_H;

    for (const row of panel.rows) {
      assertFits(spec.title, `the label "${row.label}"`, Math.max(textWidth(row.label, 12.5, 500), textWidth(row.detail ?? '', SMALL)), LABEL_W - 10);
      drawRowLabel(out, hx, py, ROW_H, row.label, row.detail, 11, 33, t);
      const count = row.values.length;
      let by = py + (ROW_H - (count * BAR_H + (count - 1) * BAR_GAP)) / 2;
      for (let i = 0; i < count; i++) {
        const s = spec.series[i];
        out.push(`<rect x="${n(barX)}" y="${n(by)}" width="${n(barMaxW)}" height="${BAR_H}" rx="3" fill="${t.track}"/>`);
        const barEl = bar(barX, by, x(row.values[i]) - barX, BAR_H, seriesFill(s.colour, t));
        if (barEl) out.push(barEl);
        out.push(text(valRightX, by + BAR_H / 2 + 4, valueText(panel, row, i), {
          size: VALUE_SIZE, weight: s.strong ? 600 : 400, fill: s.strong ? t.ink : t.ink2, anchor: 'end', mono: true,
        }));
        by += BAR_H + BAR_GAP;
      }
      py += ROW_H;
    }

    if (panel.refLine) {
      const rx = Math.round(x(panel.refLine.value)) + 0.5;
      out.push(line(rx, rowsTop + 2, rx, rowsBottom - 2, t.axis, 1.2, '3 3'));
      out.push(text(rx, rowsBottom + 14, panel.refLine.label, { size: 11, fill: t.ink3, anchor: 'middle', mono: true }));
    }
    y += panelH + 14;
  }

  y = drawFooter(out, spec.footer, t, W, PAD, y);
  return frame(W, y + PAD - 10, t, { title: spec.title, desc: spec.desc, defs }, out);
}
