// Horizontal grouped bars (used for multi-size speedups in docs/BENCHMARKS.md).
import { assertFits, cardRect, drawBarRow, drawCardHead, drawFooter, drawHeader, frame, line, seriesDefs, text, textWidth } from './lib.mjs';

const W = 840, PAD = 24, CARD_PAD_X = 18, CARD_PAD_Y = 16, LABEL_W = 224, ROW_H = 44, BAR_H = 11, BAR_GAP = 4, VALUE_SIZE = 12, SMALL = 11.5;

export function barsFigure(spec, t) {
  const out = [], defs = seriesDefs(spec.series, t), cardX = PAD, cardW = W - 2 * PAD, hx = cardX + CARD_PAD_X, barX = hx + LABEL_W, valRightX = cardX + cardW - CARD_PAD_X;
  let y = drawHeader(out, spec, t, { width: W, pad: PAD, subtitleFitSize: 12.5, swatchW: 15, gap: 18 });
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
    drawCardHead(out, spec.title, panel.title, panel.hint, hx, valRightX, y + CARD_PAD_Y + 12, cardW - 2 * CARD_PAD_X, SMALL, t);
    const scale = shared ?? extents[index].width / extents[index].top, barMaxW = extents[index].width;
    let py = y + CARD_PAD_Y + 26;
    const rowsTop = py, rowsBottom = py + panel.rows.length * ROW_H;

    for (const row of panel.rows) {
      assertFits(spec.title, `the label "${row.label}"`, Math.max(textWidth(row.label, 12.5, 500), textWidth(row.detail ?? '', SMALL)), LABEL_W - 10);
      drawBarRow(out, {
        hx, py, rowH: ROW_H, label: row.label, detail: row.detail, detailSize: 11, detailDy: 33,
        barX, barMaxW, barH: BAR_H, barGap: BAR_GAP, values: row.values, valStrs: row.values.map((_, i) => valueText(panel, row, i)),
        scale, series: spec.series, valRightX, valSize: VALUE_SIZE, valDy: 4, t,
      });
      py += ROW_H;
    }

    if (panel.refLine) {
      const rx = Math.round(barX + panel.refLine.value * scale) + 0.5;
      out.push(line(rx, rowsTop + 2, rx, rowsBottom - 2, t.axis, 1.2, '3 3'), text(rx, rowsBottom + 14, panel.refLine.label, { size: 11, fill: t.ink3, anchor: 'middle', mono: true }));
    }
    y += panelH + 14;
  }

  y = drawFooter(out, spec.footer, t, W, PAD, y);
  return frame(W, y + PAD - 10, t, { title: spec.title, desc: spec.desc, defs }, out);
}
