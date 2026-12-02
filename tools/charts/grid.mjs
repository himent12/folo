// Multi-card dashboard layout for the README's headline benchmark charts.
import { assertFits, bar, cardRect, drawFooter, drawHeader, drawRowLabel, frame, line, n, pill, pillWidth, seriesDefs, seriesFill, text, textWidth, wrap } from './lib.mjs';

const W = 840, PAD = 22, GAP = 14, CARD_PAD_X = 16, CARD_PAD_Y = 14, CARD_HEAD_H = 26, GROUP_HEAD_H = 18, ROW_H = 44, BAR_H = 10, BAR_GAP = 4, GROUP_GAP = 10;

const badgePalette = (tone, t) => {
  const k = tone === 'accent' || tone === 'warn' || tone === 'muted' ? tone : 'neutral';
  return { bg: t[`${k}Bg`], border: t[`${k}Border`], fill: t[`${k}Text`] };
};

function cardHeight(card, cw) {
  const rows = card.groups.reduce((a, g) => a + g.rows.length, 0);
  const subHeads = card.groups.filter((g) => g.title || g.scale).length * GROUP_HEAD_H;
  const noteLines = card.note ? wrap(card.note, 11, cw - 2 * CARD_PAD_X).length : 0;
  return CARD_PAD_Y + CARD_HEAD_H + subHeads + rows * ROW_H + Math.max(0, card.groups.length - 1) * GROUP_GAP + (noteLines ? noteLines * 15 + 10 : 0) + CARD_PAD_Y - 4;
}

export function dashboardFigure(spec, t) {
  const out = [], defs = seriesDefs(spec.series, t);
  let y = drawHeader(out, spec, t, { width: W, pad: PAD, swatchW: 14, gap: 16 });
  const innerW = W - 2 * PAD;

  for (const row of spec.grid) {
    const totalFlex = row.reduce((a, c) => a + (c.flex ?? 1), 0);
    const availW = innerW - GAP * (row.length - 1);
    const widths = row.map((card) => (availW * (card.flex ?? 1)) / totalFlex);
    const rowH = Math.max(...row.map((card, i) => cardHeight(card, widths[i])));
    let cx = PAD;

    for (const [ci, card] of row.entries()) {
      const cw = widths[ci], hx = cx + CARD_PAD_X, hy = y + CARD_PAD_Y + 12, cardInnerW = cw - 2 * CARD_PAD_X;
      out.push(cardRect(cx, y, cw, rowH, t));
      assertFits(spec.title, `header of "${card.title}"`, textWidth(card.title, 13, 600) + (card.hint ? textWidth(card.hint, 11) + 12 : 0), cardInnerW);
      out.push(text(hx, hy, card.title, { size: 13, weight: 600, fill: t.ink }));
      if (card.hint) out.push(text(cx + cw - CARD_PAD_X, hy, card.hint, { size: 11, fill: t.ink3, anchor: 'end' }));

      const labelW = card.labelW ?? 116, basePillW = card.pillW ?? 52;
      const allBadges = card.groups.flatMap((g) => g.rows.map((r) => r.badge).filter(Boolean));
      const effPillW = basePillW > 0 && allBadges.length
        ? Math.max(basePillW, ...allBadges.map((b) => pillWidth(b, { size: 11, weight: 600, mono: true, padX: 7, minW: basePillW }))) : 0;
      const barX = cx + CARD_PAD_X + labelW;
      const valStr = (r, i) => `${r.text[i]}${card.unit ? ` ${card.unit}` : ''}`;
      const maxValW = Math.ceil(Math.max(...card.groups.flatMap((g) => g.rows.flatMap((r) => r.values.map((_, i) => textWidth(valStr(r, i), 11.5, 600, true))))));
      const valRightX = cx + cw - CARD_PAD_X - (effPillW > 0 ? effPillW + 10 : 0);
      const barMaxW = valRightX - maxValW - 10 - barX;
      if (barMaxW < 42) throw new Error(`${spec.title} / ${card.title}: bars have only ${Math.round(barMaxW)} px`);

      let ry = y + CARD_PAD_Y + CARD_HEAD_H;
      for (const [gi, group] of card.groups.entries()) {
        if (gi > 0) {
          out.push(line(hx, ry + GROUP_GAP / 2, cx + cw - CARD_PAD_X, ry + GROUP_GAP / 2, t.divider));
          ry += GROUP_GAP;
        }
        if (group.title || group.scale) {
          if (group.title && group.scale) {
            assertFits(spec.title, `subgroup header "${group.title}"`, textWidth(group.title, 10.5, 600) + textWidth(group.scale, 10.5, 400, true) + 12, barX + barMaxW - hx);
          }
          if (group.title) out.push(text(hx, ry + 11, group.title, { size: 10.5, weight: 600, fill: t.ink2, tracking: '0.03em' }));
          if (group.scale) out.push(text(barX + barMaxW, ry + 11, group.scale, { size: 10.5, fill: t.ink3, anchor: 'end', mono: true }));
          ry += GROUP_HEAD_H;
        }
        const dataTop = Math.max(...group.rows.flatMap((r) => [...r.values, ...(r.ranges ? r.ranges.flat() : [])]));
        const groupTop = card.sharedMax ?? group.max ?? dataTop;
        if (!(groupTop > 0)) throw new Error(`${spec.title} / ${card.title}: group scale must be positive (got ${groupTop})`);
        if (dataTop > groupTop) throw new Error(`${spec.title} / ${card.title}: value ${dataTop} exceeds fixed scale ceiling ${groupTop}`);
        const scale = barMaxW / groupTop;

        for (const item of group.rows) {
          const maxLabelW = Math.max(textWidth(item.label, 12.5, 500), textWidth(item.detail ?? '', 10.5));
          if (maxLabelW > labelW - 6) throw new Error(`${spec.title} / ${card.title}: "${item.label}" needs ${Math.round(maxLabelW)} px, has ${labelW - 6}`);
          drawRowLabel(out, hx, ry, ROW_H, item.label, item.detail, 10.5, 32, t);

          const count = item.values.length;
          let by = ry + (ROW_H - (count * BAR_H + (count - 1) * BAR_GAP)) / 2;
          for (let i = 0; i < count; i++) {
            const s = spec.series[i];
            out.push(`<rect x="${n(barX)}" y="${n(by)}" width="${n(barMaxW)}" height="${BAR_H}" rx="3" fill="${t.track}"/>`);
            const barEl = bar(barX, by, item.values[i] * scale, BAR_H, seriesFill(s.colour, t));
            if (barEl) out.push(barEl);
            if (item.ranges) {
              const [lo, hi] = item.ranges[i], xLo = barX + lo * scale, xHi = barX + hi * scale, wy = by + BAR_H / 2;
              for (const [stroke, sw, cap] of [[t.mode === 'dark' ? '#08090B' : '#FFFFFF', 3.2, 3.5], [t.ink, 1.5, 3]]) {
                out.push(line(xLo, wy, xHi, wy, stroke, sw), line(xLo, wy - cap, xLo, wy + cap, stroke, sw), line(xHi, wy - cap, xHi, wy + cap, stroke, sw));
              }
            }
            out.push(text(valRightX, by + BAR_H / 2 + 3.8, valStr(item, i), {
              size: 11.5, weight: s.strong ? 600 : 400, fill: s.strong ? t.ink : t.ink2, anchor: 'end', mono: true,
            }));
            by += BAR_H + BAR_GAP;
          }
          if (item.badge && effPillW > 0) {
            out.push(pill(cx + cw - CARD_PAD_X, ry + (ROW_H - 22) / 2, item.badge, {
              ...badgePalette(item.badgeTone ?? 'accent', t), size: 11, weight: 600, mono: true, anchor: 'end', padX: 7, height: 22, minW: effPillW,
            }));
          }
          ry += ROW_H;
        }
      }

      if (card.note) {
        const lines = wrap(card.note, 11, cardInnerW), startY = y + rowH - CARD_PAD_Y - (lines.length - 1) * 15;
        lines.forEach((ln, idx) => out.push(text(hx, startY + idx * 15, ln, { size: 11, fill: t.ink3 })));
      }
      cx += cw + GAP;
    }
    y += rowH + GAP;
  }

  y = drawFooter(out, spec.footer, t, W, PAD, y);
  return frame(W, y + PAD - 10, t, { title: spec.title, desc: spec.desc, defs }, out);
}
