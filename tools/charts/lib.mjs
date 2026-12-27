// Static, self-contained SVG for README pictures and the documentation site.
import tokens from '../../design/tokens.json' with { type: 'json' };
import artwork from '../../design/artwork.json' with { type: 'json' };

const { color, font } = tokens;
const { wordmark } = artwork;
const family = [font.sans.family, ...font.sans.fallback].map((s) => (s.includes(' ') ? `'${s}'` : s)).join(', ');
export const escape = (s) =>
  String(s).replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;').replaceAll('"', '&quot;');
export const n = (v) => {
  if (!Number.isFinite(v)) throw new Error(`Invalid SVG coordinate ${v}`);
  return Math.round(v * 100) / 100;
};

export function scale(min, max, start, end) {
  if (!(max > min)) throw new Error(`Invalid domain [${min}, ${max}]`);
  return (value) => {
    if (!Number.isFinite(value) || value < min || value > max) {
      throw new Error(`${value} outside [${min}, ${max}]`);
    }
    return start + ((end - start) * (value - min)) / (max - min);
  };
}

export function figure({ mode, narrow = false, palette }, { title, subtitle, desc }) {
  const c = palette ?? color[mode],
    { primary: ink, secondary, tertiary: muted } = c.text;
  const { series, text: labels, grid, axis, context } = c.chart;
  const w = narrow ? 400 : 800,
    pad = narrow ? 20 : 36,
    right = w - pad;
  const out = [];
  const text = (x, y, str, size = 16, fill = ink, weight = 400, anchor = 'start', halo = false) => {
    out.push(
      `<text x="${n(x)}" y="${n(y)}" text-anchor="${anchor}" font-size="${size}" font-weight="${weight}" fill="${fill}"${halo ? ` stroke="${c.bg.panel}" stroke-width="5" paint-order="stroke"` : ''}${size >= 22 ? ' letter-spacing="-0.02em"' : ''}>${escape(str)}</text>`,
    );
  };
  const line = (x1, y1, x2, y2, stroke = axis, width = 1, dash = '') =>
    out.push(
      `<path d="M${n(x1)} ${n(y1)}L${n(x2)} ${n(y2)}" fill="none" stroke="${stroke}" stroke-width="${width}"${dash ? ` stroke-dasharray="${dash}"` : ''}/>`,
    );
  const rect = (x, y, width, height, fill, radius = 0, edge = false) => {
    if (width < 0 || height < 0) throw new Error(`${title}: negative rectangle size`);
    out.push(
      `<rect x="${n(x)}" y="${n(y)}" width="${n(width)}" height="${n(height)}" rx="${radius}" fill="${fill}"${edge ? ` fill-opacity=".22" stroke="${fill}" stroke-width="1.5"` : ''}/>`,
    );
  };
  const point = (x, y, r, fill, shape = 0, stroke = c.bg.panel, sw = 2) => {
    const mark = [
      `circle cx="${n(x)}" cy="${n(y)}" r="${r}"`,
      `rect x="${n(x - r)}" y="${n(y - r)}" width="${r * 2}" height="${r * 2}" rx="1"`,
      `path d="M${n(x)} ${n(y - r - 1)}l${r + 1} ${r + 1} -${r + 1} ${r + 1} -${r + 1} -${r + 1}Z"`,
    ][shape];
    out.push(`<${mark} fill="${fill}" stroke="${stroke}" stroke-width="${sw}"/>`);
  };
  const column = (x, y, width, base, fill, edge = false) => {
    const r = Math.min(5, width / 6, (base - y) / 2);
    if (r < 0) throw new Error(`${title}: negative column height`);
    out.push(
      `<path d="M${n(x)} ${n(base)}V${n(y + r)}q0 ${-n(r)} ${n(r)} ${-n(r)}h${n(width - 2 * r)}q${n(r)} 0 ${n(r)} ${n(r)}V${n(base)}Z" fill="${fill}"${edge ? ` fill-opacity=".22" stroke="${fill}" stroke-width="1.5"` : ''}/>`,
    );
  };
  const yAxis = (ticks, y, left, end, gap = narrow ? 8 : 12, axisAt = ticks[0]) => {
    for (const v of ticks) {
      line(left, y(v), end, y(v), v === axisAt ? axis : grid);
      text(left - gap, y(v) + 5, v, tick, muted, 400, 'end');
    }
  };
  const whisker = (x1, x2, y, stroke, width, capWidth = 2, capStart = true) => {
    line(x1, y, x2, y, stroke, width);
    for (const cx of capStart ? [x1, x2] : [x2]) line(cx, y - 6, cx, y + 6, stroke, capWidth);
  };
  const tick = narrow ? 13 : 15,
    body = narrow ? 14 : 17;
  const top = narrow ? 84 : 106;
  text(pad, narrow ? 36 : 51, title, narrow ? 22 : 30, ink, 600);
  text(pad, narrow ? 60 : 80, subtitle, body, secondary);

  // The footer stays legible when a chart is shared outside its source page.
  function finish(y, notes = []) {
    const noteSize = narrow ? 13 : 15;
    const height = y + Math.max(1, notes.length) * (noteSize + 5) + (narrow ? 27 : 38);
    line(pad, y, right, y, axis);
    notes.forEach((str, i) => text(pad, y + (narrow ? 24 : 31) + (noteSize + 5) * i, str, noteSize, secondary));
    const logo = narrow ? 0.19 : 0.27;
    out.push(
      `<g transform="translate(${n(right - wordmark.width * logo)} ${n(y + (height - y - wordmark.height * logo) / 2)}) scale(${logo})">`,
      `<path d="${wordmark.ink}" fill="${ink}" fill-rule="evenodd"/>`,
      `<path d="${wordmark.accent}" fill="${c.accent.line}"/></g>`,
    );
    return [
      `<svg xmlns="http://www.w3.org/2000/svg" width="${w}" height="${height}" viewBox="0 0 ${w} ${height}" role="img" aria-labelledby="title desc" font-family="${escape(family)}" style="font-variant-numeric:tabular-nums;max-width:100%;height:auto">`,
      `<title id="title">${escape(title)}</title>`,
      `<desc id="desc">${escape([subtitle, desc, ...notes].join(' '))}</desc>`,
      `<rect x=".5" y=".5" width="${w - 1}" height="${height - 1}" rx="12" fill="${c.bg.panel}" stroke="${c.line.default}"/>`,
      ...out,
      '</svg>',
      '',
    ].join('\n');
  }

  return {
    w,
    pad,
    right,
    top,
    narrow,
    body,
    tick,
    ink,
    secondary,
    muted,
    series,
    labels,
    grid,
    axis,
    context,
    paper: c.bg.panel,
    text,
    line,
    rect,
    point,
    column,
    yAxis,
    whisker,
    finish,
    out,
  };
}
