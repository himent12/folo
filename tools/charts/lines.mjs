import { figure, n, scale } from './lib.mjs';

// Preserve equal distances between epochs and between successive horizon doublings.
function curves(opts, spec) {
  const g = figure(opts, spec);
  const { narrow, pad, right, body, tick, text, point, line } = g;
  const { series, ticks, xTicks, xTitle, xValues, format } = spec;
  const left = pad + (narrow ? 36 : 43),
    end = right - (narrow ? 80 : 127);
  const top = g.top + (xValues ? 31 : 15),
    base = top + (narrow ? 188 : 245);
  const px = scale(0, xValues ? Math.log2(xTicks.at(-1)) : spec.xMax, left + (xValues ? 24 : 0), end);
  const x = (v) => px(xValues ? Math.log2(v) : v);
  const y = scale(ticks[0], spec.yMax ?? ticks.at(-1), base, top);
  for (const v of ticks) {
    line(left, y(v), end, y(v), v !== ticks[0] ? g.grid : g.axis);
    text(left - (narrow ? 8 : 12), y(v) + 5, v, tick, g.muted, 400, 'end');
  }
  for (const v of xTicks) {
    line(x(v), base, x(v), base + 5);
    text(x(v), base + 24, v, tick, g.muted, 400, 'middle');
  }
  text((left + end) / 2, base + 53, xTitle, body, g.secondary, 500, 'middle');
  series.forEach((s, i) => {
    if (!s.values.length || (xValues && xValues.length !== s.values.length)) throw new Error('Missing samples');
    const coords = s.values.map((v, j) => [x(xValues ? xValues[j] : j + 1), y(v)]);
    const d = coords.map(([a, b], j) => `${j ? 'L' : 'M'}${n(a)} ${n(b)}`).join('');
    const dash = ['', '10 5', '3 5'][i],
      ink = g.labels[i];
    g.out.push(
      `<path d="${d}" fill="none" stroke="${ink}" stroke-width="${narrow ? 2.5 : 3}" stroke-linecap="round" stroke-linejoin="round"${dash ? ` stroke-dasharray="${dash}"` : ''}/>`,
    );
    for (const [px, py] of xValues ? coords : coords.slice(-1)) {
      point(px, py, narrow ? 3.5 : 4, ink, i, g.paper, 1.5);
    }
    if (xValues) {
      for (const [j, [tx, ty]] of coords.slice(0, -1).entries()) {
        const dx = j === 3 ? (i ? -13 : 14) : j === 2 && i ? -9 : 0;
        text(
          tx + dx,
          ty + (i ? (narrow ? 23 : 27) : -14),
          format(s.values[j]),
          narrow ? 12 : 15,
          ink,
          500,
          'middle',
          true,
        );
      }
    }
    const [px, py] = coords.at(-1);
    const shift = s.offset ?? 0,
      ly = py + shift;
    const lx = end + (narrow ? 11 : 18);
    if (shift) line(px + 5, py, end + 3, ly, ink, 1.25);
    text(lx, ly - 6, s.short ?? s.label, body, ink, 600);
    text(lx, ly + (narrow ? 18 : 24), format(s.values.at(-1)), narrow ? 16 : 21, g.ink, 600);
  });
  return g.finish(base + 75, spec.notes);
}

export function forecast(opts, { horizons, series }) {
  const format = (v) => v.toFixed(4);
  return curves(opts, {
    title: 'Forecast accuracy by horizon',
    subtitle: opts.narrow
      ? 'mAP@0.50 ↑  ·  folo-omni-n  ·  64 × 64'
      : 'mAP@0.50 ↑   ·   folo-omni-n   ·   64 × 64   ·   24 test episodes per environment',
    desc:
      `Steps ahead: ${horizons.join(', ')}. ` +
      series.map((s) => `${s.label}: ${s.values.map(format).join(', ')}.`).join(' '),
    series,
    format,
    xTitle: 'Steps ahead (doubling)',
    xTicks: horizons,
    xValues: horizons,
    ticks: [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1],
    notes: opts.narrow
      ? ['24 test episodes per environment', 'Simulator actions supplied at each step.']
      : [
          'The model receives the simulator’s actions one step at a time.',
          'Each marker shows a measured forecast horizon.',
        ],
  });
}

export function training(opts, { series }) {
  const format = (v) => v.toFixed(3);
  const [nano, small, paused] = series;
  return curves(opts, {
    title: 'COCO training from scratch',
    subtitle: opts.narrow
      ? 'Validation mAP@0.50–0.95 ↑  ·  640 × 640'
      : 'Validation mAP@0.50–0.95 ↑   ·   640 × 640   ·   Original training runs',
    desc: series.map((s) => `${s.label} ends at ${format(s.values.at(-1))}.`).join(' '),
    series: [
      { ...nano, offset: 57 },
      { ...small, offset: -8 },
      { ...paused, offset: -2 },
    ],
    format,
    xTitle: 'Epoch',
    xTicks: [0, 10, 20, 30, 40, 50, 60],
    xMax: 64,
    ticks: [0, 0.1, 0.2, 0.3, 0.4],
    yMax: 0.45,
    notes: opts.narrow
      ? ['The second Nano run paused at epoch 62.', 'All three runs predate models-v2.']
      : [
          'Trainer validation after each epoch. The second Nano run paused at epoch 62.',
          'These runs predate the models-v2 release.',
        ],
  });
}
