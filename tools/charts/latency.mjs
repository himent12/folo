import { figure, scale } from './lib.mjs';

function rowsFor(size, narrow, measurements) {
  const folo = narrow ? 'FOLO' : `folo-${size}`, yolo = narrow ? 'YOLO26' : `YOLO26${size}`;
  return [
    [folo, `folo-${size}/rank`, true], [folo + ' + edges', `folo-${size}/edges`, true],
    [yolo + ' NMS', `yolo26${size}/nms`, false], [yolo + ' E2E', `yolo26${size}/e2e`, false],
  ].map(([label, id, own]) => ({ label, own, median: measurements[id].median_ms, p90: measurements[id].p90_ms }));
}

export function latency(opts, { measurements, precision, batch }) {
  const { narrow } = opts;
  const data = [['Nano', 'n'], ['Small', 's']].map(([name, size]) => ({ name, rows: rowsFor(size, narrow, measurements) }));
  const g = figure(opts, {
    title: 'CPU prediction latency',
    subtitle: narrow ? 'ms per image ↓  ·  i7-14700KF  ·  1 thread' : `Milliseconds per image ↓   ·   i7-14700KF   ·   1 thread   ·   ${precision}   ·   Batch ${batch}`,
    desc: data.map(({ name, rows }) => name + ' median and 90th percentile in ms. ' + rows.map((r) => `${r.label} ${r.median.toFixed(2)} and ${r.p90.toFixed(2)}.`).join(' ')).join(' '),
  });
  const { text, line, rect, pad, right, top, tick } = g;
  const left = narrow ? 132 : 219, end = right - (narrow ? 128 : 183), medianCol = right - (narrow ? 56 : 92);
  const row = narrow ? 35 : 40, gap = narrow ? 36 : 42, labels = top + 12, last = labels + row * 8 + gap;
  const step = Math.ceil(Math.max(...data.flatMap((gr) => gr.rows.map((r) => r.p90))) / 20) * 5, x = scale(0, 4 * step, left, end);
  for (let i = 0; i <= 4; i++) {
    if (narrow && i % 2 !== 0) continue;
    const pos = x(i * step);
    line(pos, labels + 13, pos, last + row / 2, i === 0 ? g.axis : g.grid);
    text(pos, labels, i * step, tick, g.muted, 400, 'middle');
  }
  text(medianCol, labels, 'Median', tick, g.secondary, 500, 'end');
  text(right, labels, 'p90', tick, g.secondary, 500, 'end');
  data.forEach(({ name, rows }, k) => {
    const y = labels + k * (4 * row + gap), h = narrow ? 14 : 19;
    if (k) line(pad, y - gap / 2, right, y - gap / 2, g.axis);
    text(pad, y + 5, name, narrow ? 16 : 20, g.ink, 600);
    rows.forEach((r, i) => {
      const cy = y + (i + 1) * row;
      text(pad, cy + 5, r.label, narrow ? 14 : 18, g.ink, 500);
      rect(left, cy - h / 2, x(r.median) - left, h, r.own ? g.series[0] : g.context, 2);
      g.whisker(x(r.median), x(r.p90), cy, g.secondary, 1.5, 2, false);
      text(medianCol, cy + 5, r.median.toFixed(2), narrow ? 15 : 19, g.ink, 600, 'end');
      text(right, cy + 5, r.p90.toFixed(2), narrow ? 15 : 19, g.secondary, 400, 'end');
    });
  });
  return g.finish(last + row, narrow
    ? ['Bar = median. Line ends at p90.', '640 × 640  ·  Batch 1  ·  512 calls per row', 'FP32  ·  FOLO Rust  ·  YOLO26 PyTorch']
    : ['Bars show medians. Lines extend to the 90th percentile.', 'Decoded pixels to host boxes   ·   64 COCO photos   ·   512 calls per row', '640 × 640   ·   FOLO in Rust   ·   Ultralytics in Python with PyTorch']);
}
