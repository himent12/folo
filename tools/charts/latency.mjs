import { figure, scale } from './lib.mjs';

const groups = [
  ['Nano', 'n'],
  ['Small', 's'],
];

function rowsFor(size, narrow, measurements) {
  const folo = narrow ? 'FOLO' : `folo-${size}`;
  const yolo = narrow ? 'YOLO26' : `YOLO26${size}`;
  return [
    [folo, 'folo-' + size + '/rank', true],
    [folo + ' + edges', 'folo-' + size + '/edges', true],
    [yolo + ' NMS', 'yolo26' + size + '/nms', false],
    [yolo + ' E2E', 'yolo26' + size + '/e2e', false],
  ].map(([label, id, own]) => {
    const { median_ms: median, p90_ms: p90 } = measurements[id];
    return { label, own, median, p90 };
  });
}

export function latency(opts, { measurements, precision, batch }) {
  const { narrow } = opts;
  const data = groups.map(([name, size]) => ({ name, rows: rowsFor(size, narrow, measurements) }));
  const desc = data
    .map(
      ({ name, rows }) =>
        name +
        ' median and 90th percentile in ms. ' +
        rows.map((r) => `${r.label} ${r.median.toFixed(2)} and ${r.p90.toFixed(2)}.`).join(' '),
    )
    .join(' ');
  const g = figure(opts, {
    title: 'CPU prediction latency',
    subtitle: narrow
      ? `ms per image ↓  ·  i7-14700KF  ·  1 thread`
      : `Milliseconds per image ↓   ·   i7-14700KF   ·   1 thread   ·   ${precision}   ·   Batch ${batch}`,
    desc,
  });
  const { text, line, rect, pad, right, top, tick } = g;
  const left = narrow ? 132 : 219,
    end = right - (narrow ? 116 : 183);
  const medianCol = right - (narrow ? 56 : 92);
  const row = narrow ? 35 : 40,
    gap = narrow ? 36 : 42;
  const labels = top + 12;
  const last = labels + row * 8 + gap;
  const step = Math.ceil(Math.max(...data.flatMap((group) => group.rows.map((r) => r.p90))) / 20) * 5;
  const x = scale(0, 4 * step, left, end);
  for (let i = 0; i <= 4; i++) {
    if (narrow && i % 2 !== 0) continue;
    const pos = x(i * step);
    line(pos, labels + 13, pos, last + row / 2, i === 0 ? g.axis : g.grid);
    text(pos, labels, i * step, tick, g.muted, 400, 'middle');
  }
  text(medianCol, labels, 'Median', tick, g.secondary, 500, 'end');
  text(right, labels, 'p90', tick, g.secondary, 500, 'end');
  data.forEach(({ name, rows }, k) => {
    const y = labels + k * (4 * row + gap);
    if (k) line(pad, y - gap / 2, right, y - gap / 2, g.axis);
    text(pad, y + 5, name, narrow ? 16 : 20, g.ink, 600);
    rows.forEach((r, i) => {
      const cy = y + i * row,
        fill = r.own ? g.series[0] : g.context;
      const height = narrow ? 14 : 19;
      text(pad, cy + row + 5, r.label, narrow ? 14 : 18, g.ink, 500);
      rect(left, cy + row - height / 2, x(r.median) - left, height, fill, 2);
      line(x(r.median), cy + row, x(r.p90), cy + row, g.secondary, 1.5);
      line(x(r.p90), cy + row - 6, x(r.p90), cy + row + 6, g.secondary, 2);
      text(medianCol, cy + row + 5, r.median.toFixed(2), narrow ? 15 : 19, g.ink, 600, 'end');
      text(right, cy + row + 5, r.p90.toFixed(2), narrow ? 15 : 19, g.secondary, 400, 'end');
    });
  });
  return g.finish(
    last + row,
    narrow
      ? [
          'Bar = median. Line ends at p90.',
          '640 × 640  ·  Batch 1  ·  512 calls per row',
          'FP32  ·  FOLO Rust  ·  YOLO26 PyTorch',
        ]
      : [
          'Bars show medians. Lines extend to the 90th percentile.',
          'Decoded pixels to host boxes   ·   64 COCO photos   ·   512 calls per row',
          '640 × 640   ·   FOLO in Rust   ·   Ultralytics in Python with PyTorch',
        ],
  );
}
