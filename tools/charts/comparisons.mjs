// Comparisons with aligned columns. Scores and runtimes always show their native units.
import { figure, scale } from './lib.mjs';

const timeRatio = ([ours, other], better) => (better === 'lower' ? other / ours : ours / other);
const times = (v) => `${v.toFixed(1)}×`;

const speedLabel = (row) => row.label + (row.yoloTf32 ? '*' : '');

export function speedups(opts, { rows }) {
  const { narrow } = opts;
  const values = rows.map((r) => [r.n, r.s].map((pair) => timeRatio(pair, r.better)));
  const g = figure(opts, {
    title: 'Speed relative to YOLO26',
    subtitle: narrow
      ? 'Original detectors  ·  640 × 640  ·  Nov 2026'
      : 'Original detectors   ·   RTX 4080 SUPER and i7-14700KF   ·   640 × 640   ·   November 2026',
    desc: rows
      .map(
        (r, i) =>
          `${r.label}, batch ${r.batch}, ${r.detail}${r.yoloTf32 ? ' (YOLO26 allowed TF32 convolutions)' : ''}: ${times(values[i][0])} Nano and ${times(values[i][1])} Small.`,
      )
      .join(' '),
  });
  const { pad, right, top, text, line, point } = g;
  const step = narrow ? 57 : 44,
    head = top + (narrow ? 12 : 20),
    end = head + step * rows.length;
  const x = scale(0, 6, narrow ? pad : 307, narrow ? 208 : 575);
  for (const v of narrow ? [1, 3, 6] : [1, 2, 3, 4, 5, 6]) {
    if (!narrow) line(x(v), head + 14, x(v), end, v === 1 ? g.muted : g.axis, 1, v === 1 ? '' : '3 5');
    text(x(v), head, v + '×', narrow ? 13 : 15, g.muted, 400, 'middle');
  }
  if (!narrow) {
    text(pad, head, 'Workload', 16, g.secondary, 500);
    text(282, head, 'Batch', 16, g.secondary, 500, 'end');
  }
  ['Nano', 'Small'].forEach((label, i) => {
    const px = (narrow ? 245 : 615) + i * (narrow ? 78 : 85);
    point(px, head - 5, narrow ? 5 : 6, g.series[i], i);
    text(px + (narrow ? 11 : 15), head, label, narrow ? 13 : 16, g.labels[i], narrow ? 600 : 500);
  });
  rows.forEach((r, i) => {
    const y = narrow ? head + 30 + i * step : head + (i + 0.7) * step;
    const cy = narrow ? y + 18 : y;
    if (narrow) line(pad, y - 18, right, y - 18, g.grid);
    text(pad, narrow ? y : y + 6, speedLabel(r), narrow ? 14 : 16, g.ink, 500);
    text(narrow ? right : 282, narrow ? y : y + 6, narrow ? 'Batch ' + r.batch : r.batch, narrow ? 13 : 16, g.secondary, 400, 'end');
    const [a, b] = values[i].map(x);
    if (narrow) line(x(1), y + 8, x(1), y + 28, g.muted);
    line(a, cy, b, cy, g.context, 2);
    values[i].forEach((v, j) => {
      const shift = Math.abs(a - b) < (narrow ? 12 : 15) ? (j ? (narrow ? 5 : 6) : narrow ? -5 : -6) : 0;
      point(x(v), cy + shift, narrow ? 5 : 6, g.series[j], j, g.paper, 1);
      text((narrow ? 282 : 667) + j * (narrow ? 78 : 89), cy + 6, times(v), narrow ? 15 : 18, g.labels[j], 600, 'end');
    });
    if (!narrow && [1, 3, 5, 7].includes(i)) line(pad, y + step / 2, right, y + step / 2, g.grid);
  });
  return g.finish(
    end + 12,
    narrow
      ? [
          '1× = YOLO26. Higher is faster.',
          'Best = FOLO FP16 vs YOLO26 FP32.',
          '* YOLO26 allowed TF32 convolutions.',
          'CPU threads · FOLO 28, YOLO26n 8, 26s 20.',
          'RTX 4080 SUPER and i7-14700KF',
        ]
      : [
          '1× = YOLO26 at the same size. Best uses FOLO FP16 and YOLO26 FP32.',
          '* YOLO26 allowed TF32 for convolutions. Batch-one forward used strict FP32.',
          'Latency uses YOLO26 ÷ FOLO. Throughput uses FOLO ÷ YOLO26.',
          'CPU runs used 28 threads for FOLO, 8 for YOLO26n and 20 for YOLO26s.',
        ],
  );
}

// Ten points per row, centered around the two means and bounded above by 100 AP.
function intervalPlot(g, row, origin, start, end, step) {
  const low = Math.min(90, Math.floor((row.values[0] + row.values[1]) / 2) - 5);
  const x = scale(low, low + 10, start, end);
  for (const v of [low, low + 5, low + 10]) {
    g.line(x(v), origin - 8, x(v), origin + step + 8, g.axis);
    g.text(x(v), origin + step + 28, v, g.narrow ? 12 : 14, g.muted, 400, 'middle');
  }
  row.values.forEach((mean, j) => {
    const [a, b] = row.ranges[j];
    if (mean < a || mean > b || a < low || b > low + 10) throw new Error('Check seed ranges and scale');
    const y = origin + j * step;
    const ink = j ? g.context : g.series[0];
    g.whisker(x(a), x(b), y, ink, 4, 2);
    g.point(x(mean), y, 5, ink, j, g.paper, 1.5);
  });
}

const seedRange = (range) => range.map((v) => v.toFixed(1)).join('–');

export function transfer(opts, { rows }) {
  const { narrow } = opts;
  const g = figure(opts, {
    title: 'Fine-tuning on small datasets',
    subtitle: narrow
      ? 'Mean AP ↑  ·  Three seeds  ·  100 epochs  ·  640 px'
      : 'Mean AP ↑   ·   Three seeds   ·   100 epochs   ·   640 × 640',
    desc: rows
      .map(
        (r) =>
          `${r.label}: ${r.values.map((v, i) => `${v.toFixed(2)} (${seedRange(r.ranges[i])})`).join(' vs ')}.`,
      )
      .join(' '),
  });
  const { pad, right, top, text, line } = g;
  const header = top + (narrow ? 8 : 18);
  text(pad, header, 'Dataset', narrow ? 13 : 16, g.secondary, 500);
  if (narrow) {
    text(266, header, 'Mean', 13, g.secondary, 500, 'end');
    text(right, header, 'Seed range', 13, g.secondary, 500, 'end');
  } else {
    text(270, header, 'Mean and range', 16, g.secondary, 500);
    ['folo-s', 'YOLO26s'].forEach((label, i) => {
      g.point(493 + i * 135, header - 5, 6, i ? g.context : g.series[0], i);
      text(508 + i * 135, header, label, 17, i ? g.ink : g.labels[0], 600);
    });
  }
  const rowH = narrow ? 120 : 92;
  rows.forEach((r, i) => {
    const y = (narrow ? top + 45 : header + 60) + i * rowH;
    line(pad, y - (narrow ? 21 : 44), right, y - (narrow ? 21 : 44), g.axis);
    text(pad, narrow ? y : y - 2, r.label, narrow ? 15 : 17, g.ink, narrow ? 600 : 500);
    text(
      narrow ? right : pad,
      narrow ? y : y + 20,
      `${r.train} ${narrow ? 'images' : 'training images'}`,
      narrow ? 13 : 15,
      g.secondary,
      400,
      narrow ? 'end' : 'start',
    );
    intervalPlot(g, r, y + (narrow ? 24 : -19), narrow ? 112 : 260, narrow ? 202 : 444, narrow ? 26 : 22);
    r.values.forEach((v, j) => {
      const ink = j ? g.ink : g.labels[0];
      if (narrow) {
        const ty = y + 29 + j * 26;
        text(pad, ty, j ? 'YOLO26s' : 'folo-s', 14, ink, 500);
        text(266, ty, v.toFixed(2), 16, ink, 600, 'end');
        text(right, ty, seedRange(r.ranges[j]), 15, g.secondary, 400, 'end');
      } else {
        const cx = 532 + j * 146;
        text(cx, y, v.toFixed(2), 21, ink, 600, 'middle');
        text(cx, y + 23, seedRange(r.ranges[j]), 15, g.secondary, 400, 'middle');
      }
    });
  });
  return g.finish(
    (narrow ? top + 24 : header + 17) + rows.length * rowH,
    narrow
      ? [
          '10 AP points per row · Min to max',
          'folo-s-coco · RTX 4080 SUPER · Dec 2026',
          'YOLO26s · Archived A40 runs · Nov 2026',
        ]
      : [
          'Each row spans 10 AP points. Lines show the lowest and highest of three seeds.',
          'FOLO started from folo-s-coco on an RTX 4080 SUPER in December 2026.',
          'YOLO26s uses archived A40 measurements from November 2026.',
        ],
  );
}

export function trainingCosts(opts, { throughput, memory }) {
  const { narrow } = opts;
  const rows = [...throughput, ...memory];
  const g = figure(opts, {
    title: narrow ? 'Training speed and memory' : 'Nano training speed and memory',
    subtitle: narrow
      ? 'Original Nano  ·  RTX 4080 SUPER  ·  Batch 16'
      : 'Original detectors   ·   RTX 4080 SUPER   ·   Batch 16   ·   640 × 640   ·   November 2026',
    desc: rows
      .map((r, i) => `${r.label}: ${r.values.join(' vs ')} ${i < throughput.length ? 'images/s' : 'MiB'}.`)
      .join(' '),
  });
  const { pad, right, top, line, rect, text } = g;
  if (!narrow) text(pad, top + 12, 'Workload', 16, g.secondary, 500);
  ['folo-n', 'YOLO26n'].forEach((label, i) => {
    const lx = (narrow ? pad : 438) + i * (narrow ? 123 : 121);
    const sz = narrow ? 12 : 13;
    rect(lx, narrow ? top - 6 : top, sz, sz, i ? g.context : g.series[0], 2);
    text(lx + (narrow ? 19 : 20), top + (narrow ? 5 : 12), label, narrow ? 14 : 16, i ? g.ink : g.labels[0], 600);
  });
  if (!narrow) text(right, top + 12, 'vs. YOLO26', 16, g.secondary, 500, 'end');
  const rowStep = narrow ? 75 : 56;
  rows.forEach((r, i) => {
    const rate = i < throughput.length;
    const y = top + (narrow ? 65 : 91) + i * rowStep + (rate ? 0 : narrow ? 40 : 53);
    const len = scale(0, rate ? 650 : 5000, 0, narrow ? 222 : 205);
    if (i === 0 || i === throughput.length) {
      line(pad, y - (narrow ? 44 : 64), right, y - (narrow ? 44 : 64), g.axis);
      text(pad, y - (narrow ? 22 : 35), rate ? 'Throughput · images/s ↑' : 'Peak live tensors · MiB ↓', narrow ? 14 : 16, g.secondary, 500);
    }
    text(pad, narrow ? y : y + 6, r.label.replace('f32', 'FP32'), narrow ? 14 : 16, g.ink, 500);
    r.values.forEach((v, j) => {
      rect(narrow ? pad : 207, narrow ? y + 10 + j * 21 : y + (j ? 2 : -13), len(v), 11, j ? g.context : g.series[0], 2);
      text(
        narrow ? right : 504 + j * 131,
        narrow ? y + 21 + j * 21 : y + 6,
        v.toLocaleString('en-US'),
        narrow ? 14 : 18,
        j ? g.ink : g.labels[0],
        600,
        'end',
      );
    });
    if (!narrow) {
      const [a, b] = r.values;
      text(right, y + 6, rate ? times(a / b) : `${Math.round((1 - a / b) * 100)}% less`, 17, g.secondary, 500, 'end');
    }
  });
  return g.finish(
    top + (narrow ? 95 : 115) + rows.length * rowStep,
    narrow
      ? [
          '640 × 640  ·  November 2026',
          'Trainer includes loading and mosaic.',
          'YOLO26 could use TF32 in FP32 runs.',
        ]
      : [
          'Whole-trainer runs include the data loader, mosaic augmentation and eight workers.',
          'Memory counts live tensors during a training step. Both allocators reserve more.',
          'YOLO26 could use TF32 for FP32 training.',
        ],
  );
}
