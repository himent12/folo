// Comparisons with aligned columns. Scores and runtimes always show their native units.
import { figure, scale } from './lib.mjs';

const timeRatio = ([ours, other], better) => (better === 'lower' ? other / ours : ours / other);
const times = (v) => `${v.toFixed(1)}×`;

const speedLabel = (row) => row.label + (row.yoloTf32 ? '*' : '');

export function speedups(opts, { rows }) {
  const values = rows.map((r) => [r.n, r.s].map((pair) => timeRatio(pair, r.better)));
  const g = figure(opts, {
    title: 'Speed relative to YOLO26',
    subtitle: opts.narrow
      ? 'Original detectors  ·  640 × 640  ·  Nov 2026'
      : 'Original detectors   ·   RTX 4080 SUPER and i7-14700KF   ·   640 × 640   ·   November 2026',
    desc: rows
      .map(
        (r, i) =>
          `${r.label}, batch ${r.batch}, ${r.detail}${r.yoloTf32 ? ' (YOLO26 allowed TF32 convolutions)' : ''}: ${times(values[i][0])} Nano and ${times(values[i][1])} Small.`,
      )
      .join(' '),
  });
  const { pad, right, top, text, line } = g;
  if (opts.narrow) return narrowSpeedups(g, rows, values);
  const step = 44,
    head = top + 20,
    end = head + step * rows.length;
  const x = scale(0, 6, 307, 575);
  for (const v of [1, 2, 3, 4, 5, 6]) {
    line(x(v), head + 14, x(v), end, v === 1 ? g.muted : g.axis, 1, v === 1 ? '' : '3 5');
    text(x(v), head, v + '×', 15, g.muted, 400, 'middle');
  }
  text(pad, head, 'Workload', 16, g.secondary, 500);
  text(282, head, 'Batch', 16, g.secondary, 500, 'end');
  for (const [i, label] of ['Nano', 'Small'].entries()) {
    g.point(615 + i * 85, head - 5, 6, g.series[i], i);
    text(630 + i * 85, head, label, 16, g.labels[i], 500);
  }
  rows.forEach((r, i) => {
    const cy = head + (i + 0.7) * step;
    text(pad, cy + 6, speedLabel(r), 16, g.ink, 500);
    text(282, cy + 6, r.batch, 16, g.secondary, 400, 'end');
    const [a, b] = values[i].map(x);
    line(a, cy, b, cy, g.context, 2);
    for (const [j, v] of values[i].entries()) {
      const shift = Math.abs(a - b) < 15 ? (j ? 6 : -6) : 0;
      g.point(x(v), cy + shift, 6, g.series[j], j, g.paper, 1);
      text(667 + j * 89, cy + 6, times(v), 18, g.labels[j], 600, 'end');
    }
    if ([1, 3, 5, 7].includes(i)) line(pad, cy + step / 2, right, cy + step / 2, g.grid);
  });
  return g.finish(end + 12, [
    '1× = YOLO26 at the same size. Best uses FOLO FP16 and YOLO26 FP32.',
    '* YOLO26 allowed TF32 for convolutions. Batch-one forward used strict FP32.',
    'Latency uses YOLO26 ÷ FOLO. Throughput uses FOLO ÷ YOLO26.',
    'CPU runs used 28 threads for FOLO, 8 for YOLO26n and 20 for YOLO26s.',
  ]);
}

// Put the dots below their workload labels to preserve the same scale on small screens.
function narrowSpeedups(g, rows, values) {
  const { pad, right, top, line, point, text } = g;
  const x = scale(0, 6, pad, 208);
  const header = top + 12;
  for (const v of [1, 3, 6]) {
    text(x(v), header, v + '×', 13, g.muted, 400, 'middle');
  }
  ['Nano', 'Small'].forEach((label, i) => {
    point(245 + i * 78, header - 5, 5, g.series[i], i);
    text(256 + i * 78, header, label, 13, g.labels[i], 600);
  });
  rows.forEach((r, i) => {
    const y = header + 30 + i * 57;
    line(pad, y - 18, right, y - 18, g.grid);
    text(pad, y, speedLabel(r), 14, g.ink, 500);
    text(right, y, 'Batch ' + r.batch, 13, g.secondary, 400, 'end');
    const [a, b] = values[i].map(x);
    line(x(1), y + 8, x(1), y + 28, g.muted);
    line(a, y + 18, b, y + 18, g.context, 2);
    values[i].forEach((v, j) => {
      const dy = Math.abs(a - b) < 12 ? (j ? 5 : -5) : 0;
      point(x(v), y + 18 + dy, 5, g.series[j], j, g.paper, 1);
      text(282 + j * 78, y + 24, times(v), 15, g.labels[j], 600, 'end');
    });
  });
  return g.finish(header + rows.length * 57 + 12, [
    '1× = YOLO26. Higher is faster.',
    'Best = FOLO FP16 vs YOLO26 FP32.',
    '* YOLO26 allowed TF32 convolutions.',
    'CPU threads · FOLO 28, YOLO26n 8, 26s 20.',
    'RTX 4080 SUPER and i7-14700KF',
  ]);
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
    g.line(x(a), y, x(b), y, ink, 4);
    for (const cap of [a, b]) g.line(x(cap), y - 6, x(cap), y + 6, ink, 2);
    g.point(x(mean), y, 5, ink, j, g.paper, 1.5);
  });
}

const seedRange = (range) => range.map((v) => v.toFixed(1)).join('–');

export function transfer(opts, { rows }) {
  const g = figure(opts, {
    title: 'Fine-tuning on small datasets',
    subtitle: opts.narrow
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
  if (opts.narrow) return narrowTransfer(g, rows);
  const header = top + 18;
  text(pad, header, 'Dataset', 16, g.secondary, 500);
  text(270, header, 'Mean and range', 16, g.secondary, 500);
  ['folo-s', 'YOLO26s'].forEach((label, i) => {
    g.point(493 + i * 135, header - 5, 6, i ? g.context : g.series[0], i);
    text(508 + i * 135, header, label, 17, i ? g.ink : g.labels[0], 600);
  });
  rows.forEach((r, i) => {
    const cy = header + 60 + i * 92;
    line(pad, cy - 44, right, cy - 44, g.axis);
    text(pad, cy - 2, r.label, 17, g.ink, 500);
    text(pad, cy + 20, `${r.train} training images`, 15, g.secondary);
    intervalPlot(g, r, cy - 19, 260, 444, 22);
    r.values.forEach((v, j) => {
      const cx = 532 + j * 146;
      text(cx, cy, v.toFixed(2), 21, j ? g.ink : g.labels[0], 600, 'middle');
      text(cx, cy + 23, seedRange(r.ranges[j]), 15, g.secondary, 400, 'middle');
    });
  });
  return g.finish(header + rows.length * 92 + 17, [
    'Each row spans 10 AP points. Lines show the lowest and highest of three seeds.',
    'FOLO started from folo-s-coco on an RTX 4080 SUPER in December 2026.',
    'YOLO26s uses archived A40 measurements from November 2026.',
  ]);
}

function narrowTransfer(g, rows) {
  const { pad, right, top, line, text } = g;
  const height = 120;
  text(pad, top + 8, 'Dataset', 13, g.secondary, 500);
  text(266, top + 8, 'Mean', 13, g.secondary, 500, 'end');
  text(right, top + 8, 'Seed range', 13, g.secondary, 500, 'end');
  rows.forEach((r, i) => {
    const y = top + 45 + i * height;
    line(pad, y - 21, right, y - 21, g.axis);
    text(pad, y, r.label, 15, g.ink, 600);
    text(right, y, r.train + ' images', 13, g.secondary, 400, 'end');
    intervalPlot(g, r, y + 24, 112, 202, 26);
    r.values.forEach((v, j) => {
      const ink = j ? g.ink : g.labels[0];
      const ty = y + 29 + j * 26;
      text(pad, ty, j ? 'YOLO26s' : 'folo-s', 14, ink, 500);
      text(266, ty, v.toFixed(2), 16, ink, 600, 'end');
      text(right, ty, seedRange(r.ranges[j]), 15, g.secondary, 400, 'end');
    });
  });
  return g.finish(top + rows.length * height + 24, [
    '10 AP points per row · Min to max',
    'folo-s-coco · RTX 4080 SUPER · Dec 2026',
    'YOLO26s · Archived A40 runs · Nov 2026',
  ]);
}

export function trainingCosts(opts, { throughput, memory }) {
  const rows = [...throughput, ...memory];
  const g = figure(opts, {
    title: opts.narrow ? 'Training speed and memory' : 'Nano training speed and memory',
    subtitle: opts.narrow
      ? 'Original Nano  ·  RTX 4080 SUPER  ·  Batch 16'
      : 'Original detectors   ·   RTX 4080 SUPER   ·   Batch 16   ·   640 × 640   ·   November 2026',
    desc: rows
      .map((r, i) => `${r.label}: ${r.values.join(' vs ')} ${i < throughput.length ? 'images/s' : 'MiB'}.`)
      .join(' '),
  });
  const { pad, right, top, line, text } = g;
  if (opts.narrow) return narrowCosts(g, throughput, memory);
  text(pad, top + 12, 'Workload', 16, g.secondary, 500);
  ['folo-n', 'YOLO26n'].forEach((s, i) => {
    g.rect(438 + i * 121, top, 13, 13, i ? g.context : g.series[0], 2);
    text(458 + i * 121, top + 12, s, 16, i ? g.ink : g.labels[0], 600);
  });
  text(right, top + 12, 'vs. YOLO26', 16, g.secondary, 500, 'end');
  rows.forEach((r, i) => {
    const rate = i < throughput.length;
    const y = top + 91 + i * 56 + (rate ? 0 : 53);
    const len = scale(0, rate ? 650 : 5000, 0, 205);
    if (i === 0 || i === throughput.length) {
      line(pad, y - 64, right, y - 64, g.axis);
      text(pad, y - 35, rate ? 'Throughput · images/s ↑' : 'Peak live tensors · MiB ↓', 16, g.secondary, 500);
    }
    text(pad, y + 6, r.label.replace('f32', 'FP32'), 16, g.ink, 500);
    r.values.forEach((v, j) => {
      g.rect(207, y + (j ? 2 : -13), len(v), 11, j ? g.context : g.series[0], 2);
      text(504 + j * 131, y + 6, v.toLocaleString('en-US'), 18, j ? g.ink : g.labels[0], 600, 'end');
    });
    const [a, b] = r.values;
    text(
      right,
      y + 6,
      rate ? times(a / b) : `${Math.round((1 - a / b) * 100)}% less`,
      17,
      g.secondary,
      500,
      'end',
    );
  });
  return g.finish(top + 115 + rows.length * 56, [
    'Whole-trainer runs include the data loader, mosaic augmentation and eight workers.',
    'Memory counts live tensors during a training step. Both allocators reserve more.',
    'YOLO26 could use TF32 for FP32 training.',
  ]);
}

function narrowCosts(g, throughput, memory) {
  const { pad, right, top, text, line, rect } = g;
  ['folo-n', 'YOLO26n'].forEach((label, i) => {
    rect(pad + i * 123, top - 6, 12, 12, i ? g.context : g.series[0], 2);
    text(pad + i * 123 + 19, top + 5, label, 14, i ? g.ink : g.labels[0], 600);
  });
  [...throughput, ...memory].forEach((r, i) => {
    const rate = i < throughput.length;
    const y = top + 65 + i * 75 + (rate ? 0 : 40);
    const len = scale(0, rate ? 650 : 5000, 0, 222);
    if (i === 0 || i === throughput.length) {
      line(pad, y - 44, right, y - 44, g.axis);
      text(pad, y - 22, rate ? 'Throughput · images/s ↑' : 'Peak live tensors · MiB ↓', 14, g.secondary, 500);
    }
    text(pad, y, r.label.replace('f32', 'FP32'), 14, g.ink, 500);
    r.values.forEach((v, j) => {
      rect(pad, y + 10 + j * 21, len(v), 11, j ? g.context : g.series[0], 2);
      text(right, y + 21 + j * 21, v.toLocaleString('en-US'), 14, j ? g.ink : g.labels[0], 600, 'end');
    });
  });
  return g.finish(top + 95 + (throughput.length + memory.length) * 75, [
    '640 × 640  ·  November 2026',
    'Trainer includes loading and mosaic.',
    'YOLO26 could use TF32 in FP32 runs.',
  ]);
}
