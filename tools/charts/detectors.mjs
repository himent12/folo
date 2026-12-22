import { figure, scale } from './lib.mjs';

const score = (r) => (r.edges ?? r.e2e)[0].toFixed(2);
const mb = (row) => (row.bytes / 1e6).toFixed(2);
const name = (row) => (row.edges ? row.model + ' + edges' : row.model.replace('yolo', 'YOLO') + ' E2E');

export function downloads(opts, { rows }) {
  const tiny = opts.narrow;
  const g = figure(opts, {
    title: 'Accuracy vs. download size',
    subtitle: tiny
      ? 'COCO val2017  ·  5,000 images  ·  640 × 640'
      : 'COCO val2017   ·   5,000 images   ·   One pass at 640 × 640   ·   FP32',
    desc: rows.map((r) => `${name(r)} scores ${score(r)} AP at ${mb(r)} MB.`).join(' '),
  });
  const { text, line, point, pad, right, tick, body } = g;
  const left = pad + (tiny ? 25 : 36),
    end = right - (tiny ? 4 : 12);
  const top = g.top + 38,
    bottom = top + (tiny ? 240 : 266);
  const x = scale(0, 22, left, end),
    y = scale(36, 50, bottom, top);
  text(pad, g.top + 9, 'AP ↑', tick, g.secondary, 500);
  for (let v = 36; v <= 50; v += 2) {
    line(left, y(v), end, y(v), v === 36 ? g.axis : g.grid);
    text(left - (tiny ? 8 : 14), y(v) + 5, v, tick, g.muted, 400, 'end');
  }
  for (const v of [0, 5, 10, 15, 20]) {
    line(x(v), top, x(v), bottom, g.grid, 1, '3 5');
    text(x(v), bottom + 23, v, tick, g.muted, 400, 'middle');
  }
  text((left + end) / 2, bottom + 51, 'Download size (MB)', body, g.secondary, 500, 'middle');
  for (const r of rows) {
    const px = x(r.bytes / 1e6),
      py = y(Number(score(r))),
      folo = !!r.edges;
    const small = r.model.endsWith('s');
    const dx = !folo && small ? -18 : 18;
    // Nano's two scores differ by just 0.08 AP. Put the labels on opposite sides of the marks.
    const dy = folo ? (small ? -6 : tiny ? 36 : 42) : tiny ? -18 : -17;
    const anchor = dx < 0 ? 'end' : 'start';
    const shade = folo ? g.labels[0] : g.ink;
    if (folo && !small) line(px + 4, py + 7, px + 13, py + dy - 6, g.series[0], 1.5);
    point(px, py, tiny ? 7 : 9, folo ? g.series[0] : g.context, folo ? 0 : 1);
    text(px + dx, py + dy, name(r), tiny ? 16 : 21, shade, 600, anchor, true);
    text(
      px + dx,
      py + dy + (tiny ? 20 : 24),
      `${score(r)} AP · ${mb(r)} MB`,
      tiny ? 15 : 17,
      g.secondary,
      400,
      anchor,
      true,
    );
  }
  return g.finish(
    bottom + 74,
    tiny
      ? [
          'FOLO v2 with optional edge refinement',
          'YOLO26’s default end-to-end head',
          'Training data and budgets differed.',
        ]
      : [
          'FOLO v2 with optional edge refinement   ·   YOLO26 default end-to-end (E2E)',
          'File sizes include packaging. Both FOLO models expand in memory.',
          'FOLO trained on COCO alone. YOLO26 used Objects365 pretraining.',
        ],
  );
}
