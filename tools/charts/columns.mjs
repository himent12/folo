import { figure, scale } from './lib.mjs';

// One common zero baseline across all groups. The labels carry the exact values.
export function columns(opts, spec) {
  const g = figure(opts, spec);
  const { text, line, pad, right, tick, narrow } = g;
  const { groups, series, ticks, format } = spec;
  const left = pad + (narrow ? 32 : 45),
    end = right;
  const top = g.top + 48,
    base = top + (narrow ? 177 : 242);
  const y = scale(0, ticks.at(-1), base, top);
  const band = (end - left) / groups.length;
  const width = band / (series.length + (narrow ? 0.6 : 1.05)),
    gap = narrow ? 4 : 7;
  const key = (s) =>
    ({ main: g.series[0], reference: g.context, extra: 'url(#extra)', second: g.series[1] })[
      s.kind
    ];
  if (series.some((s) => s.kind === 'extra'))
    g.out.push(
      `<defs><pattern id="extra" patternUnits="userSpaceOnUse" width="6" height="6" patternTransform="rotate(35)"><rect width="6" height="6" fill="${g.series[0]}"/><path d="M0 0V6" stroke="${g.paper}" stroke-opacity=".6" stroke-width="3"/></pattern></defs>`,
    );
  // Neighboring AP values do not fit reliably above vertical bars on a phone.
  if (narrow && series.length > 2) return narrowGroups(g, spec, key);
  series.forEach((s, i) => {
    const perRow = narrow ? 2 : series.length;
    const x = pad + ((i % perRow) * (right - pad)) / (series.length === 2 && !narrow ? 5 : perRow);
    const ky = g.top + Math.floor(i / perRow) * 25;
    if (s.outline) g.column(x, ky - 9, 14, ky + 5, key(s), true);
    else g.rect(x, ky - 9, 14, 14, key(s), 2);
    text(x + 21, ky + 3, s.label, narrow ? 13 : 16, g.ink, 500);
  });
  for (const v of ticks) {
    line(left, y(v), end, y(v), v === 0 ? g.axis : g.grid);
    text(left - (narrow ? 7 : 12), y(v) + 5, v, tick, g.muted, 400, 'end');
  }
  groups.forEach((group, i) => {
    const mid = left + (i + 0.5) * band;
    if (group.values.length !== series.length) throw new Error('Missing column');
    group.values.forEach((v, j) => {
      const x = mid + (j - (series.length - 1) / 2) * width;
      g.column(x - (width - gap) / 2, y(v), width - gap, base, key(series[j]), series[j].outline);
      text(x, y(v) - (narrow ? 7 : 10), format(v), narrow ? 12 : 18, g.ink, 600, 'middle');
    });
    text(mid, base + (narrow ? 27 : 33), group.label, narrow ? 16 : 20, g.ink, 600, 'middle');
    if (group.detail) text(mid, base + (narrow ? 46 : 57), group.detail, tick, g.secondary, 400, 'middle');
  });
  return g.finish(base + (groups[0].detail ? (narrow ? 68 : 83) : narrow ? 49 : 60), spec.notes);
}

function narrowGroups(g, { groups, series, ticks, format, notes }, key) {
  const { text, line, rect, right, pad } = g;
  const left = pad + 132;
  const x = scale(0, ticks.at(-1), left, right - 56);
  let y = g.top + 13;
  for (const group of groups) {
    if (group.values.length !== series.length) throw new Error('Missing bar');
    text(pad, y, group.label, 17, g.ink, 600);
    for (const v of ticks) {
      text(x(v), y, v, g.tick, g.muted, 400, 'middle');
      line(x(v), y + 12, x(v), y + 12 + series.length * 31, v === 0 ? g.axis : g.grid);
    }
    series.forEach((s, i) => {
      const value = group.values[i];
      const mid = y + 27 + i * 31;
      const width = x(value) - left;
      text(pad, mid + 5, s.label, 13, g.ink, 500);
      rect(left, mid - 8, width, 16, key(s), 2, s.outline);
      text(right, mid + 5, format(value), 14, g.ink, 600, 'end');
    });
    y += 49 + series.length * 31;
    if (group.detail) {
      text(pad, y - 11, group.detail, 14, g.secondary, 500);
      y += 27;
    }
  }
  return g.finish(y - 19, notes);
}

export function release(opts, { rows }) {
  const groups = ['Nano', 'Small'].map((label, i) => {
    const folo = rows[2 * i],
      yolo = rows[2 * i + 1];
    const delta = folo.edges[0] - yolo.e2e[0];
    const gap = (delta > 0 ? '+' : delta < 0 ? '−' : '') + Math.abs(delta).toFixed(2);
    return {
      label,
      values: [folo.previous, folo.rank[0], folo.edges[0], yolo.e2e[0], yolo.nms[0]],
      detail: `v2 + edges vs. YOLO26 E2E   ${gap} AP`,
    };
  });
  return columns(opts, {
    title: 'COCO detection accuracy',
    subtitle: opts.narrow
      ? 'AP ↑  ·  5,000 images  ·  640 × 640'
      : 'Average precision (AP) ↑   ·   5,000 val2017 images   ·   One pass at 640 × 640',
    desc: groups
      .map(
        (g) =>
          `${g.label} AP for prior FOLO, v2, v2 with edges, YOLO26 end-to-end and YOLO26 NMS in order — ${g.values.map((v) => v.toFixed(2)).join(', ')}.`,
      )
      .join(' '),
    groups,
    series: [
      { label: 'Prior FOLO', kind: 'main', outline: true },
      { label: 'FOLO v2', kind: 'main' },
      { label: 'v2 + edges', kind: 'extra' },
      { label: 'YOLO26 E2E', kind: 'reference' },
      { label: 'YOLO26 NMS', kind: 'reference', outline: true },
    ],
    ticks: [0, 10, 20, 30, 40, 50],
    format: (v) => v.toFixed(2),
    notes: opts.narrow
      ? ['E2E is the default YOLO26 head.', 'Edge refinement is optional in FOLO.', 'Training data and budgets differed.']
      : [
          'FOLO trained on COCO alone. YOLO26 used Objects365 pretraining.',
          'YOLO26 defaults to end-to-end (E2E). FOLO edge refinement is optional.',
        ],
  });
}

export function rollout(opts, { rows }) {
  return columns(opts, {
    title: 'World model throughput',
    subtitle: opts.narrow
      ? 'Frames/s ↑  ·  64 × 64  ·  RTX 4080 SUPER'
      : 'Frames per second ↑   ·   folo-world-n   ·   64 × 64   ·   RTX 4080 SUPER',
    desc: rows.map((r) => `${r.steps}-step ${r.label}: ${r.fps[0]} FP16 and ${r.fps[1]} FP32.`).join(' '),
    groups: rows.map((r) => ({
      label: r.label,
      detail: r.steps === 1 ? '1 step' : r.steps + ' steps',
      values: r.fps,
    })),
    series: [
      { label: 'FP16', kind: 'main' },
      { label: 'FP32', kind: 'second' },
    ],
    ticks: [0, 250, 500, 750, 1000],
    format: (v) => v.toFixed(1),
    notes: opts.narrow
      ? ['Batch 1 · Three runs · Random weights', 'Frames stay on the GPU.']
      : [
          'Median of three runs   ·   Batch 1   ·   Seeded random weights',
          'Frames stay on the GPU. Timing excludes readback and display.',
        ],
  });
}
