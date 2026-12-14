// Draws the README and docs charts from tools/charts/data.json into docs/img/charts/<name>-{light,dark}.svg.
//   node tools/charts/render.mjs [--check]
import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { barsFigure } from './bars.mjs';
import { dashboardFigure } from './grid.mjs';
import { theme } from './lib.mjs';
import { linesFigure } from './lines.mjs';

const data = JSON.parse(readFileSync(new URL('./data.json', import.meta.url), 'utf8')), OUT = new URL('../../docs/img/charts/', import.meta.url);
for (const group of [data.inference.latency, data.inference.throughput, data.training.throughput, data.training.memory, data.accuracy.coco.rows, data.accuracy.finetune.rows]) {
  for (const row of group) {
    row.values.forEach((v, i) => { if (v.toFixed((row.text[i].split('.')[1] ?? '').length) !== row.text[i]) throw new Error(`data.json: "${row.label}" prints ${row.text[i]} for ${v}`); });
  }
}

const times = (r) => `${r.toFixed(1)}×`, speedup = ([folo, other], better) => (better === 'lower' ? other / folo : folo / other);
const fmtList = (rows, unit = '') => rows.map((r) => `${r.label} ${r.text[0]} vs ${r.text[1]}${unit}`).join(', ');
const mapRows = (rows, specs, better) => specs.map(([i, label, detail]) => ({
  ...rows[i], label, detail, badge: better ? times(speedup(rows[i].values, better)) : `−${Math.round((1 - rows[i].values[0] / rows[i].values[1]) * 100)}%`, badgeTone: 'accent',
}));

const figures = {
  speed: (t) => dashboardFigure({
    title: 'Speed & memory: folo-n vs yolo26n', subtitle: `${data.machine} · Ultralytics 8.4.198`,
    desc: `2x2 dashboard comparing folo-n against yolo26n. Latency at batch 1 (GPU on 0-7 ms scale, CPU on 0-25 ms scale): ${fmtList(data.inference.latency, ' ms')}. Batch-16 GPU inference throughput: ${fmtList(data.inference.throughput, ' img/s')}. Batch-16 training throughput: ${fmtList(data.training.throughput, ' img/s')}. Peak GPU memory: ${fmtList(data.training.memory, ' MiB')}.`,
    series: [{ label: 'folo-n', colour: 'series0', strong: true }, { label: 'yolo26n (best config per row)', colour: 'reference' }],
    grid: [
      [
        { title: 'Latency · batch 1', hint: '↓ ms, lower is better', unit: 'ms', labelW: 114, pillW: 48, groups: [
          { title: 'GPU', scale: '0–7 ms', max: 7, rows: mapRows(data.inference.latency, [[0, 'GPU forward', 'f32, on device'], [1, 'GPU end to end', 'image in, boxes out']], 'lower') },
          { title: 'CPU', scale: '0–25 ms', max: 25, rows: mapRows(data.inference.latency, [[2, 'CPU forward', 'f32, best threads'], [3, 'CPU end to end', 'image in, boxes out']], 'lower') },
        ] },
        { title: 'Training · batch 16', hint: '↑ img/s, higher is better', unit: 'img/s', labelW: 128, pillW: 48, groups: [{ rows: mapRows(data.training.throughput, [[0, 'Train step, f32', 'fwd + loss + bwd + SGD'], [1, 'Train step, AMP', 'mixed precision'], [2, 'Whole trainer, f32', 'loader + mosaic, 8w'], [3, 'Whole trainer, AMP', 'sustained / epoch']], 'higher') }] },
      ],
      [
        { title: 'GPU inference · batch 16', hint: '↑ img/s, higher is better', unit: 'img/s', labelW: 114, pillW: 48, groups: [{ rows: mapRows(data.inference.throughput, [[0, 'Forward, f32', 'yolo26n uses TF32'], [1, 'Forward, f16', 'FOLO tensor cores'], [2, 'End to end, f16', 'decoded images in']], 'higher') }] },
        { title: 'Peak GPU memory · batch 16', hint: '↓ MiB, lower is better', unit: 'MiB', labelW: 114, pillW: 52, note: 'Peak allocated by live tensors; both allocators reserve more.', groups: [{ rows: mapRows(data.training.memory, [[0, 'Train step, f32', 'peak live tensors'], [1, 'Train step, AMP', 'peak live tensors']]) }] },
      ],
    ],
    footer: ['FOLO: medians of alternated runs (2026-11-12/13; end to end on trained weights). YOLO26: fastest config per row (2026-11-07). Full method: docs/BENCHMARKS.md.', data.warmup],
  }, t),

  accuracy: (t) => dashboardFigure({
    title: 'Accuracy: FOLO vs Ultralytics YOLO26', subtitle: 'AP@[.5:.95] (pycocotools) · higher is better · 0–1 shared scale · whiskers show 3-seed min–max',
    desc: `Two-panel chart of AP on one shared 0 to 1 scale. COCO val2017 (not like for like): ${fmtList(data.accuracy.coco.rows)}. Fine-tuned on four small datasets (folo-s vs yolo26s, 3-seed mean): ${data.accuracy.finetune.rows.map((r) => `${r.label} ${r.text[0]} vs ${r.text[1]} (${r.verdict})`).join(', ')}.`,
    series: [{ label: 'FOLO', colour: 'series0', strong: true }, { label: 'Ultralytics YOLO26', colour: 'reference' }],
    grid: [[
      { title: 'COCO val2017', hint: 'not like for like', flex: 1, labelW: 118, pillW: 56, sharedMax: 1.0,
        note: 'FOLO trained on COCO alone (208 / 140 ep; folo2-s+ is 8.1M fused, 15% < 26s). YOLO26 uses Objects365.',
        groups: [{ rows: data.accuracy.coco.rows.map((row, i) => ({ ...row, label: i === 0 ? 'folo-n v6 vs 26n' : 'folo2-s+ vs 26s', detail: i === 0 ? '208 ep, BCKD' : '140 ep, scratch', badge: row.delta, badgeTone: 'muted' })) }] },
      { title: 'Fine-tuned on small datasets', hint: 'folo-s vs yolo26s · 3 seeds', flex: 1, labelW: 118, pillW: 56, sharedMax: 1.0,
        note: '100 ep PR #988 defaults (RTX 4080 SUPER) vs archived A40 yolo26s, one pycocotools scorer.',
        groups: [{ rows: data.accuracy.finetune.rows.map((row) => ({ ...row, label: row.label.replace(' (BCCD)', '').replace(' (MRI)', ''), detail: row.detail.replace(' training images', ' train imgs'), badge: row.verdict === 'level' ? 'level' : row.delta, badgeTone: row.verdict === 'ahead' ? 'accent' : row.verdict === 'level' ? 'neutral' : 'warn' })) }] },
    ]],
    footer: ['"level": overlapping 3-seed spread (Medical pills +0.004 mean). Opt-in SEBF + DFL-CGR-DIoU lifts COCO AP to 0.392 (folo-n v6) and 0.438 (folo2-s+); docs/BENCHMARKS.md.'],
  }, t),

  'speed-by-size': (t) => barsFigure({
    title: 'Speed-up over the YOLO26 model of the same size', subtitle: data.machine,
    desc: 'Grouped bars of how many times faster FOLO is than the YOLO26 model of the same size, for the nano and the small models. ' + data.by_size.rows.map((r) => `${r.label}, ${r.detail}: ${times(speedup(r.n, r.better))} for folo-n, ${times(speedup(r.s, r.better))} for folo-s.`).join(' '),
    series: [{ label: 'folo-n vs yolo26n', colour: 'series0', strong: true }, { label: 'folo-s vs yolo26s', colour: 'series1', strong: true }],
    panels: [{ title: 'Times faster', hint: 'latency: YOLO26 / FOLO · throughput: FOLO / YOLO26', refLine: { value: 1, label: '1× = YOLO26' },
      rows: data.by_size.rows.map((row) => { const values = [speedup(row.n, row.better), speedup(row.s, row.better)]; return { label: row.label, detail: row.detail, values, text: values.map(times) }; }) }],
    footer: ["Ratios from the FOLO targets table in docs/BENCHMARKS.md: FOLO's median vs YOLO26's best config per row (measured 2026-11-12/13 and 2026-11-07).", data.warmup],
  }, t),

  'omni-forecast': (t) => linesFigure({
    title: 'How far ahead can FOLO-Omni locate objects?',
    subtitle: 'Forecast mAP@0.50 · folo-omni-n · 64×64 · 24 test episodes per environment',
    desc: `Box predictions at ${data.omni_forecast.horizons.join(', ')} steps ahead. ` +
      data.omni_forecast.series.map((s) => `${s.label}: ${s.values.map((v) => v.toFixed(4)).join(', ')}.`).join(' '),
    xTitle: 'Steps ahead', xTicks: data.omni_forecast.horizons, xValues: data.omni_forecast.horizons,
    yTicks: [0, 0.25, 0.5, 0.75, 1], yFormat: (v, end) => end ? v.toFixed(4) : v.toFixed(2),
    series: data.omni_forecast.series,
    footer: ['Given the simulator’s actions, FOLO-Omni predicts boxes at each marked step. Higher is better.'],
  }, t),

  'coco-curves': (t) => linesFigure({
    title: 'COCO from scratch: validation mAP50-95 by epoch', subtitle: "The trainer's own validation after every epoch, 640 px, one GPU",
    desc: 'Line chart of validation mAP50-95 after each epoch for three training runs on COCO from random weights. ' + data.coco_curves.series.map((s) => `${s.label}: ${s.values.at(-1).toFixed(3)} after ${s.values.length} epochs.`).join(' '),
    xTitle: 'epoch', xTicks: [0, 10, 20, 30, 40, 50, 60], xMax: 64, yTicks: [0, 0.1, 0.2, 0.3, 0.4], yMax: 0.45,
    yFormat: (v, end) => (end ? v.toFixed(3) : v === 0 ? '0' : v.toFixed(1)),
    series: data.coco_curves.series,
    footer: [`Each run was still rising at its last epoch. ${data.coco_curves.final_ap} Runs & commands: examples/coco/README.md.`],
  }, t),
};

const expected = new Map();
for (const [name, draw] of Object.entries(figures)) for (const mode of ['light', 'dark']) expected.set(`${name}-${mode}.svg`, draw(theme(mode)));

if (!process.argv.includes('--check')) {
  mkdirSync(OUT, { recursive: true });
  for (const [file, svg] of expected) writeFileSync(new URL(file, OUT), svg);
  console.log(`wrote ${expected.size} files to docs/img/charts`);
} else {
  const problems = [];
  for (const [file, svg] of expected) {
    const url = new URL(file, OUT), current = existsSync(url) ? readFileSync(url, 'utf8').replace(/\r\n/g, '\n') : null;
    if (current !== svg) problems.push(`${fileURLToPath(url)} is ${current === null ? 'missing' : 'out of date'}`);
  }
  for (const file of existsSync(OUT) ? readdirSync(OUT) : []) if (!expected.has(file)) problems.push(`${fileURLToPath(new URL(file, OUT))} is not a chart this script draws`);
  if (problems.length) { console.error(`${problems.join('\n')}\n\ndocs/img/charts does not match tools/charts/data.json: run \`node tools/charts/render.mjs\` and commit the result.`); process.exit(1); }
  console.log('charts are up to date');
}
